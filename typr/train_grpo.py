"""Stage 2: Replay-Verified + Human-Realism GRPO Post-Training (MacroPointerLM & Flat SFT).

Optimizes a Stage-1 SFT or hierarchical MacroPointerLM policy with Group Relative Policy Optimization:
  - Exact replay reward (`decode_v2(y) == final_text` + strict character-similarity fidelity gate),
  - Adversarial `HumanDiscriminator` / `MacroHumanDiscriminator` realism reward (pushes macro rewrites,
    thinking pauses, and mid-doc revisions into the real human manifold while blocking reward hacks),
  - Batched KV-cached constrained rollouts (`generate_macro_batch` + `EditorPhysicsLogitsProcessor`)
    so all `G` rollouts per step decode in parallel with 0% invalid anchors,
  - Zero-extra-VRAM reference KL: merges Stage-1 LoRA once, attaches a fresh GRPO LoRA (`r=16`),
    and computes exact frozen reference log-probs via `disable_adapter()` + tiny 15MB ref pointer heads,
  - Spot preemption guard (`SIGTERM`) + `--resume auto` + `--gcs-uri` checkpoint mirroring.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import shutil
import time
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import LogitsProcessorList

from typr.checkpointing import (
    PreemptionGuard,
    load_trainer_state,
    save_trainer_state,
    sync_from_gcs,
    sync_to_gcs,
)
from typr.codec import TOK_EOS_EVENTS
from typr.data import format_prefix
from typr.discriminator import HumanDiscriminator, load_discriminator
from typr.generate import EditorPhysicsLogitsProcessor, _has_token_loop, load_maybe_macro_model
from typr.model import load_trained_model, save_checkpoint, select_device, select_dtype
from typr.persona import load_persona_vae
from typr.pointer_macro import MacroPointerLM
from typr.rewards import MacroQuantileScorer, score_rollout, trajectory_cleanliness_penalty
from typr.style import StyleThresholds
from typr.train_macro import save_macro_checkpoint


def sequence_token_logprobs(
    model: torch.nn.Module,
    full_ids: torch.Tensor,
    prompt_len: int,
    device: torch.device,
    dtype: torch.dtype,
    *,
    z: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute per-token log-probabilities for generated completion tokens [prompt_len:]."""
    if isinstance(model, MacroPointerLM):
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type != "cpu"):
            return model.forward_token_logprobs(full_ids, prompt_len=prompt_len, z=z)
    with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type != "cpu"):
        logits = model(input_ids=full_ids).logits
    comp_logits = logits[:, prompt_len - 1 : -1, :].float()
    comp_targets = full_ids[:, prompt_len:]
    log_probs = F.log_softmax(comp_logits, dim=-1)
    return torch.gather(log_probs, dim=-1, index=comp_targets.unsqueeze(-1)).squeeze(-1)


def _snapshot_pointer_heads(macro: MacroPointerLM) -> dict[str, torch.nn.Module]:
    snap = {
        "persona_proj": copy.deepcopy(macro.persona_proj).eval(),
        "ptr_q": copy.deepcopy(macro.ptr_q).eval(),
        "ptr_k": copy.deepcopy(macro.ptr_k).eval(),
        "copy_gate": copy.deepcopy(macro.copy_gate).eval(),
    }
    for mod in snap.values():
        for p in mod.parameters():
            p.requires_grad_(False)
    return snap


def _swap_pointer_heads(macro: MacroPointerLM, heads: dict[str, torch.nn.Module]) -> dict[str, torch.nn.Module]:
    prev = {
        "persona_proj": macro.persona_proj,
        "ptr_q": macro.ptr_q,
        "ptr_k": macro.ptr_k,
        "copy_gate": macro.copy_gate,
    }
    macro.persona_proj = heads["persona_proj"]
    macro.ptr_q = heads["ptr_q"]
    macro.ptr_k = heads["ptr_k"]
    macro.copy_gate = heads["copy_gate"]
    return prev


def _set_grad_checkpointing(backbone: torch.nn.Module, enabled: bool) -> None:
    if enabled:
        backbone.config.use_cache = False
        if hasattr(backbone, "gradient_checkpointing_enable"):
            backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        if hasattr(backbone, "gradient_checkpointing_disable"):
            backbone.gradient_checkpointing_disable()
        backbone.config.use_cache = True


@torch.no_grad()
def _eval_macro_val(
    macro: MacroPointerLM,
    tokenizer: Any,
    val_rows: list[dict[str, Any]],
    emp_latents: torch.Tensor | None,
    disc: HumanDiscriminator | None,
    *,
    macro_q_scorer: MacroQuantileScorer | None = None,
    eos_id: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    exact_weight: float = 0.35,
    sim_weight: float = 1.20,
    human_weight: float = 2.40,
    trajectory_clean_weight: float = 0.45,
) -> dict[str, float]:
    """Quick validation check on a small held-out slice of essays during GRPO, logging macro diagnostics."""
    macro.eval()
    _set_grad_checkpointing(macro.backbone, False)
    sims, humans, exacts, rewards, traj_pens = [], [], [], [], []
    qscores, bursts, del_chs, jumps, pauses, log_waits, mid_docs, small_mvs, sels = [], [], [], [], [], [], [], [], []
    for i, row in enumerate(val_rows):
        pz = emp_latents[i % len(emp_latents)] if emp_latents is not None else None
        prefix = format_prefix(row["final_text"])
        prompt_ids = tokenizer.encode(prefix, add_special_tokens=False)
        proc = EditorPhysicsLogitsProcessor(tokenizer, prompt_len=len(prompt_ids))
        canonical = row["final_text"].rstrip()
        min_complete = int(0.95 * len(canonical))
        matched = [0]

        def _stop_row(b: int, gen: list[int]) -> bool:
            if _has_token_loop(gen):
                return True
            if b not in proc._row_state:
                return False
            rs = proc._row_state[b]
            if rs.pending or rs.editor.in_paste:
                return False
            if rs.editor.text.rstrip() == canonical:
                matched[b] += 1
                return matched[b] >= 4
            matched[b] = 0
            if rs.consecutive_noops >= 16:
                return True
            return len(rs.editor.text) >= min_complete and rs.consecutive_noops >= 10

        comp = macro.generate_macro_batch(
            prompt_ids,
            batch_size=1,
            eos_token_id=eos_id,
            z=pz,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            logits_processor=LogitsProcessorList([proc]),
            stop_check_row=_stop_row,
        )[0]
        if 0 in proc._row_state:
            rs = proc._row_state[0]
            if rs.pending_ids and len(rs.pending_ids) <= len(comp):
                comp = comp[: -len(rs.pending_ids)]
        stream = tokenizer.decode(comp, skip_special_tokens=False)
        rb = score_rollout(
            stream,
            row["final_text"],
            discriminator=disc,
            macro_quantile_scorer=macro_q_scorer,
            soft_anchor=True,
            smooth_fidelity_gate=True,
            exact_weight=exact_weight,
            sim_weight=sim_weight,
            human_weight=human_weight,
            trajectory_clean_weight=trajectory_clean_weight,
        )
        sims.append(rb.replay_sim)
        humans.append(rb.human_score)
        exacts.append(rb.exact_match)
        rewards.append(rb.total)
        traj_pens.append(trajectory_cleanliness_penalty(stream, row["final_text"], soft_anchor=True))
        if macro_q_scorer is not None:
            qs, mf = macro_q_scorer.score_stream(stream, row["final_text"], soft_anchor=True)
            qscores.append(qs)
            if mf:
                bursts.append(mf["burst_len_mean"])
                del_chs.append(mf["del_chars_per_100c"])
                jumps.append(mf["jumps_per_1kc"])
                pauses.append(mf["pauses_per_100c"])
                log_waits.append(mf["log_wait_ms_per_100c"])
                mid_docs.append(mf["mid_doc_edit_frac"])
                small_mvs.append(mf["small_moves_per_1kc"])
                sels.append(mf["sels_per_100c"])
    out = {
        "val_reward": round(sum(rewards) / max(1, len(rewards)), 4),
        "val_sim": round(sum(sims) / max(1, len(sims)), 4),
        "val_exact": round(sum(exacts) / max(1, len(exacts)), 3),
        "val_human": round(sum(humans) / max(1, len(humans)), 4),
        "val_traj_pen": round(sum(traj_pens) / max(1, len(traj_pens)), 4),
    }
    if qscores:
        out["val_qscore"] = round(sum(qscores) / len(qscores), 4)
    if bursts:
        out["val_burst"] = round(sum(bursts) / len(bursts), 1)
        out["val_del_ch100"] = round(sum(del_chs) / len(del_chs), 2)
        out["val_jumps1k"] = round(sum(jumps) / len(jumps), 2)
        out["val_pauses100"] = round(sum(pauses) / len(pauses), 2)
        out["val_log_wait"] = round(sum(log_waits) / len(log_waits), 2)
        out["val_mid_doc"] = round(sum(mid_docs) / len(mid_docs), 3)
        out["val_small_mv"] = round(sum(small_mvs) / len(small_mvs), 2)
        out["val_sels100"] = round(sum(sels) / len(sels), 3)
    return out


def _export_standalone_macro(
    adapter_ckpt_dir: Path,
    standalone_out_dir: Path,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    """Fold GRPO LoRA adapter into standalone self-contained MacroPointerLM weights for HF & fast decode."""
    macro, tokenizer, meta = load_maybe_macro_model(adapter_ckpt_dir, device=device, dtype=dtype)
    assert isinstance(macro, MacroPointerLM)
    clean_meta = {**meta, "use_lora": False, "lora_r": 0, "lora_alpha": 0}
    clean_meta.pop("grpo_adapter_base", None)
    save_macro_checkpoint(macro, tokenizer, standalone_out_dir, clean_meta)
    del macro
    if device.type == "cuda":
        torch.cuda.empty_cache()


def train_macro_grpo(args: argparse.Namespace) -> Path:
    """Stage-2 GRPO tailored to hierarchical MacroPointerLM with zero-VRAM ref KL & batched rollouts."""
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = select_device(args.device)
    dtype = select_dtype(device, args.dtype)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    latest_dir = args.output_dir / "latest"
    best_adapter_dir = args.output_dir / "best_adapter"
    sft_merged_dir = args.output_dir / "_sft_merged"

    if args.resume == "auto" and args.gcs_uri and not (latest_dir / "trainer_state.pt").is_file():
        sync_from_gcs(args.gcs_uri, args.output_dir)

    resume_dir = latest_dir if (args.resume == "auto" and (latest_dir / "trainer_state.pt").is_file()) else None

    # 1. Materialize a merged Stage-1 SFT base once so GRPO LoRA attaches cleanly with zero ref-model VRAM
    if not (sft_merged_dir / "typr_meta.json").is_file():
        print(f"[typr-grpo] Merging Stage-1 SFT checkpoint {args.sft_checkpoint} into {sft_merged_dir}...", flush=True)
        base_macro, base_tok, base_meta = load_maybe_macro_model(args.sft_checkpoint, device=device, dtype=dtype)
        assert isinstance(base_macro, MacroPointerLM)
        merged_meta = {**base_meta, "use_lora": False, "lora_r": 0, "lora_alpha": 0}
        save_macro_checkpoint(base_macro, base_tok, sft_merged_dir, merged_meta)
        del base_macro
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Load frozen Stage-1 reference pointer heads (tiny ~15MB)
    ref_macro_tmp, tokenizer, sft_meta = load_maybe_macro_model(sft_merged_dir, device=device, dtype=dtype)
    assert isinstance(ref_macro_tmp, MacroPointerLM)
    ref_heads = _snapshot_pointer_heads(ref_macro_tmp)

    if resume_dir is not None:
        # Reload merged base + existing GRPO LoRA adapter + GRPO pointer heads
        backbone = PeftModel.from_pretrained(ref_macro_tmp.backbone, str(resume_dir), is_trainable=True)
        ptr_ckpt = torch.load(resume_dir / "pointer_heads.pt", map_location=device, weights_only=True)
        macro = MacroPointerLM(backbone, **ptr_ckpt["config"]).to(device)
        macro.persona_proj.load_state_dict(ptr_ckpt["persona_proj"])
        macro.ptr_q.load_state_dict(ptr_ckpt["ptr_q"])
        macro.ptr_k.load_state_dict(ptr_ckpt["ptr_k"])
        macro.copy_gate.load_state_dict(ptr_ckpt["copy_gate"])
        meta = json.loads((resume_dir / "typr_meta.json").read_text(encoding="utf-8"))
    else:
        # Attach fresh LoRA adapter for GRPO (embed_tokens & lm_head stay frozen to save 400M params of VRAM)
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        peft_backbone = get_peft_model(ref_macro_tmp.backbone, lora_cfg).to(device)
        macro = ref_macro_tmp
        macro.backbone = peft_backbone
        # Ensure pointer & persona heads remain trainable
        for mod in (macro.persona_proj, macro.ptr_q, macro.ptr_k, macro.copy_gate):
            for p in mod.parameters():
                p.requires_grad_(True)
        meta = {
            **sft_meta,
            "base_model": str(sft_merged_dir.resolve()),
            "use_lora": True,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_r * 2,
            "grpo_adapter_base": str(sft_merged_dir.resolve()),
        }

    # Ensure trainable pointer heads are float32 for stable AdamW updates
    for mod in (macro.persona_proj, macro.ptr_q, macro.ptr_k, macro.copy_gate):
        mod.float()
    for mod in ref_heads.values():
        mod.float()

    trainable_params = [p for p in macro.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in macro.parameters())
    print(f"[typr-grpo] MacroPointerLM ready | trainable={n_train/1e6:.2f}M / {n_total/1e6:.1f}M | device={device}", flush=True)

    disc = load_discriminator(args.discriminator, device="cpu") if args.discriminator and args.discriminator.is_file() else None
    emp_latents: torch.Tensor | None = None
    if args.persona_ckpt and args.persona_ckpt.is_file():
        _, emp_latents = load_persona_vae(args.persona_ckpt, device=device)

    all_train_rows = pq.read_table(args.data_dir / "train.parquet").to_pylist()
    macro_q_scorer = MacroQuantileScorer.fit_from_rows(all_train_rows) if args.macro_quantile_reward else None
    if macro_q_scorer is not None:
        print(f"[typr-grpo] Fitted train-only MacroQuantileScorer on {len(macro_q_scorer.bands)} macro axes", flush=True)
    train_rows = [r for r in all_train_rows if args.min_essay_chars <= len(r["final_text"]) <= args.max_essay_chars]
    random.Random(args.seed).shuffle(train_rows)

    val_rows = pq.read_table(args.data_dir / "val.parquet").to_pylist()
    val_rows = [r for r in val_rows if args.min_essay_chars <= len(r["final_text"]) <= args.max_essay_chars][: args.val_essays]
    print(f"[typr-grpo] Filtered essays ({args.min_essay_chars}..{args.max_essay_chars} chars): train={len(train_rows)}, val={len(val_rows)}", flush=True)

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    eos_id = tokenizer.convert_tokens_to_ids(TOK_EOS_EVENTS)
    assert eos_id is not None

    start_step = 0
    best_metric = float("-inf")
    if resume_dir is not None:
        st = load_trainer_state(resume_dir, optimizer=optimizer, map_location=device)
        if st is not None:
            start_step = int(st["global_step"])
            best_metric = float(st.get("best_metric", float("-inf")))
            print(f"[typr-grpo] Resumed MacroPointerLM GRPO at step {start_step} (best={best_metric:.4f})", flush=True)

    log_path = args.output_dir / "grpo_log.jsonl"
    t0 = time.time()

    def save_resumable(cur_step: int) -> None:
        save_macro_checkpoint(macro, tokenizer, latest_dir, {**meta, "grpo_step": cur_step, "best_metric": best_metric})
        save_trainer_state(latest_dir, optimizer=optimizer, epoch=0, global_step=cur_step, best_metric=best_metric)
        sync_to_gcs(latest_dir, args.gcs_uri)

    # Initial baseline validation before step 1
    if start_step == 0 and val_rows:
        init_val = _eval_macro_val(
            macro,
            tokenizer,
            val_rows,
            emp_latents,
            disc,
            macro_q_scorer=macro_q_scorer,
            eos_id=eos_id,
            max_new_tokens=args.max_new_tokens,
            temperature=0.90,
            top_p=0.98,
            exact_weight=args.exact_weight,
            sim_weight=args.sim_weight,
            human_weight=args.human_weight,
            trajectory_clean_weight=args.trajectory_clean_weight,
        )
        print(f"[typr-grpo] Baseline val (step 0): {json.dumps(init_val)}", flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"step": 0, **init_val}) + "\n")

    with PreemptionGuard() as guard:
        for step in range(start_step + 1, args.steps + 1):
            step_t0 = time.time()
            row = train_rows[(step - 1) % len(train_rows)]
            canonical = row["final_text"].rstrip()
            min_complete = int(0.95 * len(canonical))
            prefix = format_prefix(row["final_text"])
            prompt_ids = tokenizer.encode(prefix, add_special_tokens=False)
            prompt_len = len(prompt_ids)

            # Sample a real human writer persona z for this rollout group (or zero with 15% dropout)
            pz: torch.Tensor | None = None
            if emp_latents is not None and random.random() >= 0.15:
                idx = random.randrange(len(emp_latents))
                pz = emp_latents[idx : idx + 1]

            # --- Phase A: Batched KV-cached constrained rollout generation ---
            macro.eval()
            _set_grad_checkpointing(macro.backbone, False)
            proc = EditorPhysicsLogitsProcessor(tokenizer, prompt_len=prompt_len)
            matched = [0] * args.group_size

            def _stop_row(b: int, gen: list[int]) -> bool:
                if _has_token_loop(gen):
                    return True
                if b not in proc._row_state:
                    return False
                rs = proc._row_state[b]
                if rs.pending or rs.editor.in_paste:
                    return False
                if rs.editor.text.rstrip() == canonical:
                    matched[b] += 1
                    return matched[b] >= 4
                matched[b] = 0
                if rs.consecutive_noops >= 16:
                    return True
                return len(rs.editor.text) >= min_complete and rs.consecutive_noops >= 10

            comps = macro.generate_macro_batch(
                prompt_ids,
                batch_size=args.group_size,
                eos_token_id=eos_id,
                z=pz,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                logits_processor=LogitsProcessorList([proc]),
                stop_check_row=_stop_row,
            )

            rollout_seqs: list[torch.Tensor] = []
            rewards: list[float] = []
            exact_hits = 0
            human_scores: list[float] = []
            sim_scores: list[float] = []
            comp_lens: list[int] = []

            for b, comp in enumerate(comps):
                if b in proc._row_state:
                    rs = proc._row_state[b]
                    if rs.pending_ids and len(rs.pending_ids) <= len(comp):
                        comp = comp[: -len(rs.pending_ids)]
                v2_text = tokenizer.decode(comp, skip_special_tokens=False)
                rb = score_rollout(
                    v2_text,
                    row["final_text"],
                    discriminator=disc,
                    macro_quantile_scorer=macro_q_scorer,
                    soft_anchor=True,
                    smooth_fidelity_gate=True,
                    exact_weight=args.exact_weight,
                    sim_weight=args.sim_weight,
                    human_weight=args.human_weight,
                    trajectory_clean_weight=args.trajectory_clean_weight,
                )
                full_clean = torch.tensor([prompt_ids + comp + [eos_id]], dtype=torch.long, device=device)
                rollout_seqs.append(full_clean)
                rewards.append(rb.total)
                exact_hits += int(rb.exact_match > 0.5)
                human_scores.append(rb.human_score)
                sim_scores.append(rb.replay_sim)
                comp_lens.append(len(comp))

            r_tensor = torch.tensor(rewards, dtype=torch.float32)
            r_std = float(r_tensor.std().item()) if len(rewards) > 1 else 0.0
            adv = (r_tensor - r_tensor.mean()) / (r_std + 1e-6) if r_std > 1e-4 else torch.zeros_like(r_tensor)

            # --- Phase B: Exact zero-VRAM reference KL + GRPO policy update ---
            macro.train()
            _set_grad_checkpointing(macro.backbone, True)
            optimizer.zero_grad(set_to_none=True)
            total_pg_loss = 0.0
            total_kl = 0.0

            for g in range(args.group_size):
                seq = rollout_seqs[g]
                if seq.size(1) <= prompt_len + 1:
                    continue
                with torch.no_grad():
                    live_heads = _swap_pointer_heads(macro, ref_heads)
                    with macro.backbone.disable_adapter():
                        ref_lp = sequence_token_logprobs(macro, seq, prompt_len, device, dtype, z=pz)
                    _swap_pointer_heads(macro, live_heads)

                pol_lp = sequence_token_logprobs(macro, seq, prompt_len, device, dtype, z=pz)
                log_ratio_ref = (ref_lp - pol_lp).clamp(-10.0, 10.0)
                kl_per_tok = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0
                pg_loss = -(adv[g].to(device) * pol_lp).mean()
                kl_loss = kl_per_tok.mean()
                loss = (pg_loss + args.kl_beta * kl_loss) / args.group_size
                loss.backward()

                total_pg_loss += float(pg_loss.item()) / args.group_size
                total_kl += float(kl_loss.item()) / args.group_size

            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()

            mean_r = float(r_tensor.mean().item())
            rec: dict[str, Any] = {
                "step": step,
                "mean_reward": round(mean_r, 4),
                "std_reward": round(r_std, 4),
                "exact_rate": round(exact_hits / args.group_size, 3),
                "mean_sim": round(sum(sim_scores) / len(sim_scores), 4),
                "mean_human": round(sum(human_scores) / len(human_scores), 4),
                "mean_toks": round(sum(comp_lens) / max(1, len(comp_lens)), 1),
                "kl": round(total_kl, 4),
                "pg_loss": round(total_pg_loss, 4),
                "step_s": round(time.time() - step_t0, 1),
                "elapsed_s": round(time.time() - t0, 1),
            }

            if val_rows and step % args.eval_every == 0:
                val_rec = _eval_macro_val(
                    macro,
                    tokenizer,
                    val_rows,
                    emp_latents,
                    disc,
                    macro_q_scorer=macro_q_scorer,
                    eos_id=eos_id,
                    max_new_tokens=args.max_new_tokens,
                    temperature=0.90,
                    top_p=0.98,
                    exact_weight=args.exact_weight,
                    sim_weight=args.sim_weight,
                    human_weight=args.human_weight,
                    trajectory_clean_weight=args.trajectory_clean_weight,
                )
                rec.update(val_rec)
                if val_rec["val_reward"] > best_metric:
                    best_metric = val_rec["val_reward"]
                    save_macro_checkpoint(macro, tokenizer, best_adapter_dir, {**meta, "grpo_step": step, "best_metric": best_metric})
                    sync_to_gcs(best_adapter_dir, args.gcs_uri)
            elif not val_rows and mean_r > best_metric and step >= max(5, args.save_every):
                best_metric = mean_r
                save_macro_checkpoint(macro, tokenizer, best_adapter_dir, {**meta, "grpo_step": step, "best_metric": best_metric})

            print(json.dumps(rec), flush=True)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

            if guard.preempted:
                save_resumable(step)
                print(f"[typr-grpo] Clean Spot checkpoint saved at step {step}. Exiting.", flush=True)
                return latest_dir

            if step % args.save_every == 0:
                save_resumable(step)

    # Save final adapter + export self-contained merged `best/` and `final/` checkpoints
    final_adapter_dir = args.output_dir / "final_adapter"
    save_macro_checkpoint(macro, tokenizer, final_adapter_dir, {**meta, "grpo_step": args.steps, "best_metric": best_metric})
    save_resumable(args.steps)
    del macro, ref_heads, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("[typr-grpo] Exporting self-contained merged GRPO checkpoints...", flush=True)
    final_dir = args.output_dir / "final"
    _export_standalone_macro(final_adapter_dir, final_dir, device=device, dtype=dtype)
    best_dir = args.output_dir / "best"
    if (best_adapter_dir / "typr_meta.json").is_file():
        _export_standalone_macro(best_adapter_dir, best_dir, device=device, dtype=dtype)
    else:
        _export_standalone_macro(final_adapter_dir, best_dir, device=device, dtype=dtype)

    sync_to_gcs(best_dir, args.gcs_uri)
    sync_to_gcs(final_dir, args.gcs_uri)
    if args.cleanup_merged_base and sft_merged_dir.is_dir():
        shutil.rmtree(sft_merged_dir, ignore_errors=True)
    return best_dir


def train_grpo(args: argparse.Namespace) -> Path:
    if (args.sft_checkpoint / "pointer_heads.pt").is_file():
        return train_macro_grpo(args)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = select_device(args.device)
    dtype = select_dtype(device, args.dtype)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    latest_dir = args.output_dir / "latest"

    if args.resume == "auto" and args.gcs_uri and not (latest_dir / "trainer_state.pt").is_file():
        sync_from_gcs(args.gcs_uri, args.output_dir)

    resume_dir = latest_dir if (args.resume == "auto" and (latest_dir / "trainer_state.pt").is_file()) else None
    init_ckpt = resume_dir if resume_dir is not None else args.sft_checkpoint

    model, tokenizer, meta = load_trained_model(
        init_ckpt,
        device=device,
        dtype=dtype,
        for_training=True,
        grad_checkpointing=True,
    )

    use_adapter_ref = False
    ref_model = None
    if args.grpo_lora and not isinstance(model, PeftModel):
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora_cfg).to(device)
        meta = {**meta, "use_lora": True, "grpo_adapter_base": str(args.sft_checkpoint)}
        use_adapter_ref = True
    elif isinstance(model, PeftModel) and meta.get("grpo_adapter_base"):
        use_adapter_ref = True
    else:
        ref_model = copy.deepcopy(model).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    disc = load_discriminator(args.discriminator, device="cpu") if args.discriminator and args.discriminator.is_file() else None
    meta_data = json.loads((args.data_dir / "metadata.json").read_text(encoding="utf-8"))
    thresholds = StyleThresholds.from_dict(meta_data["style_thresholds"])

    train_rows = pq.read_table(args.data_dir / "train.parquet").to_pylist()
    train_rows = [r for r in train_rows if r["v2_token_count"] <= args.max_new_tokens]
    random.Random(args.seed).shuffle(train_rows)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )
    eos_id = tokenizer.convert_tokens_to_ids(TOK_EOS_EVENTS)

    start_step = 0
    best_reward = float("-inf")
    if resume_dir is not None:
        st = load_trainer_state(resume_dir, optimizer=optimizer, map_location=device)
        if st is not None:
            start_step = int(st["global_step"])
            best_reward = float(st.get("best_metric", float("-inf")))
            print(f"[typr-grpo] Resumed at step {start_step} (best_reward={best_reward:.4f})", flush=True)

    log_path = args.output_dir / "grpo_log.jsonl"
    t0 = time.time()

    def save_resumable(cur_step: int) -> None:
        save_checkpoint(model, tokenizer, latest_dir, {**meta, "grpo_step": cur_step, "best_reward": best_reward})
        save_trainer_state(latest_dir, optimizer=optimizer, epoch=0, global_step=cur_step, best_metric=best_reward)
        sync_to_gcs(latest_dir, args.gcs_uri)

    with PreemptionGuard() as guard:
        for step in range(start_step + 1, args.steps + 1):
            row = train_rows[(step - 1) % len(train_rows)]
            use_style = random.random() < 0.5
            style_tag = row["style_tag"] if use_style else None
            prefix = format_prefix(row["final_text"], style_tag=style_tag)
            prompt_ids = tokenizer.encode(prefix, add_special_tokens=False)
            prompt_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            prompt_len = len(prompt_ids)

            model.eval()
            rollout_seqs: list[torch.Tensor] = []
            rewards: list[float] = []
            exact_hits = 0
            human_scores: list[float] = []
            sim_scores: list[float] = []

            with torch.no_grad():
                gen_out = model.generate(
                    input_ids=prompt_t.expand(args.group_size, -1),
                    attention_mask=torch.ones((args.group_size, prompt_len), dtype=torch.long, device=device),
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    eos_token_id=eos_id,
                    pad_token_id=tokenizer.pad_token_id,
                    use_cache=True,
                )

            for g in range(args.group_size):
                comp = gen_out[g, prompt_len:].tolist()
                if eos_id in comp:
                    comp = comp[: comp.index(eos_id)]
                full_clean = torch.tensor([prompt_ids + comp + [eos_id]], dtype=torch.long, device=device)
                v2_text = tokenizer.decode(comp, skip_special_tokens=False)

                rb = score_rollout(
                    v2_text,
                    row["final_text"],
                    discriminator=disc,
                    target_style=style_tag,
                    thresholds=thresholds,
                )
                rollout_seqs.append(full_clean)
                rewards.append(rb.total)
                exact_hits += int(rb.exact_match > 0.5)
                human_scores.append(rb.human_score)
                sim_scores.append(rb.replay_sim)

            r_tensor = torch.tensor(rewards, dtype=torch.float32)
            r_std = float(r_tensor.std().item()) if len(rewards) > 1 else 0.0
            adv = (r_tensor - r_tensor.mean()) / (r_std + 1e-6) if r_std > 1e-4 else torch.zeros_like(r_tensor)

            model.train()
            optimizer.zero_grad(set_to_none=True)
            total_pg_loss = 0.0
            total_kl = 0.0

            for g in range(args.group_size):
                seq = rollout_seqs[g]
                if seq.size(1) <= prompt_len + 1:
                    continue
                with torch.no_grad():
                    if use_adapter_ref:
                        with model.disable_adapter():
                            ref_lp = sequence_token_logprobs(model, seq, prompt_len, device, dtype)
                    else:
                        ref_lp = sequence_token_logprobs(ref_model, seq, prompt_len, device, dtype)
                pol_lp = sequence_token_logprobs(model, seq, prompt_len, device, dtype)

                log_ratio_ref = (ref_lp - pol_lp).clamp(-10.0, 10.0)
                kl_per_tok = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0
                pg_loss = -(adv[g].to(device) * pol_lp).mean()
                kl_loss = kl_per_tok.mean()
                loss = (pg_loss + args.kl_beta * kl_loss) / args.group_size
                loss.backward()

                total_pg_loss += float(pg_loss.item()) / args.group_size
                total_kl += float(kl_loss.item()) / args.group_size

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            mean_r = float(r_tensor.mean().item())
            rec = {
                "step": step,
                "mean_reward": round(mean_r, 4),
                "exact_rate": round(exact_hits / args.group_size, 3),
                "mean_sim": round(sum(sim_scores) / len(sim_scores), 4),
                "mean_human": round(sum(human_scores) / len(human_scores), 4),
                "kl": round(total_kl, 4),
                "pg_loss": round(total_pg_loss, 4),
                "elapsed_s": round(time.time() - t0, 1),
            }
            print(json.dumps(rec), flush=True)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

            if guard.preempted:
                save_resumable(step)
                print(f"[typr-grpo] Clean Spot checkpoint saved at step {step}. Exiting.", flush=True)
                return latest_dir

            if mean_r > best_reward and step >= max(5, args.save_every):
                best_reward = mean_r
                best_dir = args.output_dir / "best"
                save_checkpoint(model, tokenizer, best_dir, {**meta, "grpo_step": step, "best_reward": best_reward})
                sync_to_gcs(best_dir, args.gcs_uri)
            if step % args.save_every == 0:
                save_resumable(step)

    final_dir = args.output_dir / "final"
    save_checkpoint(model, tokenizer, final_dir, {**meta, "grpo_step": args.steps, "best_reward": best_reward})
    save_resumable(args.steps)
    sync_to_gcs(final_dir, args.gcs_uri)
    return final_dir


def main() -> None:
    p = argparse.ArgumentParser(description="Stage-2 GRPO post-training with replay & human-likeness rewards.")
    p.add_argument("--sft-checkpoint", type=Path, required=True)
    p.add_argument("--persona-ckpt", type=Path, default=None, help="WriterPersonaVAE checkpoint for MacroPointerLM")
    p.add_argument("--discriminator", type=Path, default=Path("checkpoints/discriminator/discriminator.pt"))
    p.add_argument("--data-dir", type=Path, default=Path("prepared"))
    p.add_argument("--output-dir", type=Path, default=Path("checkpoints/grpo"))
    p.add_argument("--grpo-lora", action="store_true", help="Train a LoRA adapter for GRPO (zero extra VRAM for ref KL)")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=1600)
    p.add_argument("--min-essay-chars", type=int, default=600)
    p.add_argument("--max-essay-chars", type=int, default=1800)
    p.add_argument("--temperature", type=float, default=1.00)
    p.add_argument("--top-p", type=float, default=0.988)
    p.add_argument("--kl-beta", type=float, default=0.015)
    p.add_argument("--exact-weight", type=float, default=0.35)
    p.add_argument("--sim-weight", type=float, default=1.20)
    p.add_argument("--human-weight", type=float, default=2.40)
    p.add_argument("--trajectory-clean-weight", type=float, default=0.45, help="Penalty for botched mid-doc edits and sentence over-deletes")
    p.add_argument("--macro-quantile-reward", action="store_true", help="Blend train-fitted two-sided human macro quantile-band reward")
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--val-essays", type=int, default=6)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--cleanup-merged-base", action="store_true")
    p.add_argument("--resume", type=str, default="auto")
    p.add_argument("--gcs-uri", type=str, default=None)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dtype", type=str, default="auto")
    p.add_argument("--seed", type=int, default=20261125)
    args = p.parse_args()
    train_grpo(args)


if __name__ == "__main__":
    main()
