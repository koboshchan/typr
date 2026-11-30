"""Exact-by-Construction GRPO for RevPointerNet (TyprNet v4).

Unlike v1-v3 GRPO where every rollout risked breaking replay fidelity (causing RL to kill
mid-doc edits and jumps), EVERY rollout of RevPointerNet + CharOldTextNet is mathematically
guaranteed 100.000% exact by construction!

Therefore, 100% of the GRPO policy gradient optimizes genuine human behavioral alignment:
  - Hardened 30-dim Neural HumanDiscriminator (trained on real KLiCKe vs. v4 SFT rollouts),
  - 14-axis empirical MacroQuantileScorer (matching full human quantile distributions on
    mid_doc_edit_frac, jumps_per_1kc, small_moves_per_1kc, sels_per_100c, del_len_mean,
    edits_per_100c, typed_to_final_ratio, pauses_per_100c, burst_len_mean, wait spectrum),
  - KL regularization back to the SFT RevPointerNet reference policy.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from typr.discriminator import load_discriminator
from typr.hierarchy import recompose_v2
from typr.model import select_device
from typr.motor_net import load_motor_net
from typr.old_text_lm import load_old_text_net
from typr.pause_net import load_pause_net
from typr.persona import load_persona_vae
from typr.rev_codec import (
    DEL_MODE_TO_ID,
    NAV_KIND_TO_ID,
    REV_ACTION_TO_ID,
    RevStep,
    compile_reverse_steps,
    decompose_no_wait_stream,
    strip_waits_with_targets,
)
from typr.rev_pointer import (
    MAX_TAIL_PEEL,
    PREV_ACT_START,
    RevPointerNet,
    collate_rev_batch,
    featurize_doc_state,
    load_rev_pointer,
    save_rev_pointer,
)
from typr.rewards import MacroQuantileScorer
from typr.style import extract_behavioral_features


def _rollout_with_records(
    rev_net: RevPointerNet,
    old_text_net: Any,
    final_text: str,
    z: torch.Tensor,
    *,
    temperature: float = 1.0,
    old_text_temp: float = 0.95,
    max_steps: int = 160,
) -> tuple[str, list[dict[str, Any]]]:
    """Roll out one 100%-exact reverse trajectory (no grad) and record every state/action for GRPO."""
    doc = final_text
    orig_len = len(final_text)
    cursor = orig_len
    prev_act = PREV_ACT_START
    no_shrink = 0
    total_old = 0
    mid_done = 0
    jumps_done = 0
    rev_steps: list[RevStep] = []
    records: list[dict[str, Any]] = []

    step_budget = min(max_steps, max(40, int(orig_len / 14) + 36))

    with torch.no_grad():
        for step_idx in range(step_budget):
            if len(doc) == 0:
                break
            rem = step_budget - step_idx
            force_shrink = (
                no_shrink >= 6
                or total_old > orig_len * 0.9
                or rem <= max(4, (len(doc) // MAX_TAIL_PEEL) + 2)
            )
            step, lp = rev_net.sample_step(
                doc,
                cursor,
                z,
                orig_len=orig_len,
                step_idx=step_idx,
                prev_action_id=prev_act,
                no_shrink_steps=no_shrink,
                total_old_chars=total_old,
                mid_edits_done=mid_done,
                jumps_done=jumps_done,
                temperature=temperature,
                force_shrink=force_shrink,
                allow_paste=False,
                return_logprob=True,
            )

            f = featurize_doc_state(
                doc,
                cursor,
                orig_len=orig_len,
                step_idx=step_idx,
                prev_action_id=prev_act,
                no_shrink_steps=no_shrink,
                total_old_chars=total_old,
                mid_edits_done=mid_done,
                jumps_done=jumps_done,
            )

            if step.action in ("END_DELETE", "MID_EDIT"):
                left_ctx = doc[max(0, step.start - 96) : step.start]
                new_span = doc[step.start : step.end]
                right_ctx = doc[step.end : min(len(doc), step.end + 48)]
                step.old_text = old_text_net.generate_old_text(
                    left_ctx,
                    new_span,
                    right_ctx,
                    del_mode=step.del_mode,
                    is_mid_doc=(step.action == "MID_EDIT"),
                    z=z,
                    temperature=old_text_temp,
                )
                total_old += len(step.old_text)
                if step.action == "MID_EDIT":
                    mid_done += 1

            if step.nav_kind in ("AT", "BEFORE", "JUMP_START", "JUMP_END"):
                jumps_done += 1

            old_len = len(doc)
            new_doc, next_cur = step.undo(doc)
            next_cur = max(0, min(len(new_doc), next_cur))
            step.prev_cursor = next_cur
            rev_steps.append(step)

            f["z"] = z[0].detach().cpu().numpy().astype(np.float32)
            f["t_act"] = np.int64(REV_ACTION_TO_ID[step.action])
            f["t_del"] = np.int64(DEL_MODE_TO_ID.get(step.del_mode, 0))
            f["t_nav"] = np.int64(NAV_KIND_TO_ID.get(step.nav_kind, 0))
            f["t_start"] = np.int64(min(old_len, step.start))
            f["t_end"] = np.int64(min(old_len, step.end))
            f["t_prev"] = np.int64(min(old_len, step.prev_cursor))
            f["old_lp"] = float(lp.item()) if lp is not None else 0.0
            records.append(f)

            no_shrink = 0 if len(new_doc) < old_len else no_shrink + 1
            doc = new_doc
            cursor = next_cur
            prev_act = REV_ACTION_TO_ID[step.action]

    if doc:
        rev_steps.append(
            RevStep(
                action="DRAFT_TAIL",
                start=0,
                end=len(doc),
                old_text="",
                del_mode="NONE",
                nav_kind="NONE",
                prev_cursor=0,
                post_cursor=len(doc),
            )
        )

    macro_stream = compile_reverse_steps(final_text, rev_steps)
    return macro_stream, records


def _sequence_step_logprobs(model: RevPointerNet, b: dict[str, torch.Tensor]) -> torch.Tensor:
    """Compute exact per-step joint policy log-probabilities [B] for recorded actions."""
    h, g = model.encode_doc(
        b["left_ch"],
        b["right_ch"],
        b["pos_feats"],
        b["valid_mask"],
        b["cursor"],
        b["doc_len"],
        b["prev_act"],
        b["state_vec"],
        b["z"],
    )
    out = model.forward_step_logits(
        h, g, b["valid_mask"], b["t_act"], b["t_del"], b["t_nav"], b["t_start"]
    )
    bsz = b["t_act"].size(0)
    idx = torch.arange(bsz, device=h.device)

    lp = F.log_softmax(out["act_logits"], dim=-1)[idx, b["t_act"]]

    has_del = (b["t_act"] == REV_ACTION_TO_ID["END_DELETE"]) | (b["t_act"] == REV_ACTION_TO_ID["MID_EDIT"])
    lp_del = F.log_softmax(out["del_logits"], dim=-1)[idx, b["t_del"]]
    lp = lp + torch.where(has_del, lp_del, torch.zeros_like(lp))

    lp = lp + F.log_softmax(out["nav_logits"], dim=-1)[idx, b["t_nav"]]
    lp = lp + F.log_softmax(out["start_logits"], dim=-1)[idx, b["t_start"]]

    has_end = (
        (b["t_act"] == REV_ACTION_TO_ID["MID_INSERT"])
        | (b["t_act"] == REV_ACTION_TO_ID["MID_EDIT"])
        | (b["t_act"] == REV_ACTION_TO_ID["PASTE_SPAN"])
    )
    lp_end = F.log_softmax(out["end_logits"], dim=-1)[idx, b["t_end"]]
    lp = lp + torch.where(has_end, lp_end, torch.zeros_like(lp))

    has_prev = (b["t_nav"] != 0) & (b["t_act"] != REV_ACTION_TO_ID["NAV_ONLY"])
    lp_prev = F.log_softmax(out["prev_logits"], dim=-1)[idx, b["t_prev"]]
    lp = lp + torch.where(has_prev, lp_prev, torch.zeros_like(lp))
    return lp


def train_rev_grpo(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    device = select_device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_table = pq.read_table(Path(args.data_dir) / "train.parquet")
    val_table = pq.read_table(Path(args.data_dir) / "val.parquet")
    train_essays = [t.rstrip() for t in train_table["final_text"].to_pylist() if 200 <= len(t) <= 2400]
    val_essays = [t.rstrip() for t in val_table["final_text"].to_pylist() if 200 <= len(t) <= 2400][:16]

    policy = load_rev_pointer(args.rev_ckpt, device=device)
    ref_policy = copy.deepcopy(policy).eval()
    for p in ref_policy.parameters():
        p.requires_grad_(False)

    old_text_net = load_old_text_net(args.old_text_ckpt, device=device)
    pause_net = load_pause_net(args.pause_ckpt, device=device)
    typo_motor = load_motor_net(Path(args.typo_motor_ckpt), device="cpu") if args.typo_motor_ckpt else None
    vae, emp_z = load_persona_vae(Path(args.persona_ckpt), device="cpu")
    disc = None
    if args.discriminator_ckpt:
        dp = Path(args.discriminator_ckpt)
        if dp.is_dir():
            dp = dp / "discriminator.pt"
        disc = load_discriminator(dp, device="cpu")

    # Fit 14-axis Quantile Scorer on real train trajectories (macro or full mode)
    if args.macro_reward:
        q_scorer = MacroQuantileScorer.fit_from_rows(train_table.to_pylist(), max_rows=800)
        # Also compute real KLiCKe upper-central [q42, q78] bands on deletion richness axes so GRPO
        # doesn't park lazily at the bottom quartile (q25 ~ 5.5 del_chars/100c vs human mean 16.4!)
        from typr.hierarchy import decompose_v2 as _dec_v2
        _rows_sub = train_table.to_pylist()[:: max(1, train_table.num_rows // 800)]
        _mac_feats = [
            extract_behavioral_features(_dec_v2(r["events_v2"]).macro_stream, r["final_text"], soft_anchor=True)
            for r in _rows_sub
        ]
    else:
        _mac_feats = [json.loads(fj) for fj in train_table["features_json"].to_pylist()]
        q_scorer = MacroQuantileScorer.fit_from_feature_dicts(_mac_feats)

    del_center_bands: dict[str, tuple[float, float, float, bool]] = {}
    for _ax, _use_log in (
        ("del_chars_per_100c", True),
        ("edits_per_100c", True),
        ("typed_to_final_ratio", False),
        ("del_len_mean", True),
    ):
        _raw = np.array([f[_ax] for f in _mac_feats], dtype=np.float64)
        _arr = np.log1p(np.maximum(_raw, 0.0)) if _use_log else _raw
        _qlo, _qhi = np.quantile(_arr, [0.42, 0.78])
        _sc = float(max(0.5 * (_qhi - _qlo), 0.05))
        del_center_bands[_ax] = (float(_qlo), float(_qhi), _sc, _use_log)

    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-3)
    rng = np.random.default_rng(args.seed)
    log_path = out_dir / "rev_grpo_log.jsonl"
    best_val_reward = -1e9
    t0 = time.time()

    def expand_and_score(macro_nw: str, target: str, z: torch.Tensor) -> tuple[float, float, float, dict[str, float]]:
        if typo_motor is not None and not args.skip_motor_in_grpo:
            cm, segs = decompose_no_wait_stream(macro_nw, soft_anchor=True)
            z_cpu = z.detach().cpu()
            ex = [
                strip_waits_with_targets(
                    typo_motor.generate_segment(s.clean_text, z_cpu, temperature=1.0, top_p=1.0, enforce_exact=True, raw_sampling=True)
                )[0]
                for s in segs
            ]
            no_wait = recompose_v2(cm, ex)
        else:
            no_wait = macro_nw
        full_v2 = pause_net.add_pauses_to_stream(no_wait, z, temperature=1.0, soft_anchor=True)
        if args.macro_reward:
            from typr.hierarchy import decompose_v2
            eval_stream = decompose_v2(full_v2, soft_anchor=True).macro_stream
        else:
            eval_stream = full_v2
        feats = extract_behavioral_features(eval_stream, target, soft_anchor=True)
        d_score = float(disc.score_stream(eval_stream, target, soft_anchor=True)) if disc is not None else 0.5
        q_score = float(q_scorer.score_features(feats))

        # Optional targeted two-sided band rewards (fitted strictly on train.parquet quantiles!)
        def _axis_band(axis: str) -> float:
            lo, hi, scale, use_log = q_scorer.bands[axis]
            v = float(feats[axis])
            x = float(np.log1p(max(0.0, v))) if use_log else v
            if lo <= x <= hi:
                return 1.0
            dist = (lo - x) if x < lo else (x - hi)
            return float(np.exp(-((dist / scale) ** 2)))

        def _custom_band(bands_dict: dict[str, tuple[float, float, float, bool]], axis: str) -> float:
            lo, hi, scale, use_log = bands_dict[axis]
            v = float(feats[axis])
            x = float(np.log1p(max(0.0, v))) if use_log else v
            if lo <= x <= hi:
                return 1.0
            dist = (lo - x) if x < lo else (x - hi)
            return float(np.exp(-((dist / scale) ** 2)))

        smv_r = _axis_band("small_moves_per_1kc") if args.smv_weight > 0 else 0.0
        jmp_r = _axis_band("jumps_per_1kc") if args.jumps_weight > 0 else 0.0
        del_r = (
            0.35 * _custom_band(del_center_bands, "del_chars_per_100c")
            + 0.30 * _custom_band(del_center_bands, "edits_per_100c")
            + 0.20 * _custom_band(del_center_bands, "typed_to_final_ratio")
            + 0.15 * _custom_band(del_center_bands, "del_len_mean")
            if args.del_weight > 0
            else 0.0
        )
        # Extra linear penalty for small_moves excess above smv_thresh so RL pulls mean cleanly to human ~6.9
        smv_excess_pen = (
            max(0.0, (feats["small_moves_per_1kc"] - args.smv_thresh) / 12.0)
            if args.smv_weight > 0
            else 0.0
        )

        # Direct multi-axis composite reward (fidelity is ALREADY 100.0% exact by construction!)
        reward = (
            0.55 * d_score
            + 0.45 * q_score
            + args.smv_weight * (smv_r - 0.6 * smv_excess_pen)
            + args.jumps_weight * jmp_r
            + args.del_weight * del_r
        )
        return reward, d_score, q_score, feats

    for step in range(1, args.steps + 1):
        s_t0 = time.time()
        essay = train_essays[int(rng.integers(0, len(train_essays)))]
        z_idx = int(rng.integers(0, len(emp_z)))
        z = emp_z[z_idx : z_idx + 1]

        policy.eval()
        group_recs: list[list[dict[str, Any]]] = []
        rewards: list[float] = []
        d_scores: list[float] = []
        q_scores: list[float] = []
        mid_fracs: list[float] = []
        jumps_list: list[float] = []

        for _ in range(args.group_size):
            macro_nw, recs = _rollout_with_records(
                policy, old_text_net, essay, z, temperature=args.temperature, max_steps=args.max_rollout_steps
            )
            r, ds, qs, f = expand_and_score(macro_nw, essay, z)
            group_recs.append(recs)
            rewards.append(r)
            d_scores.append(ds)
            q_scores.append(qs)
            mid_fracs.append(f["mid_doc_edit_frac"])
            jumps_list.append(f["jumps_per_1kc"])

        r_arr = np.array(rewards, dtype=np.float32)
        advs = (r_arr - r_arr.mean()) / (r_arr.std() + 1e-4)

        # Clipped GRPO policy update over all recorded backward transitions in this group
        policy.train()
        opt.zero_grad(set_to_none=True)
        total_pg = 0.0
        total_kl = 0.0
        n_chunks = 0

        for recs, adv in zip(group_recs, advs):
            if not recs or abs(float(adv)) < 1e-4:
                continue
            # Process trajectory steps in mini-batches of 16 to keep VRAM tiny
            for lo in range(0, len(recs), 16):
                chunk = recs[lo : lo + 16]
                b = {k: v.to(device) for k, v in collate_rev_batch(chunk).items()}
                new_lp = _sequence_step_logprobs(policy, b)
                with torch.no_grad():
                    ref_lp = _sequence_step_logprobs(ref_policy, b)
                    old_lp = new_lp.detach()
                ratio = torch.exp((new_lp - old_lp).clamp(-4.0, 4.0))
                adv_t = torch.full_like(ratio, float(adv))
                surr1 = ratio * adv_t
                surr2 = ratio.clamp(1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv_t
                pg_loss = -torch.min(surr1, surr2).mean()
                kl = (new_lp - ref_lp).pow(2).mean() * 0.5
                loss = (pg_loss + args.kl_coef * kl) / max(1, args.group_size)
                loss.backward()
                total_pg += float(pg_loss.item())
                total_kl += float(kl.item())
                n_chunks += 1

        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()

        rec: dict[str, Any] = {
            "step": step,
            "mean_reward": round(float(r_arr.mean()), 4),
            "std_reward": round(float(r_arr.std()), 4),
            "mean_disc": round(float(np.mean(d_scores)), 4),
            "mean_qscore": round(float(np.mean(q_scores)), 4),
            "mean_mid_doc": round(float(np.mean(mid_fracs)), 3),
            "mean_jumps1k": round(float(np.mean(jumps_list)), 2),
            "kl": round(total_kl / max(1, n_chunks), 4),
            "step_s": round(time.time() - s_t0, 1),
            "elapsed_s": round(time.time() - t0, 1),
        }

        if step % args.eval_every == 0 or step == args.steps:
            policy.eval()
            vr, vd, vq, vmid, vj, vsmv, vp, vdc, ved = [], [], [], [], [], [], [], [], []
            for vi, ve in enumerate(val_essays):
                vz = emp_z[(vi * 37) % len(emp_z) : (vi * 37) % len(emp_z) + 1]
                macro_nw, _ = _rollout_with_records(policy, old_text_net, ve, vz, temperature=1.0)
                r, ds, qs, f = expand_and_score(macro_nw, ve, vz)
                vr.append(r)
                vd.append(ds)
                vq.append(qs)
                vmid.append(f["mid_doc_edit_frac"])
                vj.append(f["jumps_per_1kc"])
                vsmv.append(f["small_moves_per_1kc"])
                vp.append(f["pauses_per_100c"])
                vdc.append(f["del_chars_per_100c"])
                ved.append(f["edits_per_100c"])
            rec["val_reward"] = round(float(np.mean(vr)), 4)
            rec["val_disc"] = round(float(np.mean(vd)), 4)
            rec["val_qscore"] = round(float(np.mean(vq)), 4)
            rec["val_mid_doc"] = round(float(np.mean(vmid)), 3)
            rec["val_jumps1k"] = round(float(np.mean(vj)), 2)
            rec["val_smv1k"] = round(float(np.mean(vsmv)), 2)
            rec["val_del_chars100"] = round(float(np.mean(vdc)), 2)
            rec["val_edits100"] = round(float(np.mean(ved)), 2)
            rec["val_pauses100"] = round(float(np.mean(vp)), 2)
            if rec["val_reward"] > best_val_reward:
                best_val_reward = rec["val_reward"]
                save_rev_pointer(policy, out_dir / "best" / "rev_pointer.pt", {"step": step, **rec})

        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)

    save_rev_pointer(policy, out_dir / "final" / "rev_pointer.pt", {"step": args.steps, "best_val_reward": best_val_reward})


def main() -> None:
    p = argparse.ArgumentParser(description="Exact-by-Construction GRPO for TyprNet v4 RevPointerNet.")
    p.add_argument("--data-dir", default="prepared")
    p.add_argument("--rev-ckpt", type=Path, required=True)
    p.add_argument("--old-text-ckpt", type=Path, required=True)
    p.add_argument("--pause-ckpt", type=Path, required=True)
    p.add_argument("--persona-ckpt", type=Path, default=Path("checkpoints/minicpm5_1b_l4/motor_v2/persona_vae.pt"))
    p.add_argument("--typo-motor-ckpt", type=Path, default=None)
    p.add_argument("--discriminator-ckpt", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=Path("checkpoints/v4/rev_grpo"))
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--group-size", type=int, default=6)
    p.add_argument("--eval-every", type=int, default=15)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--kl-coef", type=float, default=0.04)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-rollout-steps", type=int, default=160)
    p.add_argument("--skip-motor-in-grpo", action="store_true")
    p.add_argument("--macro-reward", action="store_true", help="Score rollouts in macro space against macro critic & quantile bands (15x faster!)")
    p.add_argument("--smv-weight", type=float, default=0.0, help="Targeted two-sided band + excess penalty weight on small_moves_per_1kc")
    p.add_argument("--smv-thresh", type=float, default=10.0, help="Excess linear penalty threshold for small_moves_per_1kc")
    p.add_argument("--jumps-weight", type=float, default=0.0, help="Targeted two-sided band anchor weight on jumps_per_1kc")
    p.add_argument("--del-weight", type=float, default=0.0, help="Targeted two-sided band weight on del_chars_per_100c + typed_to_final_ratio")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    train_rev_grpo(args)


if __name__ == "__main__":
    main()
