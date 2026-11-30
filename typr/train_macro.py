"""Train the Macro Pointer-Generator (MacroPointerLM) on clean hierarchical macro plans.

Default backbone: `openbmb/MiniCPM5-1B` (1B LlamaForCausalLM, 8:1 GQA, 128K context, bf16).
Built for Spot A100 40GB (Google Cloud) & Colab L4/A100 test runs:
  - Catches GCP Spot SIGTERM preemption warnings via PreemptionGuard.
  - Saves resumable `latest/` checkpoints (model + pointer_heads + optimizer + step/RNG).
  - Auto-resumes seamlessly with `--resume auto` and optionally syncs to `--gcs-uri gs://...`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import PreTrainedTokenizerBase

from typr.checkpointing import (
    PreemptionGuard,
    load_trainer_state,
    save_trainer_state,
    sync_from_gcs,
    sync_to_gcs,
)
from typr.codec import SPECIAL_TOKENS, TOK_EOS_EVENTS, TOK_EVENTS
from typr.data import DEFAULT_MODEL_NAME, format_prefix
from typr.hierarchy import decompose_v2
from typr.model import (
    build_model,
    load_trained_model,
    load_v2_tokenizer,
    save_checkpoint,
    select_device,
    select_dtype,
)
from typr.persona import load_persona_vae
from typr.pointer_macro import MacroPointerLM
from typr.style import features_to_vector
from typr.train_sft import LengthBucketBatchSampler, cosine_lr


class MacroProcessDataset(Dataset):
    """Macro-level dataset pairing (essay, continuous persona z) -> clean macro plan."""

    def __init__(
        self,
        parquet_path: Path,
        tokenizer: PreTrainedTokenizerBase,
        latents: np.ndarray,
        *,
        max_seq_len: int = 3072,
        persona_dropout: float = 0.35,
        prompt_dropout: float = 0.75,
        deterministic: bool = False,
        seed: int = 42,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.persona_dropout = persona_dropout
        self.prompt_dropout = prompt_dropout
        self.deterministic = deterministic
        self.seed = seed
        self.eos_id = tokenizer.convert_tokens_to_ids(TOK_EOS_EVENTS)
        assert self.eos_id is not None

        rows = pq.read_table(parquet_path).to_pylist()
        assert len(rows) == len(latents)
        self.items: list[dict[str, Any]] = []
        self.lengths: list[int] = []
        self.dropped = 0

        for row, z in zip(rows, latents):
            hp = decompose_v2(row["events_v2"])
            macro_ids = tokenizer.encode(hp.macro_stream, add_special_tokens=False) + [self.eos_id]
            est_len = row["input_token_count"] + len(macro_ids) + 48
            if est_len > max_seq_len:
                self.dropped += 1
                continue
            self.items.append(
                {
                    "essay_id": row["essay_id"],
                    "final_text": row["final_text"],
                    "prompt": row["prompt"],
                    "macro_ids": macro_ids,
                    "z": z.astype(np.float32),
                }
            )
            self.lengths.append(est_len)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        it = self.items[idx]
        rng = random.Random(self.seed + idx) if self.deterministic else random
        use_prompt = rng.random() >= self.prompt_dropout
        use_persona = rng.random() >= self.persona_dropout

        prefix = format_prefix(it["final_text"], prompt_text=it["prompt"] if use_prompt else None)
        prefix_ids = self.tokenizer.encode(prefix, add_special_tokens=False)
        if len(prefix_ids) + len(it["macro_ids"]) > self.max_seq_len and use_prompt:
            prefix = format_prefix(it["final_text"])
            prefix_ids = self.tokenizer.encode(prefix, add_special_tokens=False)

        input_ids = (prefix_ids + it["macro_ids"])[: self.max_seq_len]
        labels = ([-100] * len(prefix_ids) + it["macro_ids"])[: self.max_seq_len]
        z = it["z"] if use_persona else np.zeros_like(it["z"])
        return {"input_ids": input_ids, "labels": labels, "z": z}


def collate_macro(batch: list[dict[str, Any]], pad_token_id: int) -> dict[str, torch.Tensor]:
    max_len = ((max(len(x["input_ids"]) for x in batch) + 7) // 8) * 8
    input_ids, attention_mask, labels, zs = [], [], [], []
    for x in batch:
        pad = max_len - len(x["input_ids"])
        input_ids.append(x["input_ids"] + [pad_token_id] * pad)
        attention_mask.append([1] * len(x["input_ids"]) + [0] * pad)
        labels.append(x["labels"] + [-100] * pad)
        zs.append(torch.tensor(x["z"], dtype=torch.float32))
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "z": torch.stack(zs),
    }


def save_macro_checkpoint(
    macro_model: MacroPointerLM,
    tokenizer: PreTrainedTokenizerBase,
    out_dir: Path,
    meta: dict[str, Any],
) -> None:
    save_checkpoint(macro_model.backbone, tokenizer, out_dir, meta)
    torch.save(
        {
            "persona_proj": macro_model.persona_proj.state_dict(),
            "ptr_q": macro_model.ptr_q.state_dict(),
            "ptr_k": macro_model.ptr_k.state_dict(),
            "copy_gate": macro_model.copy_gate.state_dict(),
            "config": {
                "latent_dim": macro_model.latent_dim,
                "n_persona_tokens": macro_model.n_persona_tokens,
                "pointer_dim": macro_model.pointer_dim,
                "events_token_id": macro_model.events_token_id,
            },
        },
        out_dir / "pointer_heads.pt",
    )


def _load_macro_for_resume(
    ckpt_dir: Path,
    *,
    device: torch.device,
    dtype: torch.dtype,
    grad_checkpointing: bool,
) -> tuple[MacroPointerLM, PreTrainedTokenizerBase, dict[str, Any]]:
    backbone, tokenizer, meta = load_trained_model(
        ckpt_dir,
        device=device,
        dtype=dtype,
        for_training=True,
        grad_checkpointing=grad_checkpointing,
    )
    ptr_ckpt = torch.load(ckpt_dir / "pointer_heads.pt", map_location=device, weights_only=True)
    macro_model = MacroPointerLM(backbone, **ptr_ckpt["config"]).to(device)
    macro_model.persona_proj.load_state_dict(ptr_ckpt["persona_proj"])
    macro_model.ptr_q.load_state_dict(ptr_ckpt["ptr_q"])
    macro_model.ptr_k.load_state_dict(ptr_ckpt["ptr_k"])
    macro_model.copy_gate.load_state_dict(ptr_ckpt["copy_gate"])
    return macro_model, tokenizer, meta


def train_macro(args: argparse.Namespace) -> Path:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = select_device(args.device)
    dtype = select_dtype(device, args.dtype)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    latest_dir = args.output_dir / "latest"

    # Pull existing checkpoints down from GCS if auto-resuming on a fresh Spot VM
    if args.resume == "auto" and args.gcs_uri and not (latest_dir / "trainer_state.pt").is_file():
        print(f"[typr-macro] Checking GCS {args.gcs_uri} for resumable checkpoints...", flush=True)
        sync_from_gcs(args.gcs_uri, args.output_dir)

    resume_dir: Path | None = None
    if args.resume == "auto" and (latest_dir / "trainer_state.pt").is_file():
        resume_dir = latest_dir
    elif args.resume not in ("none", "auto"):
        resume_dir = Path(args.resume)

    vae, _ = load_persona_vae(args.persona_ckpt, device="cpu")

    if resume_dir is not None:
        print(f"[typr-macro] Resuming from checkpoint {resume_dir}...", flush=True)
        macro_model, tokenizer, meta = _load_macro_for_resume(
            resume_dir,
            device=device,
            dtype=dtype,
            grad_checkpointing=not args.no_grad_checkpointing,
        )
    elif args.init_from and (args.init_from / "typr_meta.json").is_file():
        print(f"[typr-macro] Initializing Stage-1b polish weights from {args.init_from}...", flush=True)
        macro_model, tokenizer, meta = _load_macro_for_resume(
            args.init_from,
            device=device,
            dtype=dtype,
            grad_checkpointing=not args.no_grad_checkpointing,
        )
    else:
        tokenizer = load_v2_tokenizer(args.data_dir / "tokenizer")
        backbone, meta = build_model(
            args.model_name,
            tokenizer,
            device=device,
            dtype=dtype,
            use_lora=not args.full_finetune,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            grad_checkpointing=not args.no_grad_checkpointing,
            trust_remote_code=args.trust_remote_code,
        )
        macro_model = MacroPointerLM(
            backbone,
            latent_dim=vae.latent_dim,
            n_persona_tokens=args.n_persona_tokens,
            pointer_dim=args.pointer_dim,
            events_token_id=tokenizer.convert_tokens_to_ids(TOK_EVENTS),
        ).to(device)
        meta["hierarchical_macro"] = True
        meta["latent_dim"] = vae.latent_dim

    def encode_latents(parquet_path: Path) -> np.ndarray:
        rows = pq.read_table(parquet_path).to_pylist()
        feats = np.stack([features_to_vector(json.loads(r["features_json"])) for r in rows])
        with torch.no_grad():
            mu, _ = vae.encode(torch.tensor(feats, dtype=torch.float32))
        return mu.numpy()

    train_z = encode_latents(args.data_dir / "train.parquet")
    val_z = encode_latents(args.data_dir / "val.parquet")

    train_ds = MacroProcessDataset(
        args.data_dir / "train.parquet",
        tokenizer,
        train_z,
        max_seq_len=args.max_seq_len,
        persona_dropout=args.persona_dropout,
        seed=args.seed,
    )
    val_ds = MacroProcessDataset(
        args.data_dir / "val.parquet",
        tokenizer,
        val_z,
        max_seq_len=args.max_seq_len,
        persona_dropout=0.0,
        prompt_dropout=1.0,
        deterministic=True,
        seed=args.seed + 999,
    )
    if args.max_train_samples:
        train_ds.items = train_ds.items[: args.max_train_samples]
        train_ds.lengths = train_ds.lengths[: args.max_train_samples]
    if args.max_val_samples:
        val_ds.items = val_ds.items[: args.max_val_samples]
        val_ds.lengths = val_ds.lengths[: args.max_val_samples]

    trainable = sum(p.numel() for p in macro_model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in macro_model.parameters())
    print(
        f"[typr-macro] model={meta['base_model']} trainable={trainable:,}/{total:,} ({100*trainable/total:.1f}%) "
        f"train={len(train_ds)} (dropped {train_ds.dropped}), val={len(val_ds)}, device={device} dtype={dtype}",
        flush=True,
    )

    train_sampler = LengthBucketBatchSampler(train_ds.lengths, batch_size=args.batch_size, seed=args.seed)
    val_sampler = LengthBucketBatchSampler(val_ds.lengths, batch_size=args.batch_size, shuffle=False, seed=args.seed)
    collate = lambda b: collate_macro(b, pad_token_id=tokenizer.pad_token_id)
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, collate_fn=collate, num_workers=0)
    val_loader = DataLoader(val_ds, batch_sampler=val_sampler, collate_fn=collate, num_workers=0)

    optimizer = torch.optim.AdamW(
        [p for p in macro_model.parameters() if p.requires_grad],
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )

    start_epoch = 0
    resume_micro = 0
    global_step = 0
    best_val = float("inf")
    if resume_dir is not None:
        st = load_trainer_state(resume_dir, optimizer=optimizer, map_location=device)
        if st is not None:
            start_epoch = int(st["epoch"])
            resume_micro = int(st.get("micro_step", 0))
            global_step = int(st["global_step"])
            best_val = float(st.get("best_metric", float("inf")))
            print(
                f"[typr-macro] Restored step={global_step} epoch={start_epoch} micro={resume_micro} best_val={best_val:.4f}",
                flush=True,
            )

    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    total_steps = args.max_steps if args.max_steps else steps_per_epoch * args.epochs
    warmup_steps = min(args.warmup_steps, max(1, total_steps // 10))

    log_path = args.output_dir / "train_log.jsonl"
    ctrl_mask = torch.zeros(len(tokenizer), dtype=torch.bool, device=device)
    for tok in SPECIAL_TOKENS:
        tid = tokenizer.convert_tokens_to_ids(tok)
        if tid is not None and 0 <= tid < len(tokenizer):
            ctrl_mask[tid] = True
    optimizer.zero_grad(set_to_none=True)
    t0 = time.time()

    def save_resumable(ep: int, mstep: int) -> None:
        save_macro_checkpoint(
            macro_model,
            tokenizer,
            latest_dir,
            {**meta, "best_val_nll": best_val, "step": global_step, "epoch": ep},
        )
        save_trainer_state(
            latest_dir,
            optimizer=optimizer,
            epoch=ep,
            global_step=global_step,
            micro_step=mstep,
            best_metric=best_val,
        )
        sync_to_gcs(latest_dir, args.gcs_uri)

    with PreemptionGuard() as guard:
        for epoch in range(start_epoch, args.epochs):
            train_sampler.set_epoch(epoch)
            macro_model.train()
            accum_loss = 0.0
            accum_gate = 0.0
            accum_n = 0

            for micro_step, batch in enumerate(train_loader, start=1):
                if epoch == start_epoch and micro_step <= resume_micro:
                    continue
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                z = batch["z"].to(device)

                with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type != "cpu"):
                    loss, mean_gate, _ = macro_model.forward_loss(
                        input_ids,
                        attention_mask,
                        labels,
                        z=z,
                        control_token_mask=ctrl_mask if args.control_loss_weight != 1.0 else None,
                        control_loss_weight=args.control_loss_weight,
                    )

                (loss / args.grad_accum).backward()
                accum_loss += float(loss.item())
                accum_gate += mean_gate
                accum_n += 1

                if (micro_step % args.grad_accum != 0) and (micro_step != len(train_loader)):
                    continue

                lr = cosine_lr(global_step, total_steps, warmup_steps, args.lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr
                torch.nn.utils.clip_grad_norm_(macro_model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % args.log_every == 0 or global_step == 1:
                    rec = {
                        "step": global_step,
                        "epoch": round(epoch + micro_step / len(train_loader), 3),
                        "train_nll": round(accum_loss / accum_n, 4),
                        "mean_copy_gate": round(accum_gate / accum_n, 4),
                        "lr": round(lr, 7),
                        "elapsed_s": round(time.time() - t0, 1),
                    }
                    print(json.dumps(rec), flush=True)
                    with log_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                accum_loss = accum_gate = 0.0
                accum_n = 0

                if guard.preempted:
                    save_resumable(epoch, micro_step)
                    print(f"[typr-macro] Clean Spot checkpoint saved at step {global_step}. Exiting.", flush=True)
                    return latest_dir

                if args.save_every and global_step % args.save_every == 0:
                    save_resumable(epoch, micro_step)

                if global_step % args.eval_every == 0 or global_step == total_steps:
                    macro_model.eval()
                    val_sum = 0.0
                    val_toks = 0
                    with torch.no_grad():
                        for vb in val_loader:
                            v_ids = vb["input_ids"].to(device)
                            v_mask = vb["attention_mask"].to(device)
                            v_lbl = vb["labels"].to(device)
                            v_z = vb["z"].to(device)
                            with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type != "cpu"):
                                v_loss, _, n_val_tok = macro_model.forward_loss(v_ids, v_mask, v_lbl, z=v_z)
                                val_sum += float(v_loss.item()) * n_val_tok
                                val_toks += n_val_tok
                    val_nll = val_sum / max(1, val_toks)
                    val_rec = {
                        "step": global_step,
                        "val_nll": round(val_nll, 4),
                        "val_ppl": round(math.exp(min(20.0, val_nll)), 3),
                    }
                    print("[typr-macro]", json.dumps(val_rec), flush=True)
                    with log_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(val_rec) + "\n")
                    if val_nll < best_val:
                        best_val = val_nll
                        best_dir = args.output_dir / "best"
                        save_macro_checkpoint(
                            macro_model,
                            tokenizer,
                            best_dir,
                            {**meta, "best_val_nll": best_val, "step": global_step},
                        )
                        sync_to_gcs(best_dir, args.gcs_uri)
                    macro_model.train()

                if args.max_steps and global_step >= args.max_steps:
                    break
            resume_micro = 0
            if args.max_steps and global_step >= args.max_steps:
                break

    final_dir = args.output_dir / "final"
    save_macro_checkpoint(
        macro_model, tokenizer, final_dir, {**meta, "best_val_nll": best_val, "step": global_step}
    )
    save_resumable(args.epochs, 0)
    sync_to_gcs(final_dir, args.gcs_uri)
    return args.output_dir / "best"


def main() -> None:
    p = argparse.ArgumentParser(description="Train Macro Pointer-Generator (MacroPointerLM).")
    p.add_argument("--data-dir", type=Path, default=Path("prepared"))
    p.add_argument("--persona-ckpt", type=Path, default=Path("checkpoints/motor/persona_vae.pt"))
    p.add_argument("--output-dir", type=Path, default=Path("checkpoints/macro"))
    p.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--full-finetune", action="store_true", help="Full parameter fine-tune (recommended on A100 40GB)")
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--n-persona-tokens", type=int, default=4)
    p.add_argument("--pointer-dim", type=int, default=128)
    p.add_argument("--max-seq-len", type=int, default=3072)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--lr", type=float, default=3e-5, help="3e-5 for --full-finetune, ~2e-4 for LoRA")
    p.add_argument("--warmup-steps", type=int, default=40)
    p.add_argument("--persona-dropout", type=float, default=0.35)
    p.add_argument("--control-loss-weight", type=float, default=1.0, help="Upweight Codec v2 control tokens during macro SFT")
    p.add_argument("--init-from", type=Path, default=None, help="Optional existing MacroPointerLM checkpoint to polish with fresh optimizer/schedule")
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=50, help="Spot-safe resumable checkpoint interval")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--resume", type=str, default="auto", help="'auto', 'none', or path to checkpoint dir")
    p.add_argument("--gcs-uri", type=str, default=None, help="Optional gs://bucket/path for Spot checkpoint sync")
    p.add_argument("--max-train-samples", type=int, default=0)
    p.add_argument("--max-val-samples", type=int, default=0)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dtype", type=str, default="auto")
    p.add_argument("--no-grad-checkpointing", action="store_true")
    p.add_argument("--seed", type=int, default=20261125)
    args = p.parse_args()
    train_macro(args)


if __name__ == "__main__":
    main()
