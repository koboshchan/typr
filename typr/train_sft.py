"""Stage 1: Supervised Fine-Tuning (SFT) trainer for typr.

Features:
- Prefix loss masking (supervises ONLY <EVENTS> ... <EOS_EVENTS>).
- Stochastic <STYLE> and <PROMPT> dropout so inference works both unconditionally and style-steered.
- Length-bucketed batch sampling to minimize padding waste (~1.7x faster throughput).
- Separate tracking of text-token NLL vs. control-token NLL (pauses/edits/jumps).
- Auto-supports CUDA (bf16), Apple Silicon MPS (bf16), and CPU (fp32).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Iterator

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler

from typr.checkpointing import (
    PreemptionGuard,
    load_trainer_state,
    save_trainer_state,
    sync_from_gcs,
    sync_to_gcs,
)
from typr.codec import SPECIAL_TOKENS
from typr.data import DEFAULT_MODEL_NAME, WritingProcessDataset, collate_causal_batch
from typr.model import (
    build_model,
    load_trained_model,
    load_v2_tokenizer,
    save_checkpoint,
    select_device,
    select_dtype,
)


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Group similar-length sequences with random bucket jitter to cut padding waste."""

    def __init__(
        self,
        lengths: list[int],
        batch_size: int,
        *,
        mega_batch_mult: int = 32,
        shuffle: bool = True,
        seed: int = 42,
    ) -> None:
        self.lengths = lengths
        self.batch_size = batch_size
        self.mega_batch_size = max(batch_size, batch_size * mega_batch_mult)
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[list[int]]:
        n = len(self.lengths)
        indices = list(range(n))
        rng = random.Random(self.seed + self.epoch)
        if self.shuffle:
            rng.shuffle(indices)

        batches: list[list[int]] = []
        for start in range(0, n, self.mega_batch_size):
            chunk = indices[start : start + self.mega_batch_size]
            chunk.sort(key=lambda i: self.lengths[i], reverse=True)
            for b_start in range(0, len(chunk), self.batch_size):
                batches.append(chunk[b_start : b_start + self.batch_size])

        if self.shuffle:
            rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)


def compute_split_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    control_token_mask: torch.Tensor,
    control_loss_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Causal shifted cross-entropy with separate diagnostics for text vs. control tokens."""
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    vocab_size = shift_logits.size(-1)
    per_tok = F.cross_entropy(
        shift_logits.view(-1, vocab_size),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="none",
    ).view_as(shift_labels)

    valid = shift_labels != -100
    safe_labels = shift_labels.clamp(min=0)
    is_ctrl = valid & control_token_mask[safe_labels]
    is_text = valid & (~is_ctrl)

    if control_loss_weight != 1.0:
        weights = torch.where(is_ctrl, control_loss_weight, 1.0) * valid.float()
        loss = (per_tok * weights).sum() / weights.sum().clamp(min=1.0)
    else:
        loss = per_tok[valid].mean()

    with torch.no_grad():
        n_valid = int(valid.sum().item())
        n_ctrl = int(is_ctrl.sum().item())
        n_text = int(is_text.sum().item())
        metrics = {
            "loss": float(per_tok[valid].mean().item()) if n_valid else 0.0,
            "ctrl_loss": float(per_tok[is_ctrl].mean().item()) if n_ctrl else 0.0,
            "text_loss": float(per_tok[is_text].mean().item()) if n_text else 0.0,
            "n_tokens": n_valid,
            "n_ctrl": n_ctrl,
            "n_text": n_text,
        }
    return loss, metrics


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    dtype: torch.dtype,
    control_token_mask: torch.Tensor,
) -> dict[str, float]:
    model.eval()
    tot_loss = 0.0
    tot_ctrl = 0.0
    tot_text = 0.0
    n_tok = 0
    n_ctrl = 0
    n_text = 0

    for batch in val_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type != "cpu"):
            out = model(input_ids=input_ids, attention_mask=attention_mask)
            _, m = compute_split_loss(out.logits, labels, control_token_mask, control_loss_weight=1.0)
        tot_loss += m["loss"] * m["n_tokens"]
        tot_ctrl += m["ctrl_loss"] * m["n_ctrl"]
        tot_text += m["text_loss"] * m["n_text"]
        n_tok += m["n_tokens"]
        n_ctrl += m["n_ctrl"]
        n_text += m["n_text"]

    model.train()
    mean_loss = tot_loss / max(1, n_tok)
    mean_ctrl = tot_ctrl / max(1, n_ctrl)
    mean_text = tot_text / max(1, n_text)
    return {
        "val_loss": mean_loss,
        "val_ppl": math.exp(min(20.0, mean_loss)),
        "val_ctrl_loss": mean_ctrl,
        "val_text_loss": mean_text,
    }


def cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return max_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def train_sft(args: argparse.Namespace) -> Path:
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = select_device(args.device)
    dtype = select_dtype(device, args.dtype)
    print(f"[typr-sft] device={device} dtype={dtype} model={args.model_name} lora={not args.full_finetune}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    latest_dir = args.output_dir / "latest"
    if args.resume == "auto" and args.gcs_uri and not (latest_dir / "trainer_state.pt").is_file():
        sync_from_gcs(args.gcs_uri, args.output_dir)
    resume_dir = latest_dir if (args.resume == "auto" and (latest_dir / "trainer_state.pt").is_file()) else None

    if resume_dir is not None:
        print(f"[typr-sft] Resuming from {resume_dir}...", flush=True)
        model, tokenizer, meta = load_trained_model(
            resume_dir,
            device=device,
            dtype=dtype,
            for_training=True,
            grad_checkpointing=not args.no_grad_checkpointing,
        )
    else:
        tokenizer = load_v2_tokenizer(args.data_dir / "tokenizer")
        model, meta = build_model(
            args.model_name,
            tokenizer,
            device=device,
            dtype=dtype,
            use_lora=not args.full_finetune,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            grad_checkpointing=not args.no_grad_checkpointing,
        )

    train_ds = WritingProcessDataset(
        args.data_dir / "train.parquet",
        tokenizer,
        max_seq_len=args.max_seq_len,
        style_dropout=args.style_dropout,
        prompt_dropout=args.prompt_dropout,
        deterministic=False,
        seed=args.seed,
    )
    val_ds = WritingProcessDataset(
        args.data_dir / "val.parquet",
        tokenizer,
        max_seq_len=args.max_seq_len,
        style_dropout=0.5,
        prompt_dropout=1.0,  # Evaluate pure final_text (+ optional style) generalization
        deterministic=True,
        seed=args.seed + 999,
    )
    if args.max_train_samples:
        train_ds.rows = train_ds.rows[: args.max_train_samples]
    if args.max_val_samples:
        val_ds.rows = val_ds.rows[: args.max_val_samples]

    print(
        f"[typr-sft] train={len(train_ds)} (dropped {train_ds.dropped_for_length} > {args.max_seq_len}), "
        f"val={len(val_ds)}"
    )

    train_sampler = LengthBucketBatchSampler(
        [r["total_token_count"] for r in train_ds.rows],
        batch_size=args.batch_size,
        shuffle=True,
        seed=args.seed,
    )
    val_sampler = LengthBucketBatchSampler(
        [r["total_token_count"] for r in val_ds.rows],
        batch_size=args.batch_size,
        shuffle=False,
        seed=args.seed,
    )
    collate = lambda b: collate_causal_batch(b, pad_token_id=tokenizer.pad_token_id)
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, collate_fn=collate, num_workers=0)
    val_loader = DataLoader(val_ds, batch_sampler=val_sampler, collate_fn=collate, num_workers=0)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[typr-sft] trainable params: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.2f}%)")

    # Build boolean mask over vocab identifying Codec v2 control tokens
    ctrl_mask = torch.zeros(len(tokenizer), dtype=torch.bool, device=device)
    for t in SPECIAL_TOKENS:
        ctrl_mask[tokenizer.convert_tokens_to_ids(t)] = True

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )

    start_epoch = 0
    resume_micro = 0
    global_step = 0
    best_val_loss = float("inf")
    if resume_dir is not None:
        st = load_trainer_state(resume_dir, optimizer=optimizer, map_location=device)
        if st is not None:
            start_epoch = int(st["epoch"])
            resume_micro = int(st.get("micro_step", 0))
            global_step = int(st["global_step"])
            best_val_loss = float(st.get("best_metric", float("inf")))
            print(f"[typr-sft] Restored step={global_step} epoch={start_epoch} best_val={best_val_loss:.4f}", flush=True)

    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    total_steps = args.max_steps if args.max_steps else steps_per_epoch * args.epochs
    warmup_steps = min(args.warmup_steps, max(1, total_steps // 10))

    log_path = args.output_dir / "train_log.jsonl"
    optimizer.zero_grad(set_to_none=True)

    def save_resumable(ep: int, mstep: int) -> None:
        save_checkpoint(model, tokenizer, latest_dir, {**meta, "step": global_step, "best_val_loss": best_val_loss})
        save_trainer_state(
            latest_dir,
            optimizer=optimizer,
            epoch=ep,
            global_step=global_step,
            micro_step=mstep,
            best_metric=best_val_loss,
        )
        sync_to_gcs(latest_dir, args.gcs_uri)

    model.train()
    t_start = time.time()
    accum_loss = 0.0
    accum_ctrl = 0.0
    accum_text = 0.0
    accum_batches = 0

    with PreemptionGuard() as guard:
        for epoch in range(start_epoch, args.epochs):
            train_sampler.set_epoch(epoch)
            for micro_step, batch in enumerate(train_loader, start=1):
                if epoch == start_epoch and micro_step <= resume_micro:
                    continue
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type != "cpu"):
                    out = model(input_ids=input_ids, attention_mask=attention_mask)
                    loss, m = compute_split_loss(
                        out.logits, labels, ctrl_mask, control_loss_weight=args.control_loss_weight
                    )
                    scaled = loss / args.grad_accum

                scaled.backward()
                accum_loss += m["loss"]
                accum_ctrl += m["ctrl_loss"]
                accum_text += m["text_loss"]
                accum_batches += 1

                is_step_boundary = (micro_step % args.grad_accum == 0) or (micro_step == len(train_loader))
                if not is_step_boundary:
                    continue

                lr = cosine_lr(global_step, total_steps, warmup_steps, args.lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm).item())
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % args.log_every == 0 or global_step == 1:
                    rec = {
                        "step": global_step,
                        "epoch": round(epoch + micro_step / len(train_loader), 3),
                        "lr": round(lr, 7),
                        "train_loss": round(accum_loss / accum_batches, 4),
                        "train_ctrl_loss": round(accum_ctrl / accum_batches, 4),
                        "train_text_loss": round(accum_text / accum_batches, 4),
                        "grad_norm": round(grad_norm, 3),
                        "elapsed_s": round(time.time() - t_start, 1),
                    }
                    print(json.dumps(rec), flush=True)
                    with log_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                accum_loss = accum_ctrl = accum_text = 0.0
                accum_batches = 0

                if guard.preempted:
                    save_resumable(epoch, micro_step)
                    print(f"[typr-sft] Clean Spot checkpoint saved at step {global_step}. Exiting.", flush=True)
                    return latest_dir

                if args.save_every and global_step % args.save_every == 0:
                    save_resumable(epoch, micro_step)

                if global_step % args.eval_every == 0 or global_step == total_steps:
                    val_metrics = evaluate(model, val_loader, device, dtype, ctrl_mask)
                    val_rec = {"step": global_step, **{k: round(v, 4) for k, v in val_metrics.items()}}
                    print("[eval]", json.dumps(val_rec), flush=True)
                    with log_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(val_rec) + "\n")
                    if val_metrics["val_loss"] < best_val_loss:
                        best_val_loss = val_metrics["val_loss"]
                        best_dir = args.output_dir / "best"
                        save_checkpoint(
                            model,
                            tokenizer,
                            best_dir,
                            {**meta, "step": global_step, "best_val_loss": best_val_loss},
                        )
                        sync_to_gcs(best_dir, args.gcs_uri)

                if args.max_steps and global_step >= args.max_steps:
                    break
            resume_micro = 0
            if args.max_steps and global_step >= args.max_steps:
                break

    final_dir = args.output_dir / "final"
    save_checkpoint(
        model,
        tokenizer,
        final_dir,
        {**meta, "step": global_step, "best_val_loss": best_val_loss},
    )
    save_resumable(args.epochs, 0)
    sync_to_gcs(final_dir, args.gcs_uri)
    print(f"[typr-sft] finished at step {global_step}, best_val_loss={best_val_loss:.4f}")
    return args.output_dir / "best"


def main() -> None:
    p = argparse.ArgumentParser(description="Train Stage-1 SFT writing-process Transformer.")
    p.add_argument("--data-dir", type=Path, default=Path("prepared"))
    p.add_argument("--output-dir", type=Path, default=Path("checkpoints/sft"))
    p.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    p.add_argument("--full-finetune", action="store_true", help="Full parameter fine-tune instead of LoRA")
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=0, help="If >0, stop after this many optimizer steps")
    p.add_argument("--lr", type=float, default=2e-4, help="Default 2e-4 for LoRA (use ~3e-5 for --full-finetune)")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--control-loss-weight", type=float, default=1.0)
    p.add_argument("--style-dropout", type=float, default=0.5)
    p.add_argument("--prompt-dropout", type=float, default=0.7)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--resume", type=str, default="auto")
    p.add_argument("--gcs-uri", type=str, default=None)
    p.add_argument("--max-train-samples", type=int, default=0)
    p.add_argument("--max-val-samples", type=int, default=0)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dtype", type=str, default="auto")
    p.add_argument("--no-grad-checkpointing", action="store_true")
    p.add_argument("--seed", type=int, default=20261125)
    args = p.parse_args()
    train_sft(args)


if __name__ == "__main__":
    main()
