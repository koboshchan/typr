"""Pretrained LLM Abandoned-Draft Generator (OldTextLLM — MiniCPM5-1B LoRA for TyprNet v4).

Replaces the 5.68M from-scratch `CharOldTextNet` with a LoRA-finetuned `openbmb/MiniCPM5-1B`
trained strictly on the ~111,324 real human deleted/replaced spans extracted from KLiCKe
(`prepared/train.parquet`, zero synthetic data).

Why a pretrained 1B LLM for `old_text`?
  When humans delete a multi-word false start or revise a mid-document phrase, the abandoned
  draft is fluent, on-topic English (e.g. typing "in the back of my cabinet" before changing
  "my cabinet" -> "the pantry", or "or replace" before deleting it). A tiny from-scratch
  character model lacks world knowledge and produces off-topic word salad; a 1B pretrained
  LLM conditioned on 240 chars of surrounding essay context generates natural, on-topic
  false starts, word revisions, and human typo fragments.

Drop-in compatible with `CharOldTextNet.generate_old_text(...)` and supports zero-dependency
`--quant int8` weight-only quantization for fast local Apple M1 MPS inference.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from typr.model import quantize_backbone_weights, select_device, select_dtype
from typr.rev_codec import (
    decompose_no_wait_stream,
    extract_old_text_examples,
    extract_reverse_steps,
    strip_waits_with_targets,
)

DEFAULT_BASE_MODEL = "openbmb/MiniCPM5-1B"
MAX_OLD_CHARS_LLM = 80
LEFT_CTX_CHARS = 240
RIGHT_CTX_CHARS = 96


def format_old_text_prompt(
    left_ctx: str,
    new_span: str,
    right_ctx: str,
    *,
    del_mode: str = "DEL",
    is_mid_doc: bool = False,
) -> str:
    """Compact, on-topic prompt giving MiniCPM5-1B full local essay context."""
    loc = "mid" if is_mid_doc else "end"
    l = left_ctx[-LEFT_CTX_CHARS:]
    m = new_span[:80]
    r = right_ctx[:RIGHT_CTX_CHARS]
    return (
        f"<|left|>{l}<|new|>{m}<|right|>{r}<|mode|>{del_mode}:{loc}<|old|>"
    )


class OldTextLLM:
    """Inference wrapper for LoRA-tuned MiniCPM5-1B matching CharOldTextNet.generate_old_text()."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        device: torch.device,
        eos_stop_id: int,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.eos_stop_id = eos_stop_id

    @torch.no_grad()
    def generate_old_text(
        self,
        left_ctx: str,
        new_span: str,
        right_ctx: str,
        *,
        del_mode: str = "DEL",
        is_mid_doc: bool = False,
        z: torch.Tensor | None = None,
        temperature: float = 1.0,
        top_p: float = 1.0,
        max_chars: int = 72,
    ) -> str:
        prompt = format_old_text_prompt(
            left_ctx, new_span, right_ctx, del_mode=del_mode, is_mid_doc=is_mid_doc
        )
        enc = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
        input_ids = enc["input_ids"].to(self.device)
        prompt_len = input_ids.size(1)

        # TypoMotorNet already handles 1-char local slips; for pure deletions (both end-of-doc
        # false starts and mid-doc phrase deletions where new_span is empty), encourage genuine
        # word/phrase drafts (>=3 tokens) matching human del_len_p90 (~8-24 chars).
        min_toks = 3 if (not new_span) else 1
        max_new_tokens = max(8, min(36, max_chars // 2 + 6))
        out = self.model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_toks,
            do_sample=True,
            temperature=max(0.1, float(temperature)),
            top_p=float(top_p),
            repetition_penalty=1.0,
            eos_token_id=self.eos_stop_id,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        gen_ids = out[0, prompt_len:].tolist()
        if self.eos_stop_id in gen_ids:
            gen_ids = gen_ids[: gen_ids.index(self.eos_stop_id)]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        # Keep within requested char budget & never return empty string
        if len(text) > max_chars:
            cut = text.rfind(" ", 0, max_chars)
            text = text[: cut + 1] if cut >= 4 else text[:max_chars]
        # Clean stray control newlines/tabs if mid-sentence
        if not text:
            text = new_span[:1] if new_span else " "
        return text


def load_old_text_llm(
    adapter_dir: Path | str,
    *,
    device: torch.device | str = "auto",
    quant: str = "none",
) -> OldTextLLM:
    adapter_path = Path(adapter_dir)
    if adapter_path.is_file():
        adapter_path = adapter_path.parent
    meta_path = adapter_path / "old_text_llm_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    base_name = meta.get("base_model", DEFAULT_BASE_MODEL)

    dev = select_device(str(device)) if isinstance(device, str) else device
    dtype = select_dtype(dev)

    tokenizer = AutoTokenizer.from_pretrained(str(adapter_path), trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        base_name,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    if len(tokenizer) != base.get_input_embeddings().weight.shape[0]:
        base.resize_token_embeddings(len(tokenizer))

    model = PeftModel.from_pretrained(base, str(adapter_path))
    model = model.merge_and_unload()
    model.to(dev)
    if quant in ("int8", "int4"):
        quantize_backbone_weights(model, mode=quant)
    model.eval()
    return OldTextLLM(model=model, tokenizer=tokenizer, device=dev, eos_stop_id=tokenizer.eos_token_id)


# ---------------------------------------------------------------------------
# Real-Data Dataset & LoRA Trainer (100% Real KLiCKe Spans, Zero Synthetic Data)
# ---------------------------------------------------------------------------


class OldTextLLMDataset(Dataset):
    """Tokenized real KLiCKe (local_context, new_span) -> old_text dataset."""

    def __init__(
        self,
        parquet_path: Path,
        tokenizer: Any,
        *,
        max_essays: int = 0,
        max_examples: int = 0,
        max_seq_len: int = 192,
        seed: int = 42,
    ) -> None:
        table = pq.read_table(parquet_path)
        n = table.num_rows if max_essays <= 0 else min(max_essays, table.num_rows)
        v2_list = table["events_v2"].to_pylist()[:n]

        raw_pairs: list[tuple[str, str]] = []
        for idx in range(n):
            nw, _ = strip_waits_with_targets(v2_list[idx])
            macro_nw, _ = decompose_no_wait_stream(nw)
            ft, rev_steps = extract_reverse_steps(macro_nw)
            exs = extract_old_text_examples(
                ft, rev_steps, essay_idx=idx, left_chars=LEFT_CTX_CHARS, right_chars=RIGHT_CTX_CHARS
            )
            for e in exs:
                if not e.old_text or len(e.old_text) > MAX_OLD_CHARS_LLM:
                    continue
                prompt = format_old_text_prompt(
                    e.left_ctx, e.new_span, e.right_ctx, del_mode=e.del_mode, is_mid_doc=e.is_mid_doc
                )
                raw_pairs.append((prompt, e.old_text))

        if max_examples > 0 and len(raw_pairs) > max_examples:
            rng = random.Random(seed)
            raw_pairs = rng.sample(raw_pairs, max_examples)

        self.samples: list[tuple[list[int], list[int]]] = []
        eos_id = tokenizer.eos_token_id
        for prompt, old_text in raw_pairs:
            p_ids = tokenizer.encode(prompt, add_special_tokens=True)
            t_ids = tokenizer.encode(old_text, add_special_tokens=False) + [eos_id]
            if len(p_ids) + len(t_ids) > max_seq_len:
                keep_p = max(16, max_seq_len - len(t_ids))
                p_ids = p_ids[-keep_p:]
            ids = p_ids + t_ids
            labels = [-100] * len(p_ids) + t_ids
            self.samples.append((ids, labels))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        return self.samples[idx]


def _make_collate(pad_id: int):
    def collate(batch: list[tuple[list[int], list[int]]]) -> dict[str, torch.Tensor]:
        max_l = max(len(x[0]) for x in batch)
        max_l = ((max_l + 15) // 16) * 16
        bsz = len(batch)
        input_ids = torch.full((bsz, max_l), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_l), dtype=torch.long)
        labels = torch.full((bsz, max_l), -100, dtype=torch.long)
        for i, (ids, lbl) in enumerate(batch):
            l = len(ids)
            input_ids[i, :l] = torch.tensor(ids, dtype=torch.long)
            attention_mask[i, :l] = 1
            labels[i, :l] = torch.tensor(lbl, dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    return collate


def train_old_text_llm(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    device = select_device(args.device)
    dtype = select_dtype(device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[OldTextLLM] Loading {args.base_model} on {device} ({dtype})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    t0 = time.time()
    train_ds = OldTextLLMDataset(
        Path(args.data_dir) / "train.parquet",
        tokenizer,
        max_essays=args.max_train_essays,
        max_examples=args.max_examples,
        max_seq_len=args.max_seq_len,
        seed=args.seed,
    )
    val_ds = OldTextLLMDataset(
        Path(args.data_dir) / "val.parquet",
        tokenizer,
        max_essays=args.max_val_essays,
        max_examples=min(3000, args.max_examples or 3000),
        max_seq_len=args.max_seq_len,
        seed=args.seed,
    )
    print(f"[OldTextLLM] real spans: train={len(train_ds):,}, val={len(val_ds):,} ({time.time()-t0:.1f}s)", flush=True)

    collate = _make_collate(tokenizer.pad_token_id)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
        pin_memory=(device.type == "cuda"),
    )

    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    base.config.use_cache = False
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lora_cfg).to(device)
    model.print_trainable_parameters()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = max(1, (len(train_loader) // max(1, args.grad_accum)) * args.epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.lr * 0.05)
    use_amp = device.type == "cuda"

    best_val = float("inf")
    history: list[dict[str, float]] = []

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        opt.zero_grad(set_to_none=True)
        tr_sum, tr_tok = 0.0, 0
        for bi, batch in enumerate(train_loader, 1):
            b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                out = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], labels=b["labels"])
                loss = out.loss / max(1, args.grad_accum)
            loss_val = float(out.loss.detach().item())
            loss.backward()
            del out, loss
            cnt = int((b["labels"] != -100).sum().item())
            tr_sum += loss_val * cnt
            tr_tok += cnt

            if bi % args.grad_accum == 0 or bi == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

            if bi % 500 == 0 or (ep == 1 and bi in (1, 10)):
                print(
                    f"[OldTextLLM] ep {ep}/{args.epochs} batch {bi}/{len(train_loader)} "
                    f"loss={loss_val:.4f} ({time.time()-ep_t0:.1f}s)",
                    flush=True,
                )

        model.eval()
        va_sum, va_tok = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                b = {k: v.to(device) for k, v in batch.items()}
                with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                    out = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], labels=b["labels"])
                cnt = int((b["labels"] != -100).sum().item())
                va_sum += float(out.loss.item()) * cnt
                va_tok += cnt

        tr_nll = tr_sum / max(1, tr_tok)
        va_nll = va_sum / max(1, va_tok)
        rec = {"epoch": ep, "train_nll": round(tr_nll, 4), "val_nll": round(va_nll, 4), "sec": round(time.time() - ep_t0, 1)}
        history.append(rec)
        print(f"[OldTextLLM] ep {ep}/{args.epochs} | train_nll={tr_nll:.4f} | val_nll={va_nll:.4f} | {rec['sec']}s", flush=True)

        if va_nll < best_val:
            best_val = va_nll
            model.save_pretrained(str(out_dir))
            tokenizer.save_pretrained(str(out_dir))
            (out_dir / "old_text_llm_meta.json").write_text(
                json.dumps({"base_model": args.base_model, "best_val_nll": round(best_val, 4), "epoch": ep}, indent=2),
                encoding="utf-8",
            )

    (out_dir / "old_text_llm_train_log.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[OldTextLLM] Done! best_val_nll={best_val:.4f} saved to {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="LoRA-finetune MiniCPM5-1B on real KLiCKe deleted/replaced spans.")
    p.add_argument("--data-dir", default="prepared")
    p.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    p.add_argument("--output-dir", default="checkpoints/v4_l4/old_text_llm")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--max-seq-len", type=int, default=192)
    p.add_argument("--max-train-essays", type=int, default=0)
    p.add_argument("--max-val-essays", type=int, default=0)
    p.add_argument("--max-examples", type=int, default=0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    train_old_text_llm(args)


if __name__ == "__main__":
    main()
