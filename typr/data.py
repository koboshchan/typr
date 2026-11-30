"""Dataset preparation, backbone-agnostic Codec v2 tokenizer builder, and PyTorch SFT Dataset.

Supports any Hugging Face causal LM tokenizer (default: `openbmb/MiniCPM5-1B`),
converting `klicke-events/` v1 logs into lossless Codec v2 Parquet splits and verifying
100% replay fidelity + 100% tokenizer roundtrip on all 4,829 essays.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from tokenizers import AddedToken
from torch.utils.data import Dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from typr.codec import (
    SPECIAL_TOKENS,
    TOK_EOS_EVENTS,
    TOK_ESSAY,
    TOK_EVENTS,
    TOK_PROMPT,
    TOK_STYLE,
    decode_v1,
    decode_v2,
    v1_to_v2,
    v2_to_v1,
)
from typr.style import StyleThresholds, extract_behavioral_features

DEFAULT_MODEL_NAME = "openbmb/MiniCPM5-1B"


def build_v2_tokenizer(
    model_name: str = DEFAULT_MODEL_NAME,
    out_dir: Path = Path("prepared/tokenizer"),
    *,
    trust_remote_code: bool = False,
) -> PreTrainedTokenizerBase:
    """Add our 38 atomic Codec v2 special tokens onto any HF backbone tokenizer and save cleanly."""
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    base_vocab_size = len(tok)

    # Preserve native pad token if defined; otherwise fall back to eos_token
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    added_tokens = [AddedToken(t, normalized=False, special=True) for t in SPECIAL_TOKENS]
    tok.add_tokens(added_tokens, special_tokens=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(str(out_dir))

    token_ids = {t: tok.convert_tokens_to_ids(t) for t in SPECIAL_TOKENS}
    for t, tid in token_ids.items():
        if tid is None or tid == tok.unk_token_id:
            raise RuntimeError(f"Failed to register special token {t!r} on {model_name}")
        enc = tok.encode(t, add_special_tokens=False)
        if enc != [tid]:
            raise RuntimeError(f"Token {t!r} is not atomic on {model_name}: encoded as {enc}")

    (out_dir / "special_tokens.json").write_text(
        json.dumps(
            {
                "base_model": model_name,
                "base_vocab_size": base_vocab_size,
                "vocab_size": len(tok),
                "num_added_tokens": len(tok) - base_vocab_size,
                "pad_token": tok.pad_token,
                "pad_token_id": tok.pad_token_id,
                "bos_token": tok.bos_token,
                "bos_token_id": tok.bos_token_id,
                "eos_events_token": TOK_EOS_EVENTS,
                "eos_events_token_id": token_ids[TOK_EOS_EVENTS],
                "special_tokens": SPECIAL_TOKENS,
                "token_ids": token_ids,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return tok


def format_prefix(
    final_text: str,
    *,
    style_tag: str | None = None,
    prompt_text: str | None = None,
) -> str:
    """Canonical conditioning prefix shared across SFT, MacroPointerLM, GRPO, generation, and eval."""
    parts: list[str] = []
    if prompt_text:
        parts.append(f"{TOK_PROMPT}\n{prompt_text.strip()}\n")
    if style_tag:
        parts.append(f"{TOK_STYLE}\n{style_tag.strip()}\n")
    parts.append(f"{TOK_ESSAY}\n{final_text}\n{TOK_EVENTS}")
    return "".join(parts)


def _dist(xs: list[int]) -> dict[str, int]:
    s = sorted(xs)
    return {
        "min": s[0],
        "p50": s[max(0, math.ceil(0.50 * len(s)) - 1)],
        "p95": s[max(0, math.ceil(0.95 * len(s)) - 1)],
        "max": s[-1],
        "sum": sum(s),
    }


def prepare_dataset(
    source_dir: Path = Path("klicke-events"),
    out_dir: Path = Path("prepared"),
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    trust_remote_code: bool = False,
    verify_v2_to_v1: bool = True,
) -> dict[str, Any]:
    """Convert klicke-events v1 -> Codec v2, extract human profiles, and verify tokenizer roundtrips."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = build_v2_tokenizer(model_name, out_dir / "tokenizer", trust_remote_code=trust_remote_code)

    split_records: dict[str, list[dict[str, Any]]] = {}
    train_features: list[dict[str, float]] = []

    for split in ("train", "val", "test"):
        rows = pq.read_table(source_dir / "data" / f"{split}.parquet").to_pylist()
        converted: list[dict[str, Any]] = []
        for r in rows:
            v1 = r["events"]
            v2 = v1_to_v2(v1)
            # Strict lossless verification
            if decode_v2(v2, trim=True) != r["final_text"]:
                raise AssertionError(f"v2 trimmed replay mismatch on {r['essay_id']}")
            if decode_v2(v2, trim=False) != decode_v1(v1, trim=False):
                raise AssertionError(f"v2 untrimmed replay mismatch on {r['essay_id']}")
            if verify_v2_to_v1 and decode_v1(v2_to_v1(v2), trim=False) != decode_v1(v1, trim=False):
                raise AssertionError(f"v2->v1 inverse mismatch on {r['essay_id']}")

            # Strict tokenizer roundtrip verification against chosen backbone tokenizer
            v2_ids = tok.encode(v2, add_special_tokens=False)
            if tok.decode(v2_ids, skip_special_tokens=False) != v2:
                raise AssertionError(f"tokenizer roundtrip mismatch on {r['essay_id']} ({model_name})")

            feats = extract_behavioral_features(v2, r["final_text"])
            if split == "train":
                train_features.append(feats)

            input_ids = tok.encode(r["final_text"], add_special_tokens=False)
            converted.append(
                {
                    "essay_id": r["essay_id"],
                    "writer_id": r["writer_id"],
                    "split": split,
                    "prompt_id": r["prompt_id"],
                    "prompt": r["prompt"],
                    "score": float(r["score"]),
                    "final_text": r["final_text"],
                    "events_v2": v2,
                    "v2_token_count": len(v2_ids),
                    "input_token_count": len(input_ids),
                    "total_token_count": len(input_ids) + len(v2_ids),
                    "n_chars": int(r["n_chars"]),
                    "features_json": json.dumps(feats),
                }
            )
        split_records[split] = converted

    # Fit style thresholds strictly on train (zero val/test leakage)
    thresholds = StyleThresholds.fit(train_features)
    style_dist = collections.Counter()

    schema = pa.schema(
        [
            ("essay_id", pa.string()),
            ("writer_id", pa.string()),
            ("split", pa.string()),
            ("prompt_id", pa.string()),
            ("prompt", pa.string()),
            ("score", pa.float64()),
            ("final_text", pa.string()),
            ("events_v2", pa.string()),
            ("style_tag", pa.string()),
            ("v2_token_count", pa.int64()),
            ("input_token_count", pa.int64()),
            ("total_token_count", pa.int64()),
            ("n_chars", pa.int64()),
            ("features_json", pa.string()),
        ]
    )

    stats: dict[str, Any] = {
        "model_name": model_name,
        "vocab_size": len(tok),
        "num_added_tokens": len(SPECIAL_TOKENS),
        "style_thresholds": thresholds.to_dict(),
        "splits": {},
    }

    for split in ("train", "val", "test"):
        recs = split_records[split]
        for rec in recs:
            feats = json.loads(rec["features_json"])
            rec["style_tag"] = thresholds.format_style(feats)
            if split == "train":
                style_dist[rec["style_tag"]] += 1
        pq.write_table(
            pa.Table.from_pylist(recs, schema=schema),
            out_dir / f"{split}.parquet",
            compression="zstd",
        )
        tots = [r["total_token_count"] for r in recs]
        evs = [r["v2_token_count"] for r in recs]
        stats["splits"][split] = {
            "rows": len(recs),
            "writers": len({r["writer_id"] for r in recs}),
            "v2_event_tokens": _dist(evs),
            "total_tokens_no_header": _dist(tots),
            "gt_4096": sum(x > 4096 for x in tots),
            "gt_8192": sum(x > 8192 for x in tots),
        }

    # Verify zero writer leakage across splits
    writer_sets = {s: {r["writer_id"] for r in split_records[s]} for s in ("train", "val", "test")}
    assert not (writer_sets["train"] & writer_sets["val"])
    assert not (writer_sets["train"] & writer_sets["test"])
    assert not (writer_sets["val"] & writer_sets["test"])

    stats["train_style_distribution"] = dict(style_dist.most_common())
    (out_dir / "metadata.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


class WritingProcessDataset(Dataset):
    """Causal LM dataset with prefix loss masking and stochastic style/prompt dropout."""

    def __init__(
        self,
        parquet_path: Path,
        tokenizer: PreTrainedTokenizerBase,
        *,
        max_seq_len: int = 4096,
        style_dropout: float = 0.5,
        prompt_dropout: float = 0.7,
        deterministic: bool = False,
        seed: int = 42,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.style_dropout = style_dropout
        self.prompt_dropout = prompt_dropout
        self.deterministic = deterministic
        self.seed = seed

        all_rows = pq.read_table(parquet_path).to_pylist()
        self.rows = [r for r in all_rows if r["total_token_count"] + 160 <= max_seq_len]
        self.dropped_for_length = len(all_rows) - len(self.rows)
        self.eos_id = tokenizer.convert_tokens_to_ids(TOK_EOS_EVENTS)
        assert self.eos_id is not None

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        row = self.rows[idx]
        rng = random.Random(self.seed + idx) if self.deterministic else random

        use_style = rng.random() >= self.style_dropout
        use_prompt = rng.random() >= self.prompt_dropout

        prefix = format_prefix(
            row["final_text"],
            style_tag=row["style_tag"] if use_style else None,
            prompt_text=row["prompt"] if use_prompt else None,
        )
        prefix_ids = self.tokenizer.encode(prefix, add_special_tokens=False)
        target_ids = self.tokenizer.encode(row["events_v2"], add_special_tokens=False) + [self.eos_id]

        if len(prefix_ids) + len(target_ids) > self.max_seq_len and use_prompt:
            prefix = format_prefix(row["final_text"], style_tag=row["style_tag"] if use_style else None)
            prefix_ids = self.tokenizer.encode(prefix, add_special_tokens=False)

        input_ids = (prefix_ids + target_ids)[: self.max_seq_len]
        labels = ([-100] * len(prefix_ids) + target_ids)[: self.max_seq_len]
        return {"input_ids": input_ids, "labels": labels}


def collate_causal_batch(batch: list[dict[str, list[int]]], pad_token_id: int) -> dict[str, torch.Tensor]:
    max_len = ((max(len(x["input_ids"]) for x in batch) + 7) // 8) * 8
    input_ids, attention_mask, labels = [], [], []
    for x in batch:
        pad = max_len - len(x["input_ids"])
        input_ids.append(x["input_ids"] + [pad_token_id] * pad)
        attention_mask.append([1] * len(x["input_ids"]) + [0] * pad)
        labels.append(x["labels"] + [-100] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Codec v2 dataset and tokenizer for typr.")
    parser.add_argument("--source-dir", type=Path, default=Path("klicke-events"))
    parser.add_argument("--out-dir", type=Path, default=Path("prepared"))
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--skip-v1-check", action="store_true")
    args = parser.parse_args()

    stats = prepare_dataset(
        args.source_dir,
        args.out_dir,
        model_name=args.model_name,
        trust_remote_code=args.trust_remote_code,
        verify_v2_to_v1=not args.skip_v1_check,
    )
    print(json.dumps({k: v for k, v in stats.items() if k != "train_style_distribution"}, indent=2))


if __name__ == "__main__":
    main()
