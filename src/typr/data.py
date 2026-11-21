"""Parquet input and completion-only loss, without truncating target streams."""
import json
from pathlib import Path
import torch
import pyarrow.parquet as pq
from torch.utils.data import Dataset

START, END = "<START>", "<END>"

def load_special_tokens(path):
    value = json.loads(Path(path).read_text())
    if isinstance(value, dict):
        for key in ("additional_special_tokens", "special_tokens", "tokens"):
            if key in value:
                value = value[key]
                break
    if isinstance(value, dict):
        value = list(value.values())
    if not isinstance(value, list) or not all(isinstance(t, str) for t in value):
        raise ValueError("special_tokens.json must contain a list of token strings")
    return list(dict.fromkeys([*value, "<PASTE_END>", START, END]))

def setup_tokenizer(tokenizer, special_tokens):
    tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "<PAD>"})
    tokenizer.padding_side = "right"
    for token in (START, END):
        if len(tokenizer.encode(token, add_special_tokens=False)) != 1:
            raise ValueError(f"Delimiter is not a single token: {token}")
    return tokenizer

def read_rows(path):
    path = Path(path)
    files = sorted(path.rglob("*.parquet")) if path.is_dir() else [path]
    if not files:
        raise ValueError(f"No parquet files under {path}")
    seen, writer_splits = set(), {}
    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(batch_size=128):
            for row in batch.to_pylist():
                for key in ("essay_id", "writer_id", "split", "final_text", "events"):
                    if key not in row:
                        raise ValueError(f"Missing column {key}")
                row["split"] = {"validation": "val", "valid": "val"}.get(row["split"], row["split"])
                if row["split"] not in {"train", "val", "test"}:
                    raise ValueError(f"Unknown split {row['split']}")
                ident = str(row["essay_id"])
                if ident in seen:
                    raise ValueError(f"Duplicate essay_id {ident}")
                seen.add(ident)
                writer = str(row["writer_id"])
                if writer_splits.setdefault(writer, row["split"]) != row["split"]:
                    raise ValueError(f"Writer leakage for {writer}")
                if not isinstance(row["final_text"], str):
                    raise ValueError("final_text must be a string")
                yield row

def event_text(row):
    from .events import normalize_reference
    if not isinstance(row["events"], str):
        raise ValueError("Native KLiCKe events must be a serialized string")
    return normalize_reference(row["events"])

def encode_example(row, tokenizer, max_length=8192):
    # Separate encodes prevent BPE merging over the loss-mask boundary.
    prompt = tokenizer.encode(row["final_text"], add_special_tokens=False, split_special_tokens=True)
    prompt += [tokenizer.convert_tokens_to_ids(START)]
    target_text = event_text(row)
    from .events import parse, escape
    target = []
    for kind, text in parse(target_text):
        if kind == "TEXT":
            target.extend(tokenizer.encode(escape(text), add_special_tokens=False, split_special_tokens=True))
        else:
            token = "<"+kind+">"
            token_id = tokenizer.convert_tokens_to_ids(token)
            if token_id is None or token_id == tokenizer.unk_token_id:
                raise ValueError(f"Missing special event token {token}")
            target.append(token_id)
    target += [tokenizer.convert_tokens_to_ids(END)]
    if len(prompt) + len(target) > max_length:
        return None
    return {"input_ids": prompt + target, "attention_mask": [1] * (len(prompt)+len(target)),
            "labels": [-100] * len(prompt) + target}

class EventDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length=8192):
        self.items, self.rows = [], []
        self.dropped = 0
        for row in rows:
            item = encode_example(row, tokenizer, max_length)
            if item is None:
                self.dropped += 1
            else:
                self.items.append(item)
                self.rows.append(row)
        self.target_tokens = sum(sum(x != -100 for x in i["labels"]) for i in self.items)
    def __len__(self):
        return len(self.items)
    def __getitem__(self, index):
        return self.items[index]

class CompletionCollator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id
    def __call__(self, examples):
        longest = max(len(e["input_ids"]) for e in examples)
        values = {}
        for key, pad in (("input_ids", self.pad_token_id), ("attention_mask", 0), ("labels", -100)):
            values[key] = torch.tensor([e[key]+[pad]*(longest-len(e[key])) for e in examples], dtype=torch.long)
        return values
