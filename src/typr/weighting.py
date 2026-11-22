"""Train-only token weights and completion-only, shifted cross entropy."""
import math
import re
from collections import Counter
import torch
import torch.nn.functional as F

EDIT = re.compile(r"<(?:DEL_[1-9]\d*|FDEL_[1-9]\d*|SEL_[1-9]\d*|MOVE_[+-][1-9]\d*|SELECT|REPLACE|PASTE|PASTE_END)>")

def build_token_weights(tokenizer, items, edit_weight=1.0, wait_power=0.0, wait_floor=0.15):
    """Rare wait buckets get less, not inverse-frequency, weight.

    Inverse-frequency weighting would amplify the already overpredicted long
    pauses. Frequencies come exclusively from retained training labels.
    """
    if not math.isfinite(edit_weight) or edit_weight <= 0:
        raise ValueError("edit_weight must be finite and positive")
    if not math.isfinite(wait_power) or wait_power < 0 or not 0 < wait_floor <= 1:
        raise ValueError("Invalid wait calibration")
    counts = Counter(x for item in items for x in item["labels"] if x != -100)
    waits = {t:i for t,i in tokenizer.get_vocab().items() if t.startswith("<W_") and t.endswith(">")}
    peak = max((counts[i] for i in waits.values()), default=0)
    weights = torch.ones(len(tokenizer), dtype=torch.float32)
    report = {}
    for token, index in tokenizer.get_vocab().items():
        value = edit_weight if EDIT.fullmatch(token) else 1.0
        if token in waits and wait_power and peak:
            value = max(wait_floor, (counts[index]/peak)**wait_power)
        weights[index] = value
        if value != 1 or token in waits or EDIT.fullmatch(token):
            report[token] = {"count":counts[index], "weight":value}
    return weights, report

def weighted_causal_loss(logits, labels, weights, chunk_size=256):
    """Shift once, ignore prompts/padding, and normalize by valid weight sum.

    Chunk fp32 CE to avoid materializing a full sequence x vocabulary fp32
    tensor. The differentiable sums preserve gradients through every chunk.
    """
    targets = labels[..., 1:].reshape(-1)
    scores = logits[..., :-1, :].reshape(-1, logits.shape[-1])
    total = logits.new_zeros((), dtype=torch.float32)
    denominator = logits.new_zeros((), dtype=torch.float32)
    weights = weights.to(device=logits.device, dtype=torch.float32)
    for start in range(0, targets.numel(), chunk_size):
        y = targets[start:start+chunk_size]
        mask = y.ne(-100)
        if not mask.any():
            continue
        selected = y[mask]
        w = weights[selected]
        ce = F.cross_entropy(scores[start:start+chunk_size][mask].float(), selected, reduction="none")
        total = total + (ce*w).sum()
        denominator = denominator + w.sum()
    if not denominator.item():
        return logits.sum()*0
    return total/denominator
