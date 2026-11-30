"""Neural Human-vs-AI Writing Process Discriminator (Turing Critic).

Trained on the 30-dimensional behavioral signature extracted by `typr.style`:
  - Positives: genuine human KLiCKe writing trajectories (from `prepared/train.parquet`).
  - Negatives: diverse synthetic/robotic processes (verbatim copy, single paste, periodic
    rule-based pauses, linear-only stripped of mid-doc jumps, random noisy typos, shuffled
    wait spectrum) PLUS optional real model rollouts (`--synthetic-jsonl`) for adversarial
    iterative tightening.
  - Also maintains a regularized Gaussian / Mahalanobis human-manifold density score so
    out-of-distribution hacks outside the negative bank are still caught cleanly.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

from typr.codec import CodecError, decode_v2, parse_v2, serialize_v2
from typr.hierarchy import decompose_v2
from typr.style import ACTIVE_WAITS, FEATURE_NAMES, NUM_FEATURES, extract_behavioral_features, features_to_vector


def roc_auc_numpy(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact ROC-AUC via rank statistics (no sklearn dependency required)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    # Average ranks for ties
    sorted_scores = y_score[order]
    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = ranks[pos].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


# ---------------------------------------------------------------------------
# Diverse robotic/degenerate negative generators (bootstrap the Turing judge)
# ---------------------------------------------------------------------------

def _make_robotic_negatives(row: dict[str, Any], rng: random.Random) -> list[str]:
    """Generate 6 distinct non-human failure modes for the same essay."""
    text = row["final_text"]
    negs: list[str] = []

    # 1. Verbatim zero-edit zero-pause dump (classic RL reward hack)
    negs.append(serialize_v2([("TEXT", text)]))

    # 2. Single giant paste hack
    negs.append(serialize_v2([("PASTE", ""), ("TEXT", text), ("END", "")]))

    # 3. Rule-based periodic typer (pauses only after spaces/sentences, zero mid-word hesitation)
    ops: list[tuple[str, str]] = []
    words = text.split(" ")
    for idx, w in enumerate(words):
        chunk = w + (" " if idx < len(words) - 1 else "")
        ops.append(("TEXT", chunk))
        if w.endswith((".", "!", "?")):
            ops.append((rng.choice(["W_1s", "W_2s"]), ""))
        elif rng.random() < 0.25:
            ops.append(("W_500", ""))
    negs.append(serialize_v2(ops))

    # 4. Linearized typer (realistic local pauses/typos but ZERO non-linear mid-document jumps!)
    lin_ops: list[tuple[str, str]] = []
    pos = 0
    while pos < len(text):
        step = rng.randint(4, 18)
        chunk = text[pos : pos + step]
        if rng.random() < 0.12 and len(chunk) > 2:
            # Naive synthetic typo
            lin_ops.append(("TEXT", chunk[:2] + rng.choice("asdfghjkl")))
            lin_ops.append(("DEL", "1"))
            lin_ops.append(("TEXT", chunk[2:]))
        else:
            lin_ops.append(("TEXT", chunk))
        if rng.random() < 0.45:
            lin_ops.append((rng.choice(["W_500", "W_1s"]), ""))
        pos += step
    negs.append(serialize_v2(lin_ops))

    # 5. Wait-corrupted real human trajectory (right edits, unnatural uniform pause durations)
    corrupted: list[tuple[str, str]] = []
    for op, arg in parse_v2(row["events_v2"]):
        if op.startswith("W_"):
            corrupted.append((rng.choice(ACTIVE_WAITS), ""))
        else:
            corrupted.append((op, arg))
    negs.append(serialize_v2(corrupted))

    # 6. Hyper-noisy random backspaces with almost no pauses
    noisy: list[tuple[str, str]] = []
    pos = 0
    while pos < len(text):
        step = rng.randint(2, 8)
        chunk = text[pos : pos + step]
        if rng.random() < 0.4:
            junk = "".join(rng.choices("qwertyuiop", k=rng.randint(1, 4)))
            noisy.append(("TEXT", junk))
            noisy.append(("DEL", str(len(junk))))
        noisy.append(("TEXT", chunk))
        pos += step
    negs.append(serialize_v2(noisy))

    # 7. Over-linearized Stage-1 SFT clone: long 80-220 char copied bursts, sparse pauses, rare deletes/jumps
    sft_like: list[tuple[str, str]] = []
    pos = 0
    while pos < len(text):
        step = rng.randint(70, 220)
        end = min(len(text), pos + step)
        if end < len(text):
            sp = text.find(" ", end)
            if 0 <= sp < end + 20:
                end = sp + 1
        sft_like.append(("TEXT", text[pos:end]))
        if rng.random() < 0.55:
            sft_like.append((rng.choice(["W_2s", "W_2s", "W_5s", "W_10s"]), ""))
        if rng.random() < 0.08:
            stub = rng.choice(["the ", "and ", "to "])
            sft_like.append(("TEXT", stub))
            sft_like.append(("DEL", str(len(stub))))
        pos = end
    negs.append(serialize_v2(sft_like))

    return negs


def _make_macro_negatives(row: dict[str, Any], macro_stream: str, rng: random.Random) -> list[str]:
    """Generate diverse non-human MACRO-level failure modes for training MacroHumanDiscriminator."""
    text = row["final_text"]
    negs: list[str] = []

    # 1. Verbatim zero-pause zero-edit macro dump
    negs.append(serialize_v2([("TEXT", text)]))

    # 2. Single giant paste
    negs.append(serialize_v2([("PASTE", ""), ("TEXT", text), ("END", "")]))

    # 3. Over-linearized copy-heavy macro (mimics Stage-1 SFT: 80-240 char bursts, rare pauses/deletes, 0 jumps)
    ops3: list[tuple[str, str]] = []
    pos = 0
    while pos < len(text):
        step = rng.randint(80, 240)
        end = min(len(text), pos + step)
        ops3.append(("TEXT", text[pos:end]))
        if rng.random() < 0.65:
            ops3.append((rng.choice(["W_2s", "W_2s", "W_5s", "W_10s"]), ""))
        if rng.random() < 0.10:
            junk = rng.choice(["that ", "it is ", "the "])
            ops3.append(("TEXT", junk))
            ops3.append(("DEL", str(len(junk))))
        pos = end
    negs.append(serialize_v2(ops3))

    # 4. Pause-only macro (realistic macro pause density, but ZERO macro deletes and ZERO jumps)
    ops4: list[tuple[str, str]] = []
    pos = 0
    while pos < len(text):
        step = rng.randint(15, 55)
        end = min(len(text), pos + step)
        ops4.append(("TEXT", text[pos:end]))
        ops4.append((rng.choice(["W_2s", "W_2s", "W_5s", "W_10s", "W_500", "W_1s"]), ""))
        pos = end
    negs.append(serialize_v2(ops4))

    # 5. Strip all deletes/edits from the real human macro stream (keeps pauses & jumps, removes rewrites)
    ops5: list[tuple[str, str]] = []
    pos = 0
    real_ops = list(parse_v2(macro_stream))
    n_waits = sum(1 for op, _ in real_ops if op.startswith("W_"))
    step = max(12, len(text) // max(1, n_waits + 1))
    while pos < len(text):
        end = min(len(text), pos + rng.randint(max(6, step // 2), max(12, int(step * 1.5))))
        ops5.append(("TEXT", text[pos:end]))
        ops5.append((rng.choice(["W_2s", "W_5s", "W_10s", "W_30s"]), ""))
        pos = end
    negs.append(serialize_v2(ops5))

    # 6. Wait-spam / chaotic delete hack (anti-GRPO reward hacking)
    ops6: list[tuple[str, str]] = []
    pos = 0
    while pos < len(text):
        step = rng.randint(4, 15)
        end = min(len(text), pos + step)
        if rng.random() < 0.5:
            junk = "xxxx xxxx "
            ops6.append(("TEXT", junk))
            ops6.append(("DEL", str(len(junk))))
        ops6.append(("TEXT", text[pos:end]))
        if rng.random() < 0.7:
            ops6.append((rng.choice(["W_2s", "W_5s", "W_60s"]), ""))
        pos = end
    negs.append(serialize_v2(ops6))

    # 7. Medium-burst low-rewrite macro (mimics shorter Stage-1 SFT essays: 35-90 char bursts,
    #    sparse 2-3 pauses/100c, almost no big phrase deletes or mid-doc revisions)
    ops7: list[tuple[str, str]] = []
    pos = 0
    while pos < len(text):
        step = rng.randint(35, 95)
        end = min(len(text), pos + step)
        ops7.append(("TEXT", text[pos:end]))
        if rng.random() < 0.8:
            ops7.append((rng.choice(["W_2s", "W_2s", "W_5s", "W_10s"]), ""))
        if rng.random() < 0.08:
            stub = rng.choice(["and ", "the ", "to be "])
            ops7.append(("TEXT", stub))
            ops7.append(("DEL", str(len(stub))))
        pos = end
    negs.append(serialize_v2(ops7))

    return negs


class _ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class HumanDiscriminator(nn.Module):
    """Residual MLP + Mahalanobis human-manifold density critic."""

    def __init__(
        self,
        in_dim: int = NUM_FEATURES,
        hidden_dim: int = 128,
        dropout: float = 0.15,
        mode: str = "full",
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.mode = mode

        self.register_buffer("feat_mean", torch.zeros(in_dim))
        self.register_buffer("feat_std", torch.ones(in_dim))
        self.register_buffer("inv_cov", torch.eye(in_dim))
        self.register_buffer("mahal_p50", torch.tensor(20.0))
        self.register_buffer("mahal_p95", torch.tensor(50.0))

        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.b1 = _ResBlock(hidden_dim, dropout=dropout)
        self.b2 = _ResBlock(hidden_dim, dropout=dropout)
        self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.feat_mean) / self.feat_std.clamp(min=1e-5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(self.normalize(x))
        h = self.b2(self.b1(h))
        return self.head(h).squeeze(-1)

    @torch.no_grad()
    def mahalanobis_score(self, x: torch.Tensor) -> torch.Tensor:
        """Smooth OOD density score in (0, 1]; gently pulls features toward the human manifold center."""
        z = self.normalize(x)
        # Squared Mahalanobis distance
        d2 = torch.sum((z @ self.inv_cov) * z, dim=-1)
        center = self.mahal_p50.clamp(min=1.0)
        spread = (self.mahal_p95 - self.mahal_p50).clamp(min=10.0)
        return torch.exp(-0.5 * torch.relu(d2 - center) / spread)

    @torch.no_grad()
    def score_vector(self, feat_vec: np.ndarray, *, logit_temp: float = 1.5) -> float:
        dev = self.feat_mean.device
        x = torch.tensor(feat_vec, dtype=torch.float32, device=dev).unsqueeze(0)
        p_cls = float(torch.sigmoid(self(x) / max(0.5, logit_temp)).item())
        p_ood = float(self.mahalanobis_score(x).item())
        # Geometric blend catches both known synthetic/SFT modes AND novel OOD hacks smoothly
        return float((p_cls * p_ood) ** 0.5)

    @torch.no_grad()
    def score_stream(
        self,
        v2_stream: str,
        final_text: str | None = None,
        *,
        soft_anchor: bool = False,
        logit_temp: float = 1.5,
    ) -> float:
        try:
            stream = v2_stream
            if self.mode == "macro":
                # Strip micro pauses & local 1-6 char typos so MacroPointerLM cannot fool the macro critic
                stream = decompose_v2(stream, soft_anchor=soft_anchor).macro_stream
            feats = extract_behavioral_features(stream, final_text, soft_anchor=soft_anchor)
        except CodecError:
            return 0.0
        return self.score_vector(features_to_vector(feats), logit_temp=logit_temp)


def train_discriminator(
    data_dir: Path,
    out_dir: Path,
    *,
    mode: str = "full",
    synthetic_jsonl: Path | None = None,
    hard_neg_weight: int = 8,
    epochs: int = 35,
    batch_size: int = 256,
    lr: float = 1e-3,
    seed: int = 20261125,
) -> dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    rng = random.Random(seed)
    train_rows = pq.read_table(data_dir / "train.parquet").to_pylist()
    val_rows = pq.read_table(data_dir / "val.parquet").to_pylist()

    def build_split(rows: list[dict[str, Any]], neg_per_row: int = 2) -> tuple[np.ndarray, np.ndarray]:
        xs: list[np.ndarray] = []
        ys: list[int] = []
        for r in rows:
            if mode == "macro":
                hp = decompose_v2(r["events_v2"])
                pos_feat = extract_behavioral_features(hp.macro_stream, r["final_text"], soft_anchor=True)
                xs.append(features_to_vector(pos_feat))
                ys.append(1)
                negs = _make_macro_negatives(r, hp.macro_stream, rng)
            else:
                xs.append(features_to_vector(json.loads(r["features_json"])))
                ys.append(1)
                negs = _make_robotic_negatives(r, rng)
            for neg in rng.sample(negs, k=min(neg_per_row, len(negs))):
                f = extract_behavioral_features(neg, r["final_text"], soft_anchor=True)
                xs.append(features_to_vector(f))
                ys.append(0)
        return np.stack(xs), np.array(ys, dtype=np.float32)

    x_tr, y_tr = build_split(train_rows, neg_per_row=3)
    x_va, y_va = build_split(val_rows, neg_per_row=6)

    # Incorporate real Stage-1 SFT/GRPO rollouts as hard negatives for adversarial tightening
    hard_val_x: np.ndarray | None = None
    if synthetic_jsonl and synthetic_jsonl.is_file():
        hard_x: list[np.ndarray] = []
        with synthetic_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                try:
                    stream = rec["events_v2"]
                    if mode == "macro":
                        stream = decompose_v2(stream, soft_anchor=True).macro_stream
                    feat = extract_behavioral_features(stream, rec.get("final_text"), soft_anchor=True)
                    hard_x.append(features_to_vector(feat))
                except CodecError:
                    continue
        if hard_x:
            hx = np.stack(hard_x)
            # Small jitter augmentation + upsampling so a modest rollout bank (~16-200) strongly shapes the boundary
            split_idx = max(1, int(0.8 * len(hx)))
            hx_tr = hx[:split_idx]
            hx_va = hx[split_idx:] if split_idx < len(hx) else hx[-1:]
            hard_val_x = hx_va
            aug_list = [hx_tr]
            noise_scale = np.maximum(hx_tr.std(axis=0), 1e-3) * 0.05
            for _ in range(max(0, hard_neg_weight - 1)):
                aug_list.append(hx_tr + np.random.normal(0.0, noise_scale, size=hx_tr.shape).astype(np.float32))
            hx_tr_aug = np.concatenate(aug_list, axis=0)
            x_tr = np.concatenate([x_tr, hx_tr_aug], axis=0)
            y_tr = np.concatenate([y_tr, np.zeros(len(hx_tr_aug), dtype=np.float32)], axis=0)
            x_va = np.concatenate([x_va, hx_va], axis=0)
            y_va = np.concatenate([y_va, np.zeros(len(hx_va), dtype=np.float32)], axis=0)

    # Fit normalization + covariance strictly on REAL HUMAN training examples
    real_tr = x_tr[y_tr == 1]
    mean = real_tr.mean(axis=0)
    std = np.maximum(real_tr.std(axis=0), 1e-4)
    z_real = (real_tr - mean) / std
    cov = np.cov(z_real, rowvar=False) + 0.1 * np.eye(NUM_FEATURES)
    inv_cov = np.linalg.inv(cov).astype(np.float32)
    d2_real = np.sum((z_real @ inv_cov) * z_real, axis=-1)
    mahal_p50 = float(np.quantile(d2_real, 0.50))
    mahal_p95 = float(np.quantile(d2_real, 0.95))

    model = HumanDiscriminator(in_dim=NUM_FEATURES, mode=mode)
    model.feat_mean.copy_(torch.tensor(mean, dtype=torch.float32))
    model.feat_std.copy_(torch.tensor(std, dtype=torch.float32))
    model.inv_cov.copy_(torch.tensor(inv_cov, dtype=torch.float32))
    model.mahal_p50.copy_(torch.tensor(mahal_p50, dtype=torch.float32))
    model.mahal_p95.copy_(torch.tensor(mahal_p95, dtype=torch.float32))

    xt = torch.tensor(x_tr, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.float32)
    xv = torch.tensor(x_va, dtype=torch.float32)
    yv = torch.tensor(y_va, dtype=torch.float32)

    # Mild label smoothing keeps classifier logits calibrated & non-saturating for GRPO reward shaping
    yt_smooth = yt * 0.96 + 0.02
    pos_weight = torch.tensor([(y_tr == 0).sum() / max(1.0, (y_tr == 1).sum())], dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)

    best_auc = 0.0
    best_state = None
    for _ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), batch_size):
            idx = perm[i : i + batch_size]
            logits = model(xt[idx])
            loss = F.binary_cross_entropy_with_logits(logits, yt_smooth[idx], pos_weight=pos_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(xv)).numpy()
            auc = roc_auc_numpy(y_va, val_probs)
            if auc >= best_auc:
                best_auc = auc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        val_probs = torch.sigmoid(model(xv)).numpy()
        real_mean_score = float(val_probs[y_va == 1].mean())
        fake_mean_score = float(val_probs[y_va == 0].mean())
        real_blend = float(np.mean([model.score_vector(v) for v in x_va[y_va == 1][:200]]))
        hard_blend = (
            float(np.mean([model.score_vector(v) for v in hard_val_x])) if hard_val_x is not None else None
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "in_dim": model.in_dim,
            "hidden_dim": model.hidden_dim,
            "mode": mode,
            "feature_names": list(FEATURE_NAMES),
        },
        out_dir / "discriminator.pt",
    )
    report = {
        "mode": mode,
        "val_auc": round(best_auc, 5),
        "val_real_mean_prob": round(real_mean_score, 4),
        "val_fake_mean_prob": round(fake_mean_score, 4),
        "val_real_blend_score": round(real_blend, 4),
        "val_hard_neg_blend_score": round(hard_blend, 4) if hard_blend is not None else None,
        "train_examples": len(x_tr),
        "val_examples": len(x_va),
    }
    (out_dir / "discriminator_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def load_discriminator(path: Path, device: torch.device | str = "cpu") -> HumanDiscriminator:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = HumanDiscriminator(
        in_dim=ckpt["in_dim"],
        hidden_dim=ckpt["hidden_dim"],
        mode=ckpt.get("mode", "full"),
    )
    # Backwards-compatible load for older checkpoints without mahal_p50 buffer
    model.load_state_dict(ckpt["state_dict"], strict=False)
    model.to(device).eval()
    return model


def main() -> None:
    p = argparse.ArgumentParser(description="Train neural Human-vs-AI Writing Process Discriminator.")
    p.add_argument("--data-dir", type=Path, default=Path("prepared"))
    p.add_argument("--output-dir", type=Path, default=Path("checkpoints/discriminator"))
    p.add_argument("--mode", type=str, default="full", choices=("full", "macro"))
    p.add_argument("--synthetic-jsonl", type=Path, default=None)
    p.add_argument("--hard-neg-weight", type=int, default=8)
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--seed", type=int, default=20261125)
    args = p.parse_args()
    report = train_discriminator(
        args.data_dir,
        args.output_dir,
        mode=args.mode,
        synthetic_jsonl=args.synthetic_jsonl,
        hard_neg_weight=args.hard_neg_weight,
        epochs=args.epochs,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
