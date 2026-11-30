"""Human-Likeness & Replay-Fidelity Evaluation Suite.

Measures both sides of the problem on held-out val/test essays:
  1. Fidelity: syntax validity %, exact replay match %, mean character similarity / CER.
  2. Human-Likeness:
       - Mean HumanDiscriminator score (higher = closer to real KLiCKe writers),
       - Fresh Held-Out Process Turing AUC (trains a fresh 5-fold classifier to separate
         real human essays from generated outputs; 0.50 = indistinguishable from human!),
       - 1D Wasserstein distances across key behavioral signatures (pause rate, mid-word
         pause fraction, edit rate, typed/final ratio, mid-doc edit fraction, jump rate,
         burst length).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

from typr.codec import CodecError
from typr.discriminator import load_discriminator, roc_auc_numpy
from typr.generate import generate_candidates, load_maybe_macro_model
from typr.model import select_device, select_dtype
from typr.motor_net import load_motor_net
from typr.persona import load_persona_vae
from typr.style import FEATURE_NAMES, extract_behavioral_features, features_to_vector


def wasserstein_1d(u: np.ndarray, v: np.ndarray) -> float:
    """Exact 1D Earth Mover's Distance between two empirical samples."""
    u = np.sort(np.asarray(u, dtype=np.float64))
    v = np.sort(np.asarray(v, dtype=np.float64))
    grid = np.sort(np.concatenate([u, v]))
    if len(grid) < 2:
        return 0.0
    deltas = np.diff(grid)
    cdf_u = np.searchsorted(u, grid[:-1], side="right") / len(u)
    cdf_v = np.searchsorted(v, grid[:-1], side="right") / len(v)
    return float(np.sum(np.abs(cdf_u - cdf_v) * deltas))


def turing_test_auc(real_vecs: np.ndarray, gen_vecs: np.ndarray, folds: int = 5, seed: int = 42) -> float:
    """Fresh 5-fold logistic/MLP Turing test: 0.50 = indistinguishable from human, 1.00 = trivially fake."""
    n = min(len(real_vecs), len(gen_vecs))
    if n < 10:
        return float("nan")
    rng = np.random.default_rng(seed)
    r_idx = rng.permutation(len(real_vecs))[:n]
    g_idx = rng.permutation(len(gen_vecs))[:n]

    X = np.concatenate([real_vecs[r_idx], gen_vecs[g_idx]], axis=0)
    y = np.concatenate([np.ones(n), np.zeros(n)], axis=0)
    perm = rng.permutation(len(X))
    X, y = X[perm], y[perm]

    oof_preds = np.zeros(len(X), dtype=np.float64)
    fold_size = len(X) // folds

    for f in range(folds):
        lo = f * fold_size
        hi = len(X) if f == folds - 1 else (f + 1) * fold_size
        val_mask = np.zeros(len(X), dtype=bool)
        val_mask[lo:hi] = True

        x_tr, y_tr = X[~val_mask], y[~val_mask]
        x_va = X[val_mask]
        mu = x_tr.mean(axis=0)
        sd = np.maximum(x_tr.std(axis=0), 1e-4)
        xt = torch.tensor((x_tr - mu) / sd, dtype=torch.float32)
        yt = torch.tensor(y_tr, dtype=torch.float32)
        xv = torch.tensor((x_va - mu) / sd, dtype=torch.float32)

        torch.manual_seed(seed + f)
        clf = nn.Sequential(nn.Linear(X.shape[1], 32), nn.SiLU(), nn.Dropout(0.2), nn.Linear(32, 1))
        opt = torch.optim.AdamW(clf.parameters(), lr=3e-3, weight_decay=1e-2)
        for _ in range(80):
            loss = F.binary_cross_entropy_with_logits(clf(xt).squeeze(-1), yt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        clf.eval()
        with torch.no_grad():
            oof_preds[val_mask] = torch.sigmoid(clf(xv).squeeze(-1)).numpy()

    return roc_auc_numpy(y, oof_preds)


KEY_SIGNATURES = (
    "typed_to_final_ratio",
    "edits_per_100c",
    "mid_doc_edit_frac",
    "jumps_per_1kc",
    "pauses_per_100c",
    "pause_ctx_mid_word",
    "burst_len_mean",
)


def evaluate_predictions(
    real_rows: list[dict[str, Any]],
    pred_streams: list[tuple[str, Any]],
) -> dict[str, Any]:
    real_feats = [json.loads(r["features_json"]) for r in real_rows]
    real_vecs = np.stack([features_to_vector(f) for f in real_feats])

    gen_feats: list[dict[str, float]] = []
    valid_cnt = 0
    exact_cnt = 0
    sims: list[float] = []
    human_scores: list[float] = []

    for row, (stream, rb) in zip(real_rows, pred_streams):
        valid_cnt += int(rb.syntax_valid > 0.5)
        exact_cnt += int(rb.exact_match > 0.5)
        sims.append(rb.replay_sim)
        human_scores.append(rb.human_score)
        if rb.syntax_valid > 0.5:
            try:
                gen_feats.append(extract_behavioral_features(stream, row["final_text"], soft_anchor=True))
            except CodecError:
                pass

    n = len(real_rows)
    report: dict[str, Any] = {
        "n_essays": n,
        "syntax_valid_rate": round(valid_cnt / max(1, n), 4),
        "exact_replay_rate": round(exact_cnt / max(1, n), 4),
        "mean_char_similarity": round(float(np.mean(sims)), 4),
        "mean_cer": round(1.0 - float(np.mean(sims)), 4),
        "mean_discriminator_human_score": round(float(np.mean(human_scores)), 4),
    }

    if len(gen_feats) >= 10:
        gen_vecs = np.stack([features_to_vector(f) for f in gen_feats])
        report["turing_test_auc_ideal_0_50"] = round(turing_test_auc(real_vecs, gen_vecs), 4)
        dist_cmp = {}
        for k in KEY_SIGNATURES:
            idx = FEATURE_NAMES.index(k)
            r_col = real_vecs[:, idx]
            g_col = gen_vecs[:, idx]
            dist_cmp[k] = {
                "human_mean": round(float(r_col.mean()), 3),
                "ai_mean": round(float(g_col.mean()), 3),
                "wasserstein_1d": round(wasserstein_1d(r_col, g_col), 4),
            }
        report["behavioral_alignment"] = dist_cmp
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate replay fidelity and human-likeness on val/test.")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=Path("prepared"))
    p.add_argument("--split", type=str, default="val", choices=("val", "test"))
    p.add_argument("--discriminator", type=Path, default=Path("checkpoints/discriminator/discriminator.pt"))
    p.add_argument("--motor-ckpt", type=Path, default=None)
    p.add_argument("--persona-ckpt", type=Path, default=None)
    p.add_argument("--limit", type=int, default=32)
    p.add_argument("--best-of", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.935)
    p.add_argument("--top-p", type=float, default=0.985)
    p.add_argument("--motor-temperature", type=float, default=1.0)
    p.add_argument("--motor-top-p", type=float, default=1.0)
    p.add_argument("--no-proofread", action="store_true", help="Disable final MotorNet proofreading pass")
    p.add_argument("--raw-motor", action="store_true", help="Run MotorNet purely from learned weights (no QWERTY mask)")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--save-rollouts", type=Path, default=None, help="Optional JSONL to save predictions for adversarial discriminator retraining")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dtype", type=str, default="auto")
    p.add_argument("--quant", type=str, default="none", choices=("none", "int8", "int4"))
    args = p.parse_args()

    device = select_device(args.device)
    dtype = select_dtype(device, args.dtype)
    model, tokenizer, _ = load_maybe_macro_model(args.checkpoint, device=device, dtype=dtype, quant=args.quant)
    disc = load_discriminator(args.discriminator, device="cpu") if args.discriminator and args.discriminator.is_file() else None
    motor_net = load_motor_net(args.motor_ckpt, device=device) if args.motor_ckpt else None
    emp_latents = None
    if args.persona_ckpt and args.persona_ckpt.is_file():
        _, emp_latents = load_persona_vae(args.persona_ckpt, device=device)

    rows = pq.read_table(args.data_dir / f"{args.split}.parquet").to_pylist()[: args.limit]
    preds: list[tuple[str, Any]] = []
    rollout_file = args.save_rollouts.open("w", encoding="utf-8") if args.save_rollouts else None

    for idx, r in enumerate(rows):
        pz = emp_latents[idx % len(emp_latents)] if emp_latents is not None else None
        best_stream, best_rb = generate_candidates(
            model,
            tokenizer,
            r["final_text"],
            num_candidates=args.best_of,
            temperature=args.temperature,
            top_p=args.top_p,
            motor_temperature=args.motor_temperature,
            motor_top_p=args.motor_top_p,
            proofread=not args.no_proofread,
            raw_motor=args.raw_motor,
            discriminator=disc,
            motor_net=motor_net,
            persona_z=pz,
        )[0]
        preds.append((best_stream, best_rb))
        if rollout_file:
            rollout_file.write(
                json.dumps({"essay_id": r["essay_id"], "final_text": r["final_text"], "events_v2": best_stream}) + "\n"
            )
        print(
            f"[{idx+1}/{len(rows)}] id={r['essay_id']} exact={int(best_rb.exact_match)} "
            f"sim={best_rb.replay_sim:.4f} human={best_rb.human_score:.3f}",
            flush=True,
        )

    if rollout_file:
        rollout_file.close()

    report = evaluate_predictions(rows, preds)
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
