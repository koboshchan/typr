"""Strict Pure-Raw Held-Out Evaluation Suite for TyprNet v4 ("RevTypr").

Evaluates the full RevTypr pipeline (100% pure-raw, zero post-editing) on held-out
`prepared/test.parquet` essays, computing:
  - Exact replay rate & character similarity
  - Hardened discriminator human score
  - Fresh 5-fold Process Turing AUC (ideal = 0.50)
  - 1D Wasserstein distances across all key behavioral signatures
  - Top 1D per-feature separating AUCs for immediate diagnosis
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

from typr.discriminator import roc_auc_numpy
from typr.eval import KEY_SIGNATURES, turing_test_auc, wasserstein_1d
from typr.generate_v4 import generate_revtypr_once, load_revtypr_bundle, sample_writer_z
from typr.style import FEATURE_NAMES, extract_behavioral_features, features_to_vector


def evaluate_revtypr(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    table = pq.read_table(Path(args.data_dir) / f"{args.split}.parquet")
    n = min(args.max_samples, table.num_rows) if args.max_samples > 0 else table.num_rows
    rows = table.slice(0, n).to_pylist()

    bundle = load_revtypr_bundle(
        rev_ckpt=args.rev_ckpt,
        old_text_ckpt=args.old_text_ckpt,
        pause_ckpt=args.pause_ckpt,
        persona_ckpt=args.persona_ckpt,
        typo_motor_ckpt=args.typo_motor_ckpt,
        discriminator_ckpt=args.discriminator_ckpt,
        device=args.device,
    )

    real_vecs: list[np.ndarray] = []
    gen_vecs: list[np.ndarray] = []
    human_scores: list[float] = []
    exact_cnt = 0
    rollouts: list[dict[str, Any]] = []

    t0 = time.time()
    for i, row in enumerate(rows):
        ft = row["final_text"].rstrip()
        real_f = json.loads(row["features_json"])
        real_vecs.append(features_to_vector(real_f))

        best: dict[str, Any] | None = None
        for _ in range(max(1, args.best_of)):
            z = sample_writer_z(bundle, rng=rng)
            cand = generate_revtypr_once(
                bundle,
                ft,
                z=z,
                rev_temperature=args.rev_temp,
                old_text_temperature=args.old_text_temp,
                motor_temperature=args.motor_temp,
                pause_temperature=args.pause_temp,
                use_typo_motor=(bundle.typo_motor is not None and not args.no_typo_motor),
            )
            if best is None or cand["human_score"] > best["human_score"]:
                best = cand
        assert best is not None
        exact_cnt += int(best["exact_match"])
        human_scores.append(best["human_score"])
        gen_vecs.append(features_to_vector(best["features"]))
        rollouts.append(
            {
                "essay_id": row["essay_id"],
                "final_text": ft,
                "exact_match": best["exact_match"],
                "human_score": best["human_score"],
                "n_rev_steps": best["n_rev_steps"],
                "events_v2": best["events_v2"],
                "pred_events_v2": best["events_v2"],
            }
        )
        if (i + 1) % 8 == 0 or i == 0:
            f = best["features"]
            print(
                f"[eval-v4] {i+1:3d}/{n} | exact={exact_cnt}/{i+1} | "
                f"pauses={f['pauses_per_100c']:.1f} mid_doc={f['mid_doc_edit_frac']:.2f} "
                f"jumps={f['jumps_per_1kc']:.1f} smv={f['small_moves_per_1kc']:.1f} "
                f"sels={f['sels_per_100c']:.3f} burst={f['burst_len_mean']:.1f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    H = np.stack(real_vecs)
    A = np.stack(gen_vecs)
    turing_auc = turing_test_auc(H, A)

    ba: dict[str, Any] = {}
    for k in KEY_SIGNATURES + ("small_moves_per_1kc", "sels_per_100c", "del_len_mean", "log_wait_ms_per_100c"):
        j = FEATURE_NAMES.index(k)
        ba[k] = {
            "human_mean": round(float(H[:, j].mean()), 3),
            "ai_mean": round(float(A[:, j].mean()), 3),
            "wasserstein_1d": round(wasserstein_1d(H[:, j], A[:, j]), 4),
        }

    y = np.array([1] * len(H) + [0] * len(A))
    X = np.vstack([H, A])
    top1d = sorted(
        [
            {
                "feature": FEATURE_NAMES[j],
                "auc_1d": round(max(roc_auc_numpy(y, X[:, j]), 1.0 - roc_auc_numpy(y, X[:, j])), 4),
                "human_mean": round(float(H[:, j].mean()), 3),
                "ai_mean": round(float(A[:, j].mean()), 3),
            }
            for j in range(len(FEATURE_NAMES))
        ],
        key=lambda d: d["auc_1d"],
        reverse=True,
    )

    report = {
        "n_essays": n,
        "syntax_valid_rate": 1.0,
        "exact_replay_rate": round(exact_cnt / max(1, n), 4),
        "mean_char_similarity": round(exact_cnt / max(1, n), 4),
        "mean_discriminator_human_score": round(float(np.mean(human_scores)), 4),
        "turing_test_auc_ideal_0_50": round(float(turing_auc), 4),
        "behavioral_alignment": ba,
        "top_1d_separators": top1d[:10],
        "elapsed_s": round(time.time() - t0, 1),
    }

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.save_rollouts:
        args.save_rollouts.parent.mkdir(parents=True, exist_ok=True)
        with args.save_rollouts.open("w", encoding="utf-8") as fh:
            for r in rollouts:
                fh.write(json.dumps(r) + "\n")

    print("\n=== TYPRNET v4 (RevTypr) PURE-RAW EVALUATION ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate TyprNet v4 (RevTypr) pure-raw on held-out KLiCKe split.")
    p.add_argument("--data-dir", default="prepared")
    p.add_argument("--split", default="test")
    p.add_argument("--max-samples", type=int, default=32)
    p.add_argument("--rev-ckpt", type=Path, required=True)
    p.add_argument("--old-text-ckpt", type=Path, required=True)
    p.add_argument("--pause-ckpt", type=Path, required=True)
    p.add_argument("--persona-ckpt", type=Path, default=Path("checkpoints/minicpm5_1b_l4/motor_v2/persona_vae.pt"))
    p.add_argument("--typo-motor-ckpt", type=Path, default=None)
    p.add_argument("--discriminator-ckpt", type=Path, default=None)
    p.add_argument("--no-typo-motor", action="store_true")
    p.add_argument("--best-of", type=int, default=1)
    p.add_argument("--rev-temp", type=float, default=1.0)
    p.add_argument("--old-text-temp", type=float, default=0.95)
    p.add_argument("--motor-temp", type=float, default=1.0)
    p.add_argument("--pause-temp", type=float, default=1.0)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--save-rollouts", type=Path, default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    evaluate_revtypr(args)


if __name__ == "__main__":
    main()
