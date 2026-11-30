#!/usr/bin/env bash
# TyprNet v4 Round-3 GRPO + Calibrated OldTextLLM/QWERTY HumanDiscriminator
# 100% Real KLiCKe Data ONLY (zero synthetic data, zero post-editing!)
set -euo pipefail

DATA_DIR="${DATA_DIR:-prepared}"
OUT_ROOT="${OUT_ROOT:-checkpoints/v4_l4}"
PERSONA_CKPT="${PERSONA_CKPT:-checkpoints/minicpm5_1b_l4/motor_v2/persona_vae.pt}"
GCS_ROOT="${GCS_ROOT:-gs://typr-gen-lang-client-0555434098/runs/v4_l4}"

echo "=== [R3 Step 0/5] Baseline 64-Test Eval of R2 + Inference Fixes (OldTextLLM + QWERTY Mass) ==="
python3 -m typr.eval_v4 \
  --data-dir "$DATA_DIR" --split test --max-samples 64 \
  --rev-ckpt "$OUT_ROOT/rev_grpo_r2/best/rev_pointer.pt" \
  --old-text-ckpt "$OUT_ROOT/old_text_llm" \
  --pause-ckpt "$OUT_ROOT/pause_net/pause_net.pt" \
  --persona-ckpt "$PERSONA_CKPT" \
  --typo-motor-ckpt "$OUT_ROOT/typo_motor_v3/motor_net.pt" \
  --discriminator-ckpt "$OUT_ROOT/discriminator_v4" \
  --old-text-temp 1.0 \
  --out-json "$OUT_ROOT/eval_v4_r2_fixed_llm_test64.json" \
  --device cuda

echo "=== [R3 Step 1/5] Generate 96 Train-Only Macro Rollouts from R2 Best ==="
python3 -m typr.eval_v4 \
  --data-dir "$DATA_DIR" --split train --max-samples 96 \
  --rev-ckpt "$OUT_ROOT/rev_grpo_r2/best/rev_pointer.pt" \
  --old-text-ckpt "$OUT_ROOT/old_text_net/old_text_net.pt" \
  --pause-ckpt "$OUT_ROOT/pause_net/pause_net.pt" \
  --persona-ckpt "$PERSONA_CKPT" \
  --no-typo-motor \
  --save-rollouts "$OUT_ROOT/train_rollouts_96_v4_grpo_r2_macro.jsonl" \
  --device cuda

echo "=== [R3 Step 2/5] Train Fresh Round-3 Hardened Macro Critic ==="
python3 -m typr.discriminator \
  --data-dir "$DATA_DIR" \
  --mode macro \
  --output-dir "$OUT_ROOT/discriminator_macro_v4_r3" \
  --synthetic-jsonl "$OUT_ROOT/train_rollouts_96_v4_grpo_r2_macro.jsonl" \
  --hard-neg-weight 12 \
  --epochs 60

echo "=== [R3 Step 3/5] Round-3 Exact-by-Construction GRPO (120 steps x G=6, smv_thresh=7.5 + del_weight) ==="
python3 -m typr.train_rev_grpo \
  --data-dir "$DATA_DIR" \
  --rev-ckpt "$OUT_ROOT/rev_grpo_r2/best/rev_pointer.pt" \
  --old-text-ckpt "$OUT_ROOT/old_text_net/old_text_net.pt" \
  --pause-ckpt "$OUT_ROOT/pause_net/pause_net.pt" \
  --persona-ckpt "$PERSONA_CKPT" \
  --discriminator-ckpt "$OUT_ROOT/discriminator_macro_v4_r3" \
  --output-dir "$OUT_ROOT/rev_grpo_r3" \
  --steps 120 --group-size 6 --eval-every 15 --lr 3e-5 --kl-coef 0.025 \
  --smv-weight 0.55 --smv-thresh 7.5 --jumps-weight 0.15 --del-weight 0.18 \
  --skip-motor-in-grpo --macro-reward --device cuda
gsutil -m rsync -r "$OUT_ROOT/rev_grpo_r3" "$GCS_ROOT/rev_grpo_r3" || true

echo "=== [R3 Step 4/5] Generate 96 Full-Stack Train Rollouts (R3 + OldTextLLM + QWERTY) & Train Calibrated Full HumanDiscriminator ==="
python3 -m typr.eval_v4 \
  --data-dir "$DATA_DIR" --split train --max-samples 96 \
  --rev-ckpt "$OUT_ROOT/rev_grpo_r3/best/rev_pointer.pt" \
  --old-text-ckpt "$OUT_ROOT/old_text_llm" \
  --pause-ckpt "$OUT_ROOT/pause_net/pause_net.pt" \
  --persona-ckpt "$PERSONA_CKPT" \
  --typo-motor-ckpt "$OUT_ROOT/typo_motor_v3/motor_net.pt" \
  --old-text-temp 1.0 \
  --save-rollouts "$OUT_ROOT/train_rollouts_96_v4_r3_full_llm.jsonl" \
  --device cuda

python3 -m typr.discriminator \
  --data-dir "$DATA_DIR" \
  --mode full \
  --output-dir "$OUT_ROOT/discriminator_v4_r3" \
  --synthetic-jsonl "$OUT_ROOT/train_rollouts_96_v4_r3_full_llm.jsonl" \
  --hard-neg-weight 10 \
  --epochs 60
gsutil -m rsync -r "$OUT_ROOT/discriminator_v4_r3" "$GCS_ROOT/discriminator_v4_r3" || true

echo "=== [R3 Step 5/5] Final Strict Pure-Raw 64-Test Eval (best-of-1 & best-of-4) ==="
python3 -m typr.eval_v4 \
  --data-dir "$DATA_DIR" --split test --max-samples 64 \
  --rev-ckpt "$OUT_ROOT/rev_grpo_r3/best/rev_pointer.pt" \
  --old-text-ckpt "$OUT_ROOT/old_text_llm" \
  --pause-ckpt "$OUT_ROOT/pause_net/pause_net.pt" \
  --persona-ckpt "$PERSONA_CKPT" \
  --typo-motor-ckpt "$OUT_ROOT/typo_motor_v3/motor_net.pt" \
  --discriminator-ckpt "$OUT_ROOT/discriminator_v4_r3" \
  --old-text-temp 1.0 \
  --best-of 1 \
  --out-json "$OUT_ROOT/eval_v4_r3_llm_raw_test64.json" \
  --save-rollouts "$OUT_ROOT/test_rollouts_64_v4_r3_llm_raw.jsonl" \
  --device cuda

python3 -m typr.eval_v4 \
  --data-dir "$DATA_DIR" --split test --max-samples 64 \
  --rev-ckpt "$OUT_ROOT/rev_grpo_r3/best/rev_pointer.pt" \
  --old-text-ckpt "$OUT_ROOT/old_text_llm" \
  --pause-ckpt "$OUT_ROOT/pause_net/pause_net.pt" \
  --persona-ckpt "$PERSONA_CKPT" \
  --typo-motor-ckpt "$OUT_ROOT/typo_motor_v3/motor_net.pt" \
  --discriminator-ckpt "$OUT_ROOT/discriminator_v4_r3" \
  --old-text-temp 1.0 \
  --best-of 4 \
  --out-json "$OUT_ROOT/eval_v4_r3_llm_bo4_test64.json" \
  --device cuda

echo "=== TYPR_V4_R3_COMPLETE ==="
