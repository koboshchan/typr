#!/usr/bin/env bash
# TyprNet v4 Round-4 GRPO: Closing the Layer-1 Macro Deletion Richness Gap (5.7 -> 14-16 del_chars/100c)
# + Calibrated Full-Stack HumanDiscriminator
# 100% Real KLiCKe Data ONLY (zero synthetic data, zero post-editing!)
set -euo pipefail

DATA_DIR="${DATA_DIR:-prepared}"
OUT_ROOT="${OUT_ROOT:-checkpoints/v4_l4}"
PERSONA_CKPT="${PERSONA_CKPT:-checkpoints/minicpm5_1b_l4/motor_v2/persona_vae.pt}"
GCS_ROOT="${GCS_ROOT:-gs://typr-gen-lang-client-0555434098/runs/v4_l4}"

echo "=== [R4 Step 1/5] Generate 96 Train-Only Macro Rollouts from R3 Best ==="
python3 -m typr.eval_v4 \
  --data-dir "$DATA_DIR" --split train --max-samples 96 \
  --rev-ckpt "$OUT_ROOT/rev_grpo_r3/best/rev_pointer.pt" \
  --old-text-ckpt "$OUT_ROOT/old_text_net/old_text_net.pt" \
  --pause-ckpt "$OUT_ROOT/pause_net/pause_net.pt" \
  --persona-ckpt "$PERSONA_CKPT" \
  --no-typo-motor \
  --save-rollouts "$OUT_ROOT/train_rollouts_96_v4_grpo_r3_macro.jsonl" \
  --device cuda

echo "=== [R4 Step 2/5] Train Fresh Round-4 Hardened Macro Critic ==="
python3 -m typr.discriminator \
  --data-dir "$DATA_DIR" \
  --mode macro \
  --output-dir "$OUT_ROOT/discriminator_macro_v4_r4" \
  --synthetic-jsonl "$OUT_ROOT/train_rollouts_96_v4_grpo_r3_macro.jsonl" \
  --hard-neg-weight 12 \
  --epochs 60

echo "=== [R4 Step 3/5] Round-4 Exact-by-Construction GRPO (150 steps x G=6, del_weight=0.75 + smv_thresh=7.0) ==="
python3 -m typr.train_rev_grpo \
  --data-dir "$DATA_DIR" \
  --rev-ckpt "$OUT_ROOT/rev_grpo_r3/best/rev_pointer.pt" \
  --old-text-ckpt "$OUT_ROOT/old_text_net/old_text_net.pt" \
  --pause-ckpt "$OUT_ROOT/pause_net/pause_net.pt" \
  --persona-ckpt "$PERSONA_CKPT" \
  --discriminator-ckpt "$OUT_ROOT/discriminator_macro_v4_r4" \
  --output-dir "$OUT_ROOT/rev_grpo_r4" \
  --steps 150 --group-size 6 --eval-every 15 --lr 4e-5 --kl-coef 0.015 \
  --smv-weight 0.55 --smv-thresh 7.0 --jumps-weight 0.15 --del-weight 0.75 \
  --skip-motor-in-grpo --macro-reward --device cuda
gsutil -m rsync -r "$OUT_ROOT/rev_grpo_r4" "$GCS_ROOT/rev_grpo_r4" || true

echo "=== [R4 Step 4/5] Generate 96 Full-Stack Train Rollouts (R4 + OldTextLLM) & Train Calibrated Full HumanDiscriminator ==="
python3 -m typr.eval_v4 \
  --data-dir "$DATA_DIR" --split train --max-samples 96 \
  --rev-ckpt "$OUT_ROOT/rev_grpo_r4/best/rev_pointer.pt" \
  --old-text-ckpt "$OUT_ROOT/old_text_llm" \
  --pause-ckpt "$OUT_ROOT/pause_net/pause_net.pt" \
  --persona-ckpt "$PERSONA_CKPT" \
  --typo-motor-ckpt "$OUT_ROOT/typo_motor_v3/motor_net.pt" \
  --old-text-temp 1.0 \
  --save-rollouts "$OUT_ROOT/train_rollouts_96_v4_r4_full_llm.jsonl" \
  --device cuda

python3 -m typr.discriminator \
  --data-dir "$DATA_DIR" \
  --mode full \
  --output-dir "$OUT_ROOT/discriminator_v4_r4" \
  --synthetic-jsonl "$OUT_ROOT/train_rollouts_96_v4_r4_full_llm.jsonl" \
  --hard-neg-weight 10 \
  --epochs 60
gsutil -m rsync -r "$OUT_ROOT/discriminator_v4_r4" "$GCS_ROOT/discriminator_v4_r4" || true

echo "=== [R4 Step 5/5] Final Strict Pure-Raw 64-Test Eval ==="
python3 -m typr.eval_v4 \
  --data-dir "$DATA_DIR" --split test --max-samples 64 \
  --rev-ckpt "$OUT_ROOT/rev_grpo_r4/best/rev_pointer.pt" \
  --old-text-ckpt "$OUT_ROOT/old_text_llm" \
  --pause-ckpt "$OUT_ROOT/pause_net/pause_net.pt" \
  --persona-ckpt "$PERSONA_CKPT" \
  --typo-motor-ckpt "$OUT_ROOT/typo_motor_v3/motor_net.pt" \
  --discriminator-ckpt "$OUT_ROOT/discriminator_v4_r4" \
  --old-text-temp 1.0 \
  --best-of 1 \
  --out-json "$OUT_ROOT/eval_v4_r4_llm_raw_test64.json" \
  --save-rollouts "$OUT_ROOT/test_rollouts_64_v4_r4_llm_raw.jsonl" \
  --device cuda

echo "=== TYPR_V4_R4_COMPLETE ==="
