#!/usr/bin/env bash
# TyprNet v4 Round-2 Targeted GRPO Polish (eliminating the remaining small_moves_per_1kc tell)
# 100% Real KLiCKe Data ONLY (zero synthetic data, zero post-editing!)
set -euo pipefail

DATA_DIR="${DATA_DIR:-prepared}"
OUT_ROOT="${OUT_ROOT:-checkpoints/v4_l4}"
PERSONA_CKPT="${PERSONA_CKPT:-checkpoints/minicpm5_1b_l4/motor_v2/persona_vae.pt}"
GCS_ROOT="${GCS_ROOT:-gs://typr-gen-lang-client-0555434098/runs/v4_l4}"

echo "=== [R2 Step 1/4] Generate 96 train-only macro rollouts from Round-1 GRPO best (~2-3 min) ==="
python3 -m typr.eval_v4 \
  --data-dir "$DATA_DIR" --split train --max-samples 96 \
  --rev-ckpt "$OUT_ROOT/rev_grpo/best/rev_pointer.pt" \
  --old-text-ckpt "$OUT_ROOT/old_text_net/old_text_net.pt" \
  --pause-ckpt "$OUT_ROOT/pause_net/pause_net.pt" \
  --persona-ckpt "$PERSONA_CKPT" \
  --no-typo-motor \
  --save-rollouts "$OUT_ROOT/train_rollouts_96_v4_grpo_r1_macro.jsonl" \
  --device cuda

echo "=== [R2 Step 2/4] Train Fresh Round-2 Hardened Macro Adversarial Critic ==="
python3 -m typr.discriminator \
  --data-dir "$DATA_DIR" \
  --mode macro \
  --output-dir "$OUT_ROOT/discriminator_macro_v4_r2" \
  --synthetic-jsonl "$OUT_ROOT/train_rollouts_96_v4_grpo_r1_macro.jsonl" \
  --hard-neg-weight 12 \
  --epochs 60

echo "=== [R2 Step 3/4] Round-2 Exact-by-Construction GRPO with Targeted small_moves Penalty (90 steps x G=6) ==="
python3 -m typr.train_rev_grpo \
  --data-dir "$DATA_DIR" \
  --rev-ckpt "$OUT_ROOT/rev_grpo/best/rev_pointer.pt" \
  --old-text-ckpt "$OUT_ROOT/old_text_net/old_text_net.pt" \
  --pause-ckpt "$OUT_ROOT/pause_net/pause_net.pt" \
  --persona-ckpt "$PERSONA_CKPT" \
  --discriminator-ckpt "$OUT_ROOT/discriminator_macro_v4_r2" \
  --output-dir "$OUT_ROOT/rev_grpo_r2" \
  --steps 90 --group-size 6 --eval-every 15 --lr 4e-5 --kl-coef 0.03 \
  --smv-weight 0.40 --jumps-weight 0.12 \
  --skip-motor-in-grpo --macro-reward --device cuda
gsutil -m rsync -r "$OUT_ROOT/rev_grpo_r2" "$GCS_ROOT/rev_grpo_r2" || true

echo "=== [R2 Step 4/4] Final Full 3-Layer Pure-Raw 64-Test Eval + Unseen Demos ==="
python3 -m typr.eval_v4 \
  --data-dir "$DATA_DIR" --split test --max-samples 64 \
  --rev-ckpt "$OUT_ROOT/rev_grpo_r2/best/rev_pointer.pt" \
  --old-text-ckpt "$OUT_ROOT/old_text_net/old_text_net.pt" \
  --pause-ckpt "$OUT_ROOT/pause_net/pause_net.pt" \
  --persona-ckpt "$PERSONA_CKPT" \
  --typo-motor-ckpt "$OUT_ROOT/typo_motor_v3/motor_net.pt" \
  --discriminator-ckpt "$OUT_ROOT/discriminator_v4" \
  --out-json "$OUT_ROOT/eval_v4_grpo_r2_raw_test64.json" \
  --save-rollouts "$OUT_ROOT/test_rollouts_64_v4_grpo_r2_raw.jsonl" \
  --device cuda

python3 -m typr.generate_v4 \
  --essay-file demo/unseen_essay.txt \
  --rev-ckpt "$OUT_ROOT/rev_grpo_r2/best/rev_pointer.pt" \
  --old-text-ckpt "$OUT_ROOT/old_text_net/old_text_net.pt" \
  --pause-ckpt "$OUT_ROOT/pause_net/pause_net.pt" \
  --persona-ckpt "$PERSONA_CKPT" \
  --typo-motor-ckpt "$OUT_ROOT/typo_motor_v3/motor_net.pt" \
  --discriminator-ckpt "$OUT_ROOT/discriminator_v4" \
  --best-of 4 --out-json demo/unseen_essay_events_v4_r2_raw.json --device cuda

python3 -m typr.generate_v4 \
  --essay-file demo/long_essay_1500w.txt \
  --rev-ckpt "$OUT_ROOT/rev_grpo_r2/best/rev_pointer.pt" \
  --old-text-ckpt "$OUT_ROOT/old_text_net/old_text_net.pt" \
  --pause-ckpt "$OUT_ROOT/pause_net/pause_net.pt" \
  --persona-ckpt "$PERSONA_CKPT" \
  --typo-motor-ckpt "$OUT_ROOT/typo_motor_v3/motor_net.pt" \
  --discriminator-ckpt "$OUT_ROOT/discriminator_v4" \
  --best-of 2 --out-json demo/long_essay_1500w_events_v4_r2_raw.json --device cuda

echo "=== TYPR_V4_R2_COMPLETE ==="
