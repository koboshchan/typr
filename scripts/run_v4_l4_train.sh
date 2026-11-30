#!/usr/bin/env bash
# TyprNet v4 ("RevTypr") Full Spot L4 Training + Exact-by-Construction GRPO + Pure-Raw Eval
# 100% Real KLiCKe Human Data ONLY (zero synthetic data, zero post-editing!)
set -euo pipefail

DATA_DIR="${DATA_DIR:-prepared}"
OUT_ROOT="${OUT_ROOT:-checkpoints/v4_l4}"
PERSONA_CKPT="${PERSONA_CKPT:-checkpoints/minicpm5_1b_l4/motor_v2/persona_vae.pt}"
GCS_ROOT="${GCS_ROOT:-gs://typr-gen-lang-client-0555434098/runs/v4_l4}"

mkdir -p "$OUT_ROOT"

echo "=== [Step 1/6] Train Full PauseNet (all 4,346 real KLiCKe essays) ==="
python3 -m typr.pause_net \
  --data-dir "$DATA_DIR" \
  --persona-ckpt "$PERSONA_CKPT" \
  --output-dir "$OUT_ROOT/pause_net" \
  --d-model 256 --epochs 10 --batch-size 16 --max-len 2048 --lr 1.5e-3 --device cuda
gsutil -m rsync -r "$OUT_ROOT/pause_net" "$GCS_ROOT/pause_net" || true

echo "=== [Step 2/6] Train Full TypoMotorNet v3 (--no-waits, KV-cached char pointer-gen) ==="
python3 -m typr.motor_net \
  --data-dir "$DATA_DIR" \
  --output-dir "$OUT_ROOT/typo_motor_v3" \
  --reuse-persona-ckpt "$PERSONA_CKPT" \
  --no-waits \
  --recovery-loss-weight 2.0 --action-loss-weight 1.0 \
  --d-model 256 --n-heads 8 --n-enc-layers 3 --n-dec-layers 4 \
  --batch-size 96 --epochs 8 --lr 5e-4 --device cuda
gsutil -m rsync -r "$OUT_ROOT/typo_motor_v3" "$GCS_ROOT/typo_motor_v3" || true

echo "=== [Step 3/6] Train Full CharOldTextNet (all ~113k real human deleted/replaced spans) ==="
python3 -m typr.old_text_lm \
  --data-dir "$DATA_DIR" \
  --persona-ckpt "$PERSONA_CKPT" \
  --output-dir "$OUT_ROOT/old_text_net" \
  --d-model 256 --n-heads 8 --n-enc-layers 3 --n-dec-layers 3 \
  --batch-size 128 --epochs 8 --lr 8e-4 --device cuda
gsutil -m rsync -r "$OUT_ROOT/old_text_net" "$GCS_ROOT/old_text_net" || true

echo "=== [Step 4/6] Train Full RevPointerNet (all ~308k real backward transitions) ==="
python3 -m typr.rev_pointer \
  --data-dir "$DATA_DIR" \
  --persona-ckpt "$PERSONA_CKPT" \
  --output-dir "$OUT_ROOT/rev_pointer_sft" \
  --d-model 256 --n-heads 8 --n-coarse-layers 4 --patch-stride 8 \
  --batch-size 32 --epochs 6 --lr 8e-4 --device cuda
gsutil -m rsync -r "$OUT_ROOT/rev_pointer_sft" "$GCS_ROOT/rev_pointer_sft" || true

echo "=== [Step 4b] Pure-Raw SFT Eval (test 32) & Train-Only Hard-Negative Rollouts (96 train essays) ==="
python3 -m typr.eval_v4 \
  --data-dir "$DATA_DIR" --split test --max-samples 32 \
  --rev-ckpt "$OUT_ROOT/rev_pointer_sft/rev_pointer.pt" \
  --old-text-ckpt "$OUT_ROOT/old_text_net/old_text_net.pt" \
  --pause-ckpt "$OUT_ROOT/pause_net/pause_net.pt" \
  --persona-ckpt "$PERSONA_CKPT" \
  --typo-motor-ckpt "$OUT_ROOT/typo_motor_v3/motor_net.pt" \
  --out-json "$OUT_ROOT/eval_v4_sft_raw_test32.json" \
  --save-rollouts "$OUT_ROOT/test_rollouts_32_v4_sft_raw.jsonl" \
  --device cuda

python3 -m typr.eval_v4 \
  --data-dir "$DATA_DIR" --split train --max-samples 96 \
  --rev-ckpt "$OUT_ROOT/rev_pointer_sft/rev_pointer.pt" \
  --old-text-ckpt "$OUT_ROOT/old_text_net/old_text_net.pt" \
  --pause-ckpt "$OUT_ROOT/pause_net/pause_net.pt" \
  --persona-ckpt "$PERSONA_CKPT" \
  --typo-motor-ckpt "$OUT_ROOT/typo_motor_v3/motor_net.pt" \
  --save-rollouts "$OUT_ROOT/train_rollouts_96_v4_sft.jsonl" \
  --device cuda

echo "=== [Step 5/6] Train Hardened v4 Adversarial Turing Critic (train-only negatives) ==="
python3 -m typr.discriminator \
  --data-dir "$DATA_DIR" \
  --output-dir "$OUT_ROOT/discriminator_v4" \
  --synthetic-jsonl "$OUT_ROOT/train_rollouts_96_v4_sft.jsonl" \
  --epochs 60

echo "=== [Step 6/6] Exact-by-Construction GRPO on RevPointerNet ==="
python3 -m typr.train_rev_grpo \
  --data-dir "$DATA_DIR" \
  --rev-ckpt "$OUT_ROOT/rev_pointer_sft/rev_pointer.pt" \
  --old-text-ckpt "$OUT_ROOT/old_text_net/old_text_net.pt" \
  --pause-ckpt "$OUT_ROOT/pause_net/pause_net.pt" \
  --persona-ckpt "$PERSONA_CKPT" \
  --typo-motor-ckpt "$OUT_ROOT/typo_motor_v3/motor_net.pt" \
  --discriminator-ckpt "$OUT_ROOT/discriminator_v4" \
  --output-dir "$OUT_ROOT/rev_grpo" \
  --steps 160 --group-size 6 --eval-every 20 --lr 5e-5 --kl-coef 0.04 --device cuda

echo "=== Final Pure-Raw Evaluations (test 32 & 64 + Unseen Demos) ==="
python3 -m typr.eval_v4 \
  --data-dir "$DATA_DIR" --split test --max-samples 64 \
  --rev-ckpt "$OUT_ROOT/rev_grpo/best/rev_pointer.pt" \
  --old-text-ckpt "$OUT_ROOT/old_text_net/old_text_net.pt" \
  --pause-ckpt "$OUT_ROOT/pause_net/pause_net.pt" \
  --persona-ckpt "$PERSONA_CKPT" \
  --typo-motor-ckpt "$OUT_ROOT/typo_motor_v3/motor_net.pt" \
  --discriminator-ckpt "$OUT_ROOT/discriminator_v4" \
  --out-json "$OUT_ROOT/eval_v4_grpo_raw_test64.json" \
  --save-rollouts "$OUT_ROOT/test_rollouts_64_v4_grpo_raw.jsonl" \
  --device cuda

python3 -m typr.generate_v4 \
  --essay-file demo/unseen_essay.txt \
  --rev-ckpt "$OUT_ROOT/rev_grpo/best/rev_pointer.pt" \
  --old-text-ckpt "$OUT_ROOT/old_text_net/old_text_net.pt" \
  --pause-ckpt "$OUT_ROOT/pause_net/pause_net.pt" \
  --persona-ckpt "$PERSONA_CKPT" \
  --typo-motor-ckpt "$OUT_ROOT/typo_motor_v3/motor_net.pt" \
  --discriminator-ckpt "$OUT_ROOT/discriminator_v4" \
  --best-of 4 --out-json demo/unseen_essay_events_v4_raw.json --device cuda

python3 -m typr.generate_v4 \
  --essay-file demo/long_essay_1500w.txt \
  --rev-ckpt "$OUT_ROOT/rev_grpo/best/rev_pointer.pt" \
  --old-text-ckpt "$OUT_ROOT/old_text_net/old_text_net.pt" \
  --pause-ckpt "$OUT_ROOT/pause_net/pause_net.pt" \
  --persona-ckpt "$PERSONA_CKPT" \
  --typo-motor-ckpt "$OUT_ROOT/typo_motor_v3/motor_net.pt" \
  --discriminator-ckpt "$OUT_ROOT/discriminator_v4" \
  --best-of 2 --out-json demo/long_essay_1500w_events_v4_raw.json --device cuda

echo "=== TYPR_V4_L4_PIPELINE_COMPLETE ==="
