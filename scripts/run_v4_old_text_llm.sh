#!/usr/bin/env bash
# Train OldTextLLM (MiniCPM5-1B LoRA) on all ~111k real KLiCKe deleted/replaced spans (~15 min on L4)
# Replaces 5.68M from-scratch CharOldTextNet so every abandoned draft is fluent, on-topic English!
set -euo pipefail

DATA_DIR="${DATA_DIR:-prepared}"
OUT_ROOT="${OUT_ROOT:-checkpoints/v4_l4}"
PERSONA_CKPT="${PERSONA_CKPT:-checkpoints/minicpm5_1b_l4/motor_v2/persona_vae.pt}"
GCS_ROOT="${GCS_ROOT:-gs://typr-gen-lang-client-0555434098/runs/v4_l4}"

echo "=== [OldTextLLM] LoRA-finetune openbmb/MiniCPM5-1B on all ~111k real KLiCKe spans ==="
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 -m typr.old_text_llm \
  --data-dir "$DATA_DIR" \
  --base-model openbmb/MiniCPM5-1B \
  --output-dir "$OUT_ROOT/old_text_llm" \
  --lora-r 16 --epochs 2 --batch-size 16 --grad-accum 2 --max-seq-len 192 --lr 2e-4 --device cuda
gsutil -m rsync -r "$OUT_ROOT/old_text_llm" "$GCS_ROOT/old_text_llm" || true

echo "=== [Demo 1] Regenerate unseen_essay.txt with OldTextLLM + typical human persona ==="
python3 -m typr.generate_v4 \
  --essay-file demo/unseen_essay.txt \
  --rev-ckpt "$OUT_ROOT/rev_grpo_r2/best/rev_pointer.pt" \
  --old-text-ckpt "$OUT_ROOT/old_text_llm" \
  --pause-ckpt "$OUT_ROOT/pause_net/pause_net.pt" \
  --persona-ckpt "$PERSONA_CKPT" \
  --typo-motor-ckpt "$OUT_ROOT/typo_motor_v3/motor_net.pt" \
  --discriminator-ckpt "$OUT_ROOT/discriminator_v4" \
  --persona-style typical --best-of 4 \
  --out-json demo/unseen_essay_events_v4_llm_raw.json --device cuda

echo "=== [Demo 2] Regenerate long_essay_1500w.txt with OldTextLLM + typical human persona ==="
python3 -m typr.generate_v4 \
  --essay-file demo/long_essay_1500w.txt \
  --rev-ckpt "$OUT_ROOT/rev_grpo_r2/best/rev_pointer.pt" \
  --old-text-ckpt "$OUT_ROOT/old_text_llm" \
  --pause-ckpt "$OUT_ROOT/pause_net/pause_net.pt" \
  --persona-ckpt "$PERSONA_CKPT" \
  --typo-motor-ckpt "$OUT_ROOT/typo_motor_v3/motor_net.pt" \
  --discriminator-ckpt "$OUT_ROOT/discriminator_v4" \
  --persona-style typical --best-of 2 \
  --out-json demo/long_essay_1500w_events_v4_llm_raw.json --device cuda

echo "=== [Eval] Pure-Raw 64-Test Eval with OldTextLLM (random unbiased personas) ==="
python3 -m typr.eval_v4 \
  --data-dir "$DATA_DIR" --split test --max-samples 64 \
  --rev-ckpt "$OUT_ROOT/rev_grpo_r2/best/rev_pointer.pt" \
  --old-text-ckpt "$OUT_ROOT/old_text_llm" \
  --pause-ckpt "$OUT_ROOT/pause_net/pause_net.pt" \
  --persona-ckpt "$PERSONA_CKPT" \
  --typo-motor-ckpt "$OUT_ROOT/typo_motor_v3/motor_net.pt" \
  --discriminator-ckpt "$OUT_ROOT/discriminator_v4" \
  --out-json "$OUT_ROOT/eval_v4_llm_raw_test64.json" \
  --save-rollouts "$OUT_ROOT/test_rollouts_64_v4_llm_raw.jsonl" \
  --device cuda

echo "=== TYPR_V4_OLD_TEXT_LLM_COMPLETE ==="
