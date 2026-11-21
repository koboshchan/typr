# typr

Predict **synthetic** keystroke events from final text. Qwen3-0.6B full fine-tuning, completion-only loss, writer-disjoint KLiCKe splits. This does not recover a person's actual writing history. Many event sequences produce the same essay. No editor automation or document-history integration is provided.

## Local setup

Python 3.10+ and PyTorch 2.6+ are required. For CPU tests, install a CPU PyTorch wheel first to avoid downloading CUDA packages.

```sh
python -m venv .venv
. .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e '.[test]'
pytest -q
```

The tests create their own tiny random Qwen3 model and Parquet fixture. They run entirely on CPU without downloading model weights. They check loss masks, padding, escapes, Unicode, cursor errors, leakage, checkpoint optimizer/RNG state, resume and sampled decode.

## Dataset

Use a directory of Parquet files with essay_id, writer_id, split, final_text and events. split must be train, val or test; validation/valid aliases are accepted. Duplicate essay IDs and writer overlap across splits are rejected. Keep the full directory as input for cross-split leakage checks. The loader does not mutate input files.

The private prepared dataset is koboshchan/klicke-events. Download it with your own HF_TOKEN:

```sh
hf download koboshchan/klicke-events --repo-type dataset --local-dir data/klicke-events
```

Native events are escaped text plus <W_500>, <MOVE_-3>, <DEL_2>, <FDEL_1>, <SEL_2> and paste markers. DEL is backspace; FDEL/SEL remove characters ahead of the cursor. W suffixes map to milliseconds/seconds. Cursor offsets use Python Unicode codepoints, matching dataset preparation. Replay is only an in-memory string operation and never executes input.

Native <END> closes a paste. The training adapter structurally renames it to <PASTE_END>, then uses <END> exclusively as sequence EOS. Escaped literal text is preserved. No dataset edits are needed. The tokenizer adds every dataset special token plus <PASTE_END>, <START> and <END>, resizes model embeddings, and uses no chat template.

Input is final_text + <START> + normalized_events + <END>. Prompt labels, including START, are -100. Only events and EOS contribute to loss. Examples longer than 8192 combined tokens are dropped, never truncated; --max-length overrides the limit. The drop counts are saved to data_stats.json.

## Training

```sh
typr train --data data/klicke-events/data \
  --special-tokens data/klicke-events/special_tokens.json \
  --model Qwen/Qwen3-0.6B --output outputs/typr \
  --epochs 3 --lr 1e-4 --batch-size 1 --grad-accum 8 \
  --save-steps 100 --eval-steps 100
```

All parameters are trainable. GPU mode requires bf16 support and defaults to SDPA, gradient checkpointing, cosine decay, 3% warmup and AdamW. Use --attention flash_attention_2 only with a compatible separately installed flash-attn build. No packing or fused-kernel dependency is required. Set --model LiquidAI/LFM2.5-350M-Base for the alternative; its license applies to resulting weights. GPU memory for that alternative has not been benchmarked.

A CPU smoke can use --cpu --max-steps 2 --max-length 128 with the tiny model/fixture generated in tests. Do not try a full 8192-token production run on CPU.

## Resume and preemption

```sh
typr train ... --resume auto
typr train ... --mirror-repo koboshchan/typr-checkpoints --hub-prefix runs/experiment-1
typr train ... --restore-repo koboshchan/typr-checkpoints --hub-prefix runs/experiment-1
```

Use the same data, tokenizer, model, scheduler configuration and arguments for resume. Local checkpoint-N directories include model, optimizer, scheduler, RNG, tokenizer and Trainer state. --resume auto picks the latest local checkpoint. An existing output directory with checkpoints requires explicit resume. The final/ directory is for inference, not exact training resume.

Remote mirrors are synchronous private HF **model repositories**, not HF buckets. HF_TOKEN comes from the environment or standard HF login. Each complete checkpoint gets a .complete marker only after all files finish uploading; remote restore ignores partial uploads. Remote checkpoints are retained, so manage their storage intentionally. Spot termination may still lose work since the latest completed checkpoint. SIGTERM/SIGINT requests a save at the next optimizer boundary, but cannot guarantee enough termination grace. Set --save-steps to match the tolerated loss window. No background uploaders or retry controllers are spawned.

--max-seconds requests a graceful stop at an optimizer boundary, not a hard allocation deadline. Infrastructure must impose a separate external timeout and release the runtime. --skip-final-eval and --sample-count 0 help reserve time for teardown.

## Evaluation and the baseline

```sh
typr eval --model outputs/typr/final --data data/klicke-events/data \
  --split val --sample-count 16 --temperature .8 --output outputs/eval.json
typr baseline --data data/klicke-events/data --split val --output outputs/baseline.json
typr replay synthetic-completion.txt --output outputs/replay.json
```

--eval-limit N can restrict training-time validation to the first N retained rows for a bounded pilot; the standalone eval command uses the full split. A pilot loss is therefore not a full-split metric.

Evaluation reports target-only validation loss, sampled synthetic streams, replay validity, EOS completion, exact final match, character Levenshtein distance, normalized distance, deleted/inserted edit rate and pause histograms versus references. Text matching uses rstrip, because the dataset canonicalizes trailing whitespace. Incomplete but valid prefixes are separated by the completion metric. max-new-tokens may truncate a sample even when its full reference fits; use the completion flag.

The baseline simply types the supplied essay left to right with occasional fixed pauses. Its final-match score should be 100%, so that score alone is not evidence of human-like behavior. Real edit/pause distributions and held-out likelihood matter. Writer IDs in the source identify recordings as supplied; this does not establish that each recording is a unique human.

benchmark.json includes actual optimizer steps/sec, measured nonpadding input tokens/sec, target tokens/sec and CUDA allocated/reserved peak bytes. loss_curve.json includes step-indexed losses and elapsed time. Samples are always marked synthetic. Loss is masked correctly, but Trainer aggregates evaluation batch losses; it is not a corpus token-weighted NLL.

## Colab

Open notebooks/train_colab.ipynb. Run setup and tests on a CPU runtime first, then select an A100 standard runtime and repeat setup. Runtime files disappear when switching hardware. Credentials should be entered using Colab Secrets, not notebook source. The notebook never allocates GPUs, auto-retries, starts watchdogs or silently launches training on load.

Only run downloaded model/code from sources you trust. Remote model code is disabled. Do not load untrusted optimizer checkpoints: exact resume uses PyTorch checkpoint deserialization. Never commit access tokens, raw essays, generated checkpoints or private logs.
