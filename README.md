# typr

Predict a **synthetic keystroke event stream** from a finished essay. typr full-fine-tunes Qwen3-0.6B on KLiCKe writing-process data, then replays generated edits in memory to check what text they produce.

> [!IMPORTANT]
> A finished essay does not identify its original writing history. This is a conditional generation experiment, not a way to recover someone's actual keystrokes. There is no editor automation or document-history integration.

[Get started](#get-started) · [Data and encoding](#data-and-encoding) · [Train](#train) · [Evaluate](#evaluate) · [Colab pilot](#colab-pilot)

## Get started

Use Python 3.10+ and PyTorch 2.6+. Run the CPU tests before allocating a GPU. They build a tiny random Qwen3 model and local Parquet fixture without downloading pretrained weights.

```sh
git clone https://github.com/koboshchan/typr.git
cd typr
python -m venv .venv
. .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e '.[test]'
OMP_NUM_THREADS=2 pytest -q
typr --help
```

The repository is private, so cloning requires access. For GPU training, install the appropriate CUDA-enabled PyTorch build in your training environment instead of the CPU wheel.

The 21 CPU tests cover loss masking, padding, overlength rejection, Unicode and escapes, paste/EOS collisions, invalid cursor operations, writer leakage, checkpoint optimizer/RNG state, resume, and sampled generation. CI runs the same test suite.

## Data and encoding

The prepared dataset is [koboshchan/klicke-events](https://huggingface.co/datasets/koboshchan/klicke-events), derived from the [KLiCKe Corpus](https://github.com/terryyutian/KLiCKe-Corpus). Access is private. Authenticate through your Hugging Face login or an environment-provided `HF_TOKEN`, never a committed token.

```sh
hf download koboshchan/klicke-events --repo-type dataset --local-dir data/klicke-events
```

Supply the complete Parquet directory for cross-split checks. Each row needs `essay_id`, `writer_id`, `split`, `final_text`, and a serialized `events` string. Accepted splits are `train`, `val`, and `test`; `validation` and `valid` map to `val`. Duplicate essay IDs and writer IDs appearing in different splits are rejected. Input files are never modified.

The CPU audit replayed all 4,829 prepared rows successfully.

| Split | Prepared rows | Retained at 8,192 combined tokens | Dropped |
| --- | ---: | ---: | ---: |
| Train | 4,346 | 4,344 | 2 |
| Validation | 243 | 243 | 0 |
| Test | 240 | 240 | 0 |

Writer-disjoint means disjoint source writer IDs. It does not establish that every source recording came from a different person.

Training examples concatenate the essay, `<START>`, normalized events, and `<END>`. The essay and START labels are masked with `-100`; only events and EOS contribute to loss. Overlength examples are dropped rather than truncated. Change the limit with `--max-length`; counts are saved in `data_stats.json`.

The stream combines escaped text with wait, movement, deletion, and paste tokens.

| Event | Meaning |
| --- | --- |
| `<W_500>`, `<W_1s>` | A quantized pause |
| `<MOVE_-3>`, `<MOVE_+2>` | Relative cursor movement |
| `<DEL_2>` | Backspace two characters |
| `<FDEL_1>`, `<SEL_2>` | Remove characters ahead of the cursor |
| `<PASTE>…<PASTE_END>` | A pasted span |
| `<END>` | End of the generated sequence |

Cursor positions use Python Unicode codepoints. The adapter structurally renames the dataset's native paste-closing `<END>` to `<PASTE_END>`, reserving END for EOS without editing the dataset. Escaped literal delimiter text stays ordinary text. Every dataset event token plus PASTE_END, START, and END is added to the tokenizer; model embeddings are resized. No chat template is used.

## Train

```sh
typr train \
  --data data/klicke-events/data \
  --special-tokens data/klicke-events/special_tokens.json \
  --model Qwen/Qwen3-0.6B \
  --output outputs/typr \
  --epochs 3 --lr 1e-4 --batch-size 1 --grad-accum 8 \
  --save-steps 100 --eval-steps 100
```

All parameters are trainable. Defaults are bf16, SDPA, gradient checkpointing, AdamW, cosine decay, and 3% warmup. There are no adapters, quantization, packing, or required fused kernels. GPU training requires CUDA and bf16 support, with no silent fp16 fallback. `--attention flash_attention_2` requires a compatible, separately installed FlashAttention build.

`--model LiquidAI/LFM2.5-350M-Base` selects the alternative model. Its memory use has not been benchmarked here. Base-model and dataset terms apply independently of this repository's code license.

### Checkpoints and resume

```sh
# Resume the latest full local checkpoint with the original run arguments.
typr train --data data/klicke-events/data \
  --special-tokens data/klicke-events/special_tokens.json \
  --output outputs/typr --resume auto
```

Keep the same data, tokenizer, model, scheduler configuration, and training arguments. `checkpoint-N/` contains model weights, tokenizer, optimizer, scheduler, RNG, and Trainer state. `final/` is for inference, not exact training resume. An output directory already containing checkpoints requires explicit resume.

For remote recovery, add `--mirror-repo YOUR_PRIVATE_MODEL_REPO --hub-prefix runs/UNIQUE_RUN`. To restore the latest complete remote checkpoint, use `--restore-repo YOUR_PRIVATE_MODEL_REPO` with the same prefix and run settings.

Mirrors are private Hugging Face **model repositories**, not buckets. Uploads are synchronous. A checkpoint receives a `.complete` marker only after upload finishes; restore ignores unmarked uploads. Remote checkpoints remain stored until you manage them yourself. Preemption can still lose everything since the last completed checkpoint. There are no background uploaders or automatic retry controllers.

> [!WARNING]
> `--max-seconds` requests a graceful stop at an optimizer boundary. It does not impose a hard runtime deadline or release a GPU. SIGTERM/SIGINT also request a boundary save, which needs enough termination grace. Budget separately for setup, checkpointing, evaluation, downloads, and runtime deletion.

For bounded pilots, `--eval-limit N` restricts training-time validation to the first N retained rows. `--skip-final-eval` and `--sample-count 0` can reserve more time for export. Neither replaces an external allocation deadline.

## Evaluate

```sh
typr eval --model outputs/typr/final \
  --data data/klicke-events/data --split val \
  --sample-count 16 --temperature .8 --output outputs/eval.json

typr baseline --data data/klicke-events/data \
  --split val --output outputs/baseline.json

typr replay synthetic-completion.txt --output outputs/replay.json
```

Evaluation measures target-only validation loss, replay validity, EOS completion, final-text match, character Levenshtein distance, normalized distance, deleted/inserted edit rate, and pause histograms against references. Samples are marked synthetic.

Final-text comparison strips generated trailing whitespace to match dataset canonicalization. A valid prefix is not necessarily a completed stream. Generation can hit `--max-new-tokens` before EOS, even when the reference fits in the context window. Validation loss is Trainer's aggregate of batch losses, not a corpus token-weighted NLL. Standalone evaluation uses the full retained split.

The append-only baseline types the given essay with occasional fixed pauses. On the 243 validation rows it achieved 100% final match and valid completion, with zero editing versus a reference mean deleted/inserted ratio of 0.1701. Copying supplied text makes final match trivial; that score alone says nothing about realistic writing behavior.

When a training run reaches export, it writes the following files.

| File | Contents |
| --- | --- |
| `data_stats.json` | Retained/dropped rows and target-token counts |
| `benchmark.json` | Actual optimizer steps/sec, nonpadding input and target tokens/sec, CUDA allocated/reserved peak bytes, and available loss metrics |
| `loss_curve.json` | Step-indexed training logs and elapsed time |
| `samples.json` | Sampled synthetic streams, replay text, errors, completion, and comparison metrics |
| `checkpoint-N/` | Full resumable training state |
| `final/` | Inference model and tokenizer |

## Colab pilot

The single November 21, 2026 pilot used an **A100 standard runtime**, not high-RAM. CPU preflight passed all 21 tests before that allocation. It used Qwen3-0.6B full fine-tuning, an 8,192-token limit, batch size 1, gradient accumulation 4, and checkpoint saves every 50 steps.

**Outcome: incomplete.** The external supervisor timed out the remote execution and released the runtime before a results archive was available. No checkpoint was exported, and no second allocation or training retry was made.

| Observation | Captured result |
| --- | --- |
| Last logged optimizer step | 724, at epoch 0.67 |
| Progress-bar training elapsed | 14 min 51 sec |
| Approximate rate from that progress line | 0.81 optimizer steps/sec, including checkpoint overhead; not exported benchmark telemetry |
| First / last logged batch loss | 10.9870 / 1.6571 |
| Mean of the last 20 logged batch losses | 1.902805 |
| Supervisor lifetime | 1,088.43 sec, including allocation/setup and teardown |
| Input/target tokens/sec | Unavailable |
| Peak allocated/reserved VRAM | Unavailable |
| Held-out loss, sampled decode, replay match | Unavailable |

A CUDA allocator OOM warning appeared during training, but later steps continued. It does not establish the peak allocated VRAM or a terminal OOM. The recorded terminal failure was the external execution timeout.

These are partial console observations, not a completed benchmark or evidence of generation quality. The archive download failed because the archive did not exist, so `benchmark.json`, `loss_curve.json`, `samples.json`, and the hardware report could not be collected. Training-loss improvement alone is not a held-out result.

For manual runs, open [the Colab notebook](notebooks/train_colab.ipynb). Start on CPU, then select the intended A100 standard runtime and repeat setup because switching hardware deletes runtime files. Enter credentials through Colab Secrets. The notebook does not allocate GPUs, launch training on load, or retry automatically. After exporting results, choose **Runtime > Disconnect and delete runtime** and verify that the paid assignment is gone.

## Project layout

`src/typr/data.py` handles loading, tokenization, and loss masks. `events.py` parses and replays streams entirely in memory. `train.py` owns fine-tuning and checkpoint recovery; `evaluate.py` owns held-out loss and generation. `baseline.py` provides the append-only comparison, and `cli.py` exposes the commands. Tests live in `tests/test_typr.py`.

Only run trusted code and model artifacts. Remote model code is disabled, but exact optimizer resume uses PyTorch checkpoint deserialization and must not load untrusted checkpoints. The event replayer edits strings; it never executes stream contents. Keep tokens, raw essays, generated weights, and private logs out of Git.

### v2 correction experiment

`--edit-weight 4 --wait-power .35 --wait-floor .15` enables completion-only
weighted loss. DEL/FDEL/SEL/MOVE and paste boundary tokens are upweighted.
Rare wait buckets are **downweighted** using retained training-label frequencies;
inverse-frequency weighting would amplify the already overpredicted long pauses.
Defaults preserve the original unweighted objective. Prompt/padding labels remain
masked, and causal loss is shifted exactly once. Weighted evaluation loss is not
numerically comparable to v1's ordinary cross entropy.

The 4.57.6 tokenizer warning was a local-config Mistral detection false positive.
The v1 tokenizer's pre-tokenizer, vocabulary and merges match official Qwen3.
The loader explicitly leaves the Qwen regex unchanged. Do not apply Mistral's
regex replacement to this checkpoint.

`scripts/gcp_v2_job.py` describes the single authorized correction experiment:
initialize v1 final weights with a new optimizer, one epoch at 3e-5, and choose
temperature/top-p using only 16 seeded validation essays. Batched evaluation
raises the context to 16384 and the test batch time limit to 240 seconds. The
wall-clock limit applies to the entire batch, not separately to each essay.
The report includes the full requested 240-test cohort and the v1-overlap cohort
when time permits. Decoder and time-budget differences mean this is not an
architecture-only controlled A/B. All generated histories remain synthetic.
