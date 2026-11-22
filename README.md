<div align="center">

<strong>typr</strong>

Generate synthetic writing-process events from finished text.

[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

[Get started](#get-started) · [Data](#data-and-encoding) · [Train](#train) · [Evaluate](#evaluate) · [Results](#results)

</div>

typr full-fine-tunes Qwen3-0.6B on KLiCKe writing-process data, then replays generated typing, pauses, cursor moves, deletions, and pastes in memory. It includes dataset audits, resumable training, held-out evaluation, and an append-only baseline.

**v1 is the kept model.** The v2 correction experiment increased editing and exact matches on the overlap cohort, but regressed replay validity, completion, character error, and pause distribution. It is not the recommended checkpoint.

> [!IMPORTANT]
> A finished essay does not identify its original writing history. All generated histories are synthetic. This is a research experiment, not authentic document history, editor automation, or a document-history integration.

<a id="get-started"></a>
**Get started**

Use Python 3.10+ and PyTorch 2.6+. This repository and the prepared dataset require access. Run the CPU tests before allocating a GPU; they use a tiny random model and local Parquet fixtures without downloading pretrained weights.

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

For GPU training, install the appropriate CUDA-enabled PyTorch build instead of the CPU wheel. GPU training requires CUDA and bf16 support; there is no silent fp16 fallback. See [pyproject.toml](pyproject.toml) for dependency bounds.

<a id="data-and-encoding"></a>
**Data and encoding**

The private prepared dataset, [koboshchan/klicke-events](https://huggingface.co/datasets/koboshchan/klicke-events), derives from the [KLiCKe Corpus](https://github.com/terryyutian/KLiCKe-Corpus). Authenticate through your Hugging Face login or a privately supplied `HF_TOKEN`.

```sh
hf download koboshchan/klicke-events --repo-type dataset --local-dir data/klicke-events
```

Supply the complete Parquet directory for cross-split checks. Rows require `essay_id`, `writer_id`, `split`, `final_text`, and serialized `events`. Accepted splits are train, val, and test; valid and validation normalize to val. Duplicate essay IDs and source writer IDs appearing in multiple splits are rejected. Input files are never modified.

| Split | Prepared rows | Retained at 8,192 combined tokens |
| --- | --- | --- |
| Train | 4,346 | 4,344 |
| Validation | 243 | 243 |
| Test | 240 | 240 |

Writer-disjoint means disjoint source writer IDs, not verified distinct people. The CPU audit successfully replayed all 4,829 prepared rows.

Examples concatenate the essay, `<START>`, normalized events, and `<END>`. Essay and START labels are masked; loss covers only the completion. Overlength examples are dropped, not truncated. Added event tokens resize the model embeddings; no chat template is used.

| Event | Meaning |
| --- | --- |
| `<W_500>`, `<W_1s>` | Quantized pause |
| `<MOVE_-3>`, `<MOVE_+2>` | Relative cursor movement |
| `<DEL_2>` | Backspace two characters |
| `<FDEL_1>`, `<SEL_2>` | Delete ahead of the cursor |
| `<PASTE>…<PASTE_END>` | Pasted span |
| `<END>` | End of generation |

Cursor positions use Python Unicode codepoints. The adapter renames the dataset's native paste-closing END token to PASTE_END, reserving END for sequence completion. Escaped literal delimiter text remains ordinary text.

<a id="train"></a>
**Train**

```sh
typr train \
  --data data/klicke-events/data \
  --special-tokens data/klicke-events/special_tokens.json \
  --model Qwen/Qwen3-0.6B \
  --output outputs/typr \
  --epochs 3 --lr 1e-4 --batch-size 1 --grad-accum 8 \
  --save-steps 100 --eval-steps 100
```

Defaults use full fine-tuning, bf16, SDPA, gradient checkpointing, AdamW, cosine decay, and 3% warmup. There are no adapters, quantization, or packing. `--attention flash_attention_2` needs a compatible separate FlashAttention installation. `--model LiquidAI/LFM2.5-350M-Base` selects an alternative whose memory use has not been benchmarked here.

To resume, repeat the original run arguments and add `--resume auto`. Keep the same data, tokenizer, model, and schedule. `checkpoint-N/` contains weights, tokenizer, optimizer, scheduler, RNG, and Trainer state; `final/` is for inference, not exact training resume.

Private Hugging Face model repositories can hold synchronous checkpoint mirrors. Use `--mirror-repo YOUR_PRIVATE_MODEL_REPO --hub-prefix runs/UNIQUE_RUN`; restore with `--restore-repo` and the same prefix and run settings. Restore accepts only checkpoints carrying a completed-upload `.complete` marker. There are no background uploaders or automatic retry controllers.

> [!WARNING]
> `--max-seconds` requests a graceful stop at an optimizer boundary. It is not a hard deadline and does not release a GPU. Budget separately for setup, checkpointing, evaluation, downloads, and allocation deletion. SIGTERM/SIGINT also need enough grace to save.

For bounded pilots, `--eval-limit N`, `--skip-final-eval`, and `--sample-count 0` reduce evaluation/export overhead. None replaces an external allocation deadline.

<a id="evaluate"></a>
**Evaluate and replay**

```sh
typr eval --model outputs/typr/final \
  --data data/klicke-events/data --split val \
  --sample-count 16 --temperature .8 --output outputs/eval.json

typr baseline --data data/klicke-events/data \
  --split val --output outputs/baseline.json

typr replay synthetic-completion.txt --output outputs/replay.json
```

Evaluation reports target-only validation loss, replay validity, completion, final-text match, character Levenshtein distance, normalized distance, deleted/inserted edit rate, and pause histograms. Comparisons strip trailing whitespace to match dataset canonicalization. A valid prefix need not be complete; generation may reach its token or time limit before EOS.

The append-only baseline copies the supplied essay with fixed occasional pauses. Its 100% validation final match and valid completion are trivial by construction, not evidence of realistic revision behavior. It makes zero edits.

| Output | Contents |
| --- | --- |
| `data_stats.json` | Retained/dropped rows and target-token counts |
| `benchmark.json` | Throughput, CUDA memory peaks, and available loss metrics |
| `loss_curve.json` | Step-indexed logs and elapsed time |
| `samples.json` | Synthetic streams, replay errors, completion, and comparison metrics |
| `checkpoint-N/` | Full resumable training state |
| `final/` | Inference weights and tokenizer |

<a id="results"></a>
**Results and model choice**

The completed v1 run used an A100 80 GB for three epochs and 3,258 optimizer steps. Its reported training runtime was 3,852 seconds, with 6,505 nonpadding tokens/sec and 4,971 target tokens/sec. Peak allocated VRAM was 19,658,939,392 bytes. Training-time validation used only 32 essays.

Both columns below cover the same 90 test IDs. V2's larger partial cohort is reported separately.

| Metric | v1, kept | v2, not promoted |
| --- | --- | --- |
| Exact final-text match | 7.78% | 15.56% |
| Valid replay | 85.56% | 64.44% |
| Completed stream | 62.22% | 41.11% |
| Mean normalized character distance, lower is better | 0.1065 | 0.2096 |
| Deleted / inserted characters | 0.0270 | 0.2183 |
| Reference deleted / inserted characters | 0.1660 | 0.1660 |

V1 evaluated 90 of 240 test essays in deterministic source order. V2 evaluated 200 of 240; on that larger partial cohort, exact match was 11% and validity 66%. These are not full-test estimates.

> [!NOTE]
> The overlap comparison is not a controlled training-only A/B. V1 used sequential decoding, an 8,192-token context, and 55 seconds per sample. V2 used batched decoding, a 16,384-token context, and 240 seconds per batch. V2's decoder was selected using 16 validation essays.

V2 initialized from v1 with a fresh optimizer and trained one epoch at 3e-5. Its completion-only weighted loss upweighted edit events and downweighted rare wait buckets using training-label frequencies. Defaults remain unweighted. Weighted loss is not numerically comparable with v1 cross entropy.

The Transformers 4.57.6 local-config Mistral warning was audited as a false positive. V1's vocabulary, merges, and pre-tokenizer match official Qwen3. Do not apply Mistral's regex replacement.

Read the sanitized [v1 report](results/gcp-flex-nov21.json) and [v2 report](results/gcp-flex-v2-nov21.json) for checkpoint references, cohort details, artifacts, and limitations. V2's original supervisor archive and full VM log were not recovered; its report records that gap. The earlier [failed setup report](results/gcp-nov21-failed.json) is separate from the completed v1 run.

**Development and manual pilots**

[CPU CI](.github/workflows/test.yml) covers masking, padding, event escaping, cursor errors, writer leakage, checkpoint/resume state, weighted loss, and batched evaluation. [src/typr/cli.py](src/typr/cli.py) defines the command options; [events.py](src/typr/events.py) parses and replays strings in memory, while [train.py](src/typr/train.py) handles training and recovery.

The [Colab notebook](notebooks/train_colab.ipynb) is a manual pilot workflow. Start on CPU, select the intended GPU only after preflight, and repeat setup after switching hardware. Use Colab Secrets for credentials. The notebook does not allocate or train on load. Export artifacts, disconnect and delete the runtime, and verify the paid assignment is gone.

Only load trusted model artifacts and checkpoints. Exact optimizer resume uses PyTorch deserialization. The event replayer edits strings and never executes event contents. Keep raw essays, event histories, weights, private logs, and credentials out of Git.

Code is [MIT licensed](LICENSE). Dataset and base-model terms apply separately.

### Experimental exact-replay decoding

Use the kept v1 checkpoint with `typr eval --constrained`. This decoder reserves
a constructive repair sequence before accepting each sampled action. It ends
with the **literal supplied target**, including trailing whitespace, or rejects
the request before generation if its initial repair witness cannot fit.
The evaluation path asserts strict replay validity, exact text and END.

This is intentionally a conservative grammar, not a complete reachability mask.
It supports append typing, reversible ASCII typos, single-character backspaces,
waits and an optional whole-suffix paste. Cursor movements, forward deletion and
selection are excluded. Unicode characters, escaped delimiters and repair/paste
macros can force multiple tokens after their sampled first token. Shared first
tokens choose one safe action deterministically. These restrictions change the
model distribution; exact reconstruction is guaranteed by the decoder, not
evidence that the model learned realistic writing histories.

`--edit-bias 2` adds 2 to legal backspace logits. It does not target a particular
edit rate. `--pause-temperature 1.3` flattens the conditional wait-duration
distribution while preserving the wait category's total logit mass before global
temperature/top-p filtering. `--pause-bias` independently changes wait frequency.
These example values are not validated calibration or held-out-selected settings.

Only single-sequence generation is supported. Use the normal `sample_rows`
path, which owns context/token budgets and verifies the final postcondition.
Changing generation stopping criteria, beams, repetition constraints or logits
processors can invalidate the assumptions and is not supported. An interruption
or external deadline cannot promise a completed stream. Atomic forced tokens are
reported separately as `forced_macro_tokens`; no post-generation text rewrite
is performed.

The first CPU smoke used the two shortest test essays, seed 42 and a deliberately
tight 384-token generation budget. Unconstrained v1 had 0/2 exact matches, 2/2 valid
streams, 1/2 completed streams and normalized character error 0.2091. Constrained
v1 had 2/2 strict exact, valid, completed streams and zero character error.
Both constrained samples used all 384 tokens; no forced macro tokens were needed.
Edit rate rose from 0.01765 to 0.05813, still far below the references' 0.25214.
Pause-distribution total variation changed from 0.14781 to 0.15089.

The illustrative edit bias +2 / pause temperature 1.3 combination also completed
exactly, but edit rate barely changed (0.05857) and pause TV worsened to 0.30795.
Do not adopt those settings as calibrated defaults. This tiny length-selected
smoke establishes execution and exact-replay behavior, not overall realism or a
representative quality improvement. The 384-token truncation is part of the
comparison, not the earlier full-budget v1 benchmark. Sanitized metrics are in
`results/v3-cpu-smoke.json`; no raw essays or event streams are committed.
