<p align="center">
  <img src="assets/logo.svg" alt="Typr Logo" width="88" height="88" />
</p>

<h1 align="center">Typr (RevTypr v4)</h1>

<p align="center">
  <a href="https://huggingface.co/koboshchan/typr"><img src="https://img.shields.io/badge/HuggingFace-koboshchan%2Ftypr-FFD21E?logo=huggingface&logoColor=000" alt="Hugging Face Model" /></a>
  <a href="https://huggingface.co/datasets/koboshchan/klicke-events"><img src="https://img.shields.io/badge/Dataset-koboshchan%2Fklicke--events-FFD21E?logo=huggingface&logoColor=000" alt="Hugging Face Dataset" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License" /></a>
</p>

**Typr (RevTypr v4)** generates authentic, **100%-exact** human writing processes (keystrokes, pauses, abandoned false starts, typos, backspaces, and mid-document revisions) from finished essays, and ships with a self-hosted Next.js web app (`./web`) that streams generated histories directly into Google Docs in the background.

- **Pretrained Models (auto-pulled):** [huggingface.co/koboshchan/typr](https://huggingface.co/koboshchan/typr) (6-model monorepo, ~100 MB total, LoRA adapter only — base `openbmb/MiniCPM5-1B` pulled automatically)
- **Training Dataset:** [huggingface.co/datasets/koboshchan/klicke-events](https://huggingface.co/datasets/koboshchan/klicke-events) (derived from the [KLiCKe Corpus](https://github.com/terryyutian/KLiCKe-Corpus) — Tian, Crossley, & Van Waes, 2025, *Journal of Writing Research*)

---

## How Human Is It? (Held-Out KLiCKe Evaluation)

Evaluated **pure-raw (`best-of-1`, zero post-editing)** on `64` unseen held-out essays from `prepared/test.parquet` (strict writer isolation — zero writers shared with training, 100% real KLiCKe training data):

| Metric | Real Humans (KLiCKe) | Typr v4 (Round 4 Pure-Raw) | 1D Wasserstein ↓ | 1D Separator AUC *(0.50 = ideal)* |
|---|---:|---:|---:|---:|
| **Exact Replay Rate** | `100.0%` | **`100.0%`** *(64/64)* | `0.000` | `0.500` |
| **5-Fold Process Turing AUC** *(all 30 features)* | `0.500` | **`0.6765`** | — | — |
| **Pause Placement (`pause_ctx_mid_word`)** | `0.462` | **`0.464`** | `0.017` | `< 0.57` |
| **Mid-Doc Revision Ratio (`mid_doc_edit_frac`)** | `0.365` | **`0.346`** | `0.058` | `< 0.57` |
| **Typing Burst Length (`burst_len_mean`)** | `9.00` chars | **`9.44` chars** | `0.620` | `< 0.57` |
| **Mean Delete Length (`del_len_mean`)** | `3.82` chars | **`3.17` chars** | `0.805` | `< 0.57` |
| **90th-Pct Delete Length (`del_len_p90`)** | `8.02` chars | **`6.39` chars** | — | `0.596` |
| **Total Wait Log-Time (`log_wait_ms_per_100c`)** | `10.44` | **`10.29`** | `0.160` | `0.573` |
| **Pauses / 100 Chars (`pauses_per_100c`)** | `20.19` | **`17.24`** | `3.111` | `< 0.57` |
| **Selection Deletes / 100 Chars (`sels_per_100c`)** | `0.150` | **`0.113`** | `0.048` | `< 0.57` |
| **Cursor Jumps / 1k Chars (`jumps_per_1kc`)** | `16.04` | **`13.06`** | `4.394` | `< 0.57` |
| **Small Cursor Moves / 1k Chars (`small_moves_per_1kc`)** | `6.92` | **`8.98`** | `3.412` | `0.671` |
| **Edits / 100 Chars (`edits_per_100c`)** | `5.05` | **`3.75`** | `1.375` | `0.640` |
| **Typed-to-Final Ratio (`typed_to_final_ratio`)** | `1.232` | **`1.133`** | `0.102` | `0.642` |

### Iterative GRPO Progression (Pure-Raw `best-of-1`, 64 Held-Out Test Essays)

| Training Stage | Exact Replay | 5-Fold Turing AUC ↓ | `del_len_mean` *(human 3.82)* | `del_len_p90` *(human 8.02)* | `small_moves/1kc` *(human 6.92)* | `typed/final` *(human 1.232)* |
|---|---:|---:|---:|---:|---:|---:|
| Round 2 + `OldTextLLM` | `100.0%` | `0.8188` | `2.42` | `4.88` | `10.92` | `1.111` |
| Round 3 (GRPO + Anti-Gibberish Guard) | `100.0%` | `0.8125` | `2.85` | `5.33` | `9.56` | `1.112` |
| **Round 4 (Macro Deletion Center GRPO)** | **`100.0%`** | **`0.6765`** | **`3.17`** | **`6.39`** | **`8.98`** | **`1.133`** |

---

## Architecture

### Neural Pipeline (`typr/`)
1. **`WriterPersonaVAE`** (`typr/persona.py`) — samples a 16-d real human writer style latent `z` from the central human manifold.
2. **`RevPointerNet`** (`typr/rev_pointer.py`) — 5.26M 2-scale Char-U-Net + Stride-8 Patch Transformer walking backwards from `D_T = T_final → D_0 = ""` to guarantee **100% exact replay by mathematical construction**.
3. **`OldTextLLM`** (`typr/old_text_llm.py`) — `r=16` LoRA on `openbmb/MiniCPM5-1B` generating fluent, on-topic abandoned drafts and revised phrases.
4. **`TypoMotorNet v3`** (`typr/motor_net.py`) — character-level Pointer-Generator expanding typed bursts with natural human micro-typos and multi-character backspaces.
5. **`PauseNet`** (`typr/pause_net.py`) — 2.65M Multi-Scale Dilated ConvNeXt injecting realistic pauses (`W_500..W_60s`) at unbiased `temp=1.0`.
6. **`HumanDiscriminator`** (`typr/discriminator.py`) — calibrated behavioral critic for `--best-of K` reranking.

### Web & Docker Stack (`./web`, `docker/`)
- **`web`** (`./web`, Next.js 16 + Clerk + ReUI + MongoDB): Google Apps Script onboarding wizard (30-min OAuth refresh trigger), interactive live manuscript preview (`1×`–`25×`), Batched 1-Letter Google Docs API streaming (1-char inserts/deletes inside `:batchUpdate`), Pause/Resume/Stop controls, and live ETA.
- **`mongo`**: MongoDB 7 on internal Docker DNS only (`mongodb://mongo:27017/typr`, no auth, zero exposed ports).
- **`typr-ml`** (`typr/server.py`): internal FastAPI inference server (`http://typr-ml:8000`, zero exposed ports). Auto-pulls checkpoints from `koboshchan/typr`, runs on **CUDA** (clean CPU fallback), and releases all RAM + VRAM after 5 minutes (`IDLE_TIMEOUT_SEC=300`) of inactivity without stopping the container.

---

## Quick Start (Docker Compose)

1. Copy `.env.example` to `.env` and fill in your `PUBLIC_URL` and Clerk keys:
   ```bash
   cp .env.example .env
   ```
2. Launch the stack (checkpoints auto-pull from `koboshchan/typr` on first request):
   ```bash
   # CPU host
   docker compose up -d --build

   # NVIDIA CUDA host
   docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
   ```
3. Open `http://localhost:3000` (or your `PUBLIC_URL`), sign in with Clerk, and follow the built-in Google Apps Script onboarding wizard.

---

## CLI Usage (Auto-Pulls from Hugging Face)

```bash
# Generate a 100%-exact typing history (auto-downloads koboshchan/typr)
python -m typr.generate_v4 \
  --essay-file demo/unseen_essay.txt \
  --best-of 4 \
  --out-json out.json

# Watch live terminal replay
python -m typr.replay --json out.json --speed 10 --strict
```

---

## Training Scripts

- `scripts/run_v4_l4_train.sh` — Full Stage-1 SFT + Round-1 GRPO pipeline on real KLiCKe data
- `scripts/run_v4_l4_r2.sh` — Round-2 targeted GRPO polish
- `scripts/run_v4_l4_r3.sh` — Round-3 GRPO + calibrated full-stack discriminator
- `scripts/run_v4_l4_r4.sh` — Round-4 macro-deletion-centered GRPO (`0.6765` pure-raw Turing AUC)
- `scripts/run_v4_old_text_llm.sh` — `OldTextLLM` (`MiniCPM5-1B` LoRA) training on 112k real KLiCKe deleted/replaced spans

## License

MIT — see [LICENSE](LICENSE).
