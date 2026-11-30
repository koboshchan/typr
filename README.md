# Typr

**Typr (RevTypr v4)** generates authentic, 100%-exact human writing processes (keystrokes, pauses, false starts, typos, backspaces, and mid-document revisions) from finished essays, and includes a self-hosted Next.js web app (`./web`) that streams generated histories directly into Google Docs in the background.

- **Pretrained Models (auto-pulled):** [huggingface.co/koboshchan/typr](https://huggingface.co/koboshchan/typr) (6-model monorepo, ~100 MB total, LoRA adapter only — base `openbmb/MiniCPM5-1B` pulled automatically)
- **Training Dataset:** [huggingface.co/datasets/koboshchan/klicke-events](https://huggingface.co/datasets/koboshchan/klicke-events) (derived from the [KLiCKe Corpus](https://github.com/terryyutian/KLiCKe-Corpus) — Tian, Crossley, & Van Waes, 2025, *Journal of Writing Research*)

---

## Architecture

### Neural Pipeline (`typr/`)
1. **`WriterPersonaVAE`** (`typr/persona.py`) — samples a 16-d real human writer style latent `z` from the central human manifold.
2. **`RevPointerNet`** (`typr/rev_pointer.py`) — 5.26M 2-scale Char-U-Net + Stride-8 Patch Transformer walking backwards from `D_T = T_final → D_0 = ""` to guarantee 100% exact replay by construction.
3. **`OldTextLLM`** (`typr/old_text_llm.py`) — `r=16` LoRA on `openbmb/MiniCPM5-1B` generating fluent, on-topic abandoned drafts and revised phrases.
4. **`TypoMotorNet v3`** (`typr/motor_net.py`) — character-level Pointer-Generator expanding typed bursts with physical QWERTY typos and local backspaces.
5. **`PauseNet`** (`typr/pause_net.py`) — 2.65M Multi-Scale Dilated ConvNeXt injecting realistic pauses (`W_500..W_60s`) at unbiased `temp=1.0`.
6. **`HumanDiscriminator`** (`typr/discriminator.py`) — optional candidate reranker for `--best-of K`.

### Web & Docker Stack (`./web`, `docker/`)
- **`web`** (`./web`, Next.js 16 + Clerk + ReUI + MongoDB): Google Apps Script onboarding wizard (30-min OAuth refresh trigger), interactive live manuscript preview (`1×`–`25×`), and quota-safe background Google Docs typer with live ETA.
- **`mongo`**: MongoDB 7 on internal Docker DNS only (`mongodb://mongo:27017/typr`, no auth, zero exposed ports).
- **`typr-ml`** (`typr/server.py`): internal FastAPI inference server (`http://typr-ml:8000`, zero exposed ports). Auto-pulls checkpoints from `koboshchan/typr`, runs on **CUDA** (clean CPU fallback), and releases all RAM + VRAM after 5 minutes (`IDLE_TIMEOUT_SEC=300`) of inactivity without stopping the container.

---

## Quick Start (Docker Compose)

1. Copy `.env.example` to `.env` and fill in your `PUBLIC_URL` (e.g. `https://typr.kjt.lol`) and Clerk keys:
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

All v4 models are trained strictly on real KLiCKe trajectories (`koboshchan/klicke-events`, zero synthetic data):
- `scripts/run_v4_l4_train.sh` — `PauseNet`, `TypoMotorNet v3`, `RevPointerNet` SFT + GRPO Round 1
- `scripts/run_v4_l4_r2.sh` — `RevPointerNet` GRPO Round 2
- `scripts/run_v4_old_text_llm.sh` — `OldTextLLM` (`MiniCPM5-1B` LoRA on 112k real spans)
