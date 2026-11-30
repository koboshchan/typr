"""Internal HTTP Inference Server for TyprNet v4 ("RevTypr").

Designed to run behind Docker internal DNS (`http://typr-ml:8000`) with:
  - Automatic CUDA detection with clean CPU fallback (`TYPR_DEVICE=auto`, or `cuda`/`cpu`/`mps`).
  - Scale-to-zero memory management: keeps the container alive, starts with 0 MB model VRAM/RAM,
    lazy-loads checkpoints on the first `/generate` request, and releases all GPU VRAM + OS RAM
    after `IDLE_TIMEOUT_SEC` (default 300s = 5 minutes) of inactivity.
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import gc
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from typr.generate_v4 import (
    RevTyprBundle,
    generate_revtypr_once,
    load_revtypr_bundle,
    sample_writer_z,
)
from typr.hub import DEFAULT_HF_REPO, ensure_hf_checkpoints
from typr.model import select_device

logger = logging.getLogger("typr.server")
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def _trim_process_memory() -> None:
    """Release Python GC objects, GPU allocator caches, and Linux glibc arenas back to the OS."""
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("CUDA cache release warning: %s", exc)
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        try:
            torch.mps.empty_cache()
        except Exception:
            pass
    # On Linux (Docker), nudge glibc malloc to return freed arenas to the kernel so container RSS drops.
    if os.name == "posix":
        try:
            libc = ctypes.CDLL("libc.so.6")
            libc.malloc_trim(0)
        except OSError:
            pass


class ModelManager:
    """Thread-safe lazy loader with automatic idle RAM + VRAM release."""

    def __init__(self) -> None:
        self.device_pref: str = os.getenv("TYPR_DEVICE", "auto")
        self.idle_timeout_sec: float = float(os.getenv("IDLE_TIMEOUT_SEC", "300"))
        self.hf_repo: str = os.getenv("TYPR_HF_REPO", DEFAULT_HF_REPO)
        self.rev_ckpt = Path(os.getenv("TYPR_REV_CKPT", "")) if os.getenv("TYPR_REV_CKPT") else None
        self.old_text_ckpt = Path(os.getenv("TYPR_OLD_TEXT_CKPT", "")) if os.getenv("TYPR_OLD_TEXT_CKPT") else None
        self.pause_ckpt = Path(os.getenv("TYPR_PAUSE_CKPT", "")) if os.getenv("TYPR_PAUSE_CKPT") else None
        self.persona_ckpt = Path(os.getenv("TYPR_PERSONA_CKPT", "")) if os.getenv("TYPR_PERSONA_CKPT") else None
        self.typo_motor_ckpt = Path(os.getenv("TYPR_TYPO_MOTOR_CKPT", "")) if os.getenv("TYPR_TYPO_MOTOR_CKPT") else None
        self.discriminator_ckpt = (
            Path(os.getenv("TYPR_DISCRIMINATOR_CKPT", "")) if os.getenv("TYPR_DISCRIMINATOR_CKPT") else None
        )
        self.data_dir = os.getenv("TYPR_DATA_DIR", "prepared")
        self.old_text_quant = os.getenv("TYPR_OLD_TEXT_QUANT", "none")

        self._bundle: RevTyprBundle | None = None
        self._lock = asyncio.Lock()
        self._in_flight: int = 0
        self._last_activity: float = time.monotonic()
        self._resolved_device: str = str(select_device(self.device_pref))
        self._watchdog_task: asyncio.Task[None] | None = None
        self._progress: dict[str, dict[str, Any]] = {}

    def get_progress(self, job_id: str) -> dict[str, Any] | None:
        return self._progress.get(job_id)

    def _set_progress(
        self,
        job_id: str | None,
        *,
        phase: str,
        message: str,
        percent: float,
        candidate_index: int,
        candidate_total: int,
        started_at: float,
        eta_sec: float | None,
    ) -> None:
        if not job_id:
            return
        now = time.monotonic()
        self._progress[job_id] = {
            "phase": phase,
            "message": message,
            "percent": round(max(0.0, min(100.0, percent)), 1),
            "candidate_index": candidate_index,
            "candidate_total": candidate_total,
            "elapsed_sec": round(max(0.0, now - started_at), 1),
            "eta_sec": None if eta_sec is None else max(0, int(round(eta_sec))),
            "updated_at": now,
        }
        # Prune stale progress entries older than 30 minutes
        if len(self._progress) > 64:
            cutoff = now - 1800.0
            for k in [k for k, v in self._progress.items() if v.get("updated_at", 0) < cutoff]:
                self._progress.pop(k, None)

    @property
    def is_loaded(self) -> bool:
        return self._bundle is not None

    @property
    def idle_seconds(self) -> float:
        if not self.is_loaded or self._in_flight > 0:
            return 0.0
        return max(0.0, time.monotonic() - self._last_activity)

    def _load_sync(self) -> RevTyprBundle:
        t0 = time.monotonic()
        # Prefer CUDA when available, otherwise cleanly fall back to CPU (or MPS on Apple Silicon).
        dev = select_device(self.device_pref)
        self._resolved_device = str(dev)
        hf_paths: dict[str, Path] = {}
        if not (self.rev_ckpt and self.old_text_ckpt and self.pause_ckpt and self.persona_ckpt):
            logger.info("Ensuring checkpoints from Hugging Face repo %s...", self.hf_repo)
            hf_paths = ensure_hf_checkpoints(self.hf_repo)

        rev_ckpt = self.rev_ckpt or hf_paths["rev_ckpt"]
        old_text_ckpt = self.old_text_ckpt or hf_paths["old_text_ckpt"]
        pause_ckpt = self.pause_ckpt or hf_paths["pause_ckpt"]
        persona_ckpt = self.persona_ckpt or hf_paths["persona_ckpt"]
        typo_arg = self.typo_motor_ckpt or hf_paths.get("typo_motor_ckpt")
        disc_arg = self.discriminator_ckpt or hf_paths.get("discriminator_ckpt")
        q_stats = hf_paths.get("quantile_stats")

        logger.info("Loading RevTypr v4 bundle on device=%s (quant=%s)...", dev, self.old_text_quant)
        data_dir_arg = self.data_dir if Path(self.data_dir).is_dir() else None
        bundle = load_revtypr_bundle(
            rev_ckpt=rev_ckpt,
            old_text_ckpt=old_text_ckpt,
            pause_ckpt=pause_ckpt,
            persona_ckpt=persona_ckpt,
            typo_motor_ckpt=typo_arg if (typo_arg and typo_arg.exists()) else None,
            discriminator_ckpt=disc_arg if (disc_arg and disc_arg.exists()) else None,
            quantile_stats_path=q_stats if (q_stats and q_stats.is_file()) else None,
            device=str(dev),
            old_text_quant=self.old_text_quant,
            data_dir=data_dir_arg,
        )
        logger.info("RevTypr v4 bundle loaded in %.2fs on %s", time.monotonic() - t0, dev)
        return bundle

    async def unload(self, reason: str = "idle") -> bool:
        async with self._lock:
            if self._bundle is None or self._in_flight > 0:
                return False
            logger.info("Unloading RevTypr v4 bundle (reason=%s) to release RAM & VRAM...", reason)
            bundle = self._bundle
            self._bundle = None
            del bundle
            await asyncio.to_thread(_trim_process_memory)
            logger.info("RevTypr v4 bundle unloaded; memory caches cleared.")
            return True

    async def _watchdog_loop(self) -> None:
        check_interval = min(15.0, max(1.0, self.idle_timeout_sec / 4.0))
        while True:
            await asyncio.sleep(check_interval)
            if (
                self._bundle is not None
                and self._in_flight == 0
                and (time.monotonic() - self._last_activity) >= self.idle_timeout_sec
            ):
                await self.unload(reason=f"idle>={self.idle_timeout_sec:.0f}s")

    def start_watchdog(self) -> None:
        if self._watchdog_task is None or self._watchdog_task.done():
            self._watchdog_task = asyncio.create_task(self._watchdog_loop())

    async def stop_watchdog(self) -> None:
        if self._watchdog_task is not None:
            self._watchdog_task.cancel()
            try:
                await self._watchdog_task
            except asyncio.CancelledError:
                pass
            self._watchdog_task = None
        await self.unload(reason="shutdown")

    async def generate(
        self,
        *,
        essay_text: str,
        job_id: str | None = None,
        persona_style: Literal["typical", "random"] = "typical",
        best_of: int = 4,
        seed: int | None = None,
        rev_temp: float = 1.0,
        old_text_temp: float = 0.95,
        motor_temp: float = 1.0,
        pause_temp: float = 1.0,
        use_typo_motor: bool = True,
    ) -> dict[str, Any]:
        req_t0 = time.monotonic()
        n_cands = max(1, best_of)
        prior_gen_sec = max(4.0, len(essay_text) * 0.0062 * n_cands)

        self._set_progress(
            job_id,
            phase="queued",
            message="Waiting for GPU worker…",
            percent=1.0,
            candidate_index=0,
            candidate_total=n_cands,
            started_at=req_t0,
            eta_sec=prior_gen_sec + (0.0 if self._bundle is not None else 18.0),
        )

        self._in_flight += 1
        try:
            async with self._lock:
                cold_start = self._bundle is None
                if self._bundle is None:
                    self._set_progress(
                        job_id,
                        phase="loading_models",
                        message="Loading Typr models into memory…",
                        percent=4.0,
                        candidate_index=0,
                        candidate_total=n_cands,
                        started_at=req_t0,
                        eta_sec=prior_gen_sec + 15.0,
                    )
                    self._bundle = await asyncio.to_thread(self._load_sync)
                bundle = self._bundle

                def _run_once() -> dict[str, Any]:
                    gen_t0 = time.monotonic()
                    rng = np.random.default_rng(seed)
                    best_out: dict[str, Any] | None = None
                    best_rank = -1.0
                    base_pct = 8.0 if cold_start else 2.0
                    span_pct = 100.0 - base_pct

                    for k in range(n_cands):
                        cand_num = k + 1

                        def _on_progress(phase: str, cand_frac: float, detail: str) -> None:
                            overall_frac = (k + cand_frac) / n_cands
                            elapsed_gen = max(0.05, time.monotonic() - gen_t0)
                            prior_rem = prior_gen_sec * max(0.0, 1.0 - overall_frac)
                            if overall_frac >= 0.05:
                                measured_rem = elapsed_gen * (1.0 - overall_frac) / overall_frac
                                weight = min(1.0, overall_frac / 0.25)
                                eta = weight * measured_rem + (1.0 - weight) * prior_rem
                            else:
                                eta = prior_rem
                            self._set_progress(
                                job_id,
                                phase=phase,
                                message=f"Pass {cand_num}/{n_cands} · {detail}",
                                percent=base_pct + span_pct * overall_frac,
                                candidate_index=cand_num,
                                candidate_total=n_cands,
                                started_at=req_t0,
                                eta_sec=eta,
                            )

                        z = sample_writer_z(bundle, rng=rng, persona_style=persona_style)
                        cand = generate_revtypr_once(
                            bundle,
                            essay_text,
                            z=z,
                            rev_temperature=rev_temp,
                            old_text_temperature=old_text_temp,
                            motor_temperature=motor_temp,
                            pause_temperature=pause_temp,
                            use_typo_motor=use_typo_motor,
                            progress_cb=_on_progress,
                        )
                        disc_score = float(cand["human_score"])
                        q_score = (
                            float(bundle.quantile_scorer.score_features(cand["features"]))
                            if bundle.quantile_scorer is not None
                            else disc_score
                        )
                        rank = 0.35 * disc_score + 0.65 * q_score
                        cand["rank_score"] = round(rank, 4)
                        if best_out is None or rank > best_rank:
                            best_out = cand
                            best_rank = rank
                    assert best_out is not None
                    self._set_progress(
                        job_id,
                        phase="done",
                        message="Generation complete",
                        percent=100.0,
                        candidate_index=n_cands,
                        candidate_total=n_cands,
                        started_at=req_t0,
                        eta_sec=0.0,
                    )
                    return {
                        "events_v2": best_out["events_v2"],
                        "exact_match": bool(best_out["exact_match"]),
                        "human_score": float(best_out["human_score"]),
                        "rank_score": float(best_out["rank_score"]),
                        "n_rev_steps": int(best_out["n_rev_steps"]),
                        "features": best_out["features"],
                        "elapsed_s": round(time.monotonic() - gen_t0, 2),
                        "device": self._resolved_device,
                        "cold_start": cold_start,
                    }

                result = await asyncio.to_thread(_run_once)
                self._last_activity = time.monotonic()
                return result
        finally:
            self._in_flight = max(0, self._in_flight - 1)
            self._last_activity = time.monotonic()


manager = ModelManager()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    manager.start_watchdog()
    logger.info(
        "typr-ml server ready (device_pref=%s, resolved=%s, cuda=%s, idle_timeout=%.0fs, models_loaded=%s)",
        manager.device_pref,
        manager._resolved_device,
        torch.cuda.is_available(),
        manager.idle_timeout_sec,
        manager.is_loaded,
    )
    try:
        yield
    finally:
        await manager.stop_watchdog()


app = FastAPI(title="Typr ML Internal Server", version="4.0.0", lifespan=lifespan)


class GenerateRequest(BaseModel):
    essay_text: str = Field(..., min_length=1, max_length=60000)
    job_id: str | None = None
    persona_style: Literal["typical", "random"] = "typical"
    best_of: int = Field(default=4, ge=1, le=8)
    seed: int | None = None
    rev_temp: float = Field(default=1.0, ge=0.2, le=2.0)
    old_text_temp: float = Field(default=1.0, ge=0.2, le=2.0)
    motor_temp: float = Field(default=1.0, ge=0.2, le=2.0)
    pause_temp: float = Field(default=1.0, ge=0.2, le=2.0)
    use_typo_motor: bool = True


@app.get("/progress/{job_id}")
async def generation_progress(job_id: str) -> dict[str, Any]:
    """Return live generation phase, percent, and ETA without resetting idle unload timer."""
    p = manager.get_progress(job_id)
    if p is None:
        return {"found": False}
    return {"found": True, **{k: v for k, v in p.items() if k != "updated_at"}}


@app.get("/healthz")
async def healthz() -> dict[str, Any]:
    """Liveness/readiness endpoint that never loads models or resets the idle unload timer."""
    vram_mb = (
        round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0
    )
    return {
        "status": "ok",
        "device": manager._resolved_device,
        "cuda_available": torch.cuda.is_available(),
        "models_loaded": manager.is_loaded,
        "in_flight": manager._in_flight,
        "idle_seconds": round(manager.idle_seconds, 1),
        "idle_timeout_sec": manager.idle_timeout_sec,
        "cuda_allocated_mb": vram_mb,
    }


@app.post("/generate")
async def generate(req: GenerateRequest) -> dict[str, Any]:
    text = req.essay_text.rstrip()
    if not text:
        raise HTTPException(status_code=400, detail="essay_text must not be empty.")
    try:
        return await manager.generate(
            essay_text=text,
            job_id=req.job_id,
            persona_style=req.persona_style,
            best_of=req.best_of,
            seed=req.seed,
            rev_temp=req.rev_temp,
            old_text_temp=req.old_text_temp,
            motor_temp=req.motor_temp,
            pause_temp=req.pause_temp,
            use_typo_motor=req.use_typo_motor,
        )
    except FileNotFoundError as exc:
        logger.exception("Missing checkpoint file")
        raise HTTPException(status_code=503, detail=f"Checkpoint missing: {exc}") from exc
    except Exception as exc:
        logger.exception("Generation failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/unload")
async def force_unload() -> dict[str, Any]:
    unloaded = await manager.unload(reason="manual")
    return {"unloaded": unloaded, "models_loaded": manager.is_loaded}


def main() -> None:
    p = argparse.ArgumentParser(description="Run the internal TyprNet v4 FastAPI inference server.")
    p.add_argument("--host", default=os.getenv("TYPR_HOST", "0.0.0.0"))
    p.add_argument("--port", type=int, default=int(os.getenv("TYPR_PORT", "8000")))
    args = p.parse_args()
    uvicorn.run("typr.server:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
