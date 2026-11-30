"""Spot-VM preemption-safe checkpointing, atomic saves, auto-resume, and optional GCS sync.

Designed for Google Cloud Spot A100 40GB VMs (30-second SIGTERM preemption notice):
  - Catches SIGTERM / SIGINT cleanly and flags the training loop to checkpoint immediately.
  - Writes trainer state atomically (temp dir / temp file -> rename) so partial writes never
    corrupt the last good checkpoint.
  - Optionally mirrors checkpoints to Google Cloud Storage (`gs://bucket/prefix`) via
    `gcloud storage rsync` or `gsutil -m rsync`.
"""

from __future__ import annotations

import os
import random
import shutil
import signal
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch


class PreemptionGuard:
    """Listens for GCP Spot SIGTERM (and SIGINT) so trainers save cleanly before shutdown."""

    def __init__(self) -> None:
        self.preempted = False
        self.signal_name: str | None = None
        self._prev_term = None
        self._prev_int = None

    def _handle(self, signum: int, _frame: Any) -> None:
        self.preempted = True
        self.signal_name = signal.Signals(signum).name
        print(
            f"\n[typr-spot] Received {self.signal_name}! Finishing current step and saving checkpoint...",
            flush=True,
        )

    def __enter__(self) -> PreemptionGuard:
        self._prev_term = signal.signal(signal.SIGTERM, self._handle)
        self._prev_int = signal.signal(signal.SIGINT, self._handle)
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        if self._prev_term is not None:
            signal.signal(signal.SIGTERM, self._prev_term)
        if self._prev_int is not None:
            signal.signal(signal.SIGINT, self._prev_int)


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any] | None) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"].detach().to(device="cpu", dtype=torch.uint8))
    if "torch_cuda" in state and torch.cuda.is_available():
        try:
            cuda_states = [s.detach().to(device="cpu", dtype=torch.uint8) for s in state["torch_cuda"]]
            torch.cuda.set_rng_state_all(cuda_states)
        except Exception:
            pass


def save_trainer_state(
    out_dir: Path,
    *,
    optimizer: torch.optim.Optimizer,
    scheduler: Any | None = None,
    epoch: int,
    global_step: int,
    micro_step: int = 0,
    best_metric: float = float("inf"),
    extra: dict[str, Any] | None = None,
) -> Path:
    """Atomically write optimizer, scheduler, step counters, and RNG state for exact resume."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = out_dir / ".trainer_state.pt.tmp"
    final_path = out_dir / "trainer_state.pt"
    payload = {
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "epoch": epoch,
        "global_step": global_step,
        "micro_step": micro_step,
        "best_metric": best_metric,
        "rng": capture_rng_state(),
        "extra": extra or {},
    }
    torch.save(payload, tmp_path)
    os.replace(tmp_path, final_path)
    return final_path


def load_trainer_state(
    ckpt_dir: Path,
    *,
    optimizer: torch.optim.Optimizer,
    scheduler: Any | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any] | None:
    """Restore optimizer, scheduler, RNG, and step metadata if `trainer_state.pt` exists."""
    state_path = ckpt_dir / "trainer_state.pt"
    if not state_path.is_file():
        return None
    state = torch.load(state_path, map_location=map_location, weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None and state.get("scheduler") is not None:
        scheduler.load_state_dict(state["scheduler"])
    restore_rng_state(state.get("rng"))
    return state


def sync_to_gcs(local_dir: Path, gcs_uri: str | None) -> bool:
    """Mirror a local checkpoint directory up to GCS (`gs://...`) if configured."""
    if not gcs_uri:
        return False
    uri = gcs_uri.rstrip("/") + "/" + local_dir.name
    cmd = None
    if shutil.which("gcloud"):
        cmd = ["gcloud", "storage", "rsync", "-r", str(local_dir), uri]
    elif shutil.which("gsutil"):
        cmd = ["gsutil", "-m", "rsync", "-r", str(local_dir), uri]
    if cmd is None:
        print(f"[typr-spot] Neither gcloud nor gsutil found; skipping GCS sync to {uri}", flush=True)
        return False
    res = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"[typr-spot] GCS sync warning ({uri}): {res.stderr.strip()[:300]}", flush=True)
        return False
    print(f"[typr-spot] Synced {local_dir} -> {uri}", flush=True)
    return True


def sync_from_gcs(gcs_uri: str | None, local_dir: Path) -> bool:
    """Pull checkpoints down from GCS before auto-resuming on a fresh Spot VM."""
    if not gcs_uri:
        return False
    local_dir.mkdir(parents=True, exist_ok=True)
    uri = gcs_uri.rstrip("/")
    cmd = None
    if shutil.which("gcloud"):
        cmd = ["gcloud", "storage", "rsync", "-r", uri, str(local_dir)]
    elif shutil.which("gsutil"):
        cmd = ["gsutil", "-m", "rsync", "-r", uri, str(local_dir)]
    if cmd is None:
        return False
    res = subprocess.run(cmd, check=False, capture_output=True, text=True)
    return res.returncode == 0
