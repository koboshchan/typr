"""Hugging Face checkpoint auto-pull helper for TyprNet v4 ("RevTypr").

Downloads the 6 compact Typr checkpoints (~100 MB total, LoRA adapter only —
no base MiniCPM5-1B weights) from the `koboshchan/typr` monorepo:
  - WriterPersonaVAE/persona_vae.pt
  - RevPointerNet/rev_pointer.pt
  - OldTextLLM/ (LoRA adapter + tokenizer for openbmb/MiniCPM5-1B)
  - TypoMotorNet/motor_net.pt
  - PauseNet/pause_net.pt
  - HumanDiscriminator/discriminator.pt
  - quantile_stats.json
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

DEFAULT_HF_REPO = "koboshchan/typr"


def ensure_hf_checkpoints(
    repo_id: str | None = None,
    *,
    local_dir: Path | str | None = None,
    token: str | None = None,
) -> dict[str, Path]:
    """Ensure all 6 TyprNet v4 checkpoints are available locally, pulling from HF if needed.

    Explicitly resolves the root `config.json` via `hf_hub_download` (matching Hugging Face's
    `models-download-stats` query-file convention) before syncing the remaining model files.
    """
    resolved_repo = repo_id or os.getenv("TYPR_HF_REPO") or DEFAULT_HF_REPO
    resolved_token = token or os.getenv("HF_TOKEN") or None

    common_kwargs: dict[str, object] = {
        "repo_id": resolved_repo,
        "repo_type": "model",
    }
    if resolved_token:
        common_kwargs["token"] = resolved_token
    if local_dir is not None:
        common_kwargs["local_dir"] = str(local_dir)

    cfg: dict[str, object] = {}
    try:
        cfg_path = Path(
            hf_hub_download(filename="config.json", **common_kwargs)  # type: ignore[arg-type]
        )
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        cfg = {}

    root = Path(snapshot_download(**common_kwargs))  # type: ignore[arg-type]
    paths = cfg.get("checkpoints") if isinstance(cfg.get("checkpoints"), dict) else {}
    return {
        "root": root,
        "config_path": root / "config.json",
        "persona_ckpt": root / str(paths.get("persona_vae", "WriterPersonaVAE/persona_vae.pt")),
        "rev_ckpt": root / str(paths.get("rev_pointer", "RevPointerNet/rev_pointer.pt")),
        "old_text_ckpt": root / str(paths.get("old_text_llm", "OldTextLLM")),
        "typo_motor_ckpt": root / str(paths.get("typo_motor", "TypoMotorNet/motor_net.pt")),
        "pause_ckpt": root / str(paths.get("pause_net", "PauseNet/pause_net.pt")),
        "discriminator_ckpt": root / str(paths.get("discriminator", "HumanDiscriminator/discriminator.pt")),
        "quantile_stats": root / str(paths.get("quantile_stats", "quantile_stats.json")),
    }
