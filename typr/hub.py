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

import os
from pathlib import Path

from huggingface_hub import snapshot_download

DEFAULT_HF_REPO = "koboshchan/typr"


def ensure_hf_checkpoints(
    repo_id: str | None = None,
    *,
    local_dir: Path | str | None = None,
    token: str | None = None,
) -> dict[str, Path]:
    """Ensure all 6 TyprNet v4 checkpoints are available locally, pulling from HF if needed."""
    resolved_repo = repo_id or os.getenv("TYPR_HF_REPO") or DEFAULT_HF_REPO
    resolved_token = token or os.getenv("HF_TOKEN") or None

    kwargs: dict[str, object] = {
        "repo_id": resolved_repo,
        "repo_type": "model",
    }
    if resolved_token:
        kwargs["token"] = resolved_token
    if local_dir is not None:
        kwargs["local_dir"] = str(local_dir)

    root = Path(snapshot_download(**kwargs))  # type: ignore[arg-type]
    return {
        "root": root,
        "persona_ckpt": root / "WriterPersonaVAE" / "persona_vae.pt",
        "rev_ckpt": root / "RevPointerNet" / "rev_pointer.pt",
        "old_text_ckpt": root / "OldTextLLM",
        "typo_motor_ckpt": root / "TypoMotorNet" / "motor_net.pt",
        "pause_ckpt": root / "PauseNet" / "pause_net.pt",
        "discriminator_ckpt": root / "HumanDiscriminator" / "discriminator.pt",
        "quantile_stats": root / "quantile_stats.json",
    }
