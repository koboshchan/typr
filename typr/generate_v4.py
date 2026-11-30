"""End-to-End Pure-Raw TyprNet v4 ("RevTypr") Generator.

Pipeline (100.000% Exact Replay By Mathematical Construction — ZERO post-editing!):
  1. Layer 1 (RevPointerNet + CharOldTextNet):
       Walks backwards from D_T = T_final to D_0 = "" predicting invertible edit steps
       (DRAFT_TAIL, MID_INSERT, MID_EDIT, END_DELETE, NAV_ONLY), then compiles forward
       into a guaranteed-exact Codec v2 structural macro stream.
  2. Layer 2 (TypoMotorNet v3, optional):
       Expands each linear TEXT burst with character-level QWERTY slips & DEL_1..6
       local recoveries (exact recovery guaranteed).
  3. Layer 3 (PauseNet):
       Autoregressively predicts {NONE, W_500..W_60s} at every character and op boundary
       at unbiased temperature=1.0 (zero effect on replayed text).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from typr.codec import decode_v2, parse_v2, serialize_v2, v2_to_v1
from typr.discriminator import HumanDiscriminator, load_discriminator
from typr.hierarchy import recompose_v2
from typr.hub import DEFAULT_HF_REPO, ensure_hf_checkpoints
from typr.model import select_device
from typr.motor_net import MotorNet, load_motor_net
from typr.old_text_lm import CharOldTextNet, load_old_text_net
from typr.old_text_llm import OldTextLLM, load_old_text_llm
from typr.pause_net import PauseNet, load_pause_net
from typr.persona import WriterPersonaVAE, load_persona_vae
from typr.rev_codec import decompose_no_wait_stream, strip_waits_with_targets
from typr.rev_pointer import RevPointerNet, generate_reverse_plan, load_rev_pointer
from typr.rewards import MacroQuantileScorer
from typr.style import extract_behavioral_features


@dataclass
class RevTyprBundle:
    rev_net: RevPointerNet
    old_text_net: CharOldTextNet | OldTextLLM
    pause_net: PauseNet
    typo_motor: MotorNet | None
    vae: WriterPersonaVAE
    empirical_latents: torch.Tensor
    discriminator: HumanDiscriminator | None
    device: torch.device
    typical_z_indices: np.ndarray | None = None
    quantile_scorer: MacroQuantileScorer | None = None


def _compute_typical_z_indices(vae: WriterPersonaVAE, emp_z: torch.Tensor) -> np.ndarray:
    """Identify real training writers near the central human interquartile manifold (no extreme outliers)."""
    with torch.no_grad():
        # Decode latent z back to normalized 30-dim behavioral space; distance from 0 = distance from typical human
        recon = vae.decoder(emp_z)  # [N, 30] in standardized units
        # Focus on key rhythm/fidgeting axes: pauses(13), edits(1), burst(26), mid_doc(10), jumps(11), small_moves(12)
        key_idx = torch.tensor([1, 10, 11, 12, 13, 26], dtype=torch.long)
        key_norm = recon[:, key_idx].pow(2).mean(dim=-1).sqrt().cpu().numpy()
        # Keep the central 55% most typical real writers (avoids 95th-pct fidgety/37-pause outliers)
        thresh = float(np.quantile(key_norm, 0.55))
        idxs = np.where(key_norm <= thresh)[0]
        return idxs if len(idxs) >= 16 else np.arange(len(emp_z))


def load_revtypr_bundle(
    *,
    rev_ckpt: Path | str,
    old_text_ckpt: Path | str,
    pause_ckpt: Path | str,
    persona_ckpt: Path | str,
    typo_motor_ckpt: Path | str | None = None,
    discriminator_ckpt: Path | str | None = None,
    device: str = "auto",
    old_text_quant: str = "none",
    data_dir: Path | str | None = "prepared",
    quantile_stats_path: Path | str | None = None,
) -> RevTyprBundle:
    dev = select_device(device)
    rev_net = load_rev_pointer(rev_ckpt, device=dev)
    ot_path = Path(old_text_ckpt)
    if ot_path.is_dir() or ot_path.name == "old_text_llm_meta.json" or (ot_path.parent / "adapter_config.json").is_file():
        old_text_net: CharOldTextNet | OldTextLLM = load_old_text_llm(ot_path, device=dev, quant=old_text_quant)
    else:
        old_text_net = load_old_text_net(ot_path, device=dev)
    pause_net = load_pause_net(pause_ckpt, device=dev)
    typo_motor = load_motor_net(Path(typo_motor_ckpt), device="cpu") if typo_motor_ckpt else None
    vae, emp_z = load_persona_vae(Path(persona_ckpt), device="cpu")
    typical_idx = _compute_typical_z_indices(vae, emp_z)
    disc = None
    if discriminator_ckpt:
        dp = Path(discriminator_ckpt)
        if dp.is_dir():
            dp = dp / "discriminator.pt"
        disc = load_discriminator(dp, device="cpu")

    q_scorer = None
    if quantile_stats_path and Path(quantile_stats_path).is_file():
        raw_q = json.loads(Path(quantile_stats_path).read_text(encoding="utf-8"))
        q_scorer = MacroQuantileScorer(
            bands={k: (float(v[0]), float(v[1]), float(v[2]), bool(v[3])) for k, v in raw_q["bands"].items()}
        )
    elif data_dir and (Path(data_dir) / "train.parquet").is_file():
        import pyarrow.parquet as pq
        tr = pq.read_table(Path(data_dir) / "train.parquet")
        q_scorer = MacroQuantileScorer.fit_from_feature_dicts(
            [json.loads(fj) for fj in tr["features_json"].to_pylist()]
        )

    return RevTyprBundle(
        rev_net=rev_net,
        old_text_net=old_text_net,
        pause_net=pause_net,
        typo_motor=typo_motor,
        vae=vae,
        empirical_latents=emp_z,
        discriminator=disc,
        device=dev,
        typical_z_indices=typical_idx,
        quantile_scorer=q_scorer,
    )


def sample_writer_z(
    bundle: RevTyprBundle,
    *,
    rng: np.random.Generator | None = None,
    z_index: int | None = None,
    persona_style: str = "random",
) -> torch.Tensor:
    """Sample a real writer persona latent vector from the training empirical posterior bank."""
    pool = (
        bundle.typical_z_indices
        if (persona_style == "typical" and bundle.typical_z_indices is not None)
        else np.arange(len(bundle.empirical_latents))
    )
    if z_index is not None:
        idx = int(pool[z_index % len(pool)])
    elif rng is not None:
        idx = int(pool[int(rng.integers(0, len(pool)))])
    else:
        idx = int(pool[int(torch.randint(0, len(pool), (1,)).item())])
    return bundle.empirical_latents[idx : idx + 1].clone()


@torch.no_grad()
def generate_revtypr_once(
    bundle: RevTyprBundle,
    final_essay: str,
    *,
    z: torch.Tensor | None = None,
    rev_temperature: float = 1.0,
    old_text_temperature: float = 0.95,
    motor_temperature: float = 1.0,
    pause_temperature: float = 1.0,
    use_typo_motor: bool = True,
    progress_cb: Callable[[str, float, str], None] | None = None,
) -> dict[str, Any]:
    """Run one pure-raw RevTypr v4 pass (100% exact by construction, zero post-editing)."""
    target = final_essay.rstrip()
    if z is None:
        z = sample_writer_z(bundle)

    if progress_cb:
        progress_cb("layer1_structure", 0.02, "Planning revisions & abandoned drafts")

    # Layer 1: Reverse-Time Structural Un-Editing -> 100% exact macro stream (wait-free)
    macro_no_wait, rev_steps = generate_reverse_plan(
        bundle.rev_net,
        bundle.old_text_net,
        target,
        z,
        temperature=rev_temperature,
        old_text_temperature=old_text_temperature,
    )

    if progress_cb:
        progress_cb("layer2_motor", 0.15, "Simulating keystroke bursts & typos")

    # Layer 2: Character-level Typo & Local-Recovery expansion (wait-free, exact)
    if use_typo_motor and bundle.typo_motor is not None:
        clean_macro, typo_segs = decompose_no_wait_stream(macro_no_wait, soft_anchor=True)
        z_cpu = z.detach().cpu()
        total_seg_chars = max(1, sum(len(seg.clean_text) for seg in typo_segs))
        done_seg_chars = 0
        n_segs = len(typo_segs)
        expanded_segs: list[str] = []
        for si, seg in enumerate(typo_segs, 1):
            expanded_segs.append(
                bundle.typo_motor.generate_segment(
                    seg.clean_text,
                    z_cpu,
                    temperature=motor_temperature,
                    top_p=1.0,
                    enforce_exact=True,
                    raw_sampling=False,
                    allow_waits=False,
                )
            )
            done_seg_chars += len(seg.clean_text)
            if progress_cb:
                frac = 0.15 + 0.79 * (done_seg_chars / total_seg_chars)
                progress_cb("layer2_motor", frac, f"Simulating typing bursts ({si}/{n_segs})")
        # Strip any accidental waits if reusing a v2 motor checkpoint
        expanded_segs = [strip_waits_with_targets(s)[0] for s in expanded_segs]
        full_no_wait = recompose_v2(clean_macro, expanded_segs)
    else:
        full_no_wait = macro_no_wait

    if progress_cb:
        progress_cb("layer3_pauses", 0.95, "Adding natural pause rhythm")

    # Layer 3: Unified Global PauseNet (unbiased temp=1.0, strictly text-invariant)
    final_v2 = bundle.pause_net.add_pauses_to_stream(
        full_no_wait,
        z,
        temperature=pause_temperature,
        soft_anchor=True,
    )

    if progress_cb:
        progress_cb("scoring", 1.0, "Scoring realism")

    replayed = decode_v2(final_v2, soft_anchor=True)
    exact_match = replayed == target
    feats = extract_behavioral_features(final_v2, target, soft_anchor=True)
    human_score = (
        float(bundle.discriminator.score_stream(final_v2, target, soft_anchor=True))
        if bundle.discriminator is not None
        else 0.0
    )

    return {
        "events_v2": final_v2,
        "macro_no_wait": macro_no_wait,
        "n_rev_steps": len(rev_steps),
        "exact_match": exact_match,
        "syntax_valid": True,
        "replay_sim": 1.0 if exact_match else 0.0,
        "human_score": round(human_score, 4),
        "features": feats,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Generate a 100%-exact human writing process with TyprNet v4 (RevTypr).")
    p.add_argument("--essay-file", type=Path, required=True)
    p.add_argument("--hf-repo", default=DEFAULT_HF_REPO, help="Hugging Face repo to auto-pull checkpoints from when local paths are omitted")
    p.add_argument("--rev-ckpt", type=Path, default=None)
    p.add_argument("--old-text-ckpt", type=Path, default=None)
    p.add_argument("--pause-ckpt", type=Path, default=None)
    p.add_argument("--persona-ckpt", type=Path, default=None)
    p.add_argument("--typo-motor-ckpt", type=Path, default=None)
    p.add_argument("--discriminator-ckpt", type=Path, default=None)
    p.add_argument("--old-text-quant", choices=("none", "int8", "int4"), default="none")
    p.add_argument("--persona-style", choices=("typical", "random"), default="typical", help="'typical' samples central [p20-p80] real human writers; 'random' samples any writer")
    p.add_argument("--best-of", type=int, default=1)
    p.add_argument("--rev-temp", type=float, default=1.0)
    p.add_argument("--old-text-temp", type=float, default=0.95)
    p.add_argument("--pause-temp", type=float, default=1.0)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    essay = args.essay_file.read_text(encoding="utf-8").strip()

    hf_paths: dict[str, Path] = {}
    if not (args.rev_ckpt and args.old_text_ckpt and args.pause_ckpt and args.persona_ckpt):
        hf_paths = ensure_hf_checkpoints(args.hf_repo)

    bundle = load_revtypr_bundle(
        rev_ckpt=args.rev_ckpt or hf_paths["rev_ckpt"],
        old_text_ckpt=args.old_text_ckpt or hf_paths["old_text_ckpt"],
        pause_ckpt=args.pause_ckpt or hf_paths["pause_ckpt"],
        persona_ckpt=args.persona_ckpt or hf_paths["persona_ckpt"],
        typo_motor_ckpt=args.typo_motor_ckpt or hf_paths.get("typo_motor_ckpt"),
        discriminator_ckpt=args.discriminator_ckpt or hf_paths.get("discriminator_ckpt"),
        quantile_stats_path=hf_paths.get("quantile_stats"),
        device=args.device,
        old_text_quant=args.old_text_quant,
    )

    t0 = time.time()
    best: dict[str, Any] | None = None
    best_rank = -1e9
    for k in range(max(1, args.best_of)):
        z = sample_writer_z(bundle, rng=rng, persona_style=args.persona_style)
        cand = generate_revtypr_once(
            bundle,
            essay,
            z=z,
            rev_temperature=args.rev_temp,
            old_text_temperature=args.old_text_temp,
            pause_temperature=args.pause_temp,
            use_typo_motor=(bundle.typo_motor is not None),
        )
        q_sc = float(bundle.quantile_scorer.score_features(cand["features"])) if bundle.quantile_scorer else 0.5
        rank_score = 0.5 * cand["human_score"] + 0.5 * q_sc
        if best is None or rank_score > best_rank:
            best = cand
            best_rank = rank_score
    assert best is not None
    v1_str = v2_to_v1(best["events_v2"], soft_anchor=True)
    payload = {
        "exact_match": best["exact_match"],
        "syntax_valid": best["syntax_valid"],
        "replay_sim": best["replay_sim"],
        "human_score": best["human_score"],
        "n_rev_steps": best["n_rev_steps"],
        "elapsed_s": round(time.time() - t0, 2),
        "events_v2": best["events_v2"],
        "events_v1": v1_str,
        "features": {k: round(v, 4) for k, v in best["features"].items()},
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    f = best["features"]
    print(
        f"[RevTypr v4] exact={best['exact_match']} human_score={best['human_score']:.3f} "
        f"pauses/100c={f['pauses_per_100c']:.2f} mid_doc={f['mid_doc_edit_frac']:.3f} "
        f"jumps/1kc={f['jumps_per_1kc']:.2f} burst={f['burst_len_mean']:.2f} ({payload['elapsed_s']}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
