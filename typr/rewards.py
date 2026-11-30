"""Composite Verifiable Replay + Human-Realism Reward for GRPO Post-Training.

Balances two essential objectives simultaneously:
  1. Exact Replay Fidelity: `decode_v2(generated_events) == final_text` (with smooth
     partial-credit prefix decoding + character similarity so GRPO gets dense signal).
  2. Human Behavioral Realism: Learned `HumanDiscriminator` score + soft anti-cheat
     penalty against verbatim zero-edit/zero-pause shortcuts, gated on high text fidelity
     so the policy can never trade away accuracy to fake human stats.
"""

from __future__ import annotations

import difflib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from typr.codec import CodecError, EditorState, parse_v2
from typr.discriminator import HumanDiscriminator
from typr.hierarchy import decompose_v2
from typr.style import StyleThresholds, extract_behavioral_features

# Core macro axes covering BOTH macro editing AND all top Turing-test separators
MACRO_QUANTILE_AXES: tuple[tuple[str, bool], ...] = (
    # (feature_name, use_log1p_scale)
    ("del_chars_per_100c", True),
    ("edits_per_100c", True),
    ("del_len_mean", True),
    ("sels_per_100c", True),
    ("jumps_per_1kc", True),
    ("mid_doc_edit_frac", False),
    ("small_moves_per_1kc", True),
    ("pauses_per_100c", True),
    ("log_wait_ms_per_100c", False),
    ("wait_frac_2s", False),
    ("wait_frac_10s", False),
    ("wait_frac_30s", False),
    ("burst_len_mean", True),
    ("typed_to_final_ratio", False),
)


@dataclass
class MacroQuantileScorer:
    """Data-driven two-sided human quantile-band scorer fitted strictly on train.parquet macro streams.

    Rewards hitting the real human [p20, p80] range on every macro behavioral axis and smoothly
    penalizes BOTH under-editing (robotic linear copying) AND over-editing (chaotic spam hacks).
    """

    bands: dict[str, tuple[float, float, float, bool]]  # name -> (lo, hi, scale, is_log)

    @classmethod
    def fit_from_feature_dicts(cls, feats: list[dict[str, float]]) -> MacroQuantileScorer:
        bands: dict[str, tuple[float, float, float, bool]] = {}
        for name, use_log in MACRO_QUANTILE_AXES:
            raw = np.array([f[name] for f in feats], dtype=np.float64)
            arr = np.log1p(np.maximum(raw, 0.0)) if use_log else raw
            q25, q75 = np.quantile(arr, [0.25, 0.75])
            scale = float(max(0.5 * (q75 - q25), 0.04))
            bands[name] = (float(q25), float(q75), scale, use_log)
        return cls(bands=bands)

    @classmethod
    def fit_from_rows(cls, rows: list[dict[str, Any]], *, max_rows: int = 800) -> MacroQuantileScorer:
        step = max(1, len(rows) // max(1, max_rows))
        feats = [
            extract_behavioral_features(decompose_v2(r["events_v2"]).macro_stream, r["final_text"], soft_anchor=True)
            for r in rows[::step]
        ]
        return cls.fit_from_feature_dicts(feats)

    def score_features(self, macro_feats: dict[str, float]) -> float:
        scores: list[float] = []
        for name, (lo, hi, scale, use_log) in self.bands.items():
            val = float(macro_feats[name])
            x = math.log1p(max(0.0, val)) if use_log else val
            if lo <= x <= hi:
                scores.append(1.0)
            else:
                dist = (lo - x) if x < lo else (x - hi)
                scores.append(math.exp(-((dist / scale) ** 2)))
        return float(sum(scores) / max(1, len(scores)))

    def score_stream(self, v2_stream: str, final_text: str | None = None, *, soft_anchor: bool = True) -> tuple[float, dict[str, float]]:
        try:
            macro_stream = decompose_v2(v2_stream, soft_anchor=soft_anchor).macro_stream
            feats = extract_behavioral_features(macro_stream, final_text, soft_anchor=soft_anchor)
            return self.score_features(feats), feats
        except CodecError:
            return 0.0, {}


@dataclass
class RewardBreakdown:
    total: float
    syntax_valid: float
    replay_sim: float
    exact_match: float
    human_score: float
    style_match: float
    decoded_text: str
    error: str | None = None


def char_similarity(pred: str, target: str) -> float:
    """Fast normalized character similarity in [0, 1] (1.0 iff pred == target)."""
    if pred == target:
        return 1.0
    if not pred and not target:
        return 1.0
    if not pred or not target:
        return 0.0
    return float(difflib.SequenceMatcher(None, pred, target, autojunk=False).ratio())


def decode_best_effort(v2_stream: str, *, soft_anchor: bool = False) -> tuple[str, bool, str | None]:
    """Replay as far as valid; returns (trimmed_text, fully_valid, error_msg)."""
    state = EditorState()
    try:
        for op, arg in parse_v2(v2_stream):
            state.apply(op, arg, soft_anchor=soft_anchor)
        if state.in_paste:
            return state.text.rstrip(), False, "unclosed <PASTE>"
        return state.text.rstrip(), True, None
    except CodecError as ex:
        return state.text.rstrip(), False, str(ex)


def trajectory_cleanliness_penalty(
    v2_stream: str,
    final_text: str,
    *,
    soft_anchor: bool = True,
) -> float:
    """Measure mid-trajectory vandalism in [0.0, 1.0] (0.0 = spotless, 1.0 = heavy botched edits).

    Penalizes:
      1. Mid-doc `<AT>`/`<BEFORE>`/`<JUMP_START>` blocks that degrade similarity to `final_text`
         (e.g. turning `head east or west` into `head st oror wn`) or wander with zero net edits.
      2. End-of-doc `<DEL>` chains that overshoot backward across an already-exact sentence boundary.
    """
    canonical = final_text.rstrip()
    try:
        ops = list(parse_v2(v2_stream))
    except CodecError:
        return 1.0

    nav_openers = ("AT", "BEFORE", "JUMP_START")
    state = EditorState()
    botched_blocks = 0
    noop_blocks = 0
    over_deletes = 0
    last_non_wait = ""

    # Track mid-doc blocks online
    in_mid_block = False
    mid_text_before = ""
    mid_sim_before = 0.0
    mid_nav_ops = 0

    def _finish_mid_block() -> None:
        nonlocal in_mid_block, botched_blocks, noop_blocks, mid_nav_ops
        if not in_mid_block:
            return
        cur_txt = state.text
        if cur_txt == mid_text_before:
            if mid_nav_ops >= 2:
                noop_blocks += 1
        else:
            cur_sim = char_similarity(cur_txt, canonical)
            if cur_sim < mid_sim_before - 0.0005:
                botched_blocks += 1
        in_mid_block = False
        mid_nav_ops = 0

    for op, arg in ops:
        if op in nav_openers:
            _finish_mid_block()
            in_mid_block = True
            mid_text_before = state.text
            mid_sim_before = char_similarity(mid_text_before, canonical)
            mid_nav_ops = 1
        elif op == "JUMP_END" and in_mid_block:
            _finish_mid_block()
        elif in_mid_block and op in ("MOVE_+", "MOVE_-"):
            mid_nav_ops += 1

        if op == "DEL" and not state.in_paste and state.cursor == len(state.text):
            d = int(arg)
            good = 0
            lim = min(len(state.text), len(canonical))
            while good < lim and state.text[good] == canonical[good]:
                good += 1
            if good > 0:
                sent_floor = 0
                for sep in (". ", "? ", "! ", "\n"):
                    pos = state.text.rfind(sep, 0, good)
                    if pos >= 0:
                        sent_floor = max(sent_floor, pos + len(sep))
                if sent_floor > 0 and state.cursor >= sent_floor and state.cursor - d < sent_floor:
                    if state.cursor > good or last_non_wait == "DEL":
                        over_deletes += 1

        try:
            state.apply(op, arg, soft_anchor=soft_anchor)
        except CodecError:
            break
        if not op.startswith("W_"):
            last_non_wait = op

    _finish_mid_block()
    raw_pen = 0.35 * botched_blocks + 0.15 * noop_blocks + 0.25 * over_deletes
    return float(min(1.0, raw_pen))


def score_rollout(
    v2_stream: str,
    final_text: str,
    *,
    discriminator: HumanDiscriminator | None = None,
    macro_quantile_scorer: MacroQuantileScorer | None = None,
    target_style: str | None = None,
    thresholds: StyleThresholds | None = None,
    soft_anchor: bool = False,
    strict_fidelity_gate: bool = False,
    smooth_fidelity_gate: bool = False,
    exact_weight: float = 1.00,
    sim_weight: float = 1.00,
    human_weight: float = 1.20,
    trajectory_clean_weight: float = 0.0,
) -> RewardBreakdown:
    """Compute composite fidelity + human-realism reward for one generated trajectory."""
    canonical = final_text.rstrip()
    decoded, valid, err = decode_best_effort(v2_stream, soft_anchor=soft_anchor)

    sim = char_similarity(decoded, canonical)
    exact = 1.0 if (valid and decoded == canonical) else 0.0
    syntax_r = 1.0 if valid else 0.0

    human_r = 0.0
    style_r = 0.0
    if valid and sim > 0.5:
        try:
            feats = extract_behavioral_features(v2_stream, canonical, soft_anchor=soft_anchor)
            # Anti-cheat guard: a zero-pause, zero-edit verbatim dump gets 0 realism score
            if feats["pauses_per_100c"] < 0.5 and feats["edits_per_100c"] < 0.1:
                human_r = 0.0
            else:
                disc_r: float | None = None
                if discriminator is not None:
                    disc_r = discriminator.score_stream(v2_stream, canonical, soft_anchor=soft_anchor)
                q_r: float | None = None
                if macro_quantile_scorer is not None:
                    q_r, _ = macro_quantile_scorer.score_stream(v2_stream, canonical, soft_anchor=soft_anchor)

                if disc_r is not None and q_r is not None:
                    human_r = 0.50 * disc_r + 0.50 * q_r
                elif disc_r is not None:
                    human_r = disc_r
                elif q_r is not None:
                    human_r = q_r
                else:
                    # Fallback human-range smoothness score if no discriminator checkpoint is loaded
                    pause_ok = 1.0 if 3.0 <= feats["pauses_per_100c"] <= 50.0 else 0.2
                    edit_ok = 1.0 if 1.0 <= feats["edits_per_100c"] <= 15.0 else 0.2
                    mid_ok = 1.0 if feats["pause_ctx_mid_word"] >= 0.15 else 0.3
                    human_r = (pause_ok + edit_ok + mid_ok) / 3.0

            if target_style and thresholds is not None:
                pred_parts = dict(kv.split("=") for kv in thresholds.format_style(feats).split())
                tgt_parts = dict(kv.split("=") for kv in target_style.split())
                matches = sum(1 for k, v in tgt_parts.items() if pred_parts.get(k) == v)
                style_r = matches / max(1, len(tgt_parts))
        except CodecError:
            human_r = 0.0

    # Gate human-likeness reward on high replay fidelity so policy cannot hallucinate essays
    if smooth_fidelity_gate:
        fidelity_gate = max(0.0, min(1.0, (sim - 0.85) / 0.12))
    elif strict_fidelity_gate:
        fidelity_gate = 1.0 if sim >= 0.96 else max(0.0, (sim - 0.80) / 0.16) * 0.35
    else:
        fidelity_gate = 1.0 if sim >= 0.85 else max(0.0, (sim - 0.5) / 0.35) * 0.25
    traj_pen = (
        trajectory_cleanliness_penalty(v2_stream, canonical, soft_anchor=soft_anchor)
        if (valid and trajectory_clean_weight > 0.0)
        else 0.0
    )
    total = (
        0.20 * syntax_r
        + sim_weight * sim
        + exact_weight * exact
        + human_weight * human_r * fidelity_gate
        + (0.30 * style_r * fidelity_gate if target_style else 0.0)
        - trajectory_clean_weight * traj_pen
    )
    return RewardBreakdown(
        total=total,
        syntax_valid=syntax_r,
        replay_sim=sim,
        exact_match=exact,
        human_score=human_r,
        style_match=style_r,
        decoded_text=decoded,
        error=err,
    )
