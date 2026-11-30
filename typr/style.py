"""Human writing-process behavioral profiling & style conditioning.

Extracts a 28-dimensional behavioral signature from any Codec v2 event stream.
This single feature extractor powers:
  1. Multi-persona <STYLE> conditioning (with conditioning dropout during SFT),
  2. The neural Human-vs-AI Process Discriminator (used as a realism reward in GRPO),
  3. Distributional human-likeness evaluation (Wasserstein / JS divergence + Turing AUC).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from typr.codec import EditorState, WAIT_MS, WAIT_NAMES, parse_v2

ACTIVE_WAITS = ("W_500", "W_1s", "W_2s", "W_5s", "W_10s", "W_30s", "W_60s")
PAUSE_CONTEXTS = ("mid_word", "after_space", "after_sentence", "after_punct", "after_newline")

FEATURE_NAMES: tuple[str, ...] = (
    "typed_to_final_ratio",
    "edits_per_100c",
    "dels_per_100c",
    "fdels_per_100c",
    "sels_per_100c",
    "pastes_per_1kc",
    "del_chars_per_100c",
    "del_len_mean",
    "del_len_p90",
    "del_single_frac",
    "mid_doc_edit_frac",
    "jumps_per_1kc",
    "small_moves_per_1kc",
    "pauses_per_100c",
    "wait_frac_500",
    "wait_frac_1s",
    "wait_frac_2s",
    "wait_frac_5s",
    "wait_frac_10s",
    "wait_frac_30s",
    "wait_frac_60s",
    "pause_ctx_mid_word",
    "pause_ctx_after_space",
    "pause_ctx_after_sentence",
    "pause_ctx_after_punct",
    "pause_ctx_after_newline",
    "burst_len_mean",
    "burst_len_p90",
    "burst_len_std",
    "log_wait_ms_per_100c",
)

NUM_FEATURES = len(FEATURE_NAMES)


def _pct(xs: list[int | float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    idx = max(0, min(len(s) - 1, math.ceil(q * len(s)) - 1))
    return float(s[idx])


def extract_behavioral_features(
    v2_stream: str,
    final_text: str | None = None,
    *,
    soft_anchor: bool = False,
) -> dict[str, float]:
    """Replay a Codec v2 stream and compute its 30 behavioral human-likeness features."""
    state = EditorState()
    typed_chars = 0
    del_lens: list[int] = []
    fdel_count = 0
    sel_count = 0
    del_chars_total = 0
    paste_count = 0
    edit_at_end = 0
    edit_mid_doc = 0
    big_jumps = 0
    small_moves = 0
    wait_counts: dict[str, int] = {w: 0 for w in ACTIVE_WAITS}
    pause_ctx: dict[str, int] = {c: 0 for c in PAUSE_CONTEXTS}
    burst_lens: list[int] = []

    for op, arg in parse_v2(v2_stream):
        if op == "TEXT":
            if not state.in_paste:
                typed_chars += len(arg)
                burst_lens.append(len(arg))
            state.apply(op, arg, soft_anchor=soft_anchor)
        elif op == "PASTE":
            paste_count += 1
            state.apply(op, arg, soft_anchor=soft_anchor)
        elif op == "END":
            state.apply(op, arg, soft_anchor=soft_anchor)
        elif op in WAIT_NAMES:
            if op in wait_counts:
                wait_counts[op] += 1
            # Classify pause context BEFORE applying wait
            if state.cursor > 0:
                prev = state.text[state.cursor - 1]
                if prev == "\n":
                    pause_ctx["after_newline"] += 1
                elif prev == " ":
                    if state.cursor >= 2 and state.text[state.cursor - 2] in ".!?":
                        pause_ctx["after_sentence"] += 1
                    else:
                        pause_ctx["after_space"] += 1
                elif prev in ".!?,;:":
                    pause_ctx["after_punct"] += 1
                else:
                    pause_ctx["mid_word"] += 1
            state.apply(op, arg, soft_anchor=soft_anchor)
        elif op in ("JUMP_START", "JUMP_END", "AT", "BEFORE"):
            big_jumps += 1
            state.apply(op, arg, soft_anchor=soft_anchor)
        elif op in ("MOVE_+", "MOVE_-"):
            d = int(arg)
            if d > 16:
                big_jumps += 1
            else:
                small_moves += 1
            state.apply(op, arg, soft_anchor=soft_anchor)
        elif op == "DEL":
            d = int(arg)
            del_lens.append(d)
            del_chars_total += d
            if state.cursor == len(state.text):
                edit_at_end += 1
            else:
                edit_mid_doc += 1
            state.apply(op, arg, soft_anchor=soft_anchor)
        elif op in ("FDEL", "SEL"):
            d = int(arg)
            if op == "FDEL":
                fdel_count += 1
            else:
                sel_count += 1
            del_chars_total += d
            if state.cursor + d == len(state.text):
                edit_at_end += 1
            else:
                edit_mid_doc += 1
            state.apply(op, arg, soft_anchor=soft_anchor)

    n_chars = max(1, len(final_text) if final_text is not None else len(state.text.rstrip()))
    total_edits = len(del_lens) + fdel_count + sel_count
    total_pauses = sum(wait_counts.values())
    total_ctx = max(1, sum(pause_ctx.values()))
    wait_denom = max(1, total_pauses)

    burst_mean = float(np.mean(burst_lens)) if burst_lens else 0.0
    burst_std = float(np.std(burst_lens)) if burst_lens else 0.0

    return {
        "typed_to_final_ratio": typed_chars / n_chars,
        "edits_per_100c": total_edits * 100.0 / n_chars,
        "dels_per_100c": len(del_lens) * 100.0 / n_chars,
        "fdels_per_100c": fdel_count * 100.0 / n_chars,
        "sels_per_100c": sel_count * 100.0 / n_chars,
        "pastes_per_1kc": paste_count * 1000.0 / n_chars,
        "del_chars_per_100c": del_chars_total * 100.0 / n_chars,
        "del_len_mean": float(np.mean(del_lens)) if del_lens else 0.0,
        "del_len_p90": _pct(del_lens, 0.90),
        "del_single_frac": sum(1 for d in del_lens if d == 1) / max(1, len(del_lens)),
        "mid_doc_edit_frac": edit_mid_doc / max(1, edit_at_end + edit_mid_doc),
        "jumps_per_1kc": big_jumps * 1000.0 / n_chars,
        "small_moves_per_1kc": small_moves * 1000.0 / n_chars,
        "pauses_per_100c": total_pauses * 100.0 / n_chars,
        "wait_frac_500": wait_counts["W_500"] / wait_denom,
        "wait_frac_1s": wait_counts["W_1s"] / wait_denom,
        "wait_frac_2s": wait_counts["W_2s"] / wait_denom,
        "wait_frac_5s": wait_counts["W_5s"] / wait_denom,
        "wait_frac_10s": wait_counts["W_10s"] / wait_denom,
        "wait_frac_30s": wait_counts["W_30s"] / wait_denom,
        "wait_frac_60s": wait_counts["W_60s"] / wait_denom,
        "pause_ctx_mid_word": pause_ctx["mid_word"] / total_ctx,
        "pause_ctx_after_space": pause_ctx["after_space"] / total_ctx,
        "pause_ctx_after_sentence": pause_ctx["after_sentence"] / total_ctx,
        "pause_ctx_after_punct": pause_ctx["after_punct"] / total_ctx,
        "pause_ctx_after_newline": pause_ctx["after_newline"] / total_ctx,
        "burst_len_mean": burst_mean,
        "burst_len_p90": _pct(burst_lens, 0.90),
        "burst_len_std": burst_std,
        "log_wait_ms_per_100c": math.log1p(state.elapsed_ms * 100.0 / n_chars),
    }


def features_to_vector(feat: dict[str, float]) -> np.ndarray:
    return np.array([feat[k] for k in FEATURE_NAMES], dtype=np.float32)


@dataclass
class StyleThresholds:
    """Train-only tercile boundaries for discretizing human writer personas."""

    pace: tuple[float, float]       # pauses_per_100c (lower = faster typist)
    edits: tuple[float, float]      # edits_per_100c
    nonlinear: tuple[float, float]  # jumps_per_1kc
    retype: tuple[float, float]     # typed_to_final_ratio

    @classmethod
    def fit(cls, train_features: list[dict[str, float]]) -> StyleThresholds:
        def terciles(key: str) -> tuple[float, float]:
            vals = np.array([f[key] for f in train_features], dtype=np.float64)
            q33, q67 = np.quantile(vals, [1.0 / 3.0, 2.0 / 3.0])
            return (float(q33), float(q67))

        return cls(
            pace=terciles("pauses_per_100c"),
            edits=terciles("edits_per_100c"),
            nonlinear=terciles("jumps_per_1kc"),
            retype=terciles("typed_to_final_ratio"),
        )

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "pace": list(self.pace),
            "edits": list(self.edits),
            "nonlinear": list(self.nonlinear),
            "retype": list(self.retype),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> StyleThresholds:
        return cls(
            pace=(float(d["pace"][0]), float(d["pace"][1])),
            edits=(float(d["edits"][0]), float(d["edits"][1])),
            nonlinear=(float(d["nonlinear"][0]), float(d["nonlinear"][1])),
            retype=(float(d["retype"][0]), float(d["retype"][1])),
        )

    def format_style(self, feat: dict[str, float]) -> str:
        # Lower pauses_per_100c = faster writer
        p = feat["pauses_per_100c"]
        pace_lbl = "fast" if p < self.pace[0] else ("medium" if p < self.pace[1] else "thoughtful")

        e = feat["edits_per_100c"]
        edit_lbl = "clean" if e < self.edits[0] else ("moderate" if e < self.edits[1] else "heavy")

        j = feat["jumps_per_1kc"]
        nl_lbl = "linear" if j < self.nonlinear[0] else ("moderate" if j < self.nonlinear[1] else "jumpy")

        r = feat["typed_to_final_ratio"]
        rt_lbl = "low" if r < self.retype[0] else ("medium" if r < self.retype[1] else "high")

        return f"pace={pace_lbl} edits={edit_lbl} nonlinear={nl_lbl} retype={rt_lbl}"
