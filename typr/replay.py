"""Live real-time terminal typing animator for watching human or AI writing processes."""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import textwrap
import time
from pathlib import Path
from typing import TextIO

import pyarrow.parquet as pq

from typr.codec import CodecError, EditorState, WAIT_MS, WAIT_NAMES, parse_v2

_FAST_BIGRAMS = frozenset(
    {
        "th", "he", "in", "er", "an", "re", "on", "at", "en", "nd",
        "ti", "es", "or", "te", "of", "ed", "is", "it", "al", "ar",
        "st", "to", "nt", "ng", "se", "ha", "as", "ou", "io", "le",
    }
)


def _human_char_delay_sec(prev_ch: str, ch: str, base_ms: float, rng: random.Random) -> float:
    """Natural log-normal inter-keystroke delay mimicking human finger cadence."""
    mult = 1.0
    if ch == "\n":
        mult = 1.75
    elif ch in ".?!":
        mult = 1.50
    elif ch in ",;:()\"'-":
        mult = 1.28
    elif ch == " ":
        mult = 1.12
    elif ch.isupper():
        mult = 1.30
    elif prev_ch and prev_ch == ch:
        mult = 0.68
    elif prev_ch and (prev_ch.lower() + ch.lower()) in _FAST_BIGRAMS:
        mult = 0.72
    jitter = max(0.55, min(1.85, math.exp(rng.gauss(0.0, 0.22))))
    return (base_ms * mult * jitter) / 1000.0


def _human_wait_sec(wait_op: str, max_pause_ms: float, rng: random.Random) -> float:
    """Realistic pause duration matching KLiCKe's bucket medians (e.g. <W_500> = 250..750ms)."""
    if wait_op == "W_500":
        ms = rng.uniform(270.0, 440.0)
    else:
        base = float(WAIT_MS[wait_op])
        ms = base * rng.uniform(0.85, 1.12)
    return min(max_pause_ms, ms) / 1000.0


def _wrap_for_terminal(text: str, width: int) -> list[str]:
    lines: list[str] = []
    safe_w = max(20, width)
    for para in text.split("\n"):
        if not para:
            lines.append("")
            continue
        wrapped = textwrap.wrap(
            para,
            width=safe_w,
            replace_whitespace=False,
            drop_whitespace=False,
            break_long_words=True,
            break_on_hyphens=False,
        )
        lines.extend(wrapped or [""])
    return lines


def animate_stream(
    v2_stream: str,
    *,
    speed: float = 4.0,
    char_delay_ms: float = 75.0,
    max_pause_ms: float = 4000.0,
    strict: bool = False,
    use_alt_screen: bool | None = None,
    stream_out: TextIO | None = None,
) -> EditorState:
    """Animate a Codec v2 stream live in the terminal with cursor indicator.

    Uses the terminal alternate screen buffer (when attached to a TTY) and in-place
    cursor-home redraws so replay never floods scrollback with thousands of frames.
    Invalid ops (e.g. an ungrounded `<AT>` anchor) are skipped with a warning in the
    status bar unless `strict=True`.
    """
    out = stream_out if stream_out is not None else sys.stdout
    is_tty = bool(getattr(out, "isatty", lambda: False)())
    alt_screen = is_tty if use_alt_screen is None else use_alt_screen

    state = EditorState()
    skipped_ops: list[str] = []

    def format_frame(status: str, *, clip_to_screen: bool) -> list[str]:
        cols, rows = shutil.get_terminal_size(fallback=(100, 32))
        rule = "-" * min(72, max(20, cols - 1))
        warn_suffix = f" | skipped={len(skipped_ops)}" if skipped_ops else ""
        header = (
            f"typr replay | speed={speed}x | chars={len(state.text)} "
            f"| cursor={state.cursor} | {status}{warn_suffix}"
        )
        doc = state.text
        c = state.cursor
        view = doc[:c] + "▌" + doc[c:]
        lines = [header[: max(20, cols - 1)], rule] + _wrap_for_terminal(view, cols - 1)
        if clip_to_screen and len(lines) > rows - 1:
            # Keep header + rule pinned, and follow the viewport around the live cursor
            body = lines[2:]
            avail = max(4, rows - 3)
            cursor_line = next((i for i, ln in enumerate(body) if "▌" in ln), len(body) - 1)
            start = max(0, min(cursor_line - avail // 2, len(body) - avail))
            lines = lines[:2] + body[start : start + avail]
        return lines

    def render(status: str) -> None:
        if not is_tty:
            return
        lines = format_frame(status, clip_to_screen=True)
        # Cursor home + clear-to-EOL per line + clear remainder of screen (no scrollback flood)
        buf = "\033[H" + "\n".join(f"{ln}\033[K" for ln in lines) + "\033[J"
        out.write(buf)
        out.flush()

    def sleep(sec: float) -> None:
        if sec > 0 and speed > 0:
            time.sleep(sec)

    rng = random.Random(2026 + len(v2_stream))
    prev_ch = ""

    interrupted = False
    if alt_screen:
        out.write("\033[?1049h\033[?25l\033[H\033[J")
        out.flush()

    try:
        for op, arg in parse_v2(v2_stream):
            if op == "TEXT":
                if state.in_paste:
                    state.apply(op, arg)
                    render(f"PASTE ({len(arg)} chars)")
                    sleep(0.15 / speed)
                    prev_ch = arg[-1] if arg else ""
                else:
                    for ch in arg:
                        state.apply("TEXT", ch)
                        render("typing")
                        sleep(_human_char_delay_sec(prev_ch, ch, char_delay_ms, rng) / speed)
                        prev_ch = ch
            elif op in WAIT_NAMES:
                sec = _human_wait_sec(op, max_pause_ms, rng)
                try:
                    state.apply(op, arg)
                except CodecError as exc:
                    if strict:
                        raise
                    skipped_ops.append(f"<{op}>: {exc}")
                    render(f"skipped <{op}>")
                    continue
                render(f"pause <{op}>")
                sleep(sec / speed)
                prev_ch = ""
            elif op in ("DEL", "FDEL"):
                k = int(arg)
                if is_tty and k > 1:
                    # Animate rapid per-keystroke backspace taps instead of instant multi-char vanishes
                    cap_total = 1.2
                    step_sec = min(0.055, cap_total / max(1, k))
                    for step_i in range(k):
                        try:
                            state.apply(op, "1", soft_anchor=True)
                        except CodecError as exc:
                            if strict:
                                raise
                            skipped_ops.append(f"<{op}>{k}: {exc}")
                            break
                        render(f"backspace ({k - step_i})")
                        # First 2 taps slightly slower, then accelerating key-repeat feel
                        tap = (0.068 if step_i < 2 else step_sec * rng.uniform(0.82, 1.15))
                        sleep(tap / speed)
                else:
                    try:
                        state.apply(op, arg, soft_anchor=True)
                    except CodecError as exc:
                        if strict:
                            raise
                        skipped_ops.append(f"<{op}>{arg}: {exc}")
                        render(f"skipped <{op}> {arg}")
                        continue
                    render(f"backspace ({k})")
                    sleep(0.065 / speed)
                prev_ch = ""
            elif op == "SEL":
                # Brief highlight-selection pause before deleting selected span
                if is_tty:
                    render(f"select ({arg} chars)")
                    sleep(0.16 / speed)
                try:
                    state.apply(op, arg, soft_anchor=True)
                except CodecError as exc:
                    if strict:
                        raise
                    skipped_ops.append(f"<{op}>{arg}: {exc}")
                    render(f"skipped <{op}> {arg}")
                    continue
                render(f"delete selection ({arg})")
                sleep(0.09 / speed)
                prev_ch = ""
            else:
                try:
                    state.apply(op, arg, soft_anchor=True)
                except CodecError as exc:
                    if strict:
                        raise
                    skipped_ops.append(f"<{op}>{arg[:24]}: {exc}")
                    render(f"skipped <{op}> {arg[:24]}")
                    sleep(0.10 / speed)
                    continue
                render(f"op <{op}> {arg[:24]}")
                sleep(0.11 / speed)
                prev_ch = ""

        render("DONE")
        if alt_screen:
            sleep(min(0.6, 1.5 / max(speed, 1.0)))
    except KeyboardInterrupt:
        interrupted = True
    finally:
        if alt_screen:
            out.write("\033[?25h\033[?1049l")
            out.flush()

    # Print a single clean final snapshot to the normal terminal buffer
    final_status = "INTERRUPTED" if interrupted else "DONE"
    warn = f" | skipped={len(skipped_ops)}" if skipped_ops else ""
    out.write(
        f"typr replay | speed={speed}x | chars={len(state.text)} | cursor={state.cursor} | {final_status}{warn}\n"
    )
    out.write("-" * 72 + "\n")
    out.write(state.text + "\n")
    if skipped_ops:
        out.write(f"\n[note] skipped {len(skipped_ops)} invalid op(s): {'; '.join(skipped_ops[:5])}\n")
    out.flush()
    return state


def main() -> None:
    p = argparse.ArgumentParser(description="Watch a human or generated Codec v2 stream replay live.")
    p.add_argument("--json", type=Path, default=None, help="Generation output JSON containing 'events_v2'")
    p.add_argument("--parquet", type=Path, default=Path("prepared/val.parquet"))
    p.add_argument("--index", type=int, default=0, help="Row index in parquet to replay")
    p.add_argument("--speed", type=float, default=6.0)
    p.add_argument("--strict", action="store_true", help="Abort on invalid ops instead of skipping them")
    p.add_argument("--no-alt-screen", action="store_true", help="Disable terminal alternate screen buffer")
    args = p.parse_args()

    if args.json:
        stream = json.loads(args.json.read_text(encoding="utf-8"))["events_v2"]
    else:
        rows = pq.read_table(args.parquet).to_pylist()
        stream = rows[args.index]["events_v2"]
    animate_stream(
        stream,
        speed=args.speed,
        strict=args.strict,
        use_alt_screen=False if args.no_alt_screen else None,
    )


if __name__ == "__main__":
    main()
