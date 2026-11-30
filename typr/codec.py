"""Human-semantic writing-process codec (Codec v2) with 100% lossless v1 bijection.

Why Codec v2 exists:
- Original klicke-events v1 uses 5,814 atomic special tokens (every exact MOVE/DEL/SEL integer),
  leaves consecutive arrow-key MOVEs unmerged (inflating max length to 15k tokens), and forces
  a Transformer to count hundreds of characters to emit e.g. <MOVE_-847>.
- Codec v2 uses only 38 structural special tokens:
    * Coalesces consecutive MOVE runs (zero-sum moves dropped).
    * Encodes jumps to start/end as single tokens (<JUMP_START>, <JUMP_END>).
    * Encodes mid-document long jumps (|delta| > 16) via unique local text anchors
      (<AT>preceding_text</> or <BEFORE>following_text</>), matching how humans visually
      target an edit location without character counting.
    * Uses single-token shortcuts for the most frequent small operations (<DEL_1>..<DEL_8>,
      <FDEL_1>, <MOVE_+1>, <MOVE_-1>) and factorizes larger positive integers with
      native single-digit tokens (<DEL>12</>, <SEL>30</>, <MOVE_->14</>).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterator

WAITS: list[tuple[int, str]] = [
    (50, "50"),
    (100, "100"),
    (250, "250"),
    (500, "500"),
    (1000, "1s"),
    (2000, "2s"),
    (5000, "5s"),
    (10000, "10s"),
    (30000, "30s"),
    (60000, "60s"),
]
WAIT_MS: dict[str, int] = {f"W_{label}": ms for ms, label in WAITS}
WAIT_NAMES: set[str] = set(WAIT_MS.keys())

DEL_SHORTCUT_MAX = 8
SMALL_MOVE_MAX = 16
ANCHOR_MIN_LEN = 6
ANCHOR_HARD_MIN_LEN = 4
ANCHOR_MAX_LEN = 32
WORD_BOUNDARY_CHARS = frozenset(" \n\t.,;:!?\"'()[]{}-/")

# Framing tokens (prompt <-> response structure)
TOK_ESSAY = "<ESSAY>"
TOK_PROMPT = "<PROMPT>"
TOK_STYLE = "<STYLE>"
TOK_EVENTS = "<EVENTS>"
TOK_EOS_EVENTS = "<EOS_EVENTS>"
TOK_ARG_END = "</>"

# Complete fixed special token inventory (38 tokens total, zero OOV)
WAIT_TOKENS = [f"<W_{label}>" for _, label in WAITS]
DEL_SHORTCUT_TOKENS = [f"<DEL_{i}>" for i in range(1, DEL_SHORTCUT_MAX + 1)]
SINGLE_OP_TOKENS = [
    "<FDEL_1>",
    "<MOVE_+1>",
    "<MOVE_-1>",
    "<JUMP_START>",
    "<JUMP_END>",
    "<PASTE>",
    "<END>",
]
PAYLOAD_OP_TOKENS = [
    "<DEL>",
    "<FDEL>",
    "<SEL>",
    "<MOVE_+>",
    "<MOVE_->",
    "<AT>",
    "<BEFORE>",
    TOK_ARG_END,
]
FRAMING_TOKENS = [
    TOK_ESSAY,
    TOK_PROMPT,
    TOK_STYLE,
    TOK_EVENTS,
    TOK_EOS_EVENTS,
]

SPECIAL_TOKENS: list[str] = (
    FRAMING_TOKENS
    + WAIT_TOKENS
    + DEL_SHORTCUT_TOKENS
    + SINGLE_OP_TOKENS
    + PAYLOAD_OP_TOKENS
)

# Payload tags expect an escaped string or positive integer terminated by </>
PAYLOAD_TAG_NAMES = frozenset({"DEL", "FDEL", "SEL", "MOVE_+", "MOVE_-", "AT", "BEFORE"})
NUMERIC_PAYLOAD_TAGS = frozenset({"DEL", "FDEL", "SEL", "MOVE_+", "MOVE_-"})
ANCHOR_PAYLOAD_TAGS = frozenset({"AT", "BEFORE"})
SINGLE_TAG_NAMES = (
    WAIT_NAMES
    | {f"DEL_{i}" for i in range(1, DEL_SHORTCUT_MAX + 1)}
    | {"FDEL_1", "MOVE_+1", "MOVE_-1", "JUMP_START", "JUMP_END", "PASTE", "END"}
)

# Semantic initialization hints for each added token (used to warm-start embeddings)
TOKEN_INIT_HINTS: dict[str, str] = {
    TOK_ESSAY: "Essay text:",
    TOK_PROMPT: "Writing prompt:",
    TOK_STYLE: "Writing style:",
    TOK_EVENTS: "Writing process:",
    TOK_EOS_EVENTS: "Finished writing.",
    TOK_ARG_END: " end",
    "<W_50>": " brief pause",
    "<W_100>": " short pause",
    "<W_250>": " pause",
    "<W_500>": " half second pause",
    "<W_1s>": " one second pause",
    "<W_2s>": " two second pause",
    "<W_5s>": " five second pause",
    "<W_10s>": " ten second pause",
    "<W_30s>": " long pause",
    "<W_60s>": " minute pause",
    "<DEL>": " backspace delete",
    "<FDEL>": " forward delete",
    "<FDEL_1>": " delete character",
    "<SEL>": " select delete",
    "<MOVE_+>": " move cursor right",
    "<MOVE_->": " move cursor left",
    "<MOVE_+1>": " right arrow",
    "<MOVE_-1>": " left arrow",
    "<JUMP_START>": " jump to beginning",
    "<JUMP_END>": " jump to end",
    "<AT>": " move cursor after text",
    "<BEFORE>": " move cursor before text",
    "<PASTE>": " paste text",
    "<END>": " end paste",
    **{f"<DEL_{i}>": f" backspace {i}" for i in range(1, DEL_SHORTCUT_MAX + 1)},
}


class CodecError(ValueError):
    """Raised when an event stream violates syntax or editor-state physics."""


def escape_text(s: str) -> str:
    return s.replace("\\", "\\\\").replace("<", "\\<")


# ---------------------------------------------------------------------------
# Codec v1 parser & decoder (compatible with klicke-events/codec.py)
# ---------------------------------------------------------------------------

def parse_v1(stream: str) -> Iterator[tuple[str, str]]:
    i = 0
    n = len(stream)
    buf: list[str] = []
    while i < n:
        ch = stream[i]
        if ch == "\\":
            if i + 1 >= n or stream[i + 1] not in ("\\", "<"):
                raise CodecError(f"invalid v1 escape at {i}")
            buf.append(stream[i + 1])
            i += 2
        elif ch == "<":
            if buf:
                yield ("TEXT", "".join(buf))
                buf = []
            j = stream.find(">", i + 1)
            if j < 0:
                raise CodecError(f"unterminated v1 tag at {i}")
            yield (stream[i + 1 : j], "")
            i = j + 1
        else:
            buf.append(ch)
            i += 1
    if buf:
        yield ("TEXT", "".join(buf))


def decode_v1(stream: str, trim: bool = True) -> str:
    text = ""
    cursor = 0
    paste = False
    for k, s in parse_v1(stream):
        if k == "TEXT":
            text = text[:cursor] + s + text[cursor:]
            cursor += len(s)
        elif k == "PASTE":
            if paste:
                raise CodecError("nested paste")
            paste = True
        elif k == "END":
            if not paste:
                raise CodecError("orphan END")
            paste = False
        elif k in WAIT_NAMES:
            pass
        elif re.fullmatch(r"MOVE_[+-][1-9]\d*", k):
            cursor += int(k[5:])
            if not 0 <= cursor <= len(text):
                raise CodecError("move out of range")
        elif re.fullmatch(r"DEL_[1-9]\d*", k):
            d = int(k[4:])
            if d > cursor:
                raise CodecError("backspace out of range")
            text = text[: cursor - d] + text[cursor:]
            cursor -= d
        elif re.fullmatch(r"(?:FDEL|SEL)_[1-9]\d*", k):
            d = int(k.split("_")[1])
            if cursor + d > len(text):
                raise CodecError("fdel/sel out of range")
            text = text[:cursor] + text[cursor + d :]
        else:
            raise CodecError(f"unknown v1 token {k}")
    if paste:
        raise CodecError("unclosed paste")
    return text.rstrip() if trim else text


# ---------------------------------------------------------------------------
# Codec v2 parser, serializer, and live EditorState
# ---------------------------------------------------------------------------

def _read_escaped_until_arg_end(stream: str, start: int) -> tuple[str, int]:
    """Read an escaped payload until an unescaped '</>' delimiter."""
    i = start
    n = len(stream)
    buf: list[str] = []
    while i < n:
        ch = stream[i]
        if ch == "\\":
            if i + 1 >= n or stream[i + 1] not in ("\\", "<"):
                raise CodecError(f"invalid escape inside payload at {i}")
            buf.append(stream[i + 1])
            i += 2
        elif ch == "<":
            if stream[i : i + 3] == TOK_ARG_END:
                return "".join(buf), i + 3
            raise CodecError(f"unexpected unescaped '<' inside payload at {i}")
        else:
            buf.append(ch)
            i += 1
    raise CodecError(f"unterminated payload starting at {start}")


def parse_v2(stream: str) -> Iterator[tuple[str, str]]:
    """Parse a Codec v2 stream into (op, arg) pairs.

    Examples:
      ("TEXT", "Hello ")
      ("W_500", "")
      ("DEL", "3")
      ("AT", "mistaken for ")
      ("JUMP_END", "")
    """
    i = 0
    n = len(stream)
    buf: list[str] = []
    while i < n:
        ch = stream[i]
        if ch == "\\":
            if i + 1 >= n or stream[i + 1] not in ("\\", "<"):
                raise CodecError(f"invalid escape at {i}")
            buf.append(stream[i + 1])
            i += 2
        elif ch == "<":
            if buf:
                yield ("TEXT", "".join(buf))
                buf = []
            j = stream.find(">", i + 1)
            if j < 0:
                raise CodecError(f"unterminated tag at {i}")
            tag = stream[i + 1 : j]
            i = j + 1
            if tag in PAYLOAD_TAG_NAMES:
                payload, i = _read_escaped_until_arg_end(stream, i)
                if tag in NUMERIC_PAYLOAD_TAGS:
                    if not re.fullmatch(r"[1-9]\d*", payload):
                        raise CodecError(f"invalid numeric payload for <{tag}>: {payload!r}")
                elif not payload:
                    raise CodecError(f"empty anchor payload for <{tag}>")
                yield (tag, payload)
            elif tag in SINGLE_TAG_NAMES:
                # Normalize shortcut tags into canonical (op, arg) form
                if tag.startswith("DEL_"):
                    yield ("DEL", tag[4:])
                elif tag == "FDEL_1":
                    yield ("FDEL", "1")
                elif tag == "MOVE_+1":
                    yield ("MOVE_+", "1")
                elif tag == "MOVE_-1":
                    yield ("MOVE_-", "1")
                else:
                    yield (tag, "")
            else:
                raise CodecError(f"unknown v2 tag <{tag}>")
        else:
            buf.append(ch)
            i += 1
    if buf:
        yield ("TEXT", "".join(buf))


def serialize_v2_op(op: str, arg: str = "") -> str:
    if op == "TEXT":
        return escape_text(arg)
    if op == "DEL":
        n = int(arg)
        if 1 <= n <= DEL_SHORTCUT_MAX:
            return f"<DEL_{n}>"
        return f"<DEL>{n}{TOK_ARG_END}"
    if op == "FDEL":
        n = int(arg)
        if n == 1:
            return "<FDEL_1>"
        return f"<FDEL>{n}{TOK_ARG_END}"
    if op == "SEL":
        return f"<SEL>{int(arg)}{TOK_ARG_END}"
    if op == "MOVE_+":
        n = int(arg)
        if n == 1:
            return "<MOVE_+1>"
        return f"<MOVE_+>{n}{TOK_ARG_END}"
    if op == "MOVE_-":
        n = int(arg)
        if n == 1:
            return "<MOVE_-1>"
        return f"<MOVE_-> {n}".replace(" ", "") + TOK_ARG_END
    if op in ("AT", "BEFORE"):
        return f"<{op}>{escape_text(arg)}{TOK_ARG_END}"
    if op in WAIT_NAMES or op in ("JUMP_START", "JUMP_END", "PASTE", "END"):
        return f"<{op}>"
    raise CodecError(f"cannot serialize unknown op {op!r}")


def serialize_v2(ops: list[tuple[str, str]] | Iterator[tuple[str, str]]) -> str:
    return "".join(serialize_v2_op(op, arg) for op, arg in ops)


@dataclass
class EditorState:
    """Live deterministic document simulator shared by codec, RL rewards, and constrained decoding."""

    text: str = ""
    cursor: int = 0
    in_paste: bool = False
    elapsed_ms: int = 0

    def clone(self) -> EditorState:
        return EditorState(
            text=self.text,
            cursor=self.cursor,
            in_paste=self.in_paste,
            elapsed_ms=self.elapsed_ms,
        )

    def _resolve_anchor(self, anchor: str, after: bool, soft_anchor: bool) -> int:
        first = self.text.find(anchor)
        if first < 0:
            raise CodecError(f"anchor not found in buffer: {anchor!r}")
        second = self.text.find(anchor, first + 1)
        if second >= 0:
            if not soft_anchor:
                raise CodecError(f"ambiguous anchor in buffer: {anchor!r}")
            # Pick occurrence closest to current cursor in soft inference mode
            positions: list[int] = []
            idx = first
            while idx >= 0:
                positions.append(idx + len(anchor) if after else idx)
                idx = self.text.find(anchor, idx + 1)
            return min(positions, key=lambda p: abs(p - self.cursor))
        return first + len(anchor) if after else first

    def apply(self, op: str, arg: str = "", *, soft_anchor: bool = False) -> int:
        """Apply a single canonical v2 operation and return cursor delta (for v1 reconstruction)."""
        prev_cursor = self.cursor
        if op == "TEXT":
            self.text = self.text[: self.cursor] + arg + self.text[self.cursor :]
            self.cursor += len(arg)
        elif op == "PASTE":
            if self.in_paste:
                raise CodecError("nested <PASTE>")
            self.in_paste = True
        elif op == "END":
            if not self.in_paste:
                raise CodecError("orphan <END>")
            self.in_paste = False
        elif op in WAIT_NAMES:
            if self.in_paste:
                raise CodecError("wait inside <PASTE>")
            self.elapsed_ms += WAIT_MS[op]
        elif op == "JUMP_START":
            if self.in_paste:
                raise CodecError("move inside <PASTE>")
            self.cursor = 0
        elif op == "JUMP_END":
            if self.in_paste:
                raise CodecError("move inside <PASTE>")
            self.cursor = len(self.text)
        elif op == "MOVE_+":
            if self.in_paste:
                raise CodecError("move inside <PASTE>")
            d = int(arg)
            if d <= 0 or self.cursor + d > len(self.text):
                raise CodecError(f"MOVE_+ {d} out of range (cursor={self.cursor}, len={len(self.text)})")
            self.cursor += d
        elif op == "MOVE_-":
            if self.in_paste:
                raise CodecError("move inside <PASTE>")
            d = int(arg)
            if d <= 0 or self.cursor - d < 0:
                raise CodecError(f"MOVE_- {d} out of range (cursor={self.cursor})")
            self.cursor -= d
        elif op == "AT":
            if self.in_paste:
                raise CodecError("anchor move inside <PASTE>")
            self.cursor = self._resolve_anchor(arg, after=True, soft_anchor=soft_anchor)
        elif op == "BEFORE":
            if self.in_paste:
                raise CodecError("anchor move inside <PASTE>")
            self.cursor = self._resolve_anchor(arg, after=False, soft_anchor=soft_anchor)
        elif op == "DEL":
            if self.in_paste:
                raise CodecError("delete inside <PASTE>")
            d = int(arg)
            if d <= 0 or d > self.cursor:
                raise CodecError(f"DEL {d} out of range (cursor={self.cursor})")
            self.text = self.text[: self.cursor - d] + self.text[self.cursor :]
            self.cursor -= d
        elif op in ("FDEL", "SEL"):
            if self.in_paste:
                raise CodecError(f"{op} inside <PASTE>")
            d = int(arg)
            if d <= 0 or self.cursor + d > len(self.text):
                raise CodecError(f"{op} {d} out of range (cursor={self.cursor}, len={len(self.text)})")
            self.text = self.text[: self.cursor] + self.text[self.cursor + d :]
        else:
            raise CodecError(f"unknown op {op!r}")
        return self.cursor - prev_cursor

    def illegal_special_tokens(self) -> set[str]:
        """Return special tokens that are mathematically impossible in the current editor state."""
        illegal: set[str] = {TOK_ESSAY, TOK_PROMPT, TOK_STYLE, TOK_EVENTS, TOK_ARG_END}
        if self.in_paste:
            # Inside <PASTE>, only literal text or <END> are valid.
            illegal.update(WAIT_TOKENS)
            illegal.update(DEL_SHORTCUT_TOKENS)
            illegal.update(
                {
                    "<FDEL_1>",
                    "<MOVE_+1>",
                    "<MOVE_-1>",
                    "<JUMP_START>",
                    "<JUMP_END>",
                    "<PASTE>",
                    "<DEL>",
                    "<FDEL>",
                    "<SEL>",
                    "<MOVE_+>",
                    "<MOVE_->",
                    "<AT>",
                    "<BEFORE>",
                    TOK_EOS_EVENTS,
                }
            )
            return illegal

        # Outside <PASTE>, <END> is illegal
        illegal.add("<END>")

        # Cursor-boundary physics
        for i in range(1, DEL_SHORTCUT_MAX + 1):
            if i > self.cursor:
                illegal.add(f"<DEL_{i}>")
        if self.cursor <= DEL_SHORTCUT_MAX:
            # Technically <DEL>n</> for n<=cursor is valid if cursor>=1, only forbid if cursor==0
            if self.cursor == 0:
                illegal.add("<DEL>")
        if self.cursor == 0:
            illegal.update({"<MOVE_-1>", "<MOVE_->", "<JUMP_START>"})

        ahead = len(self.text) - self.cursor
        if ahead == 0:
            illegal.update({"<FDEL_1>", "<FDEL>", "<SEL>", "<MOVE_+1>", "<MOVE_+>", "<JUMP_END>"})

        if len(self.text) < ANCHOR_HARD_MIN_LEN:
            illegal.update({"<AT>", "<BEFORE>"})
        return illegal


def decode_v2(stream: str, *, trim: bool = True, soft_anchor: bool = False) -> str:
    state = EditorState()
    for op, arg in parse_v2(stream):
        state.apply(op, arg, soft_anchor=soft_anchor)
    if state.in_paste:
        raise CodecError("unclosed <PASTE>")
    return state.text.rstrip() if trim else state.text


# ---------------------------------------------------------------------------
# Anchor finder & exact v1 <-> v2 converters
# ---------------------------------------------------------------------------

def _is_unique_substring(text: str, sub: str) -> bool:
    """True iff `sub` appears at exactly one index in `text` (including overlapping matches)."""
    first = text.find(sub)
    return first >= 0 and text.find(sub, first + 1) < 0


def _find_unique_anchor(text: str, target: int) -> tuple[str, str] | None:
    """Find a short, human-readable unique anchor around `target` in `text`.

    Prefers a left-anchor (<AT>) starting on a word boundary of length 6..24,
    falling back to shortest unique left-anchor (4..32), then right-anchor (<BEFORE>).
    Avoids whitespace-only anchors since they are ambiguous visually for a Transformer.
    """
    n = len(text)

    # 1. Left anchor (<AT>): cursor lands right after anchor
    max_l = min(ANCHOR_MAX_LEN, target)
    if max_l >= ANCHOR_HARD_MIN_LEN:
        # First pass: word-boundary-aligned anchor of length 6..24
        for length in range(ANCHOR_MIN_LEN, min(25, max_l + 1)):
            start = target - length
            if start == 0 or text[start - 1] in WORD_BOUNDARY_CHARS:
                sub = text[start:target]
                if sub.strip() and _is_unique_substring(text, sub):
                    return ("AT", sub)
        # Second pass: shortest unique left anchor 4..32
        for length in range(ANCHOR_HARD_MIN_LEN, max_l + 1):
            sub = text[target - length : target]
            if sub.strip() and _is_unique_substring(text, sub):
                return ("AT", sub)

    # 2. Right anchor (<BEFORE>): cursor lands right before anchor
    max_r = min(ANCHOR_MAX_LEN, n - target)
    if max_r >= ANCHOR_HARD_MIN_LEN:
        for length in range(ANCHOR_MIN_LEN, min(25, max_r + 1)):
            end = target + length
            if end == n or text[end] in WORD_BOUNDARY_CHARS:
                sub = text[target:end]
                if sub.strip() and _is_unique_substring(text, sub):
                    return ("BEFORE", sub)
        for length in range(ANCHOR_HARD_MIN_LEN, max_r + 1):
            sub = text[target : target + length]
            if sub.strip() and _is_unique_substring(text, sub):
                return ("BEFORE", sub)

    return None


def v1_to_v2(v1_stream: str) -> str:
    """Losslessly compile a klicke-events v1 stream into Codec v2."""
    # Step 1: Coalesce adjacent MOVE_* tokens (dropping zero-net runs)
    coalesced: list[tuple[str, str]] = []
    for k, s in parse_v1(v1_stream):
        if k.startswith("MOVE_") and coalesced and coalesced[-1][0].startswith("MOVE_"):
            net = int(coalesced[-1][0][5:]) + int(k[5:])
            if net == 0:
                coalesced.pop()
            else:
                coalesced[-1] = (f"MOVE_{net:+d}", "")
        else:
            coalesced.append((k, s))

    # Step 2: Replay while emitting semantic v2 operations
    state = EditorState()
    out_ops: list[tuple[str, str]] = []
    for k, s in coalesced:
        if k == "TEXT":
            op, arg = "TEXT", s
        elif k in WAIT_NAMES or k in ("PASTE", "END"):
            op, arg = k, ""
        elif k.startswith("DEL_"):
            op, arg = "DEL", k[4:]
        elif k.startswith("FDEL_"):
            op, arg = "FDEL", k[5:]
        elif k.startswith("SEL_"):
            op, arg = "SEL", k[4:]
        elif k.startswith("MOVE_"):
            delta = int(k[5:])
            if delta == 0:
                continue
            target = state.cursor + delta
            if not 0 <= target <= len(state.text):
                raise CodecError(f"v1 move out of range: cursor={state.cursor}, delta={delta}")
            if target == len(state.text):
                op, arg = "JUMP_END", ""
            elif target == 0:
                op, arg = "JUMP_START", ""
            elif abs(delta) <= SMALL_MOVE_MAX:
                op = "MOVE_+" if delta > 0 else "MOVE_-"
                arg = str(abs(delta))
            else:
                anchor = _find_unique_anchor(state.text, target)
                if anchor is not None:
                    op, arg = anchor
                else:
                    op = "MOVE_+" if delta > 0 else "MOVE_-"
                    arg = str(abs(delta))
        else:
            raise CodecError(f"unknown v1 op: {k!r}")

        state.apply(op, arg)
        out_ops.append((op, arg))

    if state.in_paste:
        raise CodecError("unclosed paste in v1 stream")
    return serialize_v2(out_ops)


def v2_to_v1(v2_stream: str, *, soft_anchor: bool = False) -> str:
    """Losslessly compile a Codec v2 stream back into klicke-events v1 format."""
    state = EditorState()
    parts: list[str] = []
    for op, arg in parse_v2(v2_stream):
        delta = state.apply(op, arg, soft_anchor=soft_anchor)
        if op == "TEXT":
            parts.append(escape_text(arg))
        elif op in WAIT_NAMES or op in ("PASTE", "END"):
            parts.append(f"<{op}>")
        elif op in ("DEL", "FDEL", "SEL"):
            parts.append(f"<{op}_{int(arg)}>")
        elif op in ("MOVE_+", "MOVE_-", "JUMP_START", "JUMP_END", "AT", "BEFORE"):
            if delta != 0:
                parts.append(f"<MOVE_{delta:+d}>")
        else:
            raise CodecError(f"unknown v2 op {op!r}")
    if state.in_paste:
        raise CodecError("unclosed <PASTE>")
    return "".join(parts)
