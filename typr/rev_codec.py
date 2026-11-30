"""Lossless Reverse-Time Structural Edit Codec & Pause/Typo Factorization (TyprNet v4 / RevTypr).

Decomposes ANY real KLiCKe Codec v2 trajectory losslessly into three orthogonal,
100%-exact-by-construction layers (trained strictly on real human KLiCKe data):

  Layer 1 — Structural Edit History (Reverse-Time Markov Chain, D_T = T_final -> D_0 = ""):
      Every non-wait, non-micro-typo edit episode is represented as an invertible
      character-level transition `RevStep` on document state (D_t, c_t):
        * DRAFT_TAIL   : linear typing burst at end of document
        * MID_INSERT   : mid-document insertion at exact char span [start:end]
        * END_DELETE   : end-of-doc false start / macro delete (+ optional immediate retype)
        * MID_EDIT     : mid-doc delete or replacement via DEL / SEL / FDEL
        * NAV_ONLY     : cursor navigation / arrow-key step without immediate text change
        * PASTE_SPAN   : pasted text block
      Any valid backward sequence reducing D_T = T_final to D_0 = "" compiles forward via
      `compile_reverse_steps` into a 100.000% syntax-valid, character-for-character EXACT
      Codec v2 macro stream — by mathematical construction, with zero post-editing.

  Layer 2 — Character-Level Typo & Local Recovery (TypoMotorNet v3):
      Local micro-typos (DEL_1..6 strictly inside linear TEXT bursts, waits stripped).

  Layer 3 — Unified Global Pause & Rhythm Targets (PauseNet):
      Exact inter-event / inter-character pause labels {NONE, W_500..W_60s} aligned 1-to-1
      with the complete keystroke + edit + navigation stream.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from typr.codec import (
    ANCHOR_HARD_MIN_LEN,
    ANCHOR_MAX_LEN,
    ANCHOR_MIN_LEN,
    SMALL_MOVE_MAX,
    WAIT_MS,
    WAIT_NAMES,
    WORD_BOUNDARY_CHARS,
    CodecError,
    EditorState,
    decode_v2,
    parse_v2,
    serialize_v2,
)
from typr.hierarchy import MICRO_MAX_DEL, MicroSegment, recompose_v2

# Canonical pause classes predicted by PauseNet (index 0 = no pause)
PAUSE_CLASSES: tuple[str, ...] = (
    "NONE",
    "W_500",
    "W_1s",
    "W_2s",
    "W_5s",
    "W_10s",
    "W_30s",
    "W_60s",
)
PAUSE_TO_ID: dict[str, int] = {p: i for i, p in enumerate(PAUSE_CLASSES)}
ID_TO_PAUSE: dict[int, str] = {i: p for i, p in enumerate(PAUSE_CLASSES)}
NUM_PAUSE_CLASSES = len(PAUSE_CLASSES)

# Canonical Layer-1 reverse action types
REV_ACTIONS: tuple[str, ...] = (
    "DRAFT_TAIL",
    "MID_INSERT",
    "END_DELETE",
    "MID_EDIT",
    "NAV_ONLY",
    "PASTE_SPAN",
)
REV_ACTION_TO_ID: dict[str, int] = {a: i for i, a in enumerate(REV_ACTIONS)}

DEL_MODES: tuple[str, ...] = ("NONE", "DEL", "SEL", "FDEL")
DEL_MODE_TO_ID: dict[str, int] = {m: i for i, m in enumerate(DEL_MODES)}

NAV_KINDS: tuple[str, ...] = ("NONE", "AT", "BEFORE", "MOVE_-", "MOVE_+", "JUMP_START", "JUMP_END")
NAV_KIND_TO_ID: dict[str, int] = {k: i for i, k in enumerate(NAV_KINDS)}

RevActionKind = Literal["DRAFT_TAIL", "MID_INSERT", "END_DELETE", "MID_EDIT", "NAV_ONLY", "PASTE_SPAN"]


@dataclass
class RevStep:
    """One invertible structural edit step, expressed on post-edit state D_t.

    Applying `undo_on(D_t)` yields `D_{t-1}` and cursor `prev_cursor`.
    Reversing a list of `RevStep`s (from D_T = final_text down to D_0 = "") and
    compiling forward yields a 100% exact Codec v2 stream for `final_text`.
    """

    action: RevActionKind
    start: int              # Start char offset in D_t (for NAV_ONLY: prev_cursor)
    end: int                # End char offset in D_t (D_t[start:end] is the newly inserted/typed text)
    old_text: str = ""      # Text that existed in D_{t-1} before DEL/SEL/FDEL ("" if pure insert/nav)
    del_mode: str = "NONE"  # NONE | DEL | SEL | FDEL
    nav_kind: str = "NONE"  # NONE | AT | BEFORE | MOVE_- | MOVE_+ | JUMP_START | JUMP_END
    prev_cursor: int = 0    # Cursor position in D_{t-1} BEFORE this step's nav/edit
    post_cursor: int = 0    # Cursor position in D_t AFTER this step's edit

    def undo(self, doc_after: str) -> tuple[str, int]:
        """Deterministically invert this step: (D_t) -> (D_{t-1}, c_{t-1})."""
        if self.action == "NAV_ONLY":
            return doc_after, self.prev_cursor
        if not (0 <= self.start <= self.end <= len(doc_after)):
            raise CodecError(
                f"RevStep {self.action} span [{self.start}:{self.end}] out of range for len={len(doc_after)}"
            )
        doc_before = doc_after[: self.start] + self.old_text + doc_after[self.end :]
        return doc_before, self.prev_cursor


@dataclass
class PauseAlignedStream:
    """Flattened atomic non-wait stream + exact 1-to-1 pause class targets."""

    # Each atomic token is either ("CHAR", single_char) or a structural op ("DEL", "3"), ("AT", "foo"), etc.
    atoms: list[tuple[str, str]]
    # pause_after[i] is the pause class ID occurring immediately AFTER atoms[i] (len == len(atoms))
    pause_after: list[int]
    # Optional leading pause before atoms[0] (usually NONE)
    leading_pause: int = 0


def _bucket_wait_ms(total_ms: int) -> int:
    """Map an accumulated wait duration (ms) to the nearest canonical PAUSE_CLASSES ID."""
    if total_ms <= 0:
        return 0
    # Nearest bucket in log space among active waits (500ms..60000ms)
    best_id = 1
    best_dist = float("inf")
    for idx in range(1, len(PAUSE_CLASSES)):
        ms = WAIT_MS[PAUSE_CLASSES[idx]]
        dist = abs(total_ms - ms) / max(ms, 1)
        if dist < best_dist:
            best_dist = dist
            best_id = idx
    return best_id


def strip_waits_with_targets(v2_stream: str) -> tuple[str, PauseAlignedStream]:
    """Strip all wait tokens from a Codec v2 stream and record exact pause targets per atomic step.

    Guarantees:
      - `decode_v2(no_wait_stream, trim=False) == decode_v2(v2_stream, trim=False)`
      - `inject_waits(aligned.atoms, aligned.pause_after, aligned.leading_pause)` replays identically
        to `v2_stream` (with rare stacked/sub-500ms waits normalized to canonical PAUSE_CLASSES).
    """
    no_wait_ops: list[tuple[str, str]] = []
    atoms: list[tuple[str, str]] = []
    pause_after: list[int] = []
    leading_ms = 0
    pending_ms = 0
    in_paste = False

    for op, arg in parse_v2(v2_stream):
        if op in WAIT_NAMES:
            ms = WAIT_MS[op]
            if not atoms:
                leading_ms += ms
            else:
                pending_ms += ms
            continue

        # Flush any accumulated wait onto the previous atom
        if pending_ms > 0 and pause_after:
            pause_after[-1] = _bucket_wait_ms(pending_ms)
            pending_ms = 0

        if op == "PASTE":
            in_paste = True
            no_wait_ops.append((op, arg))
            atoms.append((op, arg))
            pause_after.append(0)
        elif op == "END":
            in_paste = False
            no_wait_ops.append((op, arg))
            atoms.append((op, arg))
            pause_after.append(0)
        elif op == "TEXT":
            no_wait_ops.append((op, arg))
            if in_paste:
                # Never split pasted blocks into per-char pause slots
                atoms.append(("PASTE_TEXT", arg))
                pause_after.append(0)
            else:
                for ch in arg:
                    atoms.append(("CHAR", ch))
                    pause_after.append(0)
        else:
            no_wait_ops.append((op, arg))
            atoms.append((op, arg))
            pause_after.append(0)

    if pending_ms > 0 and pause_after:
        pause_after[-1] = _bucket_wait_ms(pending_ms)

    # Coalesce adjacent TEXT ops in no_wait_ops cleanly
    merged_ops: list[tuple[str, str]] = []
    for op, arg in no_wait_ops:
        if op == "TEXT" and merged_ops and merged_ops[-1][0] == "TEXT":
            merged_ops[-1] = ("TEXT", merged_ops[-1][1] + arg)
        else:
            merged_ops.append((op, arg))

    aligned = PauseAlignedStream(
        atoms=atoms,
        pause_after=pause_after,
        leading_pause=_bucket_wait_ms(leading_ms) if leading_ms > 0 else 0,
    )
    return serialize_v2(merged_ops), aligned


def inject_waits(
    atoms: list[tuple[str, str]],
    pause_after: list[int],
    leading_pause: int = 0,
) -> str:
    """Re-serialize atomic non-wait stream + predicted pause IDs into a valid Codec v2 stream."""
    if len(atoms) != len(pause_after):
        raise ValueError(f"atoms ({len(atoms)}) and pause_after ({len(pause_after)}) length mismatch")
    ops: list[tuple[str, str]] = []
    if leading_pause > 0:
        ops.append((ID_TO_PAUSE[leading_pause], ""))

    text_buf: list[str] = []

    def flush_text() -> None:
        if text_buf:
            ops.append(("TEXT", "".join(text_buf)))
            text_buf.clear()

    in_paste = False
    for (op, arg), pid in zip(atoms, pause_after):
        if op == "CHAR":
            text_buf.append(arg)
            if pid > 0 and not in_paste:
                flush_text()
                ops.append((ID_TO_PAUSE[pid], ""))
        elif op == "PASTE_TEXT":
            flush_text()
            ops.append(("TEXT", arg))
        else:
            flush_text()
            if op == "PASTE":
                in_paste = True
            elif op == "END":
                in_paste = False
            ops.append((op, arg))
            if pid > 0 and not in_paste:
                ops.append((ID_TO_PAUSE[pid], ""))

    flush_text()
    return serialize_v2(ops)


def decompose_no_wait_stream(
    no_wait_stream: str,
    *,
    soft_anchor: bool = True,
) -> tuple[str, list[MicroSegment]]:
    """Factor a wait-free Codec v2 stream into (structural_macro_stream, typo_segments).

    Identical lossless semantics to `typr.hierarchy.decompose_v2`, specialized for wait-free
    streams so `TypoMotorNet v3` learns pure physical finger slips & DEL_1..6 recoveries.
    """
    ops = list(parse_v2(no_wait_stream))
    macro_ops: list[tuple[str, str]] = []
    typo_segments: list[MicroSegment] = []

    doc_state = EditorState()
    seg_ops: list[tuple[str, str]] = []
    seg_buf = ""

    def flush_segment() -> None:
        nonlocal seg_ops, seg_buf
        if not seg_ops:
            return
        if not seg_buf:
            for op, arg in seg_ops:
                if op == "TEXT":
                    typo_segments.append(
                        MicroSegment(
                            clean_text=arg,
                            micro_stream=serialize_v2([("TEXT", arg)]),
                            prev_context=doc_state.text[max(0, doc_state.cursor - 64) : doc_state.cursor],
                            next_context=doc_state.text[doc_state.cursor : doc_state.cursor + 32],
                            at_doc_end=(doc_state.cursor == len(doc_state.text)),
                        )
                    )
                doc_state.apply(op, arg, soft_anchor=soft_anchor)
                macro_ops.append((op, arg))
            seg_ops = []
            seg_buf = ""
            return

        prev_ctx = doc_state.text[max(0, doc_state.cursor - 64) : doc_state.cursor]
        next_ctx = doc_state.text[doc_state.cursor : doc_state.cursor + 32]
        at_end = doc_state.cursor == len(doc_state.text)
        micro_str = serialize_v2(seg_ops)
        doc_state.apply("TEXT", seg_buf, soft_anchor=soft_anchor)
        macro_ops.append(("TEXT", seg_buf))
        typo_segments.append(
            MicroSegment(
                clean_text=seg_buf,
                micro_stream=micro_str,
                prev_context=prev_ctx,
                next_context=next_ctx,
                at_doc_end=at_end,
            )
        )
        seg_ops = []
        seg_buf = ""

    in_paste = False
    for op, arg in ops:
        if op == "PASTE":
            flush_segment()
            in_paste = True
            doc_state.apply(op, arg, soft_anchor=soft_anchor)
            macro_ops.append((op, arg))
        elif op == "END":
            in_paste = False
            doc_state.apply(op, arg, soft_anchor=soft_anchor)
            macro_ops.append((op, arg))
        elif in_paste:
            doc_state.apply(op, arg, soft_anchor=soft_anchor)
            macro_ops.append((op, arg))
        elif op == "TEXT":
            seg_ops.append((op, arg))
            seg_buf += arg
        elif op == "DEL" and int(arg) <= MICRO_MAX_DEL and int(arg) <= len(seg_buf):
            d = int(arg)
            seg_ops.append((op, arg))
            seg_buf = seg_buf[:-d]
        else:
            flush_segment()
            doc_state.apply(op, arg, soft_anchor=soft_anchor)
            macro_ops.append((op, arg))

    flush_segment()
    return serialize_v2(macro_ops), typo_segments


def _choose_nav_ops(state: EditorState, target_pos: int, preferred_nav: str = "NONE") -> list[tuple[str, str]]:
    """Emit guaranteed-valid Codec v2 navigation op(s) moving `state.cursor` to `target_pos`."""
    cur = state.cursor
    n = len(state.text)
    target_pos = max(0, min(n, target_pos))
    if target_pos == cur:
        return []

    delta = target_pos - cur
    # Exact boundary shortcuts
    if target_pos == 0 and (preferred_nav == "JUMP_START" or abs(delta) > SMALL_MOVE_MAX):
        return [("JUMP_START", "")]
    if target_pos == n and (preferred_nav == "JUMP_END" or abs(delta) > SMALL_MOVE_MAX):
        return [("JUMP_END", "")]

    # Small arrow-key moves
    if abs(delta) <= SMALL_MOVE_MAX and preferred_nav not in ("AT", "BEFORE"):
        return [("MOVE_+", str(delta))] if delta > 0 else [("MOVE_-", str(-delta))]

    # Prefer unique local text anchor for big jumps (matching Codec v2)
    def find_unique_anchor(after: bool) -> str | None:
        buf = state.text
        for length in range(ANCHOR_MIN_LEN, ANCHOR_MAX_LEN + 1):
            if after:
                lo = target_pos - length
                if lo < 0:
                    break
                cand = buf[lo:target_pos]
            else:
                hi = target_pos + length
                if hi > n:
                    break
                cand = buf[target_pos:hi]
            first = buf.find(cand)
            if first >= 0 and buf.find(cand, first + 1) < 0:
                # Prefer clean word-boundary edges when available
                if length >= ANCHOR_MIN_LEN:
                    return cand
        for length in range(ANCHOR_HARD_MIN_LEN, ANCHOR_MIN_LEN):
            if after:
                lo = target_pos - length
                if lo < 0:
                    break
                cand = buf[lo:target_pos]
            else:
                hi = target_pos + length
                if hi > n:
                    break
                cand = buf[target_pos:hi]
            first = buf.find(cand)
            if first >= 0 and buf.find(cand, first + 1) < 0:
                return cand
        return None

    if preferred_nav == "BEFORE":
        anc = find_unique_anchor(after=False)
        if anc is not None:
            return [("BEFORE", anc)]
        anc = find_unique_anchor(after=True)
        if anc is not None:
            return [("AT", anc)]
    else:
        anc = find_unique_anchor(after=True)
        if anc is not None:
            return [("AT", anc)]
        anc = find_unique_anchor(after=False)
        if anc is not None:
            return [("BEFORE", anc)]

    # Guaranteed fallback: exact MOVE_+/MOVE_-
    return [("MOVE_+", str(delta))] if delta > 0 else [("MOVE_-", str(-delta))]


def extract_reverse_steps(
    struct_macro_stream: str,
    *,
    soft_anchor: bool = True,
    max_tail_chunk: int = 160,
) -> tuple[str, list[RevStep]]:
    """Parse a wait-free structural macro stream into (final_text, rev_steps_backward).

    `rev_steps_backward[0]` is the LAST edit that produced `final_text`;
    `rev_steps_backward[-1]` is the FIRST edit from `""`.

    Consecutive `NAV -> EDIT -> optional TEXT` at the same location are merged into a
    single compact invertible `RevStep` so `RevPointerNet` predicts clean human episodes
    (typically ~30-80 backward steps per essay) with 100.0% exact invertibility.
    """
    ops = list(parse_v2(struct_macro_stream))
    st = EditorState()
    forward_steps: list[RevStep] = []

    i = 0
    n_ops = len(ops)
    while i < n_ops:
        op, arg = ops[i]

        # Skip stray waits if caller passed a stream with waits
        if op in WAIT_NAMES:
            st.apply(op, arg, soft_anchor=soft_anchor)
            i += 1
            continue

        # Handle <PASTE> ... <END>
        if op == "PASTE":
            prev_cur = st.cursor
            st.apply(op, arg, soft_anchor=soft_anchor)
            i += 1
            pasted_parts: list[str] = []
            while i < n_ops and ops[i][0] != "END":
                if ops[i][0] == "TEXT":
                    pasted_parts.append(ops[i][1])
                st.apply(ops[i][0], ops[i][1], soft_anchor=soft_anchor)
                i += 1
            if i < n_ops and ops[i][0] == "END":
                st.apply("END", "", soft_anchor=soft_anchor)
                i += 1
            pasted = "".join(pasted_parts)
            if pasted:
                forward_steps.append(
                    RevStep(
                        action="PASTE_SPAN",
                        start=prev_cur,
                        end=prev_cur + len(pasted),
                        old_text="",
                        del_mode="NONE",
                        nav_kind="NONE",
                        prev_cursor=prev_cur,
                        post_cursor=st.cursor,
                    )
                )
            continue

        # Capture optional leading navigation op before an edit or insert
        prev_cur = st.cursor
        nav_kind = "NONE"
        if op in ("AT", "BEFORE", "JUMP_START", "JUMP_END", "MOVE_+", "MOVE_-"):
            nav_kind = op
            st.apply(op, arg, soft_anchor=soft_anchor)
            i += 1
            # If the next op is ANOTHER nav op or end of stream or PASTE, record NAV_ONLY
            if i >= n_ops or ops[i][0] in ("AT", "BEFORE", "JUMP_START", "JUMP_END", "MOVE_+", "MOVE_-", "PASTE") or ops[i][0] in WAIT_NAMES:
                if st.cursor != prev_cur:
                    forward_steps.append(
                        RevStep(
                            action="NAV_ONLY",
                            start=prev_cur,
                            end=prev_cur,
                            old_text="",
                            del_mode="NONE",
                            nav_kind=nav_kind,
                            prev_cursor=prev_cur,
                            post_cursor=st.cursor,
                        )
                    )
                continue
            op, arg = ops[i]

        # Now handle TEXT or DEL/SEL/FDEL (possibly preceded by nav_kind)
        if op == "TEXT":
            pos = st.cursor
            at_end = pos == len(st.text)
            st.apply(op, arg, soft_anchor=soft_anchor)
            i += 1
            if at_end:
                # Split very long uninterrupted linear drafts into natural ~max_tail_chunk spans
                # so RevPointerNet sees realistic chunk sizes during training.
                if len(arg) <= max_tail_chunk:
                    forward_steps.append(
                        RevStep(
                            action="DRAFT_TAIL",
                            start=pos,
                            end=pos + len(arg),
                            old_text="",
                            del_mode="NONE",
                            nav_kind=nav_kind,
                            prev_cursor=prev_cur,
                            post_cursor=pos + len(arg),
                        )
                    )
                else:
                    offset = 0
                    cur_prev = prev_cur
                    cur_nav = nav_kind
                    while offset < len(arg):
                        cut = min(len(arg), offset + max_tail_chunk)
                        if cut < len(arg):
                            # Prefer cutting right after a word boundary
                            ws = arg.rfind(" ", offset + max_tail_chunk // 2, cut)
                            if ws > offset:
                                cut = ws + 1
                        chunk_len = cut - offset
                        forward_steps.append(
                            RevStep(
                                action="DRAFT_TAIL",
                                start=pos + offset,
                                end=pos + cut,
                                old_text="",
                                del_mode="NONE",
                                nav_kind=cur_nav,
                                prev_cursor=cur_prev,
                                post_cursor=pos + cut,
                            )
                        )
                        cur_prev = pos + cut
                        cur_nav = "NONE"
                        offset = cut
            else:
                forward_steps.append(
                    RevStep(
                        action="MID_INSERT",
                        start=pos,
                        end=pos + len(arg),
                        old_text="",
                        del_mode="NONE",
                        nav_kind=nav_kind,
                        prev_cursor=prev_cur,
                        post_cursor=st.cursor,
                    )
                )
            continue

        if op in ("DEL", "FDEL", "SEL"):
            del_mode = op
            d = int(arg)
            if op == "DEL":
                del_start = st.cursor - d
                old_text = st.text[del_start : st.cursor]
                was_mid = st.cursor < len(st.text)
            else:
                del_start = st.cursor
                old_text = st.text[st.cursor : st.cursor + d]
                was_mid = (st.cursor + d) < len(st.text)
            st.apply(op, arg, soft_anchor=soft_anchor)
            i += 1

            # Merge an immediately following compact replacement TEXT at the exact same spot
            # (keep long insertions as separate DRAFT_TAIL / MID_INSERT steps so pointer spans stay crisp)
            new_text = ""
            if i < n_ops and ops[i][0] == "TEXT":
                cand = ops[i][1]
                if len(cand) <= 64:
                    new_text = cand
                    st.apply("TEXT", cand, soft_anchor=soft_anchor)
                    i += 1

            action: RevActionKind = "MID_EDIT" if was_mid else "END_DELETE"
            forward_steps.append(
                RevStep(
                    action=action,
                    start=del_start,
                    end=del_start + len(new_text),
                    old_text=old_text,
                    del_mode=del_mode,
                    nav_kind=nav_kind,
                    prev_cursor=prev_cur,
                    post_cursor=st.cursor,
                )
            )
            continue

        # Fallback: apply any unhandled op
        st.apply(op, arg, soft_anchor=soft_anchor)
        i += 1

    final_text = st.text
    rev_steps_backward = list(reversed(forward_steps))
    return final_text, rev_steps_backward


def verify_reverse_steps(final_text: str, rev_steps_backward: list[RevStep]) -> list[tuple[str, int]]:
    """Undo all reverse steps from `final_text` to `""`, returning every intermediate `(D_t, c_t)`."""
    doc = final_text
    states: list[tuple[str, int]] = []
    for step in rev_steps_backward:
        states.append((doc, step.post_cursor))
        doc, _ = step.undo(doc)
    if doc != "":
        raise CodecError(f"Reverse steps did not reduce final_text to empty string (remaining len={len(doc)})")
    return states


def compile_reverse_steps(final_text: str, rev_steps_backward: list[RevStep]) -> str:
    """Compile any valid backward `RevStep` sequence into a 100%-exact Codec v2 macro stream.

    By construction:
      1. Undo `rev_steps_backward` from `D_T = final_text` to `D_0 = ""`, recording each
         forward step's exact `new_text = D_t[start:end]` and `old_text`.
      2. Replay forward from `EditorState("")`, emitting guaranteed-valid Codec v2 navigation
         (`AT`, `BEFORE`, `MOVE_±`, `JUMP_START`, `JUMP_END`), edits (`DEL`, `SEL`, `FDEL`),
         and `TEXT` / `PASTE` ops.
      3. Assert `state.text == final_text` (100.000% exact replay by mathematical construction).
    """
    # Phase 1: Walk backward to recover exact new_text slices and verify D_0 == ""
    doc = final_text
    forward_payloads: list[tuple[RevStep, str]] = []
    for step in rev_steps_backward:
        if step.action == "NAV_ONLY":
            new_text = ""
        else:
            if not (0 <= step.start <= step.end <= len(doc)):
                raise CodecError(
                    f"Invalid reverse span [{step.start}:{step.end}] for doc len={len(doc)} ({step.action})"
                )
            new_text = doc[step.start : step.end]
        doc, _ = step.undo(doc)
        forward_payloads.append((step, new_text))

    if doc != "":
        raise CodecError(f"compile_reverse_steps failed: D_0 non-empty ({len(doc)} chars remaining)")

    forward_payloads.reverse()

    # Phase 2: Compile forward into guaranteed-valid Codec v2 ops
    st = EditorState()
    out_ops: list[tuple[str, str]] = []

    def emit(op: str, arg: str = "") -> None:
        st.apply(op, arg, soft_anchor=False)
        out_ops.append((op, arg))

    for step, new_text in forward_payloads:
        if step.action == "NAV_ONLY":
            for nav_op, nav_arg in _choose_nav_ops(st, step.post_cursor, preferred_nav=step.nav_kind):
                emit(nav_op, nav_arg)
            continue

        if step.action == "PASTE_SPAN":
            for nav_op, nav_arg in _choose_nav_ops(st, step.start, preferred_nav=step.nav_kind):
                emit(nav_op, nav_arg)
            if new_text:
                emit("PASTE", "")
                emit("TEXT", new_text)
                emit("END", "")
            continue

        # Determine exact cursor position needed BEFORE applying del_mode / typing new_text
        if step.old_text:
            d = len(step.old_text)
            if step.del_mode == "DEL":
                target_cur = step.start + d
            else:
                target_cur = step.start
            for nav_op, nav_arg in _choose_nav_ops(st, target_cur, preferred_nav=step.nav_kind):
                emit(nav_op, nav_arg)
            del_op = step.del_mode if step.del_mode in ("DEL", "SEL", "FDEL") else "DEL"
            emit(del_op, str(d))
            if new_text:
                emit("TEXT", new_text)
        else:
            for nav_op, nav_arg in _choose_nav_ops(st, step.start, preferred_nav=step.nav_kind):
                emit(nav_op, nav_arg)
            if new_text:
                emit("TEXT", new_text)

    if st.text != final_text:
        raise CodecError(
            f"Internal compiler invariant violated: replayed len={len(st.text)} != final len={len(final_text)}"
        )
    return serialize_v2(out_ops)


@dataclass
class OldTextExample:
    """One real human (local_context, new_span) -> old_text training sample extracted from KLiCKe."""

    left_ctx: str
    new_span: str
    right_ctx: str
    old_text: str
    del_mode: str
    is_mid_doc: bool
    essay_idx: int


def extract_old_text_examples(
    final_text: str,
    rev_steps_backward: list[RevStep],
    *,
    essay_idx: int = 0,
    left_chars: int = 128,
    right_chars: int = 64,
) -> list[OldTextExample]:
    """Extract all real human deleted/replaced text spans from a reverse trace (zero synthetic data)."""
    doc = final_text
    examples: list[OldTextExample] = []
    for step in rev_steps_backward:
        if step.old_text:
            left_ctx = doc[max(0, step.start - left_chars) : step.start]
            new_span = doc[step.start : step.end]
            right_ctx = doc[step.end : min(len(doc), step.end + right_chars)]
            examples.append(
                OldTextExample(
                    left_ctx=left_ctx,
                    new_span=new_span,
                    right_ctx=right_ctx,
                    old_text=step.old_text,
                    del_mode=step.del_mode,
                    is_mid_doc=(step.action == "MID_EDIT"),
                    essay_idx=essay_idx,
                )
            )
        doc, _ = step.undo(doc)
    return examples
