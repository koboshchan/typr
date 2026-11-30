"""Lossless Macro/Micro Hierarchical Decomposition of Codec v2 streams.

Why decompose?
  Human writing operates on two timescales that fight each other inside a flat BPE LM:
    1. Macro Cognitive Plan (word/phrase/discourse level):
       - Drafting order, abandoned phrases (<DEL > 6>, <SEL>), major thinking pauses
         (<W_2s>..<W_60s>), pastes, and non-linear mid-document revisions (<AT>, <BEFORE>,
         <JUMP_START>, <JUMP_END>, <MOVE>).
       - Keeping this level free of mid-word pauses & 1-6 char slips preserves intact English
         BPE tokenization and cuts macro sequence length by ~55-65%!
    2. Micro Motor Execution (character/keystroke level):
       - Within each linear typing segment (between macro events), humans produce character-
         level QWERTY slips, transpositions, delayed local backspaces (<DEL_1>..<DEL_6>),
         and sub-word/inter-word micro-hesitations (<W_500>, <W_1s>).
       - Modeled at true character resolution by our custom MotorNet pointer-generator!

Exact Lossless Property:
  Every linear micro-segment only performs local backspaces within its own buffer span, so
  replacing each micro-segment with `clean_text = decode_v2(micro_seg, trim=False)` yields
  the exact same document state for every macro event, and re-expanding every macro TEXT
  segment via its micro-segment recovers the bit-for-bit original Codec v2 stream.
"""

from __future__ import annotations

from dataclasses import dataclass

from typr.codec import (
    CodecError,
    EditorState,
    decode_v2,
    parse_v2,
    serialize_v2,
)

MICRO_WAITS = frozenset({"W_50", "W_100", "W_250", "W_500", "W_1s"})
MICRO_MAX_DEL = 6


@dataclass
class MicroSegment:
    """One paired character-level motor example extracted from a real human log."""

    clean_text: str        # Net text emitted into the document by this linear typing burst
    micro_stream: str      # Exact Codec v2 micro events (TEXT + W_500/W_1s + DEL_1..6)
    prev_context: str      # Up to 64 chars immediately preceding cursor before this segment
    next_context: str      # Up to 32 chars immediately following cursor (non-empty if mid-doc insert)
    at_doc_end: bool       # Whether typing happens at end of buffer vs. mid-document


@dataclass
class HierarchicalProcess:
    """Lossless two-level representation of a human writing process."""

    macro_stream: str                 # Clean Codec v2 macro plan (intact BPE text + macro controls)
    micro_segments: list[MicroSegment]  # Ordered 1-to-1 with every non-paste TEXT op in macro_stream


def decompose_v2(v2_stream: str, *, soft_anchor: bool = False) -> HierarchicalProcess:
    """Losslessly factor a Codec v2 stream into (macro_stream, micro_segments).

    Guarantees:
      - `decode_v2(macro_stream, trim=False) == decode_v2(v2_stream, trim=False)`
      - `recompose_v2(macro_stream, [s.micro_stream for s in micro_segments]) == v2_stream`
    """
    ops = list(parse_v2(v2_stream))

    macro_ops: list[tuple[str, str]] = []
    micro_segments: list[MicroSegment] = []

    # Live document state up to the start of the current open micro-segment
    doc_state = EditorState()

    # Accumulator for current linear micro-segment
    seg_ops: list[tuple[str, str]] = []
    seg_buf: str = ""  # Local text accumulated within current segment (cursor always at end)

    def flush_segment() -> None:
        nonlocal seg_ops, seg_buf
        if not seg_ops:
            return
        # Trim leading/trailing micro-waits that have no text in the segment at all
        if not seg_buf:
            # Segment had only pauses or typed-then-completely-deleted text (a discarded false start!).
            # Keep completely discarded bursts in the macro stream and record each TEXT chunk 1-to-1.
            for op, arg in seg_ops:
                if op == "TEXT":
                    micro_segments.append(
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

        # Strip leading micro-waits before the first typed character to the macro boundary
        lead_idx = 0
        while lead_idx < len(seg_ops) and seg_ops[lead_idx][0] in MICRO_WAITS:
            op, arg = seg_ops[lead_idx]
            doc_state.apply(op, arg, soft_anchor=soft_anchor)
            macro_ops.append((op, arg))
            lead_idx += 1

        # Strip trailing micro-waits after the last char/edit to the macro boundary
        trail_idx = len(seg_ops)
        while trail_idx > lead_idx and seg_ops[trail_idx - 1][0] in MICRO_WAITS:
            trail_idx -= 1

        core_ops = seg_ops[lead_idx:trail_idx]
        trailing_waits = seg_ops[trail_idx:]

        prev_ctx = doc_state.text[max(0, doc_state.cursor - 64) : doc_state.cursor]
        next_ctx = doc_state.text[doc_state.cursor : doc_state.cursor + 32]
        at_end = doc_state.cursor == len(doc_state.text)

        micro_str = serialize_v2(core_ops)
        # Apply net clean_text to doc_state
        doc_state.apply("TEXT", seg_buf, soft_anchor=soft_anchor)
        macro_ops.append(("TEXT", seg_buf))
        micro_segments.append(
            MicroSegment(
                clean_text=seg_buf,
                micro_stream=micro_str,
                prev_context=prev_ctx,
                next_context=next_ctx,
                at_doc_end=at_end,
            )
        )

        for op, arg in trailing_waits:
            doc_state.apply(op, arg, soft_anchor=soft_anchor)
            macro_ops.append((op, arg))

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
            # Never run keystroke motor noise inside pasted text!
            doc_state.apply(op, arg, soft_anchor=soft_anchor)
            macro_ops.append((op, arg))
        elif op == "TEXT":
            seg_ops.append((op, arg))
            seg_buf += arg
        elif op in MICRO_WAITS and seg_ops:
            # Micro-wait inside an active typing segment stays inside the motor segment
            seg_ops.append((op, arg))
        elif op == "DEL" and int(arg) <= MICRO_MAX_DEL and int(arg) <= len(seg_buf):
            # Local typo fix strictly inside this linear burst!
            d = int(arg)
            seg_ops.append((op, arg))
            seg_buf = seg_buf[:-d]
        else:
            # Macro boundary: big wait (>=2s), jump, move, big delete (>6), underflowing delete, FDEL, SEL
            flush_segment()
            doc_state.apply(op, arg, soft_anchor=soft_anchor)
            macro_ops.append((op, arg))

    flush_segment()
    macro_stream = serialize_v2(macro_ops)
    return HierarchicalProcess(macro_stream=macro_stream, micro_segments=micro_segments)


def recompose_v2(macro_stream: str, micro_streams: list[str]) -> str:
    """Substitute each non-paste TEXT op in `macro_stream` with its expanded `micro_stream`."""
    out_parts: list[str] = []
    in_paste = False
    seg_idx = 0
    for op, arg in parse_v2(macro_stream):
        if op == "PASTE":
            in_paste = True
            out_parts.append("<PASTE>")
        elif op == "END":
            in_paste = False
            out_parts.append("<END>")
        elif op == "TEXT" and not in_paste:
            if seg_idx >= len(micro_streams):
                raise CodecError(f"Not enough micro_streams: expected > {seg_idx}")
            out_parts.append(micro_streams[seg_idx])
            seg_idx += 1
        else:
            out_parts.append(serialize_v2([(op, arg)]))
    if seg_idx != len(micro_streams):
        raise CodecError(f"Unused micro_streams: consumed {seg_idx} of {len(micro_streams)}")
    return "".join(out_parts)


def verify_decomposition(v2_stream: str) -> HierarchicalProcess:
    """Decompose and assert bit-for-bit exact lossless recomposition."""
    hp = decompose_v2(v2_stream)
    rebuilt = recompose_v2(hp.macro_stream, [s.micro_stream for s in hp.micro_segments])
    if rebuilt != v2_stream:
        raise AssertionError("Hierarchical recomposition did not match original v2 stream bit-for-bit!")
    if decode_v2(hp.macro_stream, trim=False) != decode_v2(v2_stream, trim=False):
        raise AssertionError("Macro stream decoded text differed from original v2 stream!")
    return hp
