"""Inference, Editor-Physics Constrained Decoding, Hierarchical Generation, and Best-of-N Reranking.

Supports:
  1. Pure neural generation from any Stage-1 SFT or Stage-2 GRPO checkpoint,
  2. Hierarchical TyprNet generation (MacroPointerLM + char-level MotorNet + WriterPersonaVAE),
  3. Optional live EditorState logits processor (--constrain) that masks ONLY physically
     impossible editor transitions (e.g. backspacing at cursor 0) with zero hand-written rules,
  4. Optional Best-of-N sampling ranked by (exact_replay, HumanDiscriminator score).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import difflib
import json
from pathlib import Path
import random
from typing import Any

import torch
from transformers import LogitsProcessor, LogitsProcessorList

from typr.codec import (
    ANCHOR_MAX_LEN,
    CodecError,
    EditorState,
    NUMERIC_PAYLOAD_TAGS,
    SMALL_MOVE_MAX,
    SPECIAL_TOKENS,
    TOK_ARG_END,
    TOK_EOS_EVENTS,
    WAIT_MS,
    WAIT_NAMES,
    _find_unique_anchor,
    decode_v2,
    escape_text,
    parse_v2,
    serialize_v2,
    serialize_v2_op,
    v2_to_v1,
)
from typr.data import format_prefix
from typr.discriminator import HumanDiscriminator, load_discriminator
from typr.hierarchy import recompose_v2
from typr.model import load_trained_model, select_device, select_dtype
from typr.motor_net import load_motor_net
from typr.persona import load_persona_vae
from typr.pointer_macro import MacroPointerLM
from typr.rewards import RewardBreakdown, score_rollout


def load_maybe_macro_model(
    checkpoint_dir: Path,
    *,
    device: torch.device,
    dtype: torch.dtype,
    quant: str = "none",
) -> tuple[torch.nn.Module, Any, dict[str, Any]]:
    """Load either a standard SFT/GRPO model or a MacroPointerLM checkpoint transparently."""
    backbone, tokenizer, meta = load_trained_model(
        checkpoint_dir, device=device, dtype=dtype, quant=quant
    )
    ptr_path = checkpoint_dir / "pointer_heads.pt"
    if ptr_path.is_file():
        ckpt = torch.load(ptr_path, map_location=device, weights_only=True)
        macro = MacroPointerLM(backbone, **ckpt["config"]).to(device)
        macro.persona_proj.load_state_dict(ckpt["persona_proj"])
        macro.ptr_q.load_state_dict(ckpt["ptr_q"])
        macro.ptr_k.load_state_dict(ckpt["ptr_k"])
        macro.copy_gate.load_state_dict(ckpt["copy_gate"])
        macro.eval()
        return macro, tokenizer, meta
    return backbone, tokenizer, meta


def _is_valid_escaped_chunk(s: str) -> bool:
    """True iff `s` is non-empty, contains no replacement char, and has only valid Codec v2 escapes."""
    if not s or "\ufffd" in s:
        return False
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "\\":
            if i + 1 >= n or s[i + 1] not in ("\\", "<"):
                return False
            i += 2
        elif ch == "<":
            return False
        else:
            i += 1
    return True


def _unescape_payload_body(raw_body: str) -> str | None:
    """Unescape a partial anchor payload body; return None if syntax is invalid."""
    out: list[str] = []
    i = 0
    n = len(raw_body)
    while i < n:
        ch = raw_body[i]
        if ch == "\\":
            if i + 1 >= n or raw_body[i + 1] not in ("\\", "<"):
                return None
            out.append(raw_body[i + 1])
            i += 2
        elif ch == "<":
            return None
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _has_illegal_v2_text_chars(s: str) -> bool:
    """True iff emitting `s` as normal TEXT violates Codec v2 syntax (unescaped '<' or invalid '\\' escape)."""
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "\\":
            if i + 1 >= n:
                # Only a standalone single backslash token '\\' is allowed to start an escape sequence
                return s != "\\"
            if s[i + 1] not in ("\\", "<"):
                return True
            i += 2
        elif ch == "<":
            return True
        else:
            i += 1
    return False


@dataclass
class _VocabIndex:
    """Cached tokenizer lookup tables enabling sub-millisecond exact payload constraining."""

    special_to_id: dict[str, int]
    arg_end_id: int | None
    text_to_ids: dict[str, list[int]]
    max_tok_len: int
    digit_tokens: list[tuple[str, int]]
    illegal_text_ids: list[int]
    escape_cont_ids: list[int]  # tokens starting with '\' or '<' to complete a dangling '\'


_VOCAB_INDEX_CACHE: dict[tuple[int, int], _VocabIndex] = {}


def _get_vocab_index(tokenizer: Any) -> _VocabIndex:
    vocab_size = len(tokenizer)
    key = (id(tokenizer), vocab_size)
    cached = _VOCAB_INDEX_CACHE.get(key)
    if cached is not None:
        return cached

    special_to_id = {t: tokenizer.convert_tokens_to_ids(t) for t in SPECIAL_TOKENS}
    special_ids = {tid for tid in special_to_id.values() if tid is not None}
    special_ids.update(getattr(tokenizer, "all_special_ids", []) or [])
    arg_end_id = special_to_id.get(TOK_ARG_END)

    all_strs = tokenizer.batch_decode([[i] for i in range(vocab_size)], skip_special_tokens=False)
    text_to_ids: dict[str, list[int]] = {}
    digit_tokens: list[tuple[str, int]] = []
    illegal_text_ids: list[int] = []
    escape_cont_ids: list[int] = []
    max_tok_len = 0

    for tid, s in enumerate(all_strs):
        if tid in special_ids or not s:
            continue
        if _has_illegal_v2_text_chars(s):
            illegal_text_ids.append(tid)
        if s[0] in ("\\", "<") and (len(s) == 1 or _is_valid_escaped_chunk(s[1:])):
            escape_cont_ids.append(tid)
        if s.isascii() and s.isdigit():
            digit_tokens.append((s, tid))
        if len(s) <= ANCHOR_MAX_LEN and _is_valid_escaped_chunk(s):
            text_to_ids.setdefault(s, []).append(tid)
            if len(s) > max_tok_len:
                max_tok_len = len(s)

    idx = _VocabIndex(
        special_to_id=special_to_id,
        arg_end_id=arg_end_id,
        text_to_ids=text_to_ids,
        max_tok_len=max_tok_len,
        digit_tokens=digit_tokens,
        illegal_text_ids=illegal_text_ids,
        escape_cont_ids=escape_cont_ids,
    )
    _VOCAB_INDEX_CACHE[key] = idx
    return idx


def _parse_open_payload(pending: str) -> tuple[str, str] | None:
    """If `pending` is an open payload tag (`<AT>foo`, `<DEL>1`), return `(tag, raw_body)`."""
    for tag in ("AT", "BEFORE", "DEL", "FDEL", "SEL", "MOVE_+", "MOVE_-"):
        prefix = f"<{tag}>"
        if pending.startswith(prefix):
            return tag, pending[len(prefix) :]
    return None


@dataclass
class _RowState:
    last_seen_len: int
    editor: EditorState = field(default_factory=EditorState)
    pending: str = ""
    pending_ids: list[int] = field(default_factory=list)
    consecutive_noops: int = 0
    anchor_first_cache_key: tuple[int, int] | None = None
    anchor_first_cache_ids: list[int] = field(default_factory=list)


class EditorPhysicsLogitsProcessor(LogitsProcessor):
    """O(1)-amortized incremental state-machine mask forbidding impossible editor actions.

    Contains ZERO handcrafted typing/timing heuristics — the neural network freely decides
    every pause, typo, rewrite, and jump; this processor only enforces editor physics:
      - Never emit `<DEL_k>` / `<MOVE_-1>` past cursor 0 or `<FDEL>`/`<SEL>` past buffer end,
      - Inside `<AT>`/`<BEFORE>`, only allow tokens extending a real substring of `state.text`
        (and `</>` once non-empty), guaranteeing 0% hallucinated anchors,
      - Inside `<DEL>`/`<FDEL>`/`<SEL>`/`<MOVE_+>`/`<MOVE_->`, only allow in-range positive digits + `</>`.
    """

    def __init__(self, tokenizer: Any, prompt_len: int) -> None:
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.vocab = _get_vocab_index(tokenizer)
        self.special_to_id = self.vocab.special_to_id
        self.eos_id = self.special_to_id.get(TOK_EOS_EVENTS)
        self._row_state: dict[int, _RowState] = {}
        self._lt_tensor_cache: dict[torch.device, torch.Tensor] = {}

    def _get_illegal_text_tensor(self, device: torch.device, vocab_limit: int) -> torch.Tensor | None:
        if not self.vocab.illegal_text_ids:
            return None
        t = self._lt_tensor_cache.get(device)
        if t is None:
            ids = [tid for tid in self.vocab.illegal_text_ids if tid < vocab_limit]
            t = torch.tensor(ids, dtype=torch.long, device=device)
            self._lt_tensor_cache[device] = t
        return t

    def _step_row(self, row_idx: int, input_ids_row: torch.Tensor) -> _RowState:
        cur_len = int(input_ids_row.size(0))
        if cur_len <= self.prompt_len:
            rs = _RowState(last_seen_len=cur_len)
            self._row_state[row_idx] = rs
            return rs

        rs = self._row_state.get(row_idx)
        if rs is None or cur_len < rs.last_seen_len:
            rs = _RowState(last_seen_len=self.prompt_len)

        new_ids = input_ids_row[rs.last_seen_len : cur_len].tolist()
        for tid in new_ids:
            if self.eos_id is not None and tid == self.eos_id:
                continue
            rs.pending_ids.append(tid)
            rs.pending = self.tokenizer.decode(rs.pending_ids, skip_special_tokens=False)
            if "\ufffd" in rs.pending:
                continue
            # Try parsing complete ops from `pending`; if incomplete payload (e.g. mid <AT>...), keep pending
            try:
                ops = list(parse_v2(rs.pending))
                for op, arg in ops:
                    rs.editor.apply(op, arg, soft_anchor=True)
                    if op in WAIT_NAMES or op in ("AT", "BEFORE", "JUMP_START", "JUMP_END", "MOVE_+", "MOVE_-"):
                        rs.consecutive_noops += 1
                    else:
                        rs.consecutive_noops = 0
                rs.pending_ids.clear()
                rs.pending = ""
            except CodecError:
                pass

        rs.last_seen_len = cur_len
        self._row_state[row_idx] = rs
        return rs

    def _allowed_anchor_ids(self, rs: _RowState, raw_body: str) -> list[int] | None:
        prefix = _unescape_payload_body(raw_body)
        if prefix is None:
            return None
        doc = rs.editor.text
        v = self.vocab
        allowed: set[int] = set()

        if not prefix:
            cache_key = (len(doc), hash(doc))
            if rs.anchor_first_cache_key == cache_key:
                return rs.anchor_first_cache_ids
            # Map each unescaped char boundary into the escaped document string
            esc_parts: list[str] = []
            starts: list[int] = []
            pos = 0
            for ch in doc:
                starts.append(pos)
                e = escape_text(ch)
                esc_parts.append(e)
                pos += len(e)
            escaped = "".join(esc_parts)
            esc_len = len(escaped)
            max_l = v.max_tok_len
            t2i = v.text_to_ids
            for s in starts:
                lim = min(esc_len - s, max_l)
                for k in range(1, lim + 1):
                    ids = t2i.get(escaped[s : s + k])
                    if ids:
                        allowed.update(ids)
            res = list(allowed)
            rs.anchor_first_cache_key = cache_key
            rs.anchor_first_cache_ids = res
            return res

        idx = doc.find(prefix)
        if idx < 0:
            return [v.arg_end_id] if v.arg_end_id is not None else None
        if v.arg_end_id is not None:
            allowed.add(v.arg_end_id)

        if len(prefix) < ANCHOR_MAX_LEN:
            rem_chars = ANCHOR_MAX_LEN - len(prefix)
            max_l = v.max_tok_len
            t2i = v.text_to_ids
            plen = len(prefix)
            while idx >= 0:
                end = idx + plen
                rem_esc = escape_text(doc[end : end + rem_chars])
                lim = min(len(rem_esc), max_l)
                for k in range(1, lim + 1):
                    ids = t2i.get(rem_esc[:k])
                    if ids:
                        allowed.update(ids)
                idx = doc.find(prefix, idx + 1)

        return list(allowed)

    def _allowed_numeric_ids(self, editor: EditorState, tag: str, raw_body: str) -> list[int] | None:
        if raw_body and not (raw_body.isascii() and raw_body.isdigit()):
            return None
        max_val = editor.cursor if tag in ("DEL", "MOVE_-") else (len(editor.text) - editor.cursor)
        if max_val <= 0:
            return None

        v = self.vocab
        allowed: list[int] = []
        if raw_body and 1 <= int(raw_body) <= max_val and v.arg_end_id is not None:
            allowed.append(v.arg_end_id)

        for d_str, tid in v.digit_tokens:
            if not raw_body and d_str.startswith("0"):
                continue
            cand = raw_body + d_str
            if len(cand) <= 6 and 1 <= int(cand) <= max_val:
                allowed.append(tid)
        return allowed

    @staticmethod
    def _restrict_row_to_ids(scores: torch.FloatTensor, row_idx: int, allowed_ids: list[int]) -> None:
        vocab_limit = scores.size(-1)
        valid = [tid for tid in allowed_ids if tid < vocab_limit]
        if not valid:
            return
        idx_t = torch.tensor(valid, dtype=torch.long, device=scores.device)
        keep_vals = scores[row_idx, idx_t].clone()
        scores[row_idx].fill_(float("-inf"))
        scores[row_idx, idx_t] = keep_vals

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        vocab_limit = scores.size(-1)
        for row_idx in range(input_ids.size(0)):
            rs = self._step_row(row_idx, input_ids[row_idx])
            if rs.pending:
                open_pl = _parse_open_payload(rs.pending)
                if open_pl is not None:
                    tag, raw_body = open_pl
                    if tag in ("AT", "BEFORE"):
                        allowed = self._allowed_anchor_ids(rs, raw_body)
                    elif tag in NUMERIC_PAYLOAD_TAGS:
                        allowed = self._allowed_numeric_ids(rs.editor, tag, raw_body)
                    else:
                        allowed = None
                    if allowed:
                        self._restrict_row_to_ids(scores, row_idx, allowed)
                elif rs.pending.endswith("\\") and self.vocab.escape_cont_ids:
                    self._restrict_row_to_ids(scores, row_idx, self.vocab.escape_cont_ids)
                continue

            for tok in rs.editor.illegal_special_tokens():
                tid = self.special_to_id.get(tok)
                if tid is not None and tid < vocab_limit:
                    scores[row_idx, tid] = float("-inf")
            bad_t = self._get_illegal_text_tensor(scores.device, vocab_limit)
            if bad_t is not None and bad_t.numel() > 0:
                scores[row_idx, bad_t] = float("-inf")
        return scores


def _dedup_adjacent_waits(v2_stream: str) -> str:
    """Collapse consecutive `<W_*>` pause tokens into the single longer wait to avoid double-pausing."""
    try:
        ops = list(parse_v2(v2_stream))
    except CodecError:
        return v2_stream
    out: list[tuple[str, str]] = []
    for op, arg in ops:
        if op in WAIT_NAMES and out and out[-1][0] in WAIT_NAMES:
            if WAIT_MS[op] > WAIT_MS[out[-1][0]]:
                out[-1] = (op, arg)
        else:
            out.append((op, arg))
    return serialize_v2(out)


def _expand_span_to_words(
    raw_text: str,
    canonical: str,
    i1: int,
    i2: int,
    j1: int,
    j2: int,
) -> tuple[int, int, int, int]:
    """Expand a diff span to enclosing word boundaries when both sides share leading/trailing letters."""
    while i1 > 0 and j1 > 0 and raw_text[i1 - 1].isalpha() and canonical[j1 - 1].isalpha() and raw_text[i1 - 1] == canonical[j1 - 1]:
        i1 -= 1
        j1 -= 1
    while (
        i2 < len(raw_text)
        and j2 < len(canonical)
        and raw_text[i2].isalpha()
        and canonical[j2].isalpha()
        and raw_text[i2] == canonical[j2]
    ):
        i2 += 1
        j2 += 1
    return i1, i2, j1, j2


def _is_plausible_word_false_start(raw_text: str, canonical: str, i1: int, i2: int, j1: int, j2: int) -> bool:
    """True iff `raw_text[i1:i2]` is a distinct whole-word draft swap (not a BPE typo of `canonical[j1:j2]`)."""
    sub = raw_text[i1:i2]
    tgt = canonical[j1:j2]
    stripped = sub.strip()
    if len(stripped) < 2 or len(stripped) > 28:
        return False
    # Must sit cleanly on word boundaries
    if i1 > 0 and raw_text[i1 - 1].isalpha() and sub[0].isalpha():
        return False
    if i2 < len(raw_text) and raw_text[i2].isalpha() and sub[-1].isalpha():
        return False
    # Reject BPE typos/corruptions of the same target word (e.g. 'cupoed' vs 'cupped', 'corrente' vs 'corridor')
    if tgt.strip():
        sim = difflib.SequenceMatcher(None, stripped.lower(), tgt.strip().lower(), autojunk=False).ratio()
        if sim >= 0.48:
            return False
    # Reject digits, weird punctuation stacks, or non-word consonant gibberish
    if not all(ch.isalpha() or ch in " ',;-" for ch in stripped):
        return False
    if "--" in stripped or ",," in stripped or "  " in stripped:
        return False
    vowels = set("aeiouyAEIOUY")
    for w in stripped.replace("-", " ").split():
        clean_w = w.strip("',;")
        if len(clean_w) >= 3 and not any(ch in vowels for ch in clean_w):
            return False
    return True


def _clamp_over_deletes(ops: list[tuple[str, str]], canonical: str) -> list[tuple[str, str]]:
    """Prevent end-of-document false-start `<DEL>` chains from chewing into an already-exact previous sentence."""
    state = EditorState()
    out: list[tuple[str, str]] = []
    last_non_wait_op = ""
    for op, arg in ops:
        if op == "DEL" and not state.in_paste and state.cursor == len(state.text):
            d = int(arg)
            good = 0
            lim = min(len(state.text), len(canonical))
            while good < lim and state.text[good] == canonical[good]:
                good += 1
            # Never let a false-start backspace chain chew back across a completed exact sentence boundary
            floor = good
            if good > 0:
                # Allow deleting back to the start of the current sentence (after '. ', '? ', '! ', '\n')
                sent_floor = 0
                for sep in (". ", "? ", "! ", "\n"):
                    pos = state.text.rfind(sep, 0, good)
                    if pos >= 0:
                        sent_floor = max(sent_floor, pos + len(sep))
                floor = sent_floor if sent_floor > 0 else good
            if (state.cursor > good and state.cursor - d < floor) or (
                state.cursor <= good and last_non_wait_op == "DEL" and state.cursor - d < floor
            ):
                d = max(0, state.cursor - floor)
                if d == 0:
                    continue
                arg = str(d)
        try:
            state.apply(op, arg, soft_anchor=True)
        except CodecError:
            break
        out.append((op, arg))
        if op not in WAIT_NAMES:
            last_non_wait_op = op
    return out


def _prune_botched_mid_doc_edits(ops: list[tuple[str, str]], canonical: str) -> list[tuple[str, str]]:
    """Drop mid-doc `<AT>`/`<BEFORE>`/`<JUMP_START>` surgery blocks that wander or degrade similarity.

    BPE models occasionally miscount `<MOVE_±>`/`<DEL>` offsets during mid-document edits, turning clean
    draft phrases (e.g. `head east or west, I`) into mangled fragments (`head st oror  wn`). Pruning any
    mid-doc block whose resulting text is no closer to `canonical` leaves the clean draft intact so the
    real revision happens cleanly in one step.
    """
    NAV_OPENERS = ("AT", "BEFORE", "JUMP_START")

    # Partition ops into segments starting at each mid-doc jump or JUMP_END
    segments: list[tuple[bool, list[tuple[str, str]]]] = []  # (is_mid_doc_block, block_ops)
    cur_is_mid = False
    cur_ops: list[tuple[str, str]] = []
    for op, arg in ops:
        if op in NAV_OPENERS:
            if cur_ops:
                segments.append((cur_is_mid, cur_ops))
            cur_is_mid = True
            cur_ops = [(op, arg)]
        elif op == "JUMP_END" and cur_is_mid:
            if cur_ops:
                segments.append((True, cur_ops))
            cur_is_mid = False
            cur_ops = [(op, arg)]
        else:
            cur_ops.append((op, arg))
    if cur_ops:
        segments.append((cur_is_mid, cur_ops))

    state = EditorState()
    kept: list[tuple[str, str]] = []
    for is_mid, seg_ops in segments:
        if not is_mid:
            # Normal drafting segment (may start with JUMP_END)
            for op, arg in seg_ops:
                if op == "JUMP_END" and state.cursor == len(state.text):
                    continue
                try:
                    state.apply(op, arg, soft_anchor=True)
                    kept.append((op, arg))
                except CodecError:
                    break
            continue

        # Speculatively apply mid-doc block to a cloned EditorState
        text_before = state.text
        probe = EditorState()
        if text_before:
            probe.apply("TEXT", text_before)
        probe.cursor = state.cursor
        probe.in_paste = state.in_paste

        valid_seg: list[tuple[str, str]] = []
        failed = False
        for op, arg in seg_ops:
            try:
                probe.apply(op, arg, soft_anchor=True)
                valid_seg.append((op, arg))
            except CodecError:
                failed = True
                break
        if failed or probe.text == text_before:
            # Pure wandering no-op or invalid mid-doc edit -> drop!
            continue
        sim_before = difflib.SequenceMatcher(None, text_before, canonical, autojunk=False).ratio()
        sim_after = difflib.SequenceMatcher(None, probe.text, canonical, autojunk=False).ratio()
        if sim_after > sim_before + 1e-6:
            # Genuine improvement -> commit this mid-doc block
            for op, arg in valid_seg:
                state.apply(op, arg, soft_anchor=True)
                kept.append((op, arg))
        # Otherwise drop the botched edit block cleanly!

    return kept


def reconcile_macro_inline(
    macro_stream: str,
    target_text: str,
    *,
    max_deferred_revisions: int = 2,
    seed: int = 2026,
) -> str:
    """Cleanly reconcile a raw `MacroPointerLM` stream *before* `MotorNet` expansion.

    Prevents mangled mid-doc vandalism and robotic top-to-bottom proofreading sweeps:
      1. Clamps false-start `<DEL>` chains that overshoot into an already-exact previous sentence.
      2. Prunes botched mid-doc `<AT>`/`<BEFORE>` surgery blocks that degrade text similarity.
      3. Repairs mangled mid-word BPE garbles (`cupoed`, `corrente`) inline before `MotorNet` runs.
      4. Converts extra whole-word swaps (`hands` -> `palms`) into live in-the-moment false-starts,
         leaving up to `max_deferred_revisions` clean whole-word tweaks for natural `<AT>` revisions.
    """
    canonical = target_text.rstrip()
    try:
        ops = list(parse_v2(macro_stream))
    except CodecError:
        return macro_stream

    ops = _clamp_over_deletes(ops, canonical)
    ops = _prune_botched_mid_doc_edits(ops, canonical)

    # Replay once, tracking the op index and character offset inside that op for every final character
    state = EditorState()
    char_meta: list[tuple[int, int]] = []  # parallel to state.text: (op_idx, offset_in_op_arg)
    op_anchor_texts: list[str] = []
    valid_ops: list[tuple[str, str]] = []
    try:
        for idx, (op, arg) in enumerate(ops):
            prev_cur = state.cursor
            state.apply(op, arg, soft_anchor=True)
            valid_ops.append((op, arg))
            if op in ("AT", "BEFORE"):
                op_anchor_texts.append(arg)
            if op == "TEXT":
                ins = [(idx, k) for k in range(len(arg))]
                char_meta[prev_cur:prev_cur] = ins
            elif op == "DEL":
                d = int(arg)
                del char_meta[prev_cur - d : prev_cur]
            elif op in ("FDEL", "SEL"):
                d = int(arg)
                del char_meta[prev_cur : prev_cur + d]
    except CodecError:
        pass

    raw_text = state.text
    if raw_text.rstrip() == canonical:
        return serialize_v2(valid_ops)

    # Find diff spans between raw_text and canonical
    sm = difflib.SequenceMatcher(None, raw_text, canonical, autojunk=False)
    merged: list[tuple[int, int, int, int]] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        if merged and (i1 - merged[-1][1]) <= 4 and (j1 - merged[-1][3]) <= 4:
            p_i1, _, p_j1, _ = merged[-1]
            merged[-1] = (p_i1, i2, p_j1, j2)
        else:
            merged.append((i1, i2, j1, j2))

    # Expand spans to enclosing word boundaries (and re-merge any newly overlapping spans)
    expanded: list[tuple[int, int, int, int]] = []
    for i1, i2, j1, j2 in merged:
        ei1, ei2, ej1, ej2 = _expand_span_to_words(raw_text, canonical, i1, i2, j1, j2)
        if expanded and ei1 <= expanded[-1][1] and ej1 <= expanded[-1][3]:
            p_i1, _, p_j1, _ = expanded[-1]
            expanded[-1] = (p_i1, max(expanded[-1][1], ei2), p_j1, max(expanded[-1][3], ej2))
        else:
            expanded.append((ei1, ei2, ej1, ej2))
    merged = expanded

    # Avoid mutating text inside an op that is referenced by an <AT>/<BEFORE> anchor in the macro stream
    anchor_blob = "\n".join(op_anchor_texts)
    rng = random.Random(seed + len(canonical))

    # Decide which whole-word plausible diffs to leave for genuine mid-doc proofreading (at most max_deferred_revisions)
    plausible_idxs = [
        k for k, (i1, i2, j1, j2) in enumerate(merged) if _is_plausible_word_false_start(raw_text, canonical, i1, i2, j1, j2)
    ]
    deferred_set: set[int] = set()
    if plausible_idxs and max_deferred_revisions > 0:
        n_keep = min(max_deferred_revisions, len(plausible_idxs))
        deferred_set = set(rng.sample(plausible_idxs, n_keep))

    # Group inline patches by single TEXT op_idx (only patch spans wholly contained inside one TEXT op)
    # Each patch on op_idx: (local_start, local_end, new_sub, mode) where mode in ('silent', 'false_start')
    patches_by_op: dict[int, list[tuple[int, int, str, str]]] = {}
    for k, (i1, i2, j1, j2) in enumerate(merged):
        if k in deferred_set:
            continue
        new_sub = canonical[j1:j2]
        old_sub = raw_text[i1:i2]
        if old_sub and old_sub in anchor_blob:
            continue

        if i2 > i1:
            metas = char_meta[i1:i2]
            op_ids = {m[0] for m in metas}
            if len(op_ids) != 1:
                continue
            target_op_idx = metas[0][0]
            if valid_ops[target_op_idx][0] != "TEXT":
                continue
            # Ensure characters in this span are contiguous in the source TEXT op
            offsets = [m[1] for m in metas]
            if offsets != list(range(offsets[0], offsets[0] + len(offsets))):
                continue
            loc_s, loc_e = offsets[0], offsets[-1] + 1
            op_text = valid_ops[target_op_idx][1]
            if any(anc and anc in op_text[max(0, loc_s - 12) : min(len(op_text), loc_e + 12)] for anc in op_anchor_texts):
                continue
            mode = "false_start" if k in plausible_idxs else "silent"
            patches_by_op.setdefault(target_op_idx, []).append((loc_s, loc_e, new_sub, mode))
        else:
            # Pure missing insertion right after i1-1 (if inside a single TEXT op)
            if i1 == 0 or i1 > len(char_meta):
                continue
            target_op_idx, prev_off = char_meta[i1 - 1]
            if valid_ops[target_op_idx][0] != "TEXT":
                continue
            op_text = valid_ops[target_op_idx][1]
            loc = prev_off + 1
            if any(anc and anc in op_text[max(0, loc - 12) : min(len(op_text), loc + 12)] for anc in op_anchor_texts):
                continue
            patches_by_op.setdefault(target_op_idx, []).append((loc, loc, new_sub, "silent"))

    if not patches_by_op:
        return serialize_v2(valid_ops)

    # Rebuild op list with inline patches applied cleanly
    rebuilt: list[tuple[str, str]] = []
    for idx, (op, arg) in enumerate(valid_ops):
        if idx not in patches_by_op:
            rebuilt.append((op, arg))
            continue
        op_patches = sorted(patches_by_op[idx], key=lambda x: (x[0], x[1]))
        # Guard against overlapping patches
        clean_patches: list[tuple[int, int, str, str]] = []
        last_e = -1
        for loc_s, loc_e, new_sub, mode in op_patches:
            if loc_s >= last_e:
                clean_patches.append((loc_s, loc_e, new_sub, mode))
                last_e = loc_e
        cur = 0
        seg_parts: list[tuple[str, str]] = []
        for loc_s, loc_e, new_sub, mode in clean_patches:
            if loc_s > cur:
                seg_parts.append(("TEXT", arg[cur:loc_s]))
            old_chunk = arg[loc_s:loc_e]
            if mode == "false_start" and old_chunk:
                # Type the plausible draft word, pause briefly, backspace it right away, type intended word
                seg_parts.append(("TEXT", old_chunk))
                seg_parts.append((rng.choice(["W_500", "W_1s"]), ""))
                seg_parts.append(("DEL", str(len(old_chunk))))
                if new_sub:
                    seg_parts.append(("TEXT", new_sub))
            else:
                if new_sub:
                    seg_parts.append(("TEXT", new_sub))
            cur = loc_e
        if cur < len(arg):
            seg_parts.append(("TEXT", arg[cur:]))
        # Coalesce adjacent TEXT ops inside seg_parts
        for sop, sarg in seg_parts:
            if sop == "TEXT" and rebuilt and rebuilt[-1][0] == "TEXT":
                rebuilt[-1] = ("TEXT", rebuilt[-1][1] + sarg)
            elif sop != "TEXT" or sarg:
                rebuilt.append((sop, sarg))

    candidate = serialize_v2(rebuilt)
    # Verify candidate replays cleanly without raising CodecError
    try:
        chk = EditorState()
        for op, arg in parse_v2(candidate):
            chk.apply(op, arg, soft_anchor=True)
        return candidate
    except CodecError:
        return serialize_v2(valid_ops)


def proofread_to_exact(
    v2_stream: str,
    target_text: str,
    *,
    motor_net: Any | None = None,
    persona_z: torch.Tensor | None = None,
    motor_temperature: float = 1.0,
    motor_top_p: float = 1.0,
    seed: int = 2026,
) -> str:
    """Append a human-style final proofreading pass so replaying `v2_stream` matches `target_text` 100% exactly.

    If `v2_stream` already replays identically to `target_text.rstrip()`, returns it untouched.
    Otherwise, scans remaining diff spans in reading order, emits natural scanning pauses,
    navigates via real Codec v2 unique `<AT>`/`<BEFORE>` anchors (or short moves/edge jumps),
    removes stray fragments with `<DEL>`/`<SEL>`, and types fixes with `MotorNet` (when provided).
    """
    canonical = target_text.rstrip()
    state = EditorState()
    kept_ops: list[tuple[str, str]] = []
    try:
        for op, arg in parse_v2(v2_stream):
            state.apply(op, arg, soft_anchor=True)
            kept_ops.append((op, arg))
    except CodecError:
        pass

    if state.in_paste:
        state.apply("END", "")
        kept_ops.append(("END", ""))

    if state.text.rstrip() == canonical:
        return serialize_v2(kept_ops)

    # Merge tiny non-equal diff spans separated by <= 4 equal chars into natural word/phrase edits
    sm = difflib.SequenceMatcher(None, state.text, canonical, autojunk=False)
    raw_ops = sm.get_opcodes()
    merged_diffs: list[tuple[int, int, int, int]] = []
    for tag, i1, i2, j1, j2 in raw_ops:
        if tag == "equal":
            continue
        if merged_diffs and (i1 - merged_diffs[-1][1]) <= 4 and (j1 - merged_diffs[-1][3]) <= 4:
            prev_i1, _, prev_j1, _ = merged_diffs[-1]
            merged_diffs[-1] = (prev_i1, i2, prev_j1, j2)
        else:
            merged_diffs.append((i1, i2, j1, j2))

    rng = random.Random(seed + len(canonical))
    append_parts: list[str] = []

    def emit(op: str, arg: str = "") -> None:
        state.apply(op, arg, soft_anchor=True)
        append_parts.append(serialize_v2_op(op, arg))

    def move_cursor_to(target_pos: int) -> None:
        delta = target_pos - state.cursor
        if delta == 0:
            return
        if target_pos == 0:
            emit("JUMP_START")
        elif target_pos == len(state.text):
            emit("JUMP_END")
        elif abs(delta) <= SMALL_MOVE_MAX:
            emit("MOVE_+" if delta > 0 else "MOVE_-", str(abs(delta)))
        else:
            anchor = _find_unique_anchor(state.text, target_pos)
            if anchor is not None:
                emit(anchor[0], anchor[1])
            else:
                emit("MOVE_+" if delta > 0 else "MOVE_-", str(abs(delta)))

    delta_offset = 0
    for idx_fix, (i1, i2, j1, j2) in enumerate(merged_diffs):
        cur_start = i1 + delta_offset
        cur_end = i2 + delta_offset
        old_len = cur_end - cur_start
        new_sub = canonical[j1:j2]

        # Natural reading/scanning pause proportional to jump distance across the essay
        jump_dist = abs(cur_end - state.cursor)
        if idx_fix == 0:
            emit(rng.choice(["W_2s", "W_5s"]))
        elif jump_dist > 350:
            emit(rng.choice(["W_5s", "W_10s"]))
        elif jump_dist > 80:
            emit(rng.choice(["W_2s", "W_5s"]))
        else:
            emit(rng.choice(["W_1s", "W_2s"]))

        # Navigate to the edit site and delete any erroneous span
        if old_len > 12:
            # Humans typically highlight-and-delete longer stray spans using selection
            move_cursor_to(cur_start)
            if rng.random() < 0.5:
                emit("W_500")
            emit("SEL", str(old_len))
        else:
            move_cursor_to(cur_end)
            if old_len > 0:
                if rng.random() < 0.5:
                    emit("W_500")
                emit("DEL", str(old_len))

        # Type the replacement text using MotorNet (for authentic keystroke timing & local slips)
        if new_sub:
            if motor_net is not None and persona_z is not None:
                micro = motor_net.generate_segment(
                    new_sub,
                    persona_z,
                    temperature=motor_temperature,
                    top_p=motor_top_p,
                    enforce_exact=True,
                )
                for mop, marg in parse_v2(micro):
                    state.apply(mop, marg, soft_anchor=True)
                append_parts.append(micro)
            else:
                emit("TEXT", new_sub)

        delta_offset += len(new_sub) - old_len

    # Verify exact match invariant (handle any leftover trailing whitespace if present)
    if state.text != canonical:
        # Final fallback cleanup (should never trigger since canonical diff covered entire string)
        if state.text.rstrip() != canonical:
            raise RuntimeError("proofread_to_exact failed to reach exact target text")

    return serialize_v2(kept_ops) + "".join(append_parts)


def split_essay_sections(text: str, max_section_chars: int = 2400) -> list[tuple[str, str]]:
    """Split a long essay into `(section_text, separator_after)` chunks within MacroPointerLM's sweet spot.

    Splits on paragraph boundaries (`\\n\\n`) first, falling back to single newlines or sentence spaces
    if an individual paragraph exceeds `max_section_chars`. Essays <= `max_section_chars` stay intact.
    """
    canonical = text.rstrip()
    if max_section_chars <= 0 or len(canonical) <= max_section_chars:
        return [(canonical, "")]

    raw_paras = canonical.split("\n\n")
    # Split any single oversized paragraph on sentence/space boundaries
    units: list[tuple[str, str]] = []
    for p_idx, para in enumerate(raw_paras):
        sep_after_para = "\n\n" if p_idx < len(raw_paras) - 1 else ""
        if len(para) <= max_section_chars:
            units.append((para, sep_after_para))
            continue
        rem = para
        while len(rem) > max_section_chars:
            cut = rem.rfind(". ", 0, max_section_chars)
            if cut > max_section_chars // 3:
                cut += 1  # include period; keep space as separator
                units.append((rem[:cut], " "))
                rem = rem[cut + 1 :]
            else:
                cut = rem.rfind(" ", 0, max_section_chars)
                if cut <= 0:
                    cut = max_section_chars
                    units.append((rem[:cut], ""))
                    rem = rem[cut:]
                else:
                    units.append((rem[:cut], " "))
                    rem = rem[cut + 1 :]
        units.append((rem, sep_after_para))

    # Greedily group adjacent units up to max_section_chars while keeping sections balanced
    sections: list[tuple[str, str]] = []
    cur_text = ""
    cur_sep = ""
    for u_text, u_sep in units:
        if not cur_text:
            cur_text, cur_sep = u_text, u_sep
        elif len(cur_text) + len(cur_sep) + len(u_text) <= max_section_chars:
            cur_text = cur_text + cur_sep + u_text
            cur_sep = u_sep
        else:
            sections.append((cur_text, cur_sep))
            cur_text, cur_sep = u_text, u_sep
    if cur_text:
        sections.append((cur_text, cur_sep))
    return sections


def rebase_section_stream(
    section_stream: str,
    doc_prefix: str,
    *,
    ensure_cursor_at_end: bool = False,
) -> tuple[str, str]:
    """Rebase a section-local Codec v2 stream so it replays cleanly after `doc_prefix`.

    Rewrites `<JUMP_START>`, `<AT>`, and `<BEFORE>` ops using full-document unique anchors
    (or exact relative moves) so section-local jumps never collide with earlier paragraphs.
    Returns `(rebased_v2_stream, new_doc_text)`.
    """
    prefix_len = len(doc_prefix)
    sec_state = EditorState()
    doc_state = EditorState()
    if doc_prefix:
        doc_state.apply("TEXT", doc_prefix)

    out_ops: list[tuple[str, str]] = []

    def emit_doc(op: str, arg: str = "") -> None:
        doc_state.apply(op, arg, soft_anchor=True)
        out_ops.append((op, arg))

    def move_doc_to(target_pos: int) -> None:
        delta = target_pos - doc_state.cursor
        if delta == 0:
            return
        if target_pos == 0:
            emit_doc("JUMP_START")
        elif target_pos == len(doc_state.text):
            emit_doc("JUMP_END")
        elif abs(delta) <= SMALL_MOVE_MAX:
            emit_doc("MOVE_+" if delta > 0 else "MOVE_-", str(abs(delta)))
        else:
            anchor = _find_unique_anchor(doc_state.text, target_pos)
            if anchor is not None:
                emit_doc(anchor[0], anchor[1])
            else:
                emit_doc("MOVE_+" if delta > 0 else "MOVE_-", str(abs(delta)))

    try:
        for op, arg in parse_v2(section_stream):
            sec_state.apply(op, arg, soft_anchor=True)
            if op in ("AT", "BEFORE", "JUMP_START"):
                move_doc_to(prefix_len + sec_state.cursor)
            else:
                emit_doc(op, arg)
    except CodecError:
        pass

    if doc_state.in_paste:
        emit_doc("END")
    if ensure_cursor_at_end and doc_state.cursor != len(doc_state.text):
        emit_doc("JUMP_END")

    return serialize_v2(out_ops), doc_state.text


def _has_token_loop(tokens: list[int], *, min_reps: int = 4, max_period: int = 16) -> bool:
    """Detect degenerate repeating token cycles (e.g. `<MOVE_-1><MOVE_+1>` or repeated phrases)."""
    n = len(tokens)
    for period in range(1, max_period + 1):
        need = period * min_reps
        if n < need:
            continue
        pat = tokens[n - period : n]
        ok = True
        for r in range(2, min_reps + 1):
            if tokens[n - r * period : n - (r - 1) * period] != pat:
                ok = False
                break
        if ok:
            return True
    return False


@torch.no_grad()
def generate_candidates(
    model: torch.nn.Module,
    tokenizer: Any,
    final_text: str,
    *,
    style_tag: str | None = None,
    prompt_text: str | None = None,
    num_candidates: int = 1,
    max_new_tokens: int = 3072,
    temperature: float = 0.89,
    top_p: float = 0.965,
    motor_temperature: float = 1.0,
    motor_top_p: float = 1.0,
    constrain_physics: bool = True,
    proofread: bool = True,
    raw_motor: bool = False,
    section_chars: int = 2400,
    discriminator: HumanDiscriminator | None = None,
    motor_net: Any | None = None,
    persona_z: torch.Tensor | None = None,
) -> list[tuple[str, RewardBreakdown]]:
    """Sample `num_candidates` writing processes for `final_text` and rank by fidelity + humanity.

    Automatically splits long essays (> `section_chars`, ~400 words) into coherent paragraph groups
    within the model's training length distribution, proofreads each completed section before moving
    on (so mid-essay snapshots stay clean and readable), and rebases intra-section jumps onto the
    full document with natural section-break pauses.
    """
    sections = split_essay_sections(final_text, max_section_chars=section_chars)
    if len(sections) > 1:
        rng = random.Random(2026 + len(final_text))
        all_results: list[tuple[str, RewardBreakdown]] = []
        for cand_idx in range(num_candidates):
            doc_text = ""
            parts: list[str] = []
            for sec_idx, (sec_text, sep_after) in enumerate(sections):
                sec_stream, _ = generate_candidates(
                    model,
                    tokenizer,
                    sec_text,
                    style_tag=style_tag,
                    prompt_text=prompt_text if sec_idx == 0 else None,
                    num_candidates=1,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    motor_temperature=motor_temperature,
                    motor_top_p=motor_top_p,
                    constrain_physics=constrain_physics,
                    proofread=False,
                    section_chars=0,
                    discriminator=None,
                    motor_net=None,
                    persona_z=persona_z,
                )[0]
                # Guard against stochastic section derailments or loops with up to 2 steadier retries
                sec_sim = score_rollout(sec_stream, sec_text, soft_anchor=True).replay_sim
                for retry_t, retry_p in (
                    (min(temperature, 0.85), min(top_p, 0.95)),
                    (min(temperature, 0.78), min(top_p, 0.92)),
                ):
                    if sec_sim >= 0.94:
                        break
                    retry_stream, _ = generate_candidates(
                        model,
                        tokenizer,
                        sec_text,
                        style_tag=style_tag,
                        prompt_text=prompt_text if sec_idx == 0 else None,
                        num_candidates=1,
                        max_new_tokens=max_new_tokens,
                        temperature=retry_t,
                        top_p=retry_p,
                        motor_temperature=motor_temperature,
                        motor_top_p=motor_top_p,
                        constrain_physics=constrain_physics,
                        proofread=False,
                        section_chars=0,
                        discriminator=None,
                        motor_net=None,
                        persona_z=persona_z,
                    )[0]
                    retry_sim = score_rollout(retry_stream, sec_text, soft_anchor=True).replay_sim
                    if retry_sim > sec_sim:
                        sec_stream, sec_sim = retry_stream, retry_sim
                if proofread:
                    # Inline reconciliation BEFORE MotorNet expansion so garbled words never appear on screen
                    sec_stream = reconcile_macro_inline(
                        sec_stream,
                        sec_text,
                        max_deferred_revisions=2,
                        seed=2026 + cand_idx * 97 + sec_idx,
                    )
                if motor_net is not None and persona_z is not None:
                    try:
                        micro_streams: list[str] = []
                        in_paste = False
                        for op, arg in parse_v2(sec_stream):
                            if op == "PASTE":
                                in_paste = True
                            elif op == "END":
                                in_paste = False
                            elif op == "TEXT" and not in_paste:
                                micro_streams.append(
                                    motor_net.generate_segment(
                                        arg,
                                        persona_z,
                                        temperature=motor_temperature,
                                        top_p=motor_top_p,
                                        raw_sampling=raw_motor,
                                    )
                                )
                        sec_stream = _dedup_adjacent_waits(recompose_v2(sec_stream, micro_streams)) if not raw_motor else recompose_v2(sec_stream, micro_streams)
                    except CodecError:
                        pass
                if proofread:
                    sec_stream = _dedup_adjacent_waits(
                        proofread_to_exact(
                            sec_stream,
                            sec_text,
                            motor_net=motor_net,
                            persona_z=persona_z,
                            motor_temperature=motor_temperature,
                            motor_top_p=motor_top_p,
                            seed=2026 + cand_idx * 97 + sec_idx,
                        )
                    )
                is_last = sec_idx == len(sections) - 1
                rebased, doc_text = rebase_section_stream(
                    sec_stream,
                    doc_text,
                    ensure_cursor_at_end=not is_last,
                )
                parts.append(rebased)
                if sep_after:
                    pre_p = rng.choice(["W_2s", "W_5s"])
                    post_p = rng.choice(["W_2s", "W_5s", "W_10s"])
                    parts.append(
                        serialize_v2([(pre_p, ""), ("TEXT", sep_after), (post_p, "")])
                    )
                    doc_text = doc_text + sep_after
            full_stream = "".join(parts)
            if proofread:
                full_stream = proofread_to_exact(
                    full_stream,
                    final_text,
                    motor_net=motor_net,
                    persona_z=persona_z,
                    motor_temperature=motor_temperature,
                    motor_top_p=motor_top_p,
                    seed=2026 + cand_idx,
                )
            rb = score_rollout(full_stream, final_text, discriminator=discriminator, soft_anchor=True)
            all_results.append((full_stream, rb))
        all_results.sort(key=lambda x: (x[1].exact_match, x[1].total), reverse=True)
        return all_results

    device = next(model.parameters()).device
    prefix = format_prefix(final_text, style_tag=style_tag, prompt_text=prompt_text)
    prompt_ids = tokenizer.encode(prefix, add_special_tokens=False)
    prompt_t = torch.tensor([prompt_ids], dtype=torch.long, device=device).expand(num_candidates, -1)
    eos_id = tokenizer.convert_tokens_to_ids(TOK_EOS_EVENTS)

    processors = LogitsProcessorList()
    if constrain_physics:
        processors.append(EditorPhysicsLogitsProcessor(tokenizer, prompt_len=len(prompt_ids)))

    raw_completions: list[list[int]] = []
    if isinstance(model, MacroPointerLM):
        canonical_target = final_text.rstrip()
        min_complete_len = int(0.95 * len(canonical_target))
        proc = EditorPhysicsLogitsProcessor(tokenizer, prompt_len=len(prompt_ids)) if constrain_physics else None
        proc_list = LogitsProcessorList([proc]) if proc is not None else None
        matched_steps = [0] * num_candidates

        def _stop_row(b: int, gen: list[int]) -> bool:
            if _has_token_loop(gen):
                return True
            if proc is None or b not in proc._row_state:
                return False
            rs = proc._row_state[b]
            if rs.pending or rs.editor.in_paste:
                return False
            if rs.editor.text.rstrip() == canonical_target:
                matched_steps[b] += 1
                return matched_steps[b] >= 4
            matched_steps[b] = 0
            if rs.consecutive_noops >= 16:
                return True
            if len(rs.editor.text) >= min_complete_len and rs.consecutive_noops >= 10:
                return True
            return False

        comps = model.generate_macro_batch(
            prompt_ids,
            batch_size=num_candidates,
            eos_token_id=eos_id,
            z=persona_z,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            logits_processor=proc_list,
            stop_check_row=_stop_row,
        )
        for b, comp in enumerate(comps):
            if proc is not None and b in proc._row_state:
                rs = proc._row_state[b]
                if rs.pending_ids and len(rs.pending_ids) <= len(comp):
                    comp = comp[: -len(rs.pending_ids)]
                if comp:
                    tail_txt = tokenizer.decode(comp[-1:], skip_special_tokens=False)
                    if tail_txt in ("<AT>", "<BEFORE>", "<DEL>", "<FDEL>", "<SEL>", "<MOVE_+>", "<MOVE_->", "\\"):
                        comp = comp[:-1]
            raw_completions.append(comp)
    else:
        out = model.generate(
            input_ids=prompt_t,
            attention_mask=torch.ones_like(prompt_t),
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            eos_token_id=eos_id,
            pad_token_id=tokenizer.pad_token_id,
            logits_processor=processors,
            use_cache=True,
        )
        for i in range(num_candidates):
            comp = out[i, len(prompt_ids) :].tolist()
            if eos_id in comp:
                comp = comp[: comp.index(eos_id)]
            raw_completions.append(comp)

    results: list[tuple[str, RewardBreakdown]] = []
    for cand_i, comp in enumerate(raw_completions):
        stream = tokenizer.decode(comp, skip_special_tokens=False)

        # Clean up mangled mid-word BPE garbles and convert extra word slips into immediate
        # in-the-moment false-start rewrites BEFORE MotorNet expansion (avoiding robotic sweeps)
        if proofread:
            stream = reconcile_macro_inline(stream, final_text, max_deferred_revisions=2, seed=2026 + cand_i)

        # If running in hierarchical mode with MotorNet, expand every macro text burst at char resolution!
        if motor_net is not None and persona_z is not None:
            try:
                micro_streams: list[str] = []
                in_paste = False
                for op, arg in parse_v2(stream):
                    if op == "PASTE":
                        in_paste = True
                    elif op == "END":
                        in_paste = False
                    elif op == "TEXT" and not in_paste:
                        micro_streams.append(
                            motor_net.generate_segment(
                                arg,
                                persona_z,
                                temperature=motor_temperature,
                                top_p=motor_top_p,
                                raw_sampling=raw_motor,
                            )
                        )
                stream = _dedup_adjacent_waits(recompose_v2(stream, micro_streams)) if not raw_motor else recompose_v2(stream, micro_streams)
            except CodecError:
                pass

        if proofread:
            stream = _dedup_adjacent_waits(
                proofread_to_exact(
                    stream,
                    final_text,
                    motor_net=motor_net,
                    persona_z=persona_z,
                    motor_temperature=motor_temperature,
                    motor_top_p=motor_top_p,
                    seed=2026 + cand_i,
                )
            )

        rb = score_rollout(stream, final_text, discriminator=discriminator, soft_anchor=True)
        results.append((stream, rb))

    results.sort(key=lambda x: (x[1].exact_match, x[1].total), reverse=True)
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Generate a human-like writing process from a final essay.")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--essay-file", type=Path, default=None, help="Path to a .txt essay file")
    p.add_argument("--essay-text", type=str, default=None, help="Inline essay text")
    p.add_argument("--style", type=str, default=None, help="e.g. 'pace=medium edits=heavy nonlinear=jumpy retype=high'")
    p.add_argument("--motor-ckpt", type=Path, default=None, help="Optional MotorNet checkpoint for hierarchical mode")
    p.add_argument("--persona-ckpt", type=Path, default=None, help="Optional WriterPersonaVAE checkpoint")
    p.add_argument("--discriminator", type=Path, default=Path("checkpoints/discriminator/discriminator.pt"))
    p.add_argument("--best-of", type=int, default=1)
    p.add_argument("--max-new-tokens", type=int, default=3072)
    p.add_argument("--temperature", type=float, default=0.89)
    p.add_argument("--top-p", type=float, default=0.965)
    p.add_argument("--motor-temperature", type=float, default=1.0)
    p.add_argument("--motor-top-p", type=float, default=1.0)
    p.add_argument("--no-constrain", action="store_true")
    p.add_argument("--no-proofread", action="store_true", help="Disable final MotorNet proofreading pass")
    p.add_argument("--raw-motor", action="store_true", help="Run MotorNet purely from learned weights (no QWERTY mask)")
    p.add_argument("--section-chars", type=int, default=2400, help="Auto-chunk essays longer than this many chars (0=disable)")
    p.add_argument("--export-v1", action="store_true", help="Also convert output back into klicke-events v1 format")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dtype", type=str, default="auto")
    p.add_argument("--quant", type=str, default="none", choices=("none", "int8", "int4"), help="Weight-only quantization for backbone Linear layers")
    args = p.parse_args()

    if args.essay_file:
        final_text = args.essay_file.read_text(encoding="utf-8").rstrip()
    elif args.essay_text:
        final_text = args.essay_text.rstrip()
    else:
        raise SystemExit("Provide either --essay-file or --essay-text")

    device = select_device(args.device)
    dtype = select_dtype(device, args.dtype)
    model, tokenizer, _ = load_maybe_macro_model(args.checkpoint, device=device, dtype=dtype, quant=args.quant)
    disc = load_discriminator(args.discriminator, device="cpu") if args.discriminator and args.discriminator.is_file() else None

    # MotorNet B=1 char-level loops run ~10x faster on CPU than Apple MPS
    motor_device = "cpu" if device.type == "mps" else device
    motor_net = load_motor_net(args.motor_ckpt, device=motor_device) if args.motor_ckpt else None
    persona_z = None
    if args.persona_ckpt and args.persona_ckpt.is_file():
        _, emp_latents = load_persona_vae(args.persona_ckpt, device=motor_device)
        idx = int(torch.randint(0, len(emp_latents), (1,)).item())
        persona_z = emp_latents[idx]

    cands = generate_candidates(
        model,
        tokenizer,
        final_text,
        style_tag=args.style,
        num_candidates=args.best_of,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        motor_temperature=args.motor_temperature,
        motor_top_p=args.motor_top_p,
        constrain_physics=not args.no_constrain,
        proofread=not args.no_proofread,
        raw_motor=args.raw_motor,
        section_chars=args.section_chars,
        discriminator=disc,
        motor_net=motor_net,
        persona_z=persona_z,
    )
    best_stream, best_rb = cands[0]
    payload: dict[str, Any] = {
        "exact_match": bool(best_rb.exact_match),
        "syntax_valid": bool(best_rb.syntax_valid),
        "replay_sim": round(best_rb.replay_sim, 5),
        "human_score": round(best_rb.human_score, 4),
        "total_reward": round(best_rb.total, 4),
        "events_v2": best_stream,
    }
    if args.export_v1 and best_rb.syntax_valid:
        payload["events_v1"] = v2_to_v1(best_stream, soft_anchor=True)

    if args.out:
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved generation to {args.out}")
    else:
        print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
