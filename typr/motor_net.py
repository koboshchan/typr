"""Custom Character-Level Pointer-Generator Motor Network (MotorNet).

A bespoke ~6M-parameter neural architecture (no BPE!) that simulates human finger execution:
  - Encodes the intended target segment (`clean_text`) + preceding context at pure character
    resolution with a bidirectional Transformer encoder.
  - Decodes keystroke-level actions (`char`, `<W_500>`, `<W_1s>`, `<DEL_1>`..`<DEL_6>`, `<EOS>`)
    using a causal Transformer decoder with:
      1. Explicit live alignment state (`matched_prefix_len`, `dangling_typo_len`, next 4
         lookahead target chars) so the network knows whether it is on-track or mid-typo.
      2. FiLM modulation (`gamma(z) * h + beta(z)`) at every layer driven by the shared
         16-dim continuous WriterPersonaVAE vector `z`.
      3. An explicit Pointer-Generator Copy Gate blending `P_copy` (cross-attention over
         the target segment chars) with `P_gen` (QWERTY slips, transpositions, local
         backspaces, and mid-word bigram pauses).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from typr.checkpointing import PreemptionGuard, sync_to_gcs
from typr.codec import CodecError, decode_v2, parse_v2, serialize_v2
from typr.hierarchy import MICRO_MAX_DEL, decompose_v2
from typr.model import select_device, select_dtype
from typr.persona import fit_persona_vae, load_persona_vae, save_persona_vae
from typr.style import features_to_vector
from typr.train_sft import LengthBucketBatchSampler

# Special character-level motor vocabulary
MOTOR_PAD = 0
MOTOR_BOS = 1
MOTOR_EOS = 2
MOTOR_UNK = 3
MOTOR_SPECIALS = [
    "<PAD>",
    "<BOS>",
    "<EOS>",
    "<UNK>",
    "<W_500>",
    "<W_1s>",
    "<DEL_1>",
    "<DEL_2>",
    "<DEL_3>",
    "<DEL_4>",
    "<DEL_5>",
    "<DEL_6>",
]
# Printable ASCII + newline + tab cover 99.99% of KLiCKe characters; rare Unicode uses copy pointer or UNK
ASCII_CHARS = ["\n", "\t"] + [chr(c) for c in range(32, 127)]
MOTOR_VOCAB: list[str] = MOTOR_SPECIALS + ASCII_CHARS
MOTOR_TO_ID: dict[str, int] = {tok: i for i, tok in enumerate(MOTOR_VOCAB)}
ID_TO_MOTOR: dict[int, str] = {i: tok for i, tok in enumerate(MOTOR_VOCAB)}
MOTOR_VOCAB_SIZE = len(MOTOR_VOCAB)

MAX_TARGET_CHARS = 128
MAX_MOTOR_STEPS = 192
MAX_ERR_BUCKETS = 12  # 0..11+ dangling typo chars

# Standard QWERTY physical key neighbors (letters only map to adjacent letters to avoid alien digits mid-word)
QWERTY_NEIGHBORS: dict[str, str] = {
    "q": "wa",
    "w": "qase",
    "e": "wsdr",
    "r": "edft",
    "t": "rfgy",
    "y": "tghu",
    "u": "yhji",
    "i": "ujko",
    "o": "iklp",
    "p": "ol",
    "a": "qwsz",
    "s": "qwedxza",
    "d": "werfcxs",
    "f": "ertgvcd",
    "g": "rtyhbvf",
    "h": "tyujnbg",
    "j": "yuikmnh",
    "k": "uiolm j".replace(" ", ""),
    "l": "iopk",
    "z": "asx",
    "x": "zsdc",
    "c": "xdfv",
    "v": "cfgb",
    "b": "vghn",
    "n": "bhjm",
    "m": "njk",
    ",": ".m",
    ".": ",/",
    ";": "lp'",
    "'": ";",
    "-": "=",
}


def plausible_motor_char_ids(clean_text: str, cur_ptr: int, buf: list[str]) -> set[int]:
    """Return motor vocab IDs that are physically human at `cur_ptr` (target + QWERTY/transposition/double-tap)."""
    n_tgt = len(clean_text)
    if cur_ptr >= n_tgt:
        return set()
    tgt = clean_text[cur_ptr]
    allowed: set[int] = {char_to_id(tgt)}

    # 1. Adjacent QWERTY key slip (preserving letter case; never mixing digits into words)
    nbrs = QWERTY_NEIGHBORS.get(tgt.lower(), "")
    for ch in nbrs:
        if tgt.isalpha() and ch.isalpha():
            allowed.add(char_to_id(ch.upper() if tgt.isupper() else ch))
        elif not tgt.isalpha():
            allowed.add(char_to_id(ch))

    # 2. Lookahead transposition / skipped-char slip (e.g. "ahppy", "fel", "Ther ei")
    if cur_ptr + 1 < n_tgt:
        nxt = clean_text[cur_ptr + 1]
        if nxt.isalpha() or nxt == " ":
            allowed.add(char_to_id(nxt))
    if cur_ptr + 2 < n_tgt:
        nxt2 = clean_text[cur_ptr + 2]
        if nxt2.isalpha():
            allowed.add(char_to_id(nxt2))

    # 3. Double-tap of immediately preceding typed character
    if buf and (buf[-1].isalpha() or buf[-1] == " "):
        allowed.add(char_to_id(buf[-1]))

    # 4. Shift-hold or missed-Shift slip (e.g. "THe" right after an uppercase letter)
    if tgt.isalpha():
        if tgt.isupper() or (buf and buf[-1].isupper()):
            allowed.add(char_to_id(tgt.swapcase()))

    # 5. Accidental space before punctuation (very common in KLiCKe, e.g. "river <DEL_1>,")
    if tgt in ",.;:!?" and buf and buf[-1] != " ":
        allowed.add(char_to_id(" "))

    allowed.discard(MOTOR_UNK)
    return allowed


def char_to_id(ch: str) -> int:
    return MOTOR_TO_ID.get(ch, MOTOR_UNK)


def micro_stream_to_tokens(micro_stream: str) -> list[int]:
    """Flatten a Codec v2 micro-segment into character/action IDs ending with <EOS>."""
    ids: list[int] = []
    for op, arg in parse_v2(micro_stream):
        if op == "TEXT":
            for ch in arg:
                ids.append(char_to_id(ch))
        elif op in ("W_500", "W_1s"):
            ids.append(MOTOR_TO_ID[f"<{op}>"])
        elif op == "DEL":
            d = int(arg)
            if 1 <= d <= MICRO_MAX_DEL:
                ids.append(MOTOR_TO_ID[f"<DEL_{d}>"])
            else:
                raise CodecError(f"Unexpected DEL_{d} in micro segment")
        else:
            raise CodecError(f"Unexpected op {op} in micro segment")
    ids.append(MOTOR_EOS)
    return ids


def tokens_to_micro_stream(token_ids: list[int], copied_chars: dict[int, str] | None = None) -> str:
    """Convert generated motor token IDs back into a serialized Codec v2 micro-segment."""
    ops: list[tuple[str, str]] = []
    text_buf: list[str] = []

    def flush_text() -> None:
        if text_buf:
            ops.append(("TEXT", "".join(text_buf)))
            text_buf.clear()

    for step, tid in enumerate(token_ids):
        if tid == MOTOR_EOS:
            break
        if tid in (MOTOR_PAD, MOTOR_BOS):
            continue
        tok = ID_TO_MOTOR.get(tid, "")
        if tok.startswith("<W_"):
            flush_text()
            ops.append((tok[1:-1], ""))
        elif tok.startswith("<DEL_"):
            flush_text()
            ops.append(("DEL", tok[5:-1]))
        elif tid == MOTOR_UNK:
            if copied_chars and step in copied_chars:
                text_buf.append(copied_chars[step])
        else:
            text_buf.append(tok)
    flush_text()
    return serialize_v2(ops)


def compute_alignment_features(
    clean_text: str,
    dec_input_ids: list[int],
) -> tuple[list[int], list[int], list[int]]:
    """Simulate the live motor buffer for teacher forcing and compute exact alignment signals.

    Returns three parallel lists of length len(dec_input_ids):
      - `ptr_idx`: index in `clean_text` of the next unmatched character (clamped to len(clean_text))
      - `err_len`: number of dangling incorrect characters past the matched prefix (clamped to MAX_ERR_BUCKETS-1)
      - `next_char_id`: char ID of clean_text[ptr_idx] (or MOTOR_EOS if ptr_idx == len(clean_text))
    """
    buf: list[str] = []
    ptr_idxs: list[int] = []
    err_lens: list[int] = []
    next_chars: list[int] = []
    n_tgt = len(clean_text)

    for tid in dec_input_ids:
        if tid == MOTOR_BOS:
            pass
        elif tid in (MOTOR_PAD, MOTOR_EOS):
            pass
        else:
            tok = ID_TO_MOTOR.get(tid, "")
            if tok.startswith("<DEL_"):
                d = int(tok[5:-1])
                if d <= len(buf):
                    del buf[-d:]
                else:
                    buf.clear()
            elif not tok.startswith("<W_"):
                buf.append(tok if tid != MOTOR_UNK else "\ufffd")

        # Longest prefix of `buf` that matches `clean_text`
        matched = 0
        limit = min(len(buf), n_tgt)
        while matched < limit and (buf[matched] == clean_text[matched] or buf[matched] == "\ufffd"):
            matched += 1
        err = min(MAX_ERR_BUCKETS - 1, len(buf) - matched)
        ptr_idxs.append(matched)
        err_lens.append(err)
        next_chars.append(char_to_id(clean_text[matched]) if matched < n_tgt else MOTOR_EOS)

    return ptr_idxs, err_lens, next_chars


class FiLMCrossAttnBlock(nn.Module):
    """Causal self-attention + target cross-attention + FFN modulated by writer persona z."""

    def __init__(self, d_model: int, n_heads: int, latent_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        # FiLM scale & shift conditioned on continuous writer persona z
        self.film = nn.Linear(latent_dim, d_model * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(
        self,
        x: torch.Tensor,
        enc_mem: torch.Tensor,
        causal_mask: torch.Tensor | None,
        enc_key_padding_mask: torch.Tensor,
        z: torch.Tensor,
        *,
        need_attn_weights: bool = False,
        kv_cache: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # FiLM modulation
        gamma, beta = self.film(z).chunk(2, dim=-1)  # [B, d]
        h = self.norm1(x) * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        if kv_cache is not None:
            # Incremental 1-step decoding: append normalized h to past K/V sequence
            if len(kv_cache) == 0:
                kv_cache.append(h)
            else:
                kv_cache[0] = torch.cat([kv_cache[0], h], dim=1)
            kv = kv_cache[0]
            sa, _ = self.self_attn(h, kv, kv, need_weights=False)
        else:
            sa, _ = self.self_attn(h, h, h, attn_mask=causal_mask, need_weights=False)
        x = x + sa

        h2 = self.norm2(x)
        ca, attn_weights = self.cross_attn(
            h2,
            enc_mem,
            enc_mem,
            key_padding_mask=enc_key_padding_mask,
            need_weights=need_attn_weights,
            average_attn_weights=True,
        )
        x = x + ca
        x = x + self.ffn(self.norm3(x))
        return x, attn_weights


class MotorNet(nn.Module):
    """Custom character-level Pointer-Generator for human keystroke motor execution & timing."""

    def __init__(
        self,
        vocab_size: int = MOTOR_VOCAB_SIZE,
        d_model: int = 256,
        n_heads: int = 8,
        n_enc_layers: int = 3,
        n_dec_layers: int = 4,
        latent_dim: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.latent_dim = latent_dim

        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=MOTOR_PAD)
        self.enc_pos = nn.Embedding(MAX_TARGET_CHARS + 2, d_model)
        self.dec_pos = nn.Embedding(MAX_MOTOR_STEPS + 2, d_model)
        self.err_emb = nn.Embedding(MAX_ERR_BUCKETS, d_model)
        self.ptr_proj = nn.Linear(d_model * 2, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_enc_layers, enable_nested_tensor=False)
        self.dec_layers = nn.ModuleList(
            [FiLMCrossAttnBlock(d_model, n_heads, latent_dim, dropout=dropout) for _ in range(n_dec_layers)]
        )
        self.dec_norm = nn.LayerNorm(d_model)
        self.gen_head = nn.Linear(d_model, vocab_size)

        # Pointer-generator copy gate g_t in (0, 1) blending P_copy and P_gen
        self.copy_gate = nn.Linear(d_model * 2 + latent_dim, 1)

    def encode_target(self, src_ids: torch.Tensor, src_pad_mask: torch.Tensor) -> torch.Tensor:
        bsz, slen = src_ids.shape
        pos = torch.arange(slen, device=src_ids.device).unsqueeze(0).expand(bsz, slen)
        h = self.tok_emb(src_ids) + self.enc_pos(pos)
        return self.encoder(h, src_key_padding_mask=src_pad_mask)

    def forward(
        self,
        src_ids: torch.Tensor,          # [B, S] target segment chars + EOS
        src_pad_mask: torch.Tensor,     # [B, S] True where padded
        dec_in_ids: torch.Tensor,       # [B, T] motor input tokens starting with BOS
        ptr_idx: torch.Tensor,          # [B, T] exact matched cursor index in src_ids
        err_len: torch.Tensor,          # [B, T] dangling typo count
        z: torch.Tensor,                # [B, latent_dim] writer persona vector
        *,
        enc_mem: torch.Tensor | None = None,
        src_onehot: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return log-probabilities [B, T, V] via Pointer-Generator mixture."""
        bsz, tlen = dec_in_ids.shape
        if enc_mem is None:
            enc_mem = self.encode_target(src_ids, src_pad_mask)  # [B, S, D]

        # Gather encoder representation right at the current aligned target character!
        safe_ptr = ptr_idx.clamp(max=src_ids.size(1) - 1)
        aligned_enc = torch.gather(
            enc_mem,
            1,
            safe_ptr.unsqueeze(-1).expand(bsz, tlen, self.d_model),
        )  # [B, T, D]

        pos = torch.arange(tlen, device=dec_in_ids.device).unsqueeze(0).expand(bsz, tlen)
        x = self.tok_emb(dec_in_ids) + self.dec_pos(pos) + self.err_emb(err_len)
        x = x + self.ptr_proj(torch.cat([x, aligned_enc], dim=-1))

        causal_mask = torch.triu(
            torch.full((tlen, tlen), float("-inf"), device=dec_in_ids.device), diagonal=1
        )
        attn_weights = None
        last_idx = len(self.dec_layers) - 1
        for i, layer in enumerate(self.dec_layers):
            x, attn_weights = layer(
                x, enc_mem, causal_mask, src_pad_mask, z, need_attn_weights=(i == last_idx)
            )

        h = self.dec_norm(x)  # [B, T, D]
        # Context vector from final cross-attention weights
        ctx = torch.bmm(attn_weights, enc_mem)  # [B, T, D]
        z_exp = z.unsqueeze(1).expand(bsz, tlen, self.latent_dim)
        p_copy = torch.sigmoid(self.copy_gate(torch.cat([h, ctx, z_exp], dim=-1)))  # [B, T, 1]

        p_gen = F.softmax(self.gen_head(h), dim=-1)  # [B, T, V]

        # Project copy attention over source character token IDs via dense GEMM (avoids slow MPS/CUDA atomic scatter_add_)
        if src_onehot is None:
            src_onehot = F.one_hot(src_ids, num_classes=self.vocab_size).to(attn_weights.dtype)  # [B, S, V]
        copy_dist = torch.bmm(attn_weights, src_onehot)  # [B, T, V]

        p_final = ((1.0 - p_copy) * p_gen + p_copy * copy_dist).clamp(min=1e-9)
        return torch.log(p_final)

    @torch.no_grad()
    def generate_segment(
        self,
        clean_text: str,
        z: torch.Tensor,
        *,
        temperature: float = 1.0,
        top_p: float = 1.0,
        max_steps: int | None = None,
        enforce_exact: bool = True,
        raw_sampling: bool = False,
        allow_waits: bool = True,
    ) -> str:
        """Autoregressively type `clean_text` with human motor timing & typos under persona `z`.

        If `raw_sampling=True`, samples purely from the learned MotorNet weights (only blocking
        PAD/BOS, DEL > len(buf), and premature EOS) without QWERTY masking or recovery cooling.
        """
        if not clean_text:
            return ""
        if len(clean_text) >= MAX_TARGET_CHARS:
            # Split cleanly near a space boundary
            mid = clean_text.rfind(" ", 0, MAX_TARGET_CHARS - 20)
            if mid <= 0:
                mid = MAX_TARGET_CHARS - 20
            return self.generate_segment(
                clean_text[: mid + 1],
                z,
                temperature=temperature,
                top_p=top_p,
                enforce_exact=enforce_exact,
                raw_sampling=raw_sampling,
                allow_waits=allow_waits,
            ) + self.generate_segment(
                clean_text[mid + 1 :],
                z,
                temperature=temperature,
                top_p=top_p,
                enforce_exact=enforce_exact,
                raw_sampling=raw_sampling,
                allow_waits=allow_waits,
            )

        device = next(self.parameters()).device
        if z.dim() == 1:
            z = z.unsqueeze(0)
        z = z.to(device)

        src_list = [char_to_id(ch) for ch in clean_text] + [MOTOR_EOS]
        src_ids = torch.tensor([src_list], dtype=torch.long, device=device)
        src_pad = torch.zeros_like(src_ids, dtype=torch.bool)
        # Precompute target encoder memory and one-hot copy projection ONCE per segment
        enc_mem = self.encode_target(src_ids, src_pad)
        src_onehot = F.one_hot(src_ids, num_classes=self.vocab_size).to(enc_mem.dtype)

        step_budget = min(MAX_MOTOR_STEPS - 2, max_steps or max(len(clean_text) * 2 + 24, 64))
        dec_in = [MOTOR_BOS]
        ptr_idxs = [0]
        err_lens = [0]
        generated: list[int] = []
        buf: list[str] = []
        copied_chars: dict[int, str] = {}
        n_tgt = len(clean_text)
        w500_id = MOTOR_TO_ID["<W_500>"]
        w1s_id = MOTOR_TO_ID["<W_1s>"]
        del_ids = [MOTOR_TO_ID[f"<DEL_{d}>"] for d in range(1, MICRO_MAX_DEL + 1)]
        chars_since_pause = 0
        recovery_cooldown = 0  # prevent immediate double-stutter right after a backspace
        kv_caches: list[list[torch.Tensor]] = [[] for _ in self.dec_layers]
        last_idx = len(self.dec_layers) - 1

        for step in range(step_budget):
            cur_ptr = ptr_idxs[-1]
            cur_err = err_lens[-1]

            # Incremental 1-token forward pass using per-layer decoder KV-cache (bit-exact with full forward!)
            tok_t = torch.tensor([[dec_in[-1]]], dtype=torch.long, device=device)
            pos_t = torch.tensor([[step]], dtype=torch.long, device=device)
            err_t = torch.tensor([[cur_err]], dtype=torch.long, device=device)
            safe_ptr = min(cur_ptr, src_ids.size(1) - 1)
            aligned_enc = enc_mem[:, safe_ptr : safe_ptr + 1, :]  # [1, 1, D]

            x = self.tok_emb(tok_t) + self.dec_pos(pos_t) + self.err_emb(err_t)
            x = x + self.ptr_proj(torch.cat([x, aligned_enc], dim=-1))
            attn_weights = None
            for li, layer in enumerate(self.dec_layers):
                x, attn_weights = layer(
                    x,
                    enc_mem,
                    None,
                    src_pad,
                    z,
                    need_attn_weights=(li == last_idx),
                    kv_cache=kv_caches[li],
                )
            h = self.dec_norm(x)  # [1, 1, D]
            ctx = torch.bmm(attn_weights, enc_mem)  # [1, 1, D]
            p_copy = torch.sigmoid(self.copy_gate(torch.cat([h, ctx, z.unsqueeze(1)], dim=-1)))
            p_gen = F.softmax(self.gen_head(h), dim=-1)
            copy_dist = torch.bmm(attn_weights, src_onehot)
            p_final = ((1.0 - p_copy) * p_gen + p_copy * copy_dist).clamp(min=1e-9)
            log_probs = torch.log(p_final)[0, 0]  # [V]

            if raw_sampling:
                eff_temp = temperature
                eff_top_p = top_p
                logits = log_probs / max(1e-4, eff_temp)
                logits[MOTOR_PAD] = float("-inf")
                logits[MOTOR_BOS] = float("-inf")
                for d in range(1, MICRO_MAX_DEL + 1):
                    if d > len(buf):
                        logits[del_ids[d - 1]] = float("-inf")
                if enforce_exact and (cur_ptr < n_tgt or cur_err > 0):
                    logits[MOTOR_EOS] = float("-inf")
            else:
                # Keep unbiased temperature for 1-2 char slips so natural lookahead transpositions
                # (e.g. "ahp" -> <DEL_3> -> "hap") occur at the model's learned human rate;
                # only cool if error grows >= 3 chars so slips never cascade.
                eff_temp = min(temperature, 0.65) if (cur_err >= 3 or recovery_cooldown > 0) else temperature
                eff_top_p = min(top_p, 0.88) if (cur_err >= 3 or recovery_cooldown > 0) else top_p
                logits = log_probs / max(1e-4, eff_temp)

                # Build allowed token mask for physically realistic human motor execution
                allow_mask = torch.zeros(self.vocab_size, dtype=torch.bool, device=device)

                # Allow EOS when exact match reached (or anytime if not enforce_exact)
                if not enforce_exact or (cur_ptr >= n_tgt and cur_err == 0):
                    allow_mask[MOTOR_EOS] = True

                # Allow pauses inside typed text, never at segment edges or stacked back-to-back
                last_was_pause = bool(generated) and generated[-1] in (w500_id, w1s_id)
                at_word_boundary = (not buf) or (buf[-1] in " \n\t.,;:!?") or (
                    cur_ptr < n_tgt and clean_text[cur_ptr] in " \n\t.,;:!?"
                )
                if allow_waits and len(buf) > 0 and cur_ptr < n_tgt and not last_was_pause:
                    if at_word_boundary or chars_since_pause >= 4:
                        allow_mask[w500_id] = True
                    if at_word_boundary and chars_since_pause >= 6:
                        allow_mask[w1s_id] = True

                if cur_err > 0:
                    # Error state: allow clean backspace of dangling error (+ optional 1-2 char lookahead before noticing)
                    d_exact = min(cur_err, len(buf), MICRO_MAX_DEL)
                    if d_exact >= 1:
                        allow_mask[del_ids[d_exact - 1]] = True
                    if d_exact > 1:
                        allow_mask[del_ids[0]] = True
                    if cur_err in (1, 2) and cur_ptr + cur_err < n_tgt and len(buf) < n_tgt + 4:
                        # Allow typing 1-2 more target chars before noticing (e.g. "ahp" -> <DEL_3> -> "hap")
                        nxt_id = char_to_id(clean_text[cur_ptr + cur_err])
                        if nxt_id != MOTOR_UNK:
                            allow_mask[nxt_id] = True
                elif cur_ptr < n_tgt:
                    # On-track typing: allow target char + physically plausible QWERTY/transposition slips
                    tgt_id = char_to_id(clean_text[cur_ptr])
                    if recovery_cooldown > 0:
                        allow_mask[tgt_id] = True
                    else:
                        for tid in plausible_motor_char_ids(clean_text, cur_ptr, buf):
                            allow_mask[tid] = True
                        allow_mask[tgt_id] = True
                else:
                    # Finished clean_text exactly
                    allow_mask[MOTOR_EOS] = True

                # Preserve the model's learned error probability mass (1 - p_tgt) when projecting
                # onto physically plausible QWERTY/transposition slips so masking gibberish chars
                # doesn't artificially collapse the human typo rate by 3x.
                preserve_slip_mass = (
                    cur_err == 0
                    and cur_ptr < n_tgt
                    and recovery_cooldown == 0
                    and int(allow_mask.sum().item()) > 1
                )
                if preserve_slip_mass:
                    raw_for_mass = logits.clone()
                    raw_for_mass[MOTOR_PAD] = float("-inf")
                    raw_for_mass[MOTOR_BOS] = float("-inf")
                    raw_for_mass[MOTOR_EOS] = float("-inf")
                    if not allow_waits:
                        raw_for_mass[w500_id] = float("-inf")
                        raw_for_mass[w1s_id] = float("-inf")
                    for d_id in del_ids:
                        raw_for_mass[d_id] = float("-inf")
                    p_unmasked = F.softmax(raw_for_mass, dim=-1)
                    tgt_id_m = char_to_id(clean_text[cur_ptr])
                    p_tgt = float(p_unmasked[tgt_id_m].item())
                    # Cap total slip mass at realistic human ceiling (12%) while preserving learned rate
                    p_slip_mass = min(0.12, max(0.0, 1.0 - p_tgt))
                    slip_mask = allow_mask.clone()
                    slip_mask[tgt_id_m] = False
                    if not allow_waits:
                        slip_mask[w500_id] = False
                        slip_mask[w1s_id] = False
                    slip_weights = p_unmasked.masked_fill(~slip_mask, 0.0)
                    slip_sum = float(slip_weights.sum().item())
                    if slip_sum > 1e-12 and p_slip_mass > 1e-6:
                        proj_probs = torch.zeros_like(p_unmasked)
                        proj_probs[tgt_id_m] = 1.0 - p_slip_mass
                        proj_probs = proj_probs + slip_weights * (p_slip_mass / slip_sum)
                        logits = torch.log(proj_probs.clamp(min=1e-12))
                        logits = logits.masked_fill(~allow_mask, float("-inf"))
                    else:
                        logits = logits.masked_fill(~allow_mask, float("-inf"))
                else:
                    logits = logits.masked_fill(~allow_mask, float("-inf"))
            # Safety fallback if all allowed tokens had -inf log_prob
            if not torch.isfinite(logits).any():
                if cur_err > 0 and len(buf) > 0:
                    choice = del_ids[min(cur_err, len(buf), MICRO_MAX_DEL) - 1]
                elif cur_ptr < n_tgt:
                    choice = char_to_id(clean_text[cur_ptr])
                else:
                    choice = MOTOR_EOS
            else:
                probs = F.softmax(logits, dim=-1)
                if eff_top_p < 1.0:
                    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                    cum = torch.cumsum(sorted_probs, dim=-1)
                    cutoff = cum > eff_top_p
                    cutoff[0] = False
                    sorted_probs[cutoff] = 0.0
                    sorted_probs /= sorted_probs.sum().clamp(min=1e-9)
                    choice = int(sorted_idx[torch.multinomial(sorted_probs, 1)].item())
                else:
                    choice = int(torch.multinomial(probs, 1).item())

            if choice == MOTOR_EOS:
                break

            generated.append(choice)
            dec_in.append(choice)
            tok = ID_TO_MOTOR[choice]
            if tok.startswith("<DEL_"):
                d = int(tok[5:-1])
                del buf[-d:]
                recovery_cooldown = 2
            elif tok.startswith("<W_"):
                chars_since_pause = 0
            else:
                chars_since_pause += 1
                if recovery_cooldown > 0:
                    recovery_cooldown -= 1
                if choice == MOTOR_UNK and cur_ptr < n_tgt:
                    ch = clean_text[cur_ptr]
                    copied_chars[step] = ch
                    buf.append(ch)
                else:
                    buf.append(tok)

            # Incremental O(1) alignment update
            matched = 0
            limit = min(len(buf), n_tgt)
            while matched < limit and buf[matched] == clean_text[matched]:
                matched += 1
            ptr_idxs.append(matched)
            err_lens.append(min(MAX_ERR_BUCKETS - 1, len(buf) - matched))

        stream = tokens_to_micro_stream(generated, copied_chars=copied_chars)
        # Verify exact match; if budget expired mid-typo, append minimal deterministic fix so replay never corrupts
        if enforce_exact:
            cur_text = decode_v2(stream, trim=False)
            if cur_text != clean_text:
                matched = 0
                while matched < min(len(cur_text), len(clean_text)) and cur_text[matched] == clean_text[matched]:
                    matched += 1
                extra_del = len(cur_text) - matched
                rem = clean_text[matched:]
                fix_ops: list[tuple[str, str]] = []
                if extra_del > 0:
                    fix_ops.append(("DEL", str(extra_del)))
                if rem:
                    fix_ops.append(("TEXT", rem))
                stream = stream + serialize_v2(fix_ops)
        return stream


# ---------------------------------------------------------------------------
# Dataset & Trainer for MotorNet + WriterPersonaVAE
# ---------------------------------------------------------------------------

class MotorSegmentDataset(Dataset):
    """Extracts hundreds of thousands of real human linear typing segments from prepared Parquet."""

    def __init__(
        self,
        parquet_path: Path,
        latents: np.ndarray,
        *,
        max_segments: int = 0,
        no_waits: bool = False,
        seed: int = 42,
    ) -> None:
        from typr.rev_codec import decompose_no_wait_stream, strip_waits_with_targets

        rows = pq.read_table(parquet_path).to_pylist()
        assert len(rows) == len(latents)
        examples: list[tuple[str, str, np.ndarray]] = []

        for row, z in zip(rows, latents):
            if no_waits:
                no_wait, _ = strip_waits_with_targets(row["events_v2"])
                _, segs = decompose_no_wait_stream(no_wait)
            else:
                segs = decompose_v2(row["events_v2"]).micro_segments
            for seg in segs:
                if not seg.clean_text:
                    continue
                if len(seg.clean_text) >= MAX_TARGET_CHARS:
                    continue
                toks = micro_stream_to_tokens(seg.micro_stream)
                if len(toks) >= MAX_MOTOR_STEPS:
                    continue
                examples.append((seg.clean_text, seg.micro_stream, z))

        if max_segments and len(examples) > max_segments:
            rng = random.Random(seed)
            examples = rng.sample(examples, max_segments)
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        clean_text, micro_stream, z = self.examples[idx]
        src_ids = [char_to_id(ch) for ch in clean_text] + [MOTOR_EOS]
        tgt_ids = micro_stream_to_tokens(micro_stream)
        dec_in = [MOTOR_BOS] + tgt_ids[:-1]
        ptr_idx, err_len, _ = compute_alignment_features(clean_text, dec_in)
        return {
            "src_ids": src_ids,
            "dec_in": dec_in,
            "tgt_ids": tgt_ids,
            "ptr_idx": ptr_idx,
            "err_len": err_len,
            "z": z,
        }


def _snap_bucket(n: int, buckets: tuple[int, ...]) -> int:
    for b in buckets:
        if n <= b:
            return b
    return n


def collate_motor_batch(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    # Snap padded lengths to fixed power-of-two buckets so Apple MPS / torch.compile reuses compiled kernels!
    max_s = _snap_bucket(max(len(x["src_ids"]) for x in batch), (32, 64, 128))
    max_t = _snap_bucket(max(len(x["dec_in"]) for x in batch), (48, 96, 192))
    bsz = len(batch)

    src_ids = torch.full((bsz, max_s), MOTOR_PAD, dtype=torch.long)
    src_pad = torch.ones((bsz, max_s), dtype=torch.bool)
    dec_in = torch.full((bsz, max_t), MOTOR_PAD, dtype=torch.long)
    tgt_ids = torch.full((bsz, max_t), -100, dtype=torch.long)
    ptr_idx = torch.zeros((bsz, max_t), dtype=torch.long)
    err_len = torch.zeros((bsz, max_t), dtype=torch.long)
    zs = torch.stack([torch.tensor(x["z"], dtype=torch.float32) for x in batch])

    for i, x in enumerate(batch):
        sl = len(x["src_ids"])
        tl = len(x["dec_in"])
        src_ids[i, :sl] = torch.tensor(x["src_ids"], dtype=torch.long)
        src_pad[i, :sl] = False
        dec_in[i, :tl] = torch.tensor(x["dec_in"], dtype=torch.long)
        tgt_ids[i, :tl] = torch.tensor(x["tgt_ids"], dtype=torch.long)
        ptr_idx[i, :tl] = torch.tensor(x["ptr_idx"], dtype=torch.long)
        err_len[i, :tl] = torch.tensor(x["err_len"], dtype=torch.long)

    return {
        "src_ids": src_ids,
        "src_pad": src_pad,
        "dec_in": dec_in,
        "tgt_ids": tgt_ids,
        "ptr_idx": ptr_idx,
        "err_len": err_len,
        "z": zs,
    }


def save_motor_net(model: MotorNet, out_dir: Path, meta: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "vocab_size": model.vocab_size,
                "d_model": model.d_model,
                "n_heads": model.dec_layers[0].self_attn.num_heads,
                "n_enc_layers": len(model.encoder.layers),
                "n_dec_layers": len(model.dec_layers),
                "latent_dim": model.latent_dim,
            },
            "meta": meta,
        },
        out_dir / "motor_net.pt",
    )


def load_motor_net(path: Path, device: torch.device | str = "cpu") -> MotorNet:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = MotorNet(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model


def train_motor_and_persona(args: argparse.Namespace) -> Path:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = select_device(args.device)

    train_rows = pq.read_table(args.data_dir / "train.parquet").to_pylist()
    val_rows = pq.read_table(args.data_dir / "val.parquet").to_pylist()

    train_feats = np.stack([features_to_vector(json.loads(r["features_json"])) for r in train_rows])
    val_feats = np.stack([features_to_vector(json.loads(r["features_json"])) for r in val_rows])

    if args.reuse_persona_ckpt and args.reuse_persona_ckpt.is_file():
        print(f"[typr-motor] Reusing existing WriterPersonaVAE from {args.reuse_persona_ckpt} (shared z space)...")
        vae, _ = load_persona_vae(args.reuse_persona_ckpt, device="cpu")
        vae_metrics = {"reused_from": str(args.reuse_persona_ckpt)}
    else:
        print(f"[typr-motor] Training WriterPersonaVAE on {len(train_feats)} writers...")
        vae, vae_metrics = fit_persona_vae(train_feats, val_feats, latent_dim=args.latent_dim, seed=args.seed)
        print(f"[typr-motor] WriterPersonaVAE metrics: {json.dumps(vae_metrics)}")

    with torch.no_grad():
        train_z, _ = vae.encode(torch.tensor(train_feats, dtype=torch.float32))
        val_z, _ = vae.encode(torch.tensor(val_feats, dtype=torch.float32))
        train_z_np = train_z.numpy()
        val_z_np = val_z.numpy()

    save_persona_vae(vae, train_z_np, args.output_dir, vae_metrics)

    print(f"[typr-motor] Extracting character-level micro-segments (no_waits={args.no_waits})...")
    train_ds = MotorSegmentDataset(
        args.data_dir / "train.parquet",
        train_z_np,
        max_segments=args.max_segments,
        no_waits=args.no_waits,
        seed=args.seed,
    )
    val_ds = MotorSegmentDataset(
        args.data_dir / "val.parquet",
        val_z_np,
        max_segments=min(4000, args.max_segments or 4000),
        no_waits=args.no_waits,
        seed=args.seed,
    )
    print(f"[typr-motor] segments: train={len(train_ds):,}, val={len(val_ds):,}, device={device}")

    train_sampler = LengthBucketBatchSampler(
        [len(ex[0]) for ex in train_ds.examples], batch_size=args.batch_size, shuffle=True, seed=args.seed
    )
    val_sampler = LengthBucketBatchSampler(
        [len(ex[0]) for ex in val_ds.examples], batch_size=args.batch_size, shuffle=False, seed=args.seed
    )
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, collate_fn=collate_motor_batch, num_workers=0)
    val_loader = DataLoader(val_ds, batch_sampler=val_sampler, collate_fn=collate_motor_batch, num_workers=0)

    model = MotorNet(
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_enc_layers=args.n_enc_layers,
        n_dec_layers=args.n_dec_layers,
        latent_dim=args.latent_dim,
        dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[typr-motor] MotorNet params: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = args.max_steps if args.max_steps else args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=args.lr * 0.05)

    best_val = float("inf")
    step = 0
    t0 = time.time()
    use_amp = device.type == "cuda"
    amp_dtype = select_dtype(device) if use_amp else torch.float32

    with PreemptionGuard() as guard:
        for epoch in range(args.epochs):
            model.train()
            train_sampler.set_epoch(epoch)
            for batch in train_loader:
                src_ids = batch["src_ids"].to(device)
                src_pad = batch["src_pad"].to(device)
                dec_in = batch["dec_in"].to(device)
                tgt_ids = batch["tgt_ids"].to(device)
                ptr_idx = batch["ptr_idx"].to(device)
                err_len = batch["err_len"].to(device)
                z = batch["z"].to(device)

                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    log_probs = model(src_ids, src_pad, dec_in, ptr_idx, err_len, z)
                    per_tok = F.nll_loss(
                        log_probs.float().view(-1, model.vocab_size),
                        tgt_ids.view(-1),
                        ignore_index=-100,
                        reduction="none",
                    ).view_as(tgt_ids)
                    valid = tgt_ids != -100
                    weights = torch.ones_like(per_tok)
                    if args.recovery_loss_weight != 1.0:
                        weights = torch.where(err_len > 0, weights * args.recovery_loss_weight, weights)
                    if args.action_loss_weight != 1.0:
                        is_act = (tgt_ids >= MOTOR_TO_ID["<W_500>"]) & (tgt_ids <= MOTOR_TO_ID[f"<DEL_{MICRO_MAX_DEL}>"])
                        weights = torch.where(is_act, weights * args.action_loss_weight, weights)
                    weights = weights * valid.float()
                    loss = (per_tok * weights).sum() / weights.sum().clamp(min=1.0)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                scheduler.step()
                step += 1

                if step % args.log_every == 0 or step == 1:
                    print(
                        json.dumps(
                            {
                                "step": step,
                                "epoch": epoch + 1,
                                "train_nll": round(float(loss.item()), 4),
                                "elapsed_s": round(time.time() - t0, 1),
                            }
                        ),
                        flush=True,
                    )

                if guard.preempted:
                    save_motor_net(model, args.output_dir, {"best_val_nll": best_val, "step": step, "preempted": True})
                    sync_to_gcs(args.output_dir, args.gcs_uri)
                    return args.output_dir / "motor_net.pt"

                if args.max_steps and step >= args.max_steps:
                    break

            # Validation
            model.eval()
            val_loss_sum = 0.0
            val_toks = 0
            with torch.no_grad():
                for batch in val_loader:
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        log_probs = model(
                            batch["src_ids"].to(device),
                            batch["src_pad"].to(device),
                            batch["dec_in"].to(device),
                            batch["ptr_idx"].to(device),
                            batch["err_len"].to(device),
                            batch["z"].to(device),
                        )
                    tgt = batch["tgt_ids"].to(device)
                    n_tok = int((tgt != -100).sum().item())
                    val_loss_sum += float(
                        F.nll_loss(
                            log_probs.float().view(-1, model.vocab_size), tgt.view(-1), ignore_index=-100, reduction="sum"
                        ).item()
                    )
                    val_toks += n_tok
            val_nll = val_loss_sum / max(1, val_toks)
            print(f"[typr-motor] epoch={epoch+1} val_nll={val_nll:.4f} val_bpc={val_nll/math.log(2):.4f}", flush=True)
            if val_nll < best_val:
                best_val = val_nll
                save_motor_net(model, args.output_dir, {"best_val_nll": best_val, "step": step})
                sync_to_gcs(args.output_dir, args.gcs_uri)

            if args.max_steps and step >= args.max_steps:
                break

    return args.output_dir / "motor_net.pt"


def main() -> None:
    p = argparse.ArgumentParser(description="Train WriterPersonaVAE + custom char-level MotorNet.")
    p.add_argument("--data-dir", type=Path, default=Path("prepared"))
    p.add_argument("--output-dir", type=Path, default=Path("checkpoints/motor"))
    p.add_argument("--reuse-persona-ckpt", type=Path, default=None, help="Reuse existing WriterPersonaVAE to keep shared z space")
    p.add_argument("--no-waits", action="store_true", help="Strip waits from micro-segments (for TyprNet v4 TypoMotorNet + PauseNet)")
    p.add_argument("--recovery-loss-weight", type=float, default=1.0, help="Upweight loss on err_len > 0 backspace recovery steps")
    p.add_argument("--action-loss-weight", type=float, default=1.0, help="Upweight loss on <W_*> and <DEL_*> motor action tokens")
    p.add_argument("--latent-dim", type=int, default=16)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--n-enc-layers", type=int, default=3)
    p.add_argument("--n-dec-layers", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--max-segments", type=int, default=0)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--gcs-uri", type=str, default=None)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=20261125)
    args = p.parse_args()
    train_motor_and_persona(args)


if __name__ == "__main__":
    main()
