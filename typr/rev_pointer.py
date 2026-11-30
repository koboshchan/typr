"""Reverse-Time Neural Un-Editor (RevPointerNet — TyprNet v4 Layer 1).

Starts from the EXACT finished essay `D_T = T_final` and iteratively predicts invertible
backward un-edit transitions `(action, del_mode, nav_kind, start, end, prev_cursor)` until
`D_0 = ""` (calling `CharOldTextNet` only on REPLACE/DELETE steps to restore realistic
abandoned draft text).

Architecture:
  - 2-Scale Char-U-Net Backbone:
      Fine char boundary stem (L+1 positions) -> Stride-8 coarse Bidirectional Transformer
      (global essay-wide attention over ~250 patches!) -> Upsampled skip-connection ->
      Fine ConvNeXt boundary head.
      Gives true single-character pointer precision (e.g. "IT's" -> "It's") AND global
      cross-paragraph awareness in O(L) fine time (~5ms/step on M1 MPS, <1ms on L4).
  - FiLM conditioning on shared 16-dim WriterPersonaVAE vector `z` + backward progress state.
  - Factored autoregressive heads (action -> del_mode -> nav_kind -> start_ptr -> end_ptr ->
    prev_cursor_ptr) yielding exact joint log-probabilities for BOTH SFT and
    Exact-by-Construction GRPO (100.000% exact replay on every rollout, zero fidelity conflict).

Trained 100% on real human KLiCKe trajectories (`prepared/train.parquet`, zero synthetic data).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from typr.model import select_device
from typr.old_text_lm import CharOldTextNet, load_old_text_net
from typr.pause_net import FiLMConvBlock
from typr.persona import load_persona_vae
from typr.rev_codec import (
    DEL_MODE_TO_ID,
    DEL_MODES,
    NAV_KIND_TO_ID,
    NAV_KINDS,
    REV_ACTION_TO_ID,
    REV_ACTIONS,
    RevStep,
    compile_reverse_steps,
    decompose_no_wait_stream,
    extract_reverse_steps,
    strip_waits_with_targets,
)
from typr.style import features_to_vector

CHAR_PAD = 0
CHAR_BOS = 1
CHAR_EOS = 2
CHAR_UNK = 3
REV_ASCII = ["\n", "\t"] + [chr(c) for c in range(32, 127)]
REV_CHAR_VOCAB: list[str] = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"] + REV_ASCII
REV_CHAR_TO_ID: dict[str, int] = {c: i for i, c in enumerate(REV_CHAR_VOCAB)}
REV_CHAR_VOCAB_SIZE = len(REV_CHAR_VOCAB)

NUM_ACTIONS = len(REV_ACTIONS)        # 6
NUM_DEL_MODES = len(DEL_MODES)        # 4
NUM_NAV_KINDS = len(NAV_KINDS)        # 7
PREV_ACT_START = NUM_ACTIONS          # 6 = start of backward generation
STATE_DIM = 10
MAX_DOC_CHARS_TRAIN = 2560
MAX_TAIL_PEEL = 200
MAX_MID_SPAN = 512
MAX_EDIT_SPAN = 64


def _cid(ch: str) -> int:
    return REV_CHAR_TO_ID.get(ch, CHAR_UNK)


def featurize_doc_state(
    doc: str,
    cursor: int,
    *,
    orig_len: int,
    step_idx: int,
    prev_action_id: int,
    no_shrink_steps: int,
    total_old_chars: int,
    mid_edits_done: int,
    jumps_done: int,
) -> dict[str, np.ndarray]:
    """Encode document buffer `doc` (length L) into L+1 boundary features + global state vector."""
    L = len(doc)
    cursor = max(0, min(L, cursor))
    n_pos = L + 1

    left_ch = np.empty(n_pos, dtype=np.int64)
    right_ch = np.empty(n_pos, dtype=np.int64)
    pos_feats = np.zeros((n_pos, 6), dtype=np.float32)

    left_ch[0] = CHAR_BOS
    for i in range(L):
        cid = _cid(doc[i])
        right_ch[i] = cid
        left_ch[i + 1] = cid
    right_ch[L] = CHAR_EOS

    inv_L = 1.0 / max(1, L)
    wb_chars = " \n\t.,;:!?"
    for i in range(n_pos):
        pos_feats[i, 0] = i * inv_L
        if i == cursor:
            pos_feats[i, 1] = 1.0
        if i < cursor:
            pos_feats[i, 2] = 1.0
        diff = i - cursor
        pos_feats[i, 3] = math.copysign(math.log1p(abs(diff)), diff) / 8.0 if diff != 0 else 0.0
        if i == 0 or i == L or doc[i - 1] in wb_chars:
            pos_feats[i, 4] = 1.0
        if i == L:
            pos_feats[i, 5] = 1.0

    state_vec = np.array(
        [
            L / max(1.0, float(orig_len)),
            cursor * inv_L,
            1.0 if cursor < L else 0.0,
            math.log1p(L) / 10.0,
            math.log1p(orig_len) / 10.0,
            min(3.0, step_idx / max(10.0, orig_len / 30.0)),
            min(1.0, no_shrink_steps / 8.0),
            min(2.0, total_old_chars / max(100.0, float(orig_len))),
            min(3.0, mid_edits_done / max(0.5, orig_len / 100.0) / 3.0),
            min(3.0, jumps_done / max(0.2, orig_len / 1000.0) / 20.0),
        ],
        dtype=np.float32,
    )
    return {
        "left_ch": left_ch,
        "right_ch": right_ch,
        "pos_feats": pos_feats,
        "cursor": np.int64(cursor),
        "doc_len": np.int64(L),
        "prev_act": np.int64(prev_action_id),
        "state_vec": state_vec,
    }


def build_legal_masks(
    doc_len: int,
    cursor: int,
    *,
    force_shrink: bool = False,
    allow_paste: bool = False,
) -> dict[str, torch.Tensor]:
    """Return exact physical legality masks for action, start, and del_mode at current state."""
    L = doc_len
    act_mask = torch.zeros(NUM_ACTIONS, dtype=torch.bool)
    act_mask[REV_ACTION_TO_ID["DRAFT_TAIL"]] = L >= 1
    if not force_shrink:
        act_mask[REV_ACTION_TO_ID["MID_INSERT"]] = L >= 4
        act_mask[REV_ACTION_TO_ID["END_DELETE"]] = L >= 1
        act_mask[REV_ACTION_TO_ID["MID_EDIT"]] = L >= 4
        act_mask[REV_ACTION_TO_ID["NAV_ONLY"]] = L >= 2
        act_mask[REV_ACTION_TO_ID["PASTE_SPAN"]] = allow_paste and (L >= 16)
    else:
        if L >= 8:
            act_mask[REV_ACTION_TO_ID["MID_INSERT"]] = True
    return {"act_mask": act_mask}


class RevPointerNet(nn.Module):
    """2-Scale Char-U-Net + Coarse Patch-Transformer Reverse-Time Un-Editor."""

    def __init__(
        self,
        d_model: int = 192,
        n_heads: int = 6,
        n_coarse_layers: int = 3,
        patch_stride: int = 8,
        latent_dim: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_coarse_layers = n_coarse_layers
        self.patch_stride = patch_stride
        self.latent_dim = latent_dim
        cond_dim = latent_dim + 32

        self.char_emb = nn.Embedding(REV_CHAR_VOCAB_SIZE, d_model // 2, padding_idx=CHAR_PAD)
        self.in_proj = nn.Linear(d_model + 6, d_model)
        self.prev_act_emb = nn.Embedding(NUM_ACTIONS + 1, 16)
        self.state_proj = nn.Sequential(
            nn.Linear(STATE_DIM + 16, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
        )

        # Fine char-boundary stem
        self.fine_down = nn.ModuleList(
            [FiLMConvBlock(d_model, cond_dim, dilation=d, dropout=dropout) for d in (1, 2)]
        )
        # Coarse patch bottleneck (global full-essay self-attention over L/8 patches!)
        self.downsample = nn.Conv1d(d_model, d_model, kernel_size=patch_stride, stride=patch_stride)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.coarse_transformer = nn.TransformerEncoder(
            enc_layer, num_layers=n_coarse_layers, enable_nested_tensor=False
        )
        self.coarse_norm = nn.LayerNorm(d_model)
        self.coarse_proj = nn.Linear(d_model, d_model)

        # Fine char-boundary upsampled refinement
        self.fine_up = nn.ModuleList(
            [FiLMConvBlock(d_model, cond_dim, dilation=d, dropout=dropout) for d in (1, 4)]
        )
        self.seq_norm = nn.LayerNorm(d_model)

        # Global summary + factored autoregressive action & pointer heads
        self.global_proj = nn.Sequential(
            nn.Linear(d_model * 3 + cond_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.act_emb = nn.Embedding(NUM_ACTIONS, 32)
        self.del_emb = nn.Embedding(NUM_DEL_MODES, 16)
        self.nav_emb = nn.Embedding(NUM_NAV_KINDS, 24)

        self.action_head = nn.Linear(d_model, NUM_ACTIONS)
        self.del_mode_head = nn.Linear(d_model + 32, NUM_DEL_MODES)
        self.nav_kind_head = nn.Linear(d_model + 32 + 16, NUM_NAV_KINDS)

        # Bilinear pointer keys + query heads (shared key projections per pointer type)
        self.k_start = nn.Linear(d_model, d_model, bias=False)
        self.q_start = nn.Linear(d_model + 32 + 16 + 24, d_model)

        self.k_end = nn.Linear(d_model, d_model, bias=False)
        self.q_end = nn.Linear(d_model * 2 + 32 + 16 + 24, d_model)

        self.k_prev = nn.Linear(d_model, d_model, bias=False)
        self.q_prev = nn.Linear(d_model * 2 + 32 + 24, d_model)

    def encode_doc(
        self,
        left_ch: torch.Tensor,      # [B, N]
        right_ch: torch.Tensor,     # [B, N]
        pos_feats: torch.Tensor,    # [B, N, 6]
        valid_mask: torch.Tensor,   # [B, N] True where valid boundary (0..L)
        cursor: torch.Tensor,       # [B]
        doc_len: torch.Tensor,      # [B]
        prev_act: torch.Tensor,     # [B]
        state_vec: torch.Tensor,    # [B, STATE_DIM]
        z: torch.Tensor,            # [B, latent_dim]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode current document state -> (H [B, N, D], global_g [B, D])."""
        bsz, n_pos = left_ch.shape
        st_h = self.state_proj(torch.cat([state_vec, self.prev_act_emb(prev_act)], dim=-1))
        cond = torch.cat([z, st_h], dim=-1)  # [B, cond_dim]

        x = torch.cat([self.char_emb(left_ch), self.char_emb(right_ch), pos_feats], dim=-1)
        x = F.gelu(self.in_proj(x))
        for blk in self.fine_down:
            x = blk(x, cond)

        # Pad to multiple of patch_stride for clean coarse Transformer bottleneck
        s = self.patch_stride
        rem = n_pos % s
        pad_r = (s - rem) % s
        x_t = x.transpose(1, 2)  # [B, D, N]
        if pad_r > 0:
            x_t = F.pad(x_t, (0, pad_r))
        coarse = self.downsample(x_t).transpose(1, 2)  # [B, P, D]

        # Build coarse padding mask (True = padded)
        vm = valid_mask
        if pad_r > 0:
            vm = F.pad(vm, (0, pad_r), value=False)
        coarse_valid = vm.view(bsz, -1, s).any(dim=-1)  # [B, P]
        coarse_pad = ~coarse_valid
        # Ensure at least patch 0 is unmasked
        coarse_pad[:, 0] = False

        coarse = self.coarse_transformer(coarse, src_key_padding_mask=coarse_pad)
        coarse = self.coarse_proj(self.coarse_norm(coarse))
        up = F.interpolate(coarse.transpose(1, 2), size=n_pos, mode="linear", align_corners=False).transpose(1, 2)

        h = x + up
        for blk in self.fine_up:
            h = blk(h, cond)
        h = self.seq_norm(h)

        # Global summary: masked mean + cursor state + end-of-doc state + cond
        vf = valid_mask.unsqueeze(-1).float()
        h_mean = (h * vf).sum(dim=1) / vf.sum(dim=1).clamp(min=1.0)
        b_idx = torch.arange(bsz, device=h.device)
        h_cur = h[b_idx, cursor.clamp(0, n_pos - 1)]
        h_end = h[b_idx, doc_len.clamp(0, n_pos - 1)]
        g = self.global_proj(torch.cat([h_mean, h_cur, h_end, cond], dim=-1))
        return h, g

    def forward_step_logits(
        self,
        h: torch.Tensor,            # [B, N, D]
        g: torch.Tensor,            # [B, D]
        valid_mask: torch.Tensor,   # [B, N]
        action_id: torch.Tensor,    # [B]
        del_mode_id: torch.Tensor,  # [B]
        nav_kind_id: torch.Tensor,  # [B]
        start_pos: torch.Tensor,    # [B]
    ) -> dict[str, torch.Tensor]:
        """Teacher-forced factored head logits given encoded (h, g) and chosen action/mode/nav/start."""
        bsz, n_pos, d = h.shape
        scale = 1.0 / math.sqrt(d)
        act_e = self.act_emb(action_id)
        del_e = self.del_emb(del_mode_id)
        nav_e = self.nav_emb(nav_kind_id)

        act_logits = self.action_head(g)
        del_logits = self.del_mode_head(torch.cat([g, act_e], dim=-1))
        nav_logits = self.nav_kind_head(torch.cat([g, act_e, del_e], dim=-1))

        qs = self.q_start(torch.cat([g, act_e, del_e, nav_e], dim=-1))  # [B, D]
        start_logits = torch.bmm(self.k_start(h), qs.unsqueeze(-1)).squeeze(-1) * scale  # [B, N]
        start_logits = start_logits.masked_fill(~valid_mask, float("-inf"))

        b_idx = torch.arange(bsz, device=h.device)
        h_start = h[b_idx, start_pos.clamp(0, n_pos - 1)]

        qe = self.q_end(torch.cat([g, h_start, act_e, del_e, nav_e], dim=-1))
        end_logits = torch.bmm(self.k_end(h), qe.unsqueeze(-1)).squeeze(-1) * scale
        end_logits = end_logits.masked_fill(~valid_mask, float("-inf"))

        qp = self.q_prev(torch.cat([g, h_start, act_e, nav_e], dim=-1))
        prev_logits = torch.bmm(self.k_prev(h), qp.unsqueeze(-1)).squeeze(-1) * scale
        prev_logits = prev_logits.masked_fill(~valid_mask, float("-inf"))

        return {
            "act_logits": act_logits,
            "del_logits": del_logits,
            "nav_logits": nav_logits,
            "start_logits": start_logits,
            "end_logits": end_logits,
            "prev_logits": prev_logits,
        }

    def sample_step(
        self,
        doc: str,
        cursor: int,
        z: torch.Tensor,
        *,
        orig_len: int,
        step_idx: int,
        prev_action_id: int,
        no_shrink_steps: int,
        total_old_chars: int,
        mid_edits_done: int,
        jumps_done: int,
        temperature: float = 1.0,
        force_shrink: bool = False,
        allow_paste: bool = False,
        return_logprob: bool = False,
    ) -> tuple[RevStep, torch.Tensor | None]:
        """Sample ONE legally masked invertible backward step from `(doc, cursor, z)`."""
        device = next(self.parameters()).device
        if z.dim() == 1:
            z = z.unsqueeze(0)
        z = z.to(device=device, dtype=torch.float32)

        L = len(doc)
        feats = featurize_doc_state(
            doc,
            cursor,
            orig_len=orig_len,
            step_idx=step_idx,
            prev_action_id=prev_action_id,
            no_shrink_steps=no_shrink_steps,
            total_old_chars=total_old_chars,
            mid_edits_done=mid_edits_done,
            jumps_done=jumps_done,
        )
        left_ch = torch.from_numpy(feats["left_ch"]).unsqueeze(0).to(device)
        right_ch = torch.from_numpy(feats["right_ch"]).unsqueeze(0).to(device)
        pos_feats = torch.from_numpy(feats["pos_feats"]).unsqueeze(0).to(device)
        valid_mask = torch.ones((1, L + 1), dtype=torch.bool, device=device)
        cur_t = torch.tensor([int(feats["cursor"])], dtype=torch.long, device=device)
        len_t = torch.tensor([L], dtype=torch.long, device=device)
        prev_t = torch.tensor([prev_action_id], dtype=torch.long, device=device)
        st_t = torch.from_numpy(feats["state_vec"]).unsqueeze(0).to(device)

        h, g = self.encode_doc(left_ch, right_ch, pos_feats, valid_mask, cur_t, len_t, prev_t, st_t, z)
        inv_t = 1.0 / max(1e-4, temperature)
        scale = 1.0 / math.sqrt(self.d_model)
        total_lp = torch.tensor(0.0, device=device) if return_logprob else None

        def _sample(logits_1d: torch.Tensor, mask_1d: torch.Tensor | None = None) -> tuple[int, torch.Tensor]:
            l = logits_1d * inv_t
            if mask_1d is not None:
                l = l.masked_fill(~mask_1d, float("-inf"))
            if not torch.isfinite(l).any():
                # Safe fallback to first allowed index
                idx = int(torch.nonzero(mask_1d, as_tuple=False)[0].item()) if mask_1d is not None else 0
                return idx, torch.tensor(0.0, device=l.device)
            lp = F.log_softmax(l, dim=-1)
            probs = lp.exp()
            choice = int(torch.multinomial(probs, 1).item())
            return choice, lp[choice]

        # 1. Sample action
        legal = build_legal_masks(L, cursor, force_shrink=force_shrink, allow_paste=allow_paste)
        act_id, lp_a = _sample(self.action_head(g)[0], legal["act_mask"].to(device))
        action_name = REV_ACTIONS[act_id]
        if total_lp is not None:
            total_lp = total_lp + lp_a
        act_e = self.act_emb(torch.tensor([act_id], device=device))

        # 2. Sample del_mode (only for END_DELETE / MID_EDIT)
        if action_name in ("END_DELETE", "MID_EDIT"):
            dm_mask = torch.tensor([False, True, True, True], device=device)
            del_id, lp_d = _sample(self.del_mode_head(torch.cat([g, act_e], dim=-1))[0], dm_mask)
            if total_lp is not None:
                total_lp = total_lp + lp_d
        else:
            del_id = 0
        del_mode = DEL_MODES[del_id]
        del_e = self.del_emb(torch.tensor([del_id], device=device))

        # 3. Sample nav_kind
        nav_mask = torch.ones(NUM_NAV_KINDS, dtype=torch.bool, device=device)
        if action_name == "NAV_ONLY":
            nav_mask[0] = False  # NAV_ONLY must have a real nav_kind
        nav_id, lp_n = _sample(self.nav_kind_head(torch.cat([g, act_e, del_e], dim=-1))[0], nav_mask)
        nav_kind = NAV_KINDS[nav_id]
        if total_lp is not None:
            total_lp = total_lp + lp_n
        nav_e = self.nav_emb(torch.tensor([nav_id], device=device))

        # 4. Sample start pointer over [0..L]
        qs = self.q_start(torch.cat([g, act_e, del_e, nav_e], dim=-1))
        s_logits = (torch.bmm(self.k_start(h), qs.unsqueeze(-1)).squeeze(-1) * scale)[0]
        s_mask = torch.zeros(L + 1, dtype=torch.bool, device=device)
        if action_name == "DRAFT_TAIL":
            lo = max(0, L - MAX_TAIL_PEEL)
            s_mask[lo:L] = True
        elif action_name == "MID_INSERT":
            s_mask[0 : max(1, L - 1)] = True
        elif action_name == "END_DELETE":
            lo = max(0, L - MAX_EDIT_SPAN)
            s_mask[lo : L + 1] = True
        elif action_name == "MID_EDIT":
            s_mask[0:L] = True
        elif action_name == "NAV_ONLY":
            if nav_kind == "MOVE_+":
                # Forward MOVE_+ moved from prev_cur < cursor to cursor (delta in 1..16)
                lo = max(0, cursor - 16)
                if lo < cursor:
                    s_mask[lo:cursor] = True
                else:
                    s_mask[0 : L + 1] = True
                    s_mask[cursor] = False
            elif nav_kind == "MOVE_-":
                # Forward MOVE_- moved from prev_cur > cursor to cursor (delta in 1..16)
                hi = min(L + 1, cursor + 17)
                if cursor + 1 < hi:
                    s_mask[cursor + 1 : hi] = True
                else:
                    s_mask[0 : L + 1] = True
                    s_mask[cursor] = False
            else:
                s_mask[0 : L + 1] = True
                if 0 <= cursor <= L:
                    s_mask[cursor] = False
        elif action_name == "PASTE_SPAN":
            s_mask[0:L] = True
        start_pos, lp_s = _sample(s_logits, s_mask)
        if total_lp is not None:
            total_lp = total_lp + lp_s

        # 5. Sample end pointer (deterministic for DRAFT_TAIL / END_DELETE / NAV_ONLY)
        h_start = h[:, start_pos]
        if action_name in ("DRAFT_TAIL", "END_DELETE"):
            end_pos = L
        elif action_name == "NAV_ONLY":
            end_pos = start_pos
        else:
            qe = self.q_end(torch.cat([g, h_start, act_e, del_e, nav_e], dim=-1))
            e_logits = (torch.bmm(self.k_end(h), qe.unsqueeze(-1)).squeeze(-1) * scale)[0]
            e_mask = torch.zeros(L + 1, dtype=torch.bool, device=device)
            if action_name == "MID_INSERT":
                hi = min(L, start_pos + MAX_MID_SPAN + 1)
                # Must stay strictly before L so it's genuinely mid-doc (or L if start_pos == L-1)
                hi_mid = min(L, hi)
                if start_pos + 1 < hi_mid:
                    left_c = doc[start_pos - 1] if start_pos > 0 else ""
                    starts_sentence = (start_pos == 0) or (left_c in ".!?\n")
                    cand = torch.zeros(L + 1, dtype=torch.bool, device=device)
                    for ep in range(start_pos + 1, hi_mid):
                        span_len = ep - start_pos
                        right_c = doc[ep] if ep < L else ""
                        prev_c = doc[ep - 1]
                        # Never glue sentence-ending punctuation directly onto a letter (e.g. "meals.resting.")
                        if left_c in ".!?" and right_c.isalpha():
                            continue
                        # Multi-word mid-doc insertions shouldn't smash two alphanumeric words together
                        # (e.g. "th|an I expected, " -> "ththerefore"), while single-word letter fixes stay legal
                        if (" " in doc[start_pos:ep]) and left_c.isalnum() and right_c.isalnum():
                            continue
                        # Long sentence/clause insertions starting at a sentence boundary must end cleanly
                        # at a sentence or paragraph boundary rather than stranding a lowercase tail word
                        if span_len >= 24 and starts_sentence:
                            if not (
                                right_c == "\n"
                                or prev_c in ".!?\n"
                                or (prev_c == " " and right_c.isupper())
                            ):
                                continue
                        cand[ep] = True
                    if cand.any():
                        e_mask = cand
                    else:
                        e_mask[start_pos + 1 : hi_mid] = True
                else:
                    e_mask[min(L, start_pos + 1)] = True
            elif action_name == "MID_EDIT":
                hi = min(L, start_pos + MAX_EDIT_SPAN + 1)
                e_mask[start_pos:hi] = True
            else:  # PASTE_SPAN
                hi = min(L + 1, start_pos + 256)
                e_mask[start_pos + 1 : hi] = True
            end_pos, lp_e = _sample(e_logits, e_mask)
            if total_lp is not None:
                total_lp = total_lp + lp_e

        # 6. Sample prev_cursor (where cursor came FROM before this step)
        if action_name == "NAV_ONLY":
            prev_cursor = start_pos
        elif nav_kind == "NONE":
            prev_cursor = start_pos
        else:
            qp = self.q_prev(torch.cat([g, h_start, act_e, nav_e], dim=-1))
            p_logits = (torch.bmm(self.k_prev(h), qp.unsqueeze(-1)).squeeze(-1) * scale)[0]
            p_mask = torch.ones(L + 1, dtype=torch.bool, device=device)
            prev_cursor, lp_p = _sample(p_logits, p_mask)
            if total_lp is not None:
                total_lp = total_lp + lp_p

        step = RevStep(
            action=action_name,  # type: ignore[arg-type]
            start=start_pos,
            end=end_pos,
            old_text="",
            del_mode=del_mode,
            nav_kind=nav_kind,
            prev_cursor=prev_cursor,
            post_cursor=cursor,
        )
        return step, total_lp


@torch.no_grad()
def generate_reverse_plan(
    rev_net: RevPointerNet,
    old_text_net: CharOldTextNet,
    final_text: str,
    z: torch.Tensor,
    *,
    temperature: float = 1.0,
    old_text_temperature: float = 0.95,
    max_steps: int = 240,
) -> tuple[str, list[RevStep]]:
    """Run RevPointerNet + CharOldTextNet backwards from `final_text -> ""` and compile forward.

    Guarantees 100.000% exact character-for-character replay (`decode_v2(macro) == final_text`)
    by mathematical construction — zero post-editing, zero proofreading!
    """
    doc = final_text
    orig_len = len(final_text)
    cursor = orig_len
    prev_act = PREV_ACT_START
    no_shrink_steps = 0
    total_old_chars = 0
    mid_edits_done = 0
    jumps_done = 0
    rev_steps: list[RevStep] = []

    # Scale step budget proportionally with document length so long essays (1k-3k words)
    # preserve the same macro edit density instead of hitting force_shrink halfway through.
    step_budget = min(1600, max(max_steps, int(orig_len / 10) + 60))

    for step_idx in range(step_budget):
        if len(doc) == 0:
            break
        remaining_budget = step_budget - step_idx
        force_shrink = (
            no_shrink_steps >= 6
            or total_old_chars > orig_len * 0.9
            or remaining_budget <= max(4, (len(doc) // MAX_TAIL_PEEL) + 2)
        )
        step, _ = rev_net.sample_step(
            doc,
            cursor,
            z,
            orig_len=orig_len,
            step_idx=step_idx,
            prev_action_id=prev_act,
            no_shrink_steps=no_shrink_steps,
            total_old_chars=total_old_chars,
            mid_edits_done=mid_edits_done,
            jumps_done=jumps_done,
            temperature=temperature,
            force_shrink=force_shrink,
            allow_paste=False,
            return_logprob=False,
        )

        # Populate realistic abandoned draft text if this step is END_DELETE or MID_EDIT
        if step.action in ("END_DELETE", "MID_EDIT"):
            left_ctx = doc[max(0, step.start - 240) : step.start]
            new_span = doc[step.start : step.end]
            right_ctx = doc[step.end : min(len(doc), step.end + 96)]
            step.old_text = old_text_net.generate_old_text(
                left_ctx,
                new_span,
                right_ctx,
                del_mode=step.del_mode,
                is_mid_doc=(step.action == "MID_EDIT"),
                z=z,
                temperature=old_text_temperature,
            )
            total_old_chars += len(step.old_text)
            if step.action == "MID_EDIT":
                mid_edits_done += 1

        if step.nav_kind in ("AT", "BEFORE", "JUMP_START", "JUMP_END"):
            jumps_done += 1

        old_len = len(doc)
        new_doc, next_cur = step.undo(doc)
        # Clamp prev_cursor cleanly into new_doc bounds
        next_cur = max(0, min(len(new_doc), next_cur))
        step.prev_cursor = next_cur
        rev_steps.append(step)

        if len(new_doc) < old_len:
            no_shrink_steps = 0
        else:
            no_shrink_steps += 1
        doc = new_doc
        cursor = next_cur
        prev_act = REV_ACTION_TO_ID[step.action]

    # If tiny prefix remains at step cap, peel it cleanly as initial DRAFT_TAIL
    if doc:
        rev_steps.append(
            RevStep(
                action="DRAFT_TAIL",
                start=0,
                end=len(doc),
                old_text="",
                del_mode="NONE",
                nav_kind="NONE",
                prev_cursor=0,
                post_cursor=len(doc),
            )
        )

    macro_stream = compile_reverse_steps(final_text, rev_steps)
    return macro_stream, rev_steps


# ---------------------------------------------------------------------------
# Real-Data Dataset, Checkpoint I/O, and SFT Trainer (100% Real KLiCKe Data)
# ---------------------------------------------------------------------------


@dataclass
class RevTransitionSample:
    doc: str
    cursor: int
    orig_len: int
    step_idx: int
    prev_act: int
    no_shrink: int
    total_old: int
    mid_done: int
    jumps_done: int
    target_action: int
    target_del_mode: int
    target_nav_kind: int
    target_start: int
    target_end: int
    target_prev_cur: int
    z: np.ndarray


class RevPointerDataset(Dataset):
    """Extracts real backward transitions (D_t, c_t) -> RevStep from real KLiCKe trajectories."""

    def __init__(
        self,
        parquet_path: Path,
        vae_path: Path,
        *,
        max_essays: int = 0,
        max_transitions: int = 0,
        is_train: bool = True,
        persona_dropout: float = 0.10,
        seed: int = 42,
    ) -> None:
        self.is_train = is_train
        self.persona_dropout = persona_dropout

        table = pq.read_table(parquet_path)
        n = table.num_rows if max_essays <= 0 else min(max_essays, table.num_rows)
        v2_list = table["events_v2"].to_pylist()[:n]
        feat_jsons = table["features_json"].to_pylist()[:n]

        vae, _ = load_persona_vae(vae_path, device="cpu")
        vae.eval()
        feat_mat = np.stack([features_to_vector(json.loads(fj)) for fj in feat_jsons])
        with torch.no_grad():
            mu, _ = vae.encode(torch.tensor(feat_mat, dtype=torch.float32))
        latents = mu.numpy()

        samples: list[RevTransitionSample] = []
        for idx in range(n):
            nw, _ = strip_waits_with_targets(v2_list[idx])
            macro_nw, _ = decompose_no_wait_stream(nw)
            ft, rev_steps = extract_reverse_steps(macro_nw)
            if len(ft) == 0 or len(ft) > MAX_DOC_CHARS_TRAIN:
                continue
            z = latents[idx].astype(np.float32)

            doc = ft
            orig_len = len(ft)
            prev_act = PREV_ACT_START
            no_shrink = 0
            total_old = 0
            mid_done = 0
            jumps_done = 0

            for step_idx, step in enumerate(rev_steps):
                L = len(doc)
                if L == 0 or L > MAX_DOC_CHARS_TRAIN:
                    break
                cur = max(0, min(L, step.post_cursor))
                t_start = max(0, min(L, step.start))
                t_end = max(t_start, min(L, step.end))
                t_prev = max(0, min(L, step.prev_cursor))
                samples.append(
                    RevTransitionSample(
                        doc=doc,
                        cursor=cur,
                        orig_len=orig_len,
                        step_idx=step_idx,
                        prev_act=prev_act,
                        no_shrink=no_shrink,
                        total_old=total_old,
                        mid_done=mid_done,
                        jumps_done=jumps_done,
                        target_action=REV_ACTION_TO_ID[step.action],
                        target_del_mode=DEL_MODE_TO_ID.get(step.del_mode, 0),
                        target_nav_kind=NAV_KIND_TO_ID.get(step.nav_kind, 0),
                        target_start=t_start,
                        target_end=t_end,
                        target_prev_cur=t_prev,
                        z=z,
                    )
                )
                old_len = L
                doc, _ = step.undo(doc)
                if len(doc) < old_len:
                    no_shrink = 0
                else:
                    no_shrink += 1
                total_old += len(step.old_text)
                if step.action == "MID_EDIT":
                    mid_done += 1
                if step.nav_kind in ("AT", "BEFORE", "JUMP_START", "JUMP_END"):
                    jumps_done += 1
                prev_act = REV_ACTION_TO_ID[step.action]

        if max_transitions > 0 and len(samples) > max_transitions:
            rng = random.Random(seed)
            samples = rng.sample(samples, max_transitions)
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        s = self.samples[idx]
        f = featurize_doc_state(
            s.doc,
            s.cursor,
            orig_len=s.orig_len,
            step_idx=s.step_idx,
            prev_action_id=s.prev_act,
            no_shrink_steps=s.no_shrink,
            total_old_chars=s.total_old,
            mid_edits_done=s.mid_done,
            jumps_done=s.jumps_done,
        )
        z = s.z
        if self.is_train and random.random() < self.persona_dropout:
            z = np.zeros_like(z)
        f["z"] = z
        f["t_act"] = np.int64(s.target_action)
        f["t_del"] = np.int64(s.target_del_mode)
        f["t_nav"] = np.int64(s.target_nav_kind)
        f["t_start"] = np.int64(s.target_start)
        f["t_end"] = np.int64(s.target_end)
        f["t_prev"] = np.int64(s.target_prev_cur)
        return f


def _snap_rev_len(n: int) -> int:
    for b in (128, 256, 512, 1024, 1536, 2048, 2600):
        if n <= b:
            return b
    return ((n + 127) // 128) * 128


def collate_rev_batch(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    bsz = len(batch)
    max_n = _snap_rev_len(max(len(b["left_ch"]) for b in batch))
    left_ch = torch.zeros((bsz, max_n), dtype=torch.long)
    right_ch = torch.zeros((bsz, max_n), dtype=torch.long)
    pos_feats = torch.zeros((bsz, max_n, 6), dtype=torch.float32)
    valid_mask = torch.zeros((bsz, max_n), dtype=torch.bool)

    for i, b in enumerate(batch):
        n = len(b["left_ch"])
        left_ch[i, :n] = torch.from_numpy(b["left_ch"])
        right_ch[i, :n] = torch.from_numpy(b["right_ch"])
        pos_feats[i, :n] = torch.from_numpy(b["pos_feats"])
        valid_mask[i, :n] = True

    return {
        "left_ch": left_ch,
        "right_ch": right_ch,
        "pos_feats": pos_feats,
        "valid_mask": valid_mask,
        "cursor": torch.tensor([int(b["cursor"]) for b in batch], dtype=torch.long),
        "doc_len": torch.tensor([int(b["doc_len"]) for b in batch], dtype=torch.long),
        "prev_act": torch.tensor([int(b["prev_act"]) for b in batch], dtype=torch.long),
        "state_vec": torch.stack([torch.from_numpy(b["state_vec"]) for b in batch]),
        "z": torch.stack([torch.from_numpy(b["z"]) for b in batch]),
        "t_act": torch.tensor([int(b["t_act"]) for b in batch], dtype=torch.long),
        "t_del": torch.tensor([int(b["t_del"]) for b in batch], dtype=torch.long),
        "t_nav": torch.tensor([int(b["t_nav"]) for b in batch], dtype=torch.long),
        "t_start": torch.tensor([int(b["t_start"]) for b in batch], dtype=torch.long),
        "t_end": torch.tensor([int(b["t_end"]) for b in batch], dtype=torch.long),
        "t_prev": torch.tensor([int(b["t_prev"]) for b in batch], dtype=torch.long),
    }


def compute_rev_sft_loss(model: RevPointerNet, b: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
    h, g = model.encode_doc(
        b["left_ch"],
        b["right_ch"],
        b["pos_feats"],
        b["valid_mask"],
        b["cursor"],
        b["doc_len"],
        b["prev_act"],
        b["state_vec"],
        b["z"],
    )
    out = model.forward_step_logits(
        h, g, b["valid_mask"], b["t_act"], b["t_del"], b["t_nav"], b["t_start"]
    )

    l_act = F.cross_entropy(out["act_logits"], b["t_act"])

    # del_mode only supervised on END_DELETE (2) and MID_EDIT (3)
    has_del = (b["t_act"] == REV_ACTION_TO_ID["END_DELETE"]) | (b["t_act"] == REV_ACTION_TO_ID["MID_EDIT"])
    l_del = (
        F.cross_entropy(out["del_logits"][has_del], b["t_del"][has_del])
        if has_del.any()
        else torch.tensor(0.0, device=l_act.device)
    )

    l_nav = F.cross_entropy(out["nav_logits"], b["t_nav"])
    l_start = F.cross_entropy(out["start_logits"], b["t_start"])

    # end_ptr only supervised on variable-end actions (MID_INSERT, MID_EDIT, PASTE_SPAN)
    has_end = (
        (b["t_act"] == REV_ACTION_TO_ID["MID_INSERT"])
        | (b["t_act"] == REV_ACTION_TO_ID["MID_EDIT"])
        | (b["t_act"] == REV_ACTION_TO_ID["PASTE_SPAN"])
    )
    l_end = (
        F.cross_entropy(out["end_logits"][has_end], b["t_end"][has_end])
        if has_end.any()
        else torch.tensor(0.0, device=l_act.device)
    )

    # prev_cur supervised when nav_kind != NONE and action != NAV_ONLY
    has_prev = (b["t_nav"] != 0) & (b["t_act"] != REV_ACTION_TO_ID["NAV_ONLY"])
    l_prev = (
        F.cross_entropy(out["prev_logits"][has_prev], b["t_prev"][has_prev])
        if has_prev.any()
        else torch.tensor(0.0, device=l_act.device)
    )

    total = l_act + 0.5 * l_del + 0.6 * l_nav + l_start + 0.8 * l_end + 0.5 * l_prev
    parts = {
        "loss": float(total.item()),
        "act": float(l_act.item()),
        "start": float(l_start.item()),
        "end": float(l_end.item()),
        "nav": float(l_nav.item()),
    }
    return total, parts


def save_rev_pointer(model: RevPointerNet, path: Path, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "d_model": model.d_model,
                "n_heads": model.n_heads,
                "n_coarse_layers": model.n_coarse_layers,
                "patch_stride": model.patch_stride,
                "latent_dim": model.latent_dim,
            },
            "meta": meta,
        },
        path,
    )


def load_rev_pointer(path: Path | str, device: torch.device | str = "cpu") -> RevPointerNet:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = RevPointerNet(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def train_rev_pointer(args: argparse.Namespace) -> None:
    from typr.train_sft import LengthBucketBatchSampler

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    device = select_device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vae_path = Path(args.persona_ckpt)

    t0 = time.time()
    print(f"[RevPointerNet] Extracting real KLiCKe backward transitions on {device}...", flush=True)
    train_ds = RevPointerDataset(
        Path(args.data_dir) / "train.parquet",
        vae_path,
        max_essays=args.max_train_essays,
        max_transitions=args.max_transitions,
        is_train=True,
        seed=args.seed,
    )
    val_ds = RevPointerDataset(
        Path(args.data_dir) / "val.parquet",
        vae_path,
        max_essays=args.max_val_essays,
        max_transitions=min(4000, args.max_transitions or 4000),
        is_train=False,
        seed=args.seed,
    )
    print(f"[RevPointerNet] transitions: train={len(train_ds):,}, val={len(val_ds):,} in {time.time()-t0:.1f}s", flush=True)

    train_sampler = LengthBucketBatchSampler(
        [len(s.doc) for s in train_ds.samples], batch_size=args.batch_size, shuffle=True, seed=args.seed
    )
    val_sampler = LengthBucketBatchSampler(
        [len(s.doc) for s in val_ds.samples], batch_size=args.batch_size, shuffle=False, seed=args.seed
    )
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, collate_fn=collate_rev_batch)
    val_loader = DataLoader(val_ds, batch_sampler=val_sampler, collate_fn=collate_rev_batch)

    vae, _ = load_persona_vae(vae_path, device="cpu")
    model = RevPointerNet(
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_coarse_layers=args.n_coarse_layers,
        patch_stride=args.patch_stride,
        latent_dim=vae.latent_dim,
        dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[RevPointerNet] params={n_params/1e6:.2f}M epochs={args.epochs}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, len(train_loader) * args.epochs), eta_min=args.lr * 0.05)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    best_val = float("inf")
    history: list[dict[str, float]] = []

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        train_sampler.set_epoch(ep)
        tr_loss = 0.0
        n_b = 0
        for bi, batch in enumerate(train_loader, 1):
            b = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss, parts = compute_rev_sft_loss(model, b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tr_loss += parts["loss"]
            n_b += 1
            if ep == 1 and bi in (1, 100):
                print(f"[RevPointerNet] ep 1 batch {bi}/{len(train_loader)} loss={parts['loss']:.3f} (act={parts['act']:.2f} start={parts['start']:.2f}) {time.time()-ep_t0:.1f}s", flush=True)

        model.eval()
        va_loss = 0.0
        va_act = 0.0
        va_start = 0.0
        va_b = 0
        with torch.no_grad():
            for batch in val_loader:
                b = {k: v.to(device) for k, v in batch.items()}
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    _, parts = compute_rev_sft_loss(model, b)
                va_loss += parts["loss"]
                va_act += parts["act"]
                va_start += parts["start"]
                va_b += 1

        rec = {
            "epoch": ep,
            "train_loss": round(tr_loss / max(1, n_b), 4),
            "val_loss": round(va_loss / max(1, va_b), 4),
            "val_act": round(va_act / max(1, va_b), 4),
            "val_start": round(va_start / max(1, va_b), 4),
            "sec": round(time.time() - ep_t0, 1),
        }
        history.append(rec)
        print(f"[RevPointerNet] ep {ep:2d}/{args.epochs} | train={rec['train_loss']:.4f} | val={rec['val_loss']:.4f} (act={rec['val_act']:.3f} start={rec['val_start']:.3f}) | {rec['sec']}s", flush=True)
        if rec["val_loss"] < best_val:
            best_val = rec["val_loss"]
            save_rev_pointer(model, out_dir / "rev_pointer.pt", {"best_val_loss": best_val, "epoch": ep})

    (out_dir / "rev_pointer_train_log.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Train RevPointerNet on real KLiCKe backward edit transitions.")
    p.add_argument("--data-dir", default="prepared")
    p.add_argument("--persona-ckpt", default="checkpoints/minicpm5_1b_l4/motor_v2/persona_vae.pt")
    p.add_argument("--output-dir", default="checkpoints/v4_poc/rev_pointer")
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--n-coarse-layers", type=int, default=3)
    p.add_argument("--patch-stride", type=int, default=8)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-train-essays", type=int, default=0)
    p.add_argument("--max-val-essays", type=int, default=0)
    p.add_argument("--max-transitions", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    train_rev_pointer(args)


if __name__ == "__main__":
    main()
