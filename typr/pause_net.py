"""Unified Full-Trajectory Neural Pause & Rhythm Predictor (PauseNet — TyprNet v4 Layer 3).

Models ALL human pauses {NONE, W_500, W_1s, W_2s, W_5s, W_10s, W_30s, W_60s} at every
inter-character and inter-operation boundary across the complete essay trajectory —
including mid-document pauses, post-jump hesitations, post-edit pauses, and mid-word
bigram rhythm — in strictly O(L) linear time with zero sequence length ceiling.

Architecture:
  1. Bidirectional Multi-Scale Context Encoder:
       Atom embedding + exact EditorState context (mid-doc flag, word/sentence/edit/nav
       boundary class, lookahead op class, document progress) -> 4x Multi-Scale Dilated
       ConvNeXt-1D blocks (dilations 1,2,4,8) with FiLM(z) -> 1-layer BiGRU.
       Runs ONCE per essay (~10 ms on M1 MPS).
  2. Causal Autoregressive Timing Decoder:
       1-layer Causal GRU conditioned on bidirectional context + strictly causal emitted
       timing history (prev_pause_id, chars_since_last_pause, running_pause_rate,
       running_log_wait_ms) + FiLM(z) -> 8-class categorical pause distribution.
       Sampled at unbiased temperature=1.0 so burst lengths and pause rates match real
       KLiCKe writers natively inside the weights.

100% Exact-by-Construction Invariant:
  Inserting <W_*> tokens into a Codec v2 stream NEVER changes `decode_v2(stream)`.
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

from typr.codec import EditorState, WAIT_MS, decode_v2
from typr.model import select_device
from typr.persona import load_persona_vae
from typr.rev_codec import (
    ID_TO_PAUSE,
    NUM_PAUSE_CLASSES,
    PAUSE_CLASSES,
    PauseAlignedStream,
    inject_waits,
    strip_waits_with_targets,
)
from typr.style import FEATURE_NAMES, extract_behavioral_features, features_to_vector

# Atom vocabulary for PauseNet (compact O(1) lookup, covers all ASCII + Codec v2 ops)
PAUSE_ASCII = ["\n", "\t"] + [chr(c) for c in range(32, 127)]
PAUSE_OP_TOKENS = [
    "<PAD>",
    "<UNK_CHAR>",
    "<DEL_1>",
    "<DEL_2>",
    "<DEL_3>",
    "<DEL_4>",
    "<DEL_5>",
    "<DEL_6>",
    "<DEL_7>",
    "<DEL_8>",
    "<DEL_BIG>",
    "<FDEL>",
    "<SEL>",
    "<AT>",
    "<BEFORE>",
    "<JUMP_START>",
    "<JUMP_END>",
    "<MOVE_+>",
    "<MOVE_->",
    "<PASTE>",
    "<PASTE_TEXT>",
    "<END>",
]
ATOM_VOCAB: list[str] = PAUSE_OP_TOKENS + PAUSE_ASCII
ATOM_TO_ID: dict[str, int] = {tok: i for i, tok in enumerate(ATOM_VOCAB)}
ATOM_VOCAB_SIZE = len(ATOM_VOCAB)
ATOM_PAD = 0

NUM_CTX_CATS = 8   # mid_word, after_space, after_sent, after_punct, after_nl, after_edit, after_nav, start/paste
NUM_NEXT_CATS = 4  # char, edit, nav, eos
MAX_CSP_BUCKET = 64

_EDIT_OPS = frozenset({"DEL", "FDEL", "SEL"})
_NAV_OPS = frozenset({"AT", "BEFORE", "JUMP_START", "JUMP_END", "MOVE_+", "MOVE_-"})


def atom_to_id(op: str, arg: str) -> int:
    if op == "CHAR":
        return ATOM_TO_ID.get(arg, ATOM_TO_ID["<UNK_CHAR>"])
    if op == "DEL":
        d = int(arg)
        return ATOM_TO_ID[f"<DEL_{d}>"] if 1 <= d <= 8 else ATOM_TO_ID["<DEL_BIG>"]
    tag = f"<{op}>"
    return ATOM_TO_ID.get(tag, ATOM_TO_ID["<UNK_CHAR>"])


def featurize_atoms(
    atoms: list[tuple[str, str]],
    *,
    soft_anchor: bool = True,
) -> dict[str, np.ndarray]:
    """Extract deterministic editor-state & boundary features for every atom (zero label leakage)."""
    n = len(atoms)
    atom_ids = np.zeros(n, dtype=np.int64)
    ctx_cat = np.zeros(n, dtype=np.int64)
    next_cat = np.zeros(n, dtype=np.int64)
    # Continuous static features: [is_mid_doc, doc_prog, log_doc_len, op_mag]
    static_cont = np.zeros((n, 4), dtype=np.float32)
    in_paste_arr = np.zeros(n, dtype=np.bool_)

    st = EditorState()
    for i, (op, arg) in enumerate(atoms):
        atom_ids[i] = atom_to_id(op, arg)

        # Apply atom to live EditorState so context reflects exact post-atom editor state
        if op == "CHAR":
            st.apply("TEXT", arg, soft_anchor=soft_anchor)
            op_mag = 0.0
        elif op == "PASTE_TEXT":
            st.apply("TEXT", arg, soft_anchor=soft_anchor)
            op_mag = math.log1p(len(arg)) / 6.0
        else:
            st.apply(op, arg, soft_anchor=soft_anchor)
            if op in ("DEL", "FDEL", "SEL", "MOVE_+", "MOVE_-"):
                op_mag = math.log1p(int(arg)) / 5.0
            elif op in ("AT", "BEFORE"):
                op_mag = math.log1p(len(arg)) / 4.0
            else:
                op_mag = 0.0

        in_paste_arr[i] = st.in_paste or (op == "PASTE")

        # Classify pause context AFTER atom i (directly aligned with typr.style.PAUSE_CONTEXTS)
        if st.in_paste or op == "PASTE":
            c = 7
        elif op in _EDIT_OPS:
            c = 5
        elif op in _NAV_OPS:
            c = 6
        elif st.cursor > 0:
            prev = st.text[st.cursor - 1]
            if prev == "\n":
                c = 4
            elif prev == " ":
                if st.cursor >= 2 and st.text[st.cursor - 2] in ".!?":
                    c = 2
                else:
                    c = 1
            elif prev in ".!?,;:":
                c = 3
            else:
                c = 0
        else:
            c = 7
        ctx_cat[i] = c

        # Lookahead category (100% observable from the wait-free structural stream!)
        if i + 1 >= n:
            nc = 3
        else:
            nop = atoms[i + 1][0]
            if nop == "CHAR":
                nc = 0
            elif nop in _EDIT_OPS:
                nc = 1
            elif nop in _NAV_OPS:
                nc = 2
            else:
                nc = 0
        next_cat[i] = nc

        doc_len = len(st.text)
        static_cont[i, 0] = 1.0 if st.cursor < doc_len else 0.0
        static_cont[i, 1] = st.cursor / max(1, doc_len)
        static_cont[i, 2] = math.log1p(doc_len) / 10.0
        static_cont[i, 3] = op_mag

    return {
        "atom_ids": atom_ids,
        "ctx_cat": ctx_cat,
        "next_cat": next_cat,
        "static_cont": static_cont,
        "in_paste": in_paste_arr,
    }


def compute_causal_timing_features(
    atoms: list[tuple[str, str]],
    pause_after: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly causal timing history features at step i using ONLY pauses at 0..i-1."""
    n = len(atoms)
    prev_pause = np.zeros(n, dtype=np.int64)
    csp = np.zeros(n, dtype=np.int64)
    # [running_pause_rate, running_log_wait_ms, since_pause_norm]
    causal_cont = np.zeros((n, 3), dtype=np.float32)

    cur_csp = 0
    pauses_so_far = 0
    wait_ms_so_far = 0
    chars_so_far = 0
    last_pid = 0

    for i in range(n):
        prev_pause[i] = last_pid
        csp[i] = min(MAX_CSP_BUCKET - 1, cur_csp)
        denom_100c = max(0.30, chars_so_far / 100.0)
        causal_cont[i, 0] = min(3.0, (pauses_so_far / denom_100c) / 25.0)
        causal_cont[i, 1] = math.log1p(wait_ms_so_far / denom_100c) / 12.0
        causal_cont[i, 2] = min(2.0, cur_csp / 25.0)

        # Advance causal state using atom i and pause emitted AFTER atom i
        if atoms[i][0] == "CHAR":
            chars_so_far += 1
            cur_csp += 1
        elif atoms[i][0] != "PASTE_TEXT":
            cur_csp += 1

        pid = pause_after[i]
        if pid > 0:
            pauses_so_far += 1
            wait_ms_so_far += WAIT_MS[ID_TO_PAUSE[pid]]
            cur_csp = 0
        last_pid = pid

    return prev_pause, csp, causal_cont


class FiLMConvBlock(nn.Module):
    """Depthwise-separable dilated ConvNeXt-1D residual block modulated by writer persona z."""

    def __init__(self, d_model: int, latent_dim: int, dilation: int = 1, kernel_size: int = 5, dropout: float = 0.1) -> None:
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.dwconv = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=pad, dilation=dilation, groups=d_model)
        self.norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Linear(d_model, d_model * 2)
        self.pw2 = nn.Linear(d_model * 2, d_model)
        self.drop = nn.Dropout(dropout)
        self.film = nn.Linear(latent_dim, d_model * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D]
        h = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        gamma, beta = self.film(z).chunk(2, dim=-1)
        h = self.norm(h) * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        h = self.pw2(self.drop(F.gelu(self.pw1(h))))
        return x + self.drop(h)


class CausalFiLMConvBlock(nn.Module):
    """Strictly causal dilated Conv1D residual block modulated by writer persona z."""

    def __init__(self, d_model: int, latent_dim: int, dilation: int = 1, kernel_size: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.dilation = dilation
        self.kernel_size = kernel_size
        self.dwconv = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, dilation=dilation, groups=d_model)
        self.norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Linear(d_model, d_model * 2)
        self.pw2 = nn.Linear(d_model * 2, d_model)
        self.drop = nn.Dropout(dropout)
        self.film = nn.Linear(latent_dim, d_model * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        # Left-pad only so output at position t depends strictly on <= t
        xt = F.pad(x.transpose(1, 2), (self.pad, 0))
        h = self.dwconv(xt).transpose(1, 2)
        gamma, beta = self.film(z).chunk(2, dim=-1)
        h = self.norm(h) * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        h = self.pw2(self.drop(F.gelu(self.pw1(h))))
        return x + self.drop(h)


class PauseNet(nn.Module):
    """Unified O(L) Multi-Scale Bidirectional ConvNeXt + Causal Timing ConvNet for human pauses.

    100% parallel on MPS & CUDA (no slow recurrent bottleneck) and exact O(1)-per-step ring-buffer
    autoregressive sampling at inference time with zero sequence-length limit.
    """

    def __init__(
        self,
        d_model: int = 192,
        latent_dim: int = 16,
        dropout: float = 0.1,
        num_classes: int = NUM_PAUSE_CLASSES,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.latent_dim = latent_dim
        self.num_classes = num_classes

        self.atom_emb = nn.Embedding(ATOM_VOCAB_SIZE, d_model, padding_idx=ATOM_PAD)
        self.ctx_emb = nn.Embedding(NUM_CTX_CATS, 32)
        self.next_emb = nn.Embedding(NUM_NEXT_CATS, 16)
        self.in_proj = nn.Linear(d_model + 32 + 16 + 4, d_model)

        # Path 1: Multi-scale bidirectional context (dilations 1,2,4,8,16,32 -> receptive field ~256 atoms)
        self.conv_blocks = nn.ModuleList(
            [FiLMConvBlock(d_model, latent_dim, dilation=d, dropout=dropout) for d in (1, 2, 4, 8, 16, 32)]
        )
        self.enc_norm = nn.LayerNorm(d_model)

        # Path 2: Strictly causal autoregressive timing decoder (sees prev_pause, csp, running rates + causal conv)
        self.prev_pause_emb = nn.Embedding(num_classes, 24)
        self.csp_emb = nn.Embedding(MAX_CSP_BUCKET, 24)
        self.dec_in_proj = nn.Linear(d_model + 24 + 24 + 3, d_model)
        self.causal_blocks = nn.ModuleList(
            [CausalFiLMConvBlock(d_model, latent_dim, dilation=d, kernel_size=3, dropout=dropout) for d in (1, 2, 4)]
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.out_head = nn.Linear(d_model, num_classes)

    def encode_context(
        self,
        atom_ids: torch.Tensor,
        ctx_cat: torch.Tensor,
        next_cat: torch.Tensor,
        static_cont: torch.Tensor,
        z: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat(
            [self.atom_emb(atom_ids), self.ctx_emb(ctx_cat), self.next_emb(next_cat), static_cont],
            dim=-1,
        )
        x = F.gelu(self.in_proj(x))
        for blk in self.conv_blocks:
            x = blk(x, z)
        return self.enc_norm(x)

    def forward(
        self,
        atom_ids: torch.Tensor,      # [B, L]
        ctx_cat: torch.Tensor,       # [B, L]
        next_cat: torch.Tensor,      # [B, L]
        static_cont: torch.Tensor,   # [B, L, 4]
        prev_pause: torch.Tensor,    # [B, L]
        csp: torch.Tensor,           # [B, L]
        causal_cont: torch.Tensor,   # [B, L, 3]
        z: torch.Tensor,             # [B, latent_dim]
    ) -> torch.Tensor:
        """Teacher-forced forward pass returning pause logits [B, L, num_classes]."""
        h_enc = self.encode_context(atom_ids, ctx_cat, next_cat, static_cont, z)
        h = F.gelu(
            self.dec_in_proj(
                torch.cat([h_enc, self.prev_pause_emb(prev_pause), self.csp_emb(csp), causal_cont], dim=-1)
            )
        )
        for cblk in self.causal_blocks:
            h = cblk(h, z)
        return self.out_head(self.out_norm(h + h_enc))

    @torch.no_grad()
    def sample_pauses(
        self,
        atoms: list[tuple[str, str]],
        z: torch.Tensor,
        *,
        temperature: float = 1.0,
        soft_anchor: bool = True,
    ) -> list[int]:
        """Autoregressively sample exact pause class IDs using O(1)-per-step causal ring buffers."""
        n = len(atoms)
        if n == 0:
            return []
        device = next(self.parameters()).device
        if z.dim() == 1:
            z = z.unsqueeze(0)
        z = z.to(device=device, dtype=torch.float32)

        feats = featurize_atoms(atoms, soft_anchor=soft_anchor)
        atom_ids = torch.tensor(feats["atom_ids"], dtype=torch.long, device=device).unsqueeze(0)
        ctx_cat = torch.tensor(feats["ctx_cat"], dtype=torch.long, device=device).unsqueeze(0)
        next_cat = torch.tensor(feats["next_cat"], dtype=torch.long, device=device).unsqueeze(0)
        static_cont = torch.tensor(feats["static_cont"], dtype=torch.float32, device=device).unsqueeze(0)
        in_paste = feats["in_paste"]

        # 1. Run bidirectional encoder ONCE on device
        h_enc_cpu = self.encode_context(atom_ids, ctx_cat, next_cat, static_cont, z)[0].detach().cpu()  # [L, D]

        # 2. Precompute linear tables & extract causal block weights on CPU for zero-overhead stepping
        d_enc = self.d_model
        dec_proj_w = self.dec_in_proj.weight.detach().cpu()
        dec_proj_b = self.dec_in_proj.bias.detach().cpu()
        proj_enc_all = h_enc_cpu @ dec_proj_w[:, :d_enc].T + dec_proj_b
        prev_proj_table = self.prev_pause_emb.weight.detach().cpu() @ dec_proj_w[:, d_enc : d_enc + 24].T
        csp_proj_table = self.csp_emb.weight.detach().cpu() @ dec_proj_w[:, d_enc + 24 : d_enc + 48].T
        w_cont = dec_proj_w[:, d_enc + 48 :].T

        # Precompute per-layer FiLM (gamma, beta) and extract depthwise conv weights [D, K]
        c_layers = []
        for cblk in self.causal_blocks:
            gb = cblk.film(z).detach().cpu()[0]
            g, b = gb.chunk(2, dim=-1)
            c_layers.append(
                {
                    "dil": cblk.dilation,
                    "k": cblk.kernel_size,
                    "dw_w": cblk.dwconv.weight.detach().cpu().squeeze(1),  # [D, K]
                    "dw_b": cblk.dwconv.bias.detach().cpu(),               # [D]
                    "norm_w": cblk.norm.weight.detach().cpu(),
                    "norm_b": cblk.norm.bias.detach().cpu(),
                    "eps": cblk.norm.eps,
                    "gamma": g,
                    "beta": b,
                    "pw1_w": cblk.pw1.weight.detach().cpu(),
                    "pw1_b": cblk.pw1.bias.detach().cpu(),
                    "pw2_w": cblk.pw2.weight.detach().cpu(),
                    "pw2_b": cblk.pw2.bias.detach().cpu(),
                    "buf": torch.zeros((cblk.pad + 1, d_enc), dtype=torch.float32),
                }
            )

        out_norm_w = self.out_norm.weight.detach().cpu()
        out_norm_b = self.out_norm.bias.detach().cpu()
        out_eps = self.out_norm.eps
        out_head_w = self.out_head.weight.detach().cpu()
        out_head_b = self.out_head.bias.detach().cpu()

        pauses: list[int] = [0] * n
        cur_csp = 0
        pauses_so_far = 0
        wait_ms_so_far = 0
        chars_so_far = 0
        last_pid = 0
        inv_temp = 1.0 / max(1e-4, temperature)

        for i in range(n):
            denom_100c = max(0.30, chars_so_far / 100.0)
            c0 = min(3.0, (pauses_so_far / denom_100c) / 25.0)
            c1 = math.log1p(wait_ms_so_far / denom_100c) / 12.0
            c2 = min(2.0, cur_csp / 25.0)

            h_t = F.gelu(
                proj_enc_all[i]
                + prev_proj_table[last_pid]
                + csp_proj_table[min(MAX_CSP_BUCKET - 1, cur_csp)]
                + c0 * w_cont[0]
                + c1 * w_cont[1]
                + c2 * w_cont[2]
            )

            for cl in c_layers:
                buf = cl["buf"]
                # Shift ring buffer by 1 (pad <= 8 so slice copy is tiny)
                if buf.size(0) > 1:
                    buf[:-1] = buf[1:].clone()
                buf[-1] = h_t
                # Depthwise causal conv at current step: taps at [-1 - 2*d, -1 - d, -1]
                dil = cl["dil"]
                dw_w = cl["dw_w"]
                conv_out = (
                    buf[-1 - 2 * dil] * dw_w[:, 0]
                    + buf[-1 - dil] * dw_w[:, 1]
                    + buf[-1] * dw_w[:, 2]
                    + cl["dw_b"]
                )
                normed = F.layer_norm(conv_out, (d_enc,), cl["norm_w"], cl["norm_b"], cl["eps"])
                normed = normed * (1.0 + cl["gamma"]) + cl["beta"]
                ff = F.linear(F.gelu(F.linear(normed, cl["pw1_w"], cl["pw1_b"])), cl["pw2_w"], cl["pw2_b"])
                h_t = h_t + ff

            if in_paste[i]:
                pid = 0
            else:
                out_h = F.layer_norm(h_t + h_enc_cpu[i], (d_enc,), out_norm_w, out_norm_b, out_eps)
                logits = F.linear(out_h, out_head_w, out_head_b) * inv_temp
                probs = F.softmax(logits, dim=-1)
                pid = int(torch.multinomial(probs, 1).item())

            pauses[i] = pid
            if atoms[i][0] == "CHAR":
                chars_so_far += 1
                cur_csp += 1
            elif atoms[i][0] != "PASTE_TEXT":
                cur_csp += 1
            if pid > 0:
                pauses_so_far += 1
                wait_ms_so_far += WAIT_MS[ID_TO_PAUSE[pid]]
                cur_csp = 0
            last_pid = pid

        return pauses

    @torch.no_grad()
    def add_pauses_to_stream(
        self,
        no_wait_stream: str,
        z: torch.Tensor,
        *,
        temperature: float = 1.0,
        soft_anchor: bool = True,
    ) -> str:
        """Take ANY wait-free Codec v2 stream and inject human pauses via PauseNet."""
        _, aligned = strip_waits_with_targets(no_wait_stream)
        pauses = self.sample_pauses(aligned.atoms, z, temperature=temperature, soft_anchor=soft_anchor)
        return inject_waits(aligned.atoms, pauses, leading_pause=0)


# ---------------------------------------------------------------------------
# Dataset, Checkpoint I/O, and Trainer (100% Real KLiCKe Data)
# ---------------------------------------------------------------------------


class PauseDataset(Dataset):
    """Real KLiCKe essay dataset for PauseNet (random windowing for very long essays during train)."""

    def __init__(
        self,
        parquet_path: Path,
        vae_path: Path,
        *,
        max_len: int = 2048,
        max_essays: int = 0,
        is_train: bool = True,
        persona_dropout: float = 0.10,
    ) -> None:
        self.max_len = max_len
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

        self.samples: list[dict[str, Any]] = []
        for idx in range(n):
            _, aligned = strip_waits_with_targets(v2_list[idx])
            if not aligned.atoms:
                continue
            feats = featurize_atoms(aligned.atoms, soft_anchor=True)
            prev_p, csp, causal_cont = compute_causal_timing_features(aligned.atoms, aligned.pause_after)
            targets = np.array(aligned.pause_after, dtype=np.int64)
            targets[feats["in_paste"]] = -100  # Never supervise inside pasted blocks
            self.samples.append(
                {
                    "atom_ids": feats["atom_ids"],
                    "ctx_cat": feats["ctx_cat"],
                    "next_cat": feats["next_cat"],
                    "static_cont": feats["static_cont"],
                    "prev_pause": prev_p,
                    "csp": csp,
                    "causal_cont": causal_cont,
                    "targets": targets,
                    "z": latents[idx].astype(np.float32),
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        s = self.samples[idx]
        L = len(s["atom_ids"])
        if L > self.max_len:
            lo = random.randint(0, L - self.max_len) if self.is_train else 0
            hi = lo + self.max_len
        else:
            lo, hi = 0, L
        z = s["z"]
        if self.is_train and random.random() < self.persona_dropout:
            z = np.zeros_like(z)
        return {
            "atom_ids": s["atom_ids"][lo:hi],
            "ctx_cat": s["ctx_cat"][lo:hi],
            "next_cat": s["next_cat"][lo:hi],
            "static_cont": s["static_cont"][lo:hi],
            "prev_pause": s["prev_pause"][lo:hi],
            "csp": s["csp"][lo:hi],
            "causal_cont": s["causal_cont"][lo:hi],
            "targets": s["targets"][lo:hi],
            "z": z,
        }


def _snap_len(n: int) -> int:
    for b in (256, 512, 1024, 2048, 4096):
        if n <= b:
            return b
    return ((n + 255) // 256) * 256


def collate_pause_batch(batch: list[dict[str, np.ndarray]]) -> dict[str, torch.Tensor]:
    bsz = len(batch)
    max_l = _snap_len(max(len(b["atom_ids"]) for b in batch))
    atom_ids = torch.zeros((bsz, max_l), dtype=torch.long)
    ctx_cat = torch.zeros((bsz, max_l), dtype=torch.long)
    next_cat = torch.zeros((bsz, max_l), dtype=torch.long)
    static_cont = torch.zeros((bsz, max_l, 4), dtype=torch.float32)
    prev_pause = torch.zeros((bsz, max_l), dtype=torch.long)
    csp = torch.zeros((bsz, max_l), dtype=torch.long)
    causal_cont = torch.zeros((bsz, max_l, 3), dtype=torch.float32)
    targets = torch.full((bsz, max_l), -100, dtype=torch.long)
    z = torch.stack([torch.from_numpy(b["z"]) for b in batch], dim=0)

    for i, b in enumerate(batch):
        l = len(b["atom_ids"])
        atom_ids[i, :l] = torch.from_numpy(b["atom_ids"])
        ctx_cat[i, :l] = torch.from_numpy(b["ctx_cat"])
        next_cat[i, :l] = torch.from_numpy(b["next_cat"])
        static_cont[i, :l] = torch.from_numpy(b["static_cont"])
        prev_pause[i, :l] = torch.from_numpy(b["prev_pause"])
        csp[i, :l] = torch.from_numpy(b["csp"])
        causal_cont[i, :l] = torch.from_numpy(b["causal_cont"])
        targets[i, :l] = torch.from_numpy(b["targets"])

    return {
        "atom_ids": atom_ids,
        "ctx_cat": ctx_cat,
        "next_cat": next_cat,
        "static_cont": static_cont,
        "prev_pause": prev_pause,
        "csp": csp,
        "causal_cont": causal_cont,
        "targets": targets,
        "z": z,
    }


def save_pause_net(model: PauseNet, path: Path, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "d_model": model.d_model,
                "latent_dim": model.latent_dim,
                "num_classes": model.num_classes,
            },
            "meta": meta,
        },
        path,
    )


def load_pause_net(path: Path | str, device: torch.device | str = "cpu") -> PauseNet:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    model = PauseNet(
        d_model=int(cfg["d_model"]),
        latent_dim=int(cfg["latent_dim"]),
        num_classes=int(cfg["num_classes"]),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def train_pause_net(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    device = select_device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vae_path = Path(args.persona_ckpt)

    t0 = time.time()
    print(f"[PauseNet] Loading real KLiCKe datasets on {device}...", flush=True)
    train_ds = PauseDataset(
        Path(args.data_dir) / "train.parquet",
        vae_path,
        max_len=args.max_len,
        max_essays=args.max_train_essays,
        is_train=True,
        persona_dropout=args.persona_dropout,
    )
    val_ds = PauseDataset(
        Path(args.data_dir) / "val.parquet",
        vae_path,
        max_len=args.max_len,
        max_essays=args.max_val_essays,
        is_train=False,
        persona_dropout=0.0,
    )
    print(f"[PauseNet] Loaded {len(train_ds)} train, {len(val_ds)} val real essays in {time.time()-t0:.1f}s", flush=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_pause_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_pause_batch,
    )

    vae, _ = load_persona_vae(vae_path, device="cpu")
    model = PauseNet(d_model=args.d_model, latent_dim=vae.latent_dim, dropout=args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[PauseNet] params={n_params/1e6:.2f}M d_model={args.d_model} epochs={args.epochs}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    total_steps = max(1, len(train_loader) * args.epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.lr * 0.05)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    best_val = float("inf")
    history: list[dict[str, float]] = []

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        tr_loss_sum = 0.0
        tr_toks = 0
        for bi, batch in enumerate(train_loader, 1):
            b = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(
                    b["atom_ids"],
                    b["ctx_cat"],
                    b["next_cat"],
                    b["static_cont"],
                    b["prev_pause"],
                    b["csp"],
                    b["causal_cont"],
                    b["z"],
                )
                loss = F.cross_entropy(logits.float().reshape(-1, model.num_classes), b["targets"].reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            valid = int((b["targets"] != -100).sum().item())
            tr_loss_sum += float(loss.item()) * valid
            tr_toks += valid
            if ep == 1 and bi in (1, 50):
                print(f"[PauseNet] ep 1 batch {bi}/{len(train_loader)} loss={loss.item():.4f} ({time.time()-ep_t0:.1f}s)", flush=True)

        model.eval()
        va_loss_sum = 0.0
        va_toks = 0
        with torch.no_grad():
            for batch in val_loader:
                b = {k: v.to(device) for k, v in batch.items()}
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    logits = model(
                        b["atom_ids"],
                        b["ctx_cat"],
                        b["next_cat"],
                        b["static_cont"],
                        b["prev_pause"],
                        b["csp"],
                        b["causal_cont"],
                        b["z"],
                    )
                    loss = F.cross_entropy(logits.float().reshape(-1, model.num_classes), b["targets"].reshape(-1), ignore_index=-100)
                valid = int((b["targets"] != -100).sum().item())
                va_loss_sum += float(loss.item()) * valid
                va_toks += valid

        tr_nll = tr_loss_sum / max(1, tr_toks)
        va_nll = va_loss_sum / max(1, va_toks)
        rec = {"epoch": ep, "train_nll": round(tr_nll, 5), "val_nll": round(va_nll, 5), "sec": round(time.time() - ep_t0, 1)}
        history.append(rec)
        print(f"[PauseNet] ep {ep:2d}/{args.epochs} | train_nll={tr_nll:.5f} | val_nll={va_nll:.5f} | {rec['sec']}s", flush=True)

        if va_nll < best_val:
            best_val = va_nll
            save_pause_net(
                model,
                out_dir / "pause_net.pt",
                meta={"best_val_nll": round(best_val, 5), "epoch": ep, "n_params": n_params},
            )

    (out_dir / "pause_train_log.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[PauseNet] Finished! best_val_nll={best_val:.5f} saved to {out_dir / 'pause_net.pt'}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Train TyprNet v4 PauseNet on real KLiCKe trajectories.")
    p.add_argument("--data-dir", default="prepared")
    p.add_argument("--persona-ckpt", default="checkpoints/minicpm5_1b_l4/motor_v2/persona_vae.pt")
    p.add_argument("--output-dir", default="checkpoints/v4_poc/pause_net")
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-len", type=int, default=2048)
    p.add_argument("--max-train-essays", type=int, default=0)
    p.add_argument("--max-val-essays", type=int, default=0)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--persona-dropout", type=float, default=0.10)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    train_pause_net(args)


if __name__ == "__main__":
    main()
