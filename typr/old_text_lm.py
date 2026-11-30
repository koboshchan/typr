"""Character-Level Pointer-Generator Abandoned-Draft Model (CharOldTextNet — TyprNet v4).

Given a local document window around a reverse edit span:
    left_ctx (<=96 chars) | new_span (<=64 chars) | right_ctx (<=48 chars)
plus edit metadata (del_mode in {DEL, SEL, FDEL}, is_mid_doc) and WriterPersonaVAE vector z,
generates the realistic abandoned draft text `old_text` that the human originally typed
before deleting or replacing it (e.g., "IT's" for "It's", "we" for "I", "the same " for
"lukewarm ", "sheet of " before "garlic").

Trained 100% on real human deleted/replaced spans extracted from `prepared/train.parquet`
(~113,827 real examples, zero synthetic data). Uses a character-level encoder-decoder with
copy-pointer over the local context + KV-cached autoregressive decoding (~5-10ms/span).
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

from typr.model import select_device
from typr.motor_net import FiLMCrossAttnBlock
from typr.persona import load_persona_vae
from typr.rev_codec import (
    DEL_MODE_TO_ID,
    DEL_MODES,
    decompose_no_wait_stream,
    extract_old_text_examples,
    extract_reverse_steps,
    strip_waits_with_targets,
)
from typr.style import features_to_vector

OLD_PAD = 0
OLD_BOS = 1
OLD_EOS = 2
OLD_UNK = 3
OLD_SEP_NEW = 4
OLD_SEP_RIGHT = 5
OLD_SPECIALS = ["<PAD>", "<BOS>", "<EOS>", "<UNK>", "<SEP_NEW>", "<SEP_RIGHT>"]
OLD_ASCII = ["\n", "\t"] + [chr(c) for c in range(32, 127)]
OLD_VOCAB: list[str] = OLD_SPECIALS + OLD_ASCII
OLD_TO_ID: dict[str, int] = {t: i for i, t in enumerate(OLD_VOCAB)}
ID_TO_OLD: dict[int, str] = {i: t for i, t in enumerate(OLD_VOCAB)}
OLD_VOCAB_SIZE = len(OLD_VOCAB)

MAX_LEFT_CHARS = 96
MAX_NEW_CHARS = 64
MAX_RIGHT_CHARS = 48
MAX_SRC_LEN = MAX_LEFT_CHARS + MAX_NEW_CHARS + MAX_RIGHT_CHARS + 4
MAX_OLD_CHARS = 64


def _ch_id(ch: str) -> int:
    return OLD_TO_ID.get(ch, OLD_UNK)


def encode_old_text_source(left_ctx: str, new_span: str, right_ctx: str) -> list[int]:
    l = left_ctx[-MAX_LEFT_CHARS:]
    m = new_span[:MAX_NEW_CHARS]
    r = right_ctx[:MAX_RIGHT_CHARS]
    return (
        [_ch_id(c) for c in l]
        + [OLD_SEP_NEW]
        + [_ch_id(c) for c in m]
        + [OLD_SEP_RIGHT]
        + [_ch_id(c) for c in r]
    )


class CharOldTextNet(nn.Module):
    """Compact char-level Pointer-Generator generating realistic human abandoned draft text."""

    def __init__(
        self,
        d_model: int = 192,
        n_heads: int = 6,
        n_enc_layers: int = 3,
        n_dec_layers: int = 3,
        latent_dim: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_enc_layers = n_enc_layers
        self.n_dec_layers = n_dec_layers
        self.latent_dim = latent_dim
        self.vocab_size = OLD_VOCAB_SIZE

        self.tok_emb = nn.Embedding(OLD_VOCAB_SIZE, d_model, padding_idx=OLD_PAD)
        self.src_pos = nn.Embedding(MAX_SRC_LEN + 4, d_model)
        self.dec_pos = nn.Embedding(MAX_OLD_CHARS + 4, d_model)
        self.mode_emb = nn.Embedding(len(DEL_MODES), d_model)
        self.mid_emb = nn.Embedding(2, d_model)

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
        self.gen_head = nn.Linear(d_model, OLD_VOCAB_SIZE)
        self.copy_gate = nn.Linear(d_model * 2 + latent_dim, 1)

    def encode_ctx(
        self,
        src_ids: torch.Tensor,
        src_pad: torch.Tensor,
        del_mode: torch.Tensor,
        is_mid: torch.Tensor,
    ) -> torch.Tensor:
        bsz, slen = src_ids.shape
        pos = torch.arange(slen, device=src_ids.device).unsqueeze(0).expand(bsz, slen)
        cond = (self.mode_emb(del_mode) + self.mid_emb(is_mid)).unsqueeze(1)
        h = self.tok_emb(src_ids) + self.src_pos(pos) + cond
        return self.encoder(h, src_key_padding_mask=src_pad)

    def forward(
        self,
        src_ids: torch.Tensor,
        src_pad: torch.Tensor,
        del_mode: torch.Tensor,
        is_mid: torch.Tensor,
        dec_in: torch.Tensor,
        z: torch.Tensor,
    ) -> torch.Tensor:
        bsz, tlen = dec_in.shape
        enc_mem = self.encode_ctx(src_ids, src_pad, del_mode, is_mid)
        pos = torch.arange(tlen, device=dec_in.device).unsqueeze(0).expand(bsz, tlen)
        cond = (self.mode_emb(del_mode) + self.mid_emb(is_mid)).unsqueeze(1)
        x = self.tok_emb(dec_in) + self.dec_pos(pos) + cond

        causal_mask = torch.triu(torch.full((tlen, tlen), float("-inf"), device=dec_in.device), diagonal=1)
        attn_weights = None
        last_idx = len(self.dec_layers) - 1
        for i, layer in enumerate(self.dec_layers):
            x, attn_weights = layer(x, enc_mem, causal_mask, src_pad, z, need_attn_weights=(i == last_idx))

        h = self.dec_norm(x)
        ctx = torch.bmm(attn_weights, enc_mem)
        z_exp = z.unsqueeze(1).expand(bsz, tlen, self.latent_dim)
        p_copy = torch.sigmoid(self.copy_gate(torch.cat([h, ctx, z_exp], dim=-1)))
        p_gen = F.softmax(self.gen_head(h), dim=-1)
        src_oh = F.one_hot(src_ids, num_classes=self.vocab_size).to(attn_weights.dtype)
        # Never copy structural special tokens into old_text
        src_oh[:, :, : len(OLD_SPECIALS)] = 0.0
        copy_dist = torch.bmm(attn_weights, src_oh)
        p_final = ((1.0 - p_copy) * p_gen + p_copy * copy_dist).clamp(min=1e-9)
        return torch.log(p_final)

    @torch.no_grad()
    def generate_old_text(
        self,
        left_ctx: str,
        new_span: str,
        right_ctx: str,
        *,
        del_mode: str = "DEL",
        is_mid_doc: bool = False,
        z: torch.Tensor,
        temperature: float = 0.95,
        top_p: float = 0.95,
        max_chars: int = 40,
    ) -> str:
        """Generate realistic non-empty abandoned human draft text using KV-cached decoding."""
        device = next(self.parameters()).device
        if z.dim() == 1:
            z = z.unsqueeze(0)
        z = z.to(device=device, dtype=torch.float32)

        src_list = encode_old_text_source(left_ctx, new_span, right_ctx)
        src_ids = torch.tensor([src_list], dtype=torch.long, device=device)
        src_pad = torch.zeros_like(src_ids, dtype=torch.bool)
        dm = torch.tensor([DEL_MODE_TO_ID.get(del_mode, 1)], dtype=torch.long, device=device)
        mid = torch.tensor([1 if is_mid_doc else 0], dtype=torch.long, device=device)

        enc_mem = self.encode_ctx(src_ids, src_pad, dm, mid)
        src_oh = F.one_hot(src_ids, num_classes=self.vocab_size).to(enc_mem.dtype)
        src_oh[:, :, : len(OLD_SPECIALS)] = 0.0
        cond = (self.mode_emb(dm) + self.mid_emb(mid)).unsqueeze(1)

        kv_caches: list[list[torch.Tensor]] = [[] for _ in self.dec_layers]
        last_idx = len(self.dec_layers) - 1
        cur_tok = OLD_BOS
        out_chars: list[str] = []
        limit = min(MAX_OLD_CHARS, max_chars)

        for step in range(limit):
            tok_t = torch.tensor([[cur_tok]], dtype=torch.long, device=device)
            pos_t = torch.tensor([[step]], dtype=torch.long, device=device)
            x = self.tok_emb(tok_t) + self.dec_pos(pos_t) + cond
            aw = None
            for li, layer in enumerate(self.dec_layers):
                x, aw = layer(
                    x, enc_mem, None, src_pad, z, need_attn_weights=(li == last_idx), kv_cache=kv_caches[li]
                )
            h = self.dec_norm(x)
            ctx = torch.bmm(aw, enc_mem)
            p_copy = torch.sigmoid(self.copy_gate(torch.cat([h, ctx, z.unsqueeze(1)], dim=-1)))
            p_gen = F.softmax(self.gen_head(h), dim=-1)
            copy_dist = torch.bmm(aw, src_oh)
            lp = torch.log(((1.0 - p_copy) * p_gen + p_copy * copy_dist).clamp(min=1e-9))[0, 0]

            logits = lp / max(1e-4, temperature)
            logits[OLD_PAD] = float("-inf")
            logits[OLD_BOS] = float("-inf")
            logits[OLD_UNK] = float("-inf")
            logits[OLD_SEP_NEW] = float("-inf")
            logits[OLD_SEP_RIGHT] = float("-inf")
            if step == 0:
                # old_text must be non-empty!
                logits[OLD_EOS] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            if top_p < 1.0:
                sp, si = torch.sort(probs, descending=True)
                cum = torch.cumsum(sp, dim=-1)
                cut = cum > top_p
                cut[0] = False
                sp[cut] = 0.0
                sp /= sp.sum().clamp(min=1e-9)
                choice = int(si[torch.multinomial(sp, 1)].item())
            else:
                choice = int(torch.multinomial(probs, 1).item())

            if choice == OLD_EOS:
                break
            out_chars.append(ID_TO_OLD[choice])
            cur_tok = choice

        res = "".join(out_chars)
        if not res:
            res = new_span[:1] if new_span else " "
        return res


class OldTextDataset(Dataset):
    """Real KLiCKe deleted/replaced span dataset extracted strictly from prepared Parquet."""

    def __init__(
        self,
        parquet_path: Path,
        vae_path: Path,
        *,
        max_essays: int = 0,
        max_examples: int = 0,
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

        items: list[tuple[list[int], list[int], int, int, np.ndarray]] = []
        for idx in range(n):
            nw, _ = strip_waits_with_targets(v2_list[idx])
            macro_nw, _ = decompose_no_wait_stream(nw)
            ft, rev_steps = extract_reverse_steps(macro_nw)
            exs = extract_old_text_examples(ft, rev_steps, essay_idx=idx, left_chars=MAX_LEFT_CHARS, right_chars=MAX_RIGHT_CHARS)
            z = latents[idx].astype(np.float32)
            for e in exs:
                if not e.old_text or len(e.old_text) > MAX_OLD_CHARS:
                    continue
                src_ids = encode_old_text_source(e.left_ctx, e.new_span, e.right_ctx)
                tgt_ids = [_ch_id(c) for c in e.old_text] + [OLD_EOS]
                dm = DEL_MODE_TO_ID.get(e.del_mode, 1)
                mid = 1 if e.is_mid_doc else 0
                items.append((src_ids, tgt_ids, dm, mid, z))

        if max_examples > 0 and len(items) > max_examples:
            rng = random.Random(seed)
            items = rng.sample(items, max_examples)
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        src_ids, tgt_ids, dm, mid, z = self.items[idx]
        if self.is_train and random.random() < self.persona_dropout:
            z = np.zeros_like(z)
        return {
            "src_ids": src_ids,
            "dec_in": [OLD_BOS] + tgt_ids[:-1],
            "tgt_ids": tgt_ids,
            "del_mode": dm,
            "is_mid": mid,
            "z": z,
        }


def _snap_b(n: int, buckets: tuple[int, ...]) -> int:
    for b in buckets:
        if n <= b:
            return b
    return n


def collate_old_text(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    bsz = len(batch)
    max_s = _snap_b(max(len(x["src_ids"]) for x in batch), (64, 128, 192, MAX_SRC_LEN))
    max_t = _snap_b(max(len(x["tgt_ids"]) for x in batch), (16, 32, 65))
    src_ids = torch.full((bsz, max_s), OLD_PAD, dtype=torch.long)
    src_pad = torch.ones((bsz, max_s), dtype=torch.bool)
    dec_in = torch.full((bsz, max_t), OLD_PAD, dtype=torch.long)
    tgt_ids = torch.full((bsz, max_t), -100, dtype=torch.long)
    del_mode = torch.tensor([x["del_mode"] for x in batch], dtype=torch.long)
    is_mid = torch.tensor([x["is_mid"] for x in batch], dtype=torch.long)
    z = torch.stack([torch.from_numpy(x["z"]) for x in batch])

    for i, x in enumerate(batch):
        sl = len(x["src_ids"])
        tl = len(x["tgt_ids"])
        src_ids[i, :sl] = torch.tensor(x["src_ids"], dtype=torch.long)
        src_pad[i, :sl] = False
        dec_in[i, :tl] = torch.tensor(x["dec_in"], dtype=torch.long)
        tgt_ids[i, :tl] = torch.tensor(x["tgt_ids"], dtype=torch.long)

    return {
        "src_ids": src_ids,
        "src_pad": src_pad,
        "dec_in": dec_in,
        "tgt_ids": tgt_ids,
        "del_mode": del_mode,
        "is_mid": is_mid,
        "z": z,
    }


def save_old_text_net(model: CharOldTextNet, path: Path, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "d_model": model.d_model,
                "n_heads": model.n_heads,
                "n_enc_layers": model.n_enc_layers,
                "n_dec_layers": model.n_dec_layers,
                "latent_dim": model.latent_dim,
            },
            "meta": meta,
        },
        path,
    )


def load_old_text_net(path: Path | str, device: torch.device | str = "cpu") -> CharOldTextNet:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = CharOldTextNet(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def train_old_text_net(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    device = select_device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vae_path = Path(args.persona_ckpt)

    t0 = time.time()
    print(f"[OldTextNet] Extracting real KLiCKe deleted/replaced spans on {device}...", flush=True)
    train_ds = OldTextDataset(
        Path(args.data_dir) / "train.parquet",
        vae_path,
        max_essays=args.max_train_essays,
        max_examples=args.max_examples,
        is_train=True,
        seed=args.seed,
    )
    val_ds = OldTextDataset(
        Path(args.data_dir) / "val.parquet",
        vae_path,
        max_essays=args.max_val_essays,
        max_examples=min(4000, args.max_examples or 4000),
        is_train=False,
        seed=args.seed,
    )
    print(f"[OldTextNet] spans: train={len(train_ds):,}, val={len(val_ds):,} in {time.time()-t0:.1f}s", flush=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_old_text)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_old_text)

    vae, _ = load_persona_vae(vae_path, device="cpu")
    model = CharOldTextNet(
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_enc_layers=args.n_enc_layers,
        n_dec_layers=args.n_dec_layers,
        latent_dim=vae.latent_dim,
        dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[OldTextNet] params={n_params/1e6:.2f}M epochs={args.epochs}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, len(train_loader) * args.epochs), eta_min=args.lr * 0.05)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    best_val = float("inf")
    history: list[dict[str, float]] = []
    for ep in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        tr_sum, tr_tok = 0.0, 0
        for batch in train_loader:
            b = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                lp = model(b["src_ids"], b["src_pad"], b["del_mode"], b["is_mid"], b["dec_in"], b["z"])
                loss = F.nll_loss(lp.float().reshape(-1, model.vocab_size), b["tgt_ids"].reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            cnt = int((b["tgt_ids"] != -100).sum().item())
            tr_sum += float(loss.item()) * cnt
            tr_tok += cnt

        model.eval()
        va_sum, va_tok = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                b = {k: v.to(device) for k, v in batch.items()}
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    lp = model(b["src_ids"], b["src_pad"], b["del_mode"], b["is_mid"], b["dec_in"], b["z"])
                    loss = F.nll_loss(lp.float().reshape(-1, model.vocab_size), b["tgt_ids"].reshape(-1), ignore_index=-100)
                cnt = int((b["tgt_ids"] != -100).sum().item())
                va_sum += float(loss.item()) * cnt
                va_tok += cnt

        tr_nll = tr_sum / max(1, tr_tok)
        va_nll = va_sum / max(1, va_tok)
        rec = {"epoch": ep, "train_nll": round(tr_nll, 4), "val_nll": round(va_nll, 4), "sec": round(time.time() - ep_t0, 1)}
        history.append(rec)
        print(f"[OldTextNet] ep {ep:2d}/{args.epochs} | train_nll={tr_nll:.4f} | val_nll={va_nll:.4f} | {rec['sec']}s", flush=True)
        if va_nll < best_val:
            best_val = va_nll
            save_old_text_net(model, out_dir / "old_text_net.pt", {"best_val_nll": round(best_val, 4), "epoch": ep})

    (out_dir / "old_text_train_log.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Train CharOldTextNet on real KLiCKe deleted/replaced spans.")
    p.add_argument("--data-dir", default="prepared")
    p.add_argument("--persona-ckpt", default="checkpoints/minicpm5_1b_l4/motor_v2/persona_vae.pt")
    p.add_argument("--output-dir", default="checkpoints/v4_poc/old_text_net")
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--n-enc-layers", type=int, default=3)
    p.add_argument("--n-dec-layers", type=int, default=3)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-train-essays", type=int, default=0)
    p.add_argument("--max-val-essays", type=int, default=0)
    p.add_argument("--max-examples", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    train_old_text_net(args)


if __name__ == "__main__":
    main()
