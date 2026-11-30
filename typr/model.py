"""Backbone-agnostic causal LM loader (default: openbmb/MiniCPM5-1B), smart embedding init & checkpointing."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from typr.codec import SPECIAL_TOKENS, TOK_EOS_EVENTS, TOKEN_INIT_HINTS


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def select_dtype(device: torch.device, requested: str = "auto") -> torch.dtype:
    if requested == "bf16":
        return torch.bfloat16
    if requested == "fp16":
        return torch.float16
    if requested == "fp32":
        return torch.float32
    if device.type == "cuda":
        # Enable TF32 Tensor Cores on Ampere+ (A100 / L4 / H100) for free extra throughput
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        return torch.bfloat16
    return torch.float32


def select_attn_impl(device: torch.device, requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if device.type == "cuda" and importlib.util.find_spec("flash_attn") is not None:
        return "flash_attention_2"
    return "sdpa"


def load_v2_tokenizer(tokenizer_dir: Path, *, trust_remote_code: bool = False) -> PreTrainedTokenizerBase:
    """Load the saved Codec v2 tokenizer (compatible with MiniCPM5-1B, Qwen3, Llama, SmolLM2, etc.)."""
    if not tokenizer_dir.is_dir():
        raise FileNotFoundError(f"Tokenizer dir not found at {tokenizer_dir}. Run `uv run typr-prepare` first.")
    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=trust_remote_code)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    for t in SPECIAL_TOKENS:
        tid = tok.convert_tokens_to_ids(t)
        if tid is None or tid == tok.unk_token_id:
            raise RuntimeError(f"Special token {t!r} missing from tokenizer at {tokenizer_dir}")
    return tok


@torch.no_grad()
def warm_init_special_embeddings(
    model: AutoModelForCausalLM,
    tokenizer: PreTrainedTokenizerBase,
    old_vocab_size: int,
) -> None:
    """Warm-start newly added Codec v2 embeddings (both input & untied lm_head) from semantic averages."""
    in_emb = model.get_input_embeddings().weight
    out_emb_layer = model.get_output_embeddings()
    out_emb = out_emb_layer.weight if out_emb_layer is not None else None
    tied = out_emb is not None and out_emb.data_ptr() == in_emb.data_ptr()

    base_in = in_emb[:old_vocab_size]
    in_std = float(base_in.float().std().item())
    out_std = float(out_emb[:old_vocab_size].float().std().item()) if (out_emb is not None and not tied) else in_std

    gen = torch.Generator(device="cpu").manual_seed(20261125)

    for tok_str in SPECIAL_TOKENS:
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if tid < old_vocab_size:
            continue
        hint = TOKEN_INIT_HINTS.get(tok_str, tok_str.strip("<>").replace("_", " "))
        hint_ids = [i for i in tokenizer.encode(hint, add_special_tokens=False) if i < old_vocab_size]
        if not hint_ids:
            hint_ids = [tokenizer.pad_token_id or 0]

        mean_in = in_emb[hint_ids].float().mean(dim=0)
        noise_in = torch.randn(mean_in.shape, generator=gen) * (0.02 * in_std)
        in_emb[tid].copy_((mean_in + noise_in.to(mean_in.device)).to(in_emb.dtype))

        if out_emb is not None and not tied:
            mean_out = out_emb[hint_ids].float().mean(dim=0)
            noise_out = torch.randn(mean_out.shape, generator=gen) * (0.02 * out_std)
            out_emb[tid].copy_((mean_out + noise_out.to(mean_out.device)).to(out_emb.dtype))


def build_model(
    model_name: str,
    tokenizer: PreTrainedTokenizerBase,
    *,
    device: torch.device,
    dtype: torch.dtype,
    use_lora: bool = True,
    lora_r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.05,
    grad_checkpointing: bool = True,
    attn_impl: str = "auto",
    trust_remote_code: bool = False,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load any HF causal LM (e.g. openbmb/MiniCPM5-1B), expand vocab to Codec v2, optionally add LoRA."""
    resolved_attn = select_attn_impl(device, attn_impl)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
        attn_implementation=resolved_attn,
        trust_remote_code=trust_remote_code,
    )
    old_vocab_size = model.get_input_embeddings().weight.shape[0]
    new_vocab_size = len(tokenizer)

    if new_vocab_size != old_vocab_size:
        model.resize_token_embeddings(new_vocab_size)
        if new_vocab_size > old_vocab_size:
            warm_init_special_embeddings(model, tokenizer, old_vocab_size)

    eos_events_id = tokenizer.convert_tokens_to_ids(TOK_EOS_EVENTS)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = eos_events_id

    if grad_checkpointing:
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if use_lora:
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            modules_to_save=["embed_tokens", "lm_head"],
        )
        model = get_peft_model(model, lora_cfg)

    model.to(device)
    meta = {
        "base_model": model_name,
        "vocab_size": new_vocab_size,
        "old_vocab_size": old_vocab_size,
        "use_lora": use_lora,
        "lora_r": lora_r if use_lora else 0,
        "lora_alpha": lora_alpha if use_lora else 0,
        "attn_impl": resolved_attn,
        "trust_remote_code": trust_remote_code,
    }
    return model, meta


def save_checkpoint(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    out_dir: Path,
    meta: dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    (out_dir / "typr_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


class Int8WeightOnlyLinear(nn.Module):
    """Zero-dependency per-channel symmetric INT8 weight-only Linear (CUDA / MPS / CPU).

    Stores weights as `int8` (~50% VRAM vs bf16/fp16) and dequantizes on the fly into the
    input activation dtype (bf16/fp32) so MiniCPM5-1B never hits fp16 dynamic-range overflow.
    """

    def __init__(self, in_features: int, out_features: int, *, has_bias: bool = False) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight_int8", torch.empty((out_features, in_features), dtype=torch.int8))
        self.register_buffer("scale", torch.empty((out_features, 1), dtype=torch.bfloat16))
        if has_bias:
            self.register_buffer("bias", torch.empty((out_features,), dtype=torch.bfloat16))
        else:
            self.bias = None

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear, *, scale_dtype: torch.dtype = torch.bfloat16) -> Int8WeightOnlyLinear:
        mod = cls(linear.in_features, linear.out_features, has_bias=linear.bias is not None)
        w = linear.weight.detach().float()
        scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
        q = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
        mod.weight_int8.copy_(q)
        mod.scale = scale.to(dtype=scale_dtype)
        if linear.bias is not None:
            mod.bias = linear.bias.detach().to(dtype=scale_dtype)
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight_int8.to(dtype=x.dtype) * self.scale.to(dtype=x.dtype)
        bias = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, bias)


class Int4WeightOnlyLinear(nn.Module):
    """Zero-dependency group-wise symmetric INT4 (packed uint8) weight-only Linear (CUDA / MPS / CPU).

    Packs two signed 4-bit weights (range [-7, 7], stored offset +8 in [1, 15]) per uint8 byte
    with per-group scales (`group_size=64`), cutting transformer linear VRAM by ~73% vs bf16.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        group_size: int = 64,
        has_bias: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.padded_in = ((in_features + group_size - 1) // group_size) * group_size
        if self.padded_in % 2 != 0:
            self.padded_in += 1
        n_groups = self.padded_in // group_size
        self.register_buffer("weight_packed", torch.empty((out_features, self.padded_in // 2), dtype=torch.uint8))
        self.register_buffer("scale", torch.empty((out_features, n_groups), dtype=torch.bfloat16))
        if has_bias:
            self.register_buffer("bias", torch.empty((out_features,), dtype=torch.bfloat16))
        else:
            self.bias = None

    @classmethod
    @torch.no_grad()
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        group_size: int = 64,
        scale_dtype: torch.dtype = torch.bfloat16,
    ) -> Int4WeightOnlyLinear:
        mod = cls(
            linear.in_features,
            linear.out_features,
            group_size=group_size,
            has_bias=linear.bias is not None,
        )
        w = linear.weight.detach().float()
        if mod.padded_in > linear.in_features:
            w = F.pad(w, (0, mod.padded_in - linear.in_features))
        wg = w.view(linear.out_features, -1, group_size)
        scale = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
        q = torch.round(wg / scale).clamp(-7, 7).to(torch.int16) + 8  # [1..15]
        q_flat = q.view(linear.out_features, mod.padded_in).to(torch.uint8)
        lo = q_flat[:, 0::2]
        hi = q_flat[:, 1::2]
        mod.weight_packed.copy_((hi << 4) | (lo & 0x0F))
        mod.scale = scale.squeeze(-1).to(dtype=scale_dtype)
        if linear.bias is not None:
            mod.bias = linear.bias.detach().to(dtype=scale_dtype)
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        packed = self.weight_packed
        lo = (packed & 0x0F).to(torch.int8) - 8
        hi = ((packed >> 4) & 0x0F).to(torch.int8) - 8
        q = torch.stack([lo, hi], dim=-1).view(self.out_features, -1, self.group_size)
        w = (q.to(dtype=x.dtype) * self.scale.to(dtype=x.dtype).unsqueeze(-1)).view(
            self.out_features, self.padded_in
        )
        if self.padded_in > self.in_features:
            w = w[:, : self.in_features]
        bias = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, bias)


def quantize_backbone_weights(
    model: nn.Module,
    mode: str = "int8",
    *,
    scale_dtype: torch.dtype = torch.bfloat16,
    skip_names: tuple[str, ...] = ("lm_head", "embed_tokens"),
) -> int:
    """In-place weight-only quantization of transformer `nn.Linear` layers (`int8` or `int4`).

    Preserves `embed_tokens` and `lm_head` (and any MacroPointerLM heads) in full precision.
    Returns the number of quantized Linear layers.
    """
    if mode in ("none", "", None):
        return 0
    if mode not in ("int8", "int4"):
        raise ValueError(f"Unsupported quant mode {mode!r}; expected 'none', 'int8', or 'int4'")

    replaced = 0

    def _recurse(parent: nn.Module, prefix: str = "") -> None:
        nonlocal replaced
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if any(skip in full_name.split(".") for skip in skip_names):
                continue
            if isinstance(child, nn.Linear):
                if mode == "int8":
                    qmod = Int8WeightOnlyLinear.from_linear(child, scale_dtype=scale_dtype)
                else:
                    qmod = Int4WeightOnlyLinear.from_linear(child, scale_dtype=scale_dtype)
                setattr(parent, child_name, qmod)
                replaced += 1
            else:
                _recurse(child, full_name)

    _recurse(model)
    return replaced


def load_trained_model(
    checkpoint_dir: Path,
    *,
    device: torch.device,
    dtype: torch.dtype,
    for_training: bool = False,
    grad_checkpointing: bool = False,
    attn_impl: str = "auto",
    quant: str = "none",
) -> tuple[torch.nn.Module, PreTrainedTokenizerBase, dict[str, Any]]:
    """Reload either a LoRA or full-finetuned typr checkpoint cleanly (optional int8/int4 inference quant)."""
    meta = json.loads((checkpoint_dir / "typr_meta.json").read_text(encoding="utf-8"))
    trust_rc = bool(meta.get("trust_remote_code", False))
    tokenizer = load_v2_tokenizer(checkpoint_dir, trust_remote_code=trust_rc)
    resolved_attn = select_attn_impl(device, attn_impl)

    if meta.get("use_lora", False):
        base = AutoModelForCausalLM.from_pretrained(
            meta["base_model"],
            dtype=dtype,
            attn_implementation=resolved_attn,
            trust_remote_code=trust_rc,
        )
        if base.get_input_embeddings().weight.shape[0] != len(tokenizer):
            base.resize_token_embeddings(len(tokenizer))
        base.config.pad_token_id = tokenizer.pad_token_id
        base.config.eos_token_id = tokenizer.convert_tokens_to_ids(TOK_EOS_EVENTS)
        if grad_checkpointing:
            base.config.use_cache = False
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model = PeftModel.from_pretrained(base, str(checkpoint_dir), is_trainable=for_training)
        if not for_training:
            # Fold LoRA adapters into base linear weights for ~2.5-3x faster B=1 autoregressive decode
            model = model.merge_and_unload()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            str(checkpoint_dir),
            dtype=dtype,
            attn_implementation=resolved_attn,
            trust_remote_code=trust_rc,
        )
        if grad_checkpointing:
            model.config.use_cache = False
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if not for_training and quant in ("int8", "int4"):
        # Quantize transformer linear layers on CPU before moving to GPU/MPS to minimize peak VRAM
        quantize_backbone_weights(model, mode=quant, scale_dtype=dtype)

    model.to(device)
    if not for_training:
        model.eval()
    return model, tokenizer, meta
