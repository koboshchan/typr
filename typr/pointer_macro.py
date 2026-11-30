"""Custom Macro Pointer-Generator Wrapper (MacroPointerLM).

Wraps any causal LM backbone (e.g. Qwen3-0.6B or Qwen3-1.7B) with two custom neural modules
tailored specifically to reverse-engineering human writing plans from a final essay:

  1. Continuous Persona Soft-Prompt Projector:
     Maps the 16-dim WriterPersonaVAE vector `z` into K=4 learned soft-prompt embeddings
     prepended to the essay input (with persona dropout so `z=0` works unconditionally).
  2. Explicit Essay Copy-Pointer Head:
     At every generation step t, attends over the source essay hidden states H_essay via
     scaled dot-product attention a_t = softmax(q_t^T K_essay / sqrt(d_p)) and blends:
         P(y_t) = (1 - g_t) * P_LM(y_t) + g_t * sum_{i in essay: x_i == y_t} a_{t,i}
     This separates faithful essay copying (g_t -> 1) from creative human drafting
     deviations, false starts, thinking pauses, and <AT> revisions (g_t -> 0).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class MacroPointerLM(nn.Module):
    """Causal LM enhanced with a Persona Soft-Prompt Projector and Essay Copy-Pointer Head."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        latent_dim: int = 16,
        n_persona_tokens: int = 4,
        pointer_dim: int = 128,
        events_token_id: int,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.latent_dim = latent_dim
        self.n_persona_tokens = n_persona_tokens
        self.pointer_dim = pointer_dim
        self.events_token_id = events_token_id

        hidden_size = backbone.config.hidden_size
        self.hidden_size = hidden_size
        self.vocab_size = backbone.get_input_embeddings().weight.shape[0]

        # 1. Continuous writer persona z -> K soft-prompt embeddings
        self.persona_proj = nn.Sequential(
            nn.Linear(latent_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, n_persona_tokens * hidden_size),
        )
        # Initialize near zero so step-0 starts cleanly near pretrained LM manifold
        nn.init.normal_(self.persona_proj[-1].weight, std=0.01)
        nn.init.zeros_(self.persona_proj[-1].bias)

        # 2. Explicit Copy-Pointer attention over source essay tokens
        self.ptr_q = nn.Linear(hidden_size, pointer_dim, bias=False)
        self.ptr_k = nn.Linear(hidden_size, pointer_dim, bias=False)
        self.copy_gate = nn.Linear(hidden_size * 2, 1)
        # Initialize copy gate bias slightly negative so pretrained LM dominates at step 0
        nn.init.constant_(self.copy_gate.bias, -1.5)

    def _build_inputs_embeds(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        z: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        emb_layer = self.backbone.get_input_embeddings()
        tok_embeds = emb_layer(input_ids)  # [B, L, D]
        bsz = input_ids.size(0)
        proj_dtype = self.persona_proj[0].weight.dtype
        if z is None:
            z = torch.zeros(bsz, self.latent_dim, device=input_ids.device, dtype=proj_dtype)
        else:
            z = z.to(device=input_ids.device, dtype=proj_dtype)
        persona_embeds = (
            self.persona_proj(z)
            .view(bsz, self.n_persona_tokens, self.hidden_size)
            .to(dtype=tok_embeds.dtype)
        )
        inputs_embeds = torch.cat([persona_embeds, tok_embeds], dim=1)
        prefix_mask = torch.ones((bsz, self.n_persona_tokens), device=attention_mask.device, dtype=attention_mask.dtype)
        full_mask = torch.cat([prefix_mask, attention_mask], dim=1)
        return inputs_embeds, full_mask

    def forward(
        self,
        input_ids: torch.Tensor,          # [B, L]
        attention_mask: torch.Tensor,     # [B, L]
        z: torch.Tensor | None = None,    # [B, latent_dim]
        essay_mask: torch.Tensor | None = None,  # [B, L] True for source essay tokens
    ) -> dict[str, torch.Tensor]:
        """Forward pass returning pointer-blended log_probs [B, L, V], lm_logits, and copy_gate."""
        inputs_embeds, full_mask = self._build_inputs_embeds(input_ids, attention_mask, z)
        out = self.backbone(
            inputs_embeds=inputs_embeds,
            attention_mask=full_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        # Strip the K persona prefix positions so outputs align 1-to-1 with input_ids [B, L]
        k = self.n_persona_tokens
        lm_logits = out.logits[:, k:, :]              # [B, L, V]
        hidden = out.hidden_states[-1][:, k:, :]      # [B, L, D]

        # Build essay mask automatically if not supplied: tokens strictly before <EVENTS>
        if essay_mask is None:
            is_ev = input_ids == self.events_token_id
            # Cumulative sum == 0 marks every token strictly before <EVENTS>
            essay_mask = (is_ev.cumsum(dim=1) == 0) & (attention_mask.bool())

        # Compute copy-pointer attention over the essay span ONLY (causal-safe because essay precedes events!)
        q = self.ptr_q(hidden)                        # [B, L, P]
        keys = self.ptr_k(hidden)                     # [B, L, P]
        scores = torch.bmm(q, keys.transpose(1, 2)) / math.sqrt(self.pointer_dim)  # [B, L, L]

        # Mask out non-essay keys (and future keys just in case)
        bsz, seq_len = input_ids.shape
        causal_allow = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=input_ids.device))
        key_allow = essay_mask.unsqueeze(1) & causal_allow.unsqueeze(0)  # [B, L, L]
        has_any_key = key_allow.any(dim=-1, keepdim=True)
        scores = scores.masked_fill(~key_allow, float("-inf"))
        attn = torch.where(has_any_key, F.softmax(scores, dim=-1), torch.zeros_like(scores))

        ctx = torch.bmm(attn, hidden)                 # [B, L, D]
        g_copy = torch.sigmoid(self.copy_gate(torch.cat([hidden, ctx], dim=-1)))  # [B, L, 1]
        g_copy = g_copy * has_any_key.to(g_copy.dtype)

        # Blend LM distribution with essay copy distribution in float32 for numerical precision
        p_lm = F.softmax(lm_logits.float(), dim=-1)   # [B, L, V]
        p_copy_vocab = torch.zeros_like(p_lm)
        src_idx = input_ids.unsqueeze(1).expand(bsz, seq_len, seq_len)
        p_copy_vocab.scatter_add_(2, src_idx, attn.float())

        g_f = g_copy.float()
        p_mix = ((1.0 - g_f) * p_lm + g_f * p_copy_vocab).clamp(min=1e-9)
        log_probs = torch.log(p_mix)

        return {
            "log_probs": log_probs,
            "lm_logits": lm_logits,
            "copy_gate": g_copy.squeeze(-1),
            "pointer_attn": attn,
        }

    def forward_loss(
        self,
        input_ids: torch.Tensor,          # [B, L]
        attention_mask: torch.Tensor,     # [B, L]
        labels: torch.Tensor,             # [B, L] (-100 on prefix/pad)
        z: torch.Tensor | None = None,    # [B, latent_dim]
        chunk_size: int = 256,
        control_token_mask: torch.Tensor | None = None,
        control_loss_weight: float = 1.0,
    ) -> tuple[torch.Tensor, float, int]:
        """Memory-efficient exact pointer-generator NLL loss (10x lower VRAM on 130K vocab).

        Avoids materializing full [B, L, V] float32 copy buffers by computing the pointer
        blend strictly on supervised target positions in `chunk_size` slices.
        Returns: (mean_loss_tensor, mean_copy_gate_float, num_valid_tokens).
        """
        inputs_embeds, full_mask = self._build_inputs_embeds(input_ids, attention_mask, z)
        # Run transformer body without duplicating full-seq lm_head logits in fp32
        base_model = self.backbone
        out = base_model(
            inputs_embeds=inputs_embeds,
            attention_mask=full_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        k = self.n_persona_tokens
        lm_logits = out.logits[:, k:, :]          # [B, L, V] (bf16)
        hidden = out.hidden_states[-1][:, k:, :]  # [B, L, D] (bf16)

        # Essay keys are tokens strictly before <EVENTS>
        is_ev = input_ids == self.events_token_id
        essay_mask = (is_ev.cumsum(dim=1) == 0) & (attention_mask.bool())

        bsz, seq_len = input_ids.shape
        keys_all = self.ptr_k(hidden)  # [B, L, P]

        total_nll = torch.zeros((), device=input_ids.device, dtype=torch.float32)
        total_weight = torch.zeros((), device=input_ids.device, dtype=torch.float32)
        total_gate = 0.0
        total_valid = 0

        for b in range(bsz):
            shift_lbl = labels[b, 1:]
            valid_pos = torch.nonzero(shift_lbl != -100, as_tuple=False).squeeze(-1)
            if valid_pos.numel() == 0:
                continue
            essay_pos = torch.nonzero(essay_mask[b], as_tuple=False).squeeze(-1)
            has_essay = essay_pos.numel() > 0
            e_hidden = hidden[b, essay_pos]         # [E, D]
            e_keys = keys_all[b, essay_pos]         # [E, P]
            e_ids = input_ids[b, essay_pos]         # [E]

            n_val = valid_pos.numel()
            total_valid += int(n_val)

            for start in range(0, n_val, chunk_size):
                pos = valid_pos[start : start + chunk_size]
                tgt = shift_lbl[pos]                # [C]
                h_c = hidden[b, pos]                # [C, D]
                logits_c = lm_logits[b, pos].float()  # [C, V]
                if control_token_mask is not None and control_loss_weight != 1.0:
                    w_c = torch.where(control_token_mask[tgt], control_loss_weight, 1.0)
                else:
                    w_c = torch.ones_like(tgt, dtype=torch.float32)

                if has_essay:
                    q_c = self.ptr_q(h_c)           # [C, P]
                    scores = torch.matmul(q_c, e_keys.transpose(0, 1)) / math.sqrt(self.pointer_dim)  # [C, E]
                    attn = F.softmax(scores.float(), dim=-1)  # [C, E]
                    ctx = torch.matmul(attn.to(e_hidden.dtype), e_hidden)  # [C, D]
                    g_c = torch.sigmoid(self.copy_gate(torch.cat([h_c, ctx], dim=-1))).squeeze(-1).float()  # [C]

                    p_lm_tgt = F.softmax(logits_c, dim=-1).gather(1, tgt.unsqueeze(1)).squeeze(1)  # [C]
                    match = e_ids.unsqueeze(0) == tgt.unsqueeze(1)  # [C, E]
                    p_copy_tgt = (attn * match.to(attn.dtype)).sum(dim=-1)  # [C]
                    p_mix_tgt = ((1.0 - g_c) * p_lm_tgt + g_c * p_copy_tgt).clamp(min=1e-9)
                    tok_nll = -torch.log(p_mix_tgt)
                    total_nll = total_nll + (tok_nll * w_c).sum()
                    total_weight = total_weight + w_c.sum()
                    total_gate += float(g_c.detach().sum().item())
                else:
                    tok_nll = F.cross_entropy(logits_c, tgt, reduction="none")
                    total_nll = total_nll + (tok_nll * w_c).sum()
                    total_weight = total_weight + w_c.sum()

        mean_loss = total_nll / total_weight.clamp(min=1.0)
        mean_gate = total_gate / max(1, total_valid)
        return mean_loss, mean_gate, total_valid

    def forward_token_logprobs(
        self,
        full_ids: torch.Tensor,           # [1, L] prompt + completion
        prompt_len: int,
        z: torch.Tensor | None = None,    # [1, latent_dim]
        chunk_size: int = 256,
    ) -> torch.Tensor:
        """Memory-efficient exact pointer-blended per-token log-probs for completion tokens [prompt_len:]."""
        attn_mask = torch.ones_like(full_ids)
        inputs_embeds, full_mask = self._build_inputs_embeds(full_ids, attn_mask, z)
        out = self.backbone(
            inputs_embeds=inputs_embeds,
            attention_mask=full_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        k = self.n_persona_tokens
        lm_logits = out.logits[:, k:, :]          # [1, L, V]
        hidden = out.hidden_states[-1][:, k:, :]  # [1, L, D]
        ptr_dtype = self.ptr_q.weight.dtype

        essay_len = max(0, prompt_len - 1)
        has_essay = essay_len > 0
        e_hidden = hidden[0, :essay_len].to(ptr_dtype)
        e_keys = self.ptr_k(e_hidden) if has_essay else None
        e_ids = full_ids[0, :essay_len]

        seq_len = full_ids.size(1)
        comp_pos = torch.arange(prompt_len - 1, seq_len - 1, device=full_ids.device)
        comp_tgt = full_ids[0, prompt_len:]
        n_comp = int(comp_pos.numel())
        if n_comp == 0:
            return torch.zeros((0,), device=full_ids.device, dtype=torch.float32)

        parts: list[torch.Tensor] = []
        for start in range(0, n_comp, chunk_size):
            pos = comp_pos[start : start + chunk_size]
            tgt = comp_tgt[start : start + chunk_size]
            logits_c = lm_logits[0, pos].float()  # [C, V]
            if has_essay and e_keys is not None:
                h_c = hidden[0, pos].to(ptr_dtype)
                q_c = self.ptr_q(h_c)
                scores = torch.matmul(q_c, e_keys.transpose(0, 1)) / math.sqrt(self.pointer_dim)
                attn = F.softmax(scores.float(), dim=-1)
                ctx = torch.matmul(attn.to(ptr_dtype), e_hidden)
                g_c = torch.sigmoid(self.copy_gate(torch.cat([h_c, ctx], dim=-1))).squeeze(-1).float()

                p_lm_tgt = F.softmax(logits_c, dim=-1).gather(1, tgt.unsqueeze(1)).squeeze(1)
                match = e_ids.unsqueeze(0) == tgt.unsqueeze(1)
                p_copy_tgt = (attn * match.to(attn.dtype)).sum(dim=-1)
                p_mix_tgt = ((1.0 - g_c) * p_lm_tgt + g_c * p_copy_tgt).clamp(min=1e-9)
                parts.append(torch.log(p_mix_tgt))
            else:
                parts.append(F.log_softmax(logits_c, dim=-1).gather(1, tgt.unsqueeze(1)).squeeze(1))
        return torch.cat(parts, dim=0)

    @torch.no_grad()
    def generate_macro_batch(
        self,
        prompt_ids: list[int],
        *,
        batch_size: int,
        eos_token_id: int,
        z: torch.Tensor | None = None,
        max_new_tokens: int = 2048,
        temperature: float = 0.90,
        top_p: float = 0.98,
        logits_processor: Any | None = None,
        stop_check_row: Any | None = None,
    ) -> list[list[int]]:
        """Batched KV-cached autoregressive decoding for `batch_size` parallel GRPO/Best-of-N rollouts."""
        device = next(self.parameters()).device
        dtype = next(self.backbone.parameters()).dtype
        seq = torch.tensor([prompt_ids], dtype=torch.long, device=device).expand(batch_size, -1).contiguous()
        prompt_len = len(prompt_ids)

        if z is not None:
            if z.dim() == 1:
                z = z.unsqueeze(0).expand(batch_size, -1)
            elif z.size(0) == 1 and batch_size > 1:
                z = z.expand(batch_size, -1)

        inputs_embeds, full_mask = self._build_inputs_embeds(seq, torch.ones_like(seq), z)
        out = self.backbone(
            inputs_embeds=inputs_embeds,
            attention_mask=full_mask,
            output_hidden_states=True,
            use_cache=True,
        )
        k = self.n_persona_tokens
        ptr_dtype = self.ptr_q.weight.dtype
        essay_hidden = out.hidden_states[-1][:, k : k + prompt_len - 1, :].to(ptr_dtype)  # [B, E, D]
        essay_ids = seq[:, : prompt_len - 1]                                              # [B, E]
        essay_keys = self.ptr_k(essay_hidden)                                             # [B, E, P]

        past_key_values = out.past_key_values
        cur_hidden = out.hidden_states[-1][:, -1:, :].to(ptr_dtype)                       # [B, 1, D]
        cur_lm_logits = out.logits[:, -1:, :]                                             # [B, 1, V]
        generated: list[list[int]] = [[] for _ in range(batch_size)]
        finished = [False] * batch_size
        full_ids = seq

        for _ in range(max_new_tokens):
            q = self.ptr_q(cur_hidden)  # [B, 1, P]
            scores = torch.bmm(q, essay_keys.transpose(1, 2)) / math.sqrt(self.pointer_dim)  # [B, 1, E]
            attn = F.softmax(scores.float(), dim=-1)                                         # [B, 1, E]
            ctx = torch.bmm(attn.to(ptr_dtype), essay_hidden)                                # [B, 1, D]
            g_copy = torch.sigmoid(self.copy_gate(torch.cat([cur_hidden, ctx], dim=-1))).float()

            p_lm = F.softmax(cur_lm_logits.float(), dim=-1)
            p_copy = torch.zeros_like(p_lm)
            p_copy.scatter_add_(2, essay_ids.unsqueeze(1), attn.float())
            log_probs = torch.log(((1.0 - g_copy) * p_lm + g_copy * p_copy).clamp(min=1e-9))[:, 0, :]  # [B, V]

            step_scores = log_probs / max(1e-4, temperature)
            if logits_processor is not None:
                step_scores = logits_processor(full_ids, step_scores)

            next_tokens: list[int] = []
            for b in range(batch_size):
                if finished[b]:
                    next_tokens.append(eos_token_id)
                    continue
                probs = F.softmax(step_scores[b], dim=-1)
                if top_p < 1.0:
                    sorted_p, sorted_idx = torch.sort(probs, descending=True)
                    cum = torch.cumsum(sorted_p, dim=-1)
                    cut = cum > top_p
                    cut[0] = False
                    sorted_p[cut] = 0.0
                    sorted_p /= sorted_p.sum().clamp(min=1e-9)
                    tok_b = int(sorted_idx[torch.multinomial(sorted_p, 1)].item())
                else:
                    tok_b = int(torch.multinomial(probs, 1).item())
                if tok_b == eos_token_id:
                    finished[b] = True
                else:
                    generated[b].append(tok_b)
                    if stop_check_row is not None and stop_check_row(b, generated[b]):
                        finished[b] = True
                next_tokens.append(tok_b)

            if all(finished):
                break

            next_t = torch.tensor(next_tokens, dtype=torch.long, device=device).unsqueeze(1)  # [B, 1]
            full_ids = torch.cat([full_ids, next_t], dim=1)
            full_mask = torch.cat(
                [full_mask, torch.ones((batch_size, 1), dtype=full_mask.dtype, device=device)], dim=1
            )

            next_emb = self.backbone.get_input_embeddings()(next_t).to(dtype)
            out = self.backbone(
                inputs_embeds=next_emb,
                attention_mask=full_mask,
                past_key_values=past_key_values,
                output_hidden_states=True,
                use_cache=True,
            )
            past_key_values = out.past_key_values
            cur_hidden = out.hidden_states[-1][:, -1:, :].to(ptr_dtype)
            cur_lm_logits = out.logits[:, -1:, :]

        return generated

    @torch.no_grad()
    def generate_macro(
        self,
        prompt_ids: list[int],
        *,
        eos_token_id: int,
        z: torch.Tensor | None = None,
        max_new_tokens: int = 2048,
        temperature: float = 0.90,
        top_p: float = 0.98,
        logits_processor: Any | None = None,
        stop_check: Any | None = None,
    ) -> list[int]:
        """Autoregressive decoding using both the Persona Soft-Prompt and Essay Copy-Pointer head."""
        device = next(self.parameters()).device
        dtype = next(self.backbone.parameters()).dtype
        seq = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        prompt_len = len(prompt_ids)

        if z is not None and z.dim() == 1:
            z = z.unsqueeze(0)

        # Prefill persona + essay prompt once using KV cache, capturing essay hidden states for the pointer head
        inputs_embeds, full_mask = self._build_inputs_embeds(seq, torch.ones_like(seq), z)
        out = self.backbone(
            inputs_embeds=inputs_embeds,
            attention_mask=full_mask,
            output_hidden_states=True,
            use_cache=True,
        )
        k = self.n_persona_tokens
        ptr_dtype = self.ptr_q.weight.dtype
        essay_hidden = out.hidden_states[-1][:, k : k + prompt_len - 1, :].to(ptr_dtype)  # tokens strictly before <EVENTS>
        essay_ids = seq[:, : prompt_len - 1]
        essay_keys = self.ptr_k(essay_hidden)  # [1, E, P]

        past_key_values = out.past_key_values
        cur_hidden = out.hidden_states[-1][:, -1:, :].to(ptr_dtype)  # [1, 1, D]
        cur_lm_logits = out.logits[:, -1:, :]          # [1, 1, V]
        generated: list[int] = []
        full_ids = seq

        for _ in range(max_new_tokens):
            # Pointer attention over cached essay span
            q = self.ptr_q(cur_hidden)  # [1, 1, P]
            scores = torch.bmm(q, essay_keys.transpose(1, 2)) / math.sqrt(self.pointer_dim)
            attn = F.softmax(scores.float(), dim=-1)  # [1, 1, E]
            ctx = torch.bmm(attn.to(ptr_dtype), essay_hidden)  # [1, 1, D]
            g_copy = torch.sigmoid(self.copy_gate(torch.cat([cur_hidden, ctx], dim=-1))).float()

            p_lm = F.softmax(cur_lm_logits.float(), dim=-1)
            p_copy = torch.zeros_like(p_lm)
            p_copy.scatter_add_(2, essay_ids.unsqueeze(1), attn.float())
            log_probs = torch.log(((1.0 - g_copy) * p_lm + g_copy * p_copy).clamp(min=1e-9))[0, 0]

            step_scores = (log_probs / max(1e-4, temperature)).unsqueeze(0)
            if logits_processor is not None:
                step_scores = logits_processor(full_ids, step_scores)

            probs = F.softmax(step_scores[0], dim=-1)
            if top_p < 1.0:
                sorted_p, sorted_idx = torch.sort(probs, descending=True)
                cum = torch.cumsum(sorted_p, dim=-1)
                cut = cum > top_p
                cut[0] = False
                sorted_p[cut] = 0.0
                sorted_p /= sorted_p.sum().clamp(min=1e-9)
                next_tok = int(sorted_idx[torch.multinomial(sorted_p, 1)].item())
            else:
                next_tok = int(torch.multinomial(probs, 1).item())

            if next_tok == eos_token_id:
                break
            generated.append(next_tok)
            if stop_check is not None and stop_check(generated):
                break
            next_t = torch.tensor([[next_tok]], dtype=torch.long, device=device)
            full_ids = torch.cat([full_ids, next_t], dim=1)
            full_mask = torch.cat([full_mask, torch.ones((1, 1), dtype=full_mask.dtype, device=device)], dim=1)

            # Incremental cached decode step
            next_emb = self.backbone.get_input_embeddings()(next_t).to(dtype)
            out = self.backbone(
                inputs_embeds=next_emb,
                attention_mask=full_mask,
                past_key_values=past_key_values,
                output_hidden_states=True,
                use_cache=True,
            )
            past_key_values = out.past_key_values
            cur_hidden = out.hidden_states[-1][:, -1:, :].to(ptr_dtype)
            cur_lm_logits = out.logits[:, -1:, :]

        return generated
