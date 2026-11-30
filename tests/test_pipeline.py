"""End-to-end unit & integration tests for TyprNet (hierarchy, persona VAE, MotorNet, MacroPointerLM, rewards, eval)."""

import os
import signal
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from typr.checkpointing import PreemptionGuard, load_trainer_state, save_trainer_state
from typr.codec import SPECIAL_TOKENS, TOK_EVENTS, decode_v2, v1_to_v2
from typr.discriminator import HumanDiscriminator, roc_auc_numpy
from typr.eval import turing_test_auc, wasserstein_1d
from typr.generate import (
    EditorPhysicsLogitsProcessor,
    proofread_to_exact,
    rebase_section_stream,
    split_essay_sections,
)
from typr.hierarchy import verify_decomposition
from typr.motor_net import (
    MOTOR_BOS,
    MOTOR_EOS,
    MOTOR_VOCAB_SIZE,
    MotorNet,
    char_to_id,
    compute_alignment_features,
    micro_stream_to_tokens,
    tokens_to_micro_stream,
)
from typr.persona import WriterPersonaVAE
from typr.pointer_macro import MacroPointerLM
from typr.replay import animate_stream
from typr.rewards import MacroQuantileScorer, score_rollout
from typr.style import NUM_FEATURES, extract_behavioral_features, features_to_vector


class _DummyBackbone(nn.Module):
    """Tiny causal LM stub to test MacroPointerLM gradients without downloading external weights."""

    def __init__(self, vocab_size: int = 256, hidden_size: int = 32) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.emb = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.emb

    def forward(self, inputs_embeds, attention_mask=None, output_hidden_states=False, use_cache=False, past_key_values=None):
        h = torch.tanh(self.proj(inputs_embeds))
        logits = self.lm_head(h)
        return SimpleNamespace(logits=logits, hidden_states=(h,), past_key_values=(h,) if use_cache else None)


class TestTyprPipeline(unittest.TestCase):
    def test_hierarchy_lossless_decomposition(self):
        v1 = (
            "In my point of view, i think that <W_2s>they <W_500><DEL_4><W_500><DEL_1>"
            "if they can fou<W_500><DEL_1>cus on<W_500> <W_500>po<W_500><DEL_2>other's happi<W_500>ness"
            "<W_5s><MOVE_-30><SEL_5>could<MOVE_+25> today.<PASTE> Pasted.<END>"
        )
        v2 = v1_to_v2(v1)
        hp = verify_decomposition(v2)
        self.assertGreaterEqual(len(hp.micro_segments), 1)
        # Mid-word pause inside "happi<W_500>ness" is lifted into micro segment, so macro keeps intact "happiness"
        self.assertIn("happiness", hp.macro_stream)

    def test_motor_net_forward_backward_and_exact_generate(self):
        torch.manual_seed(0)
        model = MotorNet(d_model=64, n_heads=4, n_enc_layers=1, n_dec_layers=2, latent_dim=8)
        clean = "Hello world!"
        micro = "Helo<DEL_1>lo <W_500>world!"
        src_ids = torch.tensor([[char_to_id(c) for c in clean] + [MOTOR_EOS]], dtype=torch.long)
        src_pad = torch.zeros_like(src_ids, dtype=torch.bool)
        tgt_ids = micro_stream_to_tokens(micro)
        self.assertEqual(decode_v2(tokens_to_micro_stream(tgt_ids), trim=False), clean)

        dec_in = [MOTOR_BOS] + tgt_ids[:-1]
        ptr_idx, err_len, _ = compute_alignment_features(clean, dec_in)
        z = torch.randn(1, 8)

        lp = model(
            src_ids,
            src_pad,
            torch.tensor([dec_in]),
            torch.tensor([ptr_idx]),
            torch.tensor([err_len]),
            z,
        )
        loss = F.nll_loss(lp.view(-1, MOTOR_VOCAB_SIZE), torch.tensor([tgt_ids]).view(-1))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

        # Exact replay guarantee even with an untrained random MotorNet!
        model.eval()
        gen = model.generate_segment(clean, z, max_steps=40, enforce_exact=True)
        self.assertEqual(decode_v2(gen, trim=False), clean)

    def test_macro_pointer_lm_gradients(self):
        torch.manual_seed(0)
        backbone = _DummyBackbone(vocab_size=128, hidden_size=32)
        macro = MacroPointerLM(backbone, latent_dim=8, n_persona_tokens=3, pointer_dim=16, events_token_id=100)
        # Essay tokens [10, 11, 12, 13], <EVENTS>=100, target tokens [10, 11, 50, 12]
        input_ids = torch.tensor([[10, 11, 12, 13, 100, 10, 11, 50, 12]], dtype=torch.long)
        attn_mask = torch.ones_like(input_ids)
        z = torch.randn(1, 8)
        out = macro(input_ids, attn_mask, z=z)
        self.assertEqual(out["log_probs"].shape, (1, 9, 128))
        # Verify probabilities sum to ~1
        probs_sum = out["log_probs"].exp().sum(dim=-1)
        self.assertTrue(torch.allclose(probs_sum, torch.ones_like(probs_sum), atol=1e-4))
        labels = torch.tensor([[-100, -100, -100, -100, -100, 10, 11, 50, 12]], dtype=torch.long)
        loss = F.nll_loss(out["log_probs"][:, :-1].reshape(-1, 128), labels[:, 1:].reshape(-1), ignore_index=-100)
        # Verify memory-efficient forward_loss matches dense forward NLL identically!
        loss_eff, mean_gate, n_val = macro.forward_loss(input_ids, attn_mask, labels, z=z, chunk_size=2)
        self.assertEqual(n_val, 4)
        self.assertTrue(torch.allclose(loss, loss_eff, atol=1e-5))
        loss_eff.backward()
        self.assertIsNotNone(macro.copy_gate.weight.grad)
        self.assertIsNotNone(macro.persona_proj[0].weight.grad)

        # Verify cached autoregressive generate_macro and batched generate_macro_batch + forward_token_logprobs
        macro.eval()
        gen_ids = macro.generate_macro([10, 11, 12, 13, 100], eos_token_id=101, z=z, max_new_tokens=6)
        self.assertLessEqual(len(gen_ids), 6)
        batch_gen = macro.generate_macro_batch(
            [10, 11, 12, 13, 100], batch_size=3, eos_token_id=101, z=z, max_new_tokens=6
        )
        self.assertEqual(len(batch_gen), 3)
        for bg in batch_gen:
            self.assertLessEqual(len(bg), 6)
        tok_lp = macro.forward_token_logprobs(input_ids, prompt_len=5, z=z, chunk_size=2)
        expected_lp = out["log_probs"][0, 4:8].gather(1, input_ids[0, 5:].unsqueeze(1)).squeeze(1)
        self.assertTrue(torch.allclose(tok_lp, expected_lp, atol=1e-5))

    def test_rewards_anti_cheat_and_eval_metrics(self):
        essay = "This is a simple essay about human writing."
        verbatim = essay
        human_like = (
            "This is a smi<DEL_2>imple <W_500>es<W_500>say <W_1s>abotu<DEL_2>ut "
            "<W_2s>human <W_500>writ<W_500>ing."
        )
        rb_cheat = score_rollout(verbatim, essay)
        rb_human = score_rollout(human_like, essay)
        self.assertEqual(rb_cheat.exact_match, 1.0)
        self.assertEqual(rb_human.exact_match, 1.0)
        # Anti-cheat must strictly prefer the realistic human-like stream over verbatim dump!
        self.assertGreater(rb_human.total, rb_cheat.total)

        # Check feature vector + VAE + Wasserstein + AUC
        f = extract_behavioral_features(human_like, essay)
        v = features_to_vector(f)
        self.assertEqual(v.shape, (NUM_FEATURES,))
        vae = WriterPersonaVAE(in_dim=NUM_FEATURES, latent_dim=8)
        recon, x_norm, mu, logvar = vae(torch.tensor(v).unsqueeze(0))
        self.assertEqual(recon.shape, (1, NUM_FEATURES))
        self.assertAlmostEqual(wasserstein_1d(np.array([1.0, 2.0]), np.array([1.0, 2.0])), 0.0)
        self.assertAlmostEqual(roc_auc_numpy(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])), 1.0)

        # Check Turing test AUC on identical vs separated distributions
        rng = np.random.default_rng(0)
        a = rng.normal(0.0, 1.0, size=(40, 6))
        b = rng.normal(3.0, 1.0, size=(40, 6))
        self.assertGreater(turing_test_auc(a, b), 0.9)

    def test_spot_preemption_guard_and_trainer_state_roundtrip(self):
        with PreemptionGuard() as guard:
            self.assertFalse(guard.preempted)
            os.kill(os.getpid(), signal.SIGTERM)
            self.assertTrue(guard.preempted)
            self.assertEqual(guard.signal_name, "SIGTERM")

        lin = nn.Linear(4, 2)
        opt = torch.optim.AdamW(lin.parameters(), lr=1e-3)
        loss = lin(torch.ones(1, 4)).sum()
        loss.backward()
        opt.step()

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            save_trainer_state(d, optimizer=opt, epoch=2, global_step=150, micro_step=40, best_metric=0.42)
            opt2 = torch.optim.AdamW(lin.parameters(), lr=1e-3)
            st = load_trainer_state(d, optimizer=opt2)
            self.assertIsNotNone(st)
            self.assertEqual(st["epoch"], 2)
            self.assertEqual(st["global_step"], 150)
            self.assertEqual(st["micro_step"], 40)
            self.assertAlmostEqual(st["best_metric"], 0.42)

    def test_replay_skips_invalid_anchor_without_scrollback_flood(self):
        import io

        buf = io.StringIO()
        stream = "Hello <W_500>world.<AT>missing anchor</> Done."
        st = animate_stream(stream, speed=1e9, char_delay_ms=0.0, max_pause_ms=0.0, use_alt_screen=False, stream_out=buf)
        self.assertEqual(st.text, "Hello world. Done.")
        out = buf.getvalue()
        self.assertNotIn("\033[2J", out)
        self.assertIn("skipped 1 invalid op(s)", out)

    def test_buffer_constrained_anchor_and_numeric_payloads(self):
        class _MiniTok:
            def __init__(self):
                self.vocab = (
                    list(SPECIAL_TOKENS)
                    + ["Hello ", "world", "the ", "bl", "cook", "1", "2", "5", "9", "12", "99", "<bad>"]
                )
                self.tok2id = {t: i for i, t in enumerate(self.vocab)}
                self.all_special_ids = list(range(len(SPECIAL_TOKENS)))

            def __len__(self):
                return len(self.vocab)

            def convert_tokens_to_ids(self, t):
                return self.tok2id.get(t)

            def decode(self, ids, skip_special_tokens=False):
                return "".join(self.vocab[i] for i in ids)

            def batch_decode(self, seqs, skip_special_tokens=False):
                return [self.decode(s) for s in seqs]

        tok = _MiniTok()
        proc = EditorPhysicsLogitsProcessor(tok, prompt_len=1)
        # Buffer after prompt[0] + "Hello " + "world" + "<AT>"
        seq = torch.tensor([[0, tok.tok2id["Hello "], tok.tok2id["world"], tok.tok2id["<AT>"]]], dtype=torch.long)
        scores = torch.zeros((1, len(tok)), dtype=torch.float32)
        masked = proc(seq, scores.clone())[0]
        # "Hello " and "world" exist in buffer; "bl", "the ", "</>", "<bad>" must be -inf!
        self.assertTrue(torch.isfinite(masked[tok.tok2id["Hello "]]))
        self.assertTrue(torch.isfinite(masked[tok.tok2id["world"]]))
        self.assertFalse(torch.isfinite(masked[tok.tok2id["bl"]]))
        self.assertFalse(torch.isfinite(masked[tok.tok2id["</>"]] ))
        self.assertFalse(torch.isfinite(masked[tok.tok2id["<bad>"]]))

        # After emitting "Hello ", both "world" (continuation) and "</>" (valid close) are allowed; "bl" forbidden
        seq2 = torch.cat([seq, torch.tensor([[tok.tok2id["Hello "]]])], dim=1)
        masked2 = proc(seq2, scores.clone())[0]
        self.assertTrue(torch.isfinite(masked2[tok.tok2id["world"]]))
        self.assertTrue(torch.isfinite(masked2[tok.tok2id["</>"]] ))
        self.assertFalse(torch.isfinite(masked2[tok.tok2id["bl"]]))

        # Close anchor with "</>" -> cursor at 6 ("Hello |world"), then test <DEL> max_val=6
        seq3 = torch.cat([seq2, torch.tensor([[tok.tok2id["</>"], tok.tok2id["<DEL>"]]])], dim=1)
        masked3 = proc(seq3, scores.clone())[0]
        self.assertTrue(torch.isfinite(masked3[tok.tok2id["1"]]))
        self.assertTrue(torch.isfinite(masked3[tok.tok2id["5"]]))
        self.assertFalse(torch.isfinite(masked3[tok.tok2id["9"]]))
        self.assertFalse(torch.isfinite(masked3[tok.tok2id["12"]]))
        self.assertFalse(torch.isfinite(masked3[tok.tok2id["99"]]))

    def test_macro_quantile_scorer_penalizes_both_linear_and_spam(self):
        # Synthetic calibration band mimicking human macro stats
        scorer = MacroQuantileScorer(
            bands={
                "del_chars_per_100c": (1.8, 3.0, 0.7, True),
                "edits_per_100c": (0.65, 1.25, 0.35, True),
                "jumps_per_1kc": (1.8, 2.9, 0.6, True),
                "mid_doc_edit_frac": (0.2, 0.7, 0.25, False),
                "pauses_per_100c": (1.6, 2.3, 0.4, True),
                "burst_len_mean": (3.1, 3.7, 0.4, True),
                "typed_to_final_ratio": (1.05, 1.20, 0.12, False),
                "small_moves_per_1kc": (0.9, 2.1, 0.6, True),
            }
        )
        human_like = {
            "del_chars_per_100c": 11.0,
            "edits_per_100c": 1.6,
            "jumps_per_1kc": 11.0,
            "mid_doc_edit_frac": 0.45,
            "pauses_per_100c": 6.5,
            "burst_len_mean": 30.0,
            "typed_to_final_ratio": 1.12,
            "small_moves_per_1kc": 4.0,
        }
        too_linear = {
            "del_chars_per_100c": 0.5,
            "edits_per_100c": 0.15,
            "jumps_per_1kc": 1.5,
            "mid_doc_edit_frac": 0.02,
            "pauses_per_100c": 1.2,
            "burst_len_mean": 170.0,
            "typed_to_final_ratio": 1.00,
            "small_moves_per_1kc": 0.1,
        }
        spam_hack = {
            "del_chars_per_100c": 250.0,
            "edits_per_100c": 30.0,
            "jumps_per_1kc": 150.0,
            "mid_doc_edit_frac": 0.99,
            "pauses_per_100c": 60.0,
            "burst_len_mean": 3.0,
            "typed_to_final_ratio": 3.50,
            "small_moves_per_1kc": 80.0,
        }
        sh = scorer.score_features(human_like)
        sl = scorer.score_features(too_linear)
        ss = scorer.score_features(spam_hack)
        self.assertGreater(sh, 0.95)
        self.assertGreater(sh, sl + 0.45)
        self.assertGreater(sh, ss + 0.45)

    def test_proofread_to_exact_recovers_exact_essay_with_anchors(self):
        target = (
            "Learning to cook from scratch feels almost stubbornly slow. "
            "I burned the first batch of garlic on Sunday, so I rinsed the pot and started over."
        )
        # Simulate a realistic draft with 1 stray typo, 1 skipped phrase, and 1 extra word
        draft = (
            "Learning to cook from scratch feels almos stubbornly slow. "
            "I burned the first agarlic on Sunday, so I was just rinsed the pot and started over."
        )
        fixed = proofread_to_exact(draft, target, seed=42)
        self.assertEqual(decode_v2(fixed, soft_anchor=True), target)
        # Should use real <AT>/<BEFORE> anchors and natural pauses
        self.assertIn("<AT>", fixed)
        self.assertTrue(any(w in fixed for w in ("<W_1s>", "<W_2s>", "<W_5s>")))
        # Untouched when already exact
        self.assertEqual(proofread_to_exact(target, target), target)

    def test_long_essay_sectioning_and_rebase_disambiguates_anchors(self):
        p1 = "The city skyline glowed in amber light over the riverfront avenue."
        p2 = "The city skyline shifted behind gray clouds as the ferry docked."
        p3 = "By midnight every lantern along the pier had gone quiet."
        essay = f"{p1}\n\n{p2}\n\n{p3}"

        sections = split_essay_sections(essay, max_section_chars=90)
        self.assertEqual(len(sections), 3)
        rebuilt = "".join(t + s for t, s in sections)
        self.assertEqual(rebuilt, essay)

        # Section 2 repeats "The city skyline" from section 1 AND uses <JUMP_START> + <AT>
        # ending with cursor mid-section; rebasing must target section 2, never section 1!
        sec2_stream = (
            "city skyline shifted behind clouds as the ferry docked."
            "<JUMP_START>The "
            "<AT>behind </>gray "
        )
        prefix = p1 + "\n\n"
        rebased, doc_text = rebase_section_stream(sec2_stream, prefix, ensure_cursor_at_end=True)
        self.assertEqual(doc_text, prefix + p2)
        # Replaying prefix + rebased + "\n\n" + p3 must yield the exact full essay!
        full_stream = prefix + rebased + "\n\n" + p3
        self.assertEqual(decode_v2(full_stream, soft_anchor=True), essay)

    def test_int8_and_int4_weight_only_quantization(self):
        from typr.model import Int4WeightOnlyLinear, Int8WeightOnlyLinear, quantize_backbone_weights

        torch.manual_seed(0)
        lin = torch.nn.Linear(128, 64, bias=True)
        x = torch.randn(2, 5, 128)
        ref = lin(x)

        q8 = Int8WeightOnlyLinear.from_linear(lin, scale_dtype=torch.float32)
        out8 = q8(x)
        self.assertLess((out8 - ref).abs().max().item(), 0.05)

        q4 = Int4WeightOnlyLinear.from_linear(lin, group_size=64, scale_dtype=torch.float32)
        out4 = q4(x)
        self.assertLess((out4 - ref).abs().max().item(), 0.35)

        # Verify quantize_backbone_weights skips lm_head & embed_tokens while quantizing hidden layers
        class TinyLM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_tokens = torch.nn.Embedding(32, 64)
                self.q_proj = torch.nn.Linear(64, 64, bias=False)
                self.lm_head = torch.nn.Linear(64, 32, bias=False)

        m = TinyLM()
        n_q = quantize_backbone_weights(m, mode="int8", scale_dtype=torch.float32)
        self.assertEqual(n_q, 1)
        self.assertIsInstance(m.q_proj, Int8WeightOnlyLinear)
        self.assertIsInstance(m.lm_head, torch.nn.Linear)

    def test_token_loop_detector(self):
        from typr.generate import _has_token_loop

        self.assertFalse(_has_token_loop([1, 2, 3, 4, 5, 6, 7, 8]))
        # 4x repeating 4-token cycle (e.g. <W_500><MOVE_-1><W_500><MOVE_+1>)
        self.assertTrue(_has_token_loop([99, 100] + [10, 20, 10, 30] * 4))
        self.assertFalse(_has_token_loop([99, 100] + [10, 20, 10, 30] * 3))

    def test_qwerty_plausible_typos_and_inline_reconciliation(self):
        from typr.generate import _dedup_adjacent_waits, reconcile_macro_inline
        from typr.motor_net import ID_TO_MOTOR, char_to_id, plausible_motor_char_ids

        # Digits like '9' must never be plausible inside alphabetic words like 'arriving'
        ids = plausible_motor_char_ids("arriving", 3, list("arr"))
        chars = {ID_TO_MOTOR[i] for i in ids}
        self.assertIn("i", chars)
        self.assertIn("o", chars)  # QWERTY neighbor of 'i'
        self.assertIn("v", chars)  # lookahead transposition
        self.assertNotIn("9", chars)

        # Inline reconciliation silently fixes mid-word BPE garbles ('cupoed', 'corrente')
        # while turning plausible whole-word swaps ('hands' -> 'palms') into immediate false-starts
        target = "Mounted on our dashboards or cupped in our palms along the corridor."
        raw_macro = "Mounted on our dashboards or cupoed in our hands along the corrente."
        rec = reconcile_macro_inline(raw_macro, target, max_deferred_revisions=0, seed=42)
        self.assertEqual(decode_v2(rec, soft_anchor=True), target)
        self.assertNotIn("cupoed", rec)
        self.assertNotIn("corrente", rec)
        self.assertIn("hands", rec)
        self.assertIn("<DEL_5>", rec)

        # Adjacent waits collapse to the longer wait
        self.assertEqual(_dedup_adjacent_waits("hello<W_2s><W_500> world"), "hello<W_2s> world")

    def test_clamp_over_deletes_and_prune_botched_mid_doc_edits(self):
        from typr.generate import reconcile_macro_inline

        target = "Inside your own head. You memorized the curve of a river to head north or east, I felt calm."
        # 1) False start over-deletes past 'head. ' (14 chars instead of 10)
        # 2) Botched mid-doc edit jumps to 'head e' and mangles 'east or west' -> 'st oror wn'
        bad_macro = (
            "Inside your own head. You arrived<DEL>10</><DEL>6</>You memorized the curve of a river "
            "to head east or west, I felt calm."
            "<AT>head e</><DEL_1><MOVE_+>1</><DEL_1><MOVE_+>5</>or <MOVE_+>4</><DEL_2>wn"
            "<JUMP_END>"
        )
        cleaned = reconcile_macro_inline(bad_macro, target, max_deferred_revisions=1, seed=7)
        dec = decode_v2(cleaned, soft_anchor=True)
        # Never chews 'head.' and never creates 'oror' or 'st oror'
        self.assertIn("Inside your own head. You memorized", dec)
        self.assertNotIn("oror", cleaned)
        self.assertNotIn("head st", cleaned)
        # After proofread_to_exact, reaches 100% exact target
        exact = proofread_to_exact(cleaned, target, seed=7)
        self.assertEqual(decode_v2(exact, soft_anchor=True), target)

    def test_trajectory_cleanliness_penalty_catches_botched_edits(self):
        from typr.rewards import MACRO_QUANTILE_AXES, trajectory_cleanliness_penalty

        self.assertEqual(len(MACRO_QUANTILE_AXES), 14)
        target = "Inside your own head. You memorized the curve to head north or east, I felt calm."
        clean_stream = (
            "Inside your own head. You memorized the curve to head east or west, I felt calm."
            "<AT>east or west</><DEL>12</>north or east"
        )
        botched_stream = (
            "Inside your own head. You arrived<DEL>10</><DEL>6</>You memorized the curve "
            "to head east or west, I felt calm."
            "<AT>head e</><DEL_1><MOVE_+>1</><DEL_1><MOVE_+>5</>or <MOVE_+>4</><DEL_2>wn"
        )
        self.assertEqual(trajectory_cleanliness_penalty(clean_stream, target), 0.0)
        self.assertGreaterEqual(trajectory_cleanliness_penalty(botched_stream, target), 0.5)


if __name__ == "__main__":
    unittest.main()
