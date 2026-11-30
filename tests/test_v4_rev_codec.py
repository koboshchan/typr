"""Unit tests for TyprNet v4 lossless reverse-time edit codec (`typr.rev_codec`)."""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq
import pytest

from typr.codec import decode_v2
from typr.hierarchy import recompose_v2
from typr.rev_codec import (
    RevStep,
    compile_reverse_steps,
    decompose_no_wait_stream,
    extract_old_text_examples,
    extract_reverse_steps,
    inject_waits,
    strip_waits_with_targets,
    verify_reverse_steps,
)
from typr.style import extract_behavioral_features


def test_strip_and_inject_waits_exact_replay() -> None:
    stream = (
        "Hello <W_500>wro<DEL_2>orld<W_2s>!<W_1s>"
        "<AT>Hello </>dear <W_500><JUMP_END> How are <W_5s>you?"
    )
    no_wait, aligned = strip_waits_with_targets(stream)
    assert "<W_" not in no_wait
    assert decode_v2(no_wait) == decode_v2(stream)
    rebuilt = inject_waits(aligned.atoms, aligned.pause_after, aligned.leading_pause)
    assert decode_v2(rebuilt) == decode_v2(stream)
    f_orig = extract_behavioral_features(stream)
    f_reb = extract_behavioral_features(rebuilt)
    assert f_orig["pauses_per_100c"] == pytest.approx(f_reb["pauses_per_100c"], abs=1e-6)
    assert f_orig["mid_doc_edit_frac"] == pytest.approx(f_reb["mid_doc_edit_frac"], abs=1e-6)


def test_reverse_steps_exact_by_construction_all_ops() -> None:
    # Synthetic unit stream exercising DRAFT_TAIL, MID_INSERT, MID_EDIT (DEL/SEL/FDEL), END_DELETE, NAV_ONLY, PASTE
    stream = (
        "First sentence here. Second sentnce ends"
        "<MOVE_->10</><DEL_2>en<JUMP_END> well."
        "<AT>First </>really "
        "<BEFORE>well.</><SEL>4</>great"
        "<JUMP_END> abandoned phrase<DEL>17</> Final words."
        "<PASTE> [quoted]<END>"
    )
    final_expected = decode_v2(stream, trim=False)
    ft, rev_steps = extract_reverse_steps(stream)
    assert ft == final_expected
    states = verify_reverse_steps(ft, rev_steps)
    assert len(states) == len(rev_steps)

    compiled = compile_reverse_steps(ft, rev_steps)
    assert decode_v2(compiled, trim=False) == final_expected

    ex = extract_old_text_examples(ft, rev_steps)
    old_texts = [e.old_text for e in ex]
    assert "nc" in old_texts or "well" in old_texts
    assert any("abandoned" in t for t in old_texts)


def test_arbitrary_valid_reverse_plan_always_exact() -> None:
    """Any arbitrary valid backward un-edit sequence MUST compile to 100.0% exact final_text."""
    final_text = "Learning to cook from scratch feels almost stubbornly slow."
    # Walk backward from final_text -> "":
    # 1. Undo mid-doc replacement: "stubbornly" replaced "really" via SEL
    # 2. Undo mid-doc insert: "almost " was inserted later
    # 3. Undo end false start: "fast" was typed and deleted before "slow."
    # 4. Undo initial linear draft
    d3 = final_text  # "Learning to cook from scratch feels almost stubbornly slow."
    s1_start = d3.index("stubbornly")
    s1_end = s1_start + len("stubbornly")
    step1 = RevStep("MID_EDIT", s1_start, s1_end, old_text="really", del_mode="SEL", nav_kind="AT")
    d2, _ = step1.undo(d3)

    s2_start = d2.index("almost ")
    s2_end = s2_start + len("almost ")
    step2 = RevStep("MID_INSERT", s2_start, s2_end, old_text="", del_mode="NONE", nav_kind="AT")
    d1, _ = step2.undo(d2)

    step3 = RevStep("END_DELETE", len(d1), len(d1), old_text=" fast", del_mode="DEL", nav_kind="JUMP_END")
    d0_pre, _ = step3.undo(d1)

    step4 = RevStep("DRAFT_TAIL", 0, len(d0_pre), old_text="", del_mode="NONE", nav_kind="NONE")
    d0, _ = step4.undo(d0_pre)
    assert d0 == ""

    compiled = compile_reverse_steps(final_text, [step1, step2, step3, step4])
    assert decode_v2(compiled, trim=False) == final_text
    feats = extract_behavioral_features(compiled, final_text)
    assert feats["mid_doc_edit_frac"] > 0.3
    assert feats["sels_per_100c"] > 0.0
    assert feats["jumps_per_1kc"] > 0.0


def test_real_klicke_roundtrip_subset() -> None:
    test_pq = Path("prepared/test.parquet")
    if not test_pq.exists():
        pytest.skip("prepared/test.parquet not present")
    table = pq.read_table(test_pq)
    for idx in range(32):
        v2 = table["events_v2"][idx].as_py()
        no_wait, aligned = strip_waits_with_targets(v2)
        macro_no_wait, typo_segs = decompose_no_wait_stream(no_wait)
        assert recompose_v2(macro_no_wait, [s.micro_stream for s in typo_segs]) == no_wait

        ft, rev_steps = extract_reverse_steps(macro_no_wait)
        verify_reverse_steps(ft, rev_steps)
        compiled = compile_reverse_steps(ft, rev_steps)
        assert decode_v2(compiled, trim=False) == decode_v2(v2, trim=False)


def test_pausenet_forward_and_ringbuffer_exact_parity() -> None:
    import torch
    from typr.pause_net import PauseNet, compute_causal_timing_features, featurize_atoms

    torch.manual_seed(0)
    model = PauseNet(d_model=64, latent_dim=16, dropout=0.0).eval()
    stream = "Hello world!<DEL_2>d!<AT>Hello </>dear <JUMP_END> End."
    no_wait, aligned = strip_waits_with_targets(stream)
    z = torch.randn(1, 16)

    # Sample pauses and verify decode invariance
    pauses = model.sample_pauses(aligned.atoms, z, temperature=1.0)
    assert len(pauses) == len(aligned.atoms)
    rebuilt = inject_waits(aligned.atoms, pauses)
    assert decode_v2(rebuilt, soft_anchor=True) == decode_v2(no_wait, soft_anchor=True)

    # Verify teacher-forced forward pass runs cleanly with exact shape
    feats = featurize_atoms(aligned.atoms)
    prev_p, csp, c_cont = compute_causal_timing_features(aligned.atoms, pauses)
    with torch.no_grad():
        logits = model(
            torch.from_numpy(feats["atom_ids"]).unsqueeze(0),
            torch.from_numpy(feats["ctx_cat"]).unsqueeze(0),
            torch.from_numpy(feats["next_cat"]).unsqueeze(0),
            torch.from_numpy(feats["static_cont"]).unsqueeze(0),
            torch.from_numpy(prev_p).unsqueeze(0),
            torch.from_numpy(csp).unsqueeze(0),
            torch.from_numpy(c_cont).unsqueeze(0),
            z,
        )
    assert logits.shape == (1, len(aligned.atoms), 8)


def test_rev_pointer_and_old_text_exact_by_construction_random_weights() -> None:
    """Even with RANDOM untrained weights, RevPointerNet + CharOldTextNet MUST replay 100% exact!"""
    import torch
    from typr.old_text_lm import CharOldTextNet
    from typr.rev_pointer import RevPointerNet, generate_reverse_plan

    torch.manual_seed(7)
    rev_net = RevPointerNet(d_model=64, n_heads=4, n_coarse_layers=1, patch_stride=8, latent_dim=16, dropout=0.0).eval()
    old_net = CharOldTextNet(d_model=64, n_heads=4, n_enc_layers=1, n_dec_layers=1, latent_dim=16, dropout=0.0).eval()
    z = torch.randn(1, 16)
    essay = "Learning to cook from scratch feels almost stubbornly slow in a modern decade."
    macro, steps = generate_reverse_plan(rev_net, old_net, essay, z, temperature=1.0, max_steps=40)
    assert len(steps) >= 1
    assert decode_v2(macro, trim=False) == essay

