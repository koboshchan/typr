import pytest
import torch
from typr.constrained import ExactReplayProcessor
from typr.events import replay
from typr.evaluate import sample_rows
from test_typr import fixture


@pytest.mark.parametrize("target", ["cat", "", "你好😀", r"<END>\x", "a\n b  "])
@pytest.mark.parametrize("seed", [0, 1, 42])
def test_budget_safe_random_walk(fixture, target, seed):
    *_, tok, _ = fixture
    prompt = [tok.convert_tokens_to_ids("<START>")]
    minimum = len(tok.encode(target.replace("\\", "\\\\").replace("<", "\\<"),
                              add_special_tokens=False, split_special_tokens=True))+1
    proc = ExactReplayProcessor(tok, target, len(prompt), minimum+40)
    ids = list(prompt)
    torch.manual_seed(seed)
    for _ in range(proc.budget):
        scores = torch.randn(1, len(tok))
        masked = proc(torch.tensor([ids]), scores)
        token = torch.multinomial(masked.softmax(-1), 1).item()
        ids.append(token)
        if token == proc.eos:
            break
    stream = tok.decode(ids[len(prompt):], clean_up_tokenization_spaces=False)
    result = replay(stream)
    assert result.valid, (stream, result.error)
    assert result.text == target
    assert ids[-1] == proc.eos
    assert len(ids)-len(prompt) <= proc.budget


def test_fail_closed(fixture):
    *_, tok, _ = fixture
    with pytest.raises(ValueError, match="budget"):
        ExactReplayProcessor(tok, "cat", 1, 1)
    with pytest.raises(ValueError):
        ExactReplayProcessor(tok, "", 1, 4, pause_temperature=0)
    proc = ExactReplayProcessor(tok, "", 1, 4)
    with pytest.raises(ValueError, match="one sequence"):
        proc(torch.ones(2, 1, dtype=torch.long), torch.zeros(2, len(tok)))


def test_sampling_tiny_model(fixture):
    from transformers import AutoModelForCausalLM
    rows, _, _, tok, path = fixture
    model = AutoModelForCausalLM.from_pretrained(path)
    before = model.training
    result = sample_rows(model, tok, rows[:1], max_length=256,
                         max_new_tokens=40, constrained=True, edit_bias=2)
    assert result["metrics"]["exact_final_match_pct"] == 100
    assert result["metrics"]["completed_stream_pct"] == 100
    assert model.training == before


def test_exact_minimum_and_adversarial_edits(fixture):
    *_, tok, _ = fixture
    for target in ["cat", "😀<END>\\", ""]:
        for extra in [0, 30]:
            probe = ExactReplayProcessor(tok, target, 1, 256)
            budget = len(probe.repair())+extra
            proc = ExactReplayProcessor(tok, target, 1, budget, edit_bias=100)
            ids = [tok.convert_tokens_to_ids("<START>")]
            for _ in range(budget):
                scores = torch.zeros(1, len(tok))
                scores[0, proc.delete] = 1000
                token = proc(torch.tensor([ids]), scores).argmax(-1).item()
                ids.append(token)
                if token == proc.eos:
                    break
            result = replay(tok.decode(ids[1:], clean_up_tokenization_spaces=False))
            assert ids[-1] == proc.eos
            assert result.valid and result.text == target


def test_pause_temperature_preserves_mass(fixture):
    *_, tok, _ = fixture
    scores = torch.randn(1, len(tok))
    a = ExactReplayProcessor(tok, "cat", 1, 100)
    b = ExactReplayProcessor(tok, "cat", 1, 100, pause_temperature=2)
    ids = torch.tensor([[tok.convert_tokens_to_ids("<START>")]])
    x, y = a(ids, scores.clone()), b(ids, scores.clone())
    waits = [i for i, _ in a.waits]
    assert torch.allclose(x[0, waits].logsumexp(0), y[0, waits].logsumexp(0))


def test_batched_independent_masks_and_finished_padding(fixture):
    from typr.constrained import BatchedExactReplayProcessor
    *_, tok, _ = fixture
    targets = ["cat", "", "你好😀", r"<END>\\x"]
    prompt = [tok.convert_tokens_to_ids("<START>")]
    budget = 120
    proc = BatchedExactReplayProcessor(tok, targets, 1, budget)
    ids = torch.tensor([prompt]*len(targets))
    done = [False]*len(targets)
    streams = [[] for _ in targets]
    torch.manual_seed(42)
    for _ in range(budget):
        scores = torch.randn(len(targets), len(tok))
        out = proc(ids, scores)
        next_ids = torch.multinomial(out.softmax(-1), 1)
        for j, value in enumerate(next_ids[:, 0].tolist()):
            if not done[j]:
                streams[j].append(value)
                done[j] = value == proc.processors[j].eos
        ids = torch.cat([ids, next_ids], dim=1)
        if all(done):
            break
    assert all(done)
    for target, stream in zip(targets, streams):
        check = replay(tok.decode(stream, clean_up_tokenization_spaces=False))
        assert check.valid and check.text == target
    with pytest.raises(ValueError, match="Batch changed"):
        proc(ids[:1], scores[:1])


def test_optimized_repairs_match_literal_witness(fixture):
    *_, tok, _ = fixture
    target = "cat你好<END>\\x"
    proc = ExactReplayProcessor(tok, target, 1, 200)
    for base in ["", "cat", "catX", target, target+"oops"]:
        proc.text = base
        for candidate in [base, base[:-1], base+"x", base+"你", target, "unrelated"]:
            common = 0
            while common < min(len(candidate), len(target)) and candidate[common] == target[common]:
                common += 1
            expected = [proc.delete]*(len(candidate)-common)+proc.literal(target[common:])+[proc.eos]
            assert proc.repair(candidate) == expected


@pytest.mark.parametrize("seed", [0, 42])
def test_batch_matches_independent_singleton_masks_and_replays(fixture, seed):
    from typr.constrained import BatchedExactReplayProcessor
    *_, tok, _ = fixture
    targets = ["", "cat", "你好😀", "a\n b  ", r"<END>\\x"]
    width, budget = 4, 110
    start = tok.convert_tokens_to_ids("<START>")
    prompt = [tok.pad_token_id]*(width-1)+[start]
    batched = BatchedExactReplayProcessor(tok, targets, width, budget)
    singles = [ExactReplayProcessor(tok, target, width, budget) for target in targets]
    histories = [list(prompt) for _ in targets]
    outputs = [[] for _ in targets]
    ended = [False]*len(targets)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(budget):
        scores = torch.randn(len(targets), len(tok), generator=generator)
        mask = batched(torch.tensor(histories), scores.clone())
        for j, singleton in enumerate(singles):
            if ended[j]:
                assert mask[j, singleton.eos] == 0
                assert torch.isfinite(mask[j]).sum() == 1
                histories[j].append(tok.pad_token_id)
                continue
            separate = singleton(torch.tensor([histories[j]]), scores[j:j+1].clone())
            assert torch.equal(mask[j], separate[0])
            assert batched.processors[j].text == singleton.text
            assert batched.processors[j].pending == singleton.pending
            assert batched.processors[j].seen == singleton.seen
            assert batched.processors[j].forced_tokens == singleton.forced_tokens
            # Identical per-row random variate, avoiding batch RNG-shape effects.
            token = torch.multinomial(separate.softmax(-1), 1, generator=generator).item()
            histories[j].append(token)
            outputs[j].append(token)
            ended[j] = token == singleton.eos
        if all(ended):
            break
    assert all(ended)
    for target, output in zip(targets, outputs):
        result = replay(tok.decode(output, clean_up_tokenization_spaces=False))
        assert result.valid and result.text == target
        assert len(output) <= budget
