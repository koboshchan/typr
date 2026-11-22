import json
import random
import pytest
import torch
from typr.revision_train import make_tokenizer
from typr.revision_constrained import RevisionReplayProcessor,generate_batch
from typr.hybrid_inference import compose
from typr.revision import decode
from typr.events import replay

@pytest.fixture
def tok(tmp_path):
    return make_tokenizer([("cat dog","cat<SPAN>0:2<SPAN_END><POS>0<POS_END>dog"),
                           ("你好😀",r"\<END>\\")],tmp_path/"tok")

@pytest.mark.parametrize("target",["","cat","你好😀",r"<END>\x","a\n b  "])
@pytest.mark.parametrize("extra",[0,35])
def test_walk(tok,target,extra):
    probe = RevisionReplayProcessor(tok,target,1,500)
    budget = len(probe.repair("",0))+extra
    for seed in range(3):
        torch.manual_seed(seed)
        p = RevisionReplayProcessor(tok,target,1,budget)
        ids = [tok.convert_tokens_to_ids("<START>")]
        for _ in range(budget):
            scores = torch.randn(1,len(tok))
            scores[0,tok.convert_tokens_to_ids("<SPAN>")] += 6
            masked = p(torch.tensor([ids]),scores)
            ident = torch.multinomial(masked.softmax(-1),1).item()
            ids.append(ident)
            if ident == p.eos: break
        stream = tok.decode(ids[1:],clean_up_tokenization_spaces=False)
        result = replay(decode(stream))
        assert ids[-1] == p.eos
        assert result.valid and result.text == target

def test_coordinate_choices(tok):
    p = RevisionReplayProcessor(tok,"abcdefgh",1,300)
    p.text,p.cursor = "ab cd ef gh",11
    root = p.build(300)[p.special("<SPAN>")]
    leaves = []
    def walk(n):
        if None in n: leaves.append(n[None])
        for k,v in n.items():
            if k is not None: walk(v)
    walk(root)
    assert len({(a.text,a.cursor) for a in leaves}) > 3

def model():
    return {"population_speeds":[1],"typo_kinds":{"neighbor":1},
            "pause_probability":{"paragraph":1,"sentence":1,"word":1,"midword":0},
            "pause_samples":{"paragraph":[1000],"sentence":[1000],"word":[1000]},
            "typo_probability":1,"chars_before_noticing":[1],"notice_ms":[0],"fix_ms":[0]}

def test_mid_document_context():
    stream = "a. x<POS>3<POS_END>Q<SPAN>0:1<SPAN_END>B<END>"
    result = compose(stream,model(),3)
    assert replay(result).text == "B. Qx"
    assert replay(result).valid
    assert replay(result).pauses_ms == [1000,1000,1000]
    assert "<DEL_" in result
    clean = compose("a<W_60s><PASTE>b<PASTE_END><END>",
                    dict(model(),typo_probability=0,pause_probability={}))
    assert clean == "ab<END>"

def test_actual_qwen_batch(tok):
    from transformers import Qwen3Config,Qwen3ForCausalLM
    torch.set_num_threads(1)
    m = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tok),hidden_size=32,
        intermediate_size=64,num_hidden_layers=1,num_attention_heads=2,
        num_key_value_heads=1,head_dim=16,max_position_embeddings=512,
        pad_token_id=tok.pad_token_id,tie_word_embeddings=True)).eval()
    targets = ["cat","",r"\<END>","你好😀"]*2
    streams = generate_batch(m,tok,targets,budget=60,do_sample=False)
    for s,t in zip(streams,targets):
        assert replay(compose(s,model(),7)).text == t

def test_optimized_repair_equivalence(tok):
    from typr.events import escape
    rng = random.Random(345)
    target = "abc 你好😀\\<SPAN>\n"*20
    p = RevisionReplayProcessor(tok,target,1,5000)
    for _ in range(500):
        cut = rng.randrange(len(target)+1)
        text = target[:cut]
        if rng.random() < .8:
            text += "".join(rng.choice("abc你好😀 <>\\") for _ in range(rng.randrange(12)))
            text += target[rng.randrange(len(target)+1):]
        cursor = rng.randrange(len(text)+1)
        common = 0
        while common < min(len(text),len(target)) and text[common] == target[common]:
            common += 1
        old, endcursor = (),cursor
        if common < len(text):
            old += p.span(common,len(text))
            endcursor = common
        if common < len(target):
            if endcursor != common:
                old += p.pos(common)
            old += tuple(tok.encode(escape(target[common:]),add_special_tokens=False,
                                    split_special_tokens=True))
        old += (p.eos,)
        assert p.common(text) == common
        assert p.repair(text,cursor) == old
        assert p.repair_length(text,cursor) == len(old)
