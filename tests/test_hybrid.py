import json
import random
import pytest
from typr.events import replay, parse
from typr.hybrid import (split_layers, normalize_writer, fit, generate,
                         pause_observations, typo_kind)
from typr.revision import encode,decode
from typr.revision_train import make_tokenizer,encode_pair

@pytest.mark.parametrize("s,count",[
    ("ca<W_500>r<DEL_1>t",1),
    ("teh<DEL_2>he",1),
    ("abc<DEL_1>c",0),
    ("abc<DEL_1>continue",0),
    ("abc<W_5s><DEL_1>d",0),
    ("abc<MOVE_-1><DEL_1>d",0),
    ("<PASTE>abc<PASTE_END><DEL_1>d",0),
    ("你好x<DEL_1>好",1),
    ("abcd<DEL_4>efgh",0),
    ("ar<DEL_1><W_500>t",1),
])
def test_split(s,count):
    cleaned,records = split_layers(s)
    assert len(records)==count
    assert replay(cleaned).valid
    assert replay(cleaned).text == replay(s).text

def test_normalization():
    x = normalize_writer([500,500,1000])
    assert x["speed_ms"]==500
    assert x["values"][0]["percentile"]==pytest.approx(1/3)
    assert normalize_writer([500])["values"][0]["log_z"]==0
    assert normalize_writer([])["speed_ms"] is None

@pytest.mark.parametrize("s",[
    "abc<DEL_1>d", "abc<MOVE_-2><FDEL_1>x",
    "abc<MOVE_-2><SEL_2>你好",r"\<SPAN>\\abc<DEL_2>xy",
    "<PASTE>abc<PASTE_END><DEL_1>d",
])
def test_span(s):
    encoded = encode(s)
    assert not any(k.startswith(("DEL_","FDEL_","SEL_")) for k,_ in parse(encoded))
    assert replay(decode(encoded)).text == replay(s).text

@pytest.mark.parametrize("s",["<SPAN>0:0<SPAN_END>","<SPAN>-1:2<SPAN_END>","<SPAN>0:99<SPAN_END>","<DEL_1>","<SPAN_END>"])
def test_bad_span(s):
    with pytest.raises(ValueError):
        decode(s)

def test_fit_generate(tmp_path):
    rows = [{"split":"train","writer_id":"a","events":"ca<W_500>r<DEL_1>t"}]
    m = fit(rows)
    with pytest.raises(ValueError,match="training"):
        fit([{**rows[0],"split":"test"}])
    m["typo_probability"] = 1
    for kind in ("neighbor","doubled","skipped","transposed","other"):
        m["typo_kinds"]={kind:1}
        for seed in range(20):
            text = "hello 你好 world.\n<END>\\ abc"
            stream = generate(text,m,seed)
            assert replay(stream).valid
            assert replay(stream).text==text
            assert stream==generate(text,m,seed)
    assert typo_kind("ba","ab")=="transposed"

def test_fuzz_layer_and_span():
    rng = random.Random(37)
    for _ in range(200):
        text = "".join(rng.choice("abc 你好") for _ in range(12))
        n = rng.randint(1, min(3,len(text)))
        from typr.events import escape
        stream = escape(text)+"<DEL_"+str(n)+">"+escape("".join(rng.choice("ab 好") for _ in range(4)))
        clean,_ = split_layers(stream)
        assert replay(clean).text == replay(stream).text
        assert replay(decode(encode(clean))).text == replay(stream).text


def test_context():
    obs,opps = pause_observations("ab<W_500> <W_1s>x. <W_2s>\n<W_5s>y")
    assert [c for c,_ in obs]==["midword","word","sentence","paragraph"]

def test_revision_tokenization(tmp_path):
    target=encode("ca<DEL_1>t")
    tok=make_tokenizer([("ct",target)],tmp_path/"tok")
    assert "<DEL_1>" not in tok.get_vocab()
    unseen = encode("abcdef<MOVE_-4><DEL_1>x")
    assert encode_pair({"final_text":"axcdef","target":unseen},tok,200)
    item=encode_pair({"final_text":"ct","target":target},tok,100)
    assert item and item["labels"][0]==-100
    assert encode_pair({"final_text":"ct","target":target},tok,1) is None
    with pytest.raises(ValueError):
        encode_pair({"final_text":"ct","target":"<DEL_1>"},tok,100)
