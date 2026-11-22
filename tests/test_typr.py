import json
from pathlib import Path
import pytest
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
from typr.data import (CompletionCollator, EventDataset, encode_example, event_text,
                       load_special_tokens, read_rows, setup_tokenizer)
from typr.events import normalize_reference, replay, score_streams, serialize
from typr.baseline import generate_baseline

@pytest.fixture()
def fixture(tmp_path):
    rows = [{"essay_id":str(i),"writer_id":str(i),"split":split,
             "final_text":"cat","events":"ca<W_500>r<DEL_1>t"}
            for i,split in enumerate(["train","train","val","test"])]
    data = tmp_path/"fixture.parquet"
    pq.write_table(pa.Table.from_pylist(rows),data)
    special = tmp_path/"special_tokens.json"
    special.write_text(json.dumps({"additional_special_tokens":
        ["<W_500>","<DEL_1>","<MOVE_-1>","<PASTE>","<END>"]}))
    raw = Tokenizer(models.BPE(unk_token="<UNK>"))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    raw.train_from_iterator(["cat", "car", "hello world", " x"],trainer=trainers.BpeTrainer(
        vocab_size=300,initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["<PAD>","<UNK>"]))
    tok = PreTrainedTokenizerFast(tokenizer_object=raw,pad_token="<PAD>",unk_token="<UNK>")
    setup_tokenizer(tok,load_special_tokens(special))
    model_dir = tmp_path/"tiny-qwen"
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tok),hidden_size=32,intermediate_size=64,
        num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,head_dim=16,
        max_position_embeddings=256,pad_token_id=tok.pad_token_id,
        bos_token_id=None,eos_token_id=tok.convert_tokens_to_ids("<END>"),tie_word_embeddings=True))
    model.save_pretrained(model_dir); tok.save_pretrained(model_dir)
    return rows,data,special,tok,model_dir

@pytest.mark.parametrize("raw,expected",[
    ("ca<W_500>r<DEL_1>t","cat"),
    ("abc<MOVE_-2><FDEL_1>X","aXc"),
    ("abc<MOVE_-2><SEL_2>Z","aZ"),
    ("<PASTE>cat<END>","cat"),
    ("hello\\<END>\\\\","hello<END>\\"),
    ("你a<DEL_1>好","你好"),
])
def test_native_replay(raw,expected):
    normalized = normalize_reference(raw)
    result = replay(normalized+"<END>")
    assert result.valid, result.error
    assert result.text==expected

@pytest.mark.parametrize("raw",["<DEL_1>","x<MOVE_+2>","<PASTE>x","<PASTE_END>","<BAD>",
                                    "x<END>z","x\\","<PASTE>x<END>","<START>x"])
def test_invalid(raw):
    assert not replay(raw).valid

def test_paste_marker_collision():
    stream = normalize_reference("<PASTE>\\<END><END>")
    assert stream=="<PASTE>\\<END><PASTE_END>"
    assert replay(stream+"<END>").text=="<END>"

def test_mask_padding_drop_and_roundtrip(fixture):
    rows,path,special,tok,_ = fixture
    row = rows[0]
    item = encode_example(row,tok)
    start = item["input_ids"].index(tok.convert_tokens_to_ids("<START>"))
    assert all(x==-100 for x in item["labels"][:start+1])
    assert item["labels"][start+1:]==item["input_ids"][start+1:]
    assert item["labels"][-1]==tok.convert_tokens_to_ids("<END>")
    assert encode_example(row,tok,len(item["input_ids"])-1) is None
    assert encode_example(row,tok,len(item["input_ids"])) is not None
    short = dict(row,final_text="",events="")
    batch = CompletionCollator(tok.pad_token_id)([item,encode_example(short,tok)])
    padding = batch["attention_mask"]==0
    assert torch.all(batch["labels"][padding]==-100)
    assert len(list(read_rows(path)))==4
    assert tok.decode(tok.encode(event_text(row),add_special_tokens=False),clean_up_tokenization_spaces=False)==event_text(row)

def test_leakage_and_duplicate(fixture,tmp_path):
    rows,_,_,_,_ = fixture
    rows[2]["writer_id"]="0"
    path = tmp_path/"leak.parquet"
    pq.write_table(pa.Table.from_pylist(rows),path)
    with pytest.raises(ValueError,match="leakage"):
        list(read_rows(path))
    rows[2]["writer_id"]="2"; rows[2]["essay_id"]="0"
    pq.write_table(pa.Table.from_pylist(rows),path)
    with pytest.raises(ValueError,match="Duplicate"):
        list(read_rows(path))

def test_baseline_and_metrics(fixture):
    rows,*_ = fixture
    preds = [generate_baseline(r["final_text"]) for r in rows]
    m = score_streams(preds,rows)
    assert m["exact_final_match_pct"]==100
    assert m["completed_stream_pct"]==100
    assert m["mean_char_edit_distance"]==0
    assert m["real_edit_rate"]>0
    assert generate_baseline("a<END>\\b")==generate_baseline("a<END>\\b")
    assert replay(generate_baseline("a<END>\\b")).text=="a<END>\\b"

@pytest.mark.parametrize('edit_weight,wait_power',[(1,0),(4,.5)])
def test_cpu_train_resume_and_generation(fixture,tmp_path,edit_weight,wait_power):
    from typr.cli import parser
    from typr.train import train
    rows,data,special,tok,model = fixture
    output = tmp_path/"run"
    cmd = ["train","--data",str(data),"--special-tokens",str(special),"--model",str(model),
        "--edit-weight",str(edit_weight),"--wait-power",str(wait_power),
        "--output",str(output),"--cpu","--max-steps","2","--grad-accum","1","--save-steps","1",
        "--eval-steps","1","--log-steps","1","--max-length","128","--sample-count","1","--max-new-tokens","8"]
    metrics = train(parser().parse_args(cmd))
    assert metrics["actual_steps"]==2
    assert metrics["nonpadding_tokens"]>0 and metrics["tokens_per_second"]>0
    checkpoint = output/"checkpoint-2"
    for name in ["optimizer.pt","scheduler.pt","rng_state.pth","trainer_state.json","tokenizer.json"]:
        assert (checkpoint/name).is_file(),name
    assert json.loads((output/"samples.json").read_text())["samples"][0]["synthetic"]
    cmd[cmd.index("--max-steps")+1]="3"
    resumed = train(parser().parse_args(cmd+["--resume","auto"]))
    assert resumed["actual_steps"]==1
    state = json.loads((output/"checkpoint-3/trainer_state.json").read_text())
    assert state["global_step"]==3


def test_literal_eos_not_a_special_target_token(fixture):
    *_,tok,model = fixture
    row = {"essay_id":"literal", "final_text":"<END>", "events":r"\<END>"}
    item = encode_example(row,tok)
    eos = tok.convert_tokens_to_ids("<END>")
    assert item["input_ids"].count(eos)==1
    assert item["labels"].count(eos)==1
