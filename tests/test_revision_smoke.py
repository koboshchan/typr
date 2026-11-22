"""Offline tiny Qwen smoke exercises the revision-only training entrypoint."""
import json
from typr.revision_train import make_tokenizer,run

def test_revision_cpu_smoke(tmp_path):
    data=tmp_path/"data";data.mkdir()
    make_tokenizer([("cat","cat")],data/"tokenizer")
    for split in ("train","val"):
        (data/(split+".jsonl")).write_text(json.dumps({"final_text":"cat","target":"cat"})+"\n")
    report=run(data,tmp_path/"out",max_steps=1,max_length=64)
    assert report["cpu"] and report["tiny_random_smoke"]
    assert report["steps"]==1
    assert report["train"]["train_loss"] > 0
    assert report["validation"]["eval_loss"] > 0
