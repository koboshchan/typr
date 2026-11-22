"""Local paired CPU smoke. No remote calls, allocations or raw essay export."""
import json
import os
import time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from typr.tokenizer import load_tokenizer
from typr.data import read_rows
from typr.evaluate import sample_rows
from typr.events import escape

torch.set_num_threads(2)
checkpoint = next(Path("/home/kit/.cache/huggingface/hub/models--koboshchan--typr-ckpt/snapshots").glob("d45f3cfb*/runs/gcp-flex-nov21/final"))
tok = load_tokenizer(str(checkpoint))
rows = [r for r in read_rows("/home/kit/klicke-events/data") if r["split"] == "test"]
rows.sort(key=lambda r: (len(tok.encode(r["final_text"], add_special_tokens=False)), r["essay_id"]))
rows = rows[:2]
model = AutoModelForCausalLM.from_pretrained(checkpoint, torch_dtype=torch.float32, attn_implementation="sdpa", local_files_only=True)
result = {"checkpoint_revision":checkpoint.parts[-4], "checkpoint":"runs/gcp-flex-nov21/final",
          "selection":"two shortest test essays by prompt-token length; CPU smoke only, not representative",
          "essay_ids":[r["essay_id"] for r in rows], "seed":42, "temperature":0.8,
          "max_new_tokens":384,"max_length":2048,"device":"cpu","modes":{}}
for name, opts in [("v1", {}), ("constrained", {"constrained":True}),
                    ("constrained_calibrated", {"constrained":True,"edit_bias":2.0,"pause_temperature":1.3})]:
    torch.manual_seed(42)
    started = time.monotonic()
    sampled = sample_rows(model, tok, rows, max_length=2048, max_new_tokens=384, temperature=.8, **opts)
    mode = {"metrics":sampled["metrics"], "seconds":time.monotonic()-started, "options":opts,
            "generated_tokens":[s["generated_tokens"] for s in sampled["samples"]],
            "forced_macro_tokens":[s["forced_macro_tokens"] for s in sampled["samples"]]}
    p, q = (mode["metrics"][k]["fractions"] for k in ("predicted_pause_histogram","real_pause_histogram"))
    mode["pause_total_variation"] = sum(abs(a-b) for a,b in zip(p,q))/2
    result["modes"][name] = mode
    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/v3-cpu-smoke.json").write_text(json.dumps(result, indent=2))
    print(name, json.dumps(mode), flush=True)
