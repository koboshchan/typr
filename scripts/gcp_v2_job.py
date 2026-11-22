"""One bounded correction run, private artifacts only. Invoked by setup_v2.sh."""
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import time
import traceback

ROOT=Path.home()/"typr-run";ROOT.mkdir(exist_ok=True);os.chdir(ROOT)
os.environ["HF_TOKEN"]=(Path.home()/".typr-hf-token").read_text().strip()
os.environ.update(TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="8",
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",HF_HUB_DISABLE_PROGRESS_BARS="1")
from huggingface_hub import HfApi,snapshot_download
REPO="koboshchan/typr-ckpt";PREFIX="runs/gcp-flex-v2"
V1_REV="d45f3cfb1b22958e0f56200939809ebfe1792229"
api=HfApi();assert api.model_info(REPO).private
result=ROOT/"results";result.mkdir(exist_ok=True);deadline=time.monotonic()+9200

def save(name,data):
    p=result/name;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2));return p

def upload_file(p):
    api.upload_file(repo_id=REPO,path_or_fileobj=str(p),
        path_in_repo=PREFIX+"/results/"+str(p.relative_to(result)))

def small_bundle():
    small=ROOT/"bundle";small.mkdir(exist_ok=True)
    for p in result.rglob("*"):
        if p.is_file() and p.suffix in [".json",".txt"] and not any(
            x.startswith("checkpoint-") or x=="final" for x in p.parts):
            dest=small/p.relative_to(result);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    api.upload_folder(repo_id=REPO,folder_path=str(small),path_in_repo=PREFIX+"/results",
        commit_message="v2 private synthetic results bundle")
try:
    import torch,transformers
    from transformers import AutoModelForCausalLM,set_seed
    from typr.tokenizer import load_tokenizer
    from typr.data import read_rows,load_special_tokens,setup_tokenizer,encode_example
    from typr.batched_eval import evaluate_batches,decoder_score
    from typr.events import score_streams
    save("hardware.json",{"gpu":torch.cuda.get_device_name(),"torch":torch.__version__,
        "transformers":transformers.__version__,"vram":torch.cuda.get_device_properties(0).total_memory})
    data=snapshot_download("koboshchan/klicke-events",repo_type="dataset",revision="b9e4dff",
        local_dir=str(ROOT/"data"))
    previous=snapshot_download(REPO,revision=V1_REV,allow_patterns=["runs/gcp-flex-nov21/final/**",
        "runs/gcp-flex-nov21/results/test-eval.json"],local_dir=str(ROOT/"v1"))
    source=str(Path(previous)/"runs/gcp-flex-nov21/final")
    rows=list(read_rows(data+"/data"));tokens=load_special_tokens(data+"/special_tokens.json")
    tok=load_tokenizer(source);base=load_tokenizer("Qwen/Qwen3-0.6B");setup_tokenizer(base,tokens)
    assert tok.get_vocab()==base.get_vocab(),"Changed token IDs, abort"
    a=json.loads(tok.backend_tokenizer.to_str());b=json.loads(base.backend_tokenizer.to_str())
    assert a["model"]==b["model"] and a["pre_tokenizer"]==b["pre_tokenizer"],"Changed Qwen regex/merges"
    digest=hashlib.sha256()
    for row in rows:
        x=encode_example(row,tok,32768);y=encode_example(row,base,32768)
        assert x==y, "Base/v1 tokenization mismatch"
        digest.update(json.dumps(x,sort_keys=True).encode())
    save("tokenizer_audit.json",{"warning":"Transformers 4.57.6 local-config Mistral false positive",
        "model_type":"qwen3","fix_mistral_regex":False,"vocab_identical":True,"regex_identical":True,
        "bpe_model_identical":True,"all_rows_identical":len(rows),"encoding_sha256":digest.hexdigest(),
        "v1_revision":V1_REV})
    save("run_config.json",{"initialization":"v1 final, reset optimizer and schedule",
        "epochs":1,"lr":3e-5,"edit_weight":4,"wait_power":.35,"wait_floor":.15,
        "train_seconds_cap":3200,"vm_lifetime_seconds":10800,
        "train_context":8192,"eval_context":16384,"split_selection":"validation only",
        "wait_rationale":"downweight rare buckets using TRAIN frequency, not inverse frequency",
        "selection_objective":"2*relative edit gap + pause TV + 2*invalid + unfinished + min(2,CER)"})
    cmd=["python","-m","typr","train","--data",data+"/data","--special-tokens",data+"/special_tokens.json",
        "--model",source,"--output",str(result/"training"),"--epochs","1","--lr","3e-5",
        "--edit-weight","4","--wait-power",".35","--wait-floor",".15","--batch-size","1","--grad-accum","4",
        "--save-steps","500","--save-total-limit","1","--eval-steps","500","--eval-limit","32",
        "--log-steps","10","--max-seconds","3200","--sample-count","0","--skip-final-eval",
        "--mirror-repo",REPO,"--hub-prefix",PREFIX]
    subprocess.run(cmd,check=True,timeout=4100)
    final=result/"training/final"
    api.upload_folder(repo_id=REPO,folder_path=str(final),path_in_repo=PREFIX+"/final",
        commit_message="v2 edit-weighted final bf16 model")
    for name in ["benchmark.json","loss_curve.json","data_stats.json","trainer_state.json","token_weights.json"]:
        p=result/"training"/name
        if p.exists():upload_file(p)
    small_bundle()
    model=AutoModelForCausalLM.from_pretrained(final,torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",trust_remote_code=False).cuda().eval()
    tok=load_tokenizer(final)
    val=[r for r in rows if r["split"]=="val"]
    random.Random(42).shuffle(val);val=val[:16]
    sweep=[];sweep_deadline=min(deadline-4000,time.monotonic()+1500)
    for temp,top_p in [(.6,.9),(.8,.9),(.8,.95),(1.,.9),(1.,.95),(1.1,.95)]:
        if time.monotonic()>sweep_deadline-60:break
        set_seed(42)
        r=evaluate_batches(model,tok,val,result/f"val-t{temp}-p{top_p}.json",temp,top_p,
            batch_size=8,sample_seconds=100,deadline=sweep_deadline,on_progress=upload_file)
        sweep.append({"temperature":temp,"top_p":top_p,"metrics":r["metrics"],
            "score":decoder_score(r["metrics"]),"samples":r["metrics"]["samples"]})
    # Never compare candidates on different sample counts.
    eligible=[s for s in sweep if s["samples"]==len(val)]
    if not eligible:raise RuntimeError("No complete validation candidate; no test-set tuning fallback")
    chosen=min(eligible,key=lambda s:s["score"])
    save("decoder-selection.json",{"split":"val","essay_ids":[r["essay_id"] for r in val],
        "objective":"2*relative edit gap + pause TV + 2*invalid + unfinished + min(2,CER)",
        "candidates":sweep,"chosen":chosen})
    upload_file(result/"decoder-selection.json")
    tests=[r for r in rows if r["split"]=="test"]
    set_seed(43)
    tested=evaluate_batches(model,tok,tests,result/"test-eval.json",chosen["temperature"],chosen["top_p"],
        batch_size=8,sample_seconds=240,deadline=deadline,on_progress=upload_file)
    old=json.loads((Path(previous)/"runs/gcp-flex-nov21/results/test-eval.json").read_text())
    old_ids={str(r["essay_id"]) for r in old["samples"]}
    matched=[(s,r) for s,r in zip(tested["samples"],tests) if str(s["essay_id"]) in old_ids]
    summary={"synthetic":True,"v2_test":tested["metrics"],"v1_original_90":old["metrics"],
        "v2_on_v1_ids":score_streams([s["events"] for s,r in matched],[r for s,r in matched]),
        "decoder":chosen,"requested_test":len(tests),"evaluated_test":len(tested["samples"]),
        "ended_pct":100*sum(s["ended"] for s in tested["samples"])/len(tested["samples"]),
        "comparison_caveat":"v1 sequential 55s .8/.95 8192 context; v2 batched 240s validation-tuned 16384 context. Not controlled architecture-only A/B."}
    save("summary.json",summary);upload_file(result/"summary.json")
except Exception:
    (result/"failure.txt").write_text(traceback.format_exc());traceback.print_exc()
finally:
    try:small_bundle()
    finally:(Path.home()/"typr-job-done").write_text("done")
