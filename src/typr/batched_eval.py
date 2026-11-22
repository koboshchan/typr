"""Bounded batched synthetic evaluation, with validation-only decoder selection."""
import json
import math
import time
from pathlib import Path
import torch
from .data import START, END
from .events import replay, score_streams

def decoder_score(metrics):
    """Predeclared calibration objective, lower is better; never fitted on test."""
    p=metrics["predicted_pause_histogram"]["fractions"]
    q=metrics["real_pause_histogram"]["fractions"]
    edit_gap=abs(metrics["predicted_edit_rate"]-metrics["real_edit_rate"])/max(.01,metrics["real_edit_rate"])
    tv=.5*sum(abs(a-b) for a,b in zip(p,q))
    return (2*edit_gap + tv + 2*(1-metrics["valid_stream_pct"]/100)
        + (1-metrics["completed_stream_pct"]/100)
        + min(2,metrics["mean_normalized_char_edit_distance"]))

def evaluate_batches(model, tok, rows, output, temperature=.8, top_p=.95,
        batch_size=8, sample_seconds=180, deadline=None, on_progress=None,
        max_length=16384, max_new_tokens=15562):
    """Left pad prompts; an independent END stops each sequence.

    max_time is a batch wall-clock bound, NOT an equal per-sample compute budget.
    """
    start=time.monotonic(); records=[];preds=[];used=[]
    old_side=tok.padding_side;tok.padding_side="left"
    old_cache=model.config.use_cache;model.config.use_cache=True;model.eval()
    try:
        for begin in range(0,len(rows),batch_size):
            if deadline is not None and time.monotonic()>deadline-30:break
            batch=rows[begin:begin+batch_size]
            encoded=[tok.encode(r["final_text"],add_special_tokens=False,split_special_tokens=True)
                +[tok.convert_tokens_to_ids(START)] for r in batch]
            width=max(map(len,encoded)); available=min(max_new_tokens,max_length-width)
            if available<1:raise ValueError("Prompt exceeds context")
            device=next(model.parameters()).device
            ids=torch.tensor([[tok.pad_token_id]*(width-len(x))+x for x in encoded],device=device)
            masks=torch.tensor([[0]*(width-len(x))+[1]*len(x) for x in encoded],device=device)
            kwargs={"do_sample":temperature>0}
            if temperature>0:kwargs.update(temperature=temperature,top_p=top_p)
            seconds=sample_seconds if deadline is None else min(sample_seconds,max(1,deadline-time.monotonic()-20))
            t=time.monotonic()
            with torch.inference_mode():
                generated=model.generate(input_ids=ids,attention_mask=masks,
                    max_new_tokens=available,max_time=seconds,
                    eos_token_id=tok.convert_tokens_to_ids(END),pad_token_id=tok.pad_token_id,**kwargs)
            elapsed=time.monotonic()-t
            for j,row in enumerate(batch):
                output_ids=generated[j,width:].tolist()
                eos=tok.convert_tokens_to_ids(END)
                if eos in output_ids:output_ids=output_ids[:output_ids.index(eos)+1]
                stream=tok.decode(output_ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                p=replay(stream);preds.append(stream);used.append(row)
                records.append({"essay_id":row["essay_id"],"synthetic":True,"events":stream,
                    "replay_valid":p.valid,"error":p.error,"ended":bool(output_ids and output_ids[-1]==eos),
                    "generated_tokens":len(output_ids),"batch_seconds":elapsed})
            result={"synthetic":True,"total_requested":len(rows),"temperature":temperature,"top_p":top_p,
                "batch_size":batch_size,"max_batch_seconds":sample_seconds,"context":max_length,
                "elapsed_s":time.monotonic()-start,"metrics":score_streams(preds,used),"samples":records}
            path=Path(output);path.parent.mkdir(parents=True,exist_ok=True)
            tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(result,ensure_ascii=False,indent=2));tmp.replace(path)
            print("EVAL_PROGRESS",path.name,len(records),len(rows),result["metrics"],flush=True)
            if on_progress:on_progress(path)
        if not records:raise RuntimeError("Evaluation budget exhausted before first batch")
        return result
    finally:
        tok.padding_side=old_side;model.config.use_cache=old_cache
