"""Revision-only training entrypoint. Defaults to a tiny, offline CPU smoke.

Full fine tuning is prepared, NOT authorized by the CPU work order. No cloud
resource creation exists here. --model is explicit; --allow-gpu is additionally
required for CUDA. Span-aware exact generation lives in revision_constrained.py.
"""
import argparse
import json
import math
import time
from pathlib import Path
import torch
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from transformers import (PreTrainedTokenizerFast, AutoTokenizer, AutoModelForCausalLM,
                          Qwen3Config, Qwen3ForCausalLM, Trainer, TrainingArguments, TrainerCallback, set_seed)
from .data import CompletionCollator
from .events import parse, escape, serialize

BASE_SPECIALS = ["<PAD>","<UNK>","<START>","<END>","<SPAN>","<SPAN_END>","<POS>","<POS_END>"]

def make_tokenizer(pairs,path):
    specials = sorted({"<"+k+">" for _,s in pairs for k,_ in parse(s) if k != "TEXT"} | set(BASE_SPECIALS))
    if any(t.startswith(("<DEL_","<FDEL_","<SEL_")) for t in specials):
        raise ValueError("Backspace/delete tokens forbidden")
    raw = Tokenizer(models.BPE(unk_token="<UNK>"))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    raw.train_from_iterator((s for pair in pairs for s in pair),
        trainer=trainers.BpeTrainer(vocab_size=4096,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),special_tokens=specials))
    tok = PreTrainedTokenizerFast(tokenizer_object=raw,pad_token="<PAD>",unk_token="<UNK>",
                                  additional_special_tokens=[s for s in specials if s not in ("<PAD>","<UNK>")])
    tok.save_pretrained(path)
    return tok

def encode_pair(row,tok,max_length):
    prompt = tok.encode(row["final_text"],add_special_tokens=False,split_special_tokens=True)
    prompt += [tok.convert_tokens_to_ids("<START>")]
    target = []
    for k,s in parse(row["target"]):
        if k == "END":
            raise ValueError("Input target must not contain sequence EOS")
        if k == "TEXT":
            target.extend(tok.encode(escape(s),add_special_tokens=False,split_special_tokens=True))
        else:
            if k.startswith(("DEL_","FDEL_","SEL_")):
                raise ValueError("Native delete forbidden")
            token_id = tok.convert_tokens_to_ids("<"+k+">")
            if token_id is None or token_id == tok.unk_token_id:
                raise ValueError("Missing revision token "+k)
            target.append(token_id)
    target.append(tok.convert_tokens_to_ids("<END>"))
    if len(prompt)+len(target)>max_length:
        return None
    return {"input_ids":prompt+target,"attention_mask":[1]*(len(prompt)+len(target)),
            "labels":[-100]*len(prompt)+target}

def revisions_only(target):
    """Remove timing and paste wrappers, never document-changing actions."""
    return serialize([(k,s) for k,s in parse(target)
                      if not k.startswith("W_") and k not in ("PASTE","PASTE_END")])

class RevisionBudget(TrainerCallback):
    def __init__(self,seconds):
        self.seconds,self.started = seconds,None
    def on_train_begin(self,args,state,control,**kwargs):
        self.started=time.monotonic()
    def on_step_end(self,args,state,control,**kwargs):
        if self.seconds and time.monotonic()-self.started >= self.seconds:
            control.should_training_stop=True
        return control

def run(data,output,model_name=None,allow_gpu=False,max_steps=2,max_length=8192,
        max_seconds=0,lr=3e-5,grad_accum=1,eval_limit=0,strip_timing=False,model_revision=None):
    data,output = Path(data),Path(output)
    if not math.isfinite(max_seconds) or max_seconds < 0 or not 0 < lr < 1 or grad_accum < 1:
        raise ValueError("Invalid training budget or optimizer settings")
    if allow_gpu and max_seconds <= 0:
        raise ValueError("GPU training requires a finite walltime budget")
    set_seed(42)
    if output.exists():
        raise ValueError("Use a fresh output directory")
    if allow_gpu and not model_name:
        raise ValueError("Smoke tests are CPU only")
    if allow_gpu and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    specials_tok = AutoTokenizer.from_pretrained(data/"tokenizer",local_files_only=True)
    specials = specials_tok.all_special_tokens
    if model_name:
        tok = AutoTokenizer.from_pretrained(model_name,revision=model_revision,trust_remote_code=False)
        tok.add_special_tokens({"additional_special_tokens":[s for s in specials if s not in ("<PAD>","<UNK>")]})
        if tok.pad_token_id is None:
            tok.add_special_tokens({"pad_token":"<PAD>"})
        model = AutoModelForCausalLM.from_pretrained(model_name,revision=model_revision,trust_remote_code=False,
            torch_dtype=torch.bfloat16 if allow_gpu else torch.float32,attn_implementation="sdpa")
        model.resize_token_embeddings(len(tok))
    else:
        tok = specials_tok
        model = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tok),hidden_size=32,intermediate_size=64,
            num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,head_dim=16,
            max_position_embeddings=max_length,pad_token_id=tok.pad_token_id,tie_word_embeddings=True))
    datasets,stats = {},{}
    for split in ("train","val"):
        rows = [json.loads(s) for s in (data/(split+".jsonl")).read_text().splitlines()]
        if strip_timing:
            rows = [{**r,"target":revisions_only(r["target"])} for r in rows]
        items = [encode_pair(r,tok,max_length) for r in rows]
        kept = [i for i in items if i is not None]
        stats[split] = {"retained":len(kept),"dropped":len(items)-len(kept)}
        if not kept:
            raise ValueError("No retained "+split+" examples")
        if split == "val" and eval_limit:
            kept = kept[:eval_limit]
        # Smoke uses actual prepared rows, shortest first; no silent truncation.
        datasets[split] = kept if model_name else sorted(kept,key=lambda r:len(r["input_ids"]))[:2]
    args = TrainingArguments(output_dir=str(output),use_cpu=not allow_gpu,bf16=allow_gpu,
        max_steps=max_steps,num_train_epochs=1,learning_rate=lr,
        gradient_accumulation_steps=grad_accum,
        per_device_train_batch_size=1,per_device_eval_batch_size=1,
        report_to=[],save_strategy="no",logging_steps=10 if model_name else 1,seed=42,disable_tqdm=True,
        gradient_checkpointing=bool(model_name),dataloader_num_workers=0)
    trainer = Trainer(model=model,args=args,train_dataset=datasets["train"],eval_dataset=datasets["val"],
                      data_collator=CompletionCollator(tok.pad_token_id),processing_class=tok,
                      callbacks=[RevisionBudget(max_seconds)])
    result = trainer.train()
    validation = trainer.evaluate()
    if model_name:
        model.config.use_cache=True
    output.mkdir(parents=True,exist_ok=True)
    report = {"synthetic_research_only":True,"cpu":not allow_gpu,"tiny_random_smoke":not bool(model_name),
              "steps":trainer.state.global_step,"data":stats,
              "settings":{"max_seconds":max_seconds,"lr":lr,"grad_accum":grad_accum,
                          "eval_limit":eval_limit,"strip_timing":strip_timing,
                          "model":model_name,"model_revision":model_revision,"max_length":max_length},"train":result.metrics,"validation":validation}
    (output/"smoke.json").write_text(json.dumps(report,indent=2))
    if model_name:
        trainer.save_model(output/"final");tok.save_pretrained(output/"final")
    return report

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data",required=True);p.add_argument("--output",required=True)
    p.add_argument("--model");p.add_argument("--allow-gpu",action="store_true")
    p.add_argument("--max-steps",type=int,default=2);p.add_argument("--max-length",type=int,default=8192)
    p.add_argument("--max-seconds",type=float,default=0)
    p.add_argument("--lr",type=float,default=3e-5)
    p.add_argument("--grad-accum",type=int,default=1)
    p.add_argument("--eval-limit",type=int,default=0)
    p.add_argument("--strip-timing",action="store_true")
    p.add_argument("--model-revision")
    a = p.parse_args()
    print(json.dumps(run(a.data,a.output,a.model,a.allow_gpu,a.max_steps,a.max_length,
                         a.max_seconds,a.lr,a.grad_accum,a.eval_limit,a.strip_timing,a.model_revision),indent=2))

if __name__=="__main__":
    main()
