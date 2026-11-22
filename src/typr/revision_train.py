"""Revision-only training entrypoint. Defaults to a tiny, offline CPU smoke.

Full fine tuning is prepared, NOT authorized by the CPU work order. No cloud
resource creation exists here. --model is explicit; --allow-gpu is additionally
required for CUDA. Generation needs a span-aware constrained decoder (future).
"""
import argparse
import json
from pathlib import Path
import torch
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from transformers import (PreTrainedTokenizerFast, AutoTokenizer, AutoModelForCausalLM,
                          Qwen3Config, Qwen3ForCausalLM, Trainer, TrainingArguments)
from .data import CompletionCollator
from .events import parse, escape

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

def run(data,output,model_name=None,allow_gpu=False,max_steps=2,max_length=8192):
    data,output = Path(data),Path(output)
    if output.exists():
        raise ValueError("Use a fresh output directory")
    if allow_gpu and not model_name:
        raise ValueError("Smoke tests are CPU only")
    if allow_gpu and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    specials_tok = AutoTokenizer.from_pretrained(data/"tokenizer",local_files_only=True)
    specials = specials_tok.all_special_tokens
    if model_name:
        tok = AutoTokenizer.from_pretrained(model_name,trust_remote_code=False)
        tok.add_special_tokens({"additional_special_tokens":[s for s in specials if s not in ("<PAD>","<UNK>")]})
        if tok.pad_token_id is None:
            tok.add_special_tokens({"pad_token":"<PAD>"})
        model = AutoModelForCausalLM.from_pretrained(model_name,trust_remote_code=False,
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
        items = [encode_pair(r,tok,max_length) for r in rows]
        kept = [i for i in items if i is not None]
        stats[split] = {"retained":len(kept),"dropped":len(items)-len(kept)}
        if not kept:
            raise ValueError("No retained "+split+" examples")
        # Smoke uses actual prepared rows, shortest first; no silent truncation.
        datasets[split] = kept if model_name else sorted(kept,key=lambda r:len(r["input_ids"]))[:2]
    args = TrainingArguments(output_dir=str(output),use_cpu=not allow_gpu,bf16=allow_gpu,
        max_steps=max_steps,per_device_train_batch_size=1,per_device_eval_batch_size=1,
        report_to=[],save_strategy="no",logging_steps=1,seed=42,
        gradient_checkpointing=bool(model_name),dataloader_num_workers=0)
    trainer = Trainer(model=model,args=args,train_dataset=datasets["train"],eval_dataset=datasets["val"],
                      data_collator=CompletionCollator(tok.pad_token_id),processing_class=tok)
    result = trainer.train()
    validation = trainer.evaluate()
    output.mkdir(parents=True,exist_ok=True)
    report = {"synthetic_research_only":True,"cpu":not allow_gpu,"tiny_random_smoke":not bool(model_name),
              "steps":trainer.state.global_step,"data":stats,"train":result.metrics,"validation":validation}
    (output/"smoke.json").write_text(json.dumps(report,indent=2))
    if model_name:
        trainer.save_model(output/"final");tok.save_pretrained(output/"final")
    return report

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data",required=True);p.add_argument("--output",required=True)
    p.add_argument("--model");p.add_argument("--allow-gpu",action="store_true")
    p.add_argument("--max-steps",type=int,default=2);p.add_argument("--max-length",type=int,default=8192)
    a = p.parse_args()
    print(json.dumps(run(a.data,a.output,a.model,a.allow_gpu,a.max_steps,a.max_length),indent=2))

if __name__=="__main__":
    main()
