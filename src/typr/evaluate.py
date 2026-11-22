import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from .data import START, END, EventDataset, CompletionCollator, read_rows
from .tokenizer import load_tokenizer
from .events import score_streams, replay

def sample_rows(model,tokenizer,rows,max_length=8192,max_new_tokens=4096,temperature=0.8,
                constrained=False, edit_bias=0.0, pause_temperature=1.0, pause_bias=0.0):
    was_training, old_cache = model.training, model.config.use_cache
    model.eval(); model.config.use_cache = True
    predictions, records = [], []
    try:
        for row in rows:
            ids = tokenizer.encode(row["final_text"],add_special_tokens=False,split_special_tokens=True)+[tokenizer.convert_tokens_to_ids(START)]
            available = min(max_new_tokens,max_length-len(ids))
            if available <= 0:
                raise ValueError("Essay prompt alone exceeds generation context")
            inputs = torch.tensor([ids],device=next(model.parameters()).device)
            kwargs = {"do_sample":temperature>0}
            if temperature>0:
                kwargs.update(temperature=temperature,top_p=0.95)
            constraint = None
            if constrained:
                from .constrained import ExactReplayProcessor
                constraint = ExactReplayProcessor(tokenizer, row["final_text"], len(ids), available,
                    edit_bias=edit_bias, pause_temperature=pause_temperature, pause_bias=pause_bias)
                kwargs["logits_processor"] = [constraint]
            with torch.inference_mode():
                generated = model.generate(input_ids=inputs,attention_mask=torch.ones_like(inputs),
                    max_new_tokens=available,eos_token_id=tokenizer.convert_tokens_to_ids(END),
                    pad_token_id=tokenizer.pad_token_id,**kwargs)
            stream = tokenizer.decode(generated[0,len(ids):],skip_special_tokens=False,clean_up_tokenization_spaces=False)
            if constrained:
                check = replay(stream)
                if not check.valid or check.text != row["final_text"] or not stream.endswith("<END>"):
                    raise RuntimeError("Exact replay postcondition failed")
            predictions.append(stream)
            result = replay(stream)
            records.append({"essay_id":row["essay_id"],"synthetic":True,"events":stream,
                            "replay_text":result.text,"replay_valid":result.valid,"error":result.error,
                            "generated_tokens":generated.shape[1]-len(ids),
                            "constrained":constrained,
                            "forced_macro_tokens":constraint.forced_tokens if constraint else 0,
                            "ended":bool(generated[0,-1].item()==tokenizer.convert_tokens_to_ids(END))})
        return {"metrics":score_streams(predictions,rows),"samples":records}
    finally:
        model.config.use_cache = old_cache
        model.train(was_training)

def evaluate(config):
    tokenizer = load_tokenizer(config.model)
    model = AutoModelForCausalLM.from_pretrained(config.model,trust_remote_code=False,
              torch_dtype=torch.float32 if config.cpu else torch.bfloat16,attn_implementation="sdpa")
    rows = [r for r in read_rows(config.data) if r["split"]==config.split]
    ds = EventDataset(rows,tokenizer,config.max_length)
    if not len(ds):
        raise ValueError("No retained evaluation rows")
    args = TrainingArguments(output_dir=str(Path(config.output).parent/".eval-tmp"),use_cpu=config.cpu,
        bf16=not config.cpu,per_device_eval_batch_size=1,report_to=[],prediction_loss_only=True)
    trainer = Trainer(model=model,args=args,data_collator=CompletionCollator(tokenizer.pad_token_id))
    loss = trainer.evaluate(ds)
    sampled = sample_rows(model,tokenizer,ds.rows[:config.sample_count],config.max_length,
                          config.max_new_tokens,config.temperature,
                          constrained=config.constrained, edit_bias=config.edit_bias,
                          pause_temperature=config.pause_temperature, pause_bias=config.pause_bias)
    result = {"loss":loss,"retained":len(ds),"dropped":ds.dropped,**sampled}
    Path(config.output).parent.mkdir(parents=True,exist_ok=True)
    Path(config.output).write_text(json.dumps(result,ensure_ascii=False,indent=2))
    return result
