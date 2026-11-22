"""Full fine-tuning with resumable Trainer checkpoints and bounded wall time."""
import json
import logging
import os
import signal
import time
from pathlib import Path
import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainerCallback, TrainingArguments, set_seed)
from transformers.trainer_utils import get_last_checkpoint
from .tokenizer import load_tokenizer
from .weighting import build_token_weights, weighted_causal_loss
from .data import (CompletionCollator, EventDataset, END, load_special_tokens,
                   read_rows, setup_tokenizer)

class BudgetCallback(TrainerCallback):
    def __init__(self, seconds=0, max_tokens=8192):
        self.seconds, self.started, self.stopping = seconds, None, False
        self.logs, self.last_step, self.processed_tokens, self.target_tokens = [], 0, 0, 0
    def on_train_begin(self, args, state, control, **kwargs):
        self.started = time.monotonic()
        self.last_step = state.global_step
        self.initial_step = state.global_step
        if torch.cuda.is_available() and not args.use_cpu:
            torch.cuda.reset_peak_memory_stats()
    def on_step_end(self, args, state, control, **kwargs):
        if self.stopping or (self.seconds and time.monotonic()-self.started >= self.seconds):
            control.should_training_stop = True
            control.should_save = True
        return control
    def on_log(self, args, state, control, logs=None, **kwargs):
        entry = dict(logs or {})
        entry.update(step=state.global_step, elapsed_s=time.monotonic()-self.started)
        self.logs.append(entry)

class EventTrainer(Trainer):
    """Count actual non-padding/target tokens, including gradient accumulation."""
    def __init__(self, *args, budget=None, token_weights=None, **kwargs):
        self.budget = budget
        self.token_weights = token_weights
        super().__init__(*args, **kwargs)
        if token_weights is not None:
            # Trainer must still divide by gradient accumulation steps.
            self.model_accepts_loss_kwargs = False
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if model.training and self.budget is not None:
            self.budget.processed_tokens += inputs["attention_mask"].sum().item()
            self.budget.target_tokens += inputs["labels"].ne(-100).sum().item()
        if self.token_weights is None:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        labels = inputs["labels"]
        outputs = model(**{k:v for k,v in inputs.items() if k != "labels"})
        loss = weighted_causal_loss(outputs.logits, labels, self.token_weights)
        return (loss, outputs) if return_outputs else loss

class MirrorCheckpoint(TrainerCallback):
    """Synchronous complete checkpoint uploads. No background threads/watchers.

    Uploads only after Trainer has finished its checkpoint save. The sentinel
    excludes incomplete uploads from --restore-repo recovery.
    """
    def __init__(self, repo, prefix="runs/default"):
        self.repo, self.prefix = repo, prefix.strip("/")
    def on_save(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return
        from huggingface_hub import HfApi
        checkpoint = Path(args.output_dir)/f"checkpoint-{state.global_step}"
        api = HfApi()
        api.create_repo(self.repo, private=True, exist_ok=True)
        target = f"{self.prefix}/{checkpoint.name}"
        api.upload_folder(repo_id=self.repo, folder_path=str(checkpoint), path_in_repo=target,
                          commit_message=f"Checkpoint {state.global_step} including optimizer/RNG")
        api.upload_file(repo_id=self.repo, path_or_fileobj=b"complete\n",
                        path_in_repo=f"{target}/.complete",
                        commit_message=f"Mark checkpoint {state.global_step} complete")
        return control

def restore_checkpoint(repo, prefix, output_dir):
    from huggingface_hub import HfApi, snapshot_download
    prefix = prefix.strip("/")
    files = HfApi().list_repo_files(repo)
    completed = [f.rsplit("/",1)[0] for f in files if f.startswith(prefix+"/checkpoint-") and f.endswith("/.complete")]
    if not completed:
        raise ValueError("No remotely completed checkpoints")
    chosen = max(completed,key=lambda x:int(x.rsplit("checkpoint-",1)[1]))
    snapshot = snapshot_download(repo,allow_patterns=[chosen+"/**"], local_dir=str(Path(output_dir)/"restored"))
    return str(Path(snapshot)/chosen)

def train(config):
    set_seed(config.seed)
    use_cpu = config.cpu
    if not use_cpu and not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU. Use --cpu explicitly for local tests.")
    if not use_cpu and not torch.cuda.is_bf16_supported():
        raise RuntimeError("bf16 support required; no silent fp16 fallback")
    resume = config.resume
    output = Path(config.output)
    output.mkdir(parents=True,exist_ok=True)
    if config.restore_repo:
        resume = restore_checkpoint(config.restore_repo,config.hub_prefix,output)
    elif resume == "auto":
        resume = get_last_checkpoint(str(output))
    elif resume:
        if not (Path(resume)/"trainer_state.json").exists():
            raise ValueError("Resume requires a full Trainer checkpoint")
    elif get_last_checkpoint(str(output)):
        raise ValueError("Output contains checkpoints; use --resume auto or a new output directory")
    source = resume or config.model
    tokenizer = load_tokenizer(source, revision=None if resume else config.revision)
    setup_tokenizer(tokenizer,load_special_tokens(config.special_tokens))
    model = AutoModelForCausalLM.from_pretrained(source, revision=None if resume else config.revision,
        torch_dtype=torch.float32 if use_cpu else torch.bfloat16,
        attn_implementation=config.attention, trust_remote_code=False)
    model.resize_token_embeddings(len(tokenizer))
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id
    # No adapters, quantization or parameter freezing.
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    rows = list(read_rows(config.data))
    train_data = EventDataset((r for r in rows if r["split"]=="train"),tokenizer,config.max_length)
    val_data = EventDataset((r for r in rows if r["split"]=="val"),tokenizer,config.max_length)
    if config.eval_limit > 0:
        val_data.items = val_data.items[:config.eval_limit]
        val_data.rows = val_data.rows[:config.eval_limit]
        val_data.target_tokens = sum(sum(x != -100 for x in i["labels"]) for i in val_data.items)
    if not len(train_data) or not len(val_data):
        raise ValueError("Need at least one retained train and validation sample")
    stats = {s:{"retained":len(d),"dropped_overlength":d.dropped,"target_tokens":d.target_tokens}
             for s,d in (("train",train_data),("val",val_data))}
    (output/"data_stats.json").write_text(json.dumps(stats,indent=2))
    print(json.dumps(stats),flush=True)
    token_weights = None
    if config.edit_weight != 1 or config.wait_power != 0:
        token_weights, weight_report = build_token_weights(tokenizer, train_data.items,
            config.edit_weight, config.wait_power, config.wait_floor)
        (output/"token_weights.json").write_text(json.dumps({"source":"train only",
            "edit_weight":config.edit_weight,"wait_power":config.wait_power,
            "wait_floor":config.wait_floor,"tokens":weight_report},indent=2))
    budget = BudgetCallback(config.max_seconds)
    callbacks = [budget]
    if config.mirror_repo:
        callbacks.append(MirrorCheckpoint(config.mirror_repo,config.hub_prefix))
    args = TrainingArguments(output_dir=str(output), use_cpu=use_cpu, bf16=not use_cpu,
        learning_rate=config.lr, num_train_epochs=config.epochs, max_steps=config.max_steps,
        per_device_train_batch_size=config.batch_size, per_device_eval_batch_size=1,
        gradient_accumulation_steps=config.grad_accum, lr_scheduler_type="cosine",
        warmup_ratio=config.warmup_ratio, weight_decay=0.01, max_grad_norm=1.0,
        optim="adamw_torch", gradient_checkpointing=config.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant":False},
        save_strategy="steps",save_steps=config.save_steps,save_total_limit=config.save_total_limit,
        save_only_model=False,save_safetensors=True,eval_strategy="steps",eval_steps=config.eval_steps,
        prediction_loss_only=True,logging_steps=config.log_steps,logging_first_step=True,
        report_to=[],seed=config.seed,data_seed=config.seed,remove_unused_columns=False,
        dataloader_num_workers=0,save_on_each_node=False)
    trainer = EventTrainer(model=model,args=args,processing_class=tokenizer,
        train_dataset=train_data,eval_dataset=val_data,
        data_collator=CompletionCollator(tokenizer.pad_token_id),callbacks=callbacks,budget=budget,token_weights=token_weights)
    old_handlers = {}
    def stop_at_boundary(signum,frame):
        budget.stopping = True
    for sig in (signal.SIGTERM,signal.SIGINT):
        old_handlers[sig] = signal.signal(sig,stop_at_boundary)
    try:
        result = trainer.train(resume_from_checkpoint=resume)
        train_elapsed = time.monotonic()-budget.started
        # Preserve training telemetry before optional evaluation/generation.
        metrics = dict(result.metrics)
        steps = trainer.state.global_step-budget.initial_step
        metrics.update(actual_steps=steps,wall_train_s=train_elapsed,steps_per_second=steps/max(train_elapsed,1e-9),
            nonpadding_tokens=budget.processed_tokens,target_tokens=budget.target_tokens,
            tokens_per_second=budget.processed_tokens/max(train_elapsed,1e-9),
            target_tokens_per_second=budget.target_tokens/max(train_elapsed,1e-9),
            peak_vram_allocated_bytes=torch.cuda.max_memory_allocated() if not use_cpu else 0,
            peak_vram_reserved_bytes=torch.cuda.max_memory_reserved() if not use_cpu else 0)
        if trainer.is_world_process_zero():
            (output/"benchmark.json").write_text(json.dumps(metrics,indent=2))
            (output/"loss_curve.json").write_text(json.dumps(budget.logs,indent=2))
        trainer.save_model(str(output/"final"))
        tokenizer.save_pretrained(str(output/"final"))
        trainer.save_state()
        if not config.skip_final_eval:
            metrics.update(trainer.evaluate())
        if config.sample_count > 0 and trainer.is_world_process_zero():
            from .evaluate import sample_rows
            sample = sample_rows(model,tokenizer,val_data.rows[:config.sample_count],config.max_length,
                                 config.max_new_tokens,config.temperature)
            (output/"samples.json").write_text(json.dumps(sample,ensure_ascii=False,indent=2))
        if trainer.is_world_process_zero():
            (output/"benchmark.json").write_text(json.dumps(metrics,indent=2))
        return metrics
    finally:
        for sig,handler in old_handlers.items():
            signal.signal(sig,handler)
