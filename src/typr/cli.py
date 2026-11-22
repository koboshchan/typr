import argparse
import json
from pathlib import Path

def parser():
    p = argparse.ArgumentParser(description="typr, synthetic event research, not authentic document history")
    sub = p.add_subparsers(dest="command",required=True)
    t = sub.add_parser("train")
    t.add_argument("--data",required=True)
    t.add_argument("--special-tokens",required=True)
    t.add_argument("--model",default="Qwen/Qwen3-0.6B")
    t.add_argument("--revision",default=None)
    t.add_argument("--output",default="outputs/typr")
    t.add_argument("--max-length",type=int,default=8192)
    t.add_argument("--edit-weight",type=float,default=1.0)
    t.add_argument("--wait-power",type=float,default=0.0)
    t.add_argument("--wait-floor",type=float,default=0.15)
    t.add_argument("--lr",type=float,default=1e-4)
    t.add_argument("--epochs",type=float,default=3)
    t.add_argument("--warmup-ratio",type=float,default=.03)
    t.add_argument("--batch-size",type=int,default=1)
    t.add_argument("--grad-accum",type=int,default=8)
    t.add_argument("--save-steps",type=int,default=100)
    t.add_argument("--eval-limit",type=int,default=0,help="Evaluate only first N retained validation examples; 0 uses all")
    t.add_argument("--eval-steps",type=int,default=100)
    t.add_argument("--log-steps",type=int,default=5)
    t.add_argument("--save-total-limit",type=int,default=3)
    t.add_argument("--max-steps",type=int,default=-1)
    t.add_argument("--max-seconds",type=float,default=0)
    t.add_argument("--resume",nargs="?",const="auto")
    t.add_argument("--mirror-repo",help="Private HF model repo, full resumable checkpoints")
    t.add_argument("--restore-repo",help="Restore latest completed checkpoint from HF model repo")
    t.add_argument("--hub-prefix",default="runs/default")
    t.add_argument("--gradient-checkpointing",action=argparse.BooleanOptionalAction,default=True)
    t.add_argument("--attention",choices=["sdpa","eager","flash_attention_2"],default="sdpa")
    t.add_argument("--cpu",action="store_true")
    t.add_argument("--seed",type=int,default=42)
    t.add_argument("--sample-count",type=int,default=1)
    t.add_argument("--max-new-tokens",type=int,default=4096)
    t.add_argument("--temperature",type=float,default=.8)
    t.add_argument("--skip-final-eval",action="store_true",help="For hard GPU time budgets")
    e = sub.add_parser("eval")
    e.add_argument("--model",required=True); e.add_argument("--data",required=True)
    e.add_argument("--output",default="outputs/evaluation.json")
    e.add_argument("--split",choices=["val","test"],default="val")
    e.add_argument("--max-length",type=int,default=8192)
    e.add_argument("--sample-count",type=int,default=16)
    e.add_argument("--max-new-tokens",type=int,default=4096)
    e.add_argument("--temperature",type=float,default=.8)
    e.add_argument("--cpu",action="store_true")
    e.add_argument("--constrained",action="store_true",help="Budget-safe exact replay, conservative action grammar")
    e.add_argument("--edit-bias",type=float,default=0.0,help="Additive backspace logit bias")
    e.add_argument("--pause-temperature",type=float,default=1.0,help="Conditional wait-duration temperature (preserves total wait mass)")
    e.add_argument("--pause-bias",type=float,default=0.0,help="Additive wait logit bias")
    b = sub.add_parser("baseline")
    b.add_argument("--data",required=True); b.add_argument("--split",default="val",choices=["train","val","test"])
    b.add_argument("--output",default="outputs/baseline.json"); b.add_argument("--seed",type=int,default=42)
    r = sub.add_parser("replay")
    r.add_argument("stream",help="UTF-8 text file containing a synthetic event completion")
    r.add_argument("--output",required=True)
    return p

def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.command=="train":
        from .train import train
        if args.max_length<2 or args.batch_size<1 or args.grad_accum<1 or args.sample_count<0 or args.max_seconds<0:
            p.error("Invalid training size or time budget")
        result = train(args)
    elif args.command=="eval":
        from .evaluate import evaluate
        result = evaluate(args)
    elif args.command=="baseline":
        from .baseline import generate_baseline
        from .data import read_rows
        from .events import score_streams
        rows = [r for r in read_rows(args.data) if r["split"]==args.split]
        predictions = [generate_baseline(r["final_text"],args.seed+i) for i,r in enumerate(rows)]
        result = {"synthetic":True,"metrics":score_streams(predictions,rows)}
        Path(args.output).parent.mkdir(parents=True,exist_ok=True)
        Path(args.output).write_text(json.dumps(result,indent=2))
    else:
        from .events import replay
        from dataclasses import asdict
        result = asdict(replay(Path(args.stream).read_text()))
        Path(args.output).write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,indent=2))
