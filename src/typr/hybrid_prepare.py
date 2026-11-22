"""Reproducible CPU preparation/evaluation. No network, GPU, or allocation."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from .data import read_rows, event_text
from .events import parse, replay, score_streams
from .hybrid import split_layers, fit, normalize_writer, pause_observations, generate
from .revision import encode, decode

def edit_stats(stream):
    text, cursor, sizes, noop, total = "",0,[],0,0
    parts = list(parse(stream))
    for i,(k,s) in enumerate(parts):
        if k == "TEXT":
            text = text[:cursor]+s+text[cursor:]; cursor += len(s)
        elif k.startswith("MOVE_"):
            cursor += int(k[5:])
            if not 0 <= cursor <= len(text):
                break
        elif k.startswith(("DEL_","FDEL_","SEL_")):
            n = int(k.split("_")[1]); a = cursor-n if k.startswith("DEL_") else cursor
            if a < 0 or a+n > len(text):
                break
            removed = text[a:a+n]
            sizes.append(n); total += 1
            j = i+1
            while j < len(parts) and parts[j][0].startswith("W_"):
                j += 1
            if j < len(parts) and parts[j][0] == "TEXT" and parts[j][1].startswith(removed):
                noop += 1
            text = text[:a]+text[a+n:]; cursor = a
    return sizes, noop, total

def tv(a,b):
    ca,cb = Counter(a),Counter(b)
    return .5*sum(abs(ca[k]/max(1,len(a))-cb[k]/max(1,len(b))) for k in ca.keys()|cb.keys())

def evaluate(predictions,rows):
    m = score_streams(predictions,rows)
    sizes, real_sizes, noop, total = [],[],0,0
    for p,r in zip(predictions,rows):
        s,n,t = edit_stats(p); sizes.extend(s); noop += n; total += t
        real_sizes.extend(edit_stats(event_text(r))[0])
    m.update(strict_exact_pct=100*sum(replay(p).valid and replay(p).text == r["final_text"] for p,r in zip(predictions,rows))/len(rows),
             noop_delete_retype_pct=100*noop/max(1,total),
             noop_definition="Immediate same-text reinsert prefix after a single deletion, ignoring waits.",
             pause_tv=.5*sum(abs(a-b) for a,b in zip(m["predicted_pause_histogram"]["fractions"],m["real_pause_histogram"]["fractions"])),
             edit_size_tv=tv(sizes,real_sizes),
             edit_size_definition="Pooled exact deletion-size distribution TV, not per-essay edit-rate distribution.",
             edit_sizes=dict(Counter(sizes)))
    return m

def prepare(data,demo,output):
    output = Path(output); output.mkdir(parents=True,exist_ok=False)
    rows = list(read_rows(data))
    model = fit([r for r in rows if r["split"]=="train"])
    (output/"model.json").write_text(json.dumps(model))
    writers = defaultdict(list)
    for row in rows:
        obs,_ = pause_observations(event_text(row))
        writers[str(row["writer_id"])].extend(v for _,v in obs)
    # Heldout normalizations are descriptive artifacts ONLY, never used by fit.
    normalized = {w:normalize_writer(p) for w,p in writers.items()}
    (output/"writer-normalization.json").write_text(json.dumps(normalized))
    derived, train_targets, counts = [],[],Counter()
    with (output/"layer-audit.jsonl").open("w") as audit:
        for r in rows:
            native = event_text(r)
            revision,typos = split_layers(native)
            encoded = encode(revision)
            if replay(decode(encoded)).text != replay(native).text:
                raise AssertionError("Span codec changed final text")
            if replay(revision).text.rstrip() != r["final_text"]:
                raise AssertionError("Reference final mismatch")
            n_edits = sum(k.startswith(("DEL_","FDEL_","SEL_")) for k,_ in parse(native))
            n_typo = sum(t["delete_operations"] for t in typos)
            counts["edits"] += n_edits; counts["typo_edits"] += n_typo
            counts["revision_edits"] += n_edits-n_typo
            counts["typo_deleted"] += sum(t["deleted"] for t in typos)
            counts["deleted"] += replay(native).deleted
            counts[r["split"]] += 1
            audit.write(json.dumps({"essay_id":str(r["essay_id"]),"edits":n_edits,"typos":typos})+"\n")
            # Native export retains replay interoperability; span export is the
            # only training input for v4, so no single-char backspace is learned.
            derived.append({**r,"events":revision,"revision_target":encoded})
            if r["split"] == "train":
                train_targets.append((r["final_text"],encoded))
    pq.write_table(pa.Table.from_pylist(derived),output/"revision-data.parquet",compression="zstd")
    from .revision_train import make_tokenizer
    tokenizer = make_tokenizer(train_targets,output/"tokenizer")
    (output/"vocab.json").write_text(json.dumps(tokenizer.get_vocab()))
    for split in ("train","val","test"):
        with (output/(split+".jsonl")).open("w") as f:
            for r in derived:
                if r["split"] == split:
                    f.write(json.dumps({"essay_id":str(r["essay_id"]),"writer_id":str(r["writer_id"]),
                                        "final_text":r["final_text"],"target":r["revision_target"]},ensure_ascii=False)+"\n")
    samples_path = Path(demo)/"samples.jsonl"
    samples = [json.loads(s) for s in samples_path.read_text().splitlines()]
    ids = list(dict.fromkeys(str(s["essay_id"]) for s in samples))
    if len(ids) != 56:
        raise ValueError("Expected exactly the original 56 paired essay IDs")
    lookup = {str(r["essay_id"]):r for r in rows}
    heldout = [lookup[i] for i in ids]
    if any(r["split"] == "train" for r in heldout):
        raise ValueError("Training essay in evaluation")
    predictions = [generate(r["final_text"],model,seed=42000+i) for i,r in enumerate(heldout)]
    metrics = {"algo_only":evaluate(predictions,heldout)}
    for version in ("v1","v3"):
        by_id = {str(s["essay_id"]):s["stream"] for s in samples if s["model"]==version}
        if set(by_id) != set(ids):
            raise ValueError("Paired IDs differ")
        metrics[version] = evaluate([by_id[i] for i in ids],heldout)
    with (output/"algo-samples.jsonl").open("w") as f:
        for r,p in zip(heldout,predictions):
            f.write(json.dumps({"essay_id":str(r["essay_id"]),"synthetic":True,"stream":p})+"\n")
    summary = {"counts":dict(counts),"typo_edit_pct":100*counts["typo_edits"]/counts["edits"],
               "revision_edit_pct":100*counts["revision_edits"]/counts["edits"],
               "typo_deleted_char_pct":100*counts["typo_deleted"]/counts["deleted"],
               "metrics":metrics,"paired_source_sha256":hashlib.sha256(samples_path.read_bytes()).hexdigest(),
               "notes":["Heuristic edit intent labels, not ground truth.",
                        "Train-only fitting, heldout writer scalars never used.",
                        "Quantized waits exclude unrecorded short inter-key timing.",
                        "No model training/GPU allocation performed by preparation.",
                        "Edit-size TV here differs from older per-essay edit-rate TV."]}
    (output/"summary.json").write_text(json.dumps(summary,indent=2))
    return summary

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data",required=True);p.add_argument("--demo",required=True);p.add_argument("--output",required=True)
    a = p.parse_args()
    print(json.dumps(prepare(a.data,a.demo,a.output),indent=2))

if __name__ == "__main__":
    main()
