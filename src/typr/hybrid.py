"""CPU-only synthetic typo/pause models. Fit on training writers only.

The layer splitter is a conservative, auditable heuristic, not ground-truth
intent inference. Timing is already quantized by the upstream corpus.
"""
import bisect
import math
import random
import statistics
from collections import Counter, defaultdict
from rapidfuzz.distance import Levenshtein
from .events import WAITS, parse, serialize, replay

KEY_ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm")
def neighbors(c):
    c = c.lower()
    for y, row in enumerate(KEY_ROWS):
        if c in row:
            x = row.index(c)
            return "".join(r[max(0,x-1):x+2] for r in KEY_ROWS[max(0,y-1):y+2]).replace(c, "")
    return ""

def typo_kind(wrong, right):
    if len(wrong) == len(right) == 2 and wrong == right[::-1]:
        return "transposed"
    if len(wrong) > len(right) and any(wrong == right[:i]+c+right[i:] for i,c in enumerate(right)):
        return "doubled"
    if len(wrong) < len(right):
        return "skipped"
    if len(wrong) == len(right) and sum(a != b for a,b in zip(wrong,right)) == 1:
        a,b = next((a,b) for a,b in zip(wrong,right) if a != b)
        if a.lower() in neighbors(b):
            return "neighbor"
    return "other"

def split_layers(stream, max_wait_ms=2000):
    """Collapse local <=3-character corrections, preserving end-state exactly.

    Only an immediately preceding literal insertion may be touched. No cursor,
    paste, forward-delete or selection boundaries are crossed. Unrecognized
    corrections remain revisions. Same-text cycles are revisions, never typos.
    Each collapsed block has identical text/cursor at its end in both streams.
    """
    parts = list(parse(stream))
    out, records = [], []
    i = 0
    while i < len(parts):
        k,s = parts[i]
        if k.startswith("DEL_"):
            n = int(k[4:])
            j, delay = len(out)-1, 0
            while j >= 0 and out[j][0].startswith("W_"):
                delay += WAITS[out[j][0][2:]]
                j -= 1
            end, total, fix_wait = i+1, n, 0
            while end < len(parts):
                ek,_ = parts[end]
                if ek.startswith("W_"):
                    fix_wait += WAITS[ek[2:]]; end += 1
                elif ek.startswith("DEL_") and total+int(ek[4:]) <= 3:
                    total += int(ek[4:]); end += 1
                else:
                    break
            if (total <= 3 and j >= 0 and out[j][0] == "TEXT"
                    and len(out[j][1]) >= total and delay <= max_wait_ms
                    and end < len(parts) and parts[end][0] == "TEXT"
                    and not parts[end][1].startswith(out[j][1][-total:])):
                wrong = out[j][1][-total:]
                text = parts[end][1]
                # Prefer same length, then insertion/omission. Do not consume
                # ordinary continuation text beyond a one-character correction.
                candidates = [total, total+1, total-1]
                right = next((text[:size] for size in candidates
                              if 0 < size <= len(text) and text[:size] != wrong
                              and (Levenshtein.distance(wrong,text[:size]) <= 1
                                   or (len(wrong) == size == 2 and wrong == text[:size][::-1]))
                              and not (wrong.isspace() or text[:size].isspace())), None)
                if right is not None:
                    records.append({"class":"typo", "wrong":wrong, "right":right,
                                    "kind":typo_kind(wrong,right), "deleted":total,
                                    "delete_operations":sum(pk.startswith("DEL_") for pk,_ in parts[i:end]),
                                    "chars_before_noticing":total,
                                    "notice_ms":delay,"fix_ms":fix_wait})
                    out[j] = ("TEXT",out[j][1][:-total])
                    # Waits belong to the removed typo/fix, not revision timing.
                    del out[j+1:]
                    i = end
                    continue
        out.append((k,s)); i += 1
    revision = serialize(out)
    original, cleaned = replay(stream), replay(revision)
    if not original.valid or not cleaned.valid or original.text != cleaned.text:
        raise ValueError("Layer split did not preserve exact replay")
    return revision, records

def context(text):
    if text.endswith("\n"):
        return "paragraph"
    if text.rstrip().endswith((".", "!", "?")):
        return "sentence"
    if text and text[-1].isspace():
        return "word"
    return "midword"

def pause_observations(stream):
    """Associate each explicit pause with the actual document cursor context."""
    text, cursor, observations, opportunities = "", 0, [], Counter()
    for k,s in parse(stream):
        ctx = context(text[:cursor])
        if k.startswith("W_"):
            observations.append((ctx, WAITS[k[2:]]))
        elif k == "TEXT":
            for c in s:
                opportunities[context(text[:cursor])] += 1
                text = text[:cursor]+c+text[cursor:]; cursor += 1
        elif k.startswith("MOVE_"):
            cursor += int(k[5:])
        elif k.startswith("DEL_"):
            n = int(k[4:]); text = text[:cursor-n]+text[cursor:]; cursor -= n
        elif k.startswith(("FDEL_","SEL_")):
            n = int(k.split("_")[1]); text = text[:cursor]+text[cursor+n:]
    return observations, opportunities

def fit(rows):
    """Training-only population model; never learns held-out writer scalars."""
    by_writer, contexts, counts = defaultdict(list), defaultdict(list), Counter()
    kinds, fixes, notice, notice_ms, records = Counter(), [], [], [], []
    inserted = deleted = edits = typo_ops = 0
    for row in rows:
        if row["split"] != "train":
            raise ValueError("Fit accepts training split only")
        from .data import event_text
        stream = event_text(row)
        clean, typos = split_layers(stream)
        p = replay(stream)
        inserted += p.inserted; deleted += p.deleted
        edits += sum(k.startswith(("DEL_","FDEL_","SEL_")) for k,_ in parse(stream))
        obs, opp = pause_observations(stream)
        by_writer[str(row["writer_id"])].extend(v for _,v in obs)
        counts.update(opp)
        records.append((str(row["writer_id"]),obs))
        for t in typos:
            kinds[t["kind"]] += 1
            typo_ops += t["delete_operations"]
            fixes.append(t["fix_ms"]); notice.append(t["chars_before_noticing"])
            notice_ms.append(t["notice_ms"])
    # Median explicit pause is robust, but does not measure unlogged IKIs.
    scalars = {w:statistics.median(v) for w,v in by_writer.items() if v}
    center = statistics.median(scalars.values()) if scalars else 1000
    scalars = {w:v/center for w,v in scalars.items()}
    for writer,obs in records:
        for ctx,value in obs:
            contexts[ctx].append(value/scalars.get(writer,1))
    return {"schema":1, "fit_split":"train",
            "timing_note":"Quantized explicit pauses only; not raw inter-key timing.",
            "writer_scalars":scalars, "population_speeds":list(scalars.values()) or [1],
            "pause_samples":dict(contexts),
            "pause_probability":{c:min(1,len(contexts[c])/max(1,counts[c])) for c in counts},
            "typo_probability":sum(kinds.values())/max(1,inserted),
            "typo_kinds":dict(kinds), "fix_ms":fixes or [500],
            "chars_before_noticing":notice or [1], "notice_ms":notice_ms or [500],
            "training_counts":{"inserted":inserted,"deleted":deleted,"edit_operations":edits,
                               "typo_operations":typo_ops,"typo_episodes":sum(kinds.values())}}

def normalize_writer(pauses):
    """Log-z-score and empirical percentile, including deterministic tie ranks."""
    if not pauses:
        return {"speed_ms":None,"values":[]}
    logs = [math.log1p(p) for p in pauses]
    mean, std = statistics.mean(logs), statistics.pstdev(logs)
    ordered = sorted(pauses)
    return {"speed_ms":statistics.median(pauses),
            "values":[{"percentile":(bisect.bisect_left(ordered,p)+bisect.bisect_right(ordered,p))/(2*len(ordered)),
                       "log_z":(v-mean)/std if std else 0} for p,v in zip(pauses,logs)]}

def wait_token(ms):
    return ("W_"+min(WAITS,key=lambda k:abs(WAITS[k]-ms)), "")

def corrupt(text, kind, rng):
    if not text:
        return None
    if kind == "transposed" and len(text)>=2 and text[0] != text[1]:
        return text[1]+text[0]+text[2:]
    if kind == "doubled":
        return text[0]+text
    if kind == "skipped" and len(text)>1:
        return text[1:]
    options = neighbors(text[0])
    if not options:
        return None
    c = rng.choice(options)
    if text[0].isupper():
        c = c.upper()
    return c+text[1:]

def generate(text, model, seed=42, speed=None):
    """Linear algorithm-only baseline, explicitly synthetic, no v1 dependency."""
    rng = random.Random(seed)
    speed = speed if speed is not None else rng.choice(model["population_speeds"])
    parts, i = [], 0
    kinds = list(model["typo_kinds"]) or ["neighbor"]
    weights = list(model["typo_kinds"].values()) or [1]
    while i < len(text):
        ctx = context(text[:i])
        if rng.random() < model["pause_probability"].get(ctx,0):
            values = model["pause_samples"].get(ctx) or [500]
            parts.append(wait_token(rng.choice(values)*speed))
        if rng.random() < model["typo_probability"] and text[i].isalpha():
            kind = rng.choices(kinds,weights=weights)[0]
            length = min(rng.choice(model["chars_before_noticing"]),3,len(text)-i)
            if kind in ("transposed","skipped"):
                length = min(max(2,length),len(text)-i)
            correct = text[i:i+length]
            wrong = corrupt(correct,kind,rng)
            if wrong and wrong != correct:
                parts.append(("TEXT",wrong))
                delay = rng.choice(model.get("notice_ms",[500]))
                if delay:
                    parts.append(wait_token(delay*speed))
                parts.append(("DEL_"+str(len(wrong)),""))
                fix_delay = rng.choice(model["fix_ms"])
                if fix_delay:
                    parts.append(wait_token(fix_delay*speed))
                parts.append(("TEXT",correct))
                i += length
                continue
        parts.append(("TEXT",text[i])); i += 1
    stream = serialize(parts)+"<END>"
    result = replay(stream)
    if not result.valid or result.text != text:
        raise AssertionError("Synthetic typo injection changed final text")
    return stream
