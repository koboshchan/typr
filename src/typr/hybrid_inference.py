"""Compose model revisions and population typo/pause sampling in global context."""
import random
from . import revision
from .events import parse,serialize,replay
from .hybrid import context,wait_token,corrupt

def compose(revision_stream,model,seed=42,speed=None):
    """Decode POS/SPAN; replace all model pauses/paste markers with algo timing.

    One RNG and one sampled writer speed span the complete document. Each typo
    episode restores the literal and cursor before another model action runs.
    """
    native = revision.decode(revision_stream)
    rng = random.Random(seed)
    speed = speed if speed is not None else rng.choice(model["population_speeds"])
    text,cursor,out = "",0,[]
    kinds = list(model["typo_kinds"]) or ["neighbor"]
    weights = list(model["typo_kinds"].values()) or [1]
    for k,s in parse(native):
        if k.startswith("W_") or k in ("PASTE","PASTE_END","END"):
            continue
        if k == "TEXT":
            i = 0
            while i < len(s):
                ctx = context(text[:cursor])
                if rng.random() < model["pause_probability"].get(ctx,0):
                    out.append(wait_token(rng.choice(model["pause_samples"].get(ctx) or [500])*speed))
                correct = s[i]
                wrong = None
                if rng.random() < model["typo_probability"] and correct.isalpha():
                    kind = rng.choices(kinds,weights=weights)[0]
                    n = min(max(1,rng.choice(model["chars_before_noticing"])),3,len(s)-i)
                    if kind in ("transposed","skipped"): n = min(max(n,2),len(s)-i)
                    correct = s[i:i+n]
                    wrong = corrupt(correct,kind,rng)
                if wrong and wrong != correct:
                    out.append(("TEXT",wrong))
                    delay = rng.choice(model.get("notice_ms",[500]))
                    if delay: out.append(wait_token(delay*speed))
                    out.append(("DEL_"+str(len(wrong)),""))
                    delay = rng.choice(model["fix_ms"])
                    if delay: out.append(wait_token(delay*speed))
                out.append(("TEXT",correct))
                text = text[:cursor]+correct+text[cursor:]
                cursor += len(correct)
                i += len(correct)
        else:
            out.append((k,s))
            if k.startswith("MOVE_"): cursor += int(k[5:])
            elif k.startswith("SEL_"):
                n = int(k[4:])
                text = text[:cursor]+text[cursor+n:]
            else: raise ValueError("Unexpected revision action "+k)
    stream = serialize(out+[("END","")])
    result = replay(stream)
    if not result.valid or result.text != replay(native).text:
        raise AssertionError("Composition changed revision end-state")
    return stream

def generate_batch(model,tokenizer,targets,hybrid_model,budget=4096,seed=42,speed=None,**kwargs):
    """Generate constrained model revisions, then independently compose each row."""
    from .revision_constrained import generate_batch as revisions
    streams = revisions(model,tokenizer,targets,budget=budget,**kwargs)
    return [compose(s,hybrid_model,seed+i,speed) for i,s in enumerate(streams)]
