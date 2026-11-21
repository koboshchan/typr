"""Native KLiCKe event replay, purely in memory. No editor or keyboard automation."""
import re
from dataclasses import dataclass, field
from rapidfuzz.distance import Levenshtein

WAITS = {"50":50,"100":100,"250":250,"500":500,"1s":1000,"2s":2000,
         "5s":5000,"10s":10000,"30s":30000,"60s":60000}
TOKENS = ["<PASTE>", "<PASTE_END>"] + ["<W_"+v+">" for v in WAITS]
PAUSE_BOUNDS = [0,100,250,500,1000,2000,5000,10000,30000,60000]

@dataclass
class ReplayResult:
    text: str = ""
    valid: bool = True
    error: str | None = None
    inserted: int = 0
    deleted: int = 0
    operations: int = 0
    pauses_ms: list = field(default_factory=list)

def parse(stream):
    i, buf = 0, []
    while i < len(stream):
        if stream[i] == "\\":
            if i+1 >= len(stream) or stream[i+1] not in "\\<":
                raise ValueError("Invalid escape")
            buf.append(stream[i+1]); i += 2
        elif stream[i] == "<":
            if buf:
                yield "TEXT", "".join(buf)
                buf = []
            j = stream.find(">",i+1)
            if j < 0:
                raise ValueError("Unterminated token")
            yield stream[i+1:j], ""
            i = j+1
        else:
            buf.append(stream[i]); i += 1
    if buf:
        yield "TEXT", "".join(buf)

def escape(text):
    return text.replace("\\", "\\\\").replace("<", "\\<")

def serialize(parts):
    return "".join(escape(s) if k == "TEXT" else "<"+k+">" for k,s in parts)

def normalize_reference(stream):
    # Dataset END closes a paste, not a sequence. Rename structurally, never by raw replace.
    return serialize([("PASTE_END" if k == "END" else k,s) for k,s in parse(stream)])

def replay(stream):
    result = ReplayResult()
    cursor, paste, ended = 0, False, False
    try:
        for k,s in parse(stream):
            if ended:
                raise ValueError("Content after sequence END")
            if k == "START":
                raise ValueError("START is not allowed in an event completion")
            if k == "END":
                if paste:
                    raise ValueError("Use PASTE_END to close a paste")
                ended = True
                continue
            if k == "TEXT":
                result.text = result.text[:cursor]+s+result.text[cursor:]
                cursor += len(s); result.inserted += len(s)
            elif k == "PASTE":
                if paste:
                    raise ValueError("Nested paste")
                paste = True
            elif k == "PASTE_END":
                if not paste:
                    raise ValueError("Orphan PASTE_END")
                paste = False
            elif k.startswith("W_") and k[2:] in WAITS:
                result.pauses_ms.append(WAITS[k[2:]])
            elif re.fullmatch(r"MOVE_[+-][1-9]\d*", k):
                cursor += int(k[5:])
                if not 0 <= cursor <= len(result.text):
                    raise ValueError("Move out of range")
            elif re.fullmatch(r"DEL_[1-9]\d*", k):
                n = int(k[4:])
                if n > cursor:
                    raise ValueError("Backspace out of range")
                result.text = result.text[:cursor-n]+result.text[cursor:]
                cursor -= n; result.deleted += n
            elif re.fullmatch(r"(?:FDEL|SEL)_[1-9]\d*",k):
                n = int(k.split("_")[1])
                if cursor+n > len(result.text):
                    raise ValueError("Delete out of range")
                result.text = result.text[:cursor]+result.text[cursor+n:]
                result.deleted += n
            else:
                raise ValueError("Unknown token "+k)
            result.operations += 1
        if paste:
            raise ValueError("Unclosed paste")
    except (ValueError, TypeError) as exc:
        result.valid, result.error = False, str(exc)
    return result

def pause_histogram(pauses):
    counts = [0]*len(PAUSE_BOUNDS)
    for value in pauses:
        counts[max(i for i,b in enumerate(PAUSE_BOUNDS) if value >= b)] += 1
    total = sum(counts)
    return {"lower_bounds_ms":PAUSE_BOUNDS, "counts":counts,
            "fractions":[n/total if total else 0.0 for n in counts]}

def score_streams(predictions, rows):
    if len(predictions) != len(rows) or not rows:
        raise ValueError("Expected equal nonempty predictions and references")
    distances, exact, valid, completed = [], 0, 0, 0
    pred_pauses, real_pauses, pred_edit, real_edit = [], [], [], []
    for pred,row in zip(predictions,rows):
        p = replay(pred)
        from .data import event_text
        real = replay(event_text(row))
        if not real.valid:
            raise ValueError(f"Invalid reference {row['essay_id']}: {real.error}")
        # Corpus deliberately canonicalizes trailing whitespace. Report both.
        target = row["final_text"]
        distances.append(Levenshtein.distance(p.text.rstrip(),target))
        exact += p.valid and p.text.rstrip() == target
        valid += p.valid
        completed += p.valid and pred.endswith("<END>")
        pred_pauses.extend(p.pauses_ms); real_pauses.extend(real.pauses_ms)
        pred_edit.append(p.deleted/max(1,p.inserted))
        real_edit.append(real.deleted/max(1,real.inserted))
    n = len(rows)
    return {"samples":n, "exact_final_match_pct":100*exact/n, "valid_stream_pct":100*valid/n,
            "completed_stream_pct":100*completed/n, "comparison":"rstrip, matching dataset canonicalization",
            "mean_char_edit_distance":sum(distances)/n,
            "mean_normalized_char_edit_distance":sum(d/max(1,len(r["final_text"])) for d,r in zip(distances,rows))/n,
            "edit_rate_definition":"deleted characters / inserted characters, macro mean",
            "predicted_edit_rate":sum(pred_edit)/n,"real_edit_rate":sum(real_edit)/n,
            "predicted_pause_histogram":pause_histogram(pred_pauses),
            "real_pause_histogram":pause_histogram(real_pauses)}
