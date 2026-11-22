"""Revision-only span codec. No backspace tokens, including DEL_1.

All retained deletions become absolute [start,end) span selections. A one-char
substantive revision is still representable as a selection, not a backspace.
Text is escaped with the native codec. Span coordinates count Unicode points.
"""
import re
from .events import parse, serialize, replay

def encode(stream):
    out, cursor = [], 0
    for k,s in parse(stream):
        if k == "TEXT":
            cursor += len(s)
        elif k.startswith("MOVE_"):
            cursor += int(k[5:])
            out.extend([("POS",""),("TEXT",str(cursor)),("POS_END","")])
            continue
        elif k.startswith(("DEL_","FDEL_","SEL_")):
            n = int(k.split("_")[1])
            start = cursor-n if k.startswith("DEL_") else cursor
            out.extend([("SPAN",""),("TEXT",f"{start}:{start+n}"),("SPAN_END","")])
            cursor = start
            continue
        out.append((k,s))
    return serialize(out)

def decode(stream):
    parts, out, cursor, i = list(parse(stream)), [], 0, 0
    while i < len(parts):
        k,s = parts[i]
        if k == "POS":
            if i+2 >= len(parts) or parts[i+1][0] != "TEXT" or parts[i+2][0] != "POS_END":
                raise ValueError("Malformed position")
            value = parts[i+1][1]
            if not value.isdecimal():
                raise ValueError("Malformed position coordinate")
            position = int(value)
            delta = position-cursor
            if delta:
                out.append((f"MOVE_{delta:+d}",""))
            cursor = position; i += 3
            continue
        if k == "SPAN":
            if i+2 >= len(parts) or parts[i+1][0] != "TEXT" or parts[i+2][0] != "SPAN_END":
                raise ValueError("Malformed span")
            value = parts[i+1][1]
            if not re.fullmatch(r"\d+:\d+",value):
                raise ValueError("Malformed span coordinates")
            a,b = map(int,value.split(":"))
            if b <= a:
                raise ValueError("Empty/reversed span")
            delta = a-cursor
            if delta:
                out.append((f"MOVE_{delta:+d}",""))
            out.append((f"SEL_{b-a}","")); cursor = a; i += 3
            continue
        if k.startswith(("DEL_","FDEL_","SEL_")) or k in ("SPAN_END","POS_END"):
            raise ValueError("Backspace/native delete forbidden in revision codec")
        if k == "TEXT":
            cursor += len(s)
        elif k.startswith("MOVE_"):
            cursor += int(k[5:])
        out.append((k,s)); i += 1
    result = serialize(out)
    if not replay(result).valid:
        raise ValueError("Invalid decoded revision")
    return result
