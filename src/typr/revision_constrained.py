"""Bounded span/position action trie with an exact-completion witness.

No native deletion tokens. Coordinates count Unicode code points. At each action
boundary every candidate reserves a full repair, including cursor positioning.
The model chooses trie branches, including coordinate digits, not just SPAN.
Support is deliberately bounded: up to 16 document anchors and span sizes
2/4/8/16/32/64 plus word/suffix spans. This is not exhaustive editor search.
No mandatory edit count or delete/retype cycle is imposed.
"""
from dataclasses import dataclass
import string
import torch
from transformers import LogitsProcessor
from .events import escape

@dataclass(frozen=True)
class Action:
    ids: tuple
    text: str
    cursor: int

class RevisionReplayProcessor(LogitsProcessor):
    def __init__(self, tokenizer, target, prompt_length, budget):
        self.tok, self.target = tokenizer, target
        self.prompt_length, self.budget = prompt_length, budget
        self.text, self.cursor = "", 0
        self.seen, self.node = [], None
        self.cache = {}
        self.special_cache = {}
        self.suffix_cache = {}
        self.common_cache = {}
        self.eos = self.special("<END>")
        for s in ("<POS>","<POS_END>","<SPAN>","<SPAN_END>"):
            self.special(s)
        self.actions = self.forced_tokens = 0
        if len(self.repair("",0)) > budget:
            raise ValueError("Budget cannot fit exact completion")

    def special(self, s):
        if s in self.special_cache: return self.special_cache[s]
        ids = self.tok.encode(s, add_special_tokens=False)
        if len(ids) != 1 or self.tok.convert_ids_to_tokens(ids[0]) != s:
            raise ValueError("Missing special token "+s)
        self.special_cache[s] = ids[0]
        return ids[0]

    def literal(self, s):
        if s not in self.cache:
            if len(self.cache) > 4096:
                self.cache.clear()
            self.cache[s] = tuple(self.tok.encode(escape(s),
                add_special_tokens=False, split_special_tokens=True))
        return self.cache[s]

    def pos(self, p):
        return (self.special("<POS>"),)+self.literal(str(p))+(self.special("<POS_END>"),)

    def span(self, a, b):
        return (self.special("<SPAN>"),)+self.literal(str(a)+":"+str(b))+(self.special("<SPAN_END>"),)

    def common(self, text):
        """Exact LCP via C-level prefix comparisons, cached across cursor actions."""
        if text in self.common_cache:
            return self.common_cache[text]
        lo, hi = 0, min(len(text),len(self.target))
        while lo < hi:
            mid = (lo+hi+1)//2
            if text[:mid] == self.target[:mid]:
                lo = mid
            else:
                hi = mid-1
        if len(self.common_cache) >= 512:
            self.common_cache.clear()
        self.common_cache[text] = lo
        return lo

    def suffix(self, start):
        # Separate from the transient literal cache. The identical target suffix
        # serves many candidate repairs and survives coordinate-cache eviction.
        if start not in self.suffix_cache:
            self.suffix_cache[start] = self.literal(self.target[start:])
        return self.suffix_cache[start]

    def repair_length(self, text, cursor):
        common = self.common(text)
        cost = 1
        if common < len(text):
            cost += len(self.span(common,len(text)))
            cursor = common
        if common < len(self.target):
            if cursor != common:
                cost += len(self.pos(common))
            cost += len(self.suffix(common))
        return cost

    def repair(self, text, cursor):
        common = self.common(text)
        ids = ()
        if common < len(text):
            ids += self.span(common,len(text))
            cursor = common
        if common < len(self.target):
            if cursor != common:
                ids += self.pos(common)
            ids += self.suffix(common)
        return ids+(self.eos,)

    def candidates(self):
        text, cursor = self.text, self.cursor
        if text == self.target:
            yield Action((self.eos,),text,cursor)
        # Correct continuation is a short BPE piece, or one Unicode/escaped char.
        common = self.common(text)
        literals = list(string.ascii_letters+" .,!?")
        if cursor < len(self.target):
            suffix = self.target[cursor:]
            literals.append(suffix[0])
            ids = self.suffix(cursor)
            piece = self.tok.decode(ids[:1],clean_up_tokenization_spaces=False)
            from .events import replay
            result = replay(piece)
            if result.valid and result.text and suffix.startswith(result.text):
                literals.append(result.text)
        for s in dict.fromkeys(literals):
            yield Action(self.literal(s),text[:cursor]+s+text[cursor:],cursor+len(s))
        # Equally spaced anchors bound CPU work even for long documents.
        anchors = {0,len(text),cursor,common}
        boundaries = [i for i in range(len(text)) if i == 0 or text[i-1].isspace()]
        if boundaries:
            anchors.update(boundaries[round(j*(len(boundaries)-1)/11)] for j in range(12))
        for a in sorted(anchors):
            if a != cursor:
                yield Action(self.pos(a),text,a)
            ends = {min(len(text),a+n) for n in (2,4,8,16,32,64)}
            wordend = text.find(" ",a+1)
            if wordend > a: ends.add(wordend)
            if a == common: ends.add(len(text))
            for b in sorted(ends):
                if b > a:
                    yield Action(self.span(a,b),text[:a]+text[b:],a)

    def build(self, remaining):
        root = {}
        for action in self.candidates():
            if not action.ids:
                continue
            reserve = 0 if action.ids == (self.eos,) else self.repair_length(action.text,action.cursor)
            if len(action.ids)+reserve > remaining:
                continue
            node = root
            for ident in action.ids:
                if None in node: break
                node = node.setdefault(ident,{})
            else:
                # Prefer the shorter complete literal over an ambiguous prefix.
                node.clear()
                node[None] = action
        if not root:
            action = Action(self.repair(self.text,self.cursor),self.target,len(self.target))
            if len(action.ids) > remaining:
                raise RuntimeError("Repair witness invariant broken")
            node = root
            for ident in action.ids:
                node = node.setdefault(ident,{})
            node[None] = action
        return root

    def __call__(self,input_ids,scores):
        if input_ids.shape[0] != 1:
            raise ValueError("Use BatchedRevisionReplayProcessor for batches")
        generated = input_ids[0,self.prompt_length:].tolist()
        if generated != self.seen:
            if len(generated) != len(self.seen)+1 or generated[:-1] != self.seen:
                raise ValueError("History changed")
            ident = generated[-1]
            if self.node is None or ident not in self.node:
                raise ValueError("Invalid constrained token")
            self.node = self.node[ident]
            if None in self.node:
                action = self.node[None]
                self.text,self.cursor = action.text,action.cursor
                self.node = None
                self.actions += 1
            self.seen = generated
        remaining = self.budget-len(generated)
        if remaining <= 0:
            raise ValueError("Budget exhausted before END")
        if self.node is None:
            self.node = self.build(remaining)
        ids = list(self.node)
        masked = torch.full_like(scores,-torch.inf)
        masked[0,ids] = scores[0,ids]
        if len(ids) == 1: self.forced_tokens += 1
        return masked

class BatchedRevisionReplayProcessor(LogitsProcessor):
    """Left padded batches, no beams, row expansion or reordering."""
    def __init__(self,tokenizer,targets,prompt_length,budget):
        self.processors = [RevisionReplayProcessor(tokenizer,t,prompt_length,budget) for t in targets]
        self.finished = [False]*len(targets)

    def __call__(self,input_ids,scores):
        if input_ids.shape[0] != len(self.processors):
            raise ValueError("Batch shape changed")
        history = input_ids.detach().cpu()
        output = torch.full_like(scores,-torch.inf)
        for j,p in enumerate(self.processors):
            if self.finished[j] or (history.shape[1] > p.prompt_length and history[j,-1].item() == p.eos):
                self.finished[j] = True
                output[j,p.eos] = 0
            else:
                output[j:j+1] = p(history[j:j+1],scores[j:j+1])
        return output

def generate_batch(model,tokenizer,targets,budget=4096,**generation_kwargs):
    """Return revision-codec streams. Caller owns RNG seeding and model loading."""
    if not targets: return []
    prompts = [tokenizer.encode(t,add_special_tokens=False,split_special_tokens=True)+
               [tokenizer.convert_tokens_to_ids("<START>")] for t in targets]
    width = max(map(len,prompts))
    pad = tokenizer.pad_token_id
    device = next(model.parameters()).device
    inputs = torch.tensor([[pad]*(width-len(p))+p for p in prompts],device=device)
    mask = torch.tensor([[0]*(width-len(p))+[1]*len(p) for p in prompts],device=device)
    processor = BatchedRevisionReplayProcessor(tokenizer,targets,width,budget)
    if any(k in generation_kwargs for k in ("num_beams","num_return_sequences","logits_processor","max_new_tokens","eos_token_id","pad_token_id")):
        raise ValueError("Generation structure is fixed")
    with torch.inference_mode():
        output = model.generate(input_ids=inputs,attention_mask=mask,max_new_tokens=budget,
            logits_processor=[processor],eos_token_id=processor.processors[0].eos,
            pad_token_id=pad,**generation_kwargs)
    streams = []
    for row in output[:,width:].tolist():
        row = row[:row.index(processor.processors[0].eos)+1]
        streams.append(tokenizer.decode(row,skip_special_tokens=False,clean_up_tokenization_spaces=False))
    return streams
