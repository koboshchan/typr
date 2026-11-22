"""Budget-safe, conservative append/backspace synthetic decoding.

A constructive repair witness is reserved before every sampled action. This is
not an exhaustive mask of all reachable editor states: cursor motion and forward
deletion are excluded. Multi-token Unicode/escape actions are emitted atomically.
"""
import math
import string
from dataclasses import dataclass

import torch
from transformers import LogitsProcessor
from .events import WAITS, escape, replay


@dataclass(frozen=True)
class Action:
    ids: tuple
    text: str
    kind: str


class ExactReplayProcessor(LogitsProcessor):
    """Single-sequence generation only; beam search and batching fail closed."""

    def __init__(self, tokenizer, target, prompt_length, budget, edit_bias=0.0,
                 pause_temperature=1.0, pause_bias=0.0):
        if budget < 1 or pause_temperature <= 0 or not all(
                math.isfinite(x) for x in (edit_bias, pause_temperature, pause_bias)):
            raise ValueError("Invalid constraint budget or sampling calibration")
        self._literal_cache = {}
        self.tok, self.target = tokenizer, target
        self.prompt_length, self.budget = prompt_length, budget
        self.edit_bias, self.pause_temperature, self.pause_bias = (
            edit_bias, pause_temperature, pause_bias)
        self.text, self.pending, self.seen = "", [], []
        self._common_text, self._common_length = None, 0
        self.choices = None
        self.next_text = None
        self.forced_tokens = 0
        self.actions = 0
        self.eos = self.special("<END>")
        self.delete = self.special("<DEL_1>")
        self.waits = [(self.special("<W_"+w+">"), w) for w in WAITS
                      if "<W_"+w+">" in tokenizer.get_vocab()]
        self.paste = ("<PASTE>" in tokenizer.get_vocab()
                      and "<PASTE_END>" in tokenizer.get_vocab())
        if len(self.repair()) > budget:
            raise ValueError("Token budget cannot fit an exact completion witness")

    def special(self, text):
        ids = self.tok.encode(text, add_special_tokens=False)
        if len(ids) != 1 or self.tok.convert_ids_to_tokens(ids[0]) != text:
            raise ValueError("Expected single special token "+text)
        return ids[0]

    def literal(self, text):
        # Per-decoder cache, bounded and released with this essay. Candidate
        # repair witnesses repeatedly encode the same suffix and ASCII typos.
        if text not in self._literal_cache:
            if len(self._literal_cache) >= 4096:
                self._literal_cache.clear()
            self._literal_cache[text] = self.tok.encode(
                escape(text), add_special_tokens=False, split_special_tokens=True)
        return self._literal_cache[text]

    def repair(self, text=None):
        text = self.text if text is None else text
        if self._common_text != self.text:
            common = 0
            while common < min(len(self.text), len(self.target)) and self.text[common] == self.target[common]:
                common += 1
            self._common_text, self._common_length = self.text, common
        common = self._common_length
        if text == self.text:
            pass
        elif len(text) == len(self.text)+1 and text.startswith(self.text):
            if common == len(self.text) and common < len(self.target) and text[-1] == self.target[common]:
                common += 1
        elif text == self.text[:-1]:
            common = min(common, len(text))
        else:
            common = 0
            while common < min(len(text), len(self.target)) and text[common] == self.target[common]:
                common += 1
        return ([self.delete] * (len(text)-common)
                + self.literal(self.target[common:]) + [self.eos])

    def candidates(self):
        text = self.text
        if text == self.target:
            yield Action((self.eos,), text, "end")
        if text:
            yield Action((self.delete,), text[:-1], "edit")
        for ident, _ in self.waits:
            yield Action((ident,), text, "wait")
        if self.target.startswith(text) and len(text) < len(self.target):
            suffix = self.target[len(text):]
            ids = self.literal(suffix)
            # Prefer a whole valid BPE piece. Split UTF-8/escape pieces instead
            # become a forced character macro, never replacement characters.
            piece = self.tok.decode(ids[:1], clean_up_tokenization_spaces=False)
            r = replay(piece)
            if r.valid and r.text and suffix.startswith(r.text):
                yield Action(tuple(ids[:1]), text+r.text, "text")
            else:
                yield Action(tuple(self.literal(suffix[0])), text+suffix[0], "text")
            if self.paste:
                yield Action(tuple([self.special("<PASTE>")]+ids+
                                   [self.special("<PASTE_END>")]), self.target, "paste")
        # Reversible typo excursions, including escaped delimiter characters.
        for char in string.ascii_letters+string.digits+" .,!?<\\":
            yield Action(tuple(self.literal(char)), text+char, "text")
        yield Action(tuple(self.repair()), self.target, "repair")

    def __call__(self, input_ids, scores):
        if input_ids.shape[0] != 1:
            raise ValueError("Exact replay supports one sequence, no beams")
        generated = input_ids[0, self.prompt_length:].tolist()
        if generated != self.seen:
            if len(generated) != len(self.seen)+1 or generated[:-1] != self.seen:
                raise ValueError("Generation history changed")
            if self.choices is not None:
                action = self.choices.get(generated[-1])
                if action is None:
                    raise ValueError("Generation violated action mask")
                self.pending = list(action.ids)
                self.next_text = action.text
                self.choices = None
                self.actions += 1
            if not self.pending or generated[-1] != self.pending.pop(0):
                raise ValueError("Generation violated forced action")
            self.seen = generated
            if not self.pending:
                self.text = self.next_text
        remaining = self.budget-len(generated)
        if remaining <= 0:
            raise ValueError("Generation exceeded exact replay budget")
        masked = torch.full_like(scores, -torch.inf)
        if not self.pending:
            eligible = {}
            for action in self.candidates():
                if not action.ids:
                    continue
                cost = len(action.ids)+(0 if action.kind in {"end", "repair"} else len(self.repair(action.text)))
                if cost > remaining:
                    continue
                # A shared first token cannot choose two macros. Keep the first
                # action deterministically; this deliberately narrows support.
                eligible.setdefault(action.ids[0], action)
            if not eligible:
                raise RuntimeError("No budget-safe action; witness invariant broken")
            # One indexed GPU operation instead of a launch per candidate.
            identifiers = list(eligible)
            masked[0, identifiers] = scores[0, identifiers]
            if self.edit_bias:
                edits = [i for i, action in eligible.items() if action.kind == "edit"]
                masked[0, edits] += self.edit_bias
            wait_ids = [i for i, action in eligible.items() if action.kind == "wait"]
            if wait_ids:
                values = masked[0, wait_ids]
                calibrated = values/self.pause_temperature
                # Change the conditional duration distribution without changing
                # total wait mass (unless the caller requests pause_bias).
                masked[0, wait_ids] = (calibrated-calibrated.logsumexp(0)
                                      +values.logsumexp(0)+self.pause_bias)
            self.choices = eligible
            return masked
        self.forced_tokens += 1
        masked[0, self.pending[0]] = 0
        return masked


class BatchedExactReplayProcessor(LogitsProcessor):
    """Independent single-sequence masks on left-padded parallel samples.

    No beams, reordering or sample expansion. Finished rows are EOS-only until
    all rows finish; padding tokens after EOS never enter the state machine.
    """

    def __init__(self, tokenizer, targets, prompt_length, budget, **kwargs):
        self.processors = [ExactReplayProcessor(tokenizer, target, prompt_length,
                          budget, **kwargs) for target in targets]
        self.finished = [False]*len(targets)

    def __call__(self, input_ids, scores):
        if input_ids.shape[0] != len(self.processors):
            raise ValueError("Batch changed, beams/expansion unsupported")
        # Copy generation history once, rather than one GPU sync per row.
        history = input_ids.detach().cpu()
        output = torch.full_like(scores, -torch.inf)
        for j, proc in enumerate(self.processors):
            ended = (history.shape[1] > proc.prompt_length
                     and history[j, -1].item() == proc.eos)
            if self.finished[j] or ended:
                self.finished[j] = True
                output[j, proc.eos] = 0
            else:
                output[j:j+1] = proc(history[j:j+1], scores[j:j+1])
        return output
