"""A deliberately simple append-only baseline, not an individual's writing history."""
import random
from .events import serialize

def generate_baseline(text, seed=42):
    rng = random.Random(seed)
    parts = []
    for c in text:
        if c.isspace() and rng.random() < 0.15:
            parts.append(("W_500",""))
        parts.append(("TEXT",c))
    return serialize(parts)+"<END>"
