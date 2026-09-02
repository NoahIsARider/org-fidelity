"""Non-LLM baselines for information-loss comparison.

These transform the source text deterministically and are scored with the
same fidelity suite.  They represent the "compression / channel noise"
alternative explanation: if LLM organizational transmission loses MORE than
an equally aggressive extractive compression, the loss is semantic and
organizational, not merely a capacity effect.

Baselines:
- identity:       no-op (ceiling, fidelity = 1.0)
- truncation:     keep the first k% of sentences (pure capacity loss)
- random_drop:    drop p of sentences at random (noise channel)
- extractive:     sentence-level TextRank-style key-sentence selection
- flatten:        same as identity (placeholder for graph-level null)
"""
from __future__ import annotations

import random
import re


def identity(text: str) -> str:
    return text


def truncation(text: str, ratio: float = 0.5) -> str:
    sents = _sentences(text)
    k = max(1, int(len(sents) * ratio))
    return " ".join(sents[:k])


def random_drop(text: str, p: float = 0.4, seed: int = 0) -> str:
    rng = random.Random(seed)
    sents = _sentences(text)
    return " ".join(s for s in sents if rng.random() > p)


def extractive(text: str, ratio: float = 0.5) -> str:
    """Lightweight graph-based extractive summarizer (TextRank flavor)."""
    sents = _sentences(text)
    if len(sents) <= 2:
        return " ".join(sents)
    stop = set("""a an the of in on at to for with and or but is are was were be been
                  that this these those it its as by from has have had not no we they he she
                  i you our your their report reports reported total""".split())
    toks = [re.findall(r"[a-zA-Z][a-zA-Z\-']+", s.lower()) for s in sents]
    words = [t for t in toks for t in t]
    from collections import Counter
    freq = Counter(w for w in words if w not in stop)
    maxf = max(freq.values()) if freq else 1

    def score(s):
        seen = set()
        return sum(freq[w] / maxf for w in s if w not in stop and not (w in seen or seen.add(w)))

    ranked = sorted(range(len(sents)), key=lambda i: score(toks[i]), reverse=True)
    k = max(1, int(len(sents) * ratio))
    keep = sorted(ranked[:k])
    return " ".join(sents[i] for i in keep)


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p]


BASELINES = {
    "identity": identity,
    "truncation": lambda t: truncation(t, 0.5),
    "random_drop": lambda t: random_drop(t, 0.4, seed=7),
    "extractive": lambda t: extractive(t, 0.5),
}
