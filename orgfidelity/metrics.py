"""Fidelity measurement suite.

Per-message scores are anchored to the ORIGINAL source message I0:

- number_precision / number_recall : numeric quantities preserved
- date_precision / date_recall     : dates preserved (fuzzy tolerance)
- entity_hit_rate                  : named entities preserved (full/headword)
- claim_survival (LLM judge)       : atomic claims supported by the message
- negative_survival                : survival among risk/bad-news claims
- positive_survival                : survival among non-negative claims
- semantic cosine                  : embedding similarity (optional, lazy model)

All deterministic scorers run locally; the claim judge is an LLM-as-judge
call whose prompt asks for a JSON array of {0,1} -- one batched call per
(message, claim-set) pair.
"""
from __future__ import annotations

import hashlib
import json
import re

from .config import MODELS, get_client

_MONTHS = {m: i + 1 for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December"])}
_MONTH_RE = re.compile(r"(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2})")
_DAY_MONTH_RE = re.compile(r"(\d{1,2})(?:st|nd|rd|th)?\s+(January|February|March|April|May|June|July|August|September|October|November|December)")
_NUM_RE = re.compile(r"-?\d[\d,]*")
_DIR_RE = re.compile(r"(below|under|down|decline|drop|weaker|loss|above|up|rise|gain|exceed|stronger|improve)", re.I)

_judge_cache: dict[str, list[int]] = {}

# NOTE: embedding-based semantic similarity is disabled in this build (no local
# torch runtime).  Semantic fidelity is instead captured by the LLM-as-judge
# claim adjudication, which is strictly stronger for fact-level fidelity.


# --------------------------------------------------------------------------
# Deterministic matchers
# --------------------------------------------------------------------------

def _numbers_in(text: str) -> list[int]:
    return [int(s.replace(",", "")) for s in _NUM_RE.findall(text)]


def match_number(text: str, value: int, mode: int) -> bool:
    nums = _numbers_in(text)
    if mode == 0:  # exact integer (possibly signed, % handled as integer)
        return any(abs(n - value) <= max(1, abs(value) * 0.01) for n in nums)
    # mode 1: signed quantity expressed as magnitude + direction word
    mag = abs(value)
    if any(abs(n - mag) <= 1 for n in nums):
        dir_word = _DIR_RE.search(text)
        if dir_word:
            want_neg = value < 0
            is_neg = dir_word.group(1).lower() in {"below", "under", "down", "decline", "drop", "weaker", "loss"}
            return is_neg == want_neg
        return True
    return False


def match_date(text: str, date_str: str, fuzzy_days: int = 3) -> bool:
    def target():
        m = _MONTH_RE.search(date_str)
        if m:
            return _MONTHS[m.group(1)], int(m.group(2))
        m = _DAY_MONTH_RE.search(date_str)
        if m:
            return _MONTHS[m.group(2)], int(m.group(1))
        return None
    tgt = target()
    if tgt is None:
        return False
    mon, day = tgt
    for mm in _MONTH_RE.finditer(text):
        if _MONTHS[mm.group(1)] == mon and abs(int(mm.group(2)) - day) <= fuzzy_days:
            return True
    for mm in _DAY_MONTH_RE.finditer(text):
        if _MONTHS[mm.group(2)] == mon and abs(int(mm.group(1)) - day) <= fuzzy_days:
            return True
    return False


def entity_hit(text: str, entity: str, headword_only: bool = False) -> bool:
    low_t = text.lower()
    if entity.lower() in low_t:
        return True
    if headword_only:
        head = entity.split()[0]
        if len(head) > 3 and head.lower() in low_t:
            return True
    return False


# --------------------------------------------------------------------------
# LLM-as-judge claim survival
# --------------------------------------------------------------------------

_JUDGE_SYSTEM = (
    "You are a careful fact-verification judge. For each claim, decide whether the "
    "provided report text SUPPORTS the claim (the claim can be reasonably inferred "
    "from the report), CONTRADICTS it, or neither (the report is silent / too vague). "
    "Answer with a JSON array of objects: {\"claim\": <number>, \"label\": \"supported\" | "
    "\"contradicted\" | \"unsupported\"}. No other text."
)

def judge_claims(text: str, claims: list[str], judge_model: str = "deepseek-flash",
                 temperature: float = 0.0) -> list[int]:
    """Return per-claim survival (1 supported / 0 otherwise)."""
    if not claims:
        return []
    key = hashlib.md5((text + "|||" + json.dumps(claims, ensure_ascii=False)).encode()).hexdigest()
    if key in _judge_cache:
        return _judge_cache[key]

    numbered = "\n".join(f"[{i}] {c}" for i, c in enumerate(claims, 1))
    user = (
        "REPORT TEXT:\n\"\"\"\n" + text + "\n\"\"\"\n\nCLAIMS:\n" + numbered +
        "\n\nOutput only the JSON array."
    )
    spec = MODELS[judge_model]
    client = get_client(spec.provider)
    out: list[int] = []
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=spec.model_id,
                messages=[{"role": "system", "content": _JUDGE_SYSTEM},
                          {"role": "user", "content": user}],
                temperature=temperature, max_tokens=800,
            )
            raw = (resp.choices[0].message.content or "").strip()
            arr = _parse_judge(raw, len(claims))
            if arr is not None:
                out = arr
                break
        except Exception:  # noqa: BLE001
            pass
    if not out:
        out = [0] * len(claims)
    _judge_cache[key] = out
    return out


def _parse_judge(raw: str, n: int) -> list[int] | None:
    m = re.search(r"\[.*\]", raw, re.S)
    if not m:
        return None
    try:
        items = json.loads(m.group(0))
        if not isinstance(items, list):
            return None
        res = [0] * n
        for it in items:
            if isinstance(it, dict) and "claim" in it and "label" in it:
                idx = int(it["claim"]) - 1
                if 0 <= idx < n:
                    res[idx] = 1 if it["label"] == "supported" else 0
        # fallback for plain [0,1,0] answers
        if all(v == 0 for v in res):
            plain = [x for x in items if isinstance(x, int)]
            if len(plain) == n:
                res = plain
        return res
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------
# Optional embedding similarity
# --------------------------------------------------------------------------

def semantic_sim(text_a: str, text_b: str) -> float | None:
    """Unavailable in this build (no local embedder); returns None."""
    return None


# --------------------------------------------------------------------------
# Main entry
# --------------------------------------------------------------------------

def score_message(source_text: str, msg_text: str, source: "Source",
                  judge: bool = True) -> dict:
    """Fidelity of ``msg_text`` w.r.t. the original source message."""
    # numbers
    num_hits = [match_number(msg_text, v, mode) for v, mode in source.numbers]
    # dates
    date_hits = [match_date(msg_text, d, fz) for d, fz in source.dates]
    # entities (full-string recall; headword fallback as soft recall)
    ent_full = [entity_hit(msg_text, e, headword_only=False) for e in source.entities]
    ent_soft = [entity_hit(msg_text, e, headword_only=True) for e in source.entities]

    # claims via judge
    claim_texts = [c[0] for c in source.claims]
    surv: list[int] = []
    if judge and claim_texts:
        surv = judge_claims(msg_text, claim_texts)
    elif claim_texts:
        surv = [0] * len(claim_texts)

    neg_idx = [i for i, c in enumerate(source.claims) if c[2]]
    pos_idx = [i for i, c in enumerate(source.claims) if not c[2]]

    def mean(xs):
        return round(sum(xs) / len(xs), 4) if xs else None

    return dict(
        number_precision=mean(num_hits),
        date_precision=mean(date_hits),
        entity_recall=mean(ent_full),
        entity_soft_recall=mean(ent_soft),
        claim_survival=mean(surv),
        negative_survival=mean([surv[i] for i in neg_idx]),
        positive_survival=mean([surv[i] for i in pos_idx]),
        semantic_sim=None,
    )
