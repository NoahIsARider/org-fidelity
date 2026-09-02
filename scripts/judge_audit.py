"""Audit the LLM-as-judge: consistency + model agreement on real hop messages.

Samples K hop messages from the run pool (stratified), re-adjudicates claims
with (1) the same judge model at temperature 0.7 (test-retest) and (2) a
different judge model (deepseek-v4-pro) at temperature 0.0. Reports
per-claim agreement and Cohen's kappa.
"""
from __future__ import annotations

import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from orgfidelity.metrics import judge_claims  # noqa: E402
from orgfidelity.sources import make_sources  # noqa: E402

RESULTS = os.path.join(ROOT, "results", "runs.jsonl")


def load_runs():
    rows = []
    for line in open(RESULTS):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def sample_messages(rows, k=24, seed=42):
    rng = random.Random(seed)
    msgs = []
    for r in rows:
        if r["model"] != "deepseek-flash":
            continue
        for h in r.get("hops", []):
            if h["hop"] in (1, 3):
                msgs.append((r["source_sid"], h["hop"], h["text"]))
    seen, uniq = set(), []
    for sid, hop, text in msgs:
        if text not in seen:
            seen.add(text)
            uniq.append((sid, hop, text))
    return rng.sample(uniq, min(k, len(uniq)))


def kappa(a, b):
    n = len(a)
    p_o = sum(1 for x, y in zip(a, b) if x == y) / n
    pa, pb = sum(a) / n, sum(b) / n
    p_e = pa * pb + (1 - pa) * (1 - pb)
    if p_e == 1:
        return 1.0 if p_o == 1 else 0.0
    return (p_o - p_e) / (1 - p_e)


def main():
    rows = load_runs()
    sample = sample_messages(rows)
    smap = {s.sid: [c[0] for c in s.claims] for s in make_sources(30)}
    print(f"audit sample: {len(sample)} messages", flush=True)

    tr_a, tr_b, cm_a, cm_b = [], [], [], []
    for i, (sid, hop, text) in enumerate(sample):
        claims = smap[sid]
        a = judge_claims(text, claims, judge_model="deepseek-flash", temperature=0.0)
        b = judge_claims(text, claims, judge_model="deepseek-flash", temperature=0.7)
        c = judge_claims(text, claims, judge_model="deepseek-pro", temperature=0.0)
        tr_a += a
        tr_b += b
        cm_a += a
        cm_b += c
        if (i + 1) % 6 == 0:
            print(f"  {i+1}/{len(sample)}", flush=True)

    out = {
        "n_messages": len(sample),
        "n_claims": len(tr_a),
        "test_retest_t0_vs_t07": {
            "agreement": round(sum(1 for x, y in zip(tr_a, tr_b) if x == y) / len(tr_a), 4),
            "kappa": round(kappa(tr_a, tr_b), 4),
        },
        "cross_model_flash_vs_pro": {
            "agreement": round(sum(1 for x, y in zip(cm_a, cm_b) if x == y) / len(cm_a), 4),
            "kappa": round(kappa(cm_a, cm_b), 4),
        },
    }
    print(json.dumps(out, indent=2))
    with open(os.path.join(ROOT, "results", "judge_audit.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
