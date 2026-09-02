"""Analysis helpers: per-hop retention, terminal scores, effect tests."""
from __future__ import annotations

import json
import math

import numpy as np


def load_runs(path: str) -> list[dict]:
    runs = []
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    runs.append(json.loads(line))
    except FileNotFoundError:
        pass
    return runs


def retention_series(run: dict) -> dict[int, float]:
    """Terminal claim-survival-like composite per hop (anchored to I0)."""
    # composite = mean of available anchored scores at each hop
    series = {}
    for hop in run.get("hops", []):
        m = hop["scores"]
        vals = [m[k] for k in ("number_precision", "date_precision",
                               "entity_recall", "claim_survival")
                if m.get(k) is not None]
        series[hop["hop"]] = float(np.mean(vals)) if vals else None
    return series


def ci95(xs) -> tuple[float, float] | None:
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    if not xs:
        return None
    a = np.array(xs)
    m = a.mean()
    if len(a) < 2:
        return m, m
    se = a.std(ddof=1) / math.sqrt(len(a))
    return m - 1.96 * se, m + 1.96 * se


def aggregate_terminal(runs: list[dict], metric: str = "claim_survival") -> dict:
    """Group runs by (topology, protocol, power, hierarchy, model) -> terminal metric."""
    groups: dict[tuple, list[float]] = {}
    meta: dict[tuple, dict] = {}
    for r in runs:
        if not r.get("hops"):
            continue
        last = r["hops"][-1]["scores"]
        if last.get(metric) is None:
            continue
        key = (r["topology"], r["protocol"], r["power"], r["hierarchy"], r["model"])
        groups.setdefault(key, []).append(last[metric])
        meta[key] = dict(topology=r["topology"], protocol=r["protocol"],
                         power=r["power"], hierarchy=r["hierarchy"], model=r["model"],
                         n_sources=len({r["source_sid"] for r in runs if (r["topology"], r["protocol"], r["power"], r["hierarchy"], r["model"]) == key}))
    out = []
    for key, vals in groups.items():
        lo, hi = ci95(vals)
        m = float(np.mean(vals))
        out.append(dict(**meta[key], mean=round(m, 4),
                        ci_lo=round(lo, 4) if lo is not None else None,
                        ci_hi=round(hi, 4) if hi is not None else None,
                        n=len(vals)))
    out.sort(key=lambda d: (d["topology"], d["protocol"], d["power"], d["model"]))
    return out
