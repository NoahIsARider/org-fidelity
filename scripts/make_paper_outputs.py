"""Produce paper-ready artifacts from final run data:

  results/summary.json     -- every scalar the manuscript needs (values for {{TOKEN}})
  paper/tables/*.md        -- markdown tables for {{TABLE:x}} / {{FIG:x}} slots
  figures/fig1..figN.png   -- final figures

Run AFTER all experiment stages are complete.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scipy import stats as st  # noqa: E402

RESULTS = os.path.join(ROOT, "results", "runs.jsonl")
BASELINES = os.path.join(ROOT, "results", "baselines.jsonl")
TABDIR = os.path.join(ROOT, "paper", "tables")
FIGDIR = os.path.join(ROOT, "figures")
SUMMARY = os.path.join(ROOT, "results", "summary.json")

PRIMARY = "deepseek-flash"
SECONDARY = "deepseek-pro"

TOPO_ORDER = ["flat", "chain3", "chain4", "tree-d2-f3", "tree-d3-f3", "net-d2-f5"]


def load(path):
    out = []
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def term(r):
    return r["hops"][-1]["scores"] if r.get("hops") else {}


def vals(runs, cond, metric):
    return [term(r).get(metric) for r in runs if cond(r) and term(r).get(metric) is not None]


def mean(xs):
    return float(np.mean(xs)) if xs else float("nan")


def welch(a, b):
    if len(a) < 2 or len(b) < 2:
        return None
    t, p = st.ttest_ind(a, b, equal_var=False)
    return t, p


def fmt_tp(t, p):
    if t is None:
        return "n/a"
    star = ""
    if p < 0.001:
        star = "***"
    elif p < 0.01:
        star = "**"
    elif p < 0.05:
        star = "*"
    elif p < 0.1:
        star = "†"
    return f"{t:.2f}, p={p:.3f}{star}"


def main():
    os.makedirs(TABDIR, exist_ok=True)
    os.makedirs(FIGDIR, exist_ok=True)
    runs = load(RESULTS)
    bl = load(BASELINES)
    S = {}

    # ------------------------------------------------------------------ main cells
    cells = {}
    for r in runs:
        if r["hierarchy"] is False:
            continue
        if r["model"] not in (PRIMARY, SECONDARY):
            continue
        k = (r["topology"], r["protocol"], bool(r["power"]))
        cells.setdefault(k, []).append(r)
    all_cells = sorted(cells)

    # main table rows: terminal claim survival & negative survival (mean±sd)
    rows = []
    for k in all_cells:
        rs = cells[k]
        c = [term(r)["claim_survival"] for r in rs]
        n = [term(r)["negative_survival"] for r in rs]
        p_ = [term(r)["positive_survival"] for r in rs]
        rows.append(dict(topology=k[0], protocol=k[1], power=int(k[2]), n=len(rs),
                         claim=mean(c), claim_sd=float(np.std(c, ddof=1)) if len(c) > 1 else 0,
                         neg=mean(n), pos=mean(p_)))
    with open(os.path.join(TABDIR, "t_main.md"), "w") as f:
        f.write("| Topology | Protocol | Power | n | Claim surv. | Neg. surv. | Pos. surv. |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['topology']} | {r['protocol']} | {r['power']} | {r['n']} | "
                    f"{r['claim']:.3f} | {r['neg']:.3f} | {r['pos']:.3f} |\n")

    def cond(topo=None, proto=None, pw=None, model=None, hier=True):
        def f(r):
            if r["hierarchy"] is not bool(hier):
                return False
            if model and r["model"] != model:
                return False
            if topo is not None and r["topology"] != topo:
                return False
            if proto is not None and r["protocol"] != proto:
                return False
            if pw is not None and bool(r["power"]) != pw:
                return False
            return True
        return f

    # ------------------------------------------------------------------ scalars
    def sc(key, fn):
        S[key] = fn()

    # protocol main effect (primary model, all topologies, both power)
    sc("VAL:faithful", lambda: mean(vals(runs, cond(proto="faithful", model=PRIMARY), "claim_survival")))
    sc("VAL:summary", lambda: mean(vals(runs, cond(proto="summary", model=PRIMARY), "claim_survival")))
    t, p = welch(vals(runs, cond(proto="summary", model=PRIMARY), "claim_survival"),
                 vals(runs, cond(proto="faithful", model=PRIMARY), "claim_survival"))
    sc("T:proto", lambda: float(f"{t:.2f}"))
    sc("P:proto", lambda: float(f"{p:.3g}"))
    sc("DF:proto", lambda: len(vals(runs, cond(proto="summary", model=PRIMARY), "claim_survival")) - 1)
    sc("VAL:proto_delta", lambda: mean(vals(runs, cond(proto="faithful", model=PRIMARY), "claim_survival"))
       - mean(vals(runs, cond(proto="summary", model=PRIMARY), "claim_survival")))
    sc("PCT:faithful_floor", lambda: 100 * mean(vals(runs, cond(proto="faithful", model=PRIMARY), "claim_survival")))

    # H1: depth under summary (primary)
    for tp in ("flat", "chain3", "chain4"):
        sc(f"VAL:{tp}", lambda tp=tp: mean(vals(runs, cond(topo=tp, proto="summary", model=PRIMARY), "claim_survival")))
    # first-hop loss under summary (primary; hop-1 vs source)
    hop1 = []
    for r in runs:
        if r["model"] == PRIMARY and r["protocol"] == "summary" and r.get("hops"):
            hop1.append(r["hops"][0]["scores"]["claim_survival"])
    sc("VAL:hop1", lambda: mean(hop1))
    # marginal loss after hop 1: terminal of chain4 (3 events) vs hop1 of chain3
    # approximation: mean anchored claim at hop k from retention curve (see below)
    # H1 refined: compare chain3 terminal vs flat terminal
    a3 = vals(runs, cond(topo="chain3", proto="summary", model=PRIMARY), "claim_survival")
    a4 = vals(runs, cond(topo="chain4", proto="summary", model=PRIMARY), "claim_survival")
    t, p = welch(a3, a4)
    sc("H1_t", lambda: float(f"{t:.2f}"))
    sc("H1_p", lambda: float(f"{p:.3g}"))

    # H2: load (tree/net under summary vs chain3, primary)
    load_cells = [tp for tp in TOPO_ORDER if tp not in ("flat", "chain3", "chain4")]
    a_load = [v for tp in load_cells for v in vals(runs, cond(topo=tp, proto="summary", model=PRIMARY), "claim_survival")]
    sc("DELTA:load", lambda: mean(a_load) - mean(a3))
    t, p = welch(a_load, a3)
    sc("T:load", lambda: float(f"{t:.2f}"))
    sc("P:load", lambda: float(f"{p:.3g}"))
    sc("DF:load", lambda: len(a_load) + len(a3) - 2)

    # H3: negative survival, summary, primary model
    neg_off = vals(runs, cond(proto="summary", pw=False, model=PRIMARY), "negative_survival")
    neg_on = vals(runs, cond(proto="summary", pw=True, model=PRIMARY), "negative_survival")
    sc("VAL:neg_off", lambda: mean(neg_off))
    sc("VAL:neg_on", lambda: mean(neg_on))
    sc("PCT:neg_drop", lambda: 100 * (mean(neg_off) - mean(neg_on)) / max(mean(neg_off), 1e-9))
    t, p = welch(neg_on, neg_off)
    sc("T:neg", lambda: float(f"{t:.2f}"))
    sc("P:neg", lambda: float(f"{p:.3g}"))
    sc("DF:neg", lambda: len(neg_on) + len(neg_off) - 2)
    # positives unaffected
    pos_on = vals(runs, cond(proto="summary", pw=True, model=PRIMARY), "positive_survival")
    pos_off = vals(runs, cond(proto="summary", pw=False, model=PRIMARY), "positive_survival")
    sc("VAL:pos_on", lambda: mean(pos_on))
    sc("VAL:pos_off", lambda: mean(pos_off))
    t, p = welch(pos_on, pos_off)
    sc("T:pos", lambda: float(f"{t:.2f}"))
    sc("P:pos", lambda: float(f"{p:.3g}"))

    # H4: interaction protocol x power on negative survival (primary): diff-in-diff
    d_faith = mean(vals(runs, cond(proto="faithful", pw=True, model=PRIMARY), "negative_survival")) \
        - mean(vals(runs, cond(proto="faithful", pw=False, model=PRIMARY), "negative_survival"))
    d_summ = mean(neg_on) - mean(neg_off)
    sc("STAT:interaction", lambda: f"diff-in-diff = {d_summ - d_faith:.3f} (faithful Δ={d_faith:.3f}, summary Δ={d_summ:.3f})")

    # H5: role framing ablation (hierarchy labels on vs off), summary, chain3, primary
    hi0 = vals(runs, cond(topo="chain3", proto="summary", pw=False, hier=False, model=PRIMARY), "claim_survival")
    hi1 = vals(runs, cond(topo="chain3", proto="summary", pw=False, hier=True, model=PRIMARY), "claim_survival")
    sc("VAL:hi0", lambda: mean(hi0))
    sc("VAL:hi1", lambda: mean(hi1))
    t, p = welch(hi1, hi0)
    sc("T:hi", lambda: float(f"{t:.2f}"))
    sc("P:hi", lambda: float(f"{p:.3g}"))
    sc("DF:hi", lambda: len(hi1) + len(hi0) - 2)

    # baseline comparisons
    bmean = {}
    for b in ("identity", "truncation", "random_drop", "extractive"):
        v = [r["scores"]["claim_survival"] for r in bl if r["baseline"] == b]
        bmean[b] = mean(v)
        sc(f"VAL:base_{b}", lambda b=b: mean(v))
    sc("VAL:base_extractive", lambda: bmean["extractive"])
    sc("VAL:base_trunc", lambda: bmean["truncation"])
    sc("VAL:base_rand", lambda: bmean["random_drop"])
    # length ratio of LLM summaries vs sources
    lr = []
    for r in runs:
        if r["model"] == PRIMARY and r["protocol"] == "summary" and r.get("hops"):
            lr.append(len(r["hops"][0]["text"].split()) / max(1, len(r["source_text"].split())))
    sc("PCT:len_similar", lambda: 100 * mean(lr))
    sc("PCT:semantic_extra", lambda: 100 * max(0, bmean["extractive"] - mean(hop1)) / max(mean(hop1), 1e-9))

    # model robustness: flash vs pro on shared subset (chain3/4/flat, summary)
    m1 = vals(runs, cond(proto="summary", model=PRIMARY), "claim_survival")
    m2 = vals(runs, cond(proto="summary", model=SECONDARY), "claim_survival")
    sc("VAL:m1", lambda: mean(m1))
    sc("VAL:m2", lambda: mean(m2))
    t, p = welch(m1, m2)
    sc("T:model", lambda: float(f"{t:.2f}"))
    sc("P:model", lambda: float(f"{p:.3g}"))

    # repetition stability: within-cell SD across reps (primary, summary)
    sd_rep = []
    from collections import defaultdict
    bycell = defaultdict(list)
    for r in runs:
        if r["model"] == PRIMARY and r["protocol"] == "summary":
            bycell[(r["source_sid"], r["topology"], r["power"], r["rep"])] = term(r)["claim_survival"]
    cellsrc = defaultdict(list)
    for (sid, tp, pw, rep), v in bycell.items():
        cellsrc[(sid, tp, pw)].append(v)
    for k, v in cellsrc.items():
        if len(v) >= 2:
            sd_rep.append(float(np.std(v)))
    sc("SD:rep", lambda: mean(sd_rep) if sd_rep else float("nan"))

    # judge audit file (if exists)
    ja_path = os.path.join(ROOT, "results", "judge_audit.json")
    if os.path.exists(ja_path):
        ja = json.load(open(ja_path))
        sc("N:judge_audit", lambda: ja.get("n_claims", "?"))
        sc("PCT:judge_agree", lambda: 100 * ja["test_retest_t0_vs_t07"]["agreement"])
        sc("KAPPA:judge", lambda: ja["test_retest_t0_vs_t07"]["kappa"])
        sc("PCT:judge_model", lambda: 100 * ja["cross_model_flash_vs_pro"]["agreement"])

    # write summary
    with open(SUMMARY, "w") as f:
        json.dump(S, f, indent=1, default=str)
    print("summary.json written with", len(S), "scalars")
    for k, v in S.items():
        if isinstance(v, float):
            print(f"  {k} = {v:.4f}")
        else:
            print(f"  {k} = {v}")

    # ------------------------------------------------------------------ figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Fig 1: retention curves (primary, pooled power) by protocol
    ret = defaultdict(list)
    for r in runs:
        if r["model"] != PRIMARY:
            continue
        for h in r["hops"]:
            ret[(r["protocol"], h["hop"])].append(h["scores"]["claim_survival"])
    plt.figure(figsize=(6.5, 4.5))
    for proto in ("faithful", "summary"):
        xs = sorted(h for (p, h) in ret if p == proto)
        ys = [mean(ret[(proto, x)]) for x in xs]
        plt.plot(xs, ys, marker="o", label=f"{proto} protocol")
    plt.xlabel("Transmission hop (anchored to source)")
    plt.ylabel("Mean claim survival")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIGDIR, "fig1_retention.png"), dpi=200)
    plt.close()

    # Fig 2: negative vs positive survival by power under summary (primary)
    plt.figure(figsize=(6, 4.5))
    groups = [("power off", neg_off), ("power on", neg_on)]
    m_ = [mean(v) for _, v in groups]
    plt.bar(range(len(m_)), m_, color=["#4C72B0", "#C44E52"])
    plt.xticks(range(len(m_)), [g for g, _ in groups])
    plt.ylabel("Negative-signal survival (summary)")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGDIR, "fig2_neg_power.png"), dpi=200)
    plt.close()

    # Fig 3: baselines vs LLM hop-1 (claim survival bars)
    plt.figure(figsize=(7, 4.5))
    names = ["identity", "extractive\n(50%)", "truncation\n(50%)", "random\n(40%)", "LLM summary\nhop 1"]
    ys = [bmean["identity"], bmean["extractive"], bmean["truncation"], bmean["random_drop"], mean(hop1)]
    plt.bar(range(len(ys)), ys, color=["#55A868", "#C44E52", "#8172B3", "#CCB974", "#DD8452"])
    plt.xticks(range(len(ys)), names)
    plt.ylabel("Claim survival")
    plt.ylim(0, 1.1)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGDIR, "fig3_baselines.png"), dpi=200)
    plt.close()

    # Fig 4: load effect under summary (topology means)
    plt.figure(figsize=(7, 4.5))
    tps = ["chain3", "tree-d2-f3", "tree-d3-f3", "net-d2-f5"]
    mv = [mean(vals(runs, cond(topo=t, proto="summary", model=PRIMARY), "claim_survival")) for t in tps]
    plt.bar(range(len(tps)), mv, color="#4C72B0")
    plt.xticks(range(len(tps)), tps)
    plt.ylabel("Terminal claim survival (summary)")
    plt.ylim(0, max(mv) * 1.2 + 0.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGDIR, "fig4_load.png"), dpi=200)
    plt.close()

    print("figures done")


if __name__ == "__main__":
    main()
