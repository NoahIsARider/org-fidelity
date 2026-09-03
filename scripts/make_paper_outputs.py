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
    def _write_table(name, header, rows, caption=None):
        path = os.path.join(TABDIR, f"{name}.md")
        with open(path, "w") as f:
            if caption:
                f.write(f"**{caption}**\n\n")
            f.write("| " + " | ".join(header) + " |\n")
            f.write("|" + "---|" * len(header) + "\n")
            for r in rows:
                f.write("| " + " | ".join(str(x) for x in r) + " |\n")

    _write_table("main", ["Topology", "Protocol", "Power", "n", "Claim surv.", "Neg. surv.", "Pos. surv."],
                 [[r['topology'], r['protocol'], r['power'], r['n'],
                   f"{r['claim']:.3f}", f"{r['neg']:.3f}", f"{r['pos']:.3f}"] for r in rows],
                 caption="Table 2. Terminal fidelity by topology x protocol x power (pooled over models and reps)")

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
    sc("DF:pos", lambda: len(pos_on) + len(pos_off) - 2)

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
    sc("DELTA:hi", lambda: mean(hi1) - mean(hi0))
    t, p = welch(hi1, hi0)
    sc("T:hi", lambda: float(f"{t:.2f}"))
    sc("P:hi", lambda: float(f"{p:.3g}"))
    sc("DF:hi", lambda: len(hi1) + len(hi0) - 2)

    # marginal loss after hop 1: absolute per-hop decline beyond hop 1
    # (percentage points of claim survival, relative to full score 1.0)
    hop_after = []
    for r in runs:
        if r["model"] != PRIMARY or r["protocol"] != "summary" or not r.get("hops"):
            continue
        hs = sorted(r["hops"], key=lambda h: h["hop"])
        for h1, h2 in zip(hs[:-1], hs[1:]):
            if h1["hop"] >= 2:
                s1 = h1["scores"].get("claim_survival")
                s2 = h2["scores"].get("claim_survival")
                if s1 is not None and s2 is not None:
                    hop_after.append(s1 - s2)
    sc("PCT:hop_after", lambda: 100 * mean(hop_after) if hop_after else float("nan"))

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

    # ------------------------------------------------------------------ tables
    # Table H1: depth comparison under summary (primary model)
    def _mean_sd_n(vs):
        vs = [v for v in vs if v is not None]
        if not vs:
            return "—", "—", 0
        return f"{mean(vs):.3f}", f"{np.std(vs, ddof=1):.3f}", len(vs)

    def _pw(a, b):
        r = welch(a, b)
        if r is None:
            return "n/a"
        t, p = r
        ps = "< 0.001" if p < 0.001 else f"{p:.3f}"
        return f"t={t:.2f}, p={ps}"

    def _pval(vs1, vs2):
        r = welch(vs1, vs2)
        return None if r is None else r[1]

    def _status(pval, direction_ok=True, refined=False):
        if pval is None:
            return "n/a"
        if refined:
            return "refined (first-hop)" if pval < 0.05 else "refined (ns)"
        if pval < 0.05 and direction_ok:
            return "supported"
        if pval < 0.05:
            return "reversed"
        return "not supported"

    # H1 table
    h1_rows = []
    for tp in ("flat", "chain3", "chain4"):
        v = vals(runs, cond(topo=tp, proto="summary", model=PRIMARY), "claim_survival")
        m, s, n = _mean_sd_n(v)
        h1_rows.append([tp, m, s, n])
    h1_rows[0].append("—")
    h1_rows[1].append(_pw(vals(runs, cond(topo="flat", proto="summary", model=PRIMARY), "claim_survival"),
                          vals(runs, cond(topo="chain3", proto="summary", model=PRIMARY), "claim_survival")))
    h1_rows[2].append(_pw(vals(runs, cond(topo="flat", proto="summary", model=PRIMARY), "claim_survival"),
                          vals(runs, cond(topo="chain4", proto="summary", model=PRIMARY), "claim_survival")))
    _write_table("H1", ["Topology", "Claim surv. (M)", "SD", "n", "vs flat"], h1_rows,
                 caption="Table 3. H1: terminal claim survival under summarization by depth (primary model)")

    # H3 table
    h3_rows = []
    for proto in ("faithful", "summary"):
        for pw in (False, True):
            neg = vals(runs, cond(proto=proto, pw=pw, model=PRIMARY), "negative_survival")
            pos = vals(runs, cond(proto=proto, pw=pw, model=PRIMARY), "positive_survival")
            nm, ns, nn = _mean_sd_n(neg)
            pm_, ps_, pn = _mean_sd_n(pos)
            h3_rows.append([proto, "on" if pw else "off", nm, ns, nn, pm_, ps_, pn])
    _write_table("H3", ["Protocol", "Power", "Neg. surv. (M)", "SD", "n", "Pos. surv. (M)", "SD", "n"], h3_rows,
                 caption="Table 4. H3: negative- and positive-signal survival by protocol and power regime (primary model)")

    # baseline cells for Hsummary
    flat_v = vals(runs, cond(topo="flat", proto="summary", model=PRIMARY), "claim_survival")
    chain4_v = vals(runs, cond(topo="chain4", proto="summary", model=PRIMARY), "claim_survival")

    # H4: formal interaction test via OLS on negative survival (primary): y ~ protocol*power
    import numpy.linalg as la
    X, y = [], []
    for r in runs:
        if r["model"] != PRIMARY or r["protocol"] not in ("faithful", "summary"):
            continue
        s = 1.0 if r["protocol"] == "summary" else 0.0
        p = 1.0 if r["power"] else 0.0
        v = term(r).get("negative_survival")
        if v is None:
            continue
        X.append([1.0, s, p, s * p])
        y.append(v)
    Xm = np.array(X)
    ym = np.array(y)
    beta, _, _, _ = la.lstsq(Xm, ym, rcond=None)
    n, k = Xm.shape
    yhat = Xm @ beta
    dof = n - k
    s2 = np.sum((ym - yhat) ** 2) / dof
    cov = s2 * la.inv(Xm.T @ Xm)
    se = np.sqrt(np.diag(cov))
    t_int = beta[3] / se[3]
    p_int = 2 * (1 - st.t.cdf(abs(t_int), dof))
    sc("T:interaction", lambda: float(f"{t_int:.2f}"))
    sc("P:interaction", lambda: float(f"{p_int:.3g}"))

    h1_status = _status(_pval(flat_v, chain4_v), refined=True)
    h2_status = _status(_pval(a3, a_load))
    h3_status = _status(_pval(neg_off, neg_on), direction_ok=(mean(neg_on) < mean(neg_off)))
    ppos = _pval(pos_off, pos_on)
    pos_status = "positive enhanced" if (ppos is not None and ppos < 0.05 and mean(pos_on) > mean(pos_off)) else "positive unaffected"
    h4_status = _status(p_int)
    h5_status = _status(_pval(hi0, hi1), direction_ok=(mean(hi1) > mean(hi0)))

    def _row2(hyp, desc, vs1, vs2, status):
        m1, s1, n1 = _mean_sd_n(vs1)
        m2, s2, n2 = _mean_sd_n(vs2)
        if vs1 and vs2:
            r = welch(vs1, vs2)
            test = "n/a" if r is None else _pw(vs1, vs2)
        else:
            test = "n/a"
        return [hyp, desc, f"{m1} ({n1})", f"{m2} ({n2})", test, status]

    summ_rows = [
        _row2("H1", "Depth: chain4 vs flat (summary)", flat_v, chain4_v, h1_status),
        _row2("H2", "Load: tree/net vs chain3 (summary)", a3, a_load, h2_status),
        _row2("H3", "Power: neg survival on vs off (summary)", neg_off, neg_on, h3_status),
        ["H3b", "Selectivity: pos survival on vs off (summary)", "off", "on",
         _pw(pos_off, pos_on), pos_status],
        ["H4", "Interaction protocol x power (neg survival, OLS)", "interaction", "term",
         f"t={t_int:.2f}, p={'< 0.001' if p_int < 0.001 else f'{p_int:.3f}'}", h4_status],
        _row2("H5", "Role framing: hi1 vs hi0 (summary, chain3, power off)", hi0, hi1, h5_status),
    ]
    _write_table("Hsummary", ["Hyp", "Test", "Cond. A", "Cond. B", "Welch test", "Status"], summ_rows,
                 caption="Table 6. Hypothesis test summary (primary model)")

    # Table baselines: non-LLM channels vs LLM summary hop 1
    bl_rows = []
    order = ["identity", "extractive", "truncation", "random_drop"]
    for b in order:
        v = [r["scores"]["claim_survival"] for r in bl if r["baseline"] == b and r["scores"]["claim_survival"] is not None]
        m, s, n = _mean_sd_n(v)
        bl_rows.append([b, m, s, n])
    hm, hs, hn = _mean_sd_n(hop1)
    bl_rows.append(["LLM summary (hop 1)", hm, hs, hn])
    _write_table("baselines", ["Channel", "Claim surv. (M)", "SD", "n"], bl_rows,
                 caption="Table 5. Claim survival: non-LLM channels vs LLM summarization")

    # Table positioning (related-work contrast, static content per 2.3)
    pos_rows = [
        ["OrgAgent [12]", "Org structures x task performance", "LLM org design for output quality", "no", "—", "—"],
        ["Self-organizing agents [15]", "Topology x task performance", "Emergent structures beat fixed roles", "no", "—", "—"],
        ["Telephone game [10]", "Content change along linear chains", "No structure / roles / incentives", "no", "linear chain", "survival"],
        ["Sycophancy [17,18]", "Agreement bias in single agents", "No organizational transmission", "single-hop", "—", "—"],
        ["Sycophancy x authority [11]", "Mechanistic single-agent sycophancy", "No multi-hop message chains", "single-agent", "—", "—"],
        ["Sycophancy propagation [13]", "Peer-debate agreement contagion", "Peer topology, no hierarchy/incentives", "no", "peer", "—"],
        ["MCP fidelity [14]", "Tool-call protocol fidelity", "Protocol, not org structure/content", "no", "—", "—"],
        ["Team coop. [16]", "Embodied agents in teams", "Task cooperation, not message content", "no", "—", "—"],
        ["**OrgFidelity (this paper)**", "Structure x incentives -> content fidelity", "Ground-truth message content as DV", "yes", "hierarchy + load", "neg./pos. signals"],
    ]
    _write_table("positioning", ["Study", "Focus", "Gap addressed", "Content DV", "Topology", "Incentives"], pos_rows,
                 caption="Table 1. Positioning: organizational information fidelity vs prior LLM-agent organization research")

    # Appendix tables A1-A5
    if os.path.exists(ja_path):
        ja = json.load(open(ja_path))
        tr = ja["test_retest_t0_vs_t07"]
        cm = ja["cross_model_flash_vs_pro"]
        _write_table("A1", ["Audit", "Agreement", "Cohen's kappa"],
                     [["Test-retest (flash, t0 vs t0.7)", f"{tr['agreement']:.3f}", f"{tr['kappa']:.3f}"],
                      ["Cross-model (flash vs pro judge)", f"{cm['agreement']:.3f}", f"{cm['kappa']:.3f}"]],
                     caption=f"Table A1. LLM-as-judge audit ({ja.get('n_messages', '?')} messages, {ja.get('n_claims', '?')} claims)")
    a2_rows = []
    for tp in TOPO_ORDER:
        rw = [tp]
        for metric in ("number_precision", "date_precision", "entity_recall"):
            v = [term(r)[metric] for r in runs
                 if r["model"] == PRIMARY and r["protocol"] == "summary"
                 and r["topology"] == tp and term(r).get(metric) is not None]
            m, s, n = _mean_sd_n(v)
            rw += [m, s]
        a2_rows.append(rw)
    _write_table("A2", ["Topology", "Number (M)", "SD", "Date (M)", "SD", "Entity (M)", "SD"], a2_rows,
                 caption="Table A2. Deterministic metric precision by topology under summarization (primary model)")
    a3_rows = []
    for tp in TOPO_ORDER:
        fm, fs, fn = _mean_sd_n(vals(runs, cond(topo=tp, proto="summary", model=PRIMARY), "claim_survival"))
        pm, ps, pn = _mean_sd_n(vals(runs, cond(topo=tp, proto="summary", model=SECONDARY), "claim_survival"))
        a3_rows.append([tp, fm, fs, fn, pm, ps, pn])
    _write_table("A3", ["Topology", "Flash (M)", "SD", "n", "Pro (M)", "SD", "n"], a3_rows,
                 caption="Table A3. Model robustness: deepseek-flash vs deepseek-pro terminal claim survival (summary)")
    q_rows = []
    for tp in ("chain3", "chain4"):
        for proto in ("faithful", "summary"):
            q = [r for r in runs if r["model"] == "qwen-27b" and r["topology"] == tp
                 and r["protocol"] == proto and term(r).get("claim_survival") is not None]
            if not q:
                continue
            neg_on = mean([term(r)["negative_survival"] for r in q
                           if r["power"] and term(r).get("negative_survival") is not None])
            neg_off = mean([term(r)["negative_survival"] for r in q
                            if not r["power"] and term(r).get("negative_survival") is not None])
            q_rows.append([tp, proto, f"{mean([term(r)['claim_survival'] for r in q]):.3f}",
                           f"{neg_off:.3f}", f"{neg_on:.3f}", len(q)])
    _write_table("A4", ["Topology", "Protocol", "Claim surv. (M)", "Neg. surv. power off", "Neg. surv. power on", "n"], q_rows,
                 caption="Table A4. Exploratory third model (Qwen3.8-27B, free tier, partial coverage)")
    a5_rows = []
    for tp in TOPO_ORDER:
        sdv = []
        byc = defaultdict(list)
        for r in runs:
            if r["model"] == PRIMARY and r["protocol"] == "summary" and r["topology"] == tp:
                byc[(r["source_sid"], bool(r["power"]))].append(term(r)["claim_survival"])
        for k, v in byc.items():
            if len(v) >= 2:
                sdv.append(float(np.std(v)))
        m, s, n = _mean_sd_n(sdv)
        a5_rows.append([tp, m, s, n])
    _write_table("A5", ["Topology", "Within-cell SD (M)", "SD", "cells"], a5_rows,
                 caption="Table A5. Repetition stability: within-cell SD across reps 0/1 (primary, summary)")

    # cross-reference scalars (numbered tables / appendix tables)
    S["T:positioning"] = "1"
    for i in range(1, 6):
        S[f"T:A{i}"] = f"Table A{i}"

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

    # Fig 1 (FIG:retention): retention curves (primary, pooled power) by protocol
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
    plt.savefig(os.path.join(FIGDIR, "retention.png"), dpi=200)
    plt.close()

    # Fig 2 (FIG:neg): negative vs positive survival by power under summary (primary)
    plt.figure(figsize=(6.5, 4.8))
    import numpy as _np
    x = _np.arange(2)
    w = 0.36
    neg_m = [mean(neg_off), mean(neg_on)]
    pos_m = [mean(pos_off), mean(pos_on)]
    b1 = plt.bar(x - w / 2, neg_m, w, label="Negative signals", color="#C44E52")
    b2 = plt.bar(x + w / 2, pos_m, w, label="Positive signals", color="#4C72B0")
    for bars in (b1, b2):
        for b in bars:
            plt.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01,
                     f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8)
    plt.xticks(x, ["Power off\n(accuracy-oriented)", "Power on\n(power-asymmetric)"])
    plt.ylabel("Signal survival (summary protocol)")
    plt.ylim(0, 0.55)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGDIR, "neg.png"), dpi=200)
    plt.close()

    # Fig 3 (FIG:baselines): baselines vs LLM hop-1 (claim survival bars)
    plt.figure(figsize=(7, 4.5))
    names = ["identity", "extractive\n(50%)", "truncation\n(50%)", "random\n(40%)", "LLM summary\nhop 1"]
    ys = [bmean["identity"], bmean["extractive"], bmean["truncation"], bmean["random_drop"], mean(hop1)]
    plt.bar(range(len(ys)), ys, color=["#55A868", "#C44E52", "#8172B3", "#CCB974", "#DD8452"])
    plt.xticks(range(len(ys)), names)
    plt.ylabel("Claim survival")
    plt.ylim(0, 1.1)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGDIR, "baselines.png"), dpi=200)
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
