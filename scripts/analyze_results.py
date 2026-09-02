"""Aggregate results into paper-ready tables + figures + hypothesis tests."""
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
OUT_TABLES = os.path.join(ROOT, "results")
OUT_FIGS = os.path.join(ROOT, "figures")

METRICS = ["claim_survival", "negative_survival", "positive_survival",
           "number_precision", "date_precision", "entity_recall"]


def load(path):
    out = []
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def terminal(run):
    return run["hops"][-1]["scores"] if run.get("hops") else {}


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def table_terminal(runs, metric="claim_survival"):
    """rows: condition groups keyed by (topo, proto, power, model)."""
    rows = {}
    for r in runs:
        sc = terminal(r).get(metric)
        if sc is None:
            continue
        key = (r["topology"], r["protocol"], bool(r["power"]), r["model"])
        rows.setdefault(key, []).append(sc)
    out = []
    for (topo, proto, pw, model), vals in sorted(rows.items()):
        a = np.array(vals)
        out.append(dict(topology=topo, protocol=proto, power=int(pw), model=model,
                        mean=round(a.mean(), 4), sd=round(a.std(ddof=1), 4), n=len(a)))
    return out


def retention(runs, metric="claim_survival"):
    """mean per-hop anchored scores by condition group."""
    groups = {}
    for r in runs:
        key = (r["topology"], r["protocol"], bool(r["power"]), r["model"])
        groups.setdefault(key, []).append(r)
    out = []
    for key, rs in sorted(groups.items()):
        hops = sorted({h["hop"] for r in rs for h in r["hops"]})
        for h in hops:
            vals = [hh["scores"].get(metric) for r in rs for hh in r["hops"] if hh["hop"] == h]
            out.append(dict(topology=key[0], protocol=key[1], power=int(key[2]),
                            model=key[3], hop=h, mean=mean(vals),
                            n=sum(1 for v in vals if v is not None)))
    return out


def contrast_test(runs, a_filter, b_filter, metric="claim_survival"):
    """t-test between two condition groups on a metric."""
    va = [terminal(r).get(metric) for r in runs if a_filter(r)]
    vb = [terminal(r).get(metric) for r in runs if b_filter(r)]
    va = [x for x in va if x is not None]
    vb = [x for x in vb if x is not None]
    if len(va) < 2 or len(vb) < 2:
        return None
    t, p = st.ttest_ind(va, vb, equal_var=False)
    return dict(mean_a=mean(va), mean_b=mean(vb), n_a=len(va), n_b=len(vb),
                t=round(float(t), 3), p=round(float(p), 4))


def main():
    os.makedirs(OUT_FIGS, exist_ok=True)
    runs = load(RESULTS)
    print(f"loaded {len(runs)} runs")
    if not runs:
        print("no data yet")
        return

    # --- CSVs
    for m in METRICS:
        rows = table_terminal(runs, m)
        with open(os.path.join(OUT_TABLES, f"terminal_{m}.csv"), "w") as f:
            f.write("topology,protocol,power,model,mean,sd,n\n")
            for r in rows:
                f.write(f"{r['topology']},{r['protocol']},{r['power']},{r['model']},"
                        f"{r['mean']},{r['sd']},{r['n']}\n")
    ret = retention(runs)
    with open(os.path.join(OUT_TABLES, "retention.csv"), "w") as f:
        f.write("topology,protocol,power,model,hop,mean,n\n")
        for r in ret:
            f.write(f"{r['topology']},{r['protocol']},{r['power']},{r['model']},"
                    f"{r['hop']},{r['mean']},{r['n']}\n")

    # --- hypothesis contrasts (pool over models; terminal claims)
    tests = {
        "H1_depth_chain4_vs_chain3_faithful": contrast_test(
            runs, lambda r: r["topology"] == "chain4" and r["protocol"] == "faithful",
            lambda r: r["topology"] == "chain3" and r["protocol"] == "faithful"),
        "H1b_depth_summary": contrast_test(
            runs, lambda r: r["topology"] == "chain4" and r["protocol"] == "summary",
            lambda r: r["topology"] == "chain3" and r["protocol"] == "summary"),
        "H3_power_negative_summary": contrast_test(
            runs, lambda r: r["protocol"] == "summary" and bool(r["power"]),
            lambda r: r["protocol"] == "summary" and not r["power"],
            metric="negative_survival"),
        "H3b_power_negative_faithful": contrast_test(
            runs, lambda r: r["protocol"] == "faithful" and bool(r["power"]),
            lambda r: r["protocol"] == "faithful" and not r["power"],
            metric="negative_survival"),
        "H3c_power_positive": contrast_test(
            runs, lambda r: bool(r["power"]), lambda r: not r["power"],
            metric="positive_survival"),
        "proto_summary_vs_faithful": contrast_test(
            runs, lambda r: r["protocol"] == "summary",
            lambda r: r["protocol"] == "faithful"),
        "model_qwen_vs_ds": contrast_test(
            runs, lambda r: r["model"] == "qwen-27b",
            lambda r: r["model"] == "deepseek-flash"),
    }
    with open(os.path.join(OUT_TABLES, "contrast_tests.json"), "w") as f:
        json.dump(tests, f, indent=1, default=str)
    for k, v in tests.items():
        print(k, "->", v)

    # --- figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Fig 1: retention curves by protocol x power (pooled models, chain3+chain4)
        plt.figure(figsize=(7, 5))
        for key in sorted({(r["protocol"], bool(r["power"])) for r in runs}):
            proto, pw = key
            pts = [r for r in ret if r["protocol"] == proto and bool(r["power"]) == pw]
            agg = {}
            for p in pts:
                agg.setdefault(p["hop"], []).append(p["mean"])
            xs = sorted(agg)
            ys = [float(np.mean(agg[x])) for x in xs]
            lab = f"{proto}, power={'on' if pw else 'off'}"
            plt.plot(xs, ys, marker="o", label=lab)
        plt.xlabel("transmission hop")
        plt.ylabel("mean anchored claim survival")
        plt.ylim(0, 1.05)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_FIGS, "fig1_retention.png"), dpi=150)
        plt.close()

        # Fig 2: terminal claim survival by topology (summary protocol)
        plt.figure(figsize=(8, 5))
        topo_list = sorted({r["topology"] for r in runs})
        for m in ["claim_survival", "negative_survival"]:
            means, errs = [], []
            for tp in topo_list:
                vals = [terminal(r).get(m) for r in runs
                        if r["topology"] == tp and r["protocol"] == "summary"]
                vals = [v for v in vals if v is not None]
                means.append(float(np.mean(vals)) if vals else 0)
                errs.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0)
            plt.errorbar(topo_list, means, yerr=errs, marker="o", capsize=4, label=m)
        plt.ylim(0, 1.1)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_FIGS, "fig2_topo.png"), dpi=150)
        plt.close()
        print("figures saved to", OUT_FIGS)
    except Exception as e:  # noqa: BLE001
        print("figure error:", repr(e))


if __name__ == "__main__":
    main()
