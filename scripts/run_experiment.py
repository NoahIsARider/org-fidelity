"""Run OrgFidelity transmission experiments.

Stages (factorial subsets, sources seeded deterministic):
  smoke : 2 sources, chain3, faithful, power=off, 1 model  -- pipeline check
  mvp   : 10 sources x {chain3, chain4} x 2 protocols x 2 power x 2 models
          -- signal detection (does org structure distort content?)
  full  : 30 sources x 6 topologies x 2 protocols x 2 power x 2 models
          -- full factorial for the paper (hierarchy=True main analysis;
             hierarchy=False ablation handled separately via --ablation)

Resume-safe: completed run_ids are skipped.  Results are appended to
results/runs.jsonl, one JSON object per path.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from orgfidelity import simulate
from orgfidelity.baselines import BASELINES
from orgfidelity.metrics import score_message
from orgfidelity.provenance import make_manifest, prepare
from orgfidelity.sources import make_sources
from orgfidelity.topologies import TOPOLOGIES


def build_cells(stage: str, source_ids: list[str] | None):
    if stage == "smoke":
        return dict(sources=source_ids or ["s00", "s01"],
                    topologies=["chain3"],
                    protocols=["faithful"],
                    power=[False],
                    hierarchy=[True],
                    models=["deepseek-flash"],
                    temps=[0.2], reps=[0])
    if stage == "mvp":
        return dict(sources=source_ids or [f"s{i:02d}" for i in range(10)],
                    topologies=["chain3", "chain4"],
                    protocols=["faithful", "summary"],
                    power=[False, True],
                    hierarchy=[True],
                    models=["deepseek-flash", "qwen-27b"],
                    temps=[0.2], reps=[0])
    if stage == "full":
        return dict(sources=source_ids or [f"s{i:02d}" for i in range(30)],
                    topologies=list(TOPOLOGIES.keys()),
                    protocols=["faithful", "summary"],
                    power=[False, True],
                    hierarchy=[True],
                    models=["deepseek-flash", "qwen-27b"],
                    temps=[0.2], reps=[0, 1])
    raise ValueError(stage)


def iter_cells(cfg: dict):
    for sid in cfg["sources"]:
        for topo in cfg["topologies"]:
            for proto in cfg["protocols"]:
                for pw in cfg["power"]:
                    for hi in cfg["hierarchy"]:
                        for model in cfg["models"]:
                            for temp in cfg["temps"]:
                                for rep in cfg["reps"]:
                                    yield dict(source_sid=sid, topology=topo,
                                               protocol=proto, power=pw,
                                               hierarchy=hi, model=model,
                                               temperature=temp, rep=rep)


def run_id(cell: dict) -> str:
    return (f"{cell['source_sid']}|{cell['topology']}|{cell['protocol']}|"
            f"pw{int(cell['power'])}|hi{int(cell['hierarchy'])}|{cell['model']}|"
            f"t{cell['temperature']}|r{cell['rep']}")


def existing_ids(path: str) -> set:
    ids = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        ids.add(json.loads(line)["run_id"])
                    except Exception:  # noqa: BLE001
                        pass
    return ids


def score_hops(run: dict, src_map: dict, judge: bool):
    src = src_map[run["source_sid"]]
    for hop in run["hops"]:
        hop["scores"] = score_message(src.text, hop["text"], src, judge=judge)


def run_cell(cell: dict, src_map: dict, judge: bool) -> dict:
    src = src_map[cell["source_sid"]]
    topo = TOPOLOGIES[cell["topology"]]
    run = simulate.simulate_path(
        source=src, topo=topo, protocol=cell["protocol"], power=cell["power"],
        hierarchy=cell["hierarchy"], model_name=cell["model"],
        temperature=cell["temperature"], rep=cell["rep"])
    score_hops(run, src_map, judge)
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="mvp", choices=["smoke", "mvp", "full"])
    ap.add_argument("--sources", nargs="*", default=None,
                    help="explicit source ids, e.g. s00 s01 s02")
    ap.add_argument("--topologies", nargs="*", default=None)
    ap.add_argument("--hierarchy", type=int, default=None,
                    help="override hierarchy condition (0 or 1)")
    ap.add_argument("--power", type=int, default=None,
                    help="override power condition (0 or 1)")
    ap.add_argument("--protocols", nargs="*", default=None)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--reps", type=int, nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-judge", action="store_true", help="skip LLM claim judge")
    ap.add_argument("--baselines", action="store_true",
                    help="also score non-LLM baselines (no transmission)")
    ap.add_argument("--baselines-only", action="store_true",
                    help="score non-LLM baselines and exit (no transmission cells)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "runs.jsonl"))
    ap.add_argument("--baseline-out", help="path for baseline JSONL results")
    args = ap.parse_args()

    sources = make_sources(30)
    src_map = {s.sid: s for s in sources}
    if args.sources is not None:
        if not args.sources:
            ap.error("--sources requires at least one source id")
        unknown = sorted(set(args.sources) - src_map.keys())
        if unknown:
            ap.error("unknown source ids: " + ", ".join(unknown))
        args.sources = list(dict.fromkeys(args.sources))
    baseline_sources = sources if args.sources is None else [src_map[sid] for sid in args.sources]
    simulate.DISTRACTOR_POOL = [s.text for s in sources]

    cfg = build_cells(args.stage, args.sources)
    if args.baselines_only:
        cfg["sources"] = []  # skip transmission entirely
    if args.topologies:
        cfg["topologies"] = args.topologies
    if args.protocols:
        cfg["protocols"] = args.protocols
    if args.models:
        cfg["models"] = args.models
    if args.reps is not None:
        cfg["reps"] = args.reps
    if args.hierarchy is not None:
        cfg["hierarchy"] = [bool(args.hierarchy)]
    if args.power is not None:
        cfg["power"] = [bool(args.power)]
    cells = list(iter_cells(cfg))
    transmission = make_manifest(sources, map(run_id, cells), judge=not args.no_judge, kind="transmission")
    if not args.baselines_only:
        try:
            prepare(Path(args.out), transmission)
        except ValueError as error:
            ap.error(str(error))
    done = existing_ids(args.out) if not args.baselines_only else set()
    todo = [c for c in cells if run_id(c) not in done]
    print(f"[{args.stage}] total={len(cells)} done={len(done)} todo={len(todo)}",
          flush=True)
    if todo:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        n_ok = 0
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(run_cell, c, src_map, judge=not args.no_judge): c for c in todo}
            for i, fut in enumerate(as_completed(futs), 1):
                cell = futs[fut]
                try:
                    run = fut.result()
                    run["experiment_id"] = transmission["experiment_id"]
                    with open(args.out, "a") as f:
                        f.write(json.dumps(run, ensure_ascii=False) + "\n")
                    n_ok += 1
                    if i % 10 == 0 or i == len(todo):
                        el = time.time() - t0
                        print(f"  {i}/{len(todo)} ok={n_ok} err={i - n_ok} "
                              f"elapsed={el:.0f}s est_remaining={el / max(i, 1) * (len(todo) - i):.0f}s",
                              flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"  FAIL {run_id(cell)}: {e!r}", flush=True)

    # Baselines (scored, cheap, no LLM unless judge)
    if args.baselines or args.baselines_only:
        filename = "baselines-local.jsonl" if args.no_judge else "baselines.jsonl"
        bpath = args.baseline_out or os.path.join(ROOT, "results", filename)
        os.makedirs(os.path.dirname(os.path.abspath(bpath)), exist_ok=True)
        baseline = make_manifest(
            baseline_sources, (f"{source.sid}|{name}" for source in baseline_sources for name in BASELINES),
            judge=not args.no_judge, kind="baseline",
        )
        try:
            prepare(Path(bpath), baseline)
        except ValueError as error:
            ap.error(str(error))
        bdone = existing_ids(bpath)
        with open(bpath, "a") as f:
            for s in baseline_sources:
                for bname, fn in BASELINES.items():
                    bid = f"{s.sid}|{bname}"
                    if bid in bdone:
                        continue
                    text = fn(s.text)
                    sc = score_message(s.text, text, s, judge=not args.no_judge)
                    rec = dict(run_id=bid, source_sid=s.sid, baseline=bname,
                               text=text, scores=sc, experiment_id=baseline["experiment_id"])
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"baseline results -> {bpath}")
        if args.baselines_only:
            return
    print(f"done. results -> {args.out}")


if __name__ == "__main__":
    main()
