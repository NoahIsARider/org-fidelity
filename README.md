# OrgFidelity: Organizational Topology and Information Fidelity in LLM Organizations

> **Does organizational design distort the information that flows through it?**
> We turn this classic question of organizational theory (Galbraith's information-processing view; Tourish's critical-upward-communication) into a controlled computational science using LLM agents as information processors.

LLM agents are increasingly embedded in organizational structures — reporting chains, management layers, escalation policies. When a message travels upward through a hierarchy of AI agents (worker → manager → executive), what survives? This project measures, systematically and quantitatively, how organizational topology affects **information content fidelity**:

- **Topology** (depth, span of control, network structure) as the independent variable — not task accuracy, but the *information itself*
- A **multidimensional fidelity suite**: numeric precision, date preservation, entity recall, claim-level adjudication (LLM-as-judge), and **negative-signal survival** (does bad news survive the chain?)
- **Power asymmetry** manipulation: managers who know their boss dislikes bad news (sycophancy trigger) vs. accuracy-oriented bosses
- **Protocols**: faithful reproduction vs. summarization
- Baselines: identity (ceiling), extractive summarization, truncation, random deletion
- Ablations: hierarchy labels on/off, protocol, power, model, temperature

## Hypotheses (management-theory derived)

- **H1**: Fact fidelity monotonically decreases with reporting depth; loss concentrates in early hops ("first-hop loss").
- **H2**: Span-of-control load at intermediate managers degrades the fidelity of reports passing through them.
- **H3**: Under power asymmetry (boss dislikes bad news), negative-signal survival drops below positive-signal survival — critical upward communication is suppressed *structurally*.
- **H4**: Summarization protocols amplify the power asymmetry effect.
- **H5**: Flat/network structures preserve facts better than deep hierarchies but lose the distillation that summarization provides.

## Repository layout

```
orgfidelity/          # core package
  sources.py          # structured fact-package report generator (seeded, deterministic)
  topologies.py       # flat / chain / tree / network reporting paths
  agents.py           # role prompts, power manipulation, protocols, LLM calls
  simulate.py         # path-level transmission
  metrics.py          # fidelity suite (numbers/dates/entities/claims/negatives)
  baselines.py        # non-LLM information-loss baselines
  analyze.py          # retention series, aggregation, CI
scripts/
  run_experiment.py   # smoke / mvp / full factorial runner (resume-safe)
  analyze_results.py  # tables + hypothesis tests + figures
paper/
  paper.md            # full manuscript (in-text numbered citations)
```

## Run offline baselines

```bash
python3 scripts/run_experiment.py --baselines-only --no-judge
```

This scores identity, truncation, random deletion and extractive compression
on 30 seeded reports without model credentials. The default output is
`results/baselines-local.jsonl`. Numeric, date and entity scores are populated;
judge-dependent scores are null. Pass `--baseline-out PATH` to choose another
output file or `--sources s00 s01` to score only those reports. Repeating the command skips completed baseline records.

## Reproduce

```bash
# smoke test (pipeline check, 2 sources)
python3 scripts/run_experiment.py --stage smoke

# MVP: chain topologies x protocols x power x 2 models (160 paths)
python3 scripts/run_experiment.py --stage mvp

# Full factorial (30 sources x 6 topologies x ...; ~1400 paths)
python3 scripts/run_experiment.py --stage full --workers 8

# Baselines (non-LLM compression/noise channels, LLM-judge scored)
python3 scripts/run_experiment.py --baselines

# Ablation: remove hierarchy labels (neutral relay chain)
python3 scripts/run_experiment.py --stage mvp --hierarchy 0 --power 0 --topologies chain3

# Analysis
python3 scripts/analyze_results.py
```

API keys are read from `~/.openclaw/workspace/.secrets/*.env` (never committed). No human subjects, no IRB.

## Status

- [x] pipeline (smoke) validated
- [ ] MVP signal run
- [ ] full factorial
- [ ] baselines & ablations
- [ ] manuscript

### Verify experiment provenance offline

New result files have a neighboring `.manifest.json` with expected run IDs,
a corpus fingerprint and implementation fingerprints. Run
`python -m orgfidelity.provenance /path/to/results.jsonl` to report missing,
duplicate, malformed and foreign records. Resume uses the exact same
manifest. For pre-manifest results, use a fresh output path.
