"""Manifest and offline verification for the experiment JSONL files."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path


def fingerprint(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def make_manifest(sources, ids, *, judge, kind):
    package = Path(__file__).parent
    manifest = {
        "schema_version": 1,
        "kind": kind,
        "judge_enabled": judge,
        "corpus_sha256": fingerprint([asdict(source) for source in sources]),
        "implementation": {
            name: hashlib.sha256((package / name).read_bytes()).hexdigest()
            for name in ("metrics.py", "simulate.py", "agents.py", "config.py", "baselines.py", "topologies.py")
        },
        "expected_ids": sorted(set(ids)),
    }
    return {**manifest, "experiment_id": fingerprint(manifest)}


def verify(path, manifest):
    counts = Counter()
    foreign, malformed = [], []
    if path.exists():
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            try:
                record = json.loads(line)
                identifier = record["run_id"]
                if not isinstance(identifier, str):
                    raise ValueError("run_id must be text")
            except (ValueError, TypeError, KeyError):
                malformed.append(number)
                continue
            if record.get("experiment_id") != manifest["experiment_id"]:
                foreign.append({"line": number, "run_id": identifier})
            else:
                counts[identifier] += 1
    expected = set(manifest["expected_ids"])
    return {
        "missing": sorted(expected - counts.keys()),
        "unexpected": sorted(counts.keys() - expected),
        "duplicates": sorted(key for key, count in counts.items() if count > 1),
        "foreign": foreign,
        "malformed_lines": malformed,
    }


def prepare(path, manifest):
    manifest_path = path.with_suffix(path.suffix + ".manifest.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        if json.loads(manifest_path.read_bytes()) != manifest:
            raise ValueError(f"{path} belongs to another experiment")
        report = verify(path, manifest)
        if any(value for key, value in report.items() if key != "missing"):
            raise ValueError(f"check {path} before resuming: {report}")
    else:
        if path.exists() and path.stat().st_size:
            raise ValueError(f"{path} has legacy results without provenance; choose a fresh output")
        with manifest_path.open("x", encoding="utf-8") as file:
            json.dump(manifest, file, ensure_ascii=False, indent=2)
            file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    path = args.results
    try:
        manifest = json.loads(path.with_suffix(path.suffix + ".manifest.json").read_bytes())
        report = verify(path, manifest)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"unable to verify: {error}\n")
    print(json.dumps(report, indent=2))
    return int(any(report.values()))


if __name__ == "__main__":
    raise SystemExit(main())
