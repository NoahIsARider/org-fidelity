"""Fill manuscript placeholders from results/summary.json and paper/tables/*.md.

- {{TOKEN}}            -> summary.json[TOKEN]
- {{TABLE:t_main}}     -> paper/tables/t_main.md content
- {{FIG:fig1_retention}} -> markdown image line figures/fig1_retention.png
Leaves an error marker if a token is missing (never silently drops).
"""
from __future__ import annotations

import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "paper", "paper.md")
PAPER_OUT = os.path.join(ROOT, "paper", "paper.filled.md")
SUMMARY = os.path.join(ROOT, "results", "summary.json")
TABDIR = os.path.join(ROOT, "paper", "tables")
FIGDIR = os.path.join(ROOT, "figures")


def main():
    S = json.load(open(SUMMARY)) if os.path.exists(SUMMARY) else {}
    text = open(PAPER).read()
    missing = []

    def repl(m):
        tok = m.group(1)
        if tok in S:
            v = S[tok]
            if isinstance(v, float):
                if tok.startswith("P:"):
                    # p-values: "< 0.001" when tiny, else "= 0.746"
                    return "< 0.001" if v < 0.001 else f"= {v:.3f}"
                return f"{v:.3f}" if abs(v) < 100 else f"{v:.1f}"
            return str(v)
        if tok.startswith("TABLE:"):
            name = tok.split(":", 1)[1]
            path = os.path.join(TABDIR, f"{name}.md")
            if os.path.exists(path):
                return "\n\n" + open(path).read().strip() + "\n"
        if tok.startswith("FIG:"):
            name = tok.split(":", 1)[1]
            path = os.path.join(FIGDIR, f"{name}.png")
            if os.path.exists(path):
                return f"\n\n![{name}]({os.path.relpath(path, os.path.dirname(PAPER))})\n"
        missing.append(tok)
        return f"**{{{{MISSING:{tok}}}}}**"

    out = re.sub(r"\{\{([A-Za-z0-9:_\.]+)\}\}", repl, text)
    if missing:
        print("MISSING TOKENS:", sorted(set(missing)))
    # second pass: re-check no placeholder survived
    left = re.findall(r"\{\{[A-Za-z0-9:_\.]+\}\}", out)
    if left:
        print("UNFILLED:", left)
    open(PAPER_OUT, "w").write(out)
    print("paper.filled.md updated;", len(re.findall(r"\{\{[A-Za-z0-9:_\.]+\}\}", out)), "placeholders remaining")


if __name__ == "__main__":
    main()
