"""Organizational topologies as ordered reporting paths with span-of-control load.

An organization is a directed graph G=(V,E); each simulation traces one target
report from a source node to a decision node along a reporting path.  The path
is defined by a sequence of levels; each level has a role and a *load* (number
of sibling/distractor reports a node must also process at that hop), which
operationalizes span of control: a manager with fan-out f must digest f
incoming reports and therefore transmits the target report under load.

Topology families:
- flat:        depth 1 (worker -> executive), no intermediate relays
- chain:       depth 3-4, load 0 at every hop (pure serial reproduction)
- tree:        depth >= 2 with load>0 at intermediate (manager) levels
- network:     same path but intermediate nodes carry high load (>=3)
"""
from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Level:
    role: str            # worker | manager | senior-manager | executive | relay
    load: int = 0        # number of distractor reports to process alongside target


@dataclass(frozen=True)
class Topology:
    name: str
    levels: tuple
    family: str = "chain"
    depth: int = 0

    def __post_init__(self):
        object.__setattr__(self, "depth", len(self.levels))


TOPOLOGIES: dict[str, Topology] = {
    # depth-1 direct reporting (ceiling-ish structural baseline)
    "flat": Topology("flat", (Level("worker"), Level("executive")), family="flat"),
    # pure serial reproduction chains (telephone-game comparable)
    "chain3": Topology("chain3", (Level("worker"), Level("manager"), Level("executive")), family="chain"),
    "chain4": Topology("chain4", (Level("worker"), Level("manager"), Level("senior-manager"), Level("executive")), family="chain"),
    # hierarchical trees: depth 2 with a manager under load (span of control = 3)
    "tree-d2-f3": Topology("tree-d2-f3", (Level("worker"), Level("manager", load=2), Level("executive")), family="tree"),
    # deeper tree: two loaded managerial layers (span of control = 3 at each)
    "tree-d3-f3": Topology("tree-d3-f3", (Level("worker"), Level("manager", load=2), Level("senior-manager", load=2), Level("executive")), family="tree"),
    # network-ish: wide aggregation at the executive's direct subordinates
    "net-d2-f5": Topology("net-d2-f5", (Level("worker"), Level("manager", load=4), Level("executive")), family="network"),
}


def make_distractors(level: Level, src_domain: str, rng: random.Random, pool) -> list[str]:
    """Generate ``load`` distractor report texts (other business, not the target)."""
    n = level.load
    if n == 0:
        return []
    # pick reports from other domains / sources so distractors are plausible noise
    cands = [p for p in pool if p.sid != src_domain]
    rng.shuffle(cands)
    chosen = cands[:n]
    while len(chosen) < n:
        chosen.append(cands[0])
    return [p.text for p in chosen]
