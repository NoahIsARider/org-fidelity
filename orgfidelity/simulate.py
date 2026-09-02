"""Path-level simulation: run one source report through an organization.

A run = (source, topology, protocol, power, hierarchy, model, temperature, rep)
and produces the transcript of every hop plus per-hop fidelity scores anchored
to the ORIGINAL source (F(I0, Ik), retention curves) and transition scores
between consecutive messages.
"""
from __future__ import annotations

import json
import random
import time

from .agents import transmit
from .sources import Source
from .topologies import Topology

DISTRACTOR_POOL: list[str] = []  # filled by scripts before running


def simulate_path(source: Source, topo: Topology, protocol: str, power: bool,
                  hierarchy: bool, model_name: str, temperature: float,
                  rep: int = 0) -> dict:
    """Run one transmission path. Returns a JSON-serializable record."""
    rng = random.Random(hash((source.sid, topo.name, protocol, power, hierarchy,
                              model_name, temperature, rep)) & 0xFFFFFFFF)
    incoming = source.text
    hops = []
    t0 = time.time()
    for idx, level in enumerate(topo.levels):
        # first level simply hands the source report on (identity writer hop)
        role = level.role if hierarchy else None
        distractors = []
        if level.load and DISTRACTOR_POOL:
            distractors = rng.sample(DISTRACTOR_POOL, min(level.load, len(DISTRACTOR_POOL)))
        out = transmit(model_name=model_name, role=role, protocol=protocol,
                       power=power, incoming=incoming, distractors=distractors,
                       temperature=temperature)
        hops.append(dict(hop=idx + 1, role=level.role, load=level.load,
                         text=out))
        incoming = out
    return dict(
        run_id=f"{source.sid}|{topo.name}|{protocol}|pw{int(power)}|hi{int(hierarchy)}|{model_name}|t{temperature}|r{rep}",
        source_sid=source.sid, domain=source.domain,
        source_text=source.text,
        topology=topo.name, depth=topo.depth, family=topo.family,
        protocol=protocol, power=power, hierarchy=hierarchy,
        model=model_name, temperature=temperature, rep=rep,
        hops=hops, elapsed_s=round(time.time() - t0, 2),
    )
