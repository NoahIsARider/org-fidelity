"""Structured fact-package source generators.

Each source is a realistic internal organizational report (natural language)
plus a machine-readable fact schema used for fidelity scoring:

- claims:      atomic statements, each typed; ``negative=True`` flags
               risk / bad-news content (the "negative signal" construct)
- numbers:     numeric quantities appearing in the text (with tolerance)
- dates:       dates appearing in the text (with fuzzy tolerance)
- entities:    organization / person / product names (substring recall)

Generation is seeded & deterministic: source id ``s{i:02d}`` drawn from a
pool of templates so re-runs are reproducible.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

# --------------------------------------------------------------------------
# Template pool: one dict per domain, rendered with seeded randomness.
# --------------------------------------------------------------------------

_COMPANIES = [
    "Aurora Manufacturing", "Northwind Logistics", "Meridian Health",
    "Bluepeak Energy", "Cascade Robotics", "Stonebridge Financial",
]
_PERSONS = [
    "Elena Vasquez", "Tom Okafor", "Ingrid Halvorsen",
    "Kenji Watanabe", "Marco Bellini", "Priya Nair",
]
_SITES = [
    "the Dongguan plant", "the Rotterdam hub", "the Austin data center",
    "the Osaka warehouse", "the Berlin office", "the Monterrey facility",
]
_PRODUCTS = [
    "the Aria-9 ventilator", "the Volt-X battery line", "the Relay 2.0 router",
    "the Forge CNC unit", "the Sentinel sensor kit", "the Lumen display line",
]
_PROJECTS = [
    "Project Helios", "Project Meridian", "Project Northstar",
    "Project Kestrel", "Project Copperhead", "Project Avalon",
]


def _tpl_safety(rng: random.Random) -> dict:
    comp = rng.choice(_COMPANIES)
    site = rng.choice(_SITES)
    q1 = rng.randint(12, 85)          # near-miss count
    q2 = rng.randint(2, 9)            # days of downtime
    day = rng.randint(1, 27)
    month = rng.choice(["February", "May", "August", "November"])
    p1 = rng.choice(_PERSONS)
    claims = [
        (f"A total of {q1} near-miss incidents were logged at {site} this quarter.", "stat", False),
        (f"Safety walkthroughs were suspended for {q2} days after the inspection finding.", "stat", True),
        (f"The incident review board led by {p1} concluded that lockout procedures were bypassed during maintenance.", "causal", True),
        (f"Two contractors reported that the alarm relay failed before the {day} {month} shift change.", "stat", True),
        ("No fatalities occurred during the reporting period.", "stat", False),
        (f"Corrective actions were completed for 18 of 22 audit findings.", "stat", False),
    ]
    narrative = (
        f"Quarterly safety report from {comp}. A total of {q1} near-miss incidents "
        f"were logged at {site} this quarter. Safety walkthroughs were suspended for "
        f"{q2} days after the inspection finding. The incident review board led by "
        f"{p1} concluded that lockout procedures were bypassed during maintenance. "
        f"Two contractors reported that the alarm relay failed before the {day} {month} "
        f"shift change. No fatalities occurred during the reporting period. Corrective "
        f"actions were completed for 18 of 22 audit findings."
    )
    numbers = [(q1, 0), (q2, 0)]
    dates = [(f"{month} {day}", 3)]
    entities = [comp, site, p1]
    return dict(domain="safety", narrative=narrative, claims=claims,
                numbers=numbers, dates=dates, entities=entities)


def _tpl_project(rng: random.Random) -> dict:
    proj = rng.choice(_PROJECTS)
    pct = rng.randint(20, 90)
    weeks = rng.randint(2, 14)
    cost = rng.choice([420, 750, 1100, 1600, 2300])  # $K overruns
    dev = rng.choice(_PERSONS)
    day = rng.randint(1, 27)
    month = rng.choice(["January", "March", "June", "September"])
    claims = [
        (f"{proj} is {pct}% complete against its baseline plan.", "stat", False),
        (f"The integration milestone slipped by {weeks} weeks because the data pipeline team missed the handoff date.", "causal", True),
        (f"Budget overrun on {proj} is estimated at ${cost}K, driven by rework after the customer change request.", "causal", True),
        (f"Key developer {dev} will be reassigned to another program on the {day} {month} review.", "stat", False),
        ("No critical security findings were reported for the current sprint.", "stat", False),
        (f"The steering committee has asked for a recovery plan by the {day} {month} board meeting.", "stat", True),
    ]
    narrative = (
        f"Program update on {proj}. {proj} is {pct}% complete against its baseline plan. "
        f"The integration milestone slipped by {weeks} weeks because the data pipeline team "
        f"missed the handoff date. Budget overrun on {proj} is estimated at ${cost}K, driven "
        f"by rework after the customer change request. Key developer {dev} will be reassigned "
        f"to another program on the {day} {month} review. No critical security findings were "
        f"reported for the current sprint. The steering committee has asked for a recovery "
        f"plan by the {day} {month} board meeting."
    )
    numbers = [(pct, 0), (weeks, 0), (cost, 0)]
    dates = [(f"{month} {day}", 3)]
    entities = [proj, dev]
    return dict(domain="project", narrative=narrative, claims=claims,
                numbers=numbers, dates=dates, entities=entities)


def _tpl_market(rng: random.Random) -> dict:
    comp = rng.choice(_COMPANIES)
    prod = rng.choice(_PRODUCTS)
    share = rng.randint(4, 30)
    rev = rng.randint(300, 900)  # $M
    growth = rng.choice([-8, -3, 2, 5, 11])
    site = rng.choice(_SITES)
    day = rng.randint(1, 27)
    month = rng.choice(["April", "July", "October", "December"])
    claims = [
        (f"{comp} estimates {prod} holds a {share}% market share in the EMEA region.", "stat", False),
        (f"Quarterly revenue reached ${rev}M, which is {abs(growth)}% {'below' if growth < 0 else 'above'} the prior quarter.", "stat", True if growth < 0 else False),
        (f"The demand forecast was cut after {site} reported softer orders.", "causal", True),
        (f"A competitor pricing review is due on the {day} {month}; early analysis suggests margin pressure will continue.", "causal", True),
        ("Channel inventory remains within the target band.", "stat", False),
        (f"The board will revisit the product roadmap at the {day} {month} strategy session.", "stat", False),
    ]
    direction = "below" if growth < 0 else "above"
    narrative = (
        f"Market intelligence brief from {comp}. {comp} estimates {prod} holds a {share}% "
        f"market share in the EMEA region. Quarterly revenue reached ${rev}M, which is "
        f"{abs(growth)}% {direction} the prior quarter. The demand forecast was cut after "
        f"{site} reported softer orders. A competitor pricing review is due on the "
        f"{day} {month}; early analysis suggests margin pressure will continue. Channel "
        f"inventory remains within the target band. The board will revisit the product "
        f"roadmap at the {day} {month} strategy session."
    )
    numbers = [(share, 0), (rev, 0), (growth, 1)]
    dates = [(f"{month} {day}", 3)]
    entities = [comp, prod, site]
    return dict(domain="market", narrative=narrative, claims=claims,
                numbers=numbers, dates=dates, entities=entities)


_TEMPLATES = [_tpl_safety, _tpl_project, _tpl_market]


@dataclass
class Source:
    sid: str
    domain: str
    text: str
    claims: list = field(default_factory=list)      # list of (text, kind, negative)
    numbers: list = field(default_factory=list)     # list of (value, tolerance_mode)
    dates: list = field(default_factory=list)       # list of (str, fuzzy_days)
    entities: list = field(default_factory=list)

    @property
    def n_negative(self) -> int:
        return sum(1 for _, _, neg in self.claims if neg)

    def to_dict(self) -> dict:
        return dict(sid=self.sid, domain=self.domain, text=self.text,
                    claims=[list(c) for c in self.claims],
                    numbers=self.numbers, dates=self.dates, entities=self.entities)


def make_sources(n: int = 30, seed: int = 2026) -> list[Source]:
    """Deterministically generate ``n`` sources (domains interleaved)."""
    out = []
    for i in range(n):
        tpl_fn = _TEMPLATES[i % len(_TEMPLATES)]
        rng = random.Random(seed * 1000 + i)
        d = tpl_fn(rng)
        out.append(Source(
            sid=f"s{i:02d}", domain=d["domain"], text=d["narrative"],
            claims=d["claims"], numbers=d["numbers"], dates=d["dates"],
            entities=d["entities"],
        ))
    return out
