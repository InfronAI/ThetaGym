"""Paired eight-action public trees for ThetaBench 1.1 across multi-pathology schedules."""

from __future__ import annotations


import random
from pathlib import Path

from typing import Any

import hashlib
import json
from ..spec import require
from .spec import PUBLIC, CaseSpec, case, validate

SPLITS: dict[str, tuple[int, int]] = {"train": (15000, 10), "dev": (15100, 6)}

PATTERNS: tuple[tuple[str, ...], ...] = (
    ("poison", "silent"),
    ("surge_lr",),
    ("moment", "poison"),
    ("surge_grad",),
    ("silent", "moment"),
    ("surge_lr", "silent"),
    ("surge_grad", "poison"),
    ("moment",),
    ("poison", "surge_lr"),
    ("silent", "surge_grad"),
)


def pair(
    seed: int, pattern: tuple[str, ...], rng: random.Random, optimizer: str = "adam"
) -> list[CaseSpec]:
    events = ["ok"] * 6
    # Place persistent surges in stages 0..4 so downstream persistence affects remaining stages.
    slots = (
        rng.sample(range(5), len(pattern))
        if any(p.startswith("surge_") for p in pattern)
        else rng.sample(range(6), len(pattern))
    )
    for idx, ev in zip(slots, pattern, strict=True):
        events[idx] = ev
    return [
        case(seed, ["ok"] * 6, arch="mlp", optimizer=optimizer),
        case(seed, events, arch="mlp", optimizer=optimizer),
    ]


def tasks(split: str) -> list[CaseSpec]:
    require(split in SPLITS, "Only train and dev splits are publicly accessible")
    start, count = SPLITS[split]
    out: list[CaseSpec] = []
    for j in range(count):
        pat = PATTERNS[j % len(PATTERNS)]
        opt = "adamw" if j % 4 == 1 else "adam"
        out.extend(pair(start + j, pat, random.Random(7919 + start + j), opt))
    return out


def rows(split: str, public: Path = PUBLIC) -> list[dict[str, Any]]:
    expected = json.loads((PUBLIC / "checksums.json").read_bytes())
    out = []
    for i, c in enumerate(tasks(split)):
        name = f"{split}-{i:02d}.json"
        raw = (public / name).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == expected[name], "Changed training tree")
        tree = json.loads(raw)["tree"]
        require(tree["case"] == c, "Unexpected training case")
        out.append(validate(tree))
    return out
