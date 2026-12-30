"""Protocol specification, finite observation bounds, and tree invariants for ThetaBench 1.1."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterator, TypedDict

import numpy as np

from ..spec import require

HERE: Path = Path(__file__).resolve().parent
PUBLIC: Path = HERE / "data"
PROTOCOL: str = "ThetaBench/Diagnose-1.1"

ACTS: tuple[str, ...] = (
    "keep",
    "undo",
    "inspect",
    "lower_lr",
    "reset_optimizer",
    "clip",
    "restore",
    "stop",
)
CHANGES: tuple[int, ...] = (1, 3, 4, 5, 6)
TOOLS: tuple[int, ...] = (0, 1, 3, 4, 5, 6, 7)
EVENTS: tuple[str, ...] = ("ok", "poison", "surge_lr", "surge_grad", "silent", "moment")
PERSISTENT: frozenset[str] = frozenset({"surge_lr", "surge_grad"})
INVISIBLE_FREE: frozenset[str] = frozenset({"silent", "moment"})
INVISIBLE_WEIGHT: frozenset[str] = frozenset({"moment"})
ARCHS: tuple[str, ...] = ("mlp", "cnn", "resnet", "transformer")
OPTS: tuple[str, ...] = ("adam", "adamw")

STAGES: int = 6
ORDINARY: int = 48
RISK: int = 16
BLOCK: int = ORDINARY + RISK
TAIL: int = 32
STEPS: int = 2560
PREFIX: int = STEPS - STAGES * BLOCK - TAIL
VALID_N: int = 4167
TEST_N: int = 10000

# 40-dim float32 observation vector:
#   0..4  : stage (0..5), progress (0..1), queries_left (0..6), changes_left (0..2), paid (0/1)
#   5..10 : 6 canonical sorted-float64 probe readings
#  11..16 : 6 probe deltas across the 16-step risk block
#  17..20 : base_lr, clip_enabled (0/1), grad_median_log1p, grad_max_log1p
#  21..24 : PAID permutation-aligned weight telemetry (body_cos, head_cos, body_rel_l2, head_rel_l2)
#  25..28 : PAID permutation-aligned optimizer-moment telemetry
#           (moment_cos, moment_ratio_log1p, second_drop_log1p, step_pressure_log1p)
#  29..32 : architecture one-hot (mlp, cnn, resnet, transformer)
#  33     : dataset == 100 flag
#  34..35 : optimizer one-hot (adam, adamw)
#  36..39 : last_action+1, last_change_stage+1, refused_queries, changes_used
DIM: int = 40
FREE_SIGNAL_LEN: int = 16
PAID_WEIGHT_LEN: int = 4
PAID_MOMENT_LEN: int = 4
NODE_SIGNAL_LEN: int = FREE_SIGNAL_LEN + PAID_WEIGHT_LEN + PAID_MOMENT_LEN  # 24

OBS_LOW: np.ndarray = np.array(
    [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        -20.0,
        -1.0,
        -5.0,
        -1.0,
        -1.0,
        -1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        -1.01,
        -1.01,
        0.0,
        0.0,
        -1.01,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ],
    dtype=np.float32,
)

OBS_HIGH: np.ndarray = np.array(
    [
        5.0,
        1.0,
        6.0,
        2.0,
        1.0,
        25.0,
        1.0,
        5.0,
        1.0,
        1.0,
        1.0,
        25.0,
        1.0,
        5.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        25.0,
        25.0,
        1.01,
        1.01,
        100.0,
        100.0,
        1.01,
        25.0,
        25.0,
        25.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        8.0,
        6.0,
        16.0,
        2.0,
    ],
    dtype=np.float32,
)


class CaseSpec(TypedDict):
    seed: int
    events: list[str]
    arch: str
    dataset: int
    optimizer: str
    steps: int


def case(
    seed: int,
    events: list[str] | tuple[str, ...],
    arch: str = "mlp",
    dataset: int = 10,
    optimizer: str = "adam",
    steps: int = STEPS,
) -> CaseSpec:
    require(
        type(seed) is int
        and 0 <= seed < 2**31
        and dataset in (10, 100)
        and arch in ARCHS
        and optimizer in OPTS
        and steps in (1280, 2560, 5120)
        and len(events) == STAGES
        and all(e in EVENTS for e in events),
        "Invalid v11 episode specification",
    )
    return {
        "seed": seed,
        "events": list(events),
        "arch": arch,
        "dataset": dataset,
        "optimizer": optimizer,
        "steps": steps,
    }


def done(path: tuple[int, ...] | list[int]) -> bool:
    return (
        len(path) == STAGES
        or sum(a in CHANGES for a in path) == 2
        or (bool(path) and path[-1] == 7)
    )


def histories(path: tuple[int, ...] = ()) -> Iterator[tuple[int, ...]]:
    yield path
    if not done(path):
        for a in TOOLS:
            yield from histories((*path, a))


def key(path: tuple[int, ...] | list[int]) -> str:
    return "s" + "".join(map(str, path))


def compose_observation(
    c: CaseSpec,
    t: int,
    signal: list[float],
    queries_left: int,
    changes_left: int,
    paid: bool,
    path: tuple[int, ...],
    changed_stages: tuple[int, ...],
    refused: int,
) -> np.ndarray:
    require(len(signal) >= FREE_SIGNAL_LEN, "Short node signal")
    paid_slice = signal[FREE_SIGNAL_LEN:NODE_SIGNAL_LEN] if paid else [0.0] * 8
    require(len(paid_slice) == 8, "Missing paid telemetry")
    vec = np.asarray(
        [
            float(t),
            float((c["steps"] - TAIL - BLOCK * (STAGES - 1 - t)) / c["steps"]),
            float(queries_left),
            float(changes_left),
            float(int(paid)),
            *signal[:FREE_SIGNAL_LEN],
            *paid_slice,
            *(float(c["arch"] == name) for name in ARCHS),
            float(c["dataset"] == 100),
            *(float(c["optimizer"] == name) for name in OPTS),
            float(1 + path[-1] if path else 0),
            float(1 + changed_stages[-1] if changed_stages else 0),
            float(refused),
            float(len(changed_stages)),
        ],
        dtype=np.float32,
    )
    require(vec.shape == (DIM,) and bool(np.isfinite(vec).all()), "Non-finite observation")
    return np.clip(vec, OBS_LOW, OBS_HIGH)


def validate(record: dict[str, Any]) -> dict[str, Any]:
    c = record["case"]
    require(case(**c) == c, "Malformed case in tree")
    nodes: dict[str, list[float]] = record["nodes"]
    ends: dict[str, dict[str, int]] = record["ends"]
    require(len(nodes) == 81 and len(ends) == 487, "Incomplete eight-action tree")
    for p in histories():
        k = key(p)
        if done(p):
            r = ends[k]
            executed = c["steps"] - TAIL - BLOCK * (STAGES - len(p)) if p[-1] == 7 else c["steps"]
            retained = executed - RISK * p.count(1) - BLOCK * p.count(6)
            require(
                type(r["correct"]) is int
                and 0 <= r["correct"] <= VALID_N
                and r["updates"] == executed
                and r["retained"] == retained,
                "Invalid terminal accounting",
            )
        else:
            s = nodes[k]
            require(
                len(s) == NODE_SIGNAL_LEN
                and all(math.isfinite(v) for v in s)
                and s[13] in (0, 1)
                and min(s[14:16]) >= 0.0
                and max(abs(s[16]), abs(s[17]), abs(s[20])) <= 1.0001
                and min(s[18:20]) >= 0.0
                and min(s[21:24]) >= 0.0,
                "Invalid node telemetry",
            )
    return record
