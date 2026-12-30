"""Multi-pathology training engine with persistent instabilities and moment telemetry."""

from __future__ import annotations

from copy import deepcopy
import math
from statistics import median
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..live import accuracy, batches, freeze, training, build as build_network
from ..spec import require
from ..live import probe as canonical_probe
from .spec import (
    BLOCK,
    CHANGES,
    ORDINARY,
    PERSISTENT,
    RISK,
    STAGES,
    TAIL,
    TOOLS,
    VALID_N,
    CaseSpec,
    case,
    done,
    key,
    validate,
)
from .telemetry import canonical_order, final_feature_prefix, verified_paid_telemetry

Snapshot = tuple[dict[str, Tensor], dict[str, Any], float, bool, int]


class DiagnoseEngine:
    """Deterministic multi-architecture trainer supporting transient and persistent faults."""

    def __init__(self, c: CaseSpec, device: str = "cpu", verify_permutation: bool = False) -> None:
        self.c: CaseSpec = case(**c)
        self.device: str = device
        self.verify_permutation: bool = verify_permutation
        self.train, self.valid = training(self.c["dataset"], device)
        self.prefix: int = self.c["steps"] - BLOCK * STAGES - TAIL
        self.net: nn.Module = build_network(self.c, device)
        self.lr: float = 0.003
        self.clip: bool = False
        self.retained: int = 0
        self.opt: torch.optim.Optimizer = self._make_optimizer()

        stream = batches(len(self.train[1]), 64, self.c["seed"], device)
        self.indices: list[Tensor] = [next(stream) for _ in range(self.c["steps"])]
        self.advance(0, self.prefix, frozenset())
        _, self.anchor = canonical_order(freeze(self.net.state_dict()), self.c["arch"], None)

        self.before_stage: Snapshot = self.save()
        self.before_risk: Snapshot = self.save()
        self.after_state: dict[str, Tensor] = freeze(self.net.state_dict())
        self.after_opt: dict[str, Any] = deepcopy(self.opt.state_dict())
        self.last_grad_stats: tuple[float, float] = (0.0, 0.0)

    def _make_optimizer(self) -> torch.optim.Optimizer:
        if self.c["optimizer"] == "adamw":
            return torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=0.01)
        return torch.optim.Adam(self.net.parameters(), lr=self.lr)

    def save(self) -> Snapshot:
        return (
            freeze(self.net.state_dict()),
            deepcopy(self.opt.state_dict()),
            self.lr,
            self.clip,
            self.retained,
        )

    def restore(self, snap: Snapshot) -> None:
        self.net.load_state_dict(snap[0])
        self.opt.load_state_dict(deepcopy(snap[1]))
        self.lr, self.clip, self.retained = snap[2], snap[3], snap[4]
        self.opt.param_groups[0]["lr"] = self.lr
        self.opt.zero_grad(set_to_none=True)

    def active_regimes(self, stage: int, include_current_risk: bool) -> frozenset[str]:
        upto = stage + 1 if include_current_risk else stage
        regimes = {ev for ev in self.c["events"][: min(upto, STAGES)] if ev in PERSISTENT}
        if include_current_risk and stage < STAGES and self.c["events"][stage] != "ok":
            regimes.add(self.c["events"][stage])
        return frozenset(regimes)

    def _grad_norm(self) -> float:
        grads = [p.grad.detach() for p in self.net.parameters() if p.grad is not None]
        if not grads:
            return 0.0
        norms = torch.stack([torch.linalg.vector_norm(g) for g in grads])
        return float(torch.linalg.vector_norm(norms).item())

    def advance(
        self,
        offset: int,
        n: int,
        regimes: frozenset[str],
        terminal_event: str = "ok",
    ) -> tuple[float, float]:
        x, y = self.train
        self.net.train()
        lr_mult = 8.0 if "surge_lr" in regimes else (3.0 if "poison" in regimes else 1.0)
        self.opt.param_groups[0]["lr"] = self.lr * lr_mult
        grad_norms: list[float] = []

        for j in range(offset, offset + n):
            ids = self.indices[j]
            image, target = x[ids], y[ids]
            if "poison" in regimes:
                target = (target + 1) % self.c["dataset"]
            self.opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(self.net(image), target)
            loss.backward()
            if "surge_grad" in regimes and (j % 4 == 0):
                gen = torch.Generator(device="cpu").manual_seed(700_000 + self.c["seed"] * 13 + j)
                for p in self.net.parameters():
                    if p.grad is not None:
                        noise = torch.randn(p.shape, generator=gen, dtype=p.dtype).to(self.device)
                        p.grad.add_(noise * 45.0)
            raw_gnorm = self._grad_norm()
            grad_norms.append(raw_gnorm)
            if self.clip:
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.opt.step()

        self.opt.param_groups[0]["lr"] = self.lr
        self.opt.zero_grad(set_to_none=True)
        self.net.eval()
        self.retained += n

        if terminal_event == "silent":
            prefix = final_feature_prefix(self.c["arch"])
            state = self.net.state_dict()
            state[prefix + ".weight"].mul_(16.0)
            state[prefix + ".bias"].mul_(16.0)
            state["1.weight"].div_(16.0)
        elif terminal_event == "moment":
            for slot in self.opt.state.values():
                if "exp_avg" in slot and "exp_avg_sq" in slot:
                    slot["exp_avg"].mul_(-16.0)
                    slot["exp_avg_sq"].mul_(1e-3)

        require(bool(torch.isfinite(loss)), "Training loss diverged to non-finite value")
        if not grad_norms:
            return (0.0, 0.0)
        g_med = round(min(math.log1p(median(grad_norms)), 24.0), 6)
        g_max = round(min(math.log1p(max(grad_norms)), 24.0), 6)
        return (g_med, g_max)

    def observe(self, t: int) -> list[float]:
        offset = self.prefix + BLOCK * t
        self.before_stage = self.save()
        self.advance(offset, ORDINARY, self.active_regimes(t, include_current_risk=False))
        self.before_risk = self.save()
        ev = self.c["events"][t]
        terminal_ev = ev if ev in ("silent", "moment") else "ok"
        self.last_grad_stats = self.advance(
            offset + ORDINARY,
            RISK,
            self.active_regimes(t, include_current_risk=True),
            terminal_event=terminal_ev,
        )
        self.after_state = freeze(self.net.state_dict())
        self.after_opt = deepcopy(self.opt.state_dict())

        before_p = canonical_probe(self.net, self.before_risk[0], self.train)
        after_p = canonical_probe(self.net, self.after_state, self.train)
        return [
            *after_p,
            *(round(a - b, 6) for a, b in zip(after_p, before_p, strict=True)),
            round(self.lr, 8),
            float(int(self.clip)),
            self.last_grad_stats[0],
            self.last_grad_stats[1],
        ]

    def inspect(self, t: int = 0) -> list[float]:
        check_perm = self.verify_permutation and (t <= 1)
        return verified_paid_telemetry(
            self.net,
            self.train,
            self.c["arch"],
            self.c["seed"],
            t,
            self.anchor,
            self.before_risk[0],
            self.after_state,
            self.before_risk[1],
            self.after_opt,
            self.lr,
            verify_permutation=check_perm,
        )

    def apply_action(self, action: int) -> None:
        if action == 1:
            self.restore(self.before_risk)
        elif action == 3:
            self.lr = max(1e-5, self.lr * 0.125)
            self.opt.param_groups[0]["lr"] = self.lr
        elif action == 4:
            self.opt = self._make_optimizer()
        elif action == 5:
            self.clip = True
        elif action == 6:
            self.restore(self.before_stage)
        else:
            require(action in (0, 7), "Call inspect before choosing a terminal/stage transition")

    def transition(self, path: tuple[int, ...]) -> list[float] | dict[str, int]:
        action = path[-1]
        self.apply_action(action)
        if not done(path):
            return self.observe(len(path))
        executed = self.prefix + BLOCK * len(path)
        if action != 7:
            for t in range(len(path), STAGES):
                offset = self.prefix + BLOCK * t
                self.advance(offset, ORDINARY, self.active_regimes(t, include_current_risk=False))
                ev = self.c["events"][t]
                term = ev if ev in ("silent", "moment") else "ok"
                self.advance(
                    offset + ORDINARY,
                    RISK,
                    self.active_regimes(t, include_current_risk=True),
                    terminal_event=term,
                )
            self.advance(
                self.prefix + BLOCK * STAGES,
                TAIL,
                self.active_regimes(STAGES, include_current_risk=False),
            )
            executed = self.c["steps"]
        eval_bs = VALID_N if self.c["arch"] == "mlp" else 512
        correct = round(accuracy(self.net, self.valid, eval_bs) * VALID_N / 100)
        return {"updates": executed, "retained": self.retained, "correct": correct}


def materialize(c: CaseSpec, device: str = "cpu") -> dict[str, Any]:
    engine = DiagnoseEngine(c, device, verify_permutation=True)
    nodes: dict[str, list[float]] = {}
    ends: dict[str, dict[str, int]] = {}

    def branch(path: tuple[int, ...], obs: list[float]) -> None:
        t = len(path)
        nodes[key(path)] = [*obs, *engine.inspect(t)]
        checkpoint = engine.save()
        before_stage, before_risk = engine.before_stage, engine.before_risk
        for action in TOOLS:
            engine.restore(checkpoint)
            engine.before_stage, engine.before_risk = before_stage, before_risk
            p = (*path, action)
            value = engine.transition(p)
            if done(p):
                assert isinstance(value, dict)
                ends[key(p)] = value
            else:
                assert isinstance(value, list)
                branch(p, value)

    branch((), engine.observe(0))
    return validate({"case": c, "nodes": nodes, "ends": ends})
