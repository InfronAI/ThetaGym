"""Gymnasium environment for ThetaGym/Diagnose-v0 with bounded Box space."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.error import ResetNeeded

from ..spec import require
from .spec import (
    ACTS,
    CHANGES,
    DIM,
    OBS_HIGH,
    OBS_LOW,
    PUBLIC,
    VALID_N,
    CaseSpec,
    case,
    compose_observation,
    done,
    key,
)


class DiagnoseEnv(gym.Env[np.ndarray, int]):
    """Eight-action autonomous training monitor with finite Box bounds and paid moment telemetry."""

    metadata: dict[str, Any] = {"render_modes": []}

    def __init__(
        self,
        split: str = "train",
        public: Path = PUBLIC,
        backend: str = "replay",
        device: str = "cpu",
        queries: int = 2,
        custom: CaseSpec | dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        require(
            backend in ("replay", "live") and type(queries) is int and 0 <= queries <= 6,
            "Invalid backend or query quota",
        )
        require(custom is None or backend == "live", "Custom episodes require live backend")
        self.action_space = spaces.Discrete(len(ACTS))
        self.observation_space = spaces.Box(OBS_LOW, OBS_HIGH, dtype=np.float32)
        self.device: str = device
        self.backend: str = backend
        self.queries: int = queries
        self.done: bool = True
        self.engine: Any = None
        self.record: dict[str, Any] | None = None
        self.signal: list[float] | None = None

        if custom is not None:
            self.tasks: list[CaseSpec] = [case(**custom)]
            require(
                self.tasks[0]["arch"] == "mlp" and self.tasks[0]["dataset"] == 10,
                "Custom live runs require a CIFAR-10 MLP",
            )
            self.replay: list[dict[str, Any]] = []
        else:
            from .trees import rows, tasks

            self.tasks = tasks(split)
            self.replay = rows(split, public) if backend == "replay" else []
        self.close()

    @classmethod
    def from_rows(cls, episodes: list[dict[str, Any]], queries: int = 2) -> DiagnoseEnv:
        obj = cls.__new__(cls)
        gym.Env.__init__(obj)
        obj.action_space = spaces.Discrete(len(ACTS))
        obj.observation_space = spaces.Box(OBS_LOW, OBS_HIGH, dtype=np.float32)
        obj.device, obj.backend, obj.queries = "cpu", "replay", queries
        obj.replay = episodes
        obj.tasks = [r["case"] for r in episodes]
        obj.engine = obj.record = obj.signal = None
        obj.done = True
        return obj

    def state(self) -> np.ndarray:
        assert self.signal is not None
        return compose_observation(
            self.c,
            self.t,
            self.signal,
            self.queries - len(self.inspected),
            2 - len(self.changed),
            self.paid,
            self.path,
            self.changed,
            self.denied,
        )

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        self.close()
        super().reset(seed=seed)
        require(not options or set(options) == {"index"}, "Unexpected reset option")
        size = len(self.tasks)
        if options and "index" in options:
            idx = options["index"]
            require(type(idx) is int and 0 <= idx < size, "Episode index out of range")
        else:
            idx = int(self.np_random.integers(size))
        self.c: CaseSpec = self.tasks[idx]
        self.t: int = 0
        self.denied: int = 0
        self.path: tuple[int, ...] = ()
        self.changed: tuple[int, ...] = ()
        self.inspected: tuple[int, ...] = ()
        self.paid: bool = False
        self.done = False
        if self.backend == "replay":
            self.record = self.replay[idx]
            self.signal = list(self.record["nodes"]["s"])
        else:
            from .engine import DiagnoseEngine

            self.engine = DiagnoseEngine(self.c, self.device)
            self.signal = self.engine.observe(0)
        return self.state(), {}

    def step(
        self, action: int | np.integer[Any]
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.done:
            raise ResetNeeded("Call reset() before the next episode")
        if isinstance(action, np.integer):
            action = int(action)
        require(type(action) is int and self.action_space.contains(action), "Invalid action")
        a = int(action)
        info: dict[str, Any] = {}

        if a == 2:
            if not self.paid and len(self.inspected) < self.queries:
                self.paid = True
                self.inspected += (self.t,)
                if self.engine is not None:
                    assert self.signal is not None
                    self.signal = [*self.signal[:16], *self.engine.inspect(self.t)]
                return self.state(), 0.0, False, False, {"charged": 1}
            a = 0
            self.denied += 1
            info["denied"] = True

        if a in CHANGES:
            self.changed += (self.t,)
        self.path += (a,)
        self.done = done(self.path)

        if self.engine is not None:
            out = self.engine.transition(self.path)
        else:
            assert self.record is not None
            out = self.record["ends" if self.done else "nodes"][key(self.path)]

        if self.done:
            assert isinstance(out, dict)
            info.update(
                **out,
                saved=self.c["steps"] - out["updates"],
                path=list(self.path),
                inspected=list(self.inspected),
                interventions=list(self.changed),
                refused=self.denied,
                early_stop=a == 7,
                intervened=bool(a == 7 or self.changed),
            )
            return self.state(), float(out["correct"]) / VALID_N, True, False, info

        assert isinstance(out, list)
        self.t += 1
        self.paid = False
        self.signal = list(out)
        return self.state(), 0.0, False, False, info

    def close(self) -> None:
        self.engine = self.record = self.signal = None
        self.done = True
