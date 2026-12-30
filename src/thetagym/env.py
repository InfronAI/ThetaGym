"""Gymnasium training control on paired clean and disturbed runs."""

from functools import lru_cache
from hashlib import sha256
from importlib.resources import files
import json

import gymnasium as gym
from gymnasium import spaces
from gymnasium.error import ResetNeeded
import numpy as np

from .spec import ACTS as ACTIONS, ARCHS, CHANGES, DIM, OPTS, done, key, require, validate


@lru_cache(maxsize=2)
def _episodes(split):
    require(split in ("train", "dev"), "Choose train or dev")
    data = files("thetagym").joinpath("data")
    hashes = json.loads(data.joinpath("checksums.json").read_bytes())[split]
    require(len(hashes) == (16 if split == "train" else 12), "Incomplete split")
    episodes = []
    for i, expected in enumerate(hashes):
        blob = data.joinpath(f"{split}-{i:02d}.json").read_bytes()
        require(sha256(blob).hexdigest() == expected, "Episode checksum mismatch")
        episodes.append(validate(json.loads(blob)["tree"]))
    return tuple(episodes)


class Base(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, dim, actions):
        self.done = True
        self.action_space = spaces.Discrete(actions)
        self.observation_space = spaces.Box(-np.inf, np.inf, (dim,), dtype=np.float32)

    def start(self, seed, options, size):
        super().reset(seed=seed)
        require(not options or set(options) == {"index"}, "Unexpected reset option")
        i = (options or {}).get("index")
        if i is None:
            i = int(self.np_random.integers(size))
        require(type(i) is int and 0 <= i < size, "Invalid task index")
        self.done = False
        return i

    def check(self, action):
        if self.done:
            raise ResetNeeded("Reset before stepping")
        require(
            self.action_space.contains(action) and not isinstance(action, bool), "Invalid action"
        )
        return int(action)


class TrainControl(Base):
    """Six decisions, at most two paid inspections and two interventions."""

    def __init__(self, split="train", backend="replay", device="cpu"):
        super().__init__(DIM, len(ACTIONS))
        require(backend in ("replay", "live"), "Choose replay or live")
        self.device, self.backend, self.queries = device, backend, 2
        self.replay = _episodes(split)
        self.tasks = [row["case"] for row in self.replay]
        self.close()

    def state(self):
        c = self.c
        return np.asarray(
            [
                self.t,
                (c["steps"] - 32 - 64 * (5 - self.t)) / c["steps"],
                self.queries - len(self.inspected),
                2 - len(self.changed),
                int(self.paid),
                *self.signal[:14],
                *(self.signal[14:] if self.paid else [0.0] * 4),
                *(int(c["arch"] == name) for name in ARCHS),
                int(c["dataset"] == 100),
                *(int(c["optimizer"] == name) for name in OPTS),
                int(c["steps"] == 5120),
                1 + self.path[-1] if self.path else 0,
                1 + self.changed[-1] if self.changed else 0,
                self.denied,
            ],
            np.float32,
        )

    def reset(self, *, seed=None, options=None):
        self.close()
        i = self.start(seed, options, len(self.tasks))
        self.c = self.tasks[i]
        self.t = self.denied = 0
        self.path = self.changed = self.inspected = ()
        self.paid = False
        if self.backend == "replay":
            self.record = self.replay[i]
            self.signal = self.record["nodes"]["s"]
        else:
            from .live import Engine

            self.engine = Engine(self.c, self.device)
            self.signal = self.engine.observe(0)
        return self.state(), {}

    def step(self, action):
        a = self.check(action)
        info = {}
        if a == 2:
            if not self.paid and len(self.inspected) < self.queries:
                self.paid = True
                self.inspected += (self.t,)
                if self.engine:
                    self.signal = [*self.signal, *self.engine.inspect()]
                return self.state(), 0.0, False, False, {"charged": 1}
            a = 0
            self.denied += 1
            info["denied"] = True
        if a in CHANGES:
            self.changed += (self.t,)
        self.path += (a,)
        self.done = done(self.path)
        if self.engine:
            v = self.engine.transition(self.path)
        else:
            v = self.record["ends" if self.done else "nodes"][key(self.path)]
        if self.done:
            info.update(
                **v,
                path=list(self.path),
                inspected=list(self.inspected),
                interventions=list(self.changed),
                refused=self.denied,
                early_stop=a == 7,
            )
            info.update(
                saved=self.c["steps"] - v["updates"],
                intervened=bool(info["early_stop"] or info["interventions"]),
            )
            return self.state(), v["correct"] / 4167, True, False, info
        self.t += 1
        self.paid = False
        self.signal = v
        return self.state(), 0.0, False, False, info

    def close(self):
        self.engine = self.record = self.signal = None
        self.done = True
