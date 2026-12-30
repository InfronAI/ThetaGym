"""Verify both splits locally with a deterministic agent and zero API calls."""

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from thetagym_diagnose import ThetaConfig, ThetaTaskset, ThetaEnv, ControlConfig


class Keep:
    def __init__(self, action="0"):
        self.action = action
        self.trace = self
        self.scores = {}

    @asynccontextmanager
    async def interaction(self, task):
        yield self

    def record_reward(self, name, value, weight=1):
        self.scores[name] = value

    async def turn(self, prompt):
        assert len(json.loads(prompt)["observation"]) == 40
        return SimpleNamespace(last_reply=self.action, terminated=False)


async def main():
    env = ThetaEnv(ControlConfig(taskset=ThetaConfig(id="thetagym-diagnose")))
    for split in ("dev", "train"):
        tasks = list(ThetaTaskset(ThetaConfig(split=split)))
        assert len(tasks) == (12 if split == "dev" else 20)
        scores = []
        for task in tasks:
            actor = Keep()
            await env.run(task, SimpleNamespace(player=actor))
            scores.append(actor.scores["validation_accuracy"])
            assert actor.scores.get("healthy_intervention", 0) == 0
        print(split, len(scores), sum(scores) / len(scores))
        if split == "dev":
            assert abs(sum(scores) / len(scores) - 0.3498720102391809) < 1e-10
        for action in ("7", "invalid"):
            actor = Keep(action)
            await env.run(tasks[0], SimpleNamespace(player=actor))
            if action == "invalid":
                assert actor.scores["validation_accuracy"] == 0
            else:
                assert actor.scores["healthy_intervention"] == 1


if __name__ == "__main__":
    asyncio.run(main())
