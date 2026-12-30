"""Native verifiers v1 training-control taskset and interaction loop."""

from collections.abc import Iterator
from typing import Literal
import json
import verifiers.v1 as vf
from .core.diagnose import DiagnoseEnv
from .core.diagnose.spec import ACTS


class TrainingData(vf.TaskData):
    split: Literal["train", "dev"]
    index: int


class TrainingTask(vf.Task[TrainingData]):
    pass


class ThetaConfig(vf.TasksetConfig):
    split: Literal["train", "dev"] = "dev"


class ThetaTaskset(vf.Taskset[TrainingTask, ThetaConfig]):
    def load(self) -> Iterator[TrainingTask]:
        split = self.config.split
        for i in range(20 if split == "train" else 12):
            yield TrainingTask(
                TrainingData(split=split, index=i, name=f"{split}-{i:02d}"), self.config.task
            )


class ControlConfig(vf.EnvConfig):
    player: vf.AgentConfig = vf.AgentConfig()


class ThetaEnv(vf.Env[ControlConfig]):
    async def run(self, task, agents):
        data = task.data
        env = DiagnoseEnv(data.split)
        reward = 0.0
        changed = False
        try:
            x, _ = env.reset(options={"index": data.index})
            async with agents.player.interaction(task) as session:
                for _ in range(8):
                    prompt = {
                        "task": "Maximize final validation accuracy. Avoid changing or stopping healthy runs. Reply with one action number.",
                        "actions": {
                            i: name for i, name in enumerate(ACTS) if i != 2 or (x[2] and not x[4])
                        },
                        "stage": int(x[0]) + 1,
                        "inspections_left": int(x[2]),
                        "changes_left": int(x[3]),
                        "inspected": bool(x[4]),
                        "loss_delta": float(x[11]),
                        "max_gradient_log1p": float(x[20]),
                        "weights": x[21:25].tolist() if x[4] else None,
                        "moments": x[25:29].tolist() if x[4] else None,
                        "observation": x.tolist(),
                    }
                    reply = await session.turn(json.dumps(prompt, allow_nan=False))
                    if reply.terminated:
                        break
                    choice = reply.last_reply.strip()
                    if choice not in {str(i) for i in range(8)}:
                        break
                    action = int(choice)
                    changed |= action not in (0, 2)
                    x, reward, done, truncated, _ = env.step(action)
                    if done or truncated:
                        break
            session.trace.record_reward("validation_accuracy", reward)
            if data.index % 2 == 0:
                session.trace.record_reward("healthy_intervention", float(changed), weight=0.0)
        finally:
            env.close()


__all__ = ["ThetaTaskset", "ThetaEnv"]
