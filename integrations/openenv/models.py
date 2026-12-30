"""Public OpenEnv wire types."""

from openenv.core.env_server.types import Action, Observation
from pydantic import Field


class TrainingAction(Action):
    choice: int = Field(
        ge=0,
        le=7,
        strict=True,
        description="0 keep, 1 undo, 2 inspect, 3 lower LR, 4 reset optimizer, 5 clip, 6 restore, 7 stop",
    )


class TrainingObservation(Observation):
    task: str
    values: list[float] = Field(min_length=40, max_length=40)
    available: list[str]
    stage: int
    inspections: int
    changes: int
