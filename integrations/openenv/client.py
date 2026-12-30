"""Typed client for the OpenEnv WebSocket service."""

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State
from .models import TrainingAction, TrainingObservation


class ThetaGymEnv(EnvClient[TrainingAction, TrainingObservation, State]):
    def _step_payload(self, action):
        return {"choice": action.choice}

    def _parse_result(self, payload):
        fields = dict(payload["observation"])
        fields.update(
            reward=payload.get("reward"),
            done=payload.get("done", False),
            metadata=payload.get("metadata") or fields.get("metadata", {}),
        )
        return StepResult(
            observation=TrainingObservation(**fields),
            reward=fields["reward"],
            done=fields["done"],
            metadata=fields["metadata"],
        )

    def _parse_state(self, payload):
        return State(**payload)
