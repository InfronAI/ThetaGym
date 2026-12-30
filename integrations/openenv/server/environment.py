"""One isolated Gymnasium replay per OpenEnv session."""

from uuid import uuid4
from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State
from thetagym import ACTIONS, DiagnoseEnv

try:
    from ..models import TrainingAction, TrainingObservation
except ImportError:
    from models import TrainingAction, TrainingObservation


class TrainingEnvironment(Environment):
    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(self):
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self.env = DiagnoseEnv("dev")

    def _view(self, x, reward, done, info):
        actions = [f"{i} {name}" for i, name in enumerate(ACTIONS) if i != 2 or (x[2] and not x[4])]
        return TrainingObservation(
            task="Maximize validation accuracy. Avoid changing healthy runs. Inspect to reveal weights and optimizer moments at indices 21 to 28.",
            values=x.tolist(),
            available=[] if done else actions,
            stage=int(x[0]) + 1,
            inspections=int(x[2]),
            changes=int(x[3]),
            done=done,
            reward=float(reward),
            metadata=info,
        )

    def reset(self, seed=None, episode_id=None, index=None, **kwargs):
        x, info = self.env.reset(seed=seed, options={} if index is None else {"index": index})
        self._state = State(episode_id=episode_id or str(uuid4()), step_count=0)
        return self._view(x, 0.0, False, info)

    def step(self, action: TrainingAction, **kwargs):
        x, reward, done, truncated, info = self.env.step(action.choice)
        self._state.step_count += 1
        return self._view(x, reward, done or truncated, info)

    @property
    def state(self) -> State:
        return self._state

    def close(self):
        self.env.close()
