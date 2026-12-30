"""Learn to control neural network training with limited inspections."""

from gymnasium.envs.registration import register
from .env import ACTIONS, TrainControl

__version__ = "1.0.0"
__all__ = ["ACTIONS", "TrainControl"]
register(id="ThetaGym/TrainControl-v0", entry_point="thetagym:TrainControl")
