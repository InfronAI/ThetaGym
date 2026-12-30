"""Learn to control neural network training with limited inspections."""
from gymnasium.envs.registration import register
from .env import ACTIONS, TrainControl
from .diagnose import DiagnoseEnv

__version__ = "1.1.0"
__all__ = ["ACTIONS", "TrainControl", "DiagnoseEnv"]
register(id="ThetaGym/TrainControl-v0", entry_point="thetagym:TrainControl")
register(id="ThetaGym/Diagnose-v0", entry_point="thetagym:DiagnoseEnv")
