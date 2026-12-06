__version__ = "0.2.1"

from .config import Cfg
from .env import UAVEnv
from .sim import Sim
from .task import HoverTask, NullTask, PointGoalCfg, PointGoalTask, Task
from .world import World

try:                                      # registers "UAVForest-v0" with Gymnasium (optional dependency)
    from . import gym_api
except ImportError:
    gym_api = None
