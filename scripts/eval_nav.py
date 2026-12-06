"""Success / collision / timeout of the reference policies on the point-goal task.
    python scripts/eval_nav.py [uav_episodes_per_policy=100] [seed=0]
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from uavsim import Cfg
from uavsim.env import UAVEnv
from uavsim.policies import blind_goal, lidar_goal_seeker
from uavsim.task import PointGoalTask

episodes = int(sys.argv[1]) if len(sys.argv) > 1 else 100
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
for name, pol in (("blind_goal", blind_goal), ("lidar_goal_seeker", lidar_goal_seeker)):
    env = UAVEnv(Cfg(n_env=8, n_uav=2, seed=seed), PointGoalTask(), sensors=("lidar2d",))
    obs, _ = env.reset(seed=seed); t0 = time.time()
    while env.outcomes["episodes"] < episodes:
        obs, *_ = env.step(pol(obs, env))
    o = env.outcomes; n = o["episodes"]
    print(f"{name:18s} UAV-episodes {n:3d}  success {o['success'] / n:5.1%}  collision {o['collision'] / n:5.1%}  "
          f"truncated {o['truncated'] / n:5.1%}  mean time {o['time_s'] / n:5.1f} s   ({time.time() - t0:.0f} s wall)  causes {o['cause']}")
