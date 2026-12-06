"""Fly a reference policy and save what the visualiser shows.
    python scripts/play.py [policy=lidar|blind|random] [seed=0] [out=outputs/play.gif] [uavs=3] [seconds=30]
Writes the GIF and, next to it, the first/last frame as PNG.
"""
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from uavsim import Cfg, viz
from uavsim.env import UAVEnv
from uavsim.policies import blind_goal, lidar_goal_seeker
from uavsim.task import PointGoalTask

a = sys.argv[1:]
policy, seed = (a[0] if a else "lidar"), (int(a[1]) if len(a) > 1 else 0)
out, uavs, secs = (a[2] if len(a) > 2 else "outputs/play.gif"), (int(a[3]) if len(a) > 3 else 3), float(a[4]) if len(a) > 4 else 30.0
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
env = UAVEnv(Cfg(n_env=1, n_uav=uavs, seed=seed), PointGoalTask(), auto_reset=False, episode_s=secs)
env.trail = []
obs, _ = env.reset(seed=seed)
pol = {"lidar": lidar_goal_seeker, "blind": blind_goal, "random": lambda o, e: torch.rand(1, uavs, 3) * 2 - 1}[policy]
frames = [env.render(px=640)]
for k in range(int(secs / env.dt)):
    obs, r, term, trunc, info = env.step(pol(obs, env))
    if k % 2 == 1:
        frames.append(env.render(px=640))
    if bool(info["env_done"][0]):
        frames.extend([env.render(px=640)] * 5)
        break
viz.save_gif(frames, out, fps=12)
Image.fromarray(frames[0]).save(out.replace(".gif", "_first.png")); Image.fromarray(frames[-1]).save(out.replace(".gif", "_last.png"))
print(out, len(frames), "frames; outcomes", {k: v for k, v in env.outcomes.items() if k != "cause"})
