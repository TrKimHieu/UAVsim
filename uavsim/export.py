"""Record a rollout of one env so 3D tools can replay it. Pure numpy output."""
import numpy as np
import torch

from .sim import Sim


def rollout(sim: Sim, policy, seconds: float, env: int = 0, fps: float = 30.0) -> dict:
    """policy(state) -> action (E, D, 3). Returns arrays sampled at `fps` for `env`."""
    every = max(1, round(1 / (fps * sim.cfg.dt)))
    keys = ("pos", "yaw", "pitch", "roll", "hit_tree", "hit_uav", "hit_ground")
    rec = {k: [] for k in keys}
    s = sim.state()
    for i in range(round(seconds / sim.cfg.dt)):
        s = sim.step(policy(s))
        if i % every == 0:
            for k in keys:
                rec[k].append(s[k][env].cpu().numpy())
    out = {k: np.stack(v) for k, v in rec.items()}
    out["fps"] = np.float32(1 / (every * sim.cfg.dt))
    out["env"] = np.int32(env)
    return out


def save(path: str, traj: dict):
    np.savez_compressed(path, **traj)
