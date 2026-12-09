"""Reference policies. Plain functions (obs dict, env) -> action.

random_actions      uniform random commands: the floor every learned policy is compared against
scripted_lander     hand-written pilot for LandTask (the baseline of experiments/run.py)

For point-goal navigation (`PointGoalTask`, used by the tests) with a lidar2d sensor:

blind_goal          flies straight at the goal and ignores the lidar: the floor any policy must beat
lidar_goal_seeker   VFH-style reactive planner: pick the bearing that is free (lidar clearance over a +-window) and closest to the
                    goal, slow down with clearance and near the goal, steer away from a close neighbour. No memory, no map:
                    it can still get stuck in a dead end (it then times out rather than crashes).
Both return horizontal commands only; with altitude_control a zero climb command (hold height) is appended.
"""
import math

import torch


def _wrap(a):
    return torch.atan2(torch.sin(a), torch.cos(a))


def _pad(a, env):
    return a if env.action_dim == 3 else torch.cat([a, torch.zeros_like(a[..., :1])], -1)


def _goal(obs, env):
    g = obs["goal"]
    return torch.atan2(g[..., 1], g[..., 0]), g[..., 2] * env.task.c.goal_dist[1]


def blind_goal(obs, env, speed=0.6):
    phi, dist = _goal(obs, env)
    s = speed * (dist / 6.0).clamp(0.3, 1.0)
    return _pad(torch.stack([s * phi.cos(), s * phi.sin(), torch.zeros_like(s)], -1), env)


def random_actions(obs, env):
    """Uniform random commands: the floor every learned policy is compared against."""
    ref = next(iter(obs.values()))
    return torch.rand(ref.shape[0], ref.shape[1], env.action_dim, device=ref.device) * 2 - 1


def scripted_lander(obs, env):
    """Hand-written pilot for LandTask (flies to the remembered pad position, descends on a glide slope, flares near the ground):
    a reference that the task is solvable and what a good landing looks like."""
    b = obs["pad_est"] * env.sensor_cfg.pad_range
    agl = obs["proprio"][..., 5]
    dh = b[..., :2].norm(dim=-1)
    a = torch.zeros(*b.shape[:2], 4, device=b.device)
    a[..., :2] = (b[..., :2] * 0.08).clamp(-0.5, 0.5)
    target = (dh * 0.5).clamp(min=0.2)
    a[..., 3] = -((agl - target) * 0.8).clamp(0, 1.2) / env.cfg.climb_max
    return a


def lidar_goal_seeker(obs, env, speed=0.6, d_safe=4.0, window_deg=24.0, neighbour_m=6.0):
    r = obs["lidar2d"]
    n = r.shape[-1]
    phi, dist = _goal(obs, env)
    nb = obs["neighbour"] * 20.0
    th = torch.arange(n, device=r.device) * (2 * math.pi / n)
    half = max(1, round(window_deg / 360 * n))
    clear = torch.stack([torch.roll(r, s, -1) for s in range(-half, half + 1)]).min(0).values     # min range over [k-half, k+half]
    cost = _wrap(th - phi[..., None]).abs() + 4.0 * ((d_safe - clear) / d_safe).clamp(min=0)
    nd = nb.norm(dim=-1)
    cost = cost + 3.0 * ((1 - nd / neighbour_m).clamp(min=0))[..., None] * torch.exp(-(_wrap(th - torch.atan2(nb[..., 1], nb[..., 0])[..., None]) / 0.6) ** 2)
    k = cost.argmin(-1, keepdim=True)
    thk, ck = th[k[..., 0]], clear.gather(-1, k)[..., 0]
    s = speed * (ck / (1.5 * d_safe)).clamp(0.25, 1.0) * (dist / 6.0).clamp(0.3, 1.0)
    return _pad(torch.stack([s * thk.cos(), s * thk.sin(), torch.zeros_like(s)], -1), env)
