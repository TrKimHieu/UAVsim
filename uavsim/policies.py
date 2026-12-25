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

from .sensors import rot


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


_LAWN = {}


def lawnmower(obs, env, state=None, lane=40.0, speed=0.8, reach=6.0, margin=12.0, hold_agl=27.0):
    """Boustrophedon sweep (the classic coverage plan for a known, empty area) for one UAV with altitude control: it flies back and forth along
    lanes `lane` m apart, yawing along its path so the forward-down pad cone sweeps the domain, and holds `hold_agl` m above the ground.
    Uses the UAV's own position (obs["pos"]) and the sim's yaw: a solvability reference, not a learner. Lane plan is rebuilt when an env restarts."""
    state = _LAWN if state is None else state
    pos = obs["pos"] * (env.cfg.size / 2)                                    # (E, D, 2) own x, y
    E, D = pos.shape[:2]
    dev, L = pos.device, env.cfg.size / 2 - margin
    fresh = env.steps == 0
    if "W" not in state or state["W"].shape[:2] != (E, D) or bool(fresh.any()):
        n = max(int(math.ceil(env.cfg.size / D / lane)), 1)
        w = env.cfg.size / D
        rank = pos[..., 0].argsort(1).argsort(1)                             # 0 = westernmost UAV
        k = torch.arange(n, device=dev)
        xs = -env.cfg.size / 2 + rank[..., None] * w + (k + 0.5) * w / n      # (E, D, n) lane x
        up = (k % 2 == 0).float() * 2 - 1                                    # lane direction alternates
        W = torch.stack([xs[..., None].expand(E, D, n, 2), torch.stack([-L * up, L * up], -1).expand(E, D, n, 2)], -1).reshape(E, D, 2 * n, 2)
        flip = (W[:, :, -1] - pos).norm(dim=-1) < (W[:, :, 0] - pos).norm(dim=-1)   # start from the end nearer to the UAV
        W = torch.where(flip[..., None, None], W.flip(2), W)
        if "W" in state and state["W"].shape[:2] == (E, D):                   # only the envs that just reset get a new plan
            W = torch.where(fresh[:, None, None, None], W, state["W"])
            idx = torch.where(fresh[:, None], torch.zeros_like(state["i"]), state["i"])
        else:
            idx = torch.zeros(E, D, dtype=torch.long, device=dev)
        state["W"], state["i"] = W, idx
    W, idx = state["W"], state["i"]
    tgt = torch.gather(W, 2, idx[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]
    idx = torch.where((tgt - pos).norm(dim=-1) < reach, (idx + 1).clamp(max=W.shape[2] - 1), idx)
    state["i"] = idx
    d = tgt - pos
    err = _wrap(torch.atan2(d[..., 1], d[..., 0]) - env.sim.yaw)
    a = torch.zeros(E, D, env.action_dim, device=dev)
    a[..., 0] = speed * err.cos().clamp(min=0)                                # forward only: the UAV turns to its path first
    a[..., 2] = (2.0 * err).clamp(-1, 1)
    a[..., 3] = (0.5 * (hold_agl - obs["proprio"][..., 5])).clamp(-env.cfg.climb_max, env.cfg.climb_max) / env.cfg.climb_max
    return a


def _lidar3d_steer(obs, des_ang, speed, d_safe=3.0, window_deg=18.0):
    """VFH-style horizontal steering using the minimum range across elevation rings of `lidar3d` (24 x 3 -> 24 azimuth bins)."""
    r3 = obs["lidar3d"]
    n_az = 24
    if r3.shape[-1] % n_az == 0:
        r = r3.reshape(*r3.shape[:-1], -1, n_az).min(dim=-2).values
    else:
        r = r3
    n = r.shape[-1]
    th = torch.arange(n, device=r.device, dtype=r.dtype) * (2 * math.pi / n)
    half = max(1, round(window_deg / 360 * n))
    clear = torch.stack([torch.roll(r, s, -1) for s in range(-half, half + 1)]).min(0).values
    cost = _wrap(th - des_ang[..., None]).abs() + 6.0 * ((d_safe - clear) / d_safe).clamp(min=0)
    k = cost.argmin(-1, keepdim=True)
    thk, ck = th[k[..., 0]], clear.gather(-1, k)[..., 0]
    s = speed * (ck / (1.5 * d_safe)).clamp(0.20, 1.0)
    return s * thk.cos(), s * thk.sin(), _wrap(thk)


def scripted_survey_lander(obs, env, hold_agl=4.5, over_pad=3.0):
    """Reference pilot for in-canopy SurveyLandTask: sweeps under the canopy (`hold_agl = 4.5 m`, below crown bases and inside the 14 m
    ceiling) using reactive `lidar3d` steering when available; once the pad is detected (`obs["pad_known"]`), flies toward it under the
    canopy dodging obstacles and descends smoothly onto the pad."""
    known = obs["pad_known"][..., :1] > 0.5
    pr = env.sensor_cfg.pad_range
    level = rot(torch.zeros_like(obs["proprio"][..., 3]), obs["proprio"][..., 3], obs["proprio"][..., 4])
    obs_l = {**obs, "pad_est": torch.einsum("...ij,...j->...i", level, obs["pad_est"] * pr) / pr}
    land = scripted_lander(obs_l, env)
    dh = (obs_l["pad_est"][..., :2] * pr).norm(dim=-1)
    agl = obs["proprio"][..., 5]
    tgt = ((dh - over_pad).clamp(min=0) * 0.6 + 0.2).clamp(max=hold_agl)
    land[..., 3] = (-(agl - tgt) * 0.8).clamp(-1.2, 1.2) / env.cfg.climb_max
    sweep = lawnmower(obs, env, lane=36.0, speed=0.55, margin=12.0, hold_agl=hold_agl)
    if "lidar3d" in obs:
        # Reactive obstacle avoidance during both under-canopy sweep and pad transit (dh > 3.5 m)
        des_s = torch.atan2(sweep[..., 1], sweep[..., 0].clamp(min=1e-4))
        sp_s = torch.hypot(sweep[..., 0], sweep[..., 1]).clamp(min=0.30)
        vx_s, vy_s, _ = _lidar3d_steer(obs, des_s, sp_s, d_safe=3.0)
        sweep = sweep.clone()
        sweep[..., 0], sweep[..., 1] = vx_s, vy_s
        des_l = torch.atan2(obs_l["pad_est"][..., 1], obs_l["pad_est"][..., 0])
        sp_l = (dh * 0.08).clamp(0.15, 0.50)
        vx_l, vy_l, _ = _lidar3d_steer(obs, des_l, sp_l, d_safe=2.8)
        far_pad = dh > 3.5
        land = land.clone()
        land[..., 0] = torch.where(far_pad, vx_l, land[..., 0])
        land[..., 1] = torch.where(far_pad, vy_l, land[..., 1])
    return torch.where(known, land, sweep)


def survey_pilot(obs, env):
    """Reference pilot of SurveyLandTask with obstacle memory and a search map (`uavsim/guidance.py`): the imitation teacher."""
    return env.task.guide.pilot()
