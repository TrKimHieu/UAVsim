"""The landing task, built on the pad sensor (see Sensors._pad): a UAV starts at a random place in view of a pad and must touch down on it.

  LandTask   altitude_control + collision="slide" + crash_on_ground=False: a pad in view, land on it softly.

Pads are not part of the world: each episode draws a flat, tree-free, open-sky spot (`spot_pool` / `pick_spot`), so a policy cannot
memorise where pads are. Observations beyond the sensors are explicit (`obs_spec`). Rewards use privileged distances for shaping only.
"""
import math
from dataclasses import dataclass, field

import torch

from .sensors import rot
from .task import Task, _spec


# ------------------------------------------------------------------ helpers
def _slope_at(env, x, y):
    """Terrain slope (rad) under world points (E, ...), nearest node of the world's slope map."""
    t = getattr(env, "_slope_t", None)
    if t is None or t.shape[0] != env.cfg.n_env:
        env._slope_t = t = torch.tensor(env.sim.world.maps["slope"], dtype=torch.float32, device=env.cfg.device)
    c = env.cfg
    n = t.shape[-1] - 1
    i = ((x + c.size / 2) / c.res).round().long().clamp(0, n)
    j = ((y + c.size / 2) / c.res).round().long().clamp(0, n)
    return t[torch.arange(c.n_env, device=t.device).view(-1, *([1] * (x.dim() - 1))), j, i]


def spot_pool(env, n=48, chunk=64, margin=10.0, slope_deg=7.0, trunk_clear=4.0, crown_clear=2.0, rounds=40):
    """A pool of n clearings per env, (E, n, 3): flat (< slope_deg), no trunk within trunk_clear, no crown overhead up to 18 m.
    Built once per task (the search is the slow part); pads are then drawn from it per episode (`pick_spot`). A hard world (steep, dense)
    gets looser thresholds after `rounds` failures; an env that still has fewer than n repeats what it has, none at all is an error."""
    sim, w, c = env.sim, env.sim.world, env.cfg
    E, lim = c.n_env, c.size / 2 - margin
    spots = torch.zeros(E, n, 3, device=c.device); count = torch.zeros(E, dtype=torch.long, device=c.device)
    e_idx = torch.arange(E, device=c.device)[:, None].expand(E, chunk)
    for relax in range(4):
        for _ in range(rounds):
            cand = (sim._rand(E, chunk, 2) * 2 - 1) * lim
            gz = w.ground(cand[..., 0], cand[..., 1])[0]
            good = _slope_at(env, cand[..., 0], cand[..., 1]) < math.radians(slope_deg)
            for h in (0.5, 4.0, 8.0, 12.0, 18.0):
                trunk, crown = w.clearance(cand[..., 0], cand[..., 1], gz + h, margin=crown_clear)
                good &= crown > 1.0
                if h == 0.5:
                    good &= trunk > trunk_clear
            pos = count[:, None] + good.long().cumsum(1) - 1
            take = good & (pos < n)
            spots[e_idx[take], pos[take]] = torch.cat([cand, gz[..., None]], -1)[take]
            count = (count + good.sum(1)).clamp(max=n)
            if bool((count >= n).all()):
                break
        if bool((count >= n).all()):
            break
        slope_deg, trunk_clear, crown_clear = slope_deg * 1.5, max(2.5, trunk_clear * 0.85), max(1.0, crown_clear * 0.8)
    if bool((count == 0).any()):
        raise RuntimeError("no flat clearing found in some world: lower the tree density or pick another world seed")
    idx = torch.arange(n, device=c.device)[None, :] % count.clamp(min=1)[:, None]
    return torch.gather(spots, 1, idx[..., None].expand(E, n, 3))


def pick_spot(env, pool, avoid=None, avoid_dist=0.0):
    """One spot per env from the pool (random); with `avoid` (E, 2) a spot farther than avoid_dist from it when one exists, else the farthest."""
    E, n, _ = pool.shape
    score = env.sim._rand(E, n)
    if avoid is not None:
        d = (pool[..., :2] - avoid[:, None, :]).norm(dim=-1)
        score = torch.where(d > avoid_dist, score + 10.0, d / 1000.0)
    return pool[torch.arange(E, device=pool.device), score.argmax(1)]


def segment_clear(env, a, b, k=10, trunk_margin=1.0, world=None):
    """(E, D) bool: the straight segment a -> b ((E, D, 3) world points) is above the ground and clear of trunks and crowns."""
    w = world or env.sim.world
    ok = torch.ones(a.shape[:2], dtype=torch.bool, device=a.device)
    for t in torch.linspace(0.0, 1.0, k):
        p = a + (b - a) * t
        trunk, crown = w.clearance(p[..., 0], p[..., 1], p[..., 2], margin=trunk_margin)
        gz = w.ground(p[..., 0], p[..., 1])[0]
        ok &= (trunk > trunk_margin) & (crown > 1.0) & (p[..., 2] > gz + 0.8)
    return ok


class PadTracker:
    """Remembers where the pad was last detected (world frame) so a policy without memory still knows. `team=True`: the estimate is
    shared by all agents of an env the moment any of them detects the pad (a broadcast), otherwise each agent keeps its own."""

    def __init__(self, env, team=False):
        self.env, self.team = env, team
        E, D, dev = env.cfg.n_env, env.cfg.n_uav, env.cfg.device
        self.est = torch.zeros(E, D, 3, device=dev)
        self.known = torch.zeros(E, D, dtype=torch.bool, device=dev)
        self.first = torch.zeros(E, D, dtype=torch.bool, device=dev)            # this step's first detection (per agent, or finder)

    def reset(self, mask):
        m = mask[:, None]
        self.est = torch.where(m[..., None], torch.zeros_like(self.est), self.est)
        self.known = self.known & ~m

    def update(self, live):
        env = self.env
        out, sim = env.sens.out, env.sim
        seen = out["pad_seen"] & live
        rel_w = torch.einsum("edij,edj->edi", env.sens.R, torch.nan_to_num(out["pad"]))
        new = sim.pos + rel_w
        was = self.known.clone()
        if self.team:
            n = seen.sum(1, keepdim=True)
            mean = (new * seen[..., None]).sum(1) / n.clamp(min=1)
            any_seen = seen.any(1)
            team_est = torch.where(any_seen[:, None], mean, self.est[:, 0])
            team_known = self.known[:, 0] | any_seen
            self.est = team_est[:, None, :].expand_as(self.est).clone()
            self.known = team_known[:, None].expand_as(self.known).clone()
            self.first = seen & ~was                                             # the finder(s)
            self.team_first = (self.known & ~was)                                # everybody learns it this step
        else:
            self.est = torch.where(seen[..., None], new, self.est)
            self.known = self.known | seen
            self.first = self.known & ~was
            self.team_first = self.first

    def rel_body(self, scale):
        env = self.env
        rel = (self.est - env.sim.pos) * self.known[..., None]
        b = torch.einsum("edji,edj->edi", env.sens.R, rel) / scale
        return b.clamp(-1.5, 1.5)


def _need(env, sensor=None, altitude=None, slide=False, no_ground_crash=False):
    if sensor and sensor not in env.sens.names:
        raise ValueError(f"this task needs the '{sensor}' sensor: UAVEnv(..., sensors=(..., '{sensor}'))")
    if altitude is not None and env.altitude_control != altitude:
        raise ValueError(f"this task needs UAVEnv(altitude_control={altitude})")
    if slide and env.cfg.collision != "slide":
        raise ValueError('this task needs Cfg(collision="slide") (the ground must be solid)')
    if no_ground_crash and env.crash_on_ground:
        raise ValueError("this task needs UAVEnv(crash_on_ground=False)")


# ------------------------------------------------------------------ landing
@dataclass
class LandCfg:
    start_dist: tuple = (8.0, 25.0)       # m, horizontal distance from the pad at the start
    start_agl: tuple = (8.0, 14.0)
    pad_r: float = 2.0
    touch_agl: float = 0.65               # below this height above ground the UAV has touched down (it rests at Cfg.min_clear = 0.5)
    max_hspeed: float = 1.2               # m/s, last control step before touchdown
    max_vspeed: float = 2.0
    bonus: float = 20.0
    crash: float = 10.0
    time_penalty: float = 0.01


class LandTask(Task):
    """A pad lies 8-25 m away in view (flat, open sky, clear line of sight); fly there and touch down on it softly.
    Success: touchdown within pad_r of its centre with horizontal speed < max_hspeed and vertical speed < max_vspeed.
    Touching down elsewhere or too fast, or hitting a trunk/crown/UAV, ends the episode as a failure.
    obs: pad_est (3) = last detected pad position in the body frame / pad_range, pad_known (1)  (+ the pad sensor's own pad, pad_seen)."""
    name = "land"

    def __init__(self, cfg: LandCfg | None = None):
        self.c = cfg or LandCfg()

    def bind(self, env):
        super().bind(env)
        _need(env, "pad", altitude=True, slide=True, no_ground_crash=True)
        E, D, dev = env.cfg.n_env, env.cfg.n_uav, env.cfg.device
        if D != 1:
            raise ValueError("LandTask is single-agent (n_uav = 1)")
        env.sim.pads = torch.zeros(E, 1, 3, device=dev)
        self.pool = spot_pool(env)
        self.tracker = PadTracker(env)
        z = lambda *s, dt=torch.float32: torch.zeros(*s, device=dev, dtype=dt)
        self.prev3, self.dist3, self.dh, self.agl = z(E, D), z(E, D), z(E, D), z(E, D)
        self._pv = z(E, D, 3)
        self._succ, self._touch, self._landed, self._crash, self._collided = (z(E, D, dt=torch.bool) for _ in range(5))
        self.touch_dist = z(E, D)                                  # horizontal distance to the pad at touchdown (for reports)
        self._range = env.sensor_cfg.pad_range

    def obs_spec(self):
        return {"pad_est": _spec((3,), -1.5, 1.5), "pad_known": _spec((1,), 0.0, 1.0)}

    def reset(self, mask):
        env, c = self.env, self.c
        sim, w, cfg = env.sim, env.sim.world, env.cfg
        E, D = cfg.n_env, cfg.n_uav
        m = mask
        pad = pick_spot(env, self.pool)
        start = sim.pos.clone()
        idx = m.nonzero().squeeze(1)
        if len(idx):                                                                  # only the envs being reset are searched
            n, lim, K = len(idx), cfg.size / 2 - 5.0, 12
            sw, ar = w.subset(idx), torch.arange(len(idx), device=cfg.device)
            pad_s, pool_s = pad[idx], self.pool[idx]
            st = torch.zeros(n, 3, device=cfg.device)
            done = torch.zeros(n, dtype=torch.bool, device=cfg.device)
            for _ in range(40):
                ang = sim._rand(n, K) * 2 * math.pi                                   # K candidate starts per env at once
                r = c.start_dist[0] + (c.start_dist[1] - c.start_dist[0]) * sim._rand(n, K)
                xy = pad_s[:, None, :2] + r[..., None] * torch.stack([ang.cos(), ang.sin()], -1)
                z = sw.ground(xy[..., 0], xy[..., 1])[0] + c.start_agl[0] + (c.start_agl[1] - c.start_agl[0]) * sim._rand(n, K)
                p = torch.cat([xy, z[..., None]], -1)
                trunk, crown = sw.clearance(xy[..., 0], xy[..., 1], z, margin=1.5)
                aim = (pad_s + torch.tensor([0.0, 0.0, 1.5], device=cfg.device))[:, None, :].expand(n, K, 3)
                good = (xy.abs() < lim).all(-1) & (trunk > 2.0) & (crown > 1.0) & segment_clear(env, p, aim, k=6, world=sw)
                new = good.any(1) & ~done
                st = torch.where(new[:, None], p[ar, good.float().argmax(1)], st)
                done |= new
                if done.all():
                    break
                pad_s = torch.where(done[:, None], pad_s, pick_spot(env, pool_s))     # a pad with no clear approach: take another spot
            else:
                raise RuntimeError("could not place the UAV in view of a pad; lower the tree density")
            pad[idx] = pad_s
            start[idx, 0] = st
        sim.pads = torch.where(m[:, None, None], pad[:, None, :], sim.pads)
        yaw = torch.atan2(pad[:, None, 1] - start[..., 1], pad[:, None, 0] - start[..., 0]) + (sim._rand(E, D) - 0.5) * 1.6   # facing the pad +-0.8 rad
        mm = m[:, None]
        sim.pos = torch.where(mm[..., None], start, sim.pos)
        sim.yaw = torch.where(mm, yaw, sim.yaw)
        sim.vel = torch.where(mm[..., None], torch.zeros_like(sim.vel), sim.vel)
        self.tracker.reset(m)
        self._succ, self._touch, self._landed, self._crash = (a & ~mm for a in (self._succ, self._touch, self._landed, self._crash))
        self._geometry()
        self.prev3 = torch.where(mm, self.dist3, self.prev3)
        self._pv = torch.where(mm[..., None], torch.zeros_like(self._pv), self._pv)

    def _geometry(self):
        sim = self.env.sim
        pad = sim.pads[:, 0][:, None, :]
        self.agl = sim.pos[..., 2] - sim.world.ground(sim.pos[..., 0], sim.pos[..., 1])[0]
        self.dh = (sim.pos[..., :2] - pad[..., :2]).norm(dim=-1)
        self.dist3 = (sim.pos - (pad + torch.tensor([0.0, 0.0, 0.3], device=pad.device))).norm(dim=-1)

    def observe(self):
        return {"pad_est": self.tracker.rel_body(self._range), "pad_known": self.tracker.known[..., None].float()}

    def update(self, collided, live):
        c = self.c
        self.tracker.update(live)
        self._geometry()
        touch = (self.agl < c.touch_agl) & live & ~collided
        hs, vs = self._pv[..., :2].norm(dim=-1), self._pv[..., 2].abs()
        good = touch & (self.dh < c.pad_r) & (hs < c.max_hspeed) & (vs < c.max_vspeed)
        self._landed, self._collided = good, collided
        self._touch = touch | collided
        self._crash = (touch & ~good) | collided
        self._succ |= good
        self.touch_dist = torch.where(touch, self.dh, self.touch_dist)
        self._vz = self.env.sim.vel[..., 2]
        self._pv = self.env.sim.vel.clone()

    def reward(self):
        c = self.c
        prog = self.prev3 - self.dist3
        self.prev3 = self.dist3
        too_fast = (-self._vz - c.max_vspeed).clamp(min=0) * (self.agl < 3.0)           # descending too fast near the ground
        return prog - 0.1 * too_fast + c.bonus * self._landed - c.crash * self._crash * (~self._landed) - c.time_penalty

    def terminated(self):
        return self._touch

    def success(self):
        return self._succ

    def markers(self):
        return {"pad": self.env.sim.pads[:, :1].expand(-1, self.env.cfg.n_uav, -1)}
