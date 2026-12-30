"""The landing task, built on the pad sensor (see Sensors._pad): a UAV starts at a random place in view of a pad and must touch down on it.

  LandTask   altitude_control + collision="slide" + crash_on_ground=False: a pad in view, land on it softly.

Pads are not part of the world: each episode draws a flat, tree-free, open-sky spot (`spot_pool` / `pick_spot`), so a policy cannot
memorise where pads are. Observations beyond the sensors are explicit (`obs_spec`). Rewards use privileged distances for shaping only.
"""
import math
from dataclasses import dataclass, field, replace

import torch

from .guidance import Guidance
from .sensors import SensorCfg, rot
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

    def __init__(self, env, team=False, ema_alpha=1.0, min_alpha=0.0):
        self.env, self.team, self.ema_alpha, self.min_alpha = env, team, float(ema_alpha), float(min_alpha)
        E, D, dev = env.cfg.n_env, env.cfg.n_uav, env.cfg.device
        self.est = torch.zeros(E, D, 3, device=dev)
        self.known = torch.zeros(E, D, dtype=torch.bool, device=dev)
        self.first = torch.zeros(E, D, dtype=torch.bool, device=dev)            # this step's first detection (per agent, or finder)
        self.count = torch.zeros(E, D, dtype=torch.float32, device=dev)

    def reset(self, mask):
        m = mask[:, None]
        self.est = torch.where(m[..., None], torch.zeros_like(self.est), self.est)
        self.known = self.known & ~m
        self.count = torch.where(m, torch.zeros_like(self.count), self.count)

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
            was_team = self.known[:, 0]
            new_cnt = self.count[:, 0] + any_seen.float()
            alpha = (1.0 / new_cnt.clamp(min=1.0)).clamp(min=self.min_alpha, max=self.ema_alpha)
            blended = torch.where(was_team[:, None], (1.0 - alpha[:, None]) * self.est[:, 0] + alpha[:, None] * mean, mean)
            team_est = torch.where(any_seen[:, None], blended, self.est[:, 0])
            team_known = was_team | any_seen
            self.est = team_est[:, None, :].expand_as(self.est).clone()
            self.known = team_known[:, None].expand_as(self.known).clone()
            self.count = new_cnt[:, None].expand_as(self.count).clone()
            self.first = seen & ~was                                             # the finder(s)
            self.team_first = (self.known & ~was)                                # everybody learns it this step
        else:
            new_cnt = self.count + seen.float()
            alpha = (1.0 / new_cnt.clamp(min=1.0)).clamp(min=self.min_alpha, max=self.ema_alpha)
            blended = torch.where(was[..., None], (1.0 - alpha[..., None]) * self.est + alpha[..., None] * new, new)
            self.est = torch.where(seen[..., None], blended, self.est)
            self.known = self.known | seen
            self.count = new_cnt
            self.first = self.known & ~was
            self.team_first = self.first

    def rel_body(self, scale):
        env = self.env
        rel = (self.est - env.sim.pos) * self.known[..., None]
        b = torch.einsum("edji,edj->edi", env.sens.R, rel) / scale
        return b.clamp(-1.5, 1.5)

    def rel_body_close(self, scale=5.0):
        env = self.env
        rel = (self.est - env.sim.pos) * self.known[..., None]
        b = torch.einsum("edji,edj->edi", env.sens.R, rel)
        return torch.tanh(b / scale)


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
# The one landing setup: experiments/missions.py (training, evaluation) and gym.make("UAVLand-v0") both build the env from these.
LAND_PHYSICS = dict(collision="slide", tau_att=0.18, tau_cmd=0.08, k_vel_i=1.0, action_slew=0.20, yaw_rate_max=0.75)       # Cfg overrides
LAND_SENSOR_CFG = replace(
    SensorCfg(),
    lidar2d_n=24,
    lidar2d_range=(0.15, 16.0),
    lidar3d_az=24,
    lidar3d_el=(-16.0, 12.0, 3),
    lidar3d_range=(0.15, 16.0),
    lidar3d_obstacles_only=True,
    lidar_dropout=0.0,
    ray_trees=64,
    ray_step=4.0,
)   # 3-ring ground-filtered 3D lidar (24x3=72 rays, -16/-2/+12 deg, 16 m): 15 deg azimuth for trunks, -16 deg descent, +12 deg crowns
LAND_ENV = dict(sensors=("pad", "lidar3d"), sensor_cfg=LAND_SENSOR_CFG, altitude_control=True, crash_on_ground=False)     # UAVEnv kwargs
LAND_EPISODE_S = 40.0


@dataclass
class LandCfg:
    start_dist: tuple = (8.0, 25.0)       # m, horizontal distance from the pad at the start
    start_agl: tuple = (8.0, 14.0)
    pad_r: float = 2.0
    touch_agl: float = 0.65               # below this height above ground the UAV has touched down (it rests at Cfg.min_clear = 0.5)
    max_hspeed: float = 1.2               # m/s, last control step before touchdown
    max_vspeed: float = 2.0
    bonus: float = 25.0
    center_bonus: float = 12.0
    soft_touch_bonus: float = 4.0
    crash: float = 12.0
    crash_tree_final: float = 22.0
    time_penalty: float = 0.04
    time_penalty_final: float = 0.015
    w_action_rate: float = 0.04
    w_action_rate_final: float = 0.14
    w_att_rate: float = 0.005
    w_att_rate_final: float = 0.030
    w_yaw_rate: float = 0.015
    w_yaw_rate_final: float = 0.080
    w_tilt: float = 0.040
    w_tilt_final: float = 0.220
    w_cruise_tilt_final: float = 0.040
    w_center_approach: float = 0.025
    w_center_approach_final: float = 0.100
    w_term_action_rate_final: float = 0.30
    w_term_att_rate_final: float = 0.12
    w_term_yaw_rate_final: float = 0.50
    w_term_yaw_cmd_final: float = 0.30
    w_term_vh_final: float = 0.12
    w_hspeed: float = 0.22
    w_hspeed_final: float = 0.40
    w_vspeed: float = 0.20
    w_vspeed_final: float = 0.45
    w_offpad_low: float = 0.06
    w_tree_clear: float = 0.25
    tree_trunk_margin: float = 2.2
    tree_crown_margin: float = 1.35
    pad_close_scale: float = 5.0
    hist_len: int = 2


class LandTask(Task):
    """A pad lies 8-25 m away in view (flat, open sky, clear line of sight); fly there and touch down on it softly.
    Success: touchdown within pad_r of its centre with horizontal speed < max_hspeed and vertical speed < max_vspeed.
    Touching down elsewhere or too fast, or hitting a trunk/crown/UAV, ends the episode as a failure.
    obs: pad_est (3) = last detected pad position in the body frame / pad_range, pad_known (1)  (+ the pad sensor's own pad, pad_seen)."""
    name = "land"
    multi = False                                   # TeamSurveyLandTask flies several UAVs

    def __init__(self, cfg: LandCfg | None = None):
        self.c = cfg or LandCfg()
        self._smooth_s = 0.0

    def set_progress(self, frac: float):
        """Two-stage curriculum: Phase 1 learns fast landing; Phase 2 (0.40 -> 0.85) ramps tree safety, soft flare & smoothness."""
        self._smooth_s = max(0.0, min(1.0, (float(frac) - 0.40) / 0.45))

    def bind(self, env):
        super().bind(env)
        _need(env, "pad", altitude=True, slide=True, no_ground_crash=True)
        E, D, dev = env.cfg.n_env, env.cfg.n_uav, env.cfg.device
        if D != 1 and not self.multi:
            raise ValueError("LandTask is single-agent (n_uav = 1)")
        env.sim.pads = torch.zeros(E, 1, 3, device=dev)
        self.pool = spot_pool(env)
        self.tracker = PadTracker(env)
        z = lambda *s, dt=torch.float32: torch.zeros(*s, device=dev, dtype=dt)
        self.prev3, self.dist3, self.dh, self.agl = z(E, D), z(E, D), z(E, D), z(E, D)
        self._trunk_c, self._crown_c = z(E, D), z(E, D)
        self._pv = z(E, D, 3)
        self._vh, self._vz = z(E, D), z(E, D)
        self.hist = z(E, D, self.c.hist_len, 10)
        self._prev_frame = z(E, D, 10)
        self._succ, self._touch, self._landed, self._crash, self._collided, self._bad_touch = (z(E, D, dt=torch.bool) for _ in range(6))
        self.touch_dist = z(E, D)                                  # horizontal distance to the pad at touchdown (for reports)
        self.touch_vh = z(E, D)                                    # horizontal speed at touchdown (m/s)
        self.touch_vz = z(E, D)                                    # vertical speed magnitude at touchdown (m/s)
        self._range = env.sensor_cfg.pad_range

    def obs_spec(self):
        return {
            "pad_est": _spec((3,), -1.5, 1.5),
            "pad_close": _spec((3,), -1.0, 1.0),
            "pad_known": _spec((1,), 0.0, 1.0),
            "prev_action": _spec((4,), -1.0, 1.0),
            "motion_hist": _spec((self.c.hist_len * 10,), -3.0, 3.0),
        }

    def reset(self, mask):
        sim, m = self.env.sim, mask
        pad, start, yaw = self._spawn(m)
        sim.pads = torch.where(m[:, None, None], pad[:, None, :], sim.pads)
        mm = m[:, None]
        sim.pos = torch.where(mm[..., None], start, sim.pos)
        sim.yaw = torch.where(mm, yaw, sim.yaw)
        sim.vel = torch.where(mm[..., None], torch.zeros_like(sim.vel), sim.vel)
        self.tracker.reset(m)
        self._succ, self._touch, self._landed, self._crash, self._bad_touch = (a & ~mm for a in (self._succ, self._touch, self._landed, self._crash, self._bad_touch))
        self._geometry()
        self.prev3 = torch.where(mm, self.dist3, self.prev3)
        self._pv = torch.where(mm[..., None], torch.zeros_like(self._pv), self._pv)
        self.hist = torch.where(mm[..., None, None], torch.zeros_like(self.hist), self.hist)
        self._prev_frame = torch.where(mm[..., None], self._kin_frame(), self._prev_frame)

    def _spawn(self, m):
        """New pad (E, 3), start positions (E, D, 3) and yaw (E, D) for the envs in `m` (reset keeps the other envs as they are).
        Here: the pad is 8-25 m away and in clear view of the UAV."""
        env, c = self.env, self.c
        sim, w, cfg = env.sim, env.sim.world, env.cfg
        E, D = cfg.n_env, cfg.n_uav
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
        yaw = torch.atan2(pad[:, None, 1] - start[..., 1], pad[:, None, 0] - start[..., 0]) + (sim._rand(E, D) - 0.5) * 1.6   # facing the pad +-0.8 rad
        return pad, start, yaw

    def _kin_frame(self):
        sim, env = self.env.sim, self.env
        vb = torch.cat([env.body_xy(sim.vel[..., :2]) / 10.0, sim.vel[..., 2:] / 5.0], -1)
        att = torch.stack([sim.pitch / 0.7, sim.roll / 0.7, sim.rates[..., 2] / 2.0], -1)
        return torch.cat([vb, att, env.last_action], -1).clamp(-3.0, 3.0)

    def _geometry(self):
        sim = self.env.sim
        pad = sim.pads[:, 0][:, None, :]
        self.agl = sim.pos[..., 2] - sim.world.ground(sim.pos[..., 0], sim.pos[..., 1])[0]
        self.dh = (sim.pos[..., :2] - pad[..., :2]).norm(dim=-1)
        self.dist3 = (sim.pos - (pad + torch.tensor([0.0, 0.0, 0.3], device=pad.device))).norm(dim=-1)
        self._trunk_c, self._crown_c = sim.world.clearance(sim.pos[..., 0], sim.pos[..., 1], sim.pos[..., 2])

    def observe(self):
        return {
            "pad_est": self.tracker.rel_body(self._range),
            "pad_close": self.tracker.rel_body_close(self.c.pad_close_scale),
            "pad_known": self.tracker.known[..., None].float(),
            "prev_action": self.env.last_action,
            "motion_hist": self.hist.flatten(2),
        }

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
        self._bad_touch |= (touch & ~good)
        self._succ |= good
        self.touch_dist = torch.where(touch, self.dh, self.touch_dist)
        self.touch_vh = torch.where(touch, hs, self.touch_vh)
        self.touch_vz = torch.where(touch, vs, self.touch_vz)
        self._vh = self.env.sim.vel[..., :2].norm(dim=-1)
        self._vz = self.env.sim.vel[..., 2]
        self._pv = self.env.sim.vel.clone()
        self.hist = torch.cat([self._prev_frame.unsqueeze(2), self.hist[:, :, :-1, :]], dim=2)
        self._prev_frame = self._kin_frame()

    def smooth_weight(self):
        """Per-agent weight for CAPS policy smoothness: relaxed near trees (agile dodging), strong in terminal landing zone."""
        obs_near = torch.maximum(((2.8 - self._trunk_c) / 2.2).clamp(0.0, 1.0), ((1.35 - self._crown_c) / 0.35).clamp(0.0, 1.0))
        term_zone = ((self.agl < 4.0) & (self.dh < 3.5)).float() * (1.0 - obs_near)
        s = self._smooth_s
        base = (0.35 + 0.15 * s) * (1.0 - 0.70 * obs_near) + 0.15 * obs_near
        return base + (0.65 + 1.50 * s) * term_zone

    def reward(self):
        c, env, s = self.c, self.env, self._smooth_s
        lerp = lambda a, b: a + s * (b - a)
        prog = self.prev3 - self.dist3
        self.prev3 = self.dist3
        # Phase 1 keeps standard touchdown speed guard; Phase 2 smoothly activates altitude-dependent soft flare funnel (4.5 m -> touch_agl)
        near_g = (self.agl < 3.0).float()
        too_fast_v_base = (-self._vz - c.max_vspeed).clamp(min=0.0, max=3.0) * near_g
        too_fast_h_base = (self._vh - c.max_hspeed).clamp(min=0.0, max=4.0) * near_g
        z_frac = ((self.agl - c.touch_agl) / max(4.5 - c.touch_agl, 0.5)).clamp(0.0, 1.0)
        vz_cap = 0.75 + 1.85 * z_frac                                          # 2.6 m/s at 4.5 m -> 0.75 m/s at touchdown
        vh_cap = 0.55 + 2.65 * z_frac                                          # 3.2 m/s at 4.5 m -> 0.55 m/s at touchdown
        funnel_v = (-self._vz - vz_cap).clamp(min=0.0, max=3.0) * (self.agl < 4.5).float()
        funnel_h = (self._vh - vh_cap).clamp(min=0.0, max=4.0) * ((self.agl < 4.5) & (self.dh < 5.0)).float()
        offpad_low = (2.5 - self.agl).clamp(min=0.0) * (self.dh > c.pad_r).float()
        center_funnel = self.dh.clamp(max=4.0) * ((4.0 - self.agl).clamp(min=0.0) / 4.0)
        # Non-saturating convex obstacle barrier (normalized to exact contact boundary for both trunk and crown)
        trunk_span = max(c.tree_trunk_margin - env.cfg.uav_r, 0.2)
        crown_span = max(c.tree_crown_margin - 1.0, 0.1)
        u_trunk = ((c.tree_trunk_margin - self._trunk_c) / trunk_span).clamp(min=0.0, max=1.5)
        u_crown = ((c.tree_crown_margin - self._crown_c) / crown_span).clamp(min=0.0, max=1.5)
        tree_pen = (u_trunk + 2.0 * u_trunk.pow(2)) + (u_crown + 2.0 * u_crown.pow(2))
        # Obstacle-aware & phase-aware smoothness modulation: relax cruise smoothness near trees, tighten in landing zone
        obs_near = torch.maximum(((2.8 - self._trunk_c) / 2.2).clamp(0.0, 1.0), ((1.35 - self._crown_c) / 0.35).clamp(0.0, 1.0))
        free_w = 1.0 - 0.85 * obs_near
        term_zone = ((self.agl < 4.0) & (self.dh < 3.5)).float() * (1.0 - obs_near)
        on_pad_zone = ((self.agl < 3.5) & (self.dh < 1.0)).float() * (1.0 - obs_near)
        da = (env.raw_action - env.prev_action).pow(2).sum(dim=-1).clamp(max=4.0) * (env.steps > 0)[:, None].float()
        att_rate = env.sim.rates[..., :2].pow(2).sum(dim=-1).clamp(max=4.0)
        yaw_pen = env.sim.rates[..., 2].pow(2).clamp(max=4.0)
        yaw_cmd2 = env.raw_action[..., 2].pow(2) * term_zone
        vh_term2 = self._vh.pow(2).clamp(max=4.0) * on_pad_zone
        tilt2 = env.sim.pitch.pow(2) + env.sim.roll.pow(2)
        near_pad = ((self.agl < 3.5) & (self.dh < 3.5)).float()
        tilt_pen = tilt2 * near_pad
        center = (0.5 * (1.0 - self.dh / c.pad_r).clamp(min=0.0) + 0.5 * torch.exp(-self.dh / 0.35)) * self._landed.float()
        soft_touch = (1.0 - self.touch_vz / c.max_vspeed).clamp(min=0.0) * (1.0 - self.touch_vh / c.max_hspeed).clamp(min=0.0) * self._landed.float()
        crash_pen = torch.where(self._collided, torch.full_like(prog, lerp(c.crash, c.crash_tree_final)), torch.full_like(prog, c.crash))
        return (
            prog
            - c.w_vspeed * too_fast_v_base
            - (s * c.w_vspeed_final) * funnel_v
            - c.w_hspeed * too_fast_h_base
            - (s * c.w_hspeed_final) * funnel_h
            - c.w_offpad_low * offpad_low
            - lerp(c.w_center_approach, c.w_center_approach_final) * center_funnel
            - (lerp(c.w_action_rate, c.w_action_rate_final) * free_w + s * c.w_term_action_rate_final * term_zone) * da
            - (lerp(c.w_att_rate, c.w_att_rate_final) * free_w + s * c.w_term_att_rate_final * term_zone) * att_rate
            - (lerp(c.w_yaw_rate, c.w_yaw_rate_final) * free_w + s * c.w_term_yaw_rate_final * term_zone) * yaw_pen
            - (s * c.w_term_yaw_cmd_final) * yaw_cmd2
            - (s * c.w_term_vh_final) * vh_term2
            - lerp(c.w_tilt, c.w_tilt_final) * tilt_pen
            - (s * c.w_cruise_tilt_final * free_w) * tilt2
            - c.w_tree_clear * tree_pen
            + c.bonus * self._landed
            + c.center_bonus * center
            + c.soft_touch_bonus * soft_touch
            - crash_pen * self._crash * (~self._landed)
            - lerp(c.time_penalty, c.time_penalty_final)
        )

    def terminated(self):
        return self._touch

    def success(self):
        return self._succ

    def markers(self):
        return {"pad": self.env.sim.pads[:, :1].expand(-1, self.env.cfg.n_uav, -1)}


# ------------------------------------------------------------------ survey, then land
SURVEY_PHYSICS = {**LAND_PHYSICS, "cruise_agl": (25.0, 30.0)}       # starts above the canopy, as far from the pad as the world allows
SURVEY_EPISODE_S = 180.0


@dataclass
class SurveyLandCfg(LandCfg):
    grid: int = 20                        # coverage grid: grid x grid cells over the domain
    min_pad_dist: float = 55.0            # m, the pad is at least this far from the start (when the world has such a spot)
    cover_gain: float = 0.3               # per newly surveyed cell, only while the pad is still unknown
    found_bonus: float = 5.0              # once, when the pad is first detected


class SurveyLandTask(LandTask):
    """LandTask with the pad **out of sight**: the UAV starts above the canopy (Cfg.cruise_agl 25-30 m), at least `min_pad_dist` m from a pad
    whose position it does not know, so it must survey the area (coverage), detect the pad with the forward-down pad sensor, fly to it and land
    exactly as in LandTask (same success test, same terminal-landing reward). Needs altitude_control (the UAV owns its altitude).
    A cell counts as surveyed when its centre lies in the pad sensor's cone (`Sensors.pad_footprint`, no occlusion), the same cone the detector uses.
    obs: LandTask's + pos (2) own x, y / half-domain; heading (2) cos/sin yaw; visited (grid^2) the surveyed cells (the UAV's own memory of the map).
    reward: LandTask's + cover_gain per new cell + found_bonus at the first detection. Until the pad is known the progress-to-pad term is zeroed
    (it would pay for knowing where an unseen pad is)."""
    name = "survey_land"

    def __init__(self, cfg: SurveyLandCfg | None = None):
        super().__init__(cfg or SurveyLandCfg())

    def bind(self, env):
        super().bind(env)
        E, D, dev, g = env.cfg.n_env, env.cfg.n_uav, env.cfg.device, self.c.grid
        ax = (torch.arange(g, device=dev) + 0.5) / g * env.cfg.size - env.cfg.size / 2
        xy = torch.stack(torch.meshgrid(ax, ax, indexing="xy"), -1).reshape(1, g * g, 2).expand(E, -1, -1)      # cell centres, row = y, col = x
        self.cells = torch.cat([xy, env.sim.world.ground(xy[..., 0], xy[..., 1])[0][..., None]], -1)            # (E, g^2, 3) on the ground
        self.visited = torch.zeros(E, g, g, dtype=torch.bool, device=dev)
        self.new_cells = torch.zeros(E, D, device=dev)
        self._was_known = torch.zeros(E, D, dtype=torch.bool, device=dev)
        self._found = torch.zeros(E, D, dtype=torch.bool, device=dev)
        self.found_step = torch.full((E, D), -1, device=dev, dtype=torch.long)

    def obs_spec(self):
        return {**super().obs_spec(), "pos": _spec((2,), -1.0, 1.0), "heading": _spec((2,), -1.0, 1.0), "visited": _spec((self.c.grid ** 2,), 0.0, 1.0)}

    def _spawn(self, m):
        sim = self.env.sim                                                    # sim.reset already placed the UAV (random spot, cruise altitude)
        pad = pick_spot(self.env, self.pool, avoid=sim.pos[:, 0, :2], avoid_dist=self.c.min_pad_dist)
        return pad, sim.pos.clone(), sim.yaw.clone()

    def _footprint(self):
        """(E, D, g, g) bool: cells inside the pad-sensor cone right now."""
        sim, g = self.env.sim, self.c.grid
        self.env.sens.R = rot(sim.yaw, sim.pitch, sim.roll)                   # the sensors refresh R later; the cone needs the present heading
        return self.env.sens.pad_footprint(self.cells).reshape(sim.pos.shape[0], sim.pos.shape[1], g, g)

    def reset(self, mask):
        super().reset(mask)
        mm = mask[:, None]
        self.visited = self.visited & ~mask[:, None, None]
        self._was_known, self._found = self._was_known & ~mm, self._found & ~mm
        self.found_step = torch.where(mm, torch.full_like(self.found_step, -1), self.found_step)
        self.visited = self.visited | (self._footprint() & mask[:, None, None, None]).any(1)      # the start pose already surveys what is under the UAV

    def observe(self):
        env = self.env
        o = super().observe()
        o["pos"] = (env.sim.pos[..., :2] / (env.cfg.size / 2)).clamp(-1, 1)
        o["heading"] = torch.stack([torch.cos(env.sim.yaw), torch.sin(env.sim.yaw)], -1)
        o["visited"] = self.visited.float().flatten(1)[:, None, :].expand(-1, env.cfg.n_uav, -1)
        return o

    def update(self, collided, live):
        self._was_known = self.tracker.known.clone()
        fp = self._footprint() & live[..., None, None]
        self.new_cells = (fp & ~self.visited[:, None]).flatten(2).sum(-1).float()
        self.visited = self.visited | fp.any(1)
        super().update(collided, live)
        self._found = self.tracker.known & ~self._was_known
        self.found_step = torch.where(self._found & (self.found_step < 0), self.env.steps[:, None].expand_as(self.found_step), self.found_step)

    def reward(self):
        c, unknown = self.c, ~self._was_known
        self.prev3 = torch.where(unknown, self.dist3, self.prev3)             # progress to an unseen pad is not rewarded
        return super().reward() + c.cover_gain * self.new_cells * unknown + c.found_bonus * self._found


# ------------------------------------------------------------------ team: survey together, all land
TEAM_N_UAV = 3


@dataclass
class TeamSurveyLandCfg(SurveyLandCfg):
    comm_range: float = 60.0              # m horizontal; UAVs closer than this hear each other. 0 = no communication (ablation)
    team_bonus: float = 20.0              # when the last UAV lands and all have landed; only UAVs still flying on that step can be paid
    near_dist: float = 1.5                # m, centre distance to a teammate below which w_near applies
    w_near: float = 0.3
    w_nose: float = 0.10                  # nose-forward flight: weight on 1 - cos(nose, velocity) beyond nose_free, faded in above nose_min_speed
    nose_free: float = 0.13               # no penalty within 30 deg of the nose (dodging)
    nose_min_speed: float = 1.5           # m/s, below this a UAV may move in any direction (final alignment over the pad)


class TeamSurveyLandTask(SurveyLandTask):
    """SurveyLandTask for n_uav >= 2 UAVs released at different places, with one shared pad. Success is per UAV (the LandTask test); the team
    succeeds when all succeed. A landed UAV stays where it is (finished agents hover) and hitting it is a collision.
    Communication is range limited (TeamSurveyLandCfg.comm_range), one hop per control step: heard teammates merge their coverage maps (OR),
    hand over the pad position to those who do not know it, and are seen in `others`. Nothing else is shared.
    Each UAV has its own map (`belief`) and pad estimate. `visited` (E, g, g) is what the team really covered: it pays the cover reward
    (only cells new to the TEAM, so re-scanning a teammate's area earns nothing) and is never observed.
    obs: SurveyLandTask's (`visited` = own map) + others (4 (D-1)): per teammate body-frame x, y, height difference / 100 m, heard flag;
    and the UAV's own memory and plan (uavsim/guidance.py): free_dist (96), search_goal (3), terrain (3), plan (4).
    reward: SurveyLandTask's, with found_bonus paid once, at the team's first detection, to the finder + team_bonus - w_near closeness
    - w_nose for cruising off the nose. LandTask's yaw-rate penalty applies in full while searching too: no spinning to search."""
    name = "team_survey_land"
    multi = True

    def __init__(self, cfg: TeamSurveyLandCfg | None = None):
        super().__init__(cfg or TeamSurveyLandCfg())

    def bind(self, env):
        super().bind(env)
        E, D, dev, g = env.cfg.n_env, env.cfg.n_uav, env.cfg.device, self.c.grid
        if D < 2:
            raise ValueError("TeamSurveyLandTask needs n_uav >= 2 (use SurveyLandTask for one UAV)")
        self.belief = torch.zeros(E, D, g, g, dtype=torch.bool, device=dev)
        self.seen_by = torch.zeros(E, D, g, g, dtype=torch.bool, device=dev)
        self.links = torch.zeros(E, D, D, dtype=torch.bool, device=dev)
        self.any_found = torch.zeros(E, dtype=torch.bool, device=dev)
        self._team_first = torch.zeros(E, dtype=torch.bool, device=dev)
        self.guide = Guidance(env, self)

    def obs_spec(self):
        return {**super().obs_spec(), "others": _spec((4 * (self.env.cfg.n_uav - 1),), -1.5, 1.5), **self.guide.obs_spec(_spec)}

    def _spawn(self, m):
        """A pad at least min_pad_dist from EVERY UAV; when the world has none, the pool spot whose nearest UAV is farthest."""
        sim, pool = self.env.sim, self.pool
        near = (pool[:, :, None, :2] - sim.pos[:, None, :, :2]).norm(dim=-1).amin(-1)      # (E, n) distance to the nearest UAV
        score = torch.where(near >= self.c.min_pad_dist, 1e4 + sim._rand(*near.shape), near)
        pad = pool[torch.arange(pool.shape[0], device=pool.device), score.argmax(1)]
        return pad, sim.pos.clone(), sim.yaw.clone()

    def reset(self, mask):
        super().reset(mask)
        m4 = mask[:, None, None, None]
        fp = self._footprint() & m4
        self.belief, self.seen_by = (self.belief & ~m4) | fp, (self.seen_by & ~m4) | fp
        self.any_found, self._team_first = self.any_found & ~mask, self._team_first & ~mask
        self.links = self._links()
        self.guide.reset(mask, self.agl)

    def _links(self):
        pos = self.env.sim.pos[..., :2]
        eye = torch.eye(pos.shape[1], dtype=torch.bool, device=pos.device)
        return ((pos[:, :, None] - pos[:, None]).norm(dim=-1) < self.c.comm_range) & ~eye

    def _share(self):
        """Take over what the heard teammates knew at the start of this exchange (maps; the pad position if we have none)."""
        tr, A = self.tracker, self.links
        self.belief = self.belief | (A[..., None, None] & self.belief[:, None]).any(2)
        w = (A & tr.known[:, None, :]).float()
        est = torch.einsum("eij,ejk->eik", w, tr.est) / w.sum(-1, keepdim=True).clamp(min=1.0)
        take = (w.sum(-1) > 0) & ~tr.known
        tr.est = torch.where(take[..., None], est, tr.est)
        tr.known = tr.known | take

    def update(self, collided, live):
        super().update(collided, live)                  # own cone, own detection, landing; new_cells is relative to the team's `visited`
        fp = self._footprint() & live[..., None, None]
        self.belief, self.seen_by = self.belief | fp, self.seen_by | fp
        first = self._found.any(1)
        self._team_first = first & ~self.any_found
        self.any_found = self.any_found | first
        self.links = self._links()
        self._share()
        self.guide.update(self.agl)

    def reward(self):
        c, pos = self.c, self.env.sim.pos
        finder = (self._found & self._team_first[:, None]).float()
        done = (self._succ.all(1) & self._landed.any(1))[:, None].float()
        d = (pos[:, :, None] - pos[:, None]).norm(dim=-1)
        d = d + torch.eye(d.shape[-1], device=d.device) * 1e3
        # Fly nose first, as a real multirotor with a forward camera does: sliding sideways or backwards at cruise speed is penalised
        ahead = self.env.body_xy(self.env.sim.vel[..., :2])[..., 0] / self._vh.clamp(min=0.1)                   # cos(angle between nose and velocity)
        nose_pen = (1.0 - ahead - c.nose_free).clamp(min=0.0) * ((self._vh - c.nose_min_speed) / 1.0).clamp(0.0, 1.0)
        return (super().reward() - c.w_nose * nose_pen - c.found_bonus * self._found.float() + c.found_bonus * finder
                + c.team_bonus * done - c.w_near * (c.near_dist - d.amin(-1)).clamp(min=0.0))

    def observe(self):
        env, o = self.env, super().observe()
        o["visited"] = self.belief.float().flatten(2)
        rel = env.sim.pos[:, None] - env.sim.pos[:, :, None]                    # (E, D, D, 3): other - self, world frame
        co, si = torch.cos(env.sim.yaw)[..., None], torch.sin(env.sim.yaw)[..., None]
        body = torch.stack([co * rel[..., 0] + si * rel[..., 1], -si * rel[..., 0] + co * rel[..., 1], rel[..., 2]], -1) / 100.0
        hear = self.links[..., None].float()
        feat = torch.cat([body * hear, hear], -1)                               # (E, D, D, 4)
        off = ~torch.eye(env.cfg.n_uav, dtype=torch.bool, device=feat.device)
        o["others"] = feat[:, off].reshape(feat.shape[0], env.cfg.n_uav, -1).clamp(-1.5, 1.5)
        o.update(self.guide.observe())
        return o

    def overlap(self):
        """(E,) fraction of the UAVs' first visits that were redundant: 1 - |union| / sum_i |cells UAV i surveyed|."""
        tot = self.seen_by.flatten(1).sum(-1).float()
        return 1.0 - self.visited.flatten(1).sum(-1).float() / tot.clamp(min=1.0)

    def link_rate(self):
        """(E,) fraction of the directed UAV pairs that could hear each other at the last step."""
        D = self.env.cfg.n_uav
        return self.links.float().sum((1, 2)) / (D * (D - 1))
