"""Mission tasks built on the pad sensor (see Sensors._pad): landing, searching for a landing pad alone and as a team, and pursuit-evasion.
All are `Task`s (task.py): the sim, sensors and collision flags stay task-agnostic.

  LandTask         altitude_control + collision="slide" + crash_on_ground=False: a pad in view, land on it softly.
  FindPadTask      survey above the canopy (cruise_agl 25-30 m) until the pad is detected, then fly to it.
  TeamFindPadTask  the same with several UAVs: shared coverage map; the first detection is broadcast to everybody.
  PursuitTask      two UAVs, uav_0 chases uav_1 (which is slower); capture = within capture_r.

Pads are not part of the world: each task draws a flat, tree-free, open-sky spot per episode (`flat_free_spots`), so a policy cannot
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


# ------------------------------------------------------------------ search
@dataclass
class CommCfg:
    """Who hears whom, per control step, between the UAVs of one env (A[i, j] = i receives from j).
      none     nobody: every UAV works from its own detections and its own map
      oracle   everybody hears everybody at any distance (an upper bound, not a realistic radio)
      range    j is heard iff it is within `range` m; maps and a detected pad position are merged between neighbours (a fixed protocol)
      learned  as `range`, but nothing is merged automatically: every UAV sends `msg_dim` numbers (extra action channels, squashed by
               tanh) and hears the mean of its neighbours' messages. Whatever the team needs to share has to be encoded by the policy.
    `drop` is the probability that a directed link fails in a given step. Positions of neighbours in range are always observed (`others`)."""
    mode: str = "range"
    range: float = 60.0
    drop: float = 0.0
    msg_dim: int = 4


@dataclass
class FindCfg:
    grid: int = 20                        # coverage grid: grid x grid cells over the domain
    min_pad_dist: float = 55.0            # m from the centroid of the start(s)
    reach_r: float = 5.0                  # m horizontal: close enough to the detected pad
    cover_gain: float = 0.3               # per newly surveyed cell
    own_share: float = 0.5                # cover reward = own_share * cells this UAV added + (1 - own_share) * cells the team added
    found_bonus: float = 5.0              # to everybody when the team first detects the pad
    finder_bonus: float = 2.0             # extra to the UAV that detects it (teams only)
    reach_bonus: float = 20.0
    time_penalty: float = 0.005
    heading: bool = True                  # observe (cos yaw, sin yaw): the map and `pos` are in the world frame but the commands are in the body frame
    comm: CommCfg = field(default_factory=CommCfg)


class FindPadTask(Task):
    """Survey the domain until the pad is detected (pad sensor: forward-down cone, range 40 m), then fly to it; D >= 1 UAVs.
    A cell counts as surveyed when its centre lies in the pad sensor's cone of some UAV (`Sensors.pad_footprint`: the same cone and range
    the detector uses, without occlusion), so the coverage reward cannot disagree with what the sensor can see. Success (per UAV): within
    reach_r (horizontal) of the pad after knowing where it is. Works at cruise_agl 25-30 m (above the canopy).
    Two layers of knowledge: `truth` (cells surveyed by anybody: reward, metrics) and a `belief` map per UAV (what that UAV knows: its own
    cells plus what the comm links brought, see CommCfg). The pad position is likewise per UAV (own detection, or received).
    obs: pos (2) own x, y / half-domain; heading (2) cos/sin of the yaw (FindCfg.heading); visited (grid^2) own belief map; pad_est (3), pad_known (1); with D > 1 also others (3 (D-1)):
    for every other UAV in the body frame / 100 m and an in-range flag (zeros out of range); with learned comm also msg (msg_dim).
    reward: cover reward (see FindCfg) + found_bonus at the team's first detection (+ finder_bonus to the finder) + progress towards the
    UAV's own pad estimate + reach_bonus - time_penalty."""
    name = "find_pad"

    def __init__(self, cfg: FindCfg | None = None):
        self.c = cfg or FindCfg()

    def bind(self, env):
        super().bind(env)
        _need(env, "pad", altitude=False)
        E, D, dev = env.cfg.n_env, env.cfg.n_uav, env.cfg.device
        c, g = self.c, self.c.grid
        if c.comm.mode not in ("none", "oracle", "range", "learned"):
            raise ValueError(f"CommCfg.mode must be none, oracle, range or learned, got {c.comm.mode!r}")
        self.msg_dim = c.comm.msg_dim if (c.comm.mode == "learned" and D > 1) else 0
        env.sim.pads = torch.zeros(E, 1, 3, device=dev)
        self.pool = spot_pool(env)
        self.tracker = PadTracker(env)                                    # own detections only; sharing goes through the links below
        ax = (torch.arange(g, device=dev) + 0.5) / g * env.cfg.size - env.cfg.size / 2
        xy = torch.stack(torch.meshgrid(ax, ax, indexing="xy"), -1).reshape(1, g * g, 2).expand(E, -1, -1)   # cell centres, row = y, col = x
        self.cells = torch.cat([xy, env.sim.world.ground(xy[..., 0], xy[..., 1])[0][..., None]], -1)       # (E, g^2, 3) on the ground
        self.truth = torch.zeros(E, g, g, dtype=torch.bool, device=dev)
        self.seen_by = torch.zeros(E, D, g, g, dtype=torch.bool, device=dev)
        self.belief = torch.zeros(E, D, g, g, dtype=torch.bool, device=dev)
        self.links = torch.zeros(E, D, D, dtype=torch.bool, device=dev)
        self._msg = torch.zeros(E, D, self.msg_dim, device=dev)
        self.any_found = torch.zeros(E, dtype=torch.bool, device=dev)
        self.ablate_msg = None                                            # None | "zero" | "shuffle": evaluation-time cut of the received messages
        z = lambda *s, dt=torch.float32: torch.zeros(*s, device=dev, dtype=dt)
        self.dh, self.prev_dh, self.own_new, self.team_new = z(E, D), z(E, D), z(E, D), z(E, 1)
        self._succ, self._reached, self._found = z(E, D, dt=torch.bool), z(E, D, dt=torch.bool), z(E, D, dt=torch.bool)
        self._was_known, self._global_first = z(E, D, dt=torch.bool), z(E, 1, dt=torch.bool)
        self.found_step = torch.full((E, D), -1, device=dev, dtype=torch.long)
        self.reach_step = torch.full((E, D), -1, device=dev, dtype=torch.long)
        self._range = env.sensor_cfg.pad_range

    @property
    def visited(self):                                                    # (E, g, g) cells surveyed by anybody (the team's true coverage)
        return self.truth

    def overlap(self):
        """(E,) fraction of the UAVs' first visits that were redundant: 1 - |union| / sum_i |cells UAV i surveyed|. 0 for one UAV."""
        tot = self.seen_by.flatten(1).sum(-1).float()
        return 1.0 - self.truth.flatten(1).sum(-1).float() / tot.clamp(min=1.0)

    def link_rate(self):
        """(E,) fraction of the directed UAV pairs that could hear each other at the last step."""
        D = self.env.cfg.n_uav
        return self.links.float().sum((1, 2)) / max(D * (D - 1), 1)

    def obs_spec(self):
        g, D = self.c.grid, self.env.cfg.n_uav
        s = {"pos": _spec((2,), -1.0, 1.0), "visited": _spec((g * g,), 0.0, 1.0),
             "pad_est": _spec((3,), -1.5, 1.5), "pad_known": _spec((1,), 0.0, 1.0)}
        if self.c.heading:
            s["heading"] = _spec((2,), -1.0, 1.0)
        if D > 1:
            s["others"] = _spec((3 * (D - 1),), -1.5, 1.5)
        if self.msg_dim:
            s["msg"] = _spec((self.msg_dim,), -1.0, 1.0)
        return s

    def message(self, msg):
        self._msg = torch.tanh(msg)

    # ---- geometry / links
    def _footprint(self):
        """(E, D, g, g) bool: cells inside each UAV's pad-sensor cone right now."""
        sim, g = self.env.sim, self.c.grid
        self.env.sens.R = rot(sim.yaw, sim.pitch, sim.roll)                # the sensors refresh R later; the cone needs the present heading
        return self.env.sens.pad_footprint(self.cells).reshape(sim.pos.shape[0], sim.pos.shape[1], g, g)

    def _links(self):
        env, cc = self.env, self.c.comm
        E, D = env.cfg.n_env, env.cfg.n_uav
        if D == 1 or cc.mode == "none":
            return torch.zeros(E, D, D, dtype=torch.bool, device=env.cfg.device)
        eye = torch.eye(D, dtype=torch.bool, device=env.cfg.device)
        if cc.mode == "oracle":
            A = (~eye).expand(E, D, D).clone()
        else:
            pos = env.sim.pos[..., :2]
            A = ((pos[:, :, None] - pos[:, None]).norm(dim=-1) < cc.range) & ~eye
        if cc.drop > 0:
            A &= env.sim._rand(E, D, D) >= cc.drop
        return A

    def _share(self, A):
        """Merge what the neighbours know (maps; a pad position for those who do not know it) one hop per step. Fixed protocol: oracle/range."""
        tr = self.tracker
        self.belief |= (A[..., None, None] & self.belief[:, None]).any(2)
        w = (A & tr.known[:, None, :]).float()
        heard = w.sum(-1) > 0
        est = torch.einsum("eij,ejk->eik", w, tr.est) / w.sum(-1, keepdim=True).clamp(min=1.0)
        take = heard & ~tr.known
        tr.est = torch.where(take[..., None], est, tr.est)
        tr.known = tr.known | take

    # ---- task API
    def reset(self, mask):
        env, sim, c = self.env, self.env.sim, self.c
        m = mask
        pad = pick_spot(env, self.pool, avoid=sim.pos[..., :2].mean(1), avoid_dist=c.min_pad_dist)
        sim.pads = torch.where(m[:, None, None], pad[:, None, :], sim.pads)
        self.tracker.reset(m)
        m4 = m[:, None, None, None]
        self.truth = self.truth & ~m[:, None, None]
        self.seen_by, self.belief = self.seen_by & ~m4, self.belief & ~m4
        self.any_found = self.any_found & ~m
        fp = self._footprint() & m4                                       # the start pose already surveys what is under the UAVs
        self.truth = self.truth | fp.any(1)
        self.seen_by, self.belief = self.seen_by | fp, self.belief | fp
        self.links = self._links()
        mm = m[:, None]
        self._succ, self._reached, self._found = (a & ~mm for a in (self._succ, self._reached, self._found))
        self.found_step = torch.where(mm, torch.full_like(self.found_step, -1), self.found_step)
        self.reach_step = torch.where(mm, torch.full_like(self.reach_step, -1), self.reach_step)
        self._msg = self._msg * ~mm[..., None]
        self._dh()
        self.prev_dh = torch.where(mm, self.dh, self.prev_dh)

    def _dh(self):
        sim = self.env.sim
        self.dh = (sim.pos[..., :2] - self.tracker.est[..., :2]).norm(dim=-1)        # to the ESTIMATE: that is all the agent can steer to

    def observe(self):
        env, D = self.env, self.env.cfg.n_uav
        o = {"pos": (env.sim.pos[..., :2] / (env.cfg.size / 2)).clamp(-1, 1),
             "visited": self.belief.float().flatten(2),
             "pad_est": self.tracker.rel_body(self._range), "pad_known": self.tracker.known[..., None].float()}
        if self.c.heading:
            o["heading"] = torch.stack([torch.cos(env.sim.yaw), torch.sin(env.sim.yaw)], -1)
        if D > 1:
            rel = env.sim.pos[:, None, :, :2] - env.sim.pos[:, :, None, :2]               # (E, D, D, 2): other - self, world frame
            c, s = torch.cos(env.sim.yaw)[..., None], torch.sin(env.sim.yaw)[..., None]
            body = torch.stack([c * rel[..., 0] + s * rel[..., 1], -s * rel[..., 0] + c * rel[..., 1]], -1) / 100.0
            hear = self.links[..., None].float()                                           # only neighbours that are heard are seen
            feat = torch.cat([body * hear, hear], -1)                                      # (E, D, D, 3)
            off = ~torch.eye(D, dtype=torch.bool, device=feat.device)
            o["others"] = feat[:, off].reshape(feat.shape[0], D, -1).clamp(-1.5, 1.5)
        if self.msg_dim:
            A = self.links.float()
            o["msg"] = torch.einsum("eij,ejk->eik", A, self._msg) / A.sum(-1, keepdim=True).clamp(min=1.0)
            if self.ablate_msg == "zero":                                   # the channel is cut: nothing arrives
                o["msg"] = torch.zeros_like(o["msg"])
            elif self.ablate_msg == "shuffle":                              # messages of ANOTHER env arrive: same statistics, no information about this one
                o["msg"] = o["msg"].roll(1, dims=0)
        return o

    def update(self, collided, live):
        c = self.c
        self._was_known = self.tracker.known.clone()
        fp = self._footprint() & live[..., None, None]
        self.own_new = (fp & ~self.seen_by).flatten(2).sum(-1).float()
        self.team_new = (fp.any(1) & ~self.truth).flatten(1).sum(-1).float()[:, None]
        self.truth = self.truth | fp.any(1)
        self.seen_by = self.seen_by | fp
        self.belief = self.belief | fp
        self.tracker.update(live)                                         # own detections: first/known/est
        self._found = self.tracker.first & live
        self._global_first = (self._found.any(1) & ~self.any_found)[:, None]
        self.any_found = self.any_found | self._found.any(1)
        self.links = self._links()
        if c.comm.mode in ("oracle", "range") and self.env.cfg.n_uav > 1:
            self._share(self.links)
        self._dh()
        reached = self.tracker.known & (self.dh < c.reach_r) & live & ~collided
        self._reached = reached
        self._succ |= reached
        step = self.env.steps[:, None].expand_as(self.found_step)
        self.found_step = torch.where(self._found & (self.found_step < 0), step, self.found_step)
        self.reach_step = torch.where(reached & (self.reach_step < 0), step, self.reach_step)

    def reward(self):
        c = self.c
        prog = torch.where(self._was_known & self.tracker.known, self.prev_dh - self.dh, torch.zeros_like(self.dh))
        self.prev_dh = self.dh
        cover = c.cover_gain * (c.own_share * self.own_new + (1.0 - c.own_share) * self.team_new)
        finder = c.finder_bonus * self._found.float() if self.env.cfg.n_uav > 1 else 0.0
        return cover + c.found_bonus * self._global_first.float() + finder + prog + c.reach_bonus * self._reached - c.time_penalty

    def terminated(self):
        return self._reached

    def success(self):
        return self._succ

    def markers(self):
        return {"pad": self.env.sim.pads[:, :1].expand(-1, self.env.cfg.n_uav, -1)}


class TeamFindPadTask(FindPadTask):
    """FindPadTask for several UAVs released at different places. The default comm is `CommCfg()` (range 60 m, maps and the pad position
    merged between neighbours); pass FindCfg(comm=CommCfg("none" | "oracle" | "learned")) for the other rungs of the ladder.
    Each UAV that reaches the pad stops (terminated for it); the episode ends when all arrived or time is out."""
    name = "team_find_pad"


# ------------------------------------------------------------------ pursuit
@dataclass
class PursuitCfg:
    capture_r: float = 4.0
    start_dist: tuple = (25.0, 60.0)
    evader_speed: float = 0.75            # the evader's commands are scaled by this: the pursuer is 33% faster
    capture_bonus: float = 20.0
    crash: float = 10.0
    time_penalty: float = 0.01
    survive: float = 0.02


class PursuitTask(Task):
    """Two UAVs above the canopy (Cfg(n_uav=2, cruise_agl=(25, 30)), 2D mode): uav_0 pursues, uav_1 evades. Capture = 3D distance < capture_r,
    which ends the episode for both. The evader's commands are scaled by evader_speed, so it must use the domain edges and its turns.
    obs (per agent, symmetric): opp (5) = opponent position relative to me in my body frame / 100 m (2), relative velocity in my body frame / (2 v_max) (2),
    distance / 100 (1);  pos (2) = my x, y / half-domain.
    reward pursuer: metres closed this step + capture_bonus - time_penalty.  evader: metres opened + survive per step - capture_bonus on capture.
    Both lose `crash` on any collision."""
    name = "pursuit"

    def __init__(self, cfg: PursuitCfg | None = None):
        self.c = cfg or PursuitCfg()

    def bind(self, env):
        super().bind(env)
        if env.cfg.n_uav != 2:
            raise ValueError("PursuitTask needs n_uav = 2")
        E, D, dev = env.cfg.n_env, 2, env.cfg.device
        env.action_gain = torch.tensor([1.0, self.c.evader_speed], device=dev)
        z = lambda *s, dt=torch.float32: torch.zeros(*s, device=dev, dtype=dt)
        self.dist, self.prev = z(E), z(E)
        self._capture, self._succ, self._collided = z(E, dt=torch.bool), z(E, dt=torch.bool), z(E, D, dt=torch.bool)
        self.capture_step = torch.full((E,), -1, device=dev, dtype=torch.long)

    def obs_spec(self):
        return {"opp": _spec((5,), -1.5, 1.5), "pos": _spec((2,), -1.0, 1.0)}

    def reset(self, mask):
        env, sim, cfg, c = self.env, self.env.sim, self.env.cfg, self.c
        E = cfg.n_env
        lim = cfg.size / 2 - 8.0
        a = sim.pos[:, 0]
        ok = ~mask; b = a.clone()                      # only the envs being reset need a placement
        for _ in range(100):
            ang = sim._rand(E) * 2 * math.pi
            r = c.start_dist[0] + (c.start_dist[1] - c.start_dist[0]) * sim._rand(E)
            cand = a[:, :2] + r[:, None] * torch.stack([ang.cos(), ang.sin()], -1)
            good = (cand.abs() < lim).all(-1) & ~ok
            gz = sim.world.ground(cand[:, None, 0], cand[:, None, 1])[0][:, 0]
            b = torch.where(good[:, None], torch.cat([cand, (gz + sim.agl_set[:, 1])[:, None]], -1), b); ok |= good
            if ok.all():
                break
        mm = mask[:, None, None]
        pos = sim.pos.clone(); pos[:, 1] = torch.where(ok[:, None], b, pos[:, 1])
        sim.pos = torch.where(mm, pos, sim.pos)
        self._capture = self._capture & ~mask; self._succ = self._succ & ~mask
        self.capture_step = torch.where(mask, torch.full_like(self.capture_step, -1), self.capture_step)
        self.dist = (sim.pos[:, 0] - sim.pos[:, 1]).norm(dim=-1)
        self.prev = torch.where(mask, self.dist, self.prev)

    def observe(self):
        env, sim = self.env, self.env.sim
        rel = sim.pos[:, None, :, :] - sim.pos[:, :, None, :]                           # (E, D, D, 3): other - self
        relv = sim.vel[:, None, :, :] - sim.vel[:, :, None, :]
        opp = torch.stack([rel[:, 0, 1], rel[:, 1, 0]], 1)                              # (E, 2, 3): the opponent of each
        oppv = torch.stack([relv[:, 0, 1], relv[:, 1, 0]], 1)
        pb, vb = env.body_xy(opp[..., :2]) / 100.0, env.body_xy(oppv[..., :2]) / (2 * env.cfg.v_max)
        d = opp.norm(dim=-1, keepdim=True) / 100.0
        return {"opp": torch.cat([pb, vb, d], -1).clamp(-1.5, 1.5), "pos": (sim.pos[..., :2] / (env.cfg.size / 2)).clamp(-1, 1)}

    def update(self, collided, live):
        sim, c = self.env.sim, self.c
        self.dist = (sim.pos[:, 0] - sim.pos[:, 1]).norm(dim=-1)
        cap = (self.dist < c.capture_r) & live.all(-1)
        self._capture = cap
        self._succ |= cap
        self.capture_step = torch.where(cap & (self.capture_step < 0), self.env.steps, self.capture_step)
        self._collided = collided

    def reward(self):
        c = self.c
        d = self.dist - self.prev
        self.prev = self.dist
        cap = self._capture.float()
        r_p = -d + c.capture_bonus * cap - c.time_penalty
        r_e = d + c.survive - c.capture_bonus * cap
        return torch.stack([r_p, r_e], -1) - c.crash * self._collided.float()

    def terminated(self):
        return self._capture[:, None].expand(-1, 2)

    def success(self):                                   # "success" = the pursuer caught the evader
        s = torch.zeros(self._succ.shape[0], 2, dtype=torch.bool, device=self._succ.device)
        s[:, 0] = self._succ
        return s

    def markers(self):
        return {}
