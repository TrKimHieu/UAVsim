"""Memory and guidance for survey flight of one or several UAVs (E, D, ...). Used by TeamSurveyLandTask only; LandTask and SurveyLandTask do not
touch this file.

Port of the single-UAV `Guidance` of the `survey_land` branch (the one behind its best.pt), vectorised over the UAVs. A single `lidar3d` frame has
15 deg between beams, so an obstacle a few metres away is often between two beams. `Guidance` keeps what each UAV has already measured and turns
it into compact observations. Per UAV it reads only what that UAV has: its lidar returns, its own pose (the same ideal odometry `PadTracker` and
the coverage map use), its height above ground, its pad estimate, its own (merged) map `belief`, and the teammates it can hear.

  obstacle memory   the last `mem` lidar frames as world points -> 0.25 m cells around the UAV -> the 160 nearest -> `free_dist`: how far it can
                    fly in each of `n_az` body directions before a corridor of half-width w is blocked
  search map        per ground cell, the accumulated chance that a pad there would have been seen (own flight), joined with the cells teammates
                    reported (`belief`) -> `search_goal`: where to look next, leaving to a heard teammate the area that is nearer to it
  ground_rate       how fast the ground rises under the UAV (m/s), from its own climb rate and height above ground (in `terrain`)

`pilot` is a hand-written planner on the same information: it samples velocities, rolls out the real command lag and scores clearance (trees and
heard teammates) and progress. Its command is the observation `plan` (so the learned policy refines a plan: a hybrid, not end-to-end learning),
the teacher for imitation (`PPO.dagger`) and a baseline.

UAV i holds its own height (`hold_agl` + i `stagger`) and has its own touchdown point on the pad (`slot_r` from the centre, 360/D deg apart): its
index is its identity, known on board. The rest is reactive.
"""
import math

import torch

NONE = 1e4


class Guidance:
    def __init__(self, env, task, mem=100, n_az=48, widths=(0.8, 1.3), reach=9.5, hold_agl=25.5, stagger=2.2, speed=6.5, slot_r=1.1,
                 touch_vz=0.08, flare=0.45, sink_max=2.6):
        self.env, self.task, self.mem, self.n_az, self.widths, self.reach = env, task, mem, n_az, widths, reach
        self.speed, self.slot_r, self.touch_vz, self.flare, self.sink_max = speed, slot_r, touch_vz, flare, sink_max
        E, D, dev = env.cfg.n_env, env.cfg.n_uav, env.cfg.device
        self.lidar = "lidar3d" in env.sens.names
        n = env.sens.dirs["lidar3d"].shape[0] if self.lidar else 1
        self.buf = torch.full((E, D, mem if self.lidar else 1, n, 3), NONE, device=dev)
        self.i = 0
        z = lambda *s: torch.zeros(E, D, *s, device=dev)
        i = torch.arange(D, device=dev, dtype=torch.float32)
        self.hold = (hold_agl + stagger * i).expand(E, D)                      # (E, D) own cruise height
        self.slot_ang = (2 * math.pi * i / D).expand(E, D)
        self.cells = task.cells                                                # (E, M, 3) cell centres on the ground
        xy, half = self.cells[0, :, :2], env.cfg.size / 2
        self.exposure, self.goal, self.goal_age = z(xy.shape[0]), z(2), z() + 1e6
        self.prev_agl, self.rate, self.v_cmd = z(), z(), z(2)
        self.near = (torch.cdist(xy, xy) < 28.0).float()                       # what a visit to a cell would reveal
        self.inside = (xy.abs() <= half - 8.0).all(-1).float()                 # pads are never closer than 10 m to the wall
        self.visit = (xy.abs() <= half - 20.0).all(-1)
        ang = lambda k: torch.arange(k, device=dev) * 2 * math.pi / k
        self.az = torch.stack([ang(n_az).cos(), ang(n_az).sin()], -1)
        self.fan = torch.stack([ang(32).cos(), ang(32).sin()], -1)
        self.near_d, self.near_p = z(160) + NONE, z(160, 2) + 1e3
        self.off = ~torch.eye(D, dtype=torch.bool, device=dev)
        self.mate_p, self.mate_v, self.mate_ok = z(D - 1, 3), z(D - 1, 3), z(D - 1) > 1
        self.plan = z(4)

    def reset(self, m, agl):
        """`m` (E,) bool: the envs that restart."""
        self.buf[m] = NONE
        for a in (self.exposure, self.rate, self.v_cmd, self.mate_v):
            a[m] = 0.0
        self.mate_ok[m] = False
        self.goal_age[m] = 1e6
        self.prev_agl = torch.where(m[:, None], agl, self.prev_agl)
        self._mates()
        self._goal(m[:, None].expand_as(self.goal_age))
        self._obstacles(agl)
        v = self.v_cmd.clone()
        plan = self._pilot(agl)
        self.plan = torch.where(m[:, None, None], plan, self.plan)
        self.v_cmd = torch.where(m[:, None, None], self.v_cmd, v)              # the other envs keep their planner state

    # ---------------------------------------------------------------- per control step
    def update(self, agl):
        env, sim = self.env, self.env.sim
        pos, vel, dt = sim.pos, sim.vel, env.dt
        if self.lidar:
            r = env.sens.out["lidar3d"]
            d = torch.einsum("edij,rj->edri", env.sens.R, env.sens.dirs["lidar3d"])
            p = pos[:, :, None] + d * (torch.nan_to_num(r) + 0.28)[..., None]  # a return is the near side of a trunk: aim at its axis
            self.buf[:, :, self.i % self.mem] = torch.where((~torch.isnan(r))[..., None], p, torch.full_like(p, NONE))
            self.i += 1
        raw = (vel[..., 2] - (agl - self.prev_agl) / dt).clamp(-3.0, 3.0)
        self.rate, self.prev_agl = 0.5 * self.rate + 0.5 * raw, agl.clone()
        dc = (self.cells[:, None, :, :2] - pos[:, :, None, :2]).norm(dim=-1)
        q = torch.where(dc < 12, 0.38, torch.where(dc < 20, 0.19, torch.where(dc < 27, 0.10, 0.06))) * (dc < 40)
        self.exposure = self.exposure + q * env.sens.pad_footprint(self.cells) * (vel[..., :2].norm(dim=-1) * dt)[..., None]
        self.goal_age = self.goal_age + 1
        self._mates()
        self._goal(((self.goal - pos[..., :2]).norm(dim=-1) < 6.0) | (self.goal_age > 10))
        self._obstacles(agl)
        self.plan = self._pilot(agl)

    def _mates(self):
        """Heard teammates (the content of the observation `others`): relative world position, and velocity from two consecutive messages."""
        pos = self.env.sim.pos
        E, D = pos.shape[:2]
        p = pos[:, None].expand(E, D, D, 3)[:, self.off].reshape(E, D, D - 1, 3)
        ok = self.task.links[:, self.off].reshape(E, D, D - 1)
        v = (p - self.mate_p) / self.env.dt
        self.mate_v = torch.where((ok & self.mate_ok)[..., None], v, torch.zeros_like(v)).clamp(-12.0, 12.0)
        self.mate_p = torch.where(ok[..., None], p, torch.full_like(p, 1e3))   # an unheard teammate is nowhere
        self.mate_ok = ok

    def _goal(self, renew):
        if not bool(renew.any()):
            return
        pos = self.env.sim.pos[..., :2]
        rel = self.cells[:, None, :, :2] - pos[:, :, None]
        d = rel.norm(dim=-1)
        told = (self.task.belief & ~self.task.seen_by).flatten(2)              # cells only a teammate has surveyed
        miss = torch.exp(-self.exposure - 1.5 * told) * self.inside
        gain = miss @ self.near
        ahead = (rel / d[..., None].clamp(min=1.0) * (self.v_cmd / self.speed)[:, :, None]).sum(-1)
        dm = (self.cells[:, None, None, :, :2] - self.mate_p[..., None, :2]).norm(dim=-1)          # (E, D, D-1, M) teammate to cell
        mine = torch.sigmoid((dm - d[:, :, None]) / 8.0).clamp(min=0.15).prod(2)                    # leave a teammate what is nearer to it
        score = gain / (12.0 + d) * (1.0 + 0.8 * ahead) * mine
        score = torch.where(self.visit & (d > 8.0), score, torch.full_like(score, -1.0))
        k = score.argmax(-1)
        g = torch.gather(self.cells[..., :2], 1, k[..., None].expand(-1, -1, 2))
        self.goal = torch.where(renew[..., None], g, self.goal)
        self.goal_age = torch.where(renew, torch.zeros_like(self.goal_age), self.goal_age)

    def _obstacles(self, agl, G=76, cs=0.25):
        """Remembered points at flight height -> occupied 0.25 m cells -> the 160 nearest, relative to the UAV (world axes)."""
        E, D = agl.shape
        B, dev = E * D, agl.device
        pos = self.env.sim.pos.reshape(B, 3)
        pts = self.buf.reshape(B, -1, 3)
        rel, dz = pts[..., :2] - pos[:, None, :2], pts[..., 2] - pos[:, 2:3]
        low = (agl < 9.0).reshape(B, 1)                                        # over the pad, trunks reach down to the ground
        band = (dz > torch.where(low, -6.0, -2.5)) & (dz < torch.where(low, 1.2, 1.5))
        ij = (rel / cs).floor().clamp(-1e4, 1e4).long() + G // 2
        ok = band & ((ij >= 0) & (ij < G)).all(-1)
        idx = torch.where(ok, ij[..., 1] * G + ij[..., 0], torch.full_like(ij[..., 0], G * G))
        cnt, sxy = torch.zeros(B, G * G + 1, device=dev), torch.zeros(B, G * G + 1, 2, device=dev)
        cnt.scatter_add_(1, idx, torch.ones_like(dz))
        sxy.scatter_add_(1, idx[..., None].expand(-1, -1, 2), torch.where(ok[..., None], rel, torch.zeros_like(rel)))
        ctr = sxy[:, :-1] / cnt[:, :-1, None].clamp(min=1)
        d = torch.where(cnt[:, :-1] > 0, ctr.norm(dim=-1), torch.full_like(cnt[:, :-1], NONE))
        nd, k = d.topk(160, largest=False)
        p = torch.gather(ctr, 1, k[..., None].expand(-1, -1, 2))
        p = torch.where((nd < self.reach)[..., None], p, torch.full_like(p, 1e3))
        self.near_d, self.near_p = nd.view(E, D, 160), p.view(E, D, 160, 2)

    # ---------------------------------------------------------------- observations (E, D, F)
    def obs_spec(self, spec):
        return {"free_dist": spec((self.n_az * len(self.widths),), 0.0, 1.0), "search_goal": spec((3,), -1.0, 1.0),
                "terrain": spec((3,), -1.0, 1.0), "plan": spec((4,), -1.0, 1.0)}

    def observe(self):
        yaw = self.env.sim.yaw
        c, s = yaw.cos()[..., None], yaw.sin()[..., None]
        body = lambda v: torch.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1]], -1)
        p = body(self.near_p)                                                  # (E, D, K, 2)
        along, perp = p @ self.az.T, p @ torch.stack([-self.az[:, 1], self.az[:, 0]])          # (E, D, K, n_az)
        free = []
        for w in self.widths:
            t = along - (w * w - perp * perp).clamp(min=0).sqrt()
            t = torch.where((perp.abs() < w) & (along > 0), t.clamp(min=0.0), torch.full_like(t, self.reach))
            free.append(t.amin(2).clamp(max=self.reach))
        g = body((self.goal - self.env.sim.pos[..., :2])[:, :, None])[:, :, 0]
        n = g.norm(dim=-1, keepdim=True).clamp(min=0.1)
        nd = self.near_d[..., :1]
        near = p[:, :, 0] / nd.clamp(min=0.1) * torch.exp(-nd / 1.5)
        return {"free_dist": torch.cat(free, -1) / self.reach,
                "search_goal": torch.cat([g / n, (n / 40.0).clamp(max=1.0)], -1),
                "terrain": torch.cat([(self.rate / 3.0)[..., None].clamp(-1, 1), near.clamp(-1, 1)], -1),
                "plan": self.plan}

    # ---------------------------------------------------------------- the reference pilot
    def pilot(self):
        """The planner's command for the present state (E, D, 4); computed once per control step, also observed as `plan`."""
        return self.plan

    def _slot(self, est, pos):
        """Own touchdown point: the pad estimate + `slot_r` towards the own angle, or the closest free angle when a heard UAV sits there."""
        D = pos.shape[1]
        k = torch.arange(12, device=pos.device) * (2 * math.pi / 12)
        ang = self.slot_ang[..., None] + k                                      # (E, D, 12)
        pt = est[:, :, None, :2] + self.slot_r * torch.stack([ang.cos(), ang.sin()], -1)
        gap = (pt[:, :, :, None] - self.mate_p[:, :, None, :, :2]).norm(dim=-1)                    # (E, D, 12, D-1)
        still = (self.mate_v.norm(dim=-1) < 0.05) & (self.mate_p[..., 2] < pos[..., 2:3] - 0.3)   # a finished UAV below
        taken = ((gap < 1.3) & still[:, :, None]).any(-1) if D > 1 else torch.zeros_like(ang, dtype=torch.bool)
        cost = 1.0 - k.cos() + 10.0 * taken
        return torch.gather(pt, 2, cost.argmin(-1)[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]

    def _pilot(self, agl, hard=0.8, soft=1.6):
        env, sim, task = self.env, self.env.sim, self.task
        E, D = agl.shape
        pos, vel, yaw, vm, dev = sim.pos, sim.vel, sim.yaw, env.cfg.v_max, agl.device
        known, est = task.tracker.known, task.tracker.est
        goal = torch.where(known[..., None], self._slot(est, pos), self.goal)
        d = goal - pos[..., :2]
        dh = d.norm(dim=-1)
        u = d / dh[..., None].clamp(min=0.1)
        sp = torch.where(known, (dh * 0.6).clamp(max=self.speed), torch.full_like(dh, self.speed))
        slope = (self.rate / vel[..., :2].norm(dim=-1).clamp(min=1.0)).clamp(0.0, 0.8)
        sp = torch.minimum(sp, 2.2 / slope.clamp(min=0.1))                    # never outrun the climb rate uphill
        fan = torch.cat([(self.fan[:, None] * f).reshape(-1, 2) for f in (1.0, 0.65, 0.35)] + [torch.zeros(1, 2, device=dev)])
        V = torch.cat([fan * sp[..., None, None], (u * sp[..., None])[:, :, None]], 2)             # (E, D, N, 2) candidates, world axes
        N = V.shape[2]
        c, s = yaw.cos(), yaw.sin()
        la = env.last_action[..., :2] * vm
        cm = torch.stack([c * la[..., 0] - s * la[..., 1], s * la[..., 0] + c * la[..., 1]], -1)[:, :, None].expand_as(V)
        cf, v, x, X, ts = cm, vel[:, :, None, :2].expand_as(V), torch.zeros_like(V), [], []
        slew = (env.cfg.action_slew or 2.0) * vm
        for k in range(22):                                                   # slew limit -> command filter -> velocity loop with tilt limit
            cm = cm + (V - cm).clamp(-slew, slew)
            cf = cf + 0.7 * (cm - cf)
            a = 4.0 * (cf - v)
            v = v + a * (6.8 / a.norm(dim=-1, keepdim=True).clamp(min=6.8)) * 0.085
            x = x + v * 0.1
            if k in (1, 3, 5, 7, 9, 12, 15, 18, 21):
                X.append(x); ts.append((k + 1) * 0.1)
        X, ts = torch.stack(X, 3), torch.tensor(ts, device=dev)               # (E, D, N, T, 2) relative to the UAV
        T = len(ts)
        dd = torch.cdist(X.reshape(E * D, N * T, 2), self.near_p.reshape(E * D, -1, 2)).min(-1).values.view(E, D, N, T)
        w = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.9, 0.8, 0.65, 0.5, 0.35], device=dev)
        cost = 0.35 * (((soft - dd).clamp(min=0, max=soft - hard) / (soft - hard)) ** 2 * w).sum(-1) + 6.0 * ((hard - dd).clamp(min=0) * w).sum(-1)
        cost = cost + ((X + pos[:, :, None, None, :2]).abs().amax(-1) > env.cfg.size / 2 - 3.0).float().sum(-1)
        cost = cost - 1.6 * (V * u[:, :, None]).sum(-1) / self.speed + 0.12 * ((V - self.v_cmd[:, :, None]) / self.speed).pow(2).sum(-1)
        # Heard teammates near our height: keep 1.5 m (never less than 0.9 m) from where they will be
        rel = self.mate_p - pos[:, :, None]                                    # (E, D, D-1, 3)
        rz = rel[..., 2:3] + (self.mate_v[..., 2:3] - vel[:, :, None, 2:3]) * ts                  # (E, D, D-1, T)
        path = rel[..., None, :2] + self.mate_v[..., None, :2] * ts[:, None]                       # (E, D, D-1, T, 2)
        gap = (X[:, :, None] - path[:, :, :, None]).norm(dim=-1)               # (E, D, D-1, N, T)
        level = (rz.abs() < 1.6).float()[:, :, :, None]
        cost = cost + (level * (1.5 * ((3.0 - gap) / 1.5).clamp(0.0, 1.0) ** 2 + 8.0 * (1.5 - gap).clamp(min=0.0)) * w).sum((-1, 2))
        best = torch.gather(V, 2, cost.argmin(-1)[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]
        self.v_cmd = best
        # ---- height: hold the own level over the terrain; over the own touchdown point go straight down
        near = known & (dh < 2.5)
        best = torch.where(near[..., None], (d * 0.8).clamp(-1.2, 1.2), best)
        vz = 1.8 * (self.hold - agl) + self.rate
        vz = vz + 1.2 * ((3.0 - self.near_d[..., 0]) / 2.0).clamp(0.0, 1.0) * (~near)              # a crown at our height: climb over it
        height = (agl - task.c.touch_agl).clamp(min=0.0)
        sink = (self.touch_vz + self.flare * height).clamp(max=self.sink_max) * ((1.0 - dh) / 0.6).clamp(0.0, 1.0)     # landing flare
        below = ((rel[..., :2].norm(dim=-1) < 1.4) & (rel[..., 2] < -0.2) & (rel[..., 2] > -5.0)).any(-1)               # someone is under us
        stay = 1.2 * (self.hold - agl).clamp(-1.0, 1.0) * (agl > self.hold - 3.0)
        vz = torch.where(near, torch.where(below, torch.zeros_like(vz), stay * ((dh - 0.4) / 0.6).clamp(0.0, 1.0) - sink), vz)
        # Turning sweeps the beam gaps and the pad cone; it fades out on the way to the pad so the landing itself is yaw-still
        spin = torch.where(known, ((dh - 3.0) / 6.0).clamp(0.0, 1.0), torch.ones_like(dh))
        a = torch.stack([(c * best[..., 0] + s * best[..., 1]) / vm, (-s * best[..., 0] + c * best[..., 1]) / vm, spin, vz / env.cfg.climb_max], -1)
        return a.clamp(-1.0, 1.0)
