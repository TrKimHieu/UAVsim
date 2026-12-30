"""Memory and guidance for under-canopy survey flight (SurveyLandTask only; LandTask never touches this file).

A single `lidar3d` frame has 15 deg between beams, so a trunk a few metres away is often between two beams. `Guidance` keeps what the UAV has
already measured and turns it into compact observations. It reads nothing privileged: lidar returns, the UAV's own pose (the same ideal
odometry `PadTracker` and `visited` already use), its height above ground, and the last detected pad position.

  obstacle memory   the last `mem` lidar frames as world points -> 2D cells around the UAV -> `free_dist`: how far it can fly in each of
                    `n_az` body directions before a corridor of half-width w is blocked
  search map        per ground cell, the accumulated chance that a pad there would have been seen -> `search_goal`: where to look next
  ground_rate       how fast the ground rises under the UAV (m/s), from its own climb rate and height above ground

`pilot` is a hand-written planner on the same information (samples velocities, rolls out the real command lag, scores clearance and
progress). Its command is the observation `plan` (so the learned policy refines a plan: a hybrid, not end-to-end learning), the teacher for
imitation (`PPO.dagger`) and a baseline.

It flies like a real multirotor with a forward camera: the nose follows the flight direction (proportional, at most 0.6 of the yaw-rate
limit), full speed is allowed only where the nose points, and the nose is held still to land. It never spins. Motion parallax and the memory
close the beam gaps for every trunk except the dangerous one: a trunk on a collision course keeps a constant bearing, so on a perfectly
straight course it can stay between two beams until it is 2 m away. The course is therefore a shallow S-curve (+-`weave` rad around the
planned direction, period `weave_T`), part of the rollout and followed by the nose: +-10 deg covers the 15 deg between two beams.
"""
import math

import torch

NONE = 1e4


def _turn(v, th):
    """Vectors v (..., 2) turned left by the angles th (rad)."""
    return torch.stack([v[..., 0] * th.cos() - v[..., 1] * th.sin(), v[..., 0] * th.sin() + v[..., 1] * th.cos()], -1)


class Guidance:
    def __init__(self, env, cells, mem=100, n_az=48, widths=(0.8, 1.3), reach=9.5, hold_agl=4.8, speed=4.5, weave=0.17, weave_T=4.0,
                 k_yaw=1.0, v_side=1.2):
        self.env, self.mem, self.n_az, self.widths, self.reach = env, mem, n_az, widths, reach
        self.hold_agl, self.speed, self.weave, self.weave_T = hold_agl, speed, weave, weave_T
        self.k_yaw, self.v_side = k_yaw, v_side                                # 1/s nose-to-course gain; m/s allowed well off the nose
        E, dev = env.cfg.n_env, env.cfg.device
        self.lidar = "lidar3d" in env.sens.names
        n = env.sens.dirs["lidar3d"].shape[0] if self.lidar else 1
        self.buf = torch.full((E, mem if self.lidar else 1, n, 3), NONE, device=dev)
        self.i = 0
        z = lambda *s: torch.zeros(*s, device=dev)
        self.exposure, self.goal, self.goal_age = z(E, cells.shape[1]), z(E, 2), torch.full((E,), 1e6, device=dev)
        self.prev_agl, self.rate, self.v_cmd, self.look = z(E), z(E), z(E, 2), z(E, 2)       # look: smoothed course (unit), what the nose follows
        self.cells, xy = cells, cells[0, :, :2]
        half = env.cfg.size / 2
        self.near = (torch.cdist(xy, xy) < 24.0).float()                     # what a visit to a cell would reveal
        self.inside = (xy.abs() <= half - 8.0).all(-1).float()                # pads are never closer than 10 m to the wall
        self.visit = (xy.abs() <= half - 20.0).all(-1)
        ang = lambda k: torch.arange(k, device=dev) * 2 * math.pi / k
        self.az = torch.stack([ang(n_az).cos(), ang(n_az).sin()], -1)
        k = torch.tensor([4, 8, 13, 19, 26, 34, 44, 56, 70, 86, 104, 124, 148], device=dev) * math.pi / 180       # course changes tried: fine ahead
        self.turns = torch.cat([torch.zeros(1, device=dev), k, -k, torch.full((1,), math.pi, device=dev)])
        self.plan = z(E, 1, 4)
        self.near_d, self.near_p = torch.full((E, 160), NONE, device=dev), z(E, 160, 2) + 1e3

    def reset(self, m, agl):
        self.buf[m] = NONE
        for a in (self.exposure, self.rate, self.v_cmd):
            a[m] = 0.0
        self.goal_age[m] = 1e6
        self.prev_agl = torch.where(m, agl, self.prev_agl)
        yaw = self.env.sim.yaw[:, 0]
        self.look = torch.where(m[:, None], torch.stack([yaw.cos(), yaw.sin()], -1), self.look)
        self._goal(m)
        self._obstacles(agl)
        v, look = self.v_cmd.clone(), self.look.clone()
        plan = self._pilot()
        self.plan = torch.where(m[:, None, None], plan, self.plan)
        self.v_cmd, self.look = torch.where(m[:, None], self.v_cmd, v), torch.where(m[:, None], self.look, look)     # the other envs keep their planner state

    # ---------------------------------------------------------------- per control step
    def update(self, agl):
        env, sim = self.env, self.env.sim
        pos, vel, dt = sim.pos[:, 0], sim.vel[:, 0], env.dt
        if self.lidar:
            r = env.sens.out["lidar3d"][:, 0]
            d = torch.einsum("eij,rj->eri", env.sens.R[:, 0], env.sens.dirs["lidar3d"])
            hit = ~torch.isnan(r)
            p = pos[:, None] + d * (torch.nan_to_num(r) + 0.28)[..., None]    # a return is the near side of a trunk: aim at its axis
            self.buf[:, self.i % self.mem] = torch.where(hit[..., None], p, torch.full_like(p, NONE))
            self.i += 1
        raw = (vel[:, 2] - (agl - self.prev_agl) / dt).clamp(-3.0, 3.0)
        self.rate, self.prev_agl = 0.5 * self.rate + 0.5 * raw, agl.clone()
        dc = (self.cells[..., :2] - pos[:, None, :2]).norm(dim=-1)
        q = torch.where(dc < 15, 0.095, torch.where(dc < 25, 0.048, torch.where(dc < 33, 0.025, 0.015))) * (dc < 40)
        self.exposure = self.exposure + q * env.sens.pad_footprint(self.cells)[:, 0] * (vel[:, :2].norm(dim=-1) * dt)[:, None]
        self.goal_age = self.goal_age + 1
        self._goal(((self.goal - pos[:, :2]).norm(dim=-1) < 6.0) | (self.goal_age > 10))
        self._obstacles(agl)
        self.plan = self._pilot()

    def _goal(self, renew):
        if not bool(renew.any()):
            return
        pos = self.env.sim.pos[:, 0, :2]
        rel = self.cells[..., :2] - pos[:, None]
        d = rel.norm(dim=-1)
        gain = (torch.exp(-self.exposure) * self.inside) @ self.near
        ahead = (rel / d[..., None].clamp(min=1.0) * self.look[:, None]).sum(-1)
        score = gain / (5.0 + d) * (1.0 + 0.8 * ahead)
        score = torch.where(self.visit & (d > 8.0), score, torch.full_like(score, -1.0))
        g = torch.gather(self.cells[..., :2], 1, score.argmax(1)[:, None, None].expand(-1, 1, 2))[:, 0]
        self.goal = torch.where(renew[:, None], g, self.goal)
        self.goal_age = torch.where(renew, torch.zeros_like(self.goal_age), self.goal_age)

    def _obstacles(self, agl, G=76, cs=0.25):
        """Remembered points at flight height -> occupied 0.25 m cells -> the 160 nearest, relative to the UAV (world axes)."""
        pos, E = self.env.sim.pos[:, 0], agl.shape[0]
        pts = self.buf.flatten(1, 2)
        rel, dz = pts[..., :2] - pos[:, None, :2], pts[..., 2] - pos[:, 2:3]
        self.high = agl > self.hold_agl + 1.5                                 # still coming down from the start height, between crowns
        top = torch.where(self.high, torch.ones_like(agl), 1.2 + self.rate.clamp(0.0, 1.5))                       # going uphill lifts the UAV towards the crowns
        band = (dz > torch.where(self.high, -3.5, -6.0)[:, None]) & (dz < top[:, None])
        ij = (rel / cs).floor().clamp(-1e4, 1e4).long() + G // 2
        ok = band & ((ij >= 0) & (ij < G)).all(-1)
        idx = torch.where(ok, ij[..., 1] * G + ij[..., 0], torch.full_like(ij[..., 0], G * G))
        cnt, sxy = torch.zeros(E, G * G + 1, device=pos.device), torch.zeros(E, G * G + 1, 2, device=pos.device)
        cnt.scatter_add_(1, idx, torch.ones_like(dz))
        sxy.scatter_add_(1, idx[..., None].expand(-1, -1, 2), torch.where(ok[..., None], rel, torch.zeros_like(rel)))
        ctr = sxy[:, :-1] / cnt[:, :-1, None].clamp(min=1)
        d = torch.where(cnt[:, :-1] > 0, ctr.norm(dim=-1), torch.full_like(cnt[:, :-1], NONE))
        self.near_d, k = d.topk(160, largest=False)
        p = torch.gather(ctr, 1, k[..., None].expand(-1, -1, 2))
        self.near_p = torch.where((self.near_d < self.reach)[..., None], p, torch.full_like(p, 1e3))

    # ---------------------------------------------------------------- observations (E, 1, F)
    def observe(self):
        yaw = self.env.sim.yaw[:, 0]
        c, s = yaw.cos()[:, None], yaw.sin()[:, None]
        body = lambda v: torch.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1]], -1)
        p = body(self.near_p)
        along, perp = p @ self.az.T, p @ torch.stack([-self.az[:, 1], self.az[:, 0]])          # (E, K, n_az)
        free = []
        for w in self.widths:
            t = along - (w * w - perp * perp).clamp(min=0).sqrt()
            t = torch.where((perp.abs() < w) & (along > 0), t.clamp(min=0.0), torch.full_like(t, self.reach))
            free.append(t.min(1).values.clamp(max=self.reach))
        g = body((self.goal - self.env.sim.pos[:, 0, :2])[:, None])[:, 0]
        n = g.norm(dim=-1, keepdim=True).clamp(min=0.1)
        near = p[:, 0] / self.near_d[:, :1].clamp(min=0.1) * torch.exp(-self.near_d[:, :1] / 1.5)
        return {"free_dist": (torch.cat(free, -1) / self.reach)[:, None],
                "search_goal": torch.cat([g / n, (n / 40.0).clamp(max=1.0)], -1)[:, None],
                "terrain": torch.cat([(self.rate / 3.0)[:, None].clamp(-1, 1), near.clamp(-1, 1)], -1)[:, None],
                "plan": self.plan}

    # ---------------------------------------------------------------- the reference pilot
    def pilot(self):
        """The planner's command for the present state (E, 1, 4); computed once per control step, also observed as `plan`."""
        return self.plan

    def _pilot(self, hard=0.8, soft=1.6):
        env, sim, task = self.env, self.env.sim, self.env.task
        pos, vel, yaw, agl, vm = sim.pos[:, 0], sim.vel[:, 0], sim.yaw[:, 0], task.agl[:, 0], env.cfg.v_max
        known, E = task.tracker.known[:, 0], pos.shape[0]
        d = torch.where(known[:, None], task.tracker.est[:, 0, :2], self.goal) - pos[:, :2]
        dh = d.norm(dim=-1)
        u = d / dh[:, None].clamp(min=0.1)
        landing = known & (dh < 4.0)
        sp = torch.where(known, (dh * 0.6).clamp(max=self.speed), torch.full_like(dh, self.speed))
        sp = torch.where(self.high, sp.clamp(max=1.5), sp)                    # come down first
        slope = (self.rate / vel[:, :2].norm(dim=-1).clamp(min=1.0)).clamp(0.0, 0.8)
        sp = torch.minimum(sp, 1.7 / slope.clamp(min=0.1))                    # never outrun the climb rate uphill
        sp = torch.where(agl < 2.2, sp * (agl - 0.9).clamp(min=0) / 1.3, sp)
        ang = torch.atan2(self.look[:, 1], self.look[:, 0])[:, None] + self.turns
        fan = torch.stack([ang.cos(), ang.sin()], -1)
        V = torch.cat([fan * f for f in (1.0, 0.65, 0.35)] + [u[:, None], torch.zeros_like(u)[:, None]], 1) * sp[:, None, None]      # candidate velocities, world axes
        # full speed only where the nose points; off the nose (32 deg and more) it falls to v_side at 73 deg: a sharp turn is flown slowly
        c, s = yaw.cos(), yaw.sin()
        n = V.norm(dim=-1)
        cosn = (V[..., 0] * c[:, None] + V[..., 1] * s[:, None]) / n.clamp(min=1e-3)
        lim = self.v_side + (self.speed - self.v_side) * ((cosn - 0.3) / 0.55).clamp(0.0, 1.0)
        V = torch.where(landing[:, None, None], V, V * (lim / n.clamp(min=1e-3)).clamp(max=1.0)[..., None])
        n = V.norm(dim=-1)
        om, t0, on = 2 * math.pi / self.weave_T, env.steps * env.dt, (~known | (dh > 6.0)) & ~self.high
        wave = lambda t: self.weave * torch.sin(om * (t0 + t)) * on           # the S-curve: heading offset (rad) t seconds from now
        la = env.last_action[:, 0, :2] * vm
        cm = torch.stack([c * la[:, 0] - s * la[:, 1], s * la[:, 0] + c * la[:, 1]], -1)[:, None].expand_as(V)
        cf, v, x, X = cm, vel[:, None, :2].expand_as(V), torch.zeros_like(V), []
        slew = (env.cfg.action_slew or 2.0) * vm
        for k in range(22):                                                   # slew limit -> command filter -> velocity loop with tilt limit
            cm = cm + (_turn(V, wave(0.1 * k)[:, None]) - cm).clamp(-slew, slew)
            cf = cf + 0.7 * (cm - cf)
            a = 4.0 * (cf - v)
            v = v + a * (6.8 / a.norm(dim=-1, keepdim=True).clamp(min=6.8)) * 0.085
            x = x + v * 0.1
            if k in (1, 3, 5, 7, 9, 12, 15, 18, 21):
                X.append(x)
        X = torch.stack(X, 2)
        dd = torch.cdist(X.flatten(1, 2), self.near_p).min(-1).values.view(E, V.shape[1], -1)
        w = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.9, 0.8, 0.65, 0.5, 0.35], device=pos.device)
        cost = 0.35 * (((soft - dd).clamp(min=0, max=soft - hard) / (soft - hard)) ** 2 * w).sum(-1) + 6.0 * ((hard - dd).clamp(min=0) * w).sum(-1)
        cost = cost + ((X + pos[:, None, None, :2]).abs().amax(-1) > env.cfg.size / 2 - 3.0).float().sum(-1)
        cost = cost - 1.6 * (V * u[:, None]).sum(-1) / self.speed + 0.12 * ((V - self.v_cmd[:, None]) / self.speed).pow(2).sum(-1)
        cost = cost + 0.15 * (1.0 - cosn) * n / self.speed + 0.3 * ((n < 0.5) & (sp > 0.6)[:, None])          # nose first; creep on rather than hover
        self.v_cmd = V[torch.arange(E, device=pos.device), cost.argmin(1)]
        near = known & (dh < 2.5)
        best = torch.where(near[:, None], (d * 0.8).clamp(-1.2, 1.2), _turn(self.v_cmd, wave(0.0)))
        vz = 1.8 * (self.hold_agl - agl) + self.rate
        vz = torch.where(self.high, -1.6 * ((self.near_d[:, 0] - 0.9) / 0.6).clamp(0, 1), vz)
        down = -(0.45 + 0.35 * (agl - 0.6)).clamp(0.45, 1.3)
        vz = torch.where(near, torch.where(dh < 1.2, down, 1.2 * (2.5 - agl)), vz)
        # the nose follows the course (the pad once it is within 10 m); it is held still to land and while (nearly) hovering
        moving = best.norm(dim=-1) > 0.5
        to = torch.where((known & (dh < 10.0))[:, None], d, self.v_cmd)
        to = to / to.norm(dim=-1, keepdim=True).clamp(min=1e-3)
        self.look = torch.where(moving[:, None], self.look + 0.35 * (to - self.look), self.look)
        err = torch.atan2(self.look[:, 1], self.look[:, 0]) + wave(0.0) - yaw
        err = torch.atan2(err.sin(), err.cos())
        turn = ((self.k_yaw * err + self.weave * om * torch.cos(om * t0) * on) / env.cfg.yaw_rate_max).clamp(-0.6, 0.6)
        turn = torch.where(landing | ~moving, torch.zeros_like(turn), turn)
        a = torch.stack([(c * best[:, 0] + s * best[:, 1]) / vm, (-s * best[:, 0] + c * best[:, 1]) / vm, turn, vz / env.cfg.climb_max], -1)
        return a[:, None].clamp(-1.0, 1.0)
