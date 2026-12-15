"""Batched multi-UAV simulator: state (E envs, D drones). Torch, CPU or CUDA.

Action (E, D, 3) or (E, D, 4) in [-1, 1]: forward, left, yaw-rate[, climb].
With 3 components altitude is held by a terrain-following autopilot at a per-drone AGL ("2D" mode). With 4 the
policy flies the altitude itself (3D mode: under, between and over crowns). Either way the state is a full
3D pose and the forest (trunk cylinders + crown ellipsoids) is the same geometry the USD builder draws.

Model (see tests/test_physics.py for what is verified):
  rotor accel   a_r = clip_norm( k_vel (v_des - v), g tan(tilt_max) )   horizontal
  air drag      a_w = k_drag (w - v)                                    relative to air
  v' = a_r + a_w ;  p' = v ;  |v_h| <= v_max
  tilt (output) pitch = atan(a_fwd / g), roll = atan(-a_left / g)
Collisions are detected and reported, not resolved.
"""
import math

import torch

from .config import Cfg
from .world import World

G = 9.81


class Sim:
    def __init__(self, cfg: Cfg, world: World | None = None):
        self.cfg = cfg
        self.world = world or World(cfg)
        E, D, dev = cfg.n_env, cfg.n_uav, cfg.device
        self.gen = torch.Generator(device=dev).manual_seed(cfg.seed + 1)
        z = lambda *s: torch.zeros(*s, device=dev)
        self.pos, self.vel = z(E, D, 3), z(E, D, 3)
        self.yaw, self.pitch, self.roll, self.agl_set = z(E, D), z(E, D), z(E, D), z(E, D)
        self.wind_mean, self.gust = z(E, 2), z(E, 2)
        self.acc, self.rates = z(E, D, 3), z(E, D, 3)      # world acceleration (m/s^2); body rates p, q, r (rad/s): sensor inputs
        self.vel_int, self.cmd_filt = z(E, D, 2), z(E, D, 4)
        self.contact = {k: torch.zeros(E, D, dtype=torch.bool, device=dev) for k in ("trunk", "ground", "uav")}
        self.pads = torch.zeros(E, 0, 3, device=dev)        # landing pads (E, P, 3) world points; owned by the task, read by the pad sensor
        self.t = 0.0
        self.reset()

    def reseed(self, seed: int):
        """Restart the sim's random stream (spawns, wind, gusts, crown scatter in collisions). The world itself is not rebuilt."""
        self.gen.manual_seed(seed + 1)

    def _rand(self, *shape):
        return torch.rand(*shape, device=self.cfg.device, generator=self.gen)

    def reset(self, mask: torch.Tensor | None = None):
        c, w = self.cfg, self.world
        E, D = c.n_env, c.n_uav
        placed = torch.zeros(E, D, 2, device=c.device)
        agl = c.cruise_agl[0] + (c.cruise_agl[1] - c.cruise_agl[0]) * self._rand(E, D)
        lim = c.size / 2 - 5.0
        for d in range(D):                                    # one drone at a time: rejection sampling (only the envs being reset: the rest count as done)
            ok = torch.zeros(E, dtype=torch.bool, device=c.device) if mask is None else ~mask
            for _ in range(200):
                cand = (self._rand(E, 2) * 2 - 1) * lim
                gz = w.ground(cand[:, None, 0], cand[:, None, 1])[0]
                trunk, crown = w.clearance(cand[:, None, 0], cand[:, None, 1], gz + agl[:, d:d + 1], margin=1.5)
                sep = (torch.cdist(cand[:, None], placed[:, :d]).min(-1).values[:, 0] if d else torch.full((E,), 1e6, device=c.device))
                good = (trunk[:, 0] > 2.0) & (crown[:, 0] > 1.0) & (sep > 3.0) & ~ok
                placed[:, d] = torch.where(good[:, None], cand, placed[:, d])
                ok |= good
                if ok.all():
                    break
            if not ok.all():
                raise RuntimeError("could not place all UAVs on free ground; lower density or n_uav")
        h, _, _ = w.ground(placed[..., 0], placed[..., 1])
        ang = self._rand(E) * 2 * math.pi
        spd = c.wind_speed[0] + (c.wind_speed[1] - c.wind_speed[0]) * self._rand(E)
        # new state for all envs, then written only where `mask` (E,) is True; mask=None resets everything and the clock
        new = dict(pos=torch.cat([placed, (h + agl).unsqueeze(-1)], -1), yaw=self._rand(E, D) * 2 * math.pi, agl_set=agl,
                   wind_mean=torch.stack([spd * torch.cos(ang), spd * torch.sin(ang)], -1))
        for k in ("vel", "acc", "rates", "gust", "vel_int", "cmd_filt"):
            new[k] = torch.zeros_like(getattr(self, k))
        for k in ("pitch", "roll"):
            new[k] = torch.zeros_like(getattr(self, k))
        for v in self.contact.values():
            v.zero_()
        for k, v in new.items():
            old = getattr(self, k)
            setattr(self, k, v if mask is None else torch.where(mask.view(E, *([1] * (v.dim() - 1))), v, old))
        if mask is None:
            self.t = 0.0
        return self.state()

    def wind_at(self, agl):
        """Wind (E, D, 2): 1/7 power-law profile from ref height, sheltered under canopy."""
        c = self.cfg
        prof = (agl.clamp(min=1.0) / c.wind_ref_h) ** (1 / 7)
        mean_h = 0.5 * (c.tree_h[0] + c.tree_h[1])
        shelter = torch.where(agl < mean_h, torch.full_like(agl, c.canopy_shelter), torch.ones_like(agl))
        return (self.wind_mean + self.gust).unsqueeze(1) * (prof * shelter).unsqueeze(-1)

    def step(self, action: torch.Tensor, repeat: int = 1):
        self.contact = {k: torch.zeros(self.cfg.n_env, self.cfg.n_uav, dtype=torch.bool, device=self.cfg.device)
                        for k in ("trunk", "ground", "uav")}                  # contacts resolved during this call (collision="slide")
        for _ in range(repeat):
            self._physics(action)
        return self.state()

    def _resolve(self):
        """Contact response (collision="slide"): push the UAV out of trunks, ground and other UAVs and remove the velocity into
        them. Inelastic and frictionless. Resolution events are recorded in self.contact so the hit_* flags still report them."""
        c, w = self.cfg, self.world
        r, pos, vel = c.uav_r, self.pos, self.vel
        for _ in range(2):                                                    # two passes: leaving one obstacle may enter another
            sdf, n = w.trunk_contact(pos[..., 0], pos[..., 1], pos[..., 2])
            hit = sdf < r
            pos = pos + torch.where(hit[..., None], (r + 1e-3 - sdf)[..., None] * n, torch.zeros_like(n))
            vn = (vel * n).sum(-1).clamp(max=0)
            vel = vel - torch.where(hit, vn, torch.zeros_like(vn))[..., None] * n
            self.contact["trunk"] |= hit
        h, hx, hy = w.ground(pos[..., 0], pos[..., 1])
        low = pos[..., 2] - h < c.min_clear
        gn = torch.stack([-hx, -hy, torch.ones_like(hx)], -1); gn = gn / gn.norm(dim=-1, keepdim=True)
        pos = torch.cat([pos[..., :2], torch.where(low, h + c.min_clear, pos[..., 2])[..., None]], -1)
        vn = (vel * gn).sum(-1).clamp(max=0)
        vel = vel - torch.where(low, vn, torch.zeros_like(vn))[..., None] * gn
        self.contact["ground"] |= low
        for i in range(c.n_uav):                                              # UAV-UAV: separate equally, equalise the normal velocity
            for j in range(i + 1, c.n_uav):
                d = pos[:, i] - pos[:, j]
                dist = d.norm(dim=-1).clamp(min=1e-6)
                hit = dist < 2 * r
                nn = d / dist[:, None]
                push = torch.where(hit, 0.5 * (2 * r + 1e-3 - dist), torch.zeros_like(dist))[:, None] * nn
                pos = pos.clone(); pos[:, i] = pos[:, i] + push; pos[:, j] = pos[:, j] - push
                rel = ((vel[:, i] - vel[:, j]) * nn).sum(-1).clamp(max=0)
                dv = torch.where(hit, 0.5 * rel, torch.zeros_like(rel))[:, None] * nn
                vel = vel.clone(); vel[:, i] = vel[:, i] - dv; vel[:, j] = vel[:, j] + dv
                self.contact["uav"][:, i] |= hit; self.contact["uav"][:, j] |= hit
        self.pos, self.vel = pos, vel

    def _physics(self, action):
        c, w, dt = self.cfg, self.world, self.cfg.dt
        a = action.clamp(-1, 1)
        if c.tau_cmd > 0.0:
            beta = 1.0 - math.exp(-dt / c.tau_cmd)
            dim = a.shape[-1]
            self.cmd_filt = self.cmd_filt.clone()
            self.cmd_filt[..., :dim] = self.cmd_filt[..., :dim] + beta * (a - self.cmd_filt[..., :dim])
            a = self.cmd_filt[..., :dim]
        v_old, th_old, ph_old = self.vel.clone(), self.pitch.clone(), self.roll.clone()
        x, y, z = self.pos.unbind(-1)
        h, hx, hy = w.ground(x, y)
        agl = z - h

        # gust: Ornstein-Uhlenbeck, exact discretisation
        k = math.exp(-dt / c.gust_tau)
        noise = torch.randn(self.gust.shape, device=c.device, generator=self.gen)
        self.gust = k * self.gust + c.gust_sigma * math.sqrt(1 - k * k) * noise

        # desired horizontal velocity: body frame -> world, circular limit |cmd| <= 1
        cmd = a[..., :2]
        cmd = cmd / cmd.norm(dim=-1, keepdim=True).clamp(min=1.0)
        cy, sy = torch.cos(self.yaw), torch.sin(self.yaw)
        v_des = c.v_max * torch.stack([cy * cmd[..., 0] - sy * cmd[..., 1],
                                       sy * cmd[..., 0] + cy * cmd[..., 1]], -1)
        vh = self.vel[..., :2]

        err_h = v_des - vh
        a_cmd = c.k_vel * err_h
        if c.k_vel_i > 0.0:
            a_cmd = a_cmd + c.k_vel_i * self.vel_int
        cap = G * math.tan(c.tilt_max)
        a_norm = a_cmd.norm(dim=-1, keepdim=True)
        a_cmd = a_cmd * (cap / a_norm.clamp(min=cap))   # norm clip
        if c.k_vel_i > 0.0:
            unsat = (a_norm < cap).float()
            new_int = self.vel_int + unsat * err_h * dt
            inorm = new_int.norm(dim=-1, keepdim=True)
            self.vel_int = new_int * (c.vel_int_max / inorm.clamp(min=c.vel_int_max))
        a_wind = c.k_drag * (self.wind_at(agl) - vh)
        vh = vh + (a_cmd + a_wind) * dt
        vh = vh * (c.v_max / vh.norm(dim=-1, keepdim=True).clamp(min=c.v_max))   # hard speed cap

        if a.shape[-1] > 3:      # 4th action = climb rate command: the pilot owns altitude, no terrain following
            vz_des = a[..., 3] * c.climb_max
        else:                    # terrain-following altitude: feed-forward of slope * speed + P on AGL error
            vz_des = (c.k_alt * (self.agl_set - agl) + hx * vh[..., 0] + hy * vh[..., 1]
                      ).clamp(-c.climb_max, c.climb_max)
        az = (c.k_vel * (vz_des - self.vel[..., 2])).clamp(-c.a_z_max, c.a_z_max)
        vz = (self.vel[..., 2] + az * dt).clamp(-c.climb_max, c.climb_max)

        self.vel = torch.cat([vh, vz.unsqueeze(-1)], -1)
        self.pos = self.pos + self.vel * dt
        self.yaw = self.yaw + a[..., 2] * c.yaw_rate_max * dt

        # attitude from rotor acceleration in the body frame (FLU: x fwd, y left)
        a_f = cy * a_cmd[..., 0] + sy * a_cmd[..., 1]
        a_l = -sy * a_cmd[..., 0] + cy * a_cmd[..., 1]
        pitch_des = torch.atan2(a_f, torch.full_like(a_f, G))
        roll_des = torch.atan2(-a_l, torch.full_like(a_l, G))
        if c.tau_att > 0.0:
            alpha = 1.0 - math.exp(-dt / c.tau_att)
            self.pitch = self.pitch + alpha * (pitch_des - self.pitch)
            self.roll = self.roll + alpha * (roll_des - self.roll)
        else:
            self.pitch, self.roll = pitch_des, roll_des

        # domain wall: clamp and cancel the outward velocity
        lim = c.size / 2 - c.uav_r
        over = self.pos[..., :2].abs() > lim
        self.pos[..., :2] = self.pos[..., :2].clamp(-lim, lim)
        self.vel[..., :2] = torch.where(over, torch.zeros_like(self.vel[..., :2]), self.vel[..., :2])
        if c.collision == "slide":
            self._resolve()

        # IMU inputs: world acceleration and body angular rates from the Euler rates (ZYX)
        self.acc = (self.vel - v_old) / dt
        th_d, ph_d, ps_d = (self.pitch - th_old) / dt, (self.roll - ph_old) / dt, a[..., 2] * c.yaw_rate_max
        th, ph = self.pitch, self.roll
        self.rates = torch.stack([ph_d - ps_d * torch.sin(th),
                                  th_d * torch.cos(ph) + ps_d * torch.cos(th) * torch.sin(ph),
                                  ps_d * torch.cos(th) * torch.cos(ph) - th_d * torch.sin(ph)], -1)
        self.t += dt

    def state(self) -> dict:
        c, w = self.cfg, self.world
        x, y, z = self.pos.unbind(-1)
        h, _, _ = w.ground(x, y)
        agl = z - h
        trunk, crown = w.clearance(x, y, z)
        d = torch.cdist(self.pos, self.pos) + torch.eye(c.n_uav, device=c.device) * 1e6
        return dict(
            pos=self.pos, vel=self.vel, yaw=self.yaw, pitch=self.pitch, roll=self.roll, agl=agl,
            trunk_clearance=trunk, crown_q=crown,
            hit_trunk=(trunk < c.uav_r) | self.contact["trunk"], hit_crown=crown < 1.0,
            hit_tree=(trunk < c.uav_r) | self.contact["trunk"] | (crown < 1.0),
            hit_uav=(d.min(-1).values < 2 * c.uav_r) | self.contact["uav"],
            hit_ground=(agl < c.min_clear) | self.contact["ground"],
            at_wall=(self.pos[..., :2].abs() >= c.size / 2 - c.uav_r - 1e-4).any(-1),
        )
