"""Sensor suite for the batched sim. Call `Sensors.update()` after every `Sim.step`; each sensor refreshes at its own rate
and holds its last sample in between. All outputs are (E envs, D drones, ...) tensors; invalid or absent returns are NaN.

Parameter provenance (be honest about it when quoting this sim):
  datasheet   ICM-42688-P noise density (gyro 2.8 mdps/rtHz, accel 70 ug/rtHz), VL53L5CX 8x8 / ~63 deg diag / 4 m,
              HC-SR04 2 cm-4 m / ~15 deg, RealSense D435 87x58 deg FOV, Livox Mid-360 360x59 deg / 70 m (range here is lower)
  derived     depth noise 0.0036 z^2 = subpixel 0.08 px / (f 446 px * baseline 0.05 m)
  ASSUMED     everything else: biases and random walks, GNSS and baro noise, GNSS canopy extinction, lidar noise/dropout,
              2D lidar and ouster-style patterns, optical-flow noise. Treat these as plausible, not measured.
Mounting: all sensors sit at the body origin, aligned with the body frame (FLU: x forward, y left, z up).
Not modelled: lens, motion blur, multipath, magnetic anomalies, beam divergence, reflectivity, rolling shutter, time sync.
"""
import math
from dataclasses import dataclass

import torch

from .rays import raycast

G = 9.81
RAY = ("lidar2d", "lidar3d", "tof", "sonar", "depth")
ALL = ("imu", "baro", "mag", "gnss", "rangefinder", "flow") + RAY + ("radar", "camera", "pad")
HZ = {"rangefinder": "rf_hz", "camera": "cam_hz"}       # sensor name -> SensorCfg rate field (default: <name>_hz)


@dataclass
class SensorCfg:
    imu_hz: float = 200.0
    gyro_nd: float = math.radians(0.0028)       # rad/s/rtHz   (datasheet)
    acc_nd: float = 70e-6 * G                   # m/s^2/rtHz   (datasheet)
    gyro_bias_rw: float = 2e-5                  # rad/s/rt(s)  (assumed)
    acc_bias_rw: float = 2e-4                   # m/s^2/rt(s)  (assumed)
    baro_hz: float = 25.0
    baro_sigma: float = 0.3                     # m            (assumed)
    baro_drift: float = 0.03                    # m/rt(s)      (assumed)
    mag_hz: float = 50.0
    mag_sigma: float = math.radians(2.0)        # (assumed)
    mag_bias: float = math.radians(1.0)         # per-drone fixed offset, 1 sigma (assumed)
    gnss_hz: float = 5.0
    gnss_h: float = 1.5                         # m, open-sky 1 sigma (assumed)
    gnss_v: float = 3.0
    gnss_tau: float = 60.0                      # s, error correlation time (assumed)
    gnss_k: float = 0.35                        # 1/m, L-band extinction in a crown (assumed ~1.5 dB/m)
    gnss_min_vis: float = 0.05                  # below this sky visibility there is no fix
    rf_hz: float = 50.0
    rf_range: tuple = (0.05, 40.0)
    rf_sigma: float = 0.02
    flow_hz: float = 50.0
    flow_sigma: float = 0.03                    # rad/s (assumed)
    flow_range: tuple = (0.3, 15.0)             # needs a valid rangefinder in this window
    lidar2d_hz: float = 10.0
    lidar2d_n: int = 360
    lidar2d_range: tuple = (0.15, 16.0)         # (assumed, RPLIDAR-class)
    lidar3d_hz: float = 10.0
    lidar3d_az: int = 120                       # coarse by default: cost is rays x trees
    lidar3d_el: tuple = (-7.0, 52.0, 12)        # deg from, to, rings (Mid-360-like vertical window)
    lidar3d_range: tuple = (0.1, 40.0)
    lidar3d_obstacles_only: bool = False        # True: drop terrain/ground returns (kind==1), keeping only trunks & crowns
    lidar_sigma: float = 0.02
    lidar_dropout: float = 0.01
    tof_hz: float = 15.0
    tof_fov: float = 45.0                       # deg per axis (~63 deg diagonal)
    tof_range: tuple = (0.02, 4.0)
    tof_sigma: float = 0.015
    sonar_hz: float = 20.0
    sonar_half_angle: float = 7.5               # deg; the "15 deg" in datasheets is ambiguous (full or half angle)
    sonar_range: tuple = (0.02, 4.0)
    sonar_sigma: float = 0.01
    depth_hz: float = 30.0
    depth_size: tuple = (24, 32)                # rows, cols (the real sensor is 480x848)
    depth_fov: tuple = (87.0, 58.0)             # deg horizontal, vertical
    depth_range: tuple = (0.3, 8.0)
    depth_noise: float = 0.0036                 # sigma = depth_noise * z^2
    # radar: FMCW mmWave, one detection per beam = the strongest of {terrain, trunk, crown}. EVERYTHING here is ASSUMED
    # (generic 60 GHz sensor): no part number was checked. SNR(R, RCS) = snr_ref + (RCS - rcs_ref) - 40 log10(R / r_ref).
    radar_hz: float = 20.0
    radar_az: tuple = (-60.0, 60.0, 31)         # deg from, to, beams (4 deg spacing)
    radar_el: tuple = (-15.0, 15.0, 5)
    radar_range: tuple = (0.3, 30.0)
    radar_range_res: float = 0.1                # m, ranges are quantised to this
    radar_vel_res: float = 0.1                  # m/s, closing speeds are quantised to this
    radar_range_sigma: float = 0.03
    radar_vel_sigma: float = 0.05
    radar_snr_sigma: float = 1.0                # dB
    radar_k: float = 0.05                       # 1/m, extinction in foliage at 60 GHz: leaves are mostly transparent
    radar_rcs: tuple = (5.0, -10.0, -20.0)      # dBsm: trunk, terrain, crown
    radar_snr_ref: float = 12.0                 # dB: SNR of a trunk at radar_ref_range ...
    radar_ref_range: float = 30.0               # ... which is also the detection threshold
    radar_snr_thr: float = 12.0
    # synthetic camera (a few thousand rays, not a renderer): RGB + thermal + segmentation from the same geometry
    cam_hz: float = 15.0
    cam_size: tuple = (48, 64)                  # rows, cols
    cam_fov: tuple = (90.0, 60.0)               # deg horizontal, vertical
    cam_pitch: float = 0.0                      # deg, nose-down positive
    cam_range: float = 150.0
    cam_k: float = 3.0                          # 1/m: leaves look opaque to a camera (soft edge)
    sun_az: float = 225.0                       # deg, direction the sun is in
    sun_el: float = 50.0
    cam_ambient: float = 0.35                   # rgb = albedo * (ambient + (1 - ambient) * max(0, n . sun)); no cast shadows
    cam_vis: float = 600.0                      # m, fog: exp(-R / vis) toward the sky colour
    cam_albedo_trunk: tuple = (0.22, 0.15, 0.09)
    cam_albedo_crown: tuple = (0.08, 0.26, 0.08)
    cam_albedo_grass: tuple = (0.20, 0.28, 0.10)
    cam_albedo_rock: tuple = (0.38, 0.35, 0.32)  # terrain blends grass -> rock with slope / 45 deg
    thermal_sky: float = 255.0                  # K, effective clear-sky temperature (ASSUMED)
    thermal_terrain: float = 292.0              # K, sunlit ground (ASSUMED)
    thermal_trunk: float = 289.0
    thermal_crown: float = 288.0
    thermal_netd: float = 0.05                  # K, uncooled microbolometer class
    # landing-pad detector: an idealised downward-forward camera + detector (NOT an image pipeline): a pad is reported with its
    # position in the body frame when it is within range, inside the field-of-view cone and not hidden by terrain, trunks or crowns
    # (crowns are seen through with probability = their transmittance). ASSUMED parameters.
    ray_step: float | None = None               # terrain ray-march step (None = the grid resolution); coarser = faster, may tunnel through narrow ridges
    ray_trees: int = 256                       # trees tested per ray sensor and UAV (nearest K): lower = faster, exact while fewer trees are in range
    pad_hz: float = 10.0
    pad_range: float = 40.0
    pad_half_fov: float = 65.0                  # deg, half-angle of the cone
    pad_pitch: float = 35.0                     # deg below the forward axis the cone is centred on
    pad_sigma: float = 0.15                     # m, position noise per axis


def rot(yaw, pitch, roll):
    """Body->world rotation, intrinsic Z-Y-X (the same convention build_usd uses). (E, D, 3, 3)."""
    cz, sz, cy, sy, cx, sx = torch.cos(yaw), torch.sin(yaw), torch.cos(pitch), torch.sin(pitch), torch.cos(roll), torch.sin(roll)
    return torch.stack([torch.stack([cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx], -1),
                        torch.stack([sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx], -1),
                        torch.stack([-sy, cy * sx, cy * cx], -1)], -2)


def _unit(v):
    return v / v.norm(dim=-1, keepdim=True)


class Sensors:
    def __init__(self, sim, cfg: SensorCfg | None = None, names=ALL):
        self.sim, self.c, self.names = sim, cfg or SensorCfg(), tuple(n for n in ALL if n in names)
        E, D, dev = sim.cfg.n_env, sim.cfg.n_uav, sim.cfg.device
        self.gen = torch.Generator(device=dev).manual_seed(sim.cfg.seed + 2)
        z = lambda *s: torch.zeros(*s, device=dev)
        self.gyro_bias, self.acc_bias, self.baro_bias, self.gnss_err = z(E, D, 3), z(E, D, 3), z(E, D), z(E, D, 3)
        self.mag_bias = self.c.mag_bias * self._n(E, D)
        self.out, self.dirs = {}, self._patterns(dev)
        d = torch.tensor([[math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)]
                          for el in (math.radians(30), math.radians(70)) for az in torch.arange(8) * math.pi / 4], device=dev)
        self.sky = d.float()                                    # 16 world-frame directions over the upper hemisphere
        self.update()

    def _n(self, *shape):
        return torch.randn(*shape, device=self.sim.cfg.device, generator=self.gen)

    def reseed(self, seed: int):
        """Restart the sensors' own random stream (noise, biases, crown scatter). They never touch the sim's stream, so the
        UAV trajectories do not depend on which sensors are fitted or on whether anything is rendered."""
        self.gen.manual_seed(seed + 2)
        for b in (self.gyro_bias, self.acc_bias, self.baro_bias, self.gnss_err):
            b.zero_()
        self.mag_bias = self.c.mag_bias * self._n(*self.mag_bias.shape)

    def _patterns(self, dev):
        c, p = self.c, {}
        az = torch.arange(c.lidar2d_n, device=dev) * 2 * math.pi / c.lidar2d_n
        p["lidar2d"] = torch.stack([az.cos(), az.sin(), torch.zeros_like(az)], -1)
        el = torch.deg2rad(torch.linspace(c.lidar3d_el[0], c.lidar3d_el[1], c.lidar3d_el[2], device=dev))
        az = torch.arange(c.lidar3d_az, device=dev) * 2 * math.pi / c.lidar3d_az
        p["lidar3d"] = torch.stack([el[:, None].cos() * az.cos(), el[:, None].cos() * az.sin(),
                                    el[:, None].sin().expand(-1, len(az))], -1).reshape(-1, 3)

        def grid(rows, cols, hfov, vfov):                       # pinhole grid, row 0 on top, column 0 on the left
            u = torch.tan(torch.deg2rad(torch.tensor(hfov, device=dev)) / 2) * (1 - (torch.arange(cols, device=dev) + 0.5) * 2 / cols)
            v = torch.tan(torch.deg2rad(torch.tensor(vfov, device=dev)) / 2) * (1 - (torch.arange(rows, device=dev) + 0.5) * 2 / rows)
            return _unit(torch.stack([torch.ones(rows, cols, device=dev), u.expand(rows, cols), v[:, None].expand(rows, cols)], -1)).reshape(-1, 3)
        p["tof"] = grid(8, 8, c.tof_fov, c.tof_fov)
        p["depth"] = grid(*c.depth_size, *c.depth_fov)
        az = torch.deg2rad(torch.linspace(c.radar_az[0], c.radar_az[1], c.radar_az[2], device=dev))
        el = torch.deg2rad(torch.linspace(c.radar_el[0], c.radar_el[1], c.radar_el[2], device=dev))
        p["radar"] = torch.stack([el[:, None].cos() * az.cos(), el[:, None].cos() * az.sin(),
                                  el[:, None].sin().expand(-1, len(az))], -1).reshape(-1, 3)
        pitch = math.radians(c.cam_pitch)                                          # camera tilted nose-down about the body y axis
        cam = grid(*c.cam_size, *c.cam_fov)
        p["camera"] = torch.stack([cam[:, 0] * math.cos(pitch) + cam[:, 2] * math.sin(pitch), cam[:, 1],
                                   cam[:, 2] * math.cos(pitch) - cam[:, 0] * math.sin(pitch)], -1)
        a = math.radians(c.sonar_half_angle)
        ring = torch.arange(6, device=dev) * math.pi / 3
        p["sonar"] = torch.cat([torch.tensor([[1.0, 0, 0]], device=dev), torch.stack(
            [torch.full_like(ring, math.cos(a)), math.sin(a) * ring.cos(), math.sin(a) * ring.sin()], -1)])
        return p

    def update(self, every: int = 1, force: bool = False):
        """Refresh every sensor that is due at the sim's current time; returns the dict of latest samples.
        `every`: how many sim steps pass between calls; a sensor whose period is <= that is sampled at every call (the caller
        looks at it no more often than that). `force`: refresh all (used after a reset so no stale sample leaks across episodes)."""
        s, step = self.sim, round(self.sim.t / self.sim.cfg.dt)
        self.R = rot(s.yaw, s.pitch, s.roll)
        for n in self.names:
            hz = getattr(self.c, HZ.get(n, n + "_hz"))
            period = max(1, round(1 / (hz * s.cfg.dt)))
            if force or step % period == 0 or period <= every:
                getattr(self, "_" + n)(period * s.cfg.dt, hz)
        return self.out

    # ---- proprioceptive
    def _imu(self, ts, hz):
        c, s = self.c, self.sim
        self.acc_bias = self.acc_bias + c.acc_bias_rw * math.sqrt(ts) * self._n(*s.pos.shape)
        self.gyro_bias = self.gyro_bias + c.gyro_bias_rw * math.sqrt(ts) * self._n(*s.pos.shape)
        f = s.acc + torch.tensor([0.0, 0.0, G], device=s.acc.device)                  # specific force = a - g
        f_body = torch.einsum("edji,edj->edi", self.R, f)
        bw = math.sqrt(hz / 2)                                                       # noise bandwidth = Nyquist
        self.out["acc"] = f_body + self.acc_bias + c.acc_nd * bw * self._n(*s.pos.shape)
        self.out["gyro"] = s.rates + self.gyro_bias + c.gyro_nd * bw * self._n(*s.pos.shape)

    def _baro(self, ts, hz):
        c, s = self.c, self.sim
        self.baro_bias = self.baro_bias + c.baro_drift * math.sqrt(ts) * self._n(*s.yaw.shape)
        self.out["baro"] = s.pos[..., 2] + self.baro_bias + c.baro_sigma * self._n(*s.yaw.shape)

    def _mag(self, ts, hz):
        s = self.sim
        y = s.yaw + self.mag_bias + self.c.mag_sigma * self._n(*s.yaw.shape)
        self.out["mag"] = torch.atan2(y.sin(), y.cos())

    def _gnss(self, ts, hz):
        c, s = self.c, self.sim
        E, D = s.yaw.shape
        d = self.sky.expand(E, D, -1, -1).contiguous()
        r = raycast(s.world, s.pos, d, 200.0, k=c.gnss_k, gen=self.gen, step=4.0)         # coarse terrain march: only hill masking matters
        vis = (r["trans"] * (r["t_terrain"] > 200.0)).mean(-1)                      # canopy loss, hill masking
        sig = torch.stack([torch.full_like(vis, c.gnss_h)] * 2 + [torch.full_like(vis, c.gnss_v)], -1) * (1 + 4 * (1 - vis))[..., None]
        rho = math.exp(-ts / c.gnss_tau)
        self.gnss_err = rho * self.gnss_err + math.sqrt(1 - rho * rho) * sig * self._n(E, D, 3)
        ok = vis > c.gnss_min_vis
        self.out["gnss"] = torch.where(ok[..., None], s.pos + self.gnss_err, torch.full_like(s.pos, float("nan")))
        self.out["gnss_vis"], self.out["gnss_ok"] = vis, ok

    # ---- ray sensors
    def _cast(self, name, dirs, rng_lim, sigma, dropout=0.0):
        s = self.sim
        d = torch.einsum("edij,rj->edri", self.R, dirs)
        r = raycast(s.world, s.pos, d, rng_lim[1], gen=self.gen, K=self.c.ray_trees, step=self.c.ray_step)
        ok = (r["kind"] > 0) & (r["rng"] >= rng_lim[0])
        if dropout:
            ok &= torch.rand(ok.shape, device=ok.device, generator=self.gen) > dropout
        rng = r["rng"] + sigma(r["rng"]) * self._n(*ok.shape)
        return torch.where(ok, rng, torch.full_like(rng, float("nan"))), torch.where(ok, r["kind"], 0)

    def _rangefinder(self, ts, hz):
        c = self.c
        rng, kind = self._cast("rangefinder", torch.tensor([[0.0, 0.0, -1.0]], device=self.sim.cfg.device), c.rf_range,
                               lambda r: c.rf_sigma)
        self.out["rangefinder"], self.out["rangefinder_kind"] = rng[..., 0], kind[..., 0]

    def _flow(self, ts, hz):
        c, s = self.c, self.sim
        rf = self.out.get("rangefinder")
        if rf is None:
            return
        vb = torch.einsum("edji,edj->edi", self.R, s.vel)[..., :2]                  # body-frame ground velocity
        ok = (rf >= c.flow_range[0]) & (rf <= c.flow_range[1])
        flow = vb / rf[..., None] + c.flow_sigma * self._n(*vb.shape)               # rad/s, gyro-compensated, + = forward/left
        self.out["flow"] = torch.where(ok[..., None], flow, torch.full_like(flow, float("nan")))

    def _lidar2d(self, ts, hz):
        c = self.c
        self.out["lidar2d"], self.out["lidar2d_kind"] = self._cast("lidar2d", self.dirs["lidar2d"], c.lidar2d_range,
                                                                    lambda r: c.lidar_sigma, c.lidar_dropout)

    def _lidar3d(self, ts, hz):
        c = self.c
        rng, kind = self._cast("lidar3d", self.dirs["lidar3d"], c.lidar3d_range, lambda r: c.lidar_sigma, c.lidar_dropout)
        if c.lidar3d_obstacles_only:
            is_obs = kind > 1                                                         # 2=trunk, 3=crown; drop 1=terrain
            rng = torch.where(is_obs, rng, torch.full_like(rng, float("nan")))
            kind = torch.where(is_obs, kind, torch.zeros_like(kind))
        self.out["lidar3d"], self.out["lidar3d_kind"] = rng, kind

    def _tof(self, ts, hz):
        c = self.c
        rng, kind = self._cast("tof", self.dirs["tof"], c.tof_range, lambda r: c.tof_sigma)
        self.out["tof"], self.out["tof_kind"] = rng.unflatten(-1, (8, 8)), kind.unflatten(-1, (8, 8))

    def _sonar(self, ts, hz):
        c = self.c
        rng, _ = self._cast("sonar", self.dirs["sonar"], c.sonar_range, lambda r: c.sonar_sigma)
        self.out["sonar"] = torch.nan_to_num(rng, nan=float("inf")).min(-1).values.masked_fill_(
            torch.isnan(rng).all(-1), float("nan"))                                  # nearest echo in the cone

    def _radar(self, ts, hz):
        """Per beam: SNR of the nearest terrain / trunk / crown echo from the radar equation (R^-4, class RCS);
        report the strongest one above threshold. Closing speed = v . d for a static scene. Quantised range and speed."""
        c, s = self.c, self.sim
        d = torch.einsum("edij,rj->edri", self.R, self.dirs["radar"])
        r = raycast(s.world, s.pos, d, c.radar_range[1], k=c.radar_k, gen=self.gen)
        ts_ = torch.stack([r["t_trunk"], r["t_terrain"], r["t_crown"]], -1)               # (E, D, R, 3) ranges per class
        rcs = torch.tensor(c.radar_rcs, device=d.device)
        snr = c.radar_snr_ref + (rcs - c.radar_rcs[0]) - 40 * torch.log10(ts_.clamp(min=c.radar_range[0]) / c.radar_ref_range)
        snr = snr + c.radar_snr_sigma * self._n(*snr.shape)
        snr = torch.where((ts_ <= c.radar_range[1]) & (ts_ >= c.radar_range[0]), snr, torch.full_like(snr, -1e9))
        best, which = snr.max(-1)
        ok = best >= c.radar_snr_thr
        rng = ts_.gather(-1, which[..., None])[..., 0] + c.radar_range_sigma * self._n(*ok.shape)
        vel = (s.vel[:, :, None, :] * d).sum(-1) + c.radar_vel_sigma * self._n(*ok.shape)
        q = lambda x, res: torch.round(x / res) * res if res > 0 else x
        nan = float("nan")
        self.out["radar_range"] = torch.where(ok, q(rng, c.radar_range_res), torch.full_like(rng, nan))
        self.out["radar_vel"] = torch.where(ok, q(vel, c.radar_vel_res), torch.full_like(rng, nan))      # + = closing
        self.out["radar_snr"] = torch.where(ok, best, torch.full_like(rng, nan))
        self.out["radar_kind"] = torch.where(ok, torch.tensor([2, 1, 3], device=d.device)[which], 0)

    def _camera(self, ts, hz):
        """RGB (E,D,H,W,3 in 0..1), thermal (E,D,H,W K), seg (E,D,H,W: 0 sky, 1 terrain, 2 trunk, 3 crown), from one ray cast."""
        c, s = self.c, self.sim
        H, W = c.cam_size
        d = torch.einsum("edij,rj->edri", self.R, self.dirs["camera"])
        r = raycast(s.world, s.pos, d, c.cam_range, k=c.cam_k, gen=self.gen)
        kind, rng, n = r["kind"], r["rng"], r["nrm"]
        dev = d.device
        sun = torch.tensor([math.cos(math.radians(c.sun_el)) * math.cos(math.radians(c.sun_az)),
                            math.cos(math.radians(c.sun_el)) * math.sin(math.radians(c.sun_az)), math.sin(math.radians(c.sun_el))], device=dev)
        lam = c.cam_ambient + (1 - c.cam_ambient) * (n * sun).sum(-1).clamp(min=0)                # Lambert, no shadows
        slope = torch.acos(n[..., 2].clamp(-1, 1))
        t = (slope / math.radians(45)).clamp(0, 1)[..., None]
        grass, rock = (torch.tensor(a, device=dev) for a in (c.cam_albedo_grass, c.cam_albedo_rock))
        alb = torch.where((kind == 1)[..., None], grass * (1 - t) + rock * t,
                          torch.where((kind == 2)[..., None], torch.tensor(c.cam_albedo_trunk, device=dev),
                                      torch.tensor(c.cam_albedo_crown, device=dev)))
        up = d[..., 2:3].clamp(0, 1)
        sky = torch.tensor([0.75, 0.82, 0.90], device=dev) * (1 - up) + torch.tensor([0.25, 0.45, 0.80], device=dev) * up
        fog = torch.exp(-rng / c.cam_vis)[..., None]
        rgb = torch.where((kind > 0)[..., None], alb * lam[..., None] * fog + sky * (1 - fog), sky)
        T = torch.tensor([c.thermal_sky, c.thermal_terrain, c.thermal_trunk, c.thermal_crown], device=dev)[kind]
        shape = (*kind.shape[:2], H, W)
        self.out["rgb"] = rgb.reshape(*shape, 3).clamp(0, 1)
        self.out["thermal"] = (T + c.thermal_netd * self._n(*T.shape)).reshape(shape)
        self.out["seg"] = kind.reshape(shape)
        self.out["range"] = rng.reshape(shape)                                    # m along each ray (viz paints ground marks with it)

    def _in_pad_fov(self, u):
        """(E, D, P) bool: unit directions u (E, D, P, 3) lie inside the pad sensor's cone (forward-down, half-angle pad_half_fov)."""
        c = self.c
        p = math.radians(c.pad_pitch)
        axis = torch.einsum("edij,j->edi", self.R, torch.tensor([math.cos(p), 0.0, -math.sin(p)], device=u.device))
        return (u * axis[:, :, None, :]).sum(-1) > math.cos(math.radians(c.pad_half_fov))

    def pad_footprint(self, pts):
        """(E, D, P) bool: world points pts (E, P, 3) inside the pad sensor's cone and range, from the UAVs' present poses. Geometry only:
        no canopy occlusion or detection noise, so it is an optimistic version of what `_pad` can detect (same cone, same range).
        Tasks use it as the surveyed area, so the coverage reward cannot disagree with the sensor."""
        s = self.sim
        d = pts[:, None, :, :] - s.pos[:, :, None, :]
        dist = d.norm(dim=-1)
        return self._in_pad_fov(d / dist[..., None].clamp(min=1e-6)) & (dist < self.c.pad_range)

    def _pad(self, ts, hz):
        """Pads are `sim.pads` (E, P, 3) world points set by the task. Output: `pad` (E, D, 3) body-frame vector to the nearest
        detected pad (NaN if none), `pad_seen` (E, D) bool."""
        c, s = self.c, self.sim
        E, D = s.yaw.shape
        P = s.pads.shape[1]
        nan = float("nan")
        if P == 0:
            self.out["pad"], self.out["pad_seen"] = torch.full((E, D, 3), nan, device=s.pos.device), torch.zeros(E, D, dtype=torch.bool, device=s.pos.device)
            return
        d = s.pads[:, None, :, :] - s.pos[:, :, None, :]                               # (E, D, P, 3) drone -> pad
        dist = d.norm(dim=-1)
        u = d / dist[..., None].clamp(min=1e-6)
        in_fov = self._in_pad_fov(u)
        r = raycast(s.world, s.pos, u, c.pad_range, gen=self.gen)
        clear = (r["t_terrain"] >= dist - 0.6) & (r["t_trunk"] > dist)                  # terrain/trunks do not hide it (the pad itself is terrain)
        through = torch.rand(clear.shape, device=clear.device, generator=self.gen) < r["trans"]   # leaves: seen with probability = transmittance
        seen_p = in_fov & (dist < c.pad_range) & clear & through
        j = torch.where(seen_p, dist, torch.full_like(dist, 1e9)).argmin(-1, keepdim=True)
        rel = torch.gather(d, 2, j[..., None].expand(-1, -1, 1, 3))[:, :, 0]
        rel_b = torch.einsum("edji,edj->edi", self.R, rel) + c.pad_sigma * self._n(E, D, 3)
        seen = seen_p.any(-1)
        self.out["pad"] = torch.where(seen[..., None], rel_b, torch.full_like(rel_b, nan))
        self.out["pad_seen"] = seen

    def _depth(self, ts, hz):
        c = self.c
        z, kind = self._cast("depth", self.dirs["depth"], (0.0, c.depth_range[1] / self.dirs["depth"][:, 0].min().item()),
                             lambda r: 0.0)
        z = z * self.dirs["depth"][:, 0]                                             # range along the ray -> depth along the optical axis
        z = z + c.depth_noise * z * z * self._n(*z.shape)
        ok = (z >= c.depth_range[0]) & (z <= c.depth_range[1])
        self.out["depth"] = torch.where(ok, z, torch.full_like(z, float("nan"))).unflatten(-1, c.depth_size)
