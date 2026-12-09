"""Sensors and ray casting against closed-form answers. Noise is switched off unless the test is about noise."""
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from uavsim import Cfg, Sim, World
from uavsim.rays import raycast
from uavsim.sensors import G, Sensors, SensorCfg

BASE = Cfg(n_env=1, n_uav=1, size=100.0, relief=0.0, density_mean=0.0, wind_speed=(0, 0), gust_sigma=0.0, k_drag=0.0,
           cruise_agl=(5, 5), seed=3)
QUIET = SensorCfg(gyro_nd=0, acc_nd=0, gyro_bias_rw=0, acc_bias_rw=0, baro_sigma=0, baro_drift=0, mag_sigma=0, mag_bias=0,
                  rf_sigma=0, flow_sigma=0, lidar_sigma=0, lidar_dropout=0, tof_sigma=0, sonar_sigma=0, depth_noise=0,
                  radar_range_sigma=0, radar_vel_sigma=0, radar_snr_sigma=0, thermal_netd=0)


def tree_world(cfg, x=10.0, r=0.3, h=15.0, cb=7.0, cr=3.0):
    """Flat ground, one tree at (x, 0): trunk radius r and height h, crown ellipsoid from cb to h, radius cr."""
    w = World(cfg)
    w.tree_xy = torch.tensor([[[x, 0.0], [1e6, 1e6]]]); w.tree_r = torch.tensor([[r, 0.0]])
    w.tree_h = torch.tensor([[h, 0.0]]); w.tree_z = torch.zeros(1, 2)
    w.crown_cb = torch.tensor([[cb, 0.0]]); w.crown_r = torch.tensor([[cr, 0.0]])
    return w


def place(sim, pos, yaw=0.0):
    sim.pos[0, 0] = torch.tensor(pos, dtype=torch.float32); sim.yaw[0, 0] = yaw; sim.vel.zero_()


def cast(w, o, dirs, max_range=40.0, **kw):
    d = torch.tensor(dirs, dtype=torch.float32)
    d = (d / d.norm(dim=-1, keepdim=True))[None, None]
    return raycast(w, torch.tensor([[o]], dtype=torch.float32), d, max_range, **kw)


# ---------------------------------------------------------------- ray engine
def test_ray_hits_trunk_at_the_analytic_distance_and_tangent_misses():
    w = tree_world(BASE)
    r = cast(w, (0, 0, 5), [(1, 0, 0), (10, 0.25, 0), (10, 0.35, 0)])
    assert r["kind"][0, 0].tolist() == [2, 2, 0]
    u = np.array([10, 0.25]) / np.hypot(10, 0.25)
    dist = abs(10 * u[1])                                       # perpendicular distance of the axis from the ray
    assert r["rng"][0, 0, 0].item() == pytest.approx(9.7, abs=1e-4)
    assert r["rng"][0, 0, 1].item() == pytest.approx(10 * u[0] - math.sqrt(0.3 ** 2 - dist ** 2), abs=1e-4)


def test_ray_from_above_hits_the_trunk_top_cap():
    w = tree_world(BASE)
    r = cast(w, (10, 0, 20), [(0, 0, -1)])
    assert (r["kind"][0, 0, 0].item(), r["rng"][0, 0, 0].item()) == (2, pytest.approx(5.0, abs=1e-4))
    assert cast(w, (10.2, 0, 20), [(0, 0, -1)])["kind"][0, 0, 0] == 2          # inside the radius
    assert cast(w, (10.4, 0, 20), [(0, 0, -1)])["kind"][0, 0, 0] != 2          # outside the radius


def test_ray_hits_flat_and_sloped_terrain():
    w = tree_world(BASE, x=-30.0)                                                      # tree behind the ray, out of the way
    r = cast(w, (0, 0, 10), [(math.cos(math.radians(30)), 0, -math.sin(math.radians(30)))])
    assert r["kind"][0, 0, 0] == 1 and r["rng"][0, 0, 0].item() == pytest.approx(20.0, abs=0.01)
    xs = -50 + BASE.res * torch.arange(BASE.n_cells + 1)
    w.H = (0.2 * (xs + 50)).expand(1, BASE.n_cells + 1, -1).contiguous()            # z = 0.2 (x + 50): 10 m at x = 0
    r = cast(w, (0, 0, 15), [(1, 0, 0)])                                              # horizontal at 15 m meets it at x = 25
    assert r["kind"][0, 0, 0] == 1 and r["rng"][0, 0, 0].item() == pytest.approx(25.0, abs=0.01)


def test_crown_is_a_participating_medium_beer_lambert():
    w = tree_world(replace(BASE, crown_extinction=0.4))
    n, k = 20000, 0.4
    d = torch.zeros(1, 1, n, 3); d[..., 0] = 1.0                                       # all rays identical
    r = raycast(w, torch.tensor([[[0.0, 1.0, 11.0]]]), d, 40.0, gen=torch.Generator().manual_seed(0))
    half = math.sqrt(9 - 1)                                                            # crown cross-section at y = 1 m: half chord
    L, t1 = 2 * half, 10 - half
    p = 1 - math.exp(-k * L)
    hit = r["kind"][0, 0] == 3
    assert hit.float().mean().item() == pytest.approx(p, abs=0.012)
    mean_depth = 1 / k - L * math.exp(-k * L) / p                                      # E[s | s < L], s ~ Exp(k)
    assert r["rng"][0, 0][hit].mean().item() == pytest.approx(t1 + mean_depth, abs=0.05)
    assert r["trans"][0, 0, 0].item() == pytest.approx(math.exp(-k * L), rel=1e-4)


# ---------------------------------------------------------------- proprioceptive
def test_imu_static_and_accelerating_specific_force():
    sim = Sim(BASE, tree_world(BASE)); sim.yaw.zero_(); sim.pos[0, 0, :2] = 0
    s = Sensors(sim, QUIET, names=("imu",))
    sim.step(torch.zeros(1, 1, 3)); out = s.update()
    assert torch.allclose(out["acc"][0, 0], torch.tensor([0.0, 0.0, G]), atol=1e-4)    # hover: the accelerometer reads +g up
    sim.step(torch.tensor([[[0.2, 0.0, 0.0]]]))                                         # forward accel a = k_vel * 1.6 = 6.4 m/s^2
    out = s.update()
    a = BASE.k_vel * 0.2 * BASE.v_max
    assert out["acc"][0, 0, 0].item() == pytest.approx(0.0, abs=2e-3)                   # a tilted body senses thrust on z only
    assert out["acc"][0, 0, 2].item() == pytest.approx(math.hypot(a, G), abs=2e-3)


def test_gyro_reads_commanded_yaw_rate_and_noise_matches_density():
    sim = Sim(BASE, tree_world(BASE))
    s = Sensors(sim, QUIET, names=("imu",))
    sim.step(torch.tensor([[[0.0, 0.0, 0.5]]])); out = s.update()
    assert out["gyro"][0, 0, 2].item() == pytest.approx(0.5 * BASE.yaw_rate_max, abs=1e-5)
    c = replace(QUIET, gyro_nd=0.002, acc_nd=0.01)
    s = Sensors(sim, c, names=("imu",)); sim.pos.zero_(); sim.pos[..., 2] = 5
    g, a = [], []
    for _ in range(4000):
        s._imu(0.005, 200.0); g.append(s.out["gyro"][0, 0].clone()); a.append(s.out["acc"][0, 0].clone())
    g, a = torch.stack(g), torch.stack(a)
    assert g.std(0).mean().item() == pytest.approx(0.002 * math.sqrt(100), rel=0.05)    # density x sqrt(Nyquist bandwidth)
    assert a[:, 0].std().item() == pytest.approx(0.01 * math.sqrt(100), rel=0.05)


def test_baro_and_mag_statistics():
    sim = Sim(BASE, tree_world(BASE))
    c = replace(QUIET, baro_sigma=0.3, mag_sigma=0.04)
    s = Sensors(sim, c, names=("baro", "mag"))
    b, m = [], []
    for _ in range(4000):
        s._baro(0.04, 25.0); s._mag(0.02, 50.0); b.append(s.out["baro"][0, 0].clone()); m.append(s.out["mag"][0, 0].clone())
    b, m = torch.stack(b), torch.stack(m)
    z, yaw = sim.pos[0, 0, 2].item(), sim.yaw[0, 0].item()
    assert b.mean().item() == pytest.approx(z, abs=0.02) and b.std().item() == pytest.approx(0.3, rel=0.05)
    err = torch.atan2((m - yaw).sin(), (m - yaw).cos())
    assert err.mean().item() == pytest.approx(0.0, abs=0.003) and err.std().item() == pytest.approx(0.04, rel=0.05)


def test_gnss_degrades_and_drops_out_under_canopy():
    cfg = replace(BASE, n_env=1)
    sim = Sim(cfg, tree_world(cfg, x=200.0))                                           # tree far away: open sky
    place(sim, (0, 0, 5))
    s = Sensors(sim, QUIET, names=("gnss",))
    assert s.out["gnss_vis"][0, 0].item() == pytest.approx(1.0) and bool(s.out["gnss_ok"][0, 0])
    sim2 = Sim(cfg, tree_world(cfg, x=0.0, r=0.2, h=40.0, cb=6.0, cr=30.0))             # a huge crown directly overhead
    place(sim2, (0, 3, 2))
    s2 = Sensors(sim2, QUIET, names=("gnss",))
    assert s2.out["gnss_vis"][0, 0].item() < 0.05 and not bool(s2.out["gnss_ok"][0, 0])
    assert torch.isnan(s2.out["gnss"]).all()                                            # no fix -> NaN, never a fake position
    place(sim2, (0, 0, 40.5)); s2.update(); s2._gnss(1.0, 5.0)                          # on top of the canopy: sees the sky again
    assert bool(s2.out["gnss_ok"][0, 0]) and s2.out["gnss_vis"][0, 0].item() > 0.9


def test_rangefinder_flow_over_ground_and_crown():
    cfg = replace(BASE, crown_extinction=50.0)
    sim = Sim(cfg, tree_world(cfg))
    s = Sensors(sim, QUIET, names=("rangefinder", "flow"))
    place(sim, (0, 0, 5)); s.update(); s._rangefinder(0.02, 50.0)
    assert s.out["rangefinder"][0, 0].item() == pytest.approx(5.0, abs=0.01) and s.out["rangefinder_kind"][0, 0] == 1
    sim.vel[0, 0] = torch.tensor([2.0, 0.0, 0.0]); s._rangefinder(0.02, 50.0); s._flow(0.02, 50.0)
    assert torch.allclose(s.out["flow"][0, 0], torch.tensor([0.4, 0.0]), atol=1e-3)         # v / height, body frame
    place(sim, (0, 0, 5), yaw=math.pi / 2); sim.vel[0, 0] = torch.tensor([2.0, 0.0, 0.0])   # now world +x is body -y
    s.update(); s._rangefinder(0.02, 50.0); s._flow(0.02, 50.0)
    assert torch.allclose(s.out["flow"][0, 0], torch.tensor([0.0, -0.4]), atol=1e-3)
    place(sim, (11, 0, 20)); s.update(); s._rangefinder(0.02, 50.0)                         # over the crown, off the trunk
    top = 11 + 4 * math.sqrt(1 - (1 / 3) ** 2)                                              # crown surface 1 m off axis
    assert s.out["rangefinder_kind"][0, 0] == 3
    assert top - 0.4 <= 20 - s.out["rangefinder"][0, 0].item() <= top + 1e-3                # dense leaves: echo just inside the surface


# ---------------------------------------------------------------- ray sensors
def test_lidar2d_bearing_and_range_limit():
    sim = Sim(BASE, tree_world(BASE)); s = Sensors(sim, QUIET, names=("lidar2d",))
    place(sim, (0, 0, 5)); s.update()
    r = s.out["lidar2d"][0, 0]
    assert r[0].item() == pytest.approx(9.7, abs=1e-4) and torch.isnan(r[1:]).all() == False and int((~torch.isnan(r)).sum()) >= 1
    assert torch.nanmean(r[[0]]).item() == pytest.approx(9.7, abs=1e-4)
    place(sim, (0, 0, 5), yaw=math.pi / 2); s.update()                                  # tree now at body -y = bearing 270 deg
    r = s.out["lidar2d"][0, 0]
    assert int(torch.nonzero(~torch.isnan(r))[0]) in (269, 270, 271) and r[270].item() == pytest.approx(9.7, abs=1e-4)
    far = Sim(BASE, tree_world(BASE, x=30.0)); sf = Sensors(far, QUIET, names=("lidar2d",))
    place(far, (0, 0, 5)); sf.update()
    assert torch.isnan(sf.out["lidar2d"]).all()                                          # 29.7 m is beyond the 16 m range


def test_tof_sonar_depth_see_a_trunk_straight_ahead():
    cfg = replace(BASE, crown_extinction=0.4)
    sim = Sim(cfg, tree_world(cfg, x=3.0, cb=40.0))                                      # crown moved out of the way
    s = Sensors(sim, QUIET, names=("tof", "sonar", "depth"))
    place(sim, (0, 0, 1.5)); s.update()

    def trunk_range(u, v, x=3.0, r=0.3):                 # exact: ray (1, u, v) from the origin vs the vertical cylinder at (x, 0)
        n = math.sqrt(1 + u * u + v * v); hn = math.sqrt(1 + u * u)
        perp, proj = x * u / hn, x / hn
        return (proj - math.sqrt(r * r - perp * perp)) * n / hn, n

    u = lambda i, cols, fov: math.tan(math.radians(fov) / 2) * (1 - (i + 0.5) * 2 / cols)   # same grid as the sensor
    rng, _ = trunk_range(u(3, 8, 45), u(3, 8, 45))                                        # tof zone row 3, col 3
    assert s.out["tof"][0, 0].shape == (8, 8) and s.out["tof"][0, 0, 3, 3].item() == pytest.approx(rng, abs=2e-3)
    assert s.out["sonar"][0, 0].item() == pytest.approx(2.7, abs=0.02)                    # nearest echo in the cone
    rng, n = trunk_range(u(15, 32, 87), u(11, 24, 58))                                    # depth pixel row 11, col 15
    d = s.out["depth"][0, 0]
    assert d.shape == (24, 32) and d[11, 15].item() == pytest.approx(rng / n, abs=2e-3)   # Z along the axis, not the range
    place(sim, (0, 0, 1.5), yaw=math.radians(35)); s.update()                             # trunk 35 deg off the axis: outside the cone
    assert torch.isnan(s.out["sonar"]).all()


def test_hit_normals_trunk_cap_crown_terrain():
    w = tree_world(BASE)
    n = lambda o, d, **kw: cast(w, o, [d], **kw)["nrm"][0, 0, 0]
    assert torch.allclose(n((0, 0, 5), (1, 0, 0)), torch.tensor([-1.0, 0, 0]), atol=1e-5)               # trunk side: radial
    assert torch.allclose(n((10, 0, 20), (0, 0, -1)), torch.tensor([0.0, 0, 1]), atol=1e-5)             # trunk top cap
    e = torch.tensor([(10 - math.sqrt(8) - 10) / 9, 1 / 9, 0.0]); e = e / e.norm()                      # crown at y = 1: grad of the ellipsoid
    assert torch.allclose(n((0, 1, 11), (1, 0, 0), k=1e4), e, atol=2e-3)
    xs = -50 + BASE.res * torch.arange(BASE.n_cells + 1)
    w.H = (0.2 * (xs + 50)).expand(1, BASE.n_cells + 1, -1).contiguous(); w.tree_xy = w.tree_xy + 1e5
    s = torch.tensor([-0.2, 0.0, 1.0]); assert torch.allclose(n((0, 0, 15), (1, 0, 0)), s / s.norm(), atol=1e-4)   # terrain: (-grad, 1)


QUIET_RADAR = replace(QUIET, radar_range=(0.3, 60.0))


def _radar(cfg, sc, tree, pos, vel=(0, 0, 0), yaw=0.0):
    sim = Sim(cfg, tree); s = Sensors(sim, sc, names=("radar",))
    place(sim, pos, yaw); sim.vel[0, 0] = torch.tensor(vel, dtype=torch.float32); s.update()
    return s.out


def test_radar_range_velocity_and_the_radar_equation():
    cfg = replace(BASE, crown_extinction=0.4)
    i = 2 * 31 + 15                                                   # beam az = 0, el = 0
    o = _radar(cfg, QUIET_RADAR, tree_world(cfg), (0, 0, 5), vel=(2.96, 0, 0))
    assert o["radar_kind"][0, 0, i] == 2 and o["radar_range"][0, 0, i].item() == pytest.approx(9.7, abs=1e-4)
    assert o["radar_vel"][0, 0, i].item() == pytest.approx(3.0, abs=1e-5)                  # 2.96 quantised to 0.1 m/s; + = closing
    near = _radar(cfg, QUIET_RADAR, tree_world(cfg), (5, 0, 5))
    far = o
    assert near["radar_snr"][0, 0, i].item() - far["radar_snr"][0, 0, i].item() == pytest.approx(40 * math.log10(9.7 / 4.7), abs=1e-3)
    assert far["radar_snr"][0, 0, i].item() == pytest.approx(12 + 40 * math.log10(30 / 9.7), abs=1e-3)   # reference: 12 dB at 30 m


def test_radar_detection_threshold_and_class_priority():
    cfg = replace(BASE, crown_extinction=0.4)
    i = 2 * 31 + 15
    assert not torch.isnan(_radar(cfg, QUIET_RADAR, tree_world(cfg, x=25.3, cb=40.0), (0, 0, 5))["radar_range"][0, 0, i])   # 25 m: 15 dB
    assert torch.isnan(_radar(cfg, QUIET_RADAR, tree_world(cfg, x=35.3, cb=40.0), (0, 0, 5))["radar_range"][0, 0, i])      # 35 m: 8 dB
    c = replace(QUIET_RADAR, radar_k=50.0, radar_range_res=0.0)       # leaves opaque to the beam, no range quantisation: crown-only echo
    o = _radar(cfg, c, tree_world(cfg), (4, 1, 11))
    assert o["radar_kind"][0, 0, i] == 3
    R = o["radar_range"][0, 0, i].item()                              # scatter depth is random: 3.17 m entry + ~1/k
    assert 3.1 <= R <= 3.5
    assert o["radar_snr"][0, 0, i].item() == pytest.approx(12 - 25 - 40 * math.log10(R / 30), abs=0.15)   # crown is 25 dB below a trunk
    o = _radar(cfg, c, tree_world(cfg), (0, 0, 11))                   # crown at 7 m is nearer, the trunk at 9.7 m is 19 dB stronger
    assert o["radar_kind"][0, 0, i] == 2 and o["radar_range"][0, 0, i].item() == pytest.approx(9.7, abs=0.06)


def test_camera_segmentation_shading_and_thermal():
    far = BASE
    sc = replace(QUIET, cam_size=(3, 1), cam_vis=1e9)
    sim = Sim(far, tree_world(far, x=200.0)); s = Sensors(sim, sc, names=("camera",))
    place(sim, (0, 0, 5)); s.update()
    assert s.out["seg"][0, 0, :, 0].tolist() == [0, 0, 1]                                # up: sky, level: sky, down 21 deg: ground
    T = s.out["thermal"][0, 0, :, 0]
    assert T.tolist() == pytest.approx([sc.thermal_sky, sc.thermal_sky, sc.thermal_terrain])
    sim2 = Sim(far, tree_world(far, x=10.0, cb=40.0)); s2 = Sensors(sim2, sc, names=("camera",))
    place(sim2, (0, 0, 5)); s2.update()
    assert s2.out["seg"][0, 0, 1, 0] == 2 and s2.out["thermal"][0, 0, 1, 0].item() == pytest.approx(sc.thermal_trunk)
    nadir = replace(sc, cam_size=(1, 1), cam_pitch=90.0)                                 # looking straight down at flat ground
    s3 = Sensors(sim, nadir, names=("camera",)); place(sim, (0, 0, 5)); s3.update()
    lam = nadir.cam_ambient + (1 - nadir.cam_ambient) * math.sin(math.radians(nadir.sun_el))     # Lambert, n = up
    assert torch.allclose(s3.out["rgb"][0, 0, 0, 0], torch.tensor(nadir.cam_albedo_grass) * lam, atol=1e-5)


def test_sensors_hold_between_updates_and_run_together():
    sim = Sim(replace(BASE, dt=0.02), tree_world(BASE))
    s = Sensors(sim, replace(QUIET, baro_hz=10.0, baro_sigma=0.3), names=("baro",))      # period = 5 steps
    first = s.out["baro"].clone()
    for _ in range(4):
        sim.step(torch.zeros(1, 1, 3)); s.update()
        assert torch.equal(s.out["baro"], first)                                         # held
    sim.step(torch.zeros(1, 1, 3)); s.update()
    assert not torch.equal(s.out["baro"], first)                                         # refreshed on the 5th step

    cfg = Cfg(n_env=2, n_uav=2, size=100.0, relief=10.0, seed=4, density_mean=0.04)
    sim = Sim(cfg); s = Sensors(sim)
    for _ in range(30):
        sim.step(torch.rand(2, 2, 4) * 2 - 1); out = s.update()
    shapes = {"acc": (2, 2, 3), "gyro": (2, 2, 3), "baro": (2, 2), "mag": (2, 2), "gnss": (2, 2, 3), "rangefinder": (2, 2),
              "flow": (2, 2, 2), "lidar2d": (2, 2, 360), "lidar3d": (2, 2, 1440), "tof": (2, 2, 8, 8), "sonar": (2, 2),
              "depth": (2, 2, 24, 32), "radar_range": (2, 2, 155), "radar_vel": (2, 2, 155), "radar_snr": (2, 2, 155),
              "rgb": (2, 2, 48, 64, 3), "thermal": (2, 2, 48, 64), "seg": (2, 2, 48, 64)}
    for k, v in shapes.items():
        assert tuple(out[k].shape) == v, k
    assert torch.isfinite(out["acc"]).all() and torch.isfinite(out["baro"]).all()        # NaN is only for absent returns
