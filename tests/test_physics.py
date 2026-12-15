"""Verification of the 2D UAV model against closed-form results.
Each test states the analytic expectation; tolerances are the discretisation error."""
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from uavsim import Cfg, Sim, World

G = 9.81
BASE = Cfg(n_env=2, n_uav=1, size=100.0, relief=0.0, density_mean=0.0, wind_speed=(0, 0),
           gust_sigma=0.0, k_drag=0.0, cruise_agl=(5, 5), seed=3)


def run(cfg, action, T, trace=False):
    sim = Sim(cfg)
    sim.yaw.zero_(); sim.pos[..., :2] = 0.0
    a = torch.tensor(action, dtype=torch.float32).expand(cfg.n_env, cfg.n_uav, 3).contiguous()
    out = []
    for _ in range(round(T / cfg.dt)):
        s = sim.step(a)
        if trace:
            out.append({k: v.clone() for k, v in s.items()})
    return sim, out


def test_first_order_step_response():
    cfg = BASE                                     # cmd 0.2 -> 1.6 m/s, accel 6.4 < cap 6.9: unsaturated
    sim, _ = run(cfg, [0.2, 0, 0], 1 / cfg.k_vel)  # one time constant
    v = sim.vel[0, 0, 0].item()
    assert v == pytest.approx(1.6 * (1 - math.exp(-1)), rel=0.03)


def test_speed_cap_is_circular_not_a_box():
    sim, _ = run(BASE, [1, 1, 0], 6.0)             # diagonal full stick
    assert sim.vel[0, 0, :2].norm().item() == pytest.approx(BASE.v_max, rel=1e-3)   # old model gave sqrt(2)*v_max


def test_acceleration_and_tilt_limits():
    _, tr = run(BASE, [1, 0, 0], 3.0, trace=True)
    v = torch.stack([t["vel"][0, 0, :2] for t in tr])
    acc = (v[1:] - v[:-1]).norm(dim=-1) / BASE.dt
    assert acc.max().item() <= G * math.tan(BASE.tilt_max) * 1.001
    assert max(t["pitch"].abs().max().item() for t in tr) <= BASE.tilt_max + 1e-6


def test_wind_steady_state():
    cfg = replace(BASE, k_drag=0.3, canopy_shelter=1.0, cruise_agl=(10, 10), wind_ref_h=10.0, wind_speed=(4, 4))
    sim, _ = run(cfg, [0, 0, 0], 20.0)
    w = sim.wind_mean[0]
    expect = cfg.k_drag / (cfg.k_vel + cfg.k_drag) * w       # k(0-v) + kd(w-v) = 0
    assert torch.allclose(sim.vel[0, 0, :2], expect, atol=0.02)


def test_dt_convergence():
    ref = replace(BASE, dt=0.001)
    coarse = replace(BASE, dt=0.02)
    act = [0.6, -0.3, 0.4]
    p_ref = run(ref, act, 4.0)[0].pos[0, 0, :2]
    p_c = run(coarse, act, 4.0)[0].pos[0, 0, :2]
    assert (p_ref - p_c).norm().item() < 0.05 * p_ref.norm().item()   # Euler O(dt): few % at dt=20 ms


def test_terrain_following_agl():
    # smooth hills (ridge_mix=0): p95 slope ~28 deg -> 4 m/s needs ~2.1 m/s climb, under climb_max = 3.
    # Steeper ridged terrain (p95 ~41 deg) exceeds the climb limit and AGL error grows: a real UAV limit.
    cfg = replace(BASE, relief=25.0, ridge_mix=0.0, n_env=1, size=200.0, cruise_agl=(5, 5))
    _, tr = run(cfg, [0.5, 0, 0], 20.0, trace=True)          # 4 m/s over hills
    err = max(abs(t["agl"][0, 0].item() - 5.0) for t in tr[100:])
    assert err < 1.5


def one_tree_world(cfg):
    """Flat ground; one tree at (10, 0): trunk r=0.3, height 15; crown ellipsoid z 7..15, radius 3."""
    w = World(cfg)
    w.tree_xy = torch.tensor([[[10.0, 0.0], [1e6, 1e6]]]); w.tree_r = torch.tensor([[0.3, 0.0]])
    w.tree_h = torch.tensor([[15.0, 0.0]]); w.tree_z = torch.zeros(1, 2)
    w.crown_cb = torch.tensor([[7.0, 0.0]]); w.crown_r = torch.tensor([[3.0, 0.0]])
    return w


def test_trunk_sdf_exact_including_top():
    cfg = replace(BASE, n_env=1)
    w = one_tree_world(cfg)
    x = torch.tensor([[9.0, 9.5, 9.8, 12.0]]); y = torch.zeros(1, 4)
    sdf = lambda z: w.clearance(x, y, torch.full((1, 4), z))[0]
    assert torch.allclose(sdf(5.0), torch.tensor([[0.7, 0.2, -0.1, 1.7]]), atol=1e-5)    # beside the trunk
    assert torch.allclose(sdf(20.0)[:, 0], torch.tensor([math.hypot(0.7, 5.0)]), atol=1e-5)   # above the top: cap distance
    assert sdf(30.0).min() > 14.9                                                         # far above: no obstacle


def test_crown_ellipsoid_exact():
    cfg = replace(BASE, n_env=1)                 # uav_r = 0.3 inflates the ellipsoid: radius 3.3, half-height 4.3
    w = one_tree_world(cfg)
    q = lambda x, z: w.clearance(torch.tensor([[x]]), torch.zeros(1, 1), torch.tensor([[z]]))[1].item()
    assert q(10.0, 11.0) == pytest.approx(0.0, abs=1e-6)                                  # crown centre
    assert q(13.2, 11.0) == pytest.approx(3.2 / 3.3, rel=1e-5) and q(13.2, 11.0) < 1      # inside by 0.1 m
    assert q(13.4, 11.0) > 1                                                              # outside
    assert q(10.0, 15.2) < 1 < q(10.0, 15.4)                                              # flying just over the top clears it
    assert q(10.0, 3.0) > 1                                                               # under the crown base (7 - 0.3...)


def test_climb_command_step_response():
    cfg = BASE                                    # flat, no wind: vz' = k_vel (0.3 climb_max - vz), unsaturated (a=3.6 < 4)
    sim = Sim(cfg); sim.yaw.zero_()
    z0 = sim.pos[0, 0, 2].item()
    a = torch.tensor([0.0, 0.0, 0.0, 0.3]).expand(2, 1, 4).contiguous()
    for _ in range(round(1 / cfg.k_vel / cfg.dt)):
        sim.step(a)
    assert sim.vel[0, 0, 2].item() == pytest.approx(0.3 * cfg.climb_max * (1 - math.exp(-1)), rel=0.03)
    for _ in range(300):                          # then keeps climbing: no terrain-following pulls it back
        sim.step(a)
    assert sim.pos[0, 0, 2].item() > z0 + 4


def test_climbing_through_a_crown_is_a_collision_and_flying_over_is_not():
    cfg = replace(BASE, n_env=1, tilt_max=0.61)
    w = one_tree_world(cfg)
    sim = Sim(cfg, w)
    sim.pos[0, 0] = torch.tensor([13.0, 0.0, 3.0]); sim.vel.zero_()                      # 3 m beside the trunk axis, under the crown
    up = torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(1, 1, 4).contiguous()
    hit_crown = hit_trunk = False
    for _ in range(round(8 / cfg.dt)):
        s = sim.step(up)
        hit_crown |= bool(s["hit_crown"].any()); hit_trunk |= bool(s["hit_trunk"].any())
    assert hit_crown and not hit_trunk and s["pos"][0, 0, 2] > 15.3                       # rose through the crown, ended above it
    assert not s["hit_tree"].any()                                                        # and is clear again on top


def test_forest_statistics():
    cfg = replace(BASE, n_env=3, size=200.0, density_mean=0.05, density_contrast=0.8)
    w = World(cfg)
    for e in range(cfg.n_env):
        n = int(w.n_trees[e]); p = w.tree_xy[e, :n].numpy()
        assert n / cfg.size ** 2 == pytest.approx(cfg.density_mean, rel=0.35)
        from scipy.spatial import cKDTree
        d, _ = cKDTree(p).query(p, k=2)
        assert d[:, 1].min() >= cfg.min_tree_gap - 1e-6          # hard-core spacing holds


def test_spawn_is_collision_free_and_deterministic():
    cfg = replace(BASE, n_env=4, n_uav=4, density_mean=0.05, seed=5, relief=10.0)
    s1, s2 = Sim(cfg), Sim(cfg)
    assert torch.equal(s1.pos, s2.pos)
    st = s1.state()
    assert not st["hit_tree"].any() and not st["hit_uav"].any() and not st["hit_ground"].any()
    a = torch.rand(4, 4, 3) * 2 - 1
    for _ in range(100):
        s1.step(a); s2.step(a)
    assert torch.equal(s1.pos, s2.pos)


def test_tilt_matches_acceleration():
    # steady horizontal acceleration a (unsaturated) => pitch = atan(a/g)
    sim = Sim(BASE); sim.yaw.zero_()
    s = sim.step(torch.tensor([0.2, 0, 0]).expand(2, 1, 3).contiguous())
    a_expect = BASE.k_vel * 1.6
    assert s["pitch"][0, 0].item() == pytest.approx(math.atan(a_expect / G), rel=1e-3)
    assert s["roll"][0, 0].abs().item() < 1e-6


def test_attitude_lag_smooths_step_response():
    cfg = replace(BASE, tau_att=0.10)
    sim = Sim(cfg); sim.yaw.zero_()
    s1 = sim.step(torch.tensor([0.2, 0, 0]).expand(2, 1, 3).contiguous())
    a_expect = cfg.k_vel * 1.6
    p_inst = math.atan(a_expect / G)
    alpha = 1.0 - math.exp(-cfg.dt / cfg.tau_att)
    assert s1["pitch"][0, 0].item() == pytest.approx(alpha * p_inst, rel=1e-3)
    assert s1["pitch"][0, 0].item() < 0.5 * p_inst


def test_command_filter_and_integral_wind_rejection():
    cfg_f = replace(BASE, tau_cmd=0.08)
    s_raw = Sim(BASE); s_raw.yaw.zero_()
    s_flt = Sim(cfg_f); s_flt.yaw.zero_()
    a = torch.tensor([0.2, 0, 0]).expand(2, 1, 3).contiguous()   # unsaturated: linear comparison
    s_raw.step(a); s_flt.step(a)
    beta = 1.0 - math.exp(-cfg_f.dt / cfg_f.tau_cmd)
    assert s_flt.vel[0, 0, 0].item() == pytest.approx(beta * s_raw.vel[0, 0, 0].item(), rel=1e-3)

    cfg_w = replace(BASE, k_drag=0.3, k_vel_i=1.0, canopy_shelter=1.0, cruise_agl=(10, 10), wind_ref_h=10.0, wind_speed=(4, 4))
    sim_w, _ = run(cfg_w, [0, 0, 0], 20.0)
    assert sim_w.vel[0, 0, :2].norm().item() < 0.02
