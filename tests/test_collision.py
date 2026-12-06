"""Contact response (Cfg.collision = "slide") against geometric facts: the UAV must never end up inside a solid, must lose only the velocity
INTO it, must still slide along it, and the contact must still be reported. "flag" mode keeps the old pass-through behaviour."""
from dataclasses import replace

import pytest
import torch

from test_sensors import BASE, tree_world
from uavsim import Sim
from uavsim.sensors import G

SLIDE = replace(BASE, collision="slide")


def run(cfg, tree, pos, act, seconds, n_uav=1, vel=None):
    sim = Sim(replace(cfg, n_uav=n_uav), tree)
    sim.pos[0] = torch.tensor(pos, dtype=torch.float32); sim.yaw.zero_(); sim.vel.zero_()
    if vel is not None:
        sim.vel[0] = torch.tensor(vel, dtype=torch.float32)
    a = torch.tensor(act, dtype=torch.float32).expand(1, n_uav, -1).contiguous()
    tr, hits = [], []
    for _ in range(round(seconds / cfg.dt)):
        s = sim.step(a); tr.append((sim.pos.clone(), sim.vel.clone())); hits.append(s)
    return sim, tr, hits


def test_trunk_is_solid_and_the_uav_slides_along_it():
    tree = lambda: tree_world(SLIDE, x=10.0, r=0.5, h=30.0, cb=40.0)
    sim, tr, hits = run(SLIDE, tree(), (0, 0, 5), (1.0, 0.0, 0.0, 0.0)[:3], 6.0)      # straight at the trunk at 8 m/s
    w = sim.world
    sdf = torch.stack([w.trunk_contact(p[..., 0], p[..., 1], p[..., 2])[0][0, 0] for p, _ in tr])
    assert sdf.min().item() >= SLIDE.uav_r - 1e-3                                      # never inside the safety radius
    assert sim.vel[0, 0, 0].abs().item() < 0.2                                          # stopped against it
    assert any(bool(h["hit_trunk"][0, 0]) for h in hits)                                # and the contact was reported
    # push diagonally: the normal component is removed, the tangential one survives
    sim, tr, hits = run(SLIDE, tree(), (0, 0, 5), (0.7, 0.7, 0.0), 6.0)
    assert sim.pos[0, 0, 1].item() > 3.0                                                # slid sideways (left) past the trunk line
    assert sim.pos[0, 0, 0].item() > 8.0                                                # ... and got around it
    flag = replace(SLIDE, collision="flag")
    sim_f, tr_f, _ = run(flag, tree_world(flag, x=10.0, r=0.5, h=30.0, cb=40.0), (0, 0, 5), (1.0, 0.0, 0.0), 6.0)
    assert sim_f.pos[0, 0, 0].item() > 10.5                                             # flag mode: flies straight through the trunk


def test_ground_is_solid_in_altitude_mode():
    cfg = replace(SLIDE, relief=0.0)
    sim, tr, hits = run(cfg, tree_world(cfg, x=500.0), (0, 0, 3), (0.0, 0.0, 0.0, -1.0), 4.0)    # dive at full climb rate
    z = torch.stack([p[0, 0, 2] for p, _ in tr])
    assert z.min().item() >= cfg.min_clear - 1e-3                                       # never below the clearance
    assert abs(sim.vel[0, 0, 2].item()) < 0.3                                           # the downward velocity was removed
    assert any(bool(h["hit_ground"][0, 0]) for h in hits)


def test_uav_uav_contact_separates_and_stops_the_approach():
    cfg = replace(SLIDE, relief=0.0)
    tree = tree_world(replace(cfg, n_uav=2), x=500.0)
    sim = Sim(replace(cfg, n_uav=2), tree)
    sim.pos[0, 0] = torch.tensor([-5.0, 0.0, 5.0]); sim.pos[0, 1] = torch.tensor([5.0, 0.0, 5.0])
    sim.vel.zero_(); sim.yaw[0] = torch.tensor([0.0, 3.1415927])                       # facing each other
    a = torch.tensor([[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
    dmin, touched, d_pressed = 1e9, False, None
    for k in range(300):
        s = sim.step(a)
        dmin = min(dmin, (sim.pos[0, 0] - sim.pos[0, 1]).norm().item()); touched |= bool(s["hit_uav"].any())
        if k == 90:
            d_pressed = (sim.pos[0, 0] - sim.pos[0, 1]).norm().item()
    assert dmin >= 2 * cfg.uav_r - 1e-2 and touched                                     # head-on: they bump and never overlap
    assert d_pressed < 2 * cfg.uav_r + 0.05                                             # 0.6 s after impact they are still pressed together
    # (a perfectly head-on push is an unstable equilibrium: a 1e-3 m perturbation eventually lets them slip past each other, like spheres)
    flag = Sim(replace(cfg, collision="flag", n_uav=2), tree_world(replace(cfg, n_uav=2), x=500.0))
    flag.pos[0, 0] = torch.tensor([-5.0, 0.0, 5.0]); flag.pos[0, 1] = torch.tensor([5.0, 0.0, 5.0]); flag.vel.zero_(); flag.yaw[0] = torch.tensor([0.0, 3.1415927])
    d = 1e9
    for _ in range(300):
        flag.step(a); d = min(d, (flag.pos[0, 0] - flag.pos[0, 1]).norm().item())
    assert d < 2 * cfg.uav_r - 0.2                                                      # flag mode lets them pass through each other


def test_slide_mode_keeps_the_trajectory_when_nothing_is_touched():
    cfg = replace(BASE, relief=0.0)
    tree = lambda c: tree_world(c, x=500.0)
    s1, _, _ = run(cfg, tree(cfg), (0, 0, 5), (0.5, -0.3, 0.2), 3.0)
    c2 = replace(cfg, collision="slide")
    s2, _, _ = run(c2, tree(c2), (0, 0, 5), (0.5, -0.3, 0.2), 3.0)
    assert torch.allclose(s1.pos, s2.pos, atol=1e-5) and torch.allclose(s1.vel, s2.vel, atol=1e-5)    # resolution is a no-op in free flight
