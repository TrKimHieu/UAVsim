"""The calibration tool must recover known parameters from a log the sim generated with them."""
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from test_sensors import BASE, tree_world
from uavsim import Sim, calibrate


def log(cfg, cmds):
    sim = Sim(cfg, tree_world(cfg, x=500.0)); sim.yaw.zero_(); sim.pos[..., :2] = 0
    vel = []
    for c in cmds:
        sim.step(torch.tensor([[[c, 0.0, 0.0]]], dtype=torch.float32)); vel.append(sim.vel[0, 0, :2].numpy().copy())
    return np.array(vel)


def test_fit_velocity_loop_recovers_gain_and_top_speed():
    cfg = replace(BASE, k_vel=3.0, v_max=6.0)                       # not the defaults
    rng = np.random.default_rng(0)
    cmd = np.convolve(rng.uniform(-0.25, 0.25, 600), np.ones(25) / 25, "same")      # smooth, unsaturated (a <= 4.5 < g tan(tilt))
    vel = np.r_[[[0.0, 0.0]], log(cfg, cmd)]                          # sample 0 = at rest, before the first command acts
    fit = calibrate.fit_velocity_loop(cmd, vel[:, 0], cfg.dt)
    assert fit["k_vel"] == pytest.approx(3.0, rel=0.02) and fit["v_max"] == pytest.approx(6.0, rel=0.02)
    assert calibrate.apply(BASE, fit).k_vel == pytest.approx(fit["k_vel"])


def test_fit_limits_recovers_the_tilt_limit_from_aggressive_flight():
    cfg = replace(BASE, tilt_max=0.45, v_max=10.0)
    cmd = np.tile(np.r_[np.ones(60), -np.ones(60)], 6)                                # bang-bang: saturates the acceleration
    fit = calibrate.fit_limits(log(cfg, cmd), cfg.dt)
    assert fit["tilt_max"] == pytest.approx(0.45, rel=0.03)
    assert 0.4 * cfg.v_max < fit["v_top"] <= cfg.v_max * 1.001                         # 1.2 s bursts reach ~5.7 m/s, never above the cap


def test_nonsense_log_is_rejected():
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError):
        calibrate.fit_velocity_loop(rng.uniform(-1, 1, 200), np.cumsum(rng.uniform(0, 1, 200)), 0.02)   # velocity only grows: not a stable loop
