"""Pad sensor geometry and the mission tasks (landing, search, team search, pursuit): mechanics checked on controlled worlds."""
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from test_sensors import BASE, tree_world
from uavsim import Cfg, Sim
from uavsim.env import UAVEnv
from uavsim.mission import CommCfg, FindCfg, FindPadTask, LandCfg, LandTask, PursuitCfg, PursuitTask, TeamFindPadTask
from uavsim.sensors import SensorCfg, Sensors

FLAT = replace(BASE, size=100.0, res=1.0, n_env=1, n_uav=1, seed=2)


# ---------------------------------------------------------------- the pad sensor
def pad_view(sim, sens, pos, yaw, pad):
    sim.pos[0, 0] = torch.tensor(pos, dtype=torch.float32); sim.yaw[0, 0] = yaw
    sim.pads = torch.tensor([[pad]], dtype=torch.float32)
    sens.update(force=True)
    return bool(sens.out["pad_seen"][0, 0]), sens.out["pad"][0, 0]


def test_pad_sensor_range_cone_and_occlusion():
    sim = Sim(FLAT, tree_world(FLAT, x=10.0, r=0.5, h=30.0, cb=40.0))                 # a tall trunk at (10, 0)
    s = Sensors(sim, SensorCfg(pad_sigma=0.0), names=("pad",))
    seen, rel = pad_view(sim, s, (0, 20, 8), 0.0, (20, 20, 0))                           # 20 m ahead, 8 m below, nothing in between
    assert seen and torch.allclose(rel, torch.tensor([20.0, 0.0, -8.0]), atol=1e-3)     # reported in the body frame, exactly
    assert not pad_view(sim, s, (0, 20, 8), math.pi, (20, 20, 0))[0]                     # behind the UAV: outside the cone
    assert not pad_view(sim, s, (0, 20, 8), 0.0, (60, 20, 0))[0]                         # beyond pad_range (40 m)
    assert not pad_view(sim, s, (0, 0, 8), 0.0, (20, 0, 0))[0]                           # the trunk at (10, 0) is exactly in the way
    # the rule: the angle between the line to the pad and the cone axis (35 deg below forward) must be < 65 deg
    for yaw_deg, expect in ((0, True), (60, True), (100, False), (180, False)):
        got = pad_view(sim, s, (0, 20, 8), math.radians(yaw_deg), (20, 20, 0))[0]
        u = np.array([20.0, 0.0, -8.0]) / np.linalg.norm([20.0, 0.0, -8.0])
        yaw = math.radians(yaw_deg)
        axis = np.array([math.cos(yaw) * math.cos(math.radians(35)), math.sin(yaw) * math.cos(math.radians(35)), -math.sin(math.radians(35))])
        assert got == (np.degrees(np.arccos(u @ axis)) < 65) == expect, yaw_deg


# ---------------------------------------------------------------- landing
LAND_CFG = replace(FLAT, n_env=8, collision="slide", density_mean=0.0)


def land_env(**kw):
    return UAVEnv(LAND_CFG, LandTask(), sensors=("pad",), altitude_control=True, crash_on_ground=False, episode_s=60.0, **kw)


def scripted_lander(obs, env, descend=True, fast=False):
    b = obs["pad_est"] * env.sensor_cfg.pad_range                                         # body-frame vector to the pad
    agl = obs["proprio"][..., 5]
    dh = b[..., :2].norm(dim=-1)
    a = torch.zeros(*b.shape[:2], 4)
    a[..., :2] = (b[..., :2] * 0.08).clamp(-0.5, 0.5)
    target = (dh * 0.5).clamp(min=0.2)
    vz = -((agl - target) * 0.8).clamp(0, 1.2) if descend else torch.zeros_like(agl)
    a[..., 3] = -1.0 if fast else vz / env.cfg.climb_max
    return a


def run_land(policy, episodes=16):
    env = land_env(); obs, _ = env.reset(seed=0)
    while env.outcomes["episodes"] < episodes:
        obs, *_ = env.step(policy(obs, env))
    return env.outcomes


def test_scripted_pilot_lands_on_the_pad():
    o = run_land(scripted_lander)
    assert o["success"] / o["episodes"] >= 0.8, o                                         # the task is solvable and success is detected


def test_landing_failures_are_failures():
    env = land_env(); obs, _ = env.reset(seed=1)
    o = run_land(lambda ob, e: scripted_lander(ob, e, fast=True))                         # dives at full climb rate: too fast / off the pad
    assert o["success"] == 0 and o["episodes"] >= 16
    o = run_land(lambda ob, e: torch.cat([torch.zeros(*ob["pad_est"].shape[:2], 3), torch.full((*ob["pad_est"].shape[:2], 1), -0.3)], -1))   # straight down, never goes to the pad
    assert o["success"] == 0                                                              # touches the ground 8-25 m from the pad: not a landing


def test_land_task_demands_its_environment():
    cfg = replace(LAND_CFG, collision="flag")
    with pytest.raises(ValueError, match="slide"):
        UAVEnv(cfg, LandTask(), sensors=("pad",), altitude_control=True, crash_on_ground=False)
    with pytest.raises(ValueError, match="pad"):
        UAVEnv(LAND_CFG, LandTask(), sensors=("lidar2d",), altitude_control=True, crash_on_ground=False)
    with pytest.raises(ValueError, match="crash_on_ground"):
        UAVEnv(LAND_CFG, LandTask(), sensors=("pad",), altitude_control=True)


# ---------------------------------------------------------------- search
SEARCH = replace(FLAT, cruise_agl=(25.0, 25.0), density_mean=0.0)


def put(env, pos, yaw=0.0, d=0):
    env.sim.pos[0, d] = torch.tensor(pos, dtype=torch.float32); env.sim.yaw[0, d] = yaw; env.sim.vel[0, d] = 0


def test_coverage_map_marks_exactly_the_cells_in_the_sensor_cone():
    env = UAVEnv(SEARCH, FindPadTask(FindCfg(grid=10)), sensors=("pad",), auto_reset=False, episode_s=100)
    put(env, (-45.0, -45.0, 25.0))
    env.task.truth[:] = False; env.task.seen_by[:] = False
    env.step(torch.zeros(1, 1, 3))                                                        # first update marks the cells in the cone
    fp = env.task._footprint()[0, 0]
    assert bool(fp.any()) and (env.task.visited[0] == fp).all()
    assert env.task.own_new[0, 0] == fp.sum() and env.task.team_new[0, 0] == fp.sum()
    env.step(torch.zeros(1, 1, 3))
    assert env.task.own_new[0, 0] == 0                                                    # nothing new while hovering


def test_finding_then_reaching_the_pad_pays_once_and_succeeds():
    env = UAVEnv(SEARCH, FindPadTask(FindCfg(found_bonus=5.0, reach_bonus=20.0, cover_gain=0.0, time_penalty=0.0)),
                 sensors=("pad",), auto_reset=False, episode_s=100)
    env.sens.c = replace(env.sens.c, pad_sigma=0.0)
    env.sim.pads = torch.tensor([[[10.0, 0.0, 0.0]]])
    put(env, (-20.0, 0.0, 25.0))                                                          # 30 m from the pad, facing it, 25 m up
    _, r, term, _, _ = env.step(torch.zeros(1, 1, 3))
    assert bool(env.task.tracker.known[0, 0]) and r[0, 0].item() == pytest.approx(5.0, abs=1e-4)   # found: bonus
    _, r, term, _, _ = env.step(torch.zeros(1, 1, 3))
    assert r[0, 0].item() == pytest.approx(0.0, abs=1e-4) and not bool(term[0, 0])        # paid once
    est = env.task.tracker.est[0, 0]
    assert torch.allclose(est[:2], torch.tensor([10.0, 0.0]), atol=1e-3)                  # the estimate is the pad (no noise here)
    put(env, (8.0, 2.0, 25.0))                                                            # within reach_r = 5 m horizontally
    _, r, term, _, info = env.step(torch.zeros(1, 1, 3))
    assert bool(term[0, 0]) and r[0, 0].item() > 15.0 and bool(env.task.success()[0, 0])


def test_team_broadcast_and_shared_map():
    cfg = replace(SEARCH, n_uav=3)
    env = UAVEnv(cfg, TeamFindPadTask(FindCfg(found_bonus=5.0, cover_gain=0.0, time_penalty=0.0, comm=CommCfg("oracle"))), sensors=("pad",), auto_reset=False, episode_s=100)
    env.sens.c = replace(env.sens.c, pad_sigma=0.0)
    env.sim.pads = torch.tensor([[[10.0, 0.0, 0.0]]])
    put(env, (-20.0, 0.0, 25.0), 0.0, d=0)                                                # sees the pad
    put(env, (45.0, 45.0, 25.0), 0.0, d=1); put(env, (45.0, -45.0, 25.0), 0.0, d=2)       # far away, looking at nothing
    _, r, *_ = env.step(torch.zeros(1, 3, 3))
    assert env.task.tracker.known.all()                                                   # everybody learned it from ONE detection
    assert torch.allclose(env.task.tracker.est[0, 1, :2], torch.tensor([10.0, 0.0]), atol=1e-3)
    assert r[0, 0].item() == pytest.approx(5.0 + 2.0, abs=1e-4) and r[0, 1].item() == pytest.approx(5.0, abs=1e-4)   # finder +2 extra
    o = env.obs()
    assert o["others"].shape == (1, 3, 6) and o["pad_known"].min() == 1.0
    assert (o["pad_est"][0, 1, :2].norm() > 0.1)                                          # a UAV that never saw it now has a vector to it


# ---------------------------------------------------------------- pursuit
def test_pursuit_capture_rewards_termination_and_the_slower_evader():
    cfg = replace(FLAT, n_uav=2, cruise_agl=(25.0, 25.0), density_mean=0.0)
    env = UAVEnv(cfg, PursuitTask(PursuitCfg(capture_r=4.0, capture_bonus=20.0, time_penalty=0.0, survive=0.0)),
                 sensors=(), auto_reset=False, episode_s=100)
    put(env, (0.0, 0.0, 25.0), d=0); put(env, (3.0, 0.0, 25.0), d=1)                      # 3 m apart: inside capture_r
    env.task.dist = (env.sim.pos[:, 0] - env.sim.pos[:, 1]).norm(dim=-1); env.task.prev = env.task.dist.clone()
    _, r, term, _, info = env.step(torch.zeros(1, 2, 3))
    assert term.all() and bool(info["env_done"][0])                                       # capture ends it for both
    assert r[0, 0].item() > 19.0 and r[0, 1].item() < -19.0                               # pursuer +20, evader -20
    assert bool(env.task.success()[0, 0]) and not bool(env.task.success()[0, 1])         # "success" belongs to the pursuer
    env2 = UAVEnv(cfg, PursuitTask(PursuitCfg(evader_speed=0.5)), sensors=(), auto_reset=False, episode_s=100)
    put(env2, (-30.0, 0.0, 25.0), d=0); put(env2, (-30.0, 30.0, 25.0), d=1)
    env2.sim.vel.zero_(); x0 = env2.sim.pos[0, :, 0].clone()
    for _ in range(25):                                                                   # both ordered full speed ahead (+x), 2.5 s
        env2.step(torch.tensor([[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]))
    dx = env2.sim.pos[0, :, 0] - x0
    assert dx[1].item() == pytest.approx(0.5 * dx[0].item(), rel=0.15)                    # the evader moves at half the pursuer's speed


# ------------------------------------------------------------------ search: coverage, comm ladder, lawnmower
def _team(mode, n_uav=3, envs=3, seed=2, **comm):
    import sys, os
    from uavsim.mission import CommCfg, FindCfg, TeamFindPadTask
    cfg = Cfg(n_env=envs, n_uav=n_uav, size=200.0, res=1.0, seed=seed, device="cpu", cruise_agl=(25.0, 30.0))
    return UAVEnv(cfg, TeamFindPadTask(FindCfg(comm=CommCfg(mode, **comm))), sensors=("pad",), episode_s=60.0, auto_reset=False)


def test_coverage_uses_the_sensor_cone():
    env = _team("range")
    t = env.task
    fp = t._footprint()                                              # (E, D, g, g)
    pts = t.cells[:, None].expand(-1, 3, -1, -1)
    direct = env.sens.pad_footprint(t.cells).reshape(fp.shape)
    assert bool((fp == direct).all()) and bool(fp.any())             # one source of truth
    d = (t.cells[:, None, :, :2] - env.sim.pos[:, :, None, :2]).norm(dim=-1).reshape(fp.shape)
    assert float(d[fp].max()) <= 40.0 + 1e-3                         # nothing farther than the sensor range counts as surveyed


def test_comm_ladder_links():
    for mode, expect in (("none", 0.0), ("oracle", 1.0)):
        env = _team(mode)
        assert float(env.task.link_rate().mean()) == expect
    env = _team("range", range=1.0)                                  # nobody within 1 m at the start
    assert float(env.task.link_rate().sum()) == 0.0
    env = _team("range", range=1e4)
    assert float(env.task.link_rate().mean()) == 1.0
    env = _team("range", range=1e4, drop=1.0)                        # every link fails
    env.step(torch.zeros(3, 3, 3)); assert float(env.task.link_rate().sum()) == 0.0


def test_range_comm_merges_maps_and_pad_but_none_does_not():
    for mode, shared in (("range", True), ("none", False)):
        env = _team(mode, range=1e4)
        t = env.task
        env.sens.out["pad_seen"][:] = False                          # nobody detects anything by itself in this test
        t.tracker.known[:] = False
        t.belief[:, 0] = True                                        # UAV 0 knows everything; the others do not
        t.tracker.known[:, 0] = True; t.tracker.est[:, 0] = torch.tensor([1.0, 2.0, 3.0])
        t.update(torch.zeros(3, 3, dtype=torch.bool), torch.ones(3, 3, dtype=torch.bool))
        assert bool(t.belief[:, 1].all()) == shared and bool(t.tracker.known[:, 2].all()) == shared
        if shared:
            assert torch.allclose(t.tracker.est[:, 2], torch.tensor([1.0, 2.0, 3.0]))


def test_learned_comm_adds_message_channels_and_delivers_the_mean():
    env = _team("learned", range=1e4, msg_dim=4)
    assert env.action_dim == env.base_action_dim + 4 and "msg" in env.obs_spec()
    a = torch.zeros(3, 3, env.action_dim); a[:, 0, 3:] = 5.0         # UAV 0 shouts +tanh(5) on every channel
    o, *_ = env.step(a)
    assert float(o["msg"][:, 1].min()) == pytest.approx(0.5, abs=1e-3) and float(o["msg"][:, 0].abs().max()) < 1e-6   # UAVs 1 and 2 hear the mean of their two neighbours (1 and 0): 0.5; UAV 0 hears only silence
    env2 = _team("none")
    assert env2.action_dim == env2.base_action_dim and "msg" not in env2.obs_spec()


def test_team_reward_counts_new_cells_once():
    env = _team("range")
    t = env.task
    t.truth[:] = True                                                # nothing left to survey
    t.seen_by[:] = True
    t.update(torch.zeros(3, 3, dtype=torch.bool), torch.ones(3, 3, dtype=torch.bool))
    assert float(t.team_new.sum()) == 0.0 and float(t.own_new.sum()) == 0.0
    assert float(t.overlap().max()) > 0.5                            # 3 UAVs each "saw" everything: heavy redundancy


def test_lawnmower_finds_the_pad_and_beats_a_random_walk():
    from uavsim import policies as P
    env = _team("range", envs=4, seed=7)
    env.episode_s = 150.0
    res = {}
    for name, pol in (("lawn", P.lawnmower), ("walk", P.random_walk)):
        P._LAWN.clear()
        obs, _ = env.reset(seed=11)
        for _ in range(int(150.0 / env.dt)):
            obs, *_ , info = env.step(pol(obs, env))
            if bool(info["env_done"].all()):
                break
        res[name] = float(env.task.success().any(-1).float().mean())
    assert res["lawn"] >= 0.75 and res["lawn"] > res["walk"], res


def test_message_ablation_cuts_or_scrambles_what_arrives():
    env = _team("learned", range=1e4, msg_dim=4, envs=3)
    a = torch.zeros(3, 3, env.action_dim); a[0, 0, 3:] = 5.0         # only env 0 / UAV 0 speaks
    env.step(a)
    base = env.task.observe()["msg"]
    assert float(base[0, 1].min()) > 0.4 and float(base[1:].abs().max()) == 0.0
    env.task.ablate_msg = "zero"
    assert float(env.task.observe()["msg"].abs().max()) == 0.0
    env.task.ablate_msg = "shuffle"
    sh = env.task.observe()["msg"]
    assert float(sh[0].abs().max()) == 0.0 and float(sh[1, 1].min()) > 0.4   # env 0's message now arrives in env 1
    env.task.ablate_msg = None
    assert torch.equal(env.task.observe()["msg"], base)


def test_search_observes_the_heading():
    env = _team("range", envs=2)
    env.sim.yaw[:] = torch.tensor([[0.0, 1.0, 2.0], [-1.0, 3.0, 0.5]])
    o = env.task.observe()["heading"]
    assert o.shape == (2, 3, 2)
    assert torch.allclose(o[..., 0], env.sim.yaw.cos()) and torch.allclose(o[..., 1], env.sim.yaw.sin())
    from uavsim.mission import FindCfg, TeamFindPadTask
    cfg = Cfg(n_env=1, n_uav=2, size=200.0, res=1.0, seed=2, device="cpu", cruise_agl=(25.0, 30.0))
    off = UAVEnv(cfg, TeamFindPadTask(FindCfg(heading=False)), sensors=("pad",), auto_reset=False)
    assert "heading" not in off.obs_spec() and "heading" not in off.obs()
