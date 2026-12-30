"""Pad sensor geometry and the mission tasks (landing, search, team search, pursuit): mechanics checked on controlled worlds."""
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from test_sensors import BASE, tree_world
from uavsim import Cfg, Sim
from uavsim.env import UAVEnv
from uavsim.mission import LandCfg, LandTask, SURVEY_PHYSICS, SurveyLandCfg, SurveyLandTask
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


def test_land_task_exposes_pad_close_and_prev_action():
    env = land_env()
    obs, _ = env.reset(seed=0)
    assert obs["pad_close"].shape == (8, 1, 3) and obs["prev_action"].shape == (8, 1, 4)
    assert obs["motion_hist"].shape == (8, 1, 20)
    assert torch.allclose(obs["prev_action"], torch.zeros_like(obs["prev_action"]))
    assert torch.allclose(obs["motion_hist"], torch.zeros_like(obs["motion_hist"]))
    a = torch.tensor([0.3, -0.2, 0.1, -0.1]).expand(8, 1, 4).contiguous()
    obs2, *_ = env.step(a)
    assert torch.allclose(obs2["prev_action"], a)
    assert (obs2["pad_close"].abs() <= 1.0).all()
    obs3, *_ = env.step(a)
    assert obs3["motion_hist"][:, :, 6:10].allclose(a)


def test_ppo_squashed_gaussian_and_running_norm_roundtrip(tmp_path):
    from uavsim.rl import PPO
    env = land_env()
    ppo = PPO(env, {"agent": [0]}, ["proprio", "pad_est", "pad_close", "pad_known", "prev_action", "motion_hist"], horizon=8)
    log = ppo.train(iterations=2)
    assert len(log) == 2 and all(np.isfinite(v) for k, v in log[-1].items() if isinstance(v, (int, float)))
    ckpt = tmp_path / "p.pt"
    ppo.save(str(ckpt))
    obs, _ = env.reset(seed=1)
    a1 = ppo.policy(deterministic=True)(obs)
    ppo2 = PPO(env, {"agent": [0]}, ["proprio", "pad_est", "pad_close", "pad_known", "prev_action", "motion_hist"], horizon=8)
    ppo2.load(str(ckpt))
    a2 = ppo2.policy(deterministic=True)(obs)
    assert torch.allclose(a1, a2, atol=1e-6) and (a1.abs() <= 1.0).all()


def test_lidar3d_obstacles_only_drops_flat_ground_and_action_slew_clamps():
    sim = Sim(FLAT, tree_world(FLAT, x=10.0, r=0.5, h=30.0, cb=40.0))
    sim.pos[0, 0] = torch.tensor([0.0, 20.0, 2.0]); sim.yaw[0, 0] = 0.0
    sc_all = SensorCfg(lidar3d_az=8, lidar3d_el=(-30.0, 0.0, 2), lidar3d_range=(0.15, 16.0), lidar_dropout=0.0, lidar3d_obstacles_only=False)
    sc_obs = replace(sc_all, lidar3d_obstacles_only=True)
    s_all, s_obs = Sensors(sim, sc_all, names=("lidar3d",)), Sensors(sim, sc_obs, names=("lidar3d",))
    s_all.update(force=True); s_obs.update(force=True)
    assert (s_all.out["lidar3d_kind"] == 1).any()
    assert not (s_obs.out["lidar3d_kind"] == 1).any()

    cfg = replace(LAND_CFG, action_slew=0.25)
    env = UAVEnv(cfg, LandTask(), sensors=("pad",), altitude_control=True, crash_on_ground=False)
    env.reset(seed=0)
    obs, *_ = env.step(torch.ones(8, 1, 4))
    assert torch.allclose(obs["prev_action"], torch.full((8, 1, 4), 0.25))
    env.task.set_progress(0.85)
    assert env.task._smooth_s == pytest.approx(1.0)


def test_lidar_proximity_encoding_and_non_saturating_tree_barrier():
    from uavsim.rl.ppo import Encoder
    sc = SensorCfg(lidar3d_az=8, lidar3d_el=(-16.0, 12.0, 3), lidar3d_range=(0.15, 16.0), lidar3d_obstacles_only=True)
    env = UAVEnv(LAND_CFG, LandTask(), sensors=("pad", "lidar3d"), sensor_cfg=sc, altitude_control=True, crash_on_ground=False)
    enc = Encoder(env.obs_spec(), ["lidar3d"], lidar_prox_scale=3.5)
    n = 8 * 3
    mk = lambda r: {"lidar3d": torch.full((1, 1, n), r)}
    p_far, p_mid, p_close, p_max = enc(mk(12.0)).mean().item(), enc(mk(4.0)).mean().item(), enc(mk(1.0)).mean().item(), enc(mk(16.0)).mean().item()
    assert p_max == pytest.approx(0.0, abs=1e-6)
    assert 0.0 < p_far < p_mid < p_close < 1.0
    assert (p_close - p_mid) > (p_mid - p_far)                               # much higher sensitivity near obstacles

    # Non-saturating barrier: moving from 0.6 m to 0.35 m from a trunk must still strongly increase penalty
    obs, _ = env.reset(seed=0)
    env.step(torch.zeros(8, 1, 4))
    env.task._trunk_c.fill_(0.60); env.task._crown_c.fill_(2.0); env.task.prev3 = env.task.dist3.clone()
    r_060 = env.task.reward().mean().item()
    env.task._trunk_c.fill_(0.35); env.task.prev3 = env.task.dist3.clone()
    r_035 = env.task.reward().mean().item()
    assert r_035 < r_060 - 0.1


def test_evaluate_reports_failure_breakdown_and_terminal_metrics():
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
    from missions import evaluate
    env = land_env(auto_reset=False)
    res = evaluate(env, scripted_lander, batches=1, max_steps=120)
    a0 = res["agent0"]
    for k in ("success", "collision", "timeout", "hit_trunk", "hit_crown", "bad_touchdown",
              "mean_touch_dist_m", "mean_touch_vh_m_s", "mean_touch_vz_m_s",
              "term_action_rate", "term_att_rate_deg_s", "term_yaw_rate_deg_s",
              "forward_flight_frac", "backward_flight_frac", "mean_agl_m", "frac_above_14m", "mean_speed_m_s"):
        assert k in a0, k
    assert a0["success"] > 0.5 and a0["mean_touch_vz_m_s"] is not None and a0["term_att_rate_deg_s"] is not None


# ---------------------------------------------------------------- survey, then land
SURVEY_CFG = replace(FLAT, n_env=8, density_mean=0.0, **{k: v for k, v in SURVEY_PHYSICS.items()})


def survey_env(min_pad_dist=30.0):
    task = SurveyLandTask(SurveyLandCfg(min_pad_dist=min_pad_dist))
    return UAVEnv(SURVEY_CFG, task, sensors=("pad",), altitude_control=True, crash_on_ground=False, episode_s=120.0)


def test_survey_spawn_is_far_from_an_unseen_pad():
    env = survey_env(); obs, _ = env.reset(seed=0); t = env.task
    d = (env.sim.pos[:, 0, :2] - env.sim.pads[:, 0, :2]).norm(dim=-1)
    assert (d >= 30.0 - 1e-3).all(), d                                            # the pad is out of reach of a glance
    assert (obs["proprio"][..., 5] >= 7.5).all() and (obs["proprio"][..., 5] <= 14.5).all()  # starts inside/under canopy (v0.4.2 altitude band)
    assert (obs["pad_known"] == 0).all() and (obs["pad_est"] == 0).all()          # nothing leaks about the pad
    assert obs["visited"].shape == (8, 1, 400) and 0 < t.visited.float().mean() < 0.2   # only the start footprint is surveyed
    # climbing above max_agl is penalized so UAV stays inside the forest envelope
    t.agl.fill_(10.0); t.prev3 = t.dist3.clone(); r_in = t.reward().mean().item()
    t.agl.fill_(20.0); t.prev3 = t.dist3.clone(); r_hi = t.reward().mean().item()
    assert r_hi < r_in - 5.0, (r_in, r_hi)


def test_survey_coverage_only_grows_and_pays_only_before_detection():
    env = survey_env(); env.reset(seed=1); t = env.task
    prev = t.visited.float().flatten(1).sum(1)
    for _ in range(120):
        a = torch.zeros(8, 1, 4); a[..., 0] = 0.8; a[..., 2] = 0.3                # fly forward, turning: sweeps new ground
        _, r, *_ = env.step(a)
        cur = t.visited.float().flatten(1).sum(1)
        assert (cur >= prev).all(); prev = cur
    assert (prev > 0.04 * 400).all()
    t._was_known[:] = True; t.new_cells[:] = 5.0; t._found[:] = False; t.c.w_nose = 0.0     # pad already known: surveying earns nothing
    assert (t.reward() - SurveyLandTask.__mro__[1].reward(t)).abs().max() == 0


def test_scripted_survey_pilot_finds_and_lands():
    from uavsim.policies import scripted_survey_lander
    env = survey_env(); obs, _ = env.reset(seed=0)
    while env.outcomes["episodes"] < 8:
        obs, *_ = env.step(scripted_survey_lander(obs, env))
    o = env.outcomes
    assert o["success"] / o["episodes"] >= 0.5, o                                 # solvable: sweep, detect, fly over, drop in
    assert (env.task.found_step >= 0).any()


def test_survey_ego_dual_bc_warmstart_and_roundtrip(tmp_path):
    from uavsim.policies import scripted_survey_lander
    from uavsim.rl import PPO
    env = survey_env(); obs, _ = env.reset(seed=0)
    keys = ["proprio", "pos", "heading", "visited", "pad_est", "pad_close", "pad_known", "prev_action", "motion_hist"]
    ppo = PPO(env, {"agent": [0]}, keys, horizon=8, ego_survey=True, dual_survey=True, hidden=(64, 64), critic_warmup=1)
    assert ppo.enc.dim < 200 and ppo.dual                                          # compact body-frame representation + phase-gated dual branches
    bc_st = ppo.bc_warmstart(scripted_survey_lander, rollouts=2, epochs=2, batch_size=32)
    assert bc_st["agent"]["samples"] > 0 and np.isfinite(bc_st["agent"]["mse_s"])
    log = ppo.train(iterations=2)
    assert len(log) == 2 and all(np.isfinite(v) for k, v in log[-1].items() if isinstance(v, (int, float)))
    ckpt = tmp_path / "survey_ego.pt"
    ppo.save(str(ckpt))
    obs, _ = env.reset(seed=2)
    a1 = ppo.policy(deterministic=True)(obs)
    ppo2 = PPO(env, {"agent": [0]}, keys, horizon=8, ego_survey=True, dual_survey=True, hidden=(64, 64))
    ppo2.load(str(ckpt))
    a2 = ppo2.policy(deterministic=True)(obs)
    assert torch.allclose(a1, a2, atol=1e-6) and (a1.abs() <= 1.0).all()


def test_survey_init_land_from_v042_matches_land_checkpoint():
    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
    from missions import PROPRIO_SCALE, build
    from uavsim.rl import PPO
    ckpt = os.path.join(os.path.dirname(__file__), "..", "models", "land_stage100.pt")
    if not os.path.exists(ckpt):
        pytest.skip("models/land_stage100.pt not present")
    env_l, spec_l = build("land", "cpu", 2, 0, auto_reset=True)
    ppo_l = PPO(env_l, spec_l.groups, spec_l.keys, scale=PROPRIO_SCALE, **(spec_l.ppo_hp or {}))
    ppo_l.load(ckpt)
    env_s, spec_s = build("survey_land", "cpu", 2, 0, auto_reset=True)
    ppo_s = PPO(env_s, spec_s.groups, spec_s.keys, scale=PROPRIO_SCALE, **spec_s.ppo_hp)
    ppo_s.init_land_from(ckpt)
    obs_l, _ = env_l.reset(seed=5)
    obs_l["pad_known"] = torch.ones_like(obs_l["pad_known"])
    obs_s = {**obs_l, "pos": torch.zeros(2, 1, 2), "heading": torch.tensor([[[1.0, 0.0]], [[1.0, 0.0]]]), "visited": torch.zeros(2, 1, 400),
             "free_dist": torch.ones(2, 1, 96), "search_goal": torch.zeros(2, 1, 3), "terrain": torch.zeros(2, 1, 3), "plan": torch.zeros(2, 1, 4)}
    a_l = ppo_l.policy(deterministic=True)(obs_l)
    a_s = ppo_s.policy(deterministic=True)(obs_s)
    assert (a_l - a_s).abs().max() < 1e-5, (a_l - a_s).abs().max()


def test_guidance_remembers_a_trunk_and_reports_the_free_distance():
    """One trunk 5 m ahead on flat ground: once seen, `free_dist` in that body direction is the exact corridor distance, it survives the lidar
    going blind, the other side stays free, and an env reset forgets it."""
    from uavsim.guidance import Guidance
    env = survey_env(); env.reset(seed=0); g = env.task.guide
    env.sim.yaw.zero_(); g.high = torch.zeros(8, dtype=torch.bool)
    pos, agl = env.sim.pos[:, 0], torch.full((8,), 4.0)
    g.buf = torch.full((8, 3, 4, 3), 1e4)
    g.buf[:, 0, 0] = pos + torch.tensor([5.0, 0.0, 0.0])
    for _ in range(3):
        g._obstacles(agl)
        o = g.observe()["free_dist"][:, 0] * g.reach
        assert torch.allclose(o[:, 0], torch.full((8,), 5.0 - g.widths[0]), atol=1e-3)                    # straight ahead, corridor 0.8 m
        assert torch.allclose(o[:, g.n_az], torch.full((8,), 5.0 - g.widths[1]), atol=1e-3)               # corridor 1.3 m
        assert torch.allclose(o[:, g.n_az // 2], torch.full((8,), g.reach), atol=1e-3)                    # behind: free
    g.reset(torch.tensor([True] + [False] * 7), agl)
    o = g.observe()["free_dist"][:, 0] * g.reach
    assert o[0, 0] == pytest.approx(g.reach) and o[1, 0] == pytest.approx(5.0 - g.widths[0], abs=1e-3)


def test_survey_pilot_flies_a_forest_nose_first_without_spinning_or_hitting_it():
    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
    from missions import build
    from uavsim.policies import survey_pilot
    env, _ = build("survey_land", "cpu", 8, 3, auto_reset=False)
    obs, _ = env.reset(seed=0)
    yaw_rate, turned, nose = [], torch.zeros(8), []
    for _ in range(400):
        obs, *_ = env.step(survey_pilot(obs, env))
        live, r, v = env.active[:, 0], env.sim.rates[:, 0, 2], env.sim.vel[:, :, :2]
        yaw_rate.append(r[live].abs()); turned += env.last_action[:, 0, 2] * env.cfg.yaw_rate_max * env.dt * live
        vh = v.norm(dim=-1)[:, 0]
        nose.append((env.body_xy(v)[:, 0, 0] / vh.clamp(min=0.1))[live & (vh > 1.5)])
    assert int(env._coll.sum()) == 0 and not bool(env.task._bad_touch.any())       # 40 s under the canopy, real tree density
    assert math.degrees(float(torch.cat(yaw_rate).mean())) < 16.0                  # v0.5.2 span at 39 deg/s
    assert float(turned.abs().max()) < 4 * math.pi                                 # under 2 net turns in 40 s of patrol (spinning at 0.75 rad/s gives 4.8)
    assert float((torch.cat(nose) > 0.7).float().mean()) > 0.95                    # the nose points where the UAV is going


def test_survey_reward_charges_for_turning_and_for_flying_off_the_nose():
    env = survey_env(); env.reset(seed=0); t, sim = env.task, env.sim

    def r(vel_body, yaw_rate=0.0):
        c, s = sim.yaw.cos(), sim.yaw.sin()
        sim.vel[..., 0], sim.vel[..., 1] = c * vel_body[0] - s * vel_body[1], s * vel_body[0] + c * vel_body[1]
        sim.rates.zero_(); sim.rates[..., 2] = yaw_rate
        t._vh = sim.vel[..., :2].norm(dim=-1); t.agl.fill_(5.0); t._trunk_c.fill_(9.0); t._crown_c.fill_(9.0); t.new_cells.zero_()
        return t.reward()

    t.set_progress(1.0); assert not t.tracker.known.any()
    ahead = r((4.0, 0.0))
    assert torch.allclose(ahead - r((4.0, 0.0), 0.75), torch.full((8, 1), t.c.w_yaw_rate_final * 0.75 ** 2), atol=1e-5)     # full price while searching: no refund
    assert torch.allclose(r((3.9, 0.9)), ahead, atol=1e-5)                          # 13 deg off the nose: a normal dodge is free
    assert (r((0.0, 4.0)) < ahead - 0.05).all() and (r((-4.0, 0.0)) < r((0.0, 4.0)) - 0.05).all()      # sideways costs, backwards costs more
    assert torch.allclose(r((-1.0, 0.0)), r((1.0, 0.0)), atol=1e-5)                 # slow alignment over the pad may go any way


def test_dagger_reduces_the_imitation_loss():
    from uavsim.policies import survey_pilot
    from uavsim.rl import PPO
    env = survey_env(); env.reset(seed=0)
    keys = ["proprio", "pos", "heading", "visited", "pad_est", "pad_close", "pad_known", "prev_action", "motion_hist", "free_dist", "search_goal", "terrain"]
    ppo = PPO(env, {"agent": [0]}, keys, horizon=8, ego_survey=True, dual_survey=True, hidden=(64, 64))
    log = ppo.dagger(survey_pilot, iterations=6, warm=2, steps=20, batch=128, epochs_per_iter=10)
    assert log[-1]["loss"] < 0.6 * log[0]["loss"], [r["loss"] for r in log]
