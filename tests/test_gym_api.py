"""The adapters must pass the libraries' own checkers, be deterministic, and render without disturbing the simulation."""
from dataclasses import replace

import gymnasium as gym
import numpy as np
import pytest
import torch
from gymnasium.utils.env_checker import check_env
from pettingzoo.test import parallel_api_test

from uavsim import Cfg
from uavsim.gym_api import UAVGymEnv, UAVParallelEnv, UAVVectorEnv
from uavsim.task import HoverTask, NullTask, PointGoalCfg, PointGoalTask

SMALL = Cfg(size=100.0, res=1.0, relief=10.0, seed=3, density_mean=0.03)


def test_gymnasium_check_env_passes_for_every_task_and_action_mode():
    for kw in (dict(), dict(task=NullTask()), dict(task=HoverTask(), altitude_control=True),
               dict(sensors=("imu", "baro", "mag", "gnss", "rangefinder", "flow", "tof", "sonar"), altitude_control=True)):
        check_env(UAVGymEnv(SMALL, **kw), skip_render_check=True)


def test_every_sensor_fits_in_its_space():
    from uavsim.sensors import ALL
    env = UAVGymEnv(replace(SMALL, size=100.0), sensors=ALL, altitude_control=True)
    o, _ = env.reset(seed=0)
    for _ in range(12):
        o, r, term, trunc, _ = env.step(env.action_space.sample())
        assert env.observation_space.contains(o), [k for k, s in env.observation_space.spaces.items() if not s.contains(o[k])]
        if term or trunc:
            o, _ = env.reset()
    assert o["rgb"].dtype == np.uint8 and o["seg"].dtype == np.uint8


def test_gym_make_and_seeded_determinism():
    env = gym.make("UAVForest-v0", cfg=SMALL)
    a = env.reset(seed=7)[0]
    b = gym.make("UAVForest-v0", cfg=SMALL).reset(seed=7)[0]
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    act = [env.action_space.sample() for _ in range(15)]
    e1, e2 = UAVGymEnv(SMALL), UAVGymEnv(SMALL)
    e1.reset(seed=1); e2.reset(seed=1)
    for x in act:
        o1 = e1.step(x); o2 = e2.step(x)
        assert o1[1] == o2[1]
        for k in o1[0]:
            np.testing.assert_array_equal(o1[0][k], o2[0][k])


def test_sensor_suite_does_not_change_the_trajectory():
    a = UAVGymEnv(SMALL, sensors=("lidar2d",)); b = UAVGymEnv(SMALL, sensors=("lidar2d", "radar", "camera", "gnss"))
    a.reset(seed=4); b.reset(seed=4)
    rng = np.random.default_rng(0)
    for _ in range(25):
        x = rng.uniform(-1, 1, 3).astype(np.float32)
        oa, *_ = a.step(x); ob, *_ = b.step(x)
        np.testing.assert_allclose(oa["proprio"], ob["proprio"])                     # same flight, whatever is on board


def test_render_returns_a_frame_and_never_changes_the_simulation():
    plain = UAVGymEnv(SMALL); shown = UAVGymEnv(SMALL, render_mode="rgb_array")
    plain.reset(seed=5); shown.reset(seed=5)
    f = shown.render()
    assert f.dtype == np.uint8 and f.ndim == 3 and f.shape[2] == 3 and f.shape[0] == f.shape[1]
    assert f.std() > 5                                                                # not a blank image
    rng = np.random.default_rng(1)
    for _ in range(10):
        x = rng.uniform(-1, 1, 3).astype(np.float32)
        a, *_ = plain.step(x); b, *_ = shown.step(x); shown.render()
        np.testing.assert_array_equal(a["proprio"], b["proprio"])
    assert UAVGymEnv(SMALL).render() is None                                          # render_mode None: Gymnasium says render() -> None


def test_vector_env_autoreset_and_shapes():
    v = UAVVectorEnv(SMALL, num_envs=4, task=PointGoalTask(PointGoalCfg(goal_dist=(10.0, 20.0))), episode_s=3.0)
    o, _ = v.reset(seed=0)
    assert v.observation_space.contains(o) and o["goal"].shape == (4, 3)
    seen = False
    for _ in range(40):                                                               # control step 0.1 s: a 3 s episode is 30 steps
        o, r, term, trunc, info = v.step(v.action_space.sample())
        assert r.shape == (4,) and term.shape == (4,) and v.observation_space.contains(o)
        if "final_obs" in info:
            seen = True; assert info["_final_obs"].any() and set(info["final_obs"]) == set(o)
    assert seen


def test_vector_env_matches_single_env_and_envs_are_independent():
    single, vec = UAVGymEnv(SMALL), UAVVectorEnv(SMALL, num_envs=1)
    a, _ = single.reset(seed=3); b, _ = vec.reset(seed=3)
    rng = np.random.default_rng(0)
    for _ in range(15):
        x = rng.uniform(-1, 1, 3).astype(np.float32)
        oa, ra, ta, _, _ = single.step(x); ob, rb, tb, _, _ = vec.step(x[None])
        assert ra == pytest.approx(float(rb[0]), abs=1e-6) and ta == bool(tb[0])
        for k in oa:
            np.testing.assert_allclose(oa[k], ob[k][0], atol=1e-6)                       # N=1 vector env == the single env
    # independence: what env 1 is told to do must not change what happens in envs 0 and 2
    def run(act1):
        v = UAVVectorEnv(SMALL, num_envs=3); v.reset(seed=9); last = None
        for _ in range(12):
            act = np.zeros((3, 3), np.float32); act[1] = act1; act[0] = [0.5, 0.0, 0.2]; act[2] = [0.2, -0.5, 0.0]
            last = v.step(act)[0]
        return last
    p, q = run([1.0, 0.0, 0.0]), run([-1.0, 1.0, 0.5])
    for k in p:
        np.testing.assert_allclose(p[k][[0, 2]], q[k][[0, 2]], atol=1e-6, err_msg=k)


def test_human_render_mode_warns_without_matplotlib(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "matplotlib", None)                                # `import matplotlib` now raises ImportError
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    env = UAVGymEnv(SMALL, render_mode="human"); env.reset(seed=0)
    with pytest.warns(UserWarning, match="needs matplotlib"):
        assert env.render() is None


def test_human_render_mode_warns_instead_of_failing_without_a_display():
    matplotlib = pytest.importorskip("matplotlib")
    prev = matplotlib.get_backend()
    matplotlib.use("Agg", force=True)
    try:
        env = UAVGymEnv(SMALL, render_mode="human"); env.reset(seed=0)
        with pytest.warns(UserWarning, match="interactive matplotlib backend"):
            assert env.render() is None                                                  # Gymnasium: human mode returns None
    finally:
        matplotlib.use(prev, force=True)


def test_normalize_obs_wrapper_maps_physical_bounds_to_unit_range():
    from uavsim.gym_api import NormalizeObs
    env = NormalizeObs(UAVGymEnv(SMALL, sensors=("lidar2d", "gnss", "baro", "camera")))
    check_env(env, skip_render_check=True)
    o, _ = env.reset(seed=0)
    for k, v in o.items():
        if v.dtype == np.float32:
            assert v.min() >= -1.0 and v.max() <= 1.0, k
    assert o["rgb"].dtype == np.uint8                                                   # images untouched
    raw = UAVGymEnv(SMALL).reset(seed=0)[0]["proprio"]
    assert o["proprio"][5] == pytest.approx((raw[5] + 50.0) / 450.0 * 2 - 1, abs=1e-5)  # agl 5 m inside [-50, 400]


def test_library_wrappers_and_aec_conversion_work():
    from gymnasium.wrappers import FlattenObservation, RecordEpisodeStatistics
    from gymnasium.wrappers.vector import RecordEpisodeStatistics as VecStats
    from pettingzoo.test import api_test
    from pettingzoo.utils import parallel_to_aec
    env = RecordEpisodeStatistics(FlattenObservation(UAVGymEnv(SMALL, task=PointGoalTask(PointGoalCfg(goal_dist=(10.0, 20.0))), episode_s=4.0)))
    o, _ = env.reset(seed=0)
    assert o.ndim == 1 and o.dtype == np.float32
    for _ in range(60):
        o, r, term, trunc, info = env.step(env.action_space.sample())
        if term or trunc:
            break
    assert "episode" in info and set(info["episode"]) >= {"r", "l"}                  # the library wrapper read our reward/termination
    v = VecStats(UAVVectorEnv(SMALL, num_envs=3, episode_s=2.0))
    v.reset(seed=0)
    for _ in range(30):
        v.step(v.action_space.sample())
    try:
        api_test(parallel_to_aec(UAVParallelEnv(SMALL, n_agents=2)), num_cycles=30)  # AEC view of the same env passes too
    except KeyError as e:
        if e.args == ("observation",):                                                # PettingZoo 1.24 (Kaggle) wants Dict obs with an 'observation' key
            pytest.skip("this PettingZoo's AEC api_test expects Dict observations with an 'observation' key (fixed by 1.28)")
        raise


def test_pettingzoo_parallel_api_and_agent_removal():
    env = UAVParallelEnv(SMALL, n_agents=3)
    parallel_api_test(env, num_cycles=60)
    short = UAVParallelEnv(SMALL, n_agents=3, episode_s=5.0)                          # 5 s = 50 control steps: the time limit ends it, deterministically
    short.reset(seed=0)
    assert short.agents == short.possible_agents
    for k in range(60):
        if not short.agents:
            break
        obs, rew, term, trunc, info = short.step({a: np.zeros(3, np.float32) for a in short.agents})
        assert set(obs) >= set(short.agents) and all(a in term and a in trunc for a in obs)
    assert not short.agents and all(trunc.values()) and not any(term.values())       # everybody truncated at the limit, nobody terminated
    assert short.state().shape == (3 * 6,)
    live = UAVParallelEnv(SMALL, n_agents=2)                                          # a crash removes just that agent
    live.reset(seed=0)
    live.env.sim.pos[0, 0] = live.env.sim.pos[0, 1] + torch.tensor([0.0, 0.0, 0.0])   # put agent 0 on top of agent 1: UAV-UAV collision
    _, _, term, _, _ = live.step({a: np.zeros(3, np.float32) for a in live.agents})
    assert term["uav_0"] and term["uav_1"] and not live.agents


def test_team_survey_land_is_the_training_env_and_passes_the_parallel_checker():
    from experiments.missions import SPECS, build
    from uavsim.gym_api import make_team_survey_land, make_team_survey_land_batched
    env = make_team_survey_land()
    parallel_api_test(env, num_cycles=30)
    ref, _ = build("team_survey_land", "cpu", 1, 0)
    bat = make_team_survey_land_batched(num_envs=2)
    assert env.env.sensor_cfg == bat.sensor_cfg == ref.sensor_cfg and env.env.episode_s == ref.episode_s
    assert env.env.action_dim == ref.action_dim and set(SPECS["team_survey_land"].keys) <= set(bat.obs_spec())


def test_land_task_passes_the_checkers():
    cfg = Cfg(size=100.0, res=1.0, relief=10.0, seed=3, density_mean=0.03, collision="slide")
    env = gym.make("UAVLand-v0", cfg=cfg)                                           # registered id with the landing defaults
    check_env(env.unwrapped, skip_render_check=True)
    assert env.action_space.shape == (4,) and {"proprio", "pad_est", "pad_known"} <= set(env.observation_space.spaces)
    a = env.reset(seed=5)[0]["pad_est"]; b = env.reset(seed=5)[0]["pad_est"]
    assert np.array_equal(a, b)                                                     # same seed: same world, pad and spawn
    venv = gym.make_vec("UAVLand-v0", num_envs=4, vectorization_mode="vector_entry_point", cfg=cfg)
    venv.reset(seed=0); venv.step(venv.action_space.sample())


def test_registered_land_env_is_the_training_env():
    """gym.make("UAVLand-v0") must build exactly what experiments/run.py trains on, or a trained checkpoint cannot be used on it."""
    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
    from missions import SPECS, build
    g = gym.make("UAVLand-v0").unwrapped.env
    ref, spec = build("land", "cpu", 1, 0)
    for k in ("size", "res", "collision", "tau_att", "tau_cmd", "k_vel_i", "action_slew", "yaw_rate_max"):
        assert getattr(g.cfg, k) == getattr(ref.cfg, k), k
    assert g.sensor_names == ref.sensor_names and g.sensor_cfg == ref.sensor_cfg and g.episode_s == ref.episode_s
    assert g.obs_spec().keys() == ref.obs_spec().keys() and all(k in g.obs_spec() for k in SPECS["land"].keys)
    assert {k: v["shape"] for k, v in g.obs_spec().items()} == {k: v["shape"] for k, v in ref.obs_spec().items()}


def test_survey_land_env_passes_the_checkers_and_is_the_training_env():
    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
    from missions import SPECS, build
    cfg = Cfg(size=100.0, res=1.0, relief=10.0, seed=3, density_mean=0.03, collision="slide", cruise_agl=(25.0, 30.0))
    env = gym.make("UAVSurveyLand-v0", cfg=cfg)
    check_env(env.unwrapped, skip_render_check=True)
    assert {"pos", "heading", "visited", "pad_est"} <= set(env.observation_space.spaces)
    gym.make_vec("UAVSurveyLand-v0", num_envs=2, vectorization_mode="vector_entry_point", cfg=cfg).reset(seed=0)
    g = gym.make("UAVSurveyLand-v0").unwrapped.env
    ref, spec = build("survey_land", "cpu", 1, 0)
    for k in ("size", "res", "collision", "tau_att", "tau_cmd", "k_vel_i", "action_slew", "yaw_rate_max", "cruise_agl"):
        assert getattr(g.cfg, k) == getattr(ref.cfg, k), k
    assert g.sensor_cfg == ref.sensor_cfg and g.episode_s == ref.episode_s and all(k in g.obs_spec() for k in SPECS["survey_land"].keys)
