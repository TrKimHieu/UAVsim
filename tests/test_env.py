"""UAVEnv + tasks: goals, observation frame, reward, termination, truncation, partial reset, final_obs, and the reference policies."""
import math
from dataclasses import replace

import pytest
import torch

from test_sensors import BASE, tree_world
from uavsim import Cfg, Sim
from uavsim.env import UAVEnv
from uavsim.policies import blind_goal, lidar_goal_seeker
from uavsim.task import HoverTask, NullTask, PointGoalCfg, PointGoalTask


def make(cfg, tree=None, task=None, **kw):
    return UAVEnv(cfg, task or PointGoalTask(), sim=Sim(cfg, tree) if tree is not None else None, **kw)


def put(env, e, d, pos, goal=None, yaw=0.0):
    env.sim.pos[e, d] = torch.tensor(pos, dtype=torch.float32); env.sim.yaw[e, d] = yaw; env.sim.vel[e, d] = 0
    if goal is not None:
        t = env.task
        t.goal[e, d] = torch.tensor(goal if len(goal) == 3 else (*goal, pos[2]), dtype=torch.float32)
        t.dist = t._distance(); t.prev = t.dist.clone()
    env.sens.update(force=True)


def test_goals_are_in_range_and_on_free_ground():
    cfg = Cfg(n_env=4, n_uav=3, size=200.0, relief=15.0, seed=2, density_mean=0.04)
    env = UAVEnv(cfg, PointGoalTask())
    c = env.task.c
    d = (env.task.goal[..., :2] - env.sim.pos[..., :2]).norm(dim=-1)
    assert ((d >= c.goal_dist[0] - 1e-3) & (d <= c.goal_dist[1] + 1e-3)).all()
    g = env.task.goal
    gz = env.sim.world.ground(g[..., 0], g[..., 1])[0]
    trunk, crown = env.sim.world.clearance(g[..., 0], g[..., 1], gz + env.sim.agl_set, margin=1.5)
    assert (trunk > 2.0).all() and (crown > 1.0).all()                                  # nobody is asked to land inside a tree
    o = env.obs()
    assert o["lidar2d"].shape == (4, 3, 90) and o["goal"].shape == (4, 3, 3) and set(env.obs_spec()) == set(o)


def test_observation_goal_is_in_the_body_frame():
    cfg = replace(BASE, n_uav=1)
    env = make(cfg, tree_world(cfg, x=500.0))
    put(env, 0, 0, (0, 0, 5), (30, 0), yaw=math.pi / 2)                                 # facing +y: the goal at +x is to the right
    g = env.obs()["goal"][0, 0]; gmax = env.task.c.goal_dist[1]
    assert g[0].item() == pytest.approx(0.0, abs=1e-5) and g[1].item() == pytest.approx(-30 / gmax, abs=1e-5)
    assert g[2].item() == pytest.approx(30 / gmax, abs=1e-5)


def test_progress_reward_arrival_auto_reset_and_final_obs():
    cfg = replace(BASE, n_uav=1, n_env=2)
    env = make(cfg, tree_world(cfg, x=500.0))
    put(env, 0, 0, (0, 0, 5), (40, 0)); put(env, 1, 0, (0, 20, 5), (40, 20))
    c = env.task.c
    _, r, term, trunc, _ = env.step(torch.tensor([[[0.6, 0.0, 0.0]]]).expand(2, 1, 3))
    assert r[0, 0].item() == pytest.approx(40 - env.task.dist[0, 0].item() - c.time_penalty, abs=1e-4) and r[0, 0] > 0   # progress minus the time cost
    other = env.sim.pos[1].clone()
    put(env, 0, 0, (38.5, 0, 5), (40, 0))                                               # inside the 3 m goal radius
    o, r, term, trunc, info = env.step(torch.zeros(2, 1, 3))
    assert bool(term[0, 0]) and not bool(term[1, 0]) and bool(info["env_done"][0]) and not bool(info["env_done"][1])
    assert r[0, 0].item() > c.goal_bonus - 2                                            # bonus (progress terms are small)
    assert env.outcomes["success"] == 1 and env.outcomes["episodes"] == 1
    assert bool(env.active[0, 0])                                                       # auto-reset: env 0 flies again, new goal
    assert torch.allclose(info["final_obs"]["goal"][0, 0, 2], torch.tensor(1.5 / c.goal_dist[1]), atol=1e-4)    # old episode: 1.5 m from its goal
    assert o["goal"][0, 0, 2] * c.goal_dist[1] >= c.goal_dist[0] - 1e-3                 # returned obs: the NEW episode, a fresh far goal
    assert not torch.allclose(env.sim.pos[0], torch.tensor([[38.5, 0.0, 5.0]]), atol=1.0)
    assert env.sim.pos[1, 0, 1].item() == pytest.approx(other[0, 1].item(), abs=0.6)    # env 1 untouched by the partial reset


def test_hitting_a_trunk_terminates_with_the_crash_penalty_and_can_be_turned_off():
    cfg = replace(BASE, n_uav=1, n_env=1)
    env = make(cfg, tree_world(cfg, x=12.0, r=0.5, h=30.0, cb=40.0), auto_reset=False)
    put(env, 0, 0, (0, 0, 5), (40, 0))
    for _ in range(80):
        o, r, term, trunc, info = env.step(blind_goal(env.obs(), env))
        if bool(info["collided"][0, 0]):
            break
    assert bool(term[0, 0]) and r[0, 0].item() < -env.task.c.crash + 3 and not bool(env.active[0, 0])
    assert env.outcomes["collision"] == 1 and env.outcomes["cause"]["trunk"] >= 1
    soft = make(cfg, tree_world(cfg, x=12.0, r=0.5, h=30.0, cb=40.0), auto_reset=False, terminate_on_collision=False)
    put(soft, 0, 0, (0, 0, 5), (40, 0))
    for _ in range(80):
        o, r, term, trunc, info = soft.step(blind_goal(soft.obs(), soft))
        if bool(info["collided"][0, 0]):
            break
    assert bool(info["collided"][0, 0]) and not bool(term[0, 0]) and bool(soft.active[0, 0])    # flagged, still flying


def test_time_limit_truncates_the_agents_still_flying():
    cfg = replace(BASE, n_uav=2, n_env=1)
    env = make(cfg, tree_world(cfg, x=500.0), episode_s=1.0, auto_reset=False)
    for k in range(10):
        o, r, term, trunc, info = env.step(torch.zeros(1, 2, 3))
    assert trunc.all() and not term.any() and bool(info["env_done"][0])
    assert env.outcomes["truncated"] == 2 and env.outcomes["success"] == 0


def test_null_task_and_hover_task():
    cfg = replace(BASE, n_uav=1, n_env=1)
    env = make(cfg, tree_world(cfg, x=500.0), task=NullTask())
    _, r, term, trunc, _ = env.step(torch.tensor([[[0.5, 0.0, 0.0]]]))
    assert r.abs().sum() == 0 and not term.any() and set(env.obs_spec()) == {"proprio", "neighbour", "lidar2d"}   # nothing task-specific
    hv = make(cfg, tree_world(cfg, x=500.0), task=HoverTask(), altitude_control=True)
    put(hv, 0, 0, (0, 0, 5), (0.0, 12.0, 15.0))                                         # 12 m sideways and 10 m up
    d0 = hv.task.dist[0, 0].item()
    assert d0 == pytest.approx(math.hypot(12, 10), abs=1e-4)
    up = torch.tensor([[[0.0, 0.3, 0.0, 0.8]]])                                          # left + climb
    for _ in range(20):                                                                  # 2 s at ~2.4 m/s sideways and 2.4 m/s up (minus lag)
        _, r, term, _, _ = hv.step(up)
    assert hv.task.dist[0, 0] < d0 - 3 and r[0, 0].item() == pytest.approx(-hv.task.dist[0, 0].item(), abs=1e-4) and not term.any()
    with pytest.raises(ValueError):
        make(cfg, tree_world(cfg, x=500.0), task=PointGoalTask(PointGoalCfg(altitude=True)))      # needs altitude_control


def test_lidar_policy_goes_around_a_trunk_that_the_blind_policy_hits():
    cfg = replace(BASE, n_uav=1, n_env=1)

    def run(policy):
        env = make(cfg, tree_world(cfg, x=0.0, r=0.8, h=30.0, cb=40.0))                  # trunk dead centre between start and goal
        put(env, 0, 0, (-30, 0, 5), (30, 0))
        for _ in range(300):
            o, _, _, _, info = env.step(policy(env.obs(), env))
            if bool(info["env_done"][0]):
                break
        return env.outcomes
    blind, lidar = run(blind_goal), run(lidar_goal_seeker)
    assert blind["collision"] == 1 and blind["success"] == 0
    assert lidar["success"] == 1 and lidar["collision"] == 0


def test_forest_success_rate_beats_the_blind_baseline():
    """Statistical: 8 UAV-episodes each on a real forest world (see scripts/eval_nav.py for the 100+ episode numbers)."""
    rates = {}
    for name, pol in (("blind", blind_goal), ("lidar", lidar_goal_seeker)):
        env = UAVEnv(Cfg(n_env=4, n_uav=2, seed=0), PointGoalTask()); obs, _ = env.reset(seed=0)
        while env.outcomes["episodes"] < 8:
            obs, *_ = env.step(pol(obs, env))
        rates[name] = env.outcomes["success"] / env.outcomes["episodes"]
    assert rates["lidar"] >= 0.5 and rates["lidar"] > rates["blind"] + 0.3
