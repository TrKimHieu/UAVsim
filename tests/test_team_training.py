"""Team guidance (memory, search, avoidance between UAVs), the hybrid policy and the training script of `team_survey_land`."""
import json
import math
import os

import pytest
import torch

from experiments.missions import PROPRIO_SCALE, SPECS, build
from uavsim import policies as P
from uavsim.rl import PPO


def _env(envs=2, seed=0, **kw):
    env, spec = build("team_survey_land", "cpu", envs, seed, **kw)
    env.reset(seed=seed)
    return env, spec


def _flat(g, agl=26.0):
    return torch.full(g.hold.shape, agl)


def test_each_uav_remembers_only_what_its_own_lidar_saw():
    """A trunk 5 m ahead of UAV 1: exact corridor distance for UAV 1, nothing for the others (raw sensing is not shared), forgotten at reset."""
    env, _ = _env()
    g = env.task.guide
    env.sim.yaw.zero_()
    g.buf[:] = 1e4
    g.buf[:, 1, 0, 0] = env.sim.pos[:, 1] + torch.tensor([5.0, 0.0, 0.0])
    g._obstacles(_flat(g))
    o = g.observe()["free_dist"] * g.reach
    assert torch.allclose(o[:, 1, 0], torch.full((2,), 5.0 - g.widths[0]), atol=1e-3)
    assert torch.allclose(o[:, 1, g.n_az], torch.full((2,), 5.0 - g.widths[1]), atol=1e-3)
    assert torch.allclose(o[:, 1, g.n_az // 2], torch.full((2,), g.reach)) and torch.allclose(o[:, [0, 2]], torch.full((2, 2, 96), g.reach))
    g.reset(torch.tensor([True, False]), _flat(g))
    o = g.observe()["free_dist"] * g.reach
    assert o[0, 1, 0] == pytest.approx(g.reach) and o[1, 1, 0] == pytest.approx(5.0 - g.widths[0], abs=1e-3)


def test_guidance_does_not_use_what_the_uav_cannot_know():
    """Moving the true pad, the team's true coverage or an unheard teammate changes no guidance output of UAV 0."""
    env, _ = _env(1)
    t, g = env.task, env.task.guide
    env.sim.pos[0, :, :2] = torch.tensor([[-80.0, -80.0], [80.0, 80.0], [80.0, -80.0]])
    t.links = t._links(); t.tracker.known[:] = False
    assert not t.links.any()

    look = g.look.clone()

    def out():
        g.goal_age[:] = 1e6; g.v_cmd[:] = 0.0; g.look = look.clone(); g._mates(); g._goal(torch.ones(1, 3, dtype=torch.bool)); g._obstacles(_flat(g)); g.plan = g._pilot(_flat(g))
        return {k: v[0, 0].clone() for k, v in g.observe().items()}
    a = out()
    env.sim.pads[:] += 30.0; t.visited[:] = True; t.belief[0, 1:] = True; env.sim.pos[0, 1] += 5.0; t.tracker.known[0, 1] = True
    b = out()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_search_goal_avoids_cells_reported_by_a_teammate():
    env, _ = _env(1)
    t, g = env.task, env.task.guide
    env.sim.pos[0, :, :2] = torch.tensor([[0.0, 0.0], [90.0, 90.0], [90.0, -90.0]])
    t.links = t._links(); g._mates(); g.exposure[:] = 0.0; g.v_cmd[:] = 0.0; g.look[:] = 0.0          # no preferred heading
    t.seen_by[:] = False; t.belief[:] = False
    west = (t.cells[0, :, 0] < 0).view(20, 20)
    every = torch.ones(1, 3, dtype=torch.bool)
    for told, sign in ((west, 1.0), (~west, -1.0)):
        t.belief[0, 0] = told
        g._goal(every)
        assert float(g.goal[0, 0, 0]) * sign > 0, g.goal[0, 0]


def test_pilot_keeps_clear_of_a_teammate_on_a_collision_course():
    """Two UAVs at the same height fly at each other's side of the map in open air: they pass without contact, and would not if deaf."""
    def closest(comm):
        env, _ = _env(1, density_mean=0.0, relief=0.0)
        t, g, s = env.task, env.task.guide, env.sim
        t.c.comm_range = comm
        g.hold = torch.full_like(g.hold, 26.0); g.hold[0, 2] = 40.0
        s.pos[0] = torch.tensor([[-30.0, 0.0, 0.0], [30.0, 0.2, 0.0], [0.0, 80.0, 0.0]])
        s.yaw[0] = torch.tensor([0.0, math.pi, 0.0]); g.look = torch.stack([s.yaw.cos(), s.yaw.sin()], -1)          # nose to nose
        s.pos[0, :, 2] = s.world.ground(s.pos[..., 0], s.pos[..., 1])[0][0] + g.hold[0]
        s.vel.zero_(); s.pads[:] = torch.tensor([0.0, -95.0, 0.0]); near = 1e9
        obs = env.obs()
        for _ in range(130):
            g.goal[0, 0], g.goal[0, 1], g.goal_age[:] = torch.tensor([60.0, 0.0]), torch.tensor([-60.0, 0.2]), 0.0
            t.tracker.known[:] = False
            obs, *_ = env.step(P.team_pilot(obs, env))
            near = min(near, float((s.pos[0, 0] - s.pos[0, 1]).norm()))
            if env._coll.any():
                break
        return near
    heard, deaf = closest(60.0), closest(0.0)
    assert heard > 1.2 and deaf < 0.8, (heard, deaf)


def test_team_pilot_flies_nose_first_and_nobody_spins():
    """v0.7.0 turned at 43 deg/s for the whole search; now the nose follows the flight direction, real tree density."""
    env, _ = _env(4, 3, auto_reset=False)
    obs, _ = env.reset(seed=0)
    yaw_rate, nose, turned = [], [], torch.zeros(4, 3)
    for _ in range(400):
        obs, *_ = env.step(P.team_pilot(obs, env))
        live, r, v = env.active, env.sim.rates[..., 2], env.sim.vel[..., :2]
        yaw_rate.append(r[live].abs()); turned += env.last_action[..., 2] * env.cfg.yaw_rate_max * env.dt * live
        vh = v.norm(dim=-1)
        nose.append((env.body_xy(v)[..., 0] / vh.clamp(min=0.1))[live & (vh > 1.5)])
    assert math.degrees(float(torch.cat(yaw_rate).mean())) < 16.0
    assert float(turned.abs().max()) < 4 * math.pi                           # under 2 net turns in 40 s (spinning at 0.75 rad/s gives 4.8)
    nose = torch.cat(nose)
    assert float((nose > 0.7).float().mean()) > 0.95 and float((nose < 0.0).float().mean()) < 0.01
    assert int(env._coll.sum()) == 0


def test_team_reward_charges_for_turning_and_for_flying_off_the_nose():
    env, _ = _env(2)
    t, sim = env.task, env.sim

    def r(vel_body, yaw_rate=0.0):
        c, s = sim.yaw.cos(), sim.yaw.sin()
        sim.vel[..., 0], sim.vel[..., 1] = c * vel_body[0] - s * vel_body[1], s * vel_body[0] + c * vel_body[1]
        sim.rates.zero_(); sim.rates[..., 2] = yaw_rate
        t._vh = sim.vel[..., :2].norm(dim=-1); t._trunk_c.fill_(9.0); t._crown_c.fill_(9.0); t.new_cells.zero_(); t._found[:] = False
        return t.reward()

    t.set_progress(1.0); t.tracker.known[:] = False; t._was_known[:] = False
    ahead = r((4.0, 0.0))
    assert torch.allclose(ahead - r((4.0, 0.0), 0.75), torch.full((2, 3), t.c.w_yaw_rate_final * 0.75 ** 2), atol=1e-5)      # no refund while searching
    assert torch.allclose(r((3.9, 0.9)), ahead, atol=1e-5)                   # 13 deg off the nose: a normal dodge is free
    assert (r((0.0, 4.0)) < ahead - 0.05).all() and (r((-4.0, 0.0)) < r((0.0, 4.0)) - 0.05).all()
    assert torch.allclose(r((-1.0, 0.0)), r((1.0, 0.0)), atol=1e-5)          # slow alignment over the pad may go any way


def test_team_pilot_lands_all_three_softly_on_one_pad():
    env, _ = _env(6, 3, density_mean=0.01)
    env.auto_reset = False
    obs, _ = env.reset(seed=1)
    for _ in range(1500):
        obs, _, _, _, info = env.step(P.team_pilot(obs, env))
        if info["env_done"].all():
            break
    t = env.task
    assert int(env._coll.sum()) == 0 and t.success().all(1).float().mean() >= 0.8
    assert float(t.touch_vz[t.success()].max()) < 0.5


def test_land_and_survey_tasks_have_no_new_observations():
    assert "plan" not in SPECS["land"].keys and "plan" not in SPECS["survey_land"].keys
    for name, n in (("land", 110), ("survey_land", None)):
        env, spec = build(name, "cpu", 1, 0)
        assert not {"plan", "free_dist", "search_goal", "terrain"} & set(env.task.obs_spec()) and not hasattr(env.task, "guide")
        if n:
            assert PPO(env, spec.groups, spec.keys, scale=PROPRIO_SCALE).enc.dim == n


def test_shared_network_serves_three_uavs_and_dagger_learns():
    env, spec = _env(4)
    ppo = PPO(env, spec.groups, spec.keys, scale=PROPRIO_SCALE, **{**spec.ppo_hp, "horizon": 8, "hidden": (64, 64)})
    log = ppo.dagger(P.team_pilot, iterations=6, warm=2, steps=16, batch=128, epochs_per_iter=10)
    assert log[-1]["loss"] < 0.6 * log[0]["loss"], [r["loss"] for r in log]
    ppo.freeze_landing()
    env.task.tracker.known[:2] = True
    before = {k: v.clone() for k, v in ppo.nets["agent"].state_dict().items()}
    ppo.train(iterations=2)
    after = ppo.nets["agent"].state_dict()
    assert ppo.policy()(env.obs()).shape == (4, 3, 4)
    assert all(torch.equal(before[k], after[k]) for k in before if k.startswith("pi_l"))
    assert any(not torch.equal(before[k], after[k]) for k in before if k.startswith("pi_s"))


def test_shipped_checkpoint_matches_the_task():
    """A change of the observations or of the network makes models/team_survey_land.pt useless: it must be trained again."""
    f = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "team_survey_land.pt")
    env, spec = _env(2)
    ppo = PPO(env, spec.groups, spec.keys, scale=PROPRIO_SCALE, **spec.ppo_hp)
    ppo.load(f)
    assert list(torch.load(f, map_location="cpu")["keys"]) == list(spec.keys)
    act, obs = ppo.policy(deterministic=True), env.reset(seed=1)[0]
    gap = []
    for _ in range(30):
        a = act(obs, env)
        gap.append((a - P.team_pilot(obs, env)).abs().mean())
        obs, *_ = env.step(a)
    assert float(torch.stack(gap).mean()) < 0.15                             # it learned to follow the plan closely


def test_training_script_runs_every_stage_and_resumes(tmp_path):
    from experiments import train_team_survey as T
    out = str(tmp_path / "run")
    args = ["--smoke", "--device", "cpu", "--out", out]
    first = T.run(T.parse(args))
    ck = os.path.join(out, "checkpoints")
    assert {f"{n}.pt" for n in ("stage_000", *T.STAGES, "best")} <= set(os.listdir(ck))
    assert all(k in first["summary"]["trained"] for k in T.FLIGHT)
    assert set(first["summary"]) == {"trained", "trained_no_comm", "team_pilot"} and first["summary"]["trained_no_comm"]["link_rate_at_end"] == 0.0
    for f in ("eval_final.json", "report.md", "train_log.csv", "config.json"):
        assert os.path.getsize(os.path.join(out, f)) > 0
    # an interrupted PPO stage: the last mark is missing, the periodic checkpoint is there
    os.rename(os.path.join(ck, "ppo_100.pt"), os.path.join(ck, "ppo_part.pt"))
    for f in ("eval_final.json", "val_ppo_100.json"):
        os.remove(os.path.join(out, f))
    dagger = os.path.getmtime(os.path.join(ck, "dagger.pt"))
    T.run(T.parse(args))
    log = open(os.path.join(out, "progress.log"), encoding="utf-8").read()
    assert "continuing PPO after" in log and os.path.getmtime(os.path.join(ck, "dagger.pt")) == dagger
    assert json.load(open(os.path.join(out, "eval_final.json"), encoding="utf-8"))["summary"]["trained"]["episodes"] == 2
    report = open(os.path.join(out, "report.md"), encoding="utf-8").read()
    os.remove(os.path.join(out, "report.md"))
    T.rebuild_report(out)                                                    # the report comes back from the saved numbers alone
    assert open(os.path.join(out, "report.md"), encoding="utf-8").read() == report and "Script viết tay" in report and "Kiểm toán độ cao" in report
