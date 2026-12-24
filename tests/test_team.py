"""TeamSurveyLandTask: range-limited sharing, team-new cover reward, spawn, several UAVs landing on one pad."""
import torch

from experiments.missions import build


def _env(envs=4):
    env, _ = build("team_survey_land", "cpu", envs, 0, auto_reset=False)
    env.reset()
    return env


def test_spawn_is_far_from_every_uav_and_obs_fit_the_spec():
    env = _env()
    t, pos = env.task, env.sim.pos
    near = (pos[..., :2] - env.sim.pads[:, :1, :2]).norm(dim=-1).amin(-1)
    assert (near >= t.c.min_pad_dist - 1e-3).all()
    obs = t.observe()
    for k, sp in t.obs_spec().items():
        assert obs[k].shape == (4, 3, *sp["shape"]), k


def test_maps_and_pad_are_shared_only_within_range():
    env = _env(1)
    t, pos = env.task, env.sim.pos
    pos[0, :, :2] = torch.tensor([[0.0, 0.0], [30.0, 0.0], [90.0, 90.0]])
    t.belief[:] = False
    t.belief[0, 0, 0, 0] = True
    t.tracker.known[:] = False
    t.tracker.known[0, 0] = True
    t.tracker.est[0, 0] = torch.tensor([5.0, 6.0, 7.0])
    t.links = t._links()
    t._share()
    assert t.belief[0, :, 0, 0].tolist() == [True, True, False]
    assert t.tracker.known[0].tolist() == [True, True, False]
    assert torch.equal(t.tracker.est[0, 1], torch.tensor([5.0, 6.0, 7.0]))
    assert (t.observe()["others"][0, 2] == 0).all()          # out of range: the teammates are not seen


def test_cells_a_teammate_already_covered_earn_nothing():
    env = _env()
    env.task.visited[:] = True
    env.step(torch.zeros(4, 3, env.action_dim))
    assert (env.task.new_cells == 0).all()


def _drop_on_pad(offsets):
    """Hold the UAVs just above the pad at `offsets` and command a slow descent."""
    env = _env(1)
    pad = env.sim.pads[0, 0]
    for i, (dx, dy) in enumerate(offsets):
        xy = pad[:2] + torch.tensor([dx, dy])
        env.sim.pos[0, i] = torch.tensor([xy[0], xy[1], env.sim.world.ground(xy[0].view(1, 1), xy[1].view(1, 1))[0].item() + 1.0])
    env.sim.vel[:] = 0.0
    a = torch.zeros(1, 3, env.action_dim)
    a[..., 3] = -0.2
    paid = torch.zeros(3)
    for _ in range(60):
        r = env.step(a)[1]
        paid = torch.maximum(paid, r[0])
        if not env.active.any():
            break
    return env, paid


def test_three_uavs_can_all_land_on_one_pad():
    env, paid = _drop_on_pad([(0.0, 0.0), (1.2, 0.0), (-1.2, 0.0)])
    assert env.task.success()[0].all()
    assert paid.max() > env.task.c.bonus + env.task.c.team_bonus - 1.0


def test_uavs_that_hit_each_other_over_the_pad_fail():
    env, _ = _drop_on_pad([(0.0, 0.0), (0.2, 0.0), (-1.5, 0.0)])
    assert env.task.success()[0].tolist() == [False, False, True]
