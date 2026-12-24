"""Standard-API adapters over the native batched `UAVEnv`.

  UAVGymEnv       gymnasium.Env             one UAV in one env; Dict observation (numpy), Box(-1, 1) action; render_mode "rgb_array"/"human"
  UAVVectorEnv    gymnasium.vector.VectorEnv  N envs of one UAV each, same-step autoreset (info["final_obs"], info["_final_obs"] mask)
  UAVParallelEnv  pettingzoo.ParallelEnv    D UAVs in one env as agents "uav_0".."uav_{D-1}"; finished agents leave `agents`

The team task is multi-agent, so it has no gym id: make_team_survey_land (ParallelEnv), make_team_survey_land_batched (tensors).

Registered ids (when gymnasium is installed): "UAVLand-v0" (the landing task), "UAVSurveyLand-v0" (survey far away, then land) and "UAVForest-v0" (task-less, PointGoal by default), and for gym.make_vec the same id. Everything is deterministic given
reset(seed=...) (same spawns, goals, wind, sensor noise); the world is fixed per instance, options={"world_seed": s} rebuilds it.
"""
from dataclasses import replace
from functools import lru_cache

import numpy as np
import torch

import gymnasium as gym
from gymnasium import spaces
from gymnasium.vector import AutoresetMode, VectorEnv
from gymnasium.vector.utils import batch_space
try:
    from pettingzoo import ParallelEnv
except ImportError:                       # gymnasium alone is enough for UAVGymEnv / UAVVectorEnv
    ParallelEnv = object

from .config import Cfg
from .env import UAVEnv
from .task import PointGoalTask


def _box(sp):
    dt = np.dtype(sp["dtype"])
    low = np.broadcast_to(np.asarray(sp["low"], dtype=dt), sp["shape"]).copy()
    high = np.broadcast_to(np.asarray(sp["high"], dtype=dt), sp["shape"]).copy()
    return spaces.Box(low, high, sp["shape"], dt)


def obs_space(env: UAVEnv) -> spaces.Dict:
    return spaces.Dict({k: _box(v) for k, v in env.obs_spec().items()})


def act_space(env: UAVEnv) -> spaces.Box:
    return spaces.Box(-1.0, 1.0, (env.action_dim,), np.float32)


def _np(o: dict, spec: dict, idx):
    return {k: o[k][idx].cpu().numpy().astype(spec[k]["dtype"], copy=False) for k in spec}


def _cfg(cfg, **kw):
    return replace(cfg or Cfg(), **kw)


class NormalizeObs(gym.ObservationWrapper):
    """Scale every float Box entry of a Dict observation linearly from its [low, high] to [-1, 1] (uint8 images are left alone).
    The bounds are the env's own physical ones (obs_spec), so the scaling is fixed and identical across envs, unlike a running mean."""

    def __init__(self, env):
        super().__init__(env)
        sp = env.observation_space.spaces
        self._lo = {k: s.low for k, s in sp.items() if s.dtype.kind == "f"}
        self._hi = {k: s.high for k, s in sp.items() if s.dtype.kind == "f"}
        self.observation_space = spaces.Dict({k: (spaces.Box(-1.0, 1.0, s.shape, np.float32) if k in self._lo else s) for k, s in sp.items()})

    def observation(self, obs):
        out = dict(obs)
        for k, lo in self._lo.items():
            span = np.maximum(self._hi[k] - lo, 1e-9)
            out[k] = np.clip((obs[k] - lo) / span * 2.0 - 1.0, -1.0, 1.0).astype(np.float32)
        return out


class UAVGymEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 10}

    def __init__(self, cfg: Cfg | None = None, task=None, render_mode=None, **kw):
        self.env = UAVEnv(_cfg(cfg, n_env=1, n_uav=1), task or PointGoalTask(), auto_reset=False, **kw)
        self.observation_space, self.action_space = obs_space(self.env), act_space(self.env)
        self.render_mode = render_mode
        if render_mode:
            self.env.trail = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        o, _ = self.env.reset(seed=seed, options=options)
        return _np(o, self.env.obs_spec(), (0, 0)), {}

    def step(self, action):
        a = torch.as_tensor(np.asarray(action, np.float32), device=self.env.cfg.device).reshape(1, 1, -1)
        o, r, term, trunc, info = self.env.step(a)
        out = _np(o, self.env.obs_spec(), (0, 0))
        return out, float(r[0, 0]), bool(term[0, 0]), bool(trunc[0, 0]), {"collided": bool(info["collided"][0, 0]),
                                                                           "success": bool(self.env.task.success()[0, 0]) if self.env.task.success() is not None else False}

    def render(self):
        if self.render_mode is None:
            return None
        frame = self.env.render()
        if self.render_mode == "human":
            from . import viz
            viz.show(frame)
            return None
        return frame

    def close(self):
        pass


class UAVVectorEnv(VectorEnv):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 10, "autoreset_mode": AutoresetMode.SAME_STEP}

    def __init__(self, cfg: Cfg | None = None, num_envs: int = 8, task=None, render_mode=None, **kw):
        self.env = UAVEnv(_cfg(cfg, n_env=num_envs, n_uav=1), task or PointGoalTask(), auto_reset=True, **kw)
        self.num_envs = num_envs
        self.single_observation_space, self.single_action_space = obs_space(self.env), act_space(self.env)
        self.observation_space = batch_space(self.single_observation_space, num_envs)
        self.action_space = batch_space(self.single_action_space, num_envs)
        self.render_mode = render_mode
        if render_mode:
            self.env.trail = []

    def _batch(self, o):
        return {k: v[:, 0].cpu().numpy().astype(self.env.obs_spec()[k]["dtype"], copy=False) for k, v in o.items()}

    def reset(self, *, seed=None, options=None):
        o, _ = self.env.reset(seed=seed, options=options)
        return self._batch(o), {}

    def step(self, actions):
        a = torch.as_tensor(np.asarray(actions, np.float32), device=self.env.cfg.device).reshape(self.num_envs, 1, -1)
        o, r, term, trunc, info = self.env.step(a)
        infos = {"collided": info["collided"][:, 0].cpu().numpy()}
        if "final_obs" in info:
            infos["final_obs"], infos["_final_obs"] = self._batch(info["final_obs"]), info["env_done"].cpu().numpy()
        return self._batch(o), r[:, 0].cpu().numpy(), term[:, 0].cpu().numpy(), trunc[:, 0].cpu().numpy(), infos

    def render(self):
        return None if self.render_mode is None else self.env.render()

    def close_extras(self, **kw):
        pass


class UAVParallelEnv(ParallelEnv):
    metadata = {"name": "uav_forest_v0", "render_modes": ["rgb_array", "human"], "is_parallelizable": True, "render_fps": 10}

    def __init__(self, cfg: Cfg | None = None, n_agents: int = 3, task=None, render_mode=None, **kw):
        self.env = UAVEnv(_cfg(cfg, n_env=1, n_uav=n_agents), task or PointGoalTask(), auto_reset=False, **kw)
        self.possible_agents = [f"uav_{i}" for i in range(n_agents)]
        self.agents = []
        self.render_mode = render_mode
        if render_mode:
            self.env.trail = []
        self._obs_space, self._act_space = obs_space(self.env), act_space(self.env)

    @lru_cache(maxsize=None)
    def observation_space(self, agent):
        return self._obs_space

    @lru_cache(maxsize=None)
    def action_space(self, agent):
        return self._act_space

    def _obs(self, o, agents):
        spec = self.env.obs_spec()
        return {a: _np(o, spec, (0, int(a.split("_")[1]))) for a in agents}

    def reset(self, seed=None, options=None):
        o, _ = self.env.reset(seed=seed, options=options)
        self.agents = list(self.possible_agents)
        return self._obs(o, self.agents), {a: {} for a in self.agents}

    def step(self, actions):
        D, A = self.env.cfg.n_uav, self.env.action_dim
        act = torch.zeros(1, D, A, device=self.env.cfg.device)
        for a, v in actions.items():
            act[0, int(a.split("_")[1])] = torch.as_tensor(np.asarray(v, np.float32), device=act.device)
        live = list(self.agents)
        o, r, term, trunc, info = self.env.step(act)
        idx = {a: int(a.split("_")[1]) for a in live}
        obs = self._obs(o, live)
        rew = {a: float(r[0, i]) for a, i in idx.items()}
        terms = {a: bool(term[0, i]) for a, i in idx.items()}
        truncs = {a: bool(trunc[0, i]) for a, i in idx.items()}
        ok = self.env.task.success()
        infos = {a: {"collided": bool(info["collided"][0, i]), "success": bool(ok[0, i]) if ok is not None else False} for a, i in idx.items()}
        timeout = bool(self.env.steps[0] * self.env.dt >= self.env.episode_s)
        if timeout:                                    # at the time limit every agent still flying is truncated
            truncs = {a: truncs[a] or not terms[a] for a in live}
        self.agents = [a for a in live if not (terms[a] or truncs[a])]
        return obs, rew, terms, truncs, infos

    def state(self):
        s = self.env.sim
        return torch.cat([s.pos[0], s.vel[0]], -1).reshape(-1).cpu().numpy().astype(np.float32)

    def render(self):
        if self.render_mode is None:
            return None
        frame = self.env.render()
        if self.render_mode == "human":
            from . import viz
            viz.show(frame)
            return None
        return frame

    def close(self):
        pass


def _land_defaults(cfg, kw, survey=False):
    """The exact training setup (uavsim.mission.LAND_* / SURVEY_*, shared with experiments/missions.py): 200 m world, solid ground, smoothed command
    path, pad sensor + ground-filtered lidar3d, climb control. `survey`: start far above the canopy with the pad unseen (SurveyLandTask).
    A `cfg` you pass replaces the physics defaults."""
    from .mission import LAND_ENV, LAND_EPISODE_S, LAND_PHYSICS, SURVEY_EPISODE_S, SURVEY_PHYSICS
    phys, ep = (SURVEY_PHYSICS, SURVEY_EPISODE_S) if survey else (LAND_PHYSICS, LAND_EPISODE_S)
    return cfg or Cfg(size=200.0, res=1.0, **phys), {**LAND_ENV, "episode_s": ep, **kw}


def make_land(cfg: Cfg | None = None, render_mode=None, **kw):
    from .mission import LandTask
    cfg, kw = _land_defaults(cfg, kw)
    return UAVGymEnv(cfg, LandTask(), render_mode, **kw)


def make_land_vec(cfg: Cfg | None = None, num_envs: int = 8, render_mode=None, **kw):
    from .mission import LandTask
    cfg, kw = _land_defaults(cfg, kw)
    return UAVVectorEnv(cfg, num_envs, LandTask(), render_mode, **kw)


def make_survey_land(cfg: Cfg | None = None, render_mode=None, **kw):
    from .mission import SurveyLandTask
    cfg, kw = _land_defaults(cfg, kw, survey=True)
    return UAVGymEnv(cfg, SurveyLandTask(), render_mode, **kw)


def make_survey_land_vec(cfg: Cfg | None = None, num_envs: int = 8, render_mode=None, **kw):
    from .mission import SurveyLandTask
    cfg, kw = _land_defaults(cfg, kw, survey=True)
    return UAVVectorEnv(cfg, num_envs, SurveyLandTask(), render_mode, **kw)


def make_team_survey_land(cfg: Cfg | None = None, n_agents: int | None = None, render_mode=None, **kw):
    """PettingZoo ParallelEnv of the team task (TeamSurveyLandTask), one world. For fast training use make_team_survey_land_batched."""
    from .mission import TEAM_N_UAV, TeamSurveyLandTask
    cfg, kw = _land_defaults(cfg, kw, survey=True)
    return UAVParallelEnv(cfg, n_agents or TEAM_N_UAV, TeamSurveyLandTask(), render_mode, **kw)


def make_team_survey_land_batched(num_envs: int = 128, n_agents: int | None = None, cfg: Cfg | None = None, task=None, device: str | None = None,
                                   **kw):
    """The native batched env of the team task: obs dict of (num_envs, n_agents, ...) tensors, actions (num_envs, n_agents, A), auto-reset.
    Pass task=TeamSurveyLandTask(TeamSurveyLandCfg(...)) to change reward weights, comm_range or min_pad_dist."""
    from .mission import TEAM_N_UAV, TeamSurveyLandTask
    cfg, kw = _land_defaults(cfg, kw, survey=True)
    dev = {"device": device} if device else {}
    return UAVEnv(_cfg(cfg, n_env=num_envs, n_uav=n_agents or TEAM_N_UAV, **dev), task or TeamSurveyLandTask(), auto_reset=True, **kw)


def register():
    gym.register(id="UAVLand-v0", entry_point="uavsim.gym_api:make_land", vector_entry_point="uavsim.gym_api:make_land_vec")
    gym.register(id="UAVSurveyLand-v0", entry_point="uavsim.gym_api:make_survey_land", vector_entry_point="uavsim.gym_api:make_survey_land_vec")
    gym.register(id="UAVForest-v0", entry_point="uavsim.gym_api:UAVGymEnv", vector_entry_point="uavsim.gym_api:UAVVectorEnv")


register()
