"""Tasks: what the UAVs are asked to do. The sim, the sensors and the collision flags know nothing about tasks; a Task adds
goals, extra observations, a reward and its own termination. Everything is batched over (E envs, D agents).

Per control step the env calls, in this order:  task.message(msg) (only when msg_dim > 0)  ->  task.update(collided, live)  ->  task.reward()  ->  task.terminated().
`collided` (E, D) is the env's collision flag, `live` the agents that were still active before this step (anything about a
finished agent must be ignored: it hovers wherever it ended). Write your own task by subclassing `Task`.
"""
import math
from dataclasses import dataclass

import torch


def _spec(shape, low, high, dtype="float32"):
    return dict(shape=tuple(shape), low=low, high=high, dtype=dtype)


class Task:
    name = "task"

    def bind(self, env):
        self.env = env

    def obs_spec(self) -> dict:                    # key -> dict(shape, low, high, dtype): per-agent extra observations
        return {}

    msg_dim = 0                                    # > 0: the env appends this many message channels to every agent's action (values in [-1, 1])

    def message(self, msg: torch.Tensor):          # (E, D, msg_dim): what each agent sends this step (zero for finished agents); delivered by observe()
        pass

    def reset(self, mask: torch.Tensor):           # (E,) bool: (re)initialise task state of those envs (sim.reset(mask) already ran)
        pass

    def observe(self) -> dict:                     # key -> (E, D, *shape) tensor, inside the bounds of obs_spec
        return {}

    def update(self, collided: torch.Tensor, live: torch.Tensor):   # shared per-step quantities (distances, ...); live = still active
        pass

    def reward(self) -> torch.Tensor:              # (E, D); the env zeroes it for agents that are no longer active
        return torch.zeros(self.env.cfg.n_env, self.env.cfg.n_uav, device=self.env.cfg.device)

    def terminated(self) -> torch.Tensor:          # (E, D) bool: the task is over for this agent (success or failure)
        return torch.zeros(self.env.cfg.n_env, self.env.cfg.n_uav, dtype=torch.bool, device=self.env.cfg.device)

    def success(self):                             # (E, D) bool, sticky within an episode, or None if the task has no notion of it
        return None

    def markers(self) -> dict:                     # name -> (E, D, 3) world points the visualiser draws (goals, waypoints, ...)
        return {}


class NullTask(Task):
    """Free flight: no goal, no reward, never terminates by itself (collision, time limit and the env's own rules still apply)."""
    name = "null"


@dataclass
class PointGoalCfg:
    goal_dist: tuple = (40.0, 80.0)      # m from the start (horizontal)
    goal_radius: float = 3.0
    goal_bonus: float = 10.0
    crash: float = 10.0
    time_penalty: float = 0.01
    altitude: bool = False               # True: the goal has a height too (needs altitude_control) and distance is 3D


class PointGoalTask(Task):
    """Fly to a personal goal on free ground (or in free air at a random height above it if `altitude`).
    obs: goal (3) = goal in the body frame / goal_dist_max and distance / goal_dist_max.
    reward: metres of progress this step + goal_bonus on arrival - crash on collision - time_penalty."""
    name = "point_goal"

    def __init__(self, cfg: PointGoalCfg | None = None):
        self.c = cfg or PointGoalCfg()

    def bind(self, env):
        super().bind(env)
        E, D, dev = env.cfg.n_env, env.cfg.n_uav, env.cfg.device
        self.goal = torch.zeros(E, D, 3, device=dev)
        self.prev = torch.zeros(E, D, device=dev)
        self.dist = torch.zeros(E, D, device=dev)
        self._succ = torch.zeros(E, D, dtype=torch.bool, device=dev)
        self._new = self._succ.clone(); self._coll = self._succ.clone(); self._invalid = self._succ.clone()
        if self.c.altitude and not env.altitude_control:
            raise ValueError("PointGoalCfg(altitude=True) needs UAVEnv(altitude_control=True)")

    def obs_spec(self):
        return {"goal": _spec((3,), -2.0, 2.0)}

    def _distance(self):
        d = self.goal - self.env.sim.pos
        if not self.c.altitude:
            d = d * torch.tensor([1.0, 1.0, 0.0], device=d.device)
        return d.norm(dim=-1)

    def _sample(self, mask=None):
        env, c = self.env, self.c
        cfg, w, sim = env.cfg, env.sim.world, env.sim
        E, D = cfg.n_env, cfg.n_uav
        start, agl = sim.pos[..., :2], sim.agl_set
        goal = torch.cat([start, sim.pos[..., 2:]], -1)
        ok = torch.zeros(E, D, dtype=torch.bool, device=cfg.device) if mask is None else (~mask)[:, None].expand(E, D).clone()   # only resample the envs being reset
        lim = cfg.size / 2 - 5.0
        for _ in range(300):
            ang = sim._rand(E, D) * 2 * math.pi
            r = c.goal_dist[0] + (c.goal_dist[1] - c.goal_dist[0]) * sim._rand(E, D)
            cand = start + r[..., None] * torch.stack([ang.cos(), ang.sin()], -1)
            gz = w.ground(cand[..., 0], cand[..., 1])[0]
            h = agl if not c.altitude else (cfg.cruise_agl[0] + (cfg.cruise_agl[1] + 8.0 - cfg.cruise_agl[0]) * sim._rand(E, D))
            trunk, crown = w.clearance(cand[..., 0], cand[..., 1], gz + h, margin=1.5)
            good = (cand.abs() < lim).all(-1) & (trunk > 2.0) & (crown > 1.0) & ~ok
            goal = torch.where(good[..., None], torch.cat([cand, (gz + h)[..., None]], -1), goal); ok |= good
            if ok.all():
                break
        self._invalid = ~ok
        if (~ok).any():                      # start near the wall / crowded: aim through the domain centre instead of at a random angle
            for _ in range(200):
                to_c = -start / start.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                a = (sim._rand(E, D) - 0.5) * 1.6
                dirn = torch.stack([to_c[..., 0] * a.cos() - to_c[..., 1] * a.sin(), to_c[..., 0] * a.sin() + to_c[..., 1] * a.cos()], -1)
                r = c.goal_dist[0] + (c.goal_dist[1] - c.goal_dist[0]) * sim._rand(E, D)
                cand = start + r[..., None] * dirn
                gz = w.ground(cand[..., 0], cand[..., 1])[0]
                h = agl if not c.altitude else (cfg.cruise_agl[0] + (cfg.cruise_agl[1] + 8.0 - cfg.cruise_agl[0]) * sim._rand(E, D))
                trunk, crown = w.clearance(cand[..., 0], cand[..., 1], gz + h, margin=1.5)
                good = (cand.abs() < lim).all(-1) & (trunk > 2.0) & (crown > 1.0) & ~ok
                goal = torch.where(good[..., None], torch.cat([cand, (gz + h)[..., None]], -1), goal); ok |= good
                if ok.all():
                    break
            self._invalid = ~ok
        # an agent that still has no goal (practically never) gets none that it could "reach" for free: it never scores
        return torch.where(ok[..., None], goal, torch.cat([start, sim.pos[..., 2:]], -1))

    def reset(self, mask):
        g = self._sample(mask)
        m = mask[:, None]
        self.goal = torch.where(m[..., None], g, self.goal)
        self._succ, self._coll = self._succ & ~m, self._coll & ~m
        self.dist = self._distance(); self.prev = torch.where(m, self.dist, self.prev)

    def observe(self):
        sim, gmax = self.env.sim, self.c.goal_dist[1]
        d = self.goal - sim.pos
        b = self.env.body_xy(d[..., :2]) / gmax
        out = torch.cat([b, (self.dist / gmax)[..., None]], -1)
        return {"goal": out.clamp(-2.0, 2.0)}

    def update(self, collided, live):
        self.dist = self._distance()
        self._new = (self.dist < self.c.goal_radius) & ~collided & live & ~self._invalid   # a finished (e.g. crashed) agent drifting in is no success
        self._succ |= self._new
        self._coll |= collided
        self._collided = collided

    def reward(self):
        c = self.c
        r = (self.prev - self.dist) + c.goal_bonus * self._new - c.crash * self._collided - c.time_penalty
        self.prev = self.dist
        return r

    def terminated(self):
        return self._new

    def success(self):
        return self._succ

    def markers(self):
        return {"goal": self.goal}


class HoverTask(PointGoalTask):
    """Hold a point (random, 3D): reward = - distance (m) per step, never terminates by itself. Needs altitude_control."""
    name = "hover"

    def __init__(self, cfg: PointGoalCfg | None = None):
        super().__init__(cfg or PointGoalCfg(goal_dist=(5.0, 25.0), altitude=True))

    def reward(self):
        r = -self.dist - self.c.crash * self._collided
        self.prev = self.dist
        return r

    def terminated(self):
        return torch.zeros_like(self._new)

    def success(self):
        return None
