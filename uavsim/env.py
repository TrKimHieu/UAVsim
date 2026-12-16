"""Task-agnostic batched multi-UAV environment: Sim + a chosen sensor suite + a `Task` (see task.py).

This is the native (fast, torch, batched over E envs) API. The standard Gymnasium / PettingZoo wrappers in `gym_api.py` are thin
adapters over it. Conventions follow Gymnasium 1.x:

  reset(seed, options)       -> obs, info        seed restarts the sim and sensor random streams (the world is kept; options
                                                  {"world_seed": s} rebuilds it)
  step(action)               -> obs, reward, terminated, truncated, info
  obs     dict key -> (E, D, *shape) tensor; the keys/shape/bounds are `obs_spec()`; NaN never appears (no echo -> the sensor's max
          range, no fix -> 0 plus `gnss_ok`), every value is clipped into its bounds, images are uint8.
  action  (E, D, 3) = forward, left, yaw rate   or   (E, D, 4) = + climb rate when altitude_control=True, all in [-1, 1].
  terminated  (E, D) the task ended for that agent (success/failure) or it collided (terminate_on_collision).
  truncated   (E, D) the agent was still flying when episode_s ran out.
  An agent that is terminated hovers and gets reward 0 until its env resets. An env resets when all its agents are finished or
  the time limit hits: automatically (auto_reset=True, "same-step" autoreset: the returned obs is the NEW episode's first obs and
  info["final_obs"] holds the last one) or never (auto_reset=False: call reset(mask=...) yourself).
Collisions are detected, not resolved (the sim does no contact physics).
"""
from dataclasses import replace

import torch

from .config import Cfg
from .sensors import SensorCfg, Sensors
from .sim import G, Sim
from .task import NullTask, Task


def spec(shape, low, high, dtype="float32", fill=0.0):
    return dict(shape=tuple(shape), low=low, high=high, dtype=dtype, fill=fill)


class UAVEnv:
    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(self, cfg: Cfg, task: Task | None = None, *, sensors=("lidar2d",), sensor_cfg: SensorCfg | None = None,
                 altitude_control=False, repeat=5, episode_s=100.0, terminate_on_collision=True, auto_reset=True, sim: Sim | None = None,
                 crash_on_ground=True):
        self.task = task or NullTask()
        self.altitude_control, self.repeat, self.episode_s = altitude_control, repeat, episode_s
        self.terminate_on_collision, self.auto_reset = terminate_on_collision, auto_reset
        self.crash_on_ground = crash_on_ground      # False: ground contact is not a collision (landing tasks decide for themselves)
        self.action_gain = None                     # optional (D,) per-agent scale on the commands (set by a task)
        self.base_action_dim = 4 if altitude_control else 3     # flight commands; a task may append `task.msg_dim` message channels
        self.action_dim = self.base_action_dim
        self.sensor_names = tuple(sensors)
        self.sensor_cfg = sensor_cfg or replace(SensorCfg(), lidar2d_n=90, lidar_dropout=0.0)
        self._build(sim or Sim(cfg))

    def _build(self, sim: Sim):
        self.sim, self.cfg = sim, sim.cfg
        self.sens = Sensors(sim, self.sensor_cfg, names=self.sensor_names)
        E, D, dev = self.cfg.n_env, self.cfg.n_uav, self.cfg.device
        self.dt = self.repeat * self.cfg.dt                                  # control period (s)
        self.active = torch.ones(E, D, dtype=torch.bool, device=dev)
        self.steps = torch.zeros(E, dtype=torch.long, device=dev)
        self._coll = torch.zeros(E, D, dtype=torch.bool, device=dev)
        self._coll_trunk = torch.zeros(E, D, dtype=torch.bool, device=dev)
        self._coll_crown = torch.zeros(E, D, dtype=torch.bool, device=dev)
        self.last_action = torch.zeros(E, D, self.base_action_dim, device=dev)
        self.prev_action = torch.zeros(E, D, self.base_action_dim, device=dev)
        self.raw_action = torch.zeros(E, D, self.base_action_dim, device=dev)
        self.outcomes = dict(episodes=0, success=0, collision=0, truncated=0, time_s=0.0, cause=dict(trunk=0, crown=0, uav=0, ground=0))
        self._spec = self._make_spec()
        self.trail = None                       # set to [] to record positions each step (the visualiser draws them)
        self._trail_from = torch.zeros(E, dtype=torch.long, device=dev)
        self.task.bind(self)
        self.action_dim = self.base_action_dim + int(getattr(self.task, "msg_dim", 0))
        self.task_spec = self.task.obs_spec()
        self.reset(seed=self.cfg.seed)

    # ---------------------------------------------------------------- spaces
    def _make_spec(self) -> dict:
        c, sc = self.cfg, self.sensor_cfg
        B = max(c.size / 2, c.relief) + 250.0                              # world-coordinate bound: domain, terrain top + a flight ceiling
        s = {"proprio": spec((7,), [-40, -40, -20, -1.6, -1.6, -50.0, -10], [40, 40, 20, 1.6, 1.6, 400.0, 10]),
             "neighbour": spec((2,), -1.0, 1.0, fill=1.0)}
        names = self.sensor_names
        if "imu" in names:
            s["acc"], s["gyro"] = spec((3,), -100.0, 100.0), spec((3,), -40.0, 40.0)
        if "baro" in names:
            s["baro"] = spec((1,), -50.0, B)
        if "mag" in names:
            s["mag"] = spec((1,), -3.1416, 3.1416)
        if "gnss" in names:
            s["gnss"], s["gnss_ok"] = spec((3,), -B, B), spec((1,), 0.0, 1.0)
        if "rangefinder" in names:
            s["rangefinder"] = spec((1,), 0.0, sc.rf_range[1], fill=sc.rf_range[1])
        if "flow" in names:
            s["flow"] = spec((2,), -50.0, 50.0)
        if "lidar2d" in names:
            s["lidar2d"] = spec((sc.lidar2d_n,), 0.0, sc.lidar2d_range[1], fill=sc.lidar2d_range[1])
        if "lidar3d" in names:
            s["lidar3d"] = spec((sc.lidar3d_az * sc.lidar3d_el[2],), 0.0, sc.lidar3d_range[1], fill=sc.lidar3d_range[1])
        if "tof" in names:
            s["tof"] = spec((8, 8), 0.0, sc.tof_range[1], fill=sc.tof_range[1])
        if "sonar" in names:
            s["sonar"] = spec((1,), 0.0, sc.sonar_range[1], fill=sc.sonar_range[1])
        if "depth" in names:
            s["depth"] = spec(sc.depth_size, 0.0, sc.depth_range[1], fill=sc.depth_range[1])
        if "radar" in names:
            n = sc.radar_az[2] * sc.radar_el[2]
            s["radar_range"], s["radar_vel"] = spec((n,), 0.0, sc.radar_range[1], fill=sc.radar_range[1]), spec((n,), -50.0, 50.0)
            s["radar_snr"] = spec((n,), -100.0, 100.0, fill=-100.0)
        if "pad" in names:
            s["pad"], s["pad_seen"] = spec((3,), -sc.pad_range, sc.pad_range), spec((1,), 0.0, 1.0)
        if "camera" in names:
            h, w = sc.cam_size
            s["rgb"], s["thermal"], s["seg"] = (spec((h, w, 3), 0, 255, "uint8"), spec((h, w), 150.0, 450.0, fill=sc.thermal_sky),
                                                 spec((h, w), 0, 3, "uint8"))
        return s

    def obs_spec(self) -> dict:
        """key -> dict(shape, low, high, dtype) per agent: sensors + own state + the task's entries."""
        return {**self._spec, **{k: {**v, "fill": 0.0} for k, v in self.task_spec.items()}}

    # ---------------------------------------------------------------- observation
    def body_xy(self, v):
        """World-frame xy vectors (E, D, 2) -> body frame."""
        c, s = torch.cos(self.sim.yaw), torch.sin(self.sim.yaw)
        return torch.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1]], -1)

    def obs(self) -> dict:
        sim, out, D = self.sim, self.sens.out, self.cfg.n_uav
        vb = torch.cat([self.body_xy(sim.vel[..., :2]), sim.vel[..., 2:]], -1)
        agl = sim.pos[..., 2] - sim.world.ground(sim.pos[..., 0], sim.pos[..., 1])[0]
        o = {"proprio": torch.cat([vb, sim.pitch[..., None], sim.roll[..., None], agl[..., None], sim.rates[..., 2:3]], -1)}
        rel = sim.pos[:, None, :, :2] - sim.pos[:, :, None, :2]
        dd = rel.norm(dim=-1) + torch.eye(D, device=rel.device) * 1e6
        near = torch.gather(rel, 2, dd.argmin(-1)[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]
        o["neighbour"] = torch.where((dd.min(-1).values < 20.0)[..., None], self.body_xy(near) / 20.0, torch.ones_like(near))
        src = {"acc": "acc", "gyro": "gyro", "baro": "baro", "mag": "mag", "gnss": "gnss", "gnss_ok": "gnss_ok", "rangefinder": "rangefinder",
               "flow": "flow", "lidar2d": "lidar2d", "lidar3d": "lidar3d", "tof": "tof", "sonar": "sonar", "depth": "depth",
               "radar_range": "radar_range", "radar_vel": "radar_vel", "radar_snr": "radar_snr", "thermal": "thermal", "seg": "seg",
               "pad": "pad", "pad_seen": "pad_seen"}
        for k, sp in self._spec.items():
            if k in ("proprio", "neighbour"):
                continue
            if k == "rgb":
                o[k] = (out["rgb"] * 255).round()
            elif k in src:
                v = out[src[k]]
                o[k] = v.float()[..., None] if v.dim() == 2 else v.float()                          # (E, D) scalars -> (E, D, 1)
        o.update(self.task.observe())
        full = {**self._spec, **{k: {**v, "fill": 0.0} for k, v in self.task_spec.items()}}
        dev = self.cfg.device
        for k, sp in full.items():
            v = torch.nan_to_num(o[k], nan=sp["fill"], posinf=sp["high"] if not isinstance(sp["high"], list) else 0.0)
            lo, hi = (torch.tensor(sp[b], device=dev, dtype=torch.float32) for b in ("low", "high"))
            v = torch.maximum(torch.minimum(v, hi), lo)
            o[k] = v.to(torch.uint8) if sp["dtype"] == "uint8" else v
        return o

    # ---------------------------------------------------------------- reset
    def reset(self, seed=None, options=None, *, mask=None):
        if options and "world_seed" in options:
            self._build_world(options["world_seed"], seed)
            return self.obs(), {}
        if seed is not None:
            self.sim.reseed(seed); self.sens.reseed(seed); mask = None
        E = self.cfg.n_env
        m = torch.ones(E, dtype=torch.bool, device=self.cfg.device) if mask is None else mask
        self.sim.reset(None if mask is None else mask)
        self.active = torch.where(m[:, None], torch.ones_like(self.active), self.active)
        self.steps = torch.where(m, torch.zeros_like(self.steps), self.steps)
        self._coll = self._coll & ~m[:, None]
        self._coll_trunk = self._coll_trunk & ~m[:, None]
        self._coll_crown = self._coll_crown & ~m[:, None]
        self.last_action = torch.where(m[:, None, None], torch.zeros_like(self.last_action), self.last_action)
        self.prev_action = torch.where(m[:, None, None], torch.zeros_like(self.prev_action), self.prev_action)
        self.raw_action = torch.where(m[:, None, None], torch.zeros_like(self.raw_action), self.raw_action)
        self._trail_from = torch.where(m, torch.full_like(self._trail_from, len(self.trail or [])), self._trail_from)
        self.task.reset(m)
        self.sens.update(force=True)
        return self.obs(), {}

    def _build_world(self, world_seed, seed):
        self._build(Sim(replace(self.cfg, seed=world_seed)))
        if seed is not None:
            self.reset(seed=seed)

    # ---------------------------------------------------------------- step
    def step(self, action: torch.Tensor):
        sim, c = self.sim, self.cfg
        if self.action_dim > self.base_action_dim:                                        # trailing channels are messages, not flight commands
            self.task.message(torch.where(self.active[..., None], action[..., self.base_action_dim:], torch.zeros_like(action[..., self.base_action_dim:])))
            action = action[..., :self.base_action_dim]
        if self.action_gain is not None:                                                  # e.g. a slower evader (PursuitTask)
            action = action * self.action_gain[None, :, None]
        act = torch.where(self.active[..., None], action, torch.zeros_like(action)).clamp(-1.0, 1.0)      # finished agents hover
        self.raw_action = act
        self.prev_action = self.last_action.clone()
        if c.action_slew > 0.0:
            act = self.last_action + (act - self.last_action).clamp(-c.action_slew, c.action_slew)
        self.last_action = act
        st = sim.step(act, repeat=self.repeat)
        if self.trail is not None:
            if len(self.trail) >= 20000:                                             # bounded memory: old trails are dropped
                self.trail.clear(); self._trail_from.zero_()
            self.trail.append(sim.pos.detach().cpu().clone())
        self.sens.update(every=self.repeat)
        live = self.active
        collided = (st["hit_tree"] | st["hit_uav"] | (st["hit_ground"] & self.crash_on_ground)) & live
        for k, f in (("trunk", st["hit_trunk"]), ("crown", st["hit_crown"]), ("uav", st["hit_uav"]), ("ground", st["hit_ground"])):
            self.outcomes["cause"][k] += int((f & collided).sum())
        self.task.update(collided, live)
        reward = self.task.reward() * live
        terminated = (self.task.terminated() | (collided & self.terminate_on_collision)) & live
        self._coll |= collided
        self._coll_trunk |= (st["hit_trunk"] & collided)
        self._coll_crown |= (st["hit_crown"] & collided)
        self.active = live & ~terminated
        self.steps += 1
        out_of_time = self.steps * self.dt >= self.episode_s
        truncated = self.active & out_of_time[:, None]
        env_done = ~self.active.any(-1) | out_of_time
        self._count(env_done, truncated)
        info = dict(collided=collided, env_done=env_done)
        o = self.obs()
        if self.auto_reset and env_done.any():
            info["final_obs"] = o
            self.reset(mask=env_done)
            o = self.obs()
        return o, reward, terminated, truncated, info

    def _count(self, env_done, truncated):
        if not env_done.any():
            return
        o, e, D = self.outcomes, env_done, self.cfg.n_uav
        o["episodes"] += int(e.sum()) * D
        o["collision"] += int(self._coll[e].sum())
        o["truncated"] += int(truncated[e].sum())
        s = self.task.success()
        o["success"] += int(s[e].sum()) if s is not None else 0
        o["time_s"] += float(self.steps[e].sum()) * self.dt * D

    def state(self) -> dict:
        """Privileged simulator state (positions, flags, ...) for critics, logging and rendering. Not an observation."""
        return self.sim.state()

    def render(self, e: int = 0, **kw):
        """Frame (H, W, 3) uint8 of env `e`: top-down map + on-board camera inset (see viz.render). Records trails from now on."""
        from . import viz
        if self.trail is None:
            self.trail = []
        return viz.render(self, e, **kw)
