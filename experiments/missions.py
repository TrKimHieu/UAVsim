"""The five training tasks: environment builders, observation choices, baselines and the evaluation protocol.

  pointgoal   single agent, fly to a goal anywhere (near / medium / far), low among the trees, lidar2d
  land        single agent, land softly on a pad in view (altitude control, pad sensor, lidar2d)
  find        single agent, survey above the canopy until the pad is detected, then fly to it
  pursuit     two agents, uav_0 chases the slower uav_1 (separate networks, trained against each other)
  team        three agents survey together, share coverage, and the first detection is broadcast
"""
from dataclasses import dataclass, replace

import numpy as np
import torch

from uavsim import Cfg, UAVEnv
from uavsim import policies as P
from uavsim.mission import CommCfg, FindCfg, FindPadTask, LandCfg, LandTask, PursuitCfg, PursuitTask, TeamFindPadTask
from uavsim.sensors import SensorCfg
from uavsim.task import PointGoalCfg, PointGoalTask

EVAL_WORLD_SEED = 777_000          # evaluation worlds are the same for every training seed and every method (see docs/SPEC.md, section 7)
PROPRIO_SCALE = {"proprio": [10, 10, 5, 0.7, 0.7, 30, 2]}       # vx, vy, vz, pitch, roll, agl, yaw rate: bounds are too loose to normalise by
SENSORS = replace(SensorCfg(), lidar2d_n=36, lidar_dropout=0.0, ray_trees=96, ray_step=4.0)   # 10 deg lidar, 16 m: ~40 trees in range, 96 nearest tested


@dataclass
class Spec:
    name: str
    title: str
    n_uav: int
    keys: list
    groups: dict
    env_kw: dict
    cfg_kw: dict
    make_task: object
    episode_s: float
    roles: dict = None          # group name -> human role


def _specs():
    return {
        "pointgoal": Spec("pointgoal", "Đi tới điểm đích bất kỳ (gần / trung bình / xa)", 1, ["proprio", "goal", "lidar2d"], {"agent": [0]},
                          dict(sensors=("lidar2d",), sensor_cfg=SENSORS), {}, lambda: PointGoalTask(PointGoalCfg(goal_dist=(10.0, 120.0))), 100.0),
        "land": Spec("land", "Hạ cánh xuống bãi đáp trong tầm nhìn", 1, ["proprio", "pad_est", "pad_known"], {"agent": [0]},
                     dict(sensors=("pad",), sensor_cfg=SENSORS, altitude_control=True, crash_on_ground=False), dict(collision="slide"),
                     lambda: LandTask(LandCfg()), 40.0),
        "find": Spec("find", "Khảo sát khu vực để tìm bãi đáp", 1, ["proprio", "pos", "heading", "visited", "pad_est", "pad_known"], {"agent": [0]},
                     dict(sensors=("pad",), sensor_cfg=SENSORS), dict(cruise_agl=(25.0, 30.0)), lambda: FindPadTask(FindCfg()), 150.0),
        "pursuit": Spec("pursuit", "Hai UAV: một đuổi, một chạy trốn", 2, ["proprio", "opp", "pos"], {"pursuer": [0], "evader": [1]},
                        dict(sensors=(), sensor_cfg=SENSORS), dict(cruise_agl=(25.0, 30.0)), lambda: PursuitTask(PursuitCfg()), 60.0,
                        roles={"pursuer": "uav_0 (đuổi)", "evader": "uav_1 (chạy trốn, chậm hơn 25%)"}),
        **{name: Spec(name, f"Nhiều UAV cùng khảo sát để tìm bãi đáp ({label})", 3,
                      ["proprio", "pos", "heading", "visited", "pad_est", "pad_known", "others"] + (["msg"] if mode == "learned" else []), {"agent": [0, 1, 2]},
                      dict(sensors=("pad",), sensor_cfg=SENSORS), dict(cruise_agl=(25.0, 30.0)),
                      (lambda mode=mode: TeamFindPadTask(FindCfg(comm=CommCfg(mode)))), 150.0)
           for name, mode, label in (("team", "range", "liên lạc trong tầm 60 m, hợp nhất bản đồ"), ("team_none", "none", "không liên lạc"),
                                     ("team_oracle", "oracle", "liên lạc hoàn hảo, mọi khoảng cách"),
                                     ("team_learned", "learned", "kênh tin nhắn học được, trong tầm 60 m"))},
    }


SPECS = _specs()


def build(task: str, device="cpu", envs=64, seed=0, auto_reset=True, task_obj=None, **cfg_over):
    s = SPECS[task]
    cfg = Cfg(n_env=envs, n_uav=s.n_uav, size=200.0, res=1.0, seed=seed, device=device, **{**s.cfg_kw, **cfg_over})
    env = UAVEnv(cfg, task_obj or s.make_task(), episode_s=s.episode_s, auto_reset=auto_reset, **s.env_kw)
    return env, s


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def evaluate(env, policy, batches=2, max_steps=None):
    """Run `batches` full episodes on every env (auto_reset=False env) and collect per-agent outcomes + task-specific timings."""
    assert not env.auto_reset
    E, D, dt = env.cfg.n_env, env.cfg.n_uav, env.dt
    rec = dict(success=[], collided=[], t_end=[], t_found=[], t_reach=[], covered=[], truncated=[], overlap=[], links=[])
    for _ in range(batches):
        obs, _ = env.reset()
        t_end = torch.full((E, D), float("nan"), device=env.cfg.device)
        for k in range(max_steps or int(env.episode_s / dt) + 2):
            was = env.active.clone()
            obs, r, term, trunc, info = env.step(policy(obs, env))
            t_end = torch.where(was & ~env.active & torch.isnan(t_end), torch.full_like(t_end, (k + 1) * dt), t_end)
            if bool(info["env_done"].all()):
                break
        succ = env.task.success()
        rec["success"].append((succ if succ is not None else torch.zeros(E, D, dtype=torch.bool, device=t_end.device)).cpu())
        rec["collided"].append(env._coll.cpu()); rec["truncated"].append(env.active.cpu())
        rec["t_end"].append(t_end.cpu())
        for name, key in (("t_found", "found_step"), ("t_reach", "reach_step")):
            v = getattr(env.task, key, None)
            rec[name].append((torch.where(v >= 0, v.float() * dt, torch.full_like(v.float(), float("nan"))).cpu()) if v is not None else torch.full((E, D), float("nan")))
        vis = getattr(env.task, "visited", None)
        rec["covered"].append(vis.flatten(1).float().mean(1).cpu() if vis is not None else torch.full((E,), float("nan")))
        ov = getattr(env.task, "overlap", None)
        rec["overlap"].append(ov().cpu() if ov is not None else torch.full((E,), float("nan")))
        lk = getattr(env.task, "link_rate", None)
        rec["links"].append(lk().cpu() if lk is not None else torch.full((E,), float("nan")))
    cat = {k: torch.cat(v) for k, v in rec.items()}
    out = dict(episodes=int(cat["success"].shape[0]), agents=D)
    for d in range(D):
        out[f"agent{d}"] = dict(success=float(cat["success"][:, d].float().mean()), collision=float(cat["collided"][:, d].float().mean()),
                                timeout=float(cat["truncated"][:, d].float().mean()),
                                mean_time_success_s=_nanmean(cat["t_end"][:, d][cat["success"][:, d]]))
    out["team_success_any"] = float(cat["success"].any(-1).float().mean())
    out["team_success_all"] = float(cat["success"].all(-1).float().mean())
    tf = torch.where(torch.isnan(cat["t_found"]), torch.full_like(cat["t_found"], float("inf")), cat["t_found"]).min(-1).values    # first finder per episode
    tf = torch.where(torch.isinf(tf), torch.full_like(tf, float("nan")), tf)
    out["time_to_first_detection_s"] = _nanmean(tf) if not torch.isnan(tf).all() else None
    out["time_to_reach_s"] = _nanmean(cat["t_reach"])
    out["coverage_at_end"] = _nanmean(cat["covered"]) if not torch.isnan(cat["covered"]).all() else None
    out["overlap"] = _nanmean(cat["overlap"]) if D > 1 and not torch.isnan(cat["overlap"]).all() else None
    out["link_rate_at_end"] = _nanmean(cat["links"]) if D > 1 and not torch.isnan(cat["links"]).all() else None
    return out


def _nanmean(x):
    x = x[~torch.isnan(x)] if x.numel() else x
    return float(x.mean()) if x.numel() else None


BASELINES = {
    "pointgoal": {"random": P.random_actions, "blind_goal (bay thẳng)": P.blind_goal, "lidar_goal_seeker (VFH, viết tay)": P.lidar_goal_seeker},
    "land": {"random": P.random_actions, "scripted_lander (viết tay)": P.scripted_lander},
    "find": {"random": P.random_actions, "random_walk (lang thang mượt)": P.random_walk, "lawnmower (quét luống, viết tay)": P.lawnmower},
    **{k: {"random": P.random_actions, "random_walk (lang thang mượt)": P.random_walk, "lawnmower (quét luống, viết tay)": P.lawnmower}
       for k in ("team", "team_none", "team_oracle", "team_learned")},
    "pursuit": {},          # defined against the trained opponent in run.py
}
