"""The landing task: environment builder, observation choices, baselines and the evaluation protocol.

  land   single agent, spawns at a random place in view of a pad, lands softly on it (altitude control, pad sensor)
"""
from dataclasses import dataclass, field, replace

import numpy as np
import torch

from uavsim import Cfg, UAVEnv
from uavsim import policies as P
from uavsim.mission import (LAND_ENV, LAND_EPISODE_S, LAND_PHYSICS, LAND_SENSOR_CFG, SURVEY_EPISODE_S, SURVEY_PHYSICS, LandCfg, LandTask,
                            SurveyLandCfg, SurveyLandTask, TEAM_N_UAV, TeamSurveyLandCfg, TeamSurveyLandTask)
from uavsim.sensors import SensorCfg

EVAL_WORLD_SEED = 777_000          # evaluation worlds are the same for every training seed and every method (see docs/SPEC.md, section 7)
PROPRIO_SCALE = {"proprio": [10, 10, 5, 0.7, 0.7, 30, 2]}       # vx, vy, vz, pitch, roll, agl, yaw rate: bounds are too loose to normalise by
SENSORS = LAND_SENSOR_CFG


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
    ppo_hp: dict = field(default_factory=dict)      # PPO settings of the task's own training script


def _specs():
    return {
        "land": Spec(
            "land", "Hạ cánh xuống bãi đáp trong tầm nhìn", 1,
            ["proprio", "pad_est", "pad_close", "pad_known", "prev_action", "motion_hist", "lidar3d"],
            {"agent": [0]},
            LAND_ENV,
            LAND_PHYSICS,
            lambda: LandTask(LandCfg()), LAND_EPISODE_S,
        ),
        "survey_land": Spec(
            "survey_land", "Bay xa, khảo sát tìm bãi đáp rồi hạ cánh", 1,
            ["proprio", "pos", "heading", "visited", "pad_est", "pad_close", "pad_known", "prev_action", "motion_hist", "lidar3d"],
            {"agent": [0]},
            LAND_ENV,
            SURVEY_PHYSICS,
            lambda: SurveyLandTask(SurveyLandCfg()), SURVEY_EPISODE_S,
        ),
        "team_survey_land": Spec(
            "team_survey_land", "Đội UAV cùng khảo sát tìm bãi đáp rồi cùng hạ cánh", TEAM_N_UAV,
            ["proprio", "pos", "heading", "visited", "others", "pad_est", "pad_close", "pad_known", "prev_action", "motion_hist", "lidar3d",
             "free_dist", "search_goal", "terrain", "plan"],
            {"agent": list(range(TEAM_N_UAV))},                        # one policy shared by all UAVs
            LAND_ENV,
            SURVEY_PHYSICS,
            lambda: TeamSurveyLandTask(TeamSurveyLandCfg()), SURVEY_EPISODE_S,
            ppo_hp=dict(ego_survey=True, dual_survey=True, gamma=0.995, horizon=64, minibatches=4, hidden=(256, 256), init_log_std=-0.75,
                        lidar_prox_scale=3.5, caps_survey_scale=0.70),
        ),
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
    rec = dict(success=[], collided=[], hit_trunk=[], hit_crown=[], bad_touch=[], t_end=[], t_found=[], t_reach=[], covered=[],
               truncated=[], overlap=[], links=[], touch_dist=[], touch_vh=[], touch_vz=[],
               act_rate=[], att_rate=[], yaw_rate=[], tilt=[],
               term_act_rate=[], term_att_rate=[], term_yaw_rate=[], agl=[], high=[], speed=[], cruise=[], fwd=[], back=[])
    rad2deg = 180.0 / np.pi
    for _ in range(batches):
        obs, _ = env.reset()
        t_end = torch.full((E, D), float("nan"), device=env.cfg.device)
        ar_sum = torch.zeros(E, D, device=env.cfg.device)
        att_sum = torch.zeros(E, D, device=env.cfg.device)
        yaw_sum = torch.zeros(E, D, device=env.cfg.device)
        tilt_sum = torch.zeros(E, D, device=env.cfg.device)
        n_live = torch.zeros(E, D, device=env.cfg.device)
        tar_sum = torch.zeros(E, D, device=env.cfg.device)
        tatt_sum = torch.zeros(E, D, device=env.cfg.device)
        tyaw_sum = torch.zeros(E, D, device=env.cfg.device)
        n_term = torch.zeros(E, D, device=env.cfg.device)
        n_term_da = torch.zeros(E, D, device=env.cfg.device)
        audit = {q: torch.zeros(E, D, device=env.cfg.device) for q in ("agl", "high", "speed", "cruise", "fwd", "back")}
        for k in range(max_steps or int(env.episode_s / dt) + 2):
            was = env.active.clone()
            obs, r, term, trunc, info = env.step(policy(obs, env))
            wf = was.float()
            da = (env.last_action - env.prev_action).norm(dim=-1)
            att_d = env.sim.rates[..., :2].norm(dim=-1) * rad2deg
            yaw_d = env.sim.rates[..., 2].abs() * rad2deg
            if k > 0:
                ar_sum = ar_sum + da * wf
            att_sum = att_sum + att_d * wf
            yaw_sum = yaw_sum + yaw_d * wf
            tilt_sum = tilt_sum + torch.hypot(env.sim.pitch, env.sim.roll) * rad2deg * wf
            n_live = n_live + wf
            v, vh = env.sim.vel[..., :2], env.sim.vel[..., :2].norm(dim=-1)                  # forward-flight audit: is the nose where the UAV is going?
            cos_nose = env.body_xy(v)[..., 0] / vh.clamp(min=0.1)
            cruise = wf * (vh > 1.5)
            for q, x in (("speed", vh * wf), ("cruise", cruise), ("fwd", cruise * (cos_nose > 0.7)), ("back", cruise * (cos_nose < 0.0))):
                audit[q] = audit[q] + x
            agl_now = getattr(env.task, "agl", None)
            if agl_now is not None:
                tz = (was & (agl_now < 3.5)).float()
                if k > 0:
                    tar_sum = tar_sum + da * tz
                    n_term_da = n_term_da + tz
                tatt_sum = tatt_sum + att_d * tz
                tyaw_sum = tyaw_sum + yaw_d * tz
                n_term = n_term + tz
                audit["agl"], audit["high"] = audit["agl"] + agl_now * wf, audit["high"] + (agl_now > 14.0) * wf
            t_end = torch.where(was & ~env.active & torch.isnan(t_end), torch.full_like(t_end, (k + 1) * dt), t_end)
            if bool(info["env_done"].all()):
                break
        succ = env.task.success()
        rec["success"].append((succ if succ is not None else torch.zeros(E, D, dtype=torch.bool, device=t_end.device)).cpu())
        rec["collided"].append(env._coll.cpu()); rec["truncated"].append(env.active.cpu())
        ct = getattr(env, "_coll_trunk", None)
        cc = getattr(env, "_coll_crown", None)
        bt = getattr(env.task, "_bad_touch", None)
        rec["hit_trunk"].append(ct.cpu() if ct is not None else torch.zeros(E, D, dtype=torch.bool))
        rec["hit_crown"].append(cc.cpu() if cc is not None else torch.zeros(E, D, dtype=torch.bool))
        rec["bad_touch"].append(bt.cpu() if bt is not None else torch.zeros(E, D, dtype=torch.bool))
        rec["t_end"].append(t_end.cpu())
        for rk, attr in (("touch_dist", "touch_dist"), ("touch_vh", "touch_vh"), ("touch_vz", "touch_vz")):
            tv = getattr(env.task, attr, None)
            rec[rk].append(tv.cpu() if tv is not None else torch.full((E, D), float("nan")))
        denom = n_live.clamp(min=1.0)
        rec["act_rate"].append((ar_sum / (n_live - 1.0).clamp(min=1.0)).cpu())
        rec["att_rate"].append((att_sum / denom).cpu())
        rec["yaw_rate"].append((yaw_sum / denom).cpu())
        rec["tilt"].append((tilt_sum / denom).cpu())
        for q in ("agl", "high", "speed"):
            rec[q].append((audit[q] / denom).cpu())
        for q in ("cruise", "fwd", "back"):
            rec[q].append(audit[q].cpu())
        nan_ed = torch.full((E, D), float("nan"), device=env.cfg.device)
        rec["term_act_rate"].append(torch.where(n_term_da > 0, tar_sum / n_term_da.clamp(min=1.0), nan_ed).cpu())
        rec["term_att_rate"].append(torch.where(n_term > 0, tatt_sum / n_term.clamp(min=1.0), nan_ed).cpu())
        rec["term_yaw_rate"].append(torch.where(n_term > 0, tyaw_sum / n_term.clamp(min=1.0), nan_ed).cpu())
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
        ok_m = cat["success"][:, d]
        out[f"agent{d}"] = dict(success=float(ok_m.float().mean()), collision=float(cat["collided"][:, d].float().mean()),
                                timeout=float(cat["truncated"][:, d].float().mean()),
                                hit_trunk=float(cat["hit_trunk"][:, d].float().mean()),
                                hit_crown=float(cat["hit_crown"][:, d].float().mean()),
                                hit_uav=float((cat["collided"][:, d] & ~cat["hit_trunk"][:, d] & ~cat["hit_crown"][:, d]).float().mean()),
                                bad_touchdown=float(cat["bad_touch"][:, d].float().mean()),
                                mean_time_success_s=_nanmean(cat["t_end"][:, d][ok_m]),
                                mean_touch_dist_m=_nanmean(cat["touch_dist"][:, d][ok_m]),
                                mean_touch_vh_m_s=_nanmean(cat["touch_vh"][:, d][ok_m]),
                                mean_touch_vz_m_s=_nanmean(cat["touch_vz"][:, d][ok_m]),
                                p95_touch_vz_m_s=_quantile(cat["touch_vz"][:, d][ok_m], 0.95), max_touch_vz_m_s=_quantile(cat["touch_vz"][:, d][ok_m], 1.0),
                                mean_action_rate=_nanmean(cat["act_rate"][:, d]),
                                mean_att_rate_deg_s=_nanmean(cat["att_rate"][:, d]),
                                mean_yaw_rate_deg_s=_nanmean(cat["yaw_rate"][:, d]),
                                mean_tilt_deg=_nanmean(cat["tilt"][:, d]),
                                term_action_rate=_nanmean(cat["term_act_rate"][:, d]),
                                term_att_rate_deg_s=_nanmean(cat["term_att_rate"][:, d]),
                                term_yaw_rate_deg_s=_nanmean(cat["term_yaw_rate"][:, d]),
                                forward_flight_frac=float(cat["fwd"][:, d].sum() / cat["cruise"][:, d].sum().clamp(min=1.0)),
                                backward_flight_frac=float(cat["back"][:, d].sum() / cat["cruise"][:, d].sum().clamp(min=1.0)),
                                mean_agl_m=_nanmean(cat["agl"][:, d]), frac_above_14m=_nanmean(cat["high"][:, d]),
                                mean_speed_m_s=_nanmean(cat["speed"][:, d]))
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


def _quantile(x, q):
    x = x[~torch.isnan(x)]
    return float(x.quantile(q)) if x.numel() else None


def _nanmean(x):
    x = x[~torch.isnan(x)] if x.numel() else x
    return float(x.mean()) if x.numel() else None


BASELINES = {"land": {"random": P.random_actions, "scripted_lander (viết tay)": P.scripted_lander},
             "survey_land": {"random": P.random_actions, "lawnmower + hạ cánh hình nón (viết tay)": P.scripted_survey_lander},
             "team_survey_land": {"random": P.random_actions, "chia dải quét + hạ cánh (viết tay)": P.scripted_team_lander,
                                  "team_pilot (viết tay, có bộ nhớ)": P.team_pilot}}
