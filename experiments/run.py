"""Train one task with PPO, evaluate it against baselines, render the training stages and write a report.

    python experiments/run.py --task pointgoal --minutes 30 --device cuda --out outputs/exp/pointgoal
    python experiments/run.py --task land --minutes 1 --envs 16 --eval-envs 8 --smoke        # a quick end-to-end check

Output folder: config.json, train_log.csv, curves.png, checkpoints/stage_*.pt, eval.json, gifs/stage_*.gif (+ last frame png), report.md.
"""
import argparse
import csv
import sys

if hasattr(sys.stdout, "reconfigure"):                       # absent in Jupyter's stdout
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")      # Vietnamese role names; the default console codec on Windows cannot print them
import inspect
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from missions import BASELINES, EVAL_WORLD_SEED, PROPRIO_SCALE, SPECS, build, evaluate
from uavsim import policies as P, viz
from uavsim.rl import PPO
from uavsim.task import PointGoalCfg, PointGoalTask

STAGES = [("000", "khởi tạo (chưa huấn luyện)", 0.0), ("025", "25% thời gian huấn luyện", 0.25), ("050", "50%", 0.5), ("100", "kết thúc", 1.0)]


def compose(p0, p1):
    """Agent 0 follows p0, agent 1 follows p1 (any (obs, env) -> action policies)."""
    def f(obs, env):
        a0, a1 = p0(obs, env), p1(obs, env)
        return torch.stack([a0[:, 0], a1[:, 1]], 1)
    return f


def curves(log, path, title):
    it = np.array([r["steps"] for r in log]) / 1e6
    sm = lambda y, w=10: np.convolve(y, np.ones(w) / w, "valid") if len(y) >= w else np.asarray(y)
    fig, ax = plt.subplots(2, 3, figsize=(15, 7.5))
    for k, c in (("success", "tab:green"), ("collision", "tab:red"), ("truncated", "tab:gray")):
        y = np.array([r[k] for r in log]); ax[0, 0].plot(it[len(it) - len(sm(y)):], sm(y), c, label=k)
    ax[0, 0].set(title="tỉ lệ kết thúc theo kiểu (cửa sổ trượt)", xlabel="bước (triệu)", ylim=(-0.02, 1.02)); ax[0, 0].legend()
    for k in [k for k in log[0] if k.startswith("reward_")]:
        y = np.array([r[k] for r in log]); ax[0, 1].plot(it[len(it) - len(sm(y)):], sm(y), label=k[7:])
    ax[0, 1].set(title="thưởng trung bình mỗi bước", xlabel="bước (triệu)"); ax[0, 1].legend()
    for k in [k for k in log[0] if k.endswith("_entropy")]:
        ax[0, 2].plot(it, [r[k] for r in log], label=k[:-8])
    ax[0, 2].set(title="entropy chính sách", xlabel="bước (triệu)"); ax[0, 2].legend()
    for k in [k for k in log[0] if k.endswith("_value_loss")]:
        ax[1, 0].plot(it, [r[k] for r in log], label=k[:-11])
    ax[1, 0].set(title="value loss", xlabel="bước (triệu)", yscale="log"); ax[1, 0].legend()
    for k in [k for k in log[0] if k.endswith("_approx_kl")]:
        ax[1, 1].plot(it, [r[k] for r in log], label=k[:-10])
    ax[1, 1].set(title="approx KL mỗi lần cập nhật", xlabel="bước (triệu)"); ax[1, 1].legend()
    ax[1, 2].plot(it, [r["sps"] for r in log]); ax[1, 2].set(title="tốc độ thu mẫu (agent-bước / giây)", xlabel="bước (triệu)")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=90); plt.close(fig)


def render_stage(task, ppo, ckpt, gif, args, seed):
    ppo.load(ckpt)
    env, _ = build(task, args.device, 1, seed, auto_reset=False)
    env.trail = []
    pol = ppo.policy(deterministic=True)
    obs, _ = env.reset(seed=seed)
    frames = [env.render(px=args.px)]
    for k in range(int(min(env.episode_s, args.gif_seconds) / env.dt)):
        obs, *_ , info = env.step(pol(obs, env))
        if k % 2 == 1:
            frames.append(env.render(px=args.px))
        if bool(info["env_done"][0]):
            break
    frames.extend([env.render(px=args.px)] * 6)
    viz.save_gif(frames, gif, fps=10)
    Image.fromarray(frames[-1]).save(gif.replace(".gif", ".png"))
    succ = env.task.success()
    status = []
    for d in range(env.cfg.n_uav):
        if succ is not None and bool(succ[0, d]):
            status.append("thành công")
        elif bool(env._coll[0, d]):
            status.append("va chạm")
        elif bool(env.active[0, d]):
            status.append("còn bay khi hết đoạn ghi")
        else:
            status.append("kết thúc không thành công")
    return len(frames), f"{env.sim.t:.0f} s mô phỏng; " + ", ".join(f"uav_{d}: {s}" for d, s in enumerate(status))


def fmt(x, pct=False):
    return "–" if x is None else (f"{100 * x:.1f}%" if pct else f"{x:.1f}")


def table_rows(res, spec):
    rows = []
    for d in range(res["agents"]):
        a = res[f"agent{d}"]
        who = f"uav_{d}" if res["agents"] > 1 else "agent"
        rows.append(f"| {who} | {fmt(a['success'], True)} | {fmt(a['collision'], True)} | {fmt(a['timeout'], True)} | {fmt(a['mean_time_success_s'])} |")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(SPECS))
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--envs", type=int, default=None)
    ap.add_argument("--eval-envs", type=int, default=64)
    ap.add_argument("--eval-batches", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    ap.add_argument("--px", type=int, default=420)
    ap.add_argument("--gif-seconds", type=float, default=40.0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--horizon", type=int, default=64)
    args = ap.parse_args()
    out = args.out or os.path.join("outputs", "exp", args.task)
    for sub in ("checkpoints", "gifs"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    envs = args.envs or (128 if args.device == "cuda" else 32)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    t_all = time.time()

    env, spec = build(args.task, args.device, envs, args.seed)
    ppo = PPO(env, spec.groups, spec.keys, scale=PROPRIO_SCALE, lr=args.lr, horizon=args.horizon)
    cfg = dict(task=args.task, title=spec.title, minutes=args.minutes, iters=args.iters, envs=envs, n_uav=spec.n_uav, seed=args.seed, device=args.device,
               hp={k: (list(v) if isinstance(v, tuple) else v) for k, v in ppo.hp.items()}, obs_keys=spec.keys, obs_dim=ppo.enc.dim,
               action_dim=env.action_dim, groups=spec.groups, episode_s=spec.episode_s, world=dict(size=env.cfg.size, res=env.cfg.res, relief=env.cfg.relief,
               density=env.cfg.density_mean, collision=env.cfg.collision, cruise_agl=list(env.cfg.cruise_agl)), control_hz=1 / env.dt,
               torch=torch.__version__, gpu=torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu")
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)

    ck = lambda tag: os.path.join(out, "checkpoints", f"stage_{tag}.pt")
    ppo.save(ck("000"))
    saved = {"025": False, "050": False}
    log_path = os.path.join(out, "train_log.csv")

    def cb(p, row):
        frac = (row["minutes"] / args.minutes) if args.iters is None else row["iteration"] / args.iters
        for tag, f in (("025", 0.25), ("050", 0.5)):
            if frac >= f and not saved[tag]:
                p.save(ck(tag)); saved[tag] = True
        if row["iteration"] % 10 == 1 or row["iteration"] <= 3:
            r = " ".join(f"{k[7:]} {v:+.3f}" for k, v in row.items() if k.startswith("reward_"))
            print(f"it {row['iteration']:4d} steps {row['steps']/1e6:6.2f}M {row['minutes']:5.1f}min sps {row['sps']:6.0f} "
                  f"succ {row['success']:.2f} coll {row['collision']:.2f} trunc {row['truncated']:.2f} | {r}", flush=True)
        if row["iteration"] % 25 == 0:
            with open(log_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader(); w.writerows(p.log)

    print(f"[{args.task}] E={envs} agents={spec.n_uav} device={args.device} obs_dim={ppo.enc.dim}", flush=True)
    t0 = time.time()
    ppo.train(iterations=args.iters, minutes=None if args.iters else args.minutes, callback=cb)
    train_s = time.time() - t0
    ppo.save(ck("100"))
    with open(log_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ppo.log[0])); w.writeheader(); w.writerows(ppo.log)
    curves(ppo.log, os.path.join(out, "curves.png"), f"{spec.title}: huấn luyện PPO ({ppo.steps / 1e6:.2f} triệu agent-bước, {train_s / 60:.1f} phút)")

    # ---------------------------------------------------------------- evaluation
    ppo.load(ck("100"))
    results = {}
    eval_env = [None]                                              # one eval env (worlds are the slow part), reused for every policy
    def ev(label, policy):
        if eval_env[0] is None:
            eval_env[0], _ = build(args.task, args.device, args.eval_envs, EVAL_WORLD_SEED, auto_reset=False)
        results[label] = evaluate(eval_env[0], policy, batches=args.eval_batches)
        print("eval", label, json.dumps({k: v for k, v in results[label].items() if k.startswith("agent")}), flush=True)
    trained = ppo.policy(deterministic=True)
    if args.task == "pointgoal":
        for name, bounds in (("gần (10-30 m)", (10.0, 30.0)), ("trung bình (40-80 m)", (40.0, 80.0)), ("xa (90-140 m)", (90.0, 140.0))):
            e, _ = build("pointgoal", args.device, args.eval_envs, EVAL_WORLD_SEED, auto_reset=False,
                         task_obj=PointGoalTask(PointGoalCfg(goal_dist=bounds)))
            for label, pol in (("đã huấn luyện", trained), *[(k, v) for k, v in BASELINES["pointgoal"].items()]):
                results[f"{name} | {label}"] = evaluate(e, pol, batches=args.eval_batches)
                print("eval", name, label, round(results[f"{name} | {label}"]["agent0"]["success"], 3), flush=True)
    elif args.task == "pursuit":
        rnd = P.random_actions
        for label, pol in (("pursuer đã huấn luyện vs evader đã huấn luyện", trained),
                           ("pursuer đã huấn luyện vs evader ngẫu nhiên", compose(trained, rnd)),
                           ("pure_pursuit (viết tay) vs evader đã huấn luyện", compose(P.pure_pursuit, trained)),
                           ("pure_pursuit (viết tay) vs evader ngẫu nhiên", compose(P.pure_pursuit, rnd)),
                           ("random vs random", rnd)):
            ev(label, pol)
    else:
        ev("đã huấn luyện", trained)
        for k, v in BASELINES[args.task].items():
            ev(k, v)
    json.dump(results, open(os.path.join(out, "eval.json"), "w"), indent=1)

    # ---------------------------------------------------------------- stage renders
    stage_info = []
    for tag, label, _ in STAGES:
        n, oc = render_stage(args.task, ppo, ck(tag), os.path.join(out, "gifs", f"stage_{tag}.gif"), args, args.seed + 999)
        stage_info.append((tag, label, n, oc))
        print("gif", tag, n, "frames", oc, flush=True)
    ppo.load(ck("100"))
    write_report(out, args, spec, cfg, ppo, results, stage_info, train_s, time.time() - t_all, env)
    print("done in", round(time.time() - t_all), "s ->", out, flush=True)


def write_report(out, args, spec, cfg, ppo, results, stages, train_s, total_s, env):
    last = ppo.log[-1]
    tail = ppo.log[-max(5, len(ppo.log) // 10):]
    train_tail = {k: float(np.mean([r[k] for r in tail])) for k in ("success", "collision", "truncated")}
    task_cls = type(env.task)
    L = [f"# Báo cáo: {spec.title}", "",
         f"*Tạo tự động bởi `experiments/run.py --task {args.task}` ngày {time.strftime('%Y-%m-%d %H:%M')}. Mọi số liệu dưới đây lấy từ lần chạy này (`eval.json`, `train_log.csv`).*", "",
         "## 1. Nhiệm vụ", "", "```text", inspect.cleandoc(task_cls.__doc__ or ""), "```", ""]
    L += ["## 2. Thiết lập", "",
          f"- Thế giới: miền {cfg['world']['size']:.0f} m (lưới {cfg['world']['res']} m), độ cao địa hình {cfg['world']['relief']:.0f} m, mật độ cây {cfg['world']['density']} cây/m², va chạm `{cfg['world']['collision']}`, độ cao bay mặc định {cfg['world']['cruise_agl']} m.",
          f"- Số UAV: {cfg['n_uav']}; bước điều khiển {cfg['control_hz']:.0f} Hz; giới hạn mỗi episode {cfg['episode_s']:.0f} s.",
          f"- Cảm biến: {', '.join(spec.env_kw.get('sensors', ())) or 'không (quan sát lấy từ nhiệm vụ)'}; hành động {cfg['action_dim']} chiều ({'tiến, trái, yaw, lên/xuống' if cfg['action_dim'] == 4 else 'tiến, trái, yaw; độ cao do autopilot bám địa hình'}).",
          f"- Quan sát đưa vào mạng: {', '.join(spec.keys)} ({cfg['obs_dim']} số).",
          f"- Mạng: MLP {cfg['hp']['hidden']} tanh, một mạng actor-critic cho mỗi nhóm {{{', '.join(f'{k}: agent {v}' for k, v in spec.groups.items())}}}.",
          f"- PPO: gamma {cfg['hp']['gamma']}, lambda {cfg['hp']['lam']}, lr {cfg['hp']['lr']} (giảm tuyến tính tới {cfg['hp']['lr_final']}x), clip {cfg['hp']['clip']}, {cfg['hp']['epochs']} epoch × {cfg['hp']['minibatches']} minibatch, horizon {cfg['hp']['horizon']}, {cfg['envs']} env song song.",
          f"- Phần cứng: {cfg['gpu']}, torch {cfg['torch']}. Huấn luyện {train_s / 60:.1f} phút = {ppo.steps / 1e6:.2f} triệu agent-bước ({ppo.iteration} lần cập nhật), cả quy trình {total_s / 60:.1f} phút.", ""]
    L += ["## 3. Huấn luyện", "", "![đường cong huấn luyện](curves.png)", "",
          f"Trung bình {len(tail)} lần cập nhật cuối (episode kết thúc trong lúc huấn luyện, hành động ngẫu nhiên có nhiễu): thành công {100 * train_tail['success']:.1f}%, va chạm {100 * train_tail['collision']:.1f}%, hết giờ {100 * train_tail['truncated']:.1f}%.", ""]
    L += ["## 4. Đánh giá (chính sách tất định, thế giới mới, hạt giống khác)", "",
          f"{args.eval_envs} env × {args.eval_batches} lượt = {args.eval_envs * args.eval_batches} episode mỗi dòng. Thế giới đánh giá **không trùng** thế giới huấn luyện. Cỡ mẫu nhỏ: chênh dưới ~7 điểm phần trăm là nhiễu.", ""]
    groups = {}
    for k, v in results.items():
        groups.setdefault(k.split(" | ")[0] if " | " in k else "", []).append((k.split(" | ")[-1], v))
    for g, items in groups.items():
        if g:
            L += [f"**{g}**", ""]
        L += ["| đối tượng | thành công | va chạm | hết giờ | thời gian thành công (s) |", "|---|---|---|---|---|"]
        for label, v in items:
            a0 = v["agent0"]
            if v["agents"] == 1 or args.task == "pursuit":
                L.append(f"| {label} | {fmt(a0['success'], True)} | {fmt(a0['collision'], True)} | {fmt(a0['timeout'], True)} | {fmt(a0['mean_time_success_s'])} |")
            else:
                L.append(f"| {label} | bất kỳ UAV tới: {fmt(v['team_success_any'], True)}; cả đội tới: {fmt(v['team_success_all'], True)} | "
                         f"{fmt(np.mean([v[f'agent{d}']['collision'] for d in range(v['agents'])]), True)} | "
                         f"{fmt(np.mean([v[f'agent{d}']['timeout'] for d in range(v['agents'])]), True)} | {fmt(v['time_to_reach_s'])} |")
        L.append("")
    extra = [(k, v) for k, v in results.items() if v.get("time_to_first_detection_s") is not None]
    if extra:
        L += ["**Tìm bãi đáp: thời gian và độ phủ**", "", "| đối tượng | thời gian tới lần phát hiện đầu (s) | thời gian tới bãi đáp (s) | độ phủ bản đồ lúc kết thúc | trùng lặp vùng khảo sát | tỉ lệ cặp liên lạc được |", "|---|---|---|---|---|---|"]
        for k, v in extra:
            L.append(f"| {k} | {fmt(v['time_to_first_detection_s'])} | {fmt(v['time_to_reach_s'])} | {fmt(v['coverage_at_end'], True)} | "
                     f"{fmt(v.get('overlap'), True)} | {fmt(v.get('link_rate_at_end'), True)} |")
        L.append("")
    L += ["## 5. Các giai đoạn huấn luyện (một episode, chính sách tất định, thế giới riêng)", ""]
    for tag, label, n, oc in stages:
        L += [f"**{label}** ({n} khung hình; {oc})", "", f"![{label}](gifs/stage_{tag}.gif)", ""]
    L += ["Hình: bản đồ nhìn từ trên (tán cây mờ, thân cây chấm nâu), quỹ đạo từng UAV theo màu, vòng tròn = mục tiêu/bãi đáp, chấm trắng = lidar, khung góc phải = camera tổng hợp trên UAV đầu tiên.", ""]
    L += ["## 6. Hạn chế (đọc trước khi trích số liệu)", "",
          "- Một lần huấn luyện, một hạt giống: không có khoảng tin cậy giữa các lần chạy; đường cong chỉ cho thấy xu hướng.",
          "- Thời gian huấn luyện bị chặn theo phút; chính sách có thể chưa hội tụ (xem đường cong).",
          "- Vật lý, cảm biến, tán lá và thông số bãi đáp là giá trị điển hình hoặc giả định, chưa đo trên máy bay thật; cảm biến bãi đáp là bộ phát hiện lý tưởng hoá (không phải xử lý ảnh).",
          "- Thế giới huấn luyện lấy từ một tập thế giới sinh ngẫu nhiên cố định; đánh giá dùng tập khác nhưng cùng bộ sinh.",
          "- Hình trực quan là camera tổng hợp, không phải ảnh dựng thật.", ""]
    L += ["## 7. Mã nguồn của nhiệm vụ", "", f"`uavsim/{'task' if args.task == 'pointgoal' else 'mission'}.py` — lớp `{task_cls.__name__}` (phần thưởng, kết thúc, quan sát):", "",
          "```python", inspect.getsource(task_cls), "```", "",
          "Bộ huấn luyện: `uavsim/rl/ppo.py`; cấu hình nhiệm vụ và đánh giá: `experiments/missions.py`; chạy: `experiments/run.py`.", ""]
    open(os.path.join(out, "report.md"), "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
