"""Training of `team_survey_land` (3 UAVs, one shared network), the recipe that produced best.pt of `survey_land`:

  1. DAgger   imitation of `policies.team_pilot`                                      -> dagger_part.pt (periodic), dagger.pt
  2. PPO      fine-tuning from dagger.pt: critic warm-up, small steps, low noise      -> ppo_part.pt (periodic), ppo_025/050/075/100.pt
  3. choose   the best of them on validation worlds (seed 888)                        -> best.pt
  4. report   once on the fixed evaluation worlds (EVAL_WORLD_SEED): best.pt, the same best.pt without communication (comm_range = 0), and the
              hand-written pilot                                                      -> eval_final.json, report_team.md, curves.png

    python experiments/train_team_survey.py --out outputs/exp/team_s0 --dagger-minutes 45 --ppo-minutes 90 --envs 128 --device cuda

Running the same command again continues where it stopped: finished stages are skipped, an interrupted stage goes on from its last periodic
checkpoint with the minutes that were left. The landing policy is frozen during PPO unless --no-freeze-land: the reward pays for time, and on
`survey_land` PPO traded a 0.6 m/s touchdown for a 1.0 m/s one.
"""
import argparse
import csv
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from missions import EVAL_WORLD_SEED, PROPRIO_SCALE, build, evaluate
from uavsim import policies as P
from uavsim.rl import PPO

TASK, VAL_WORLD_SEED = "team_survey_land", 888
STAGES = ("dagger", "ppo_025", "ppo_050", "ppo_075", "ppo_100")
PPO_HP = dict(critic_warmup=12, lr=1e-4, lr_final=0.1, clip=0.12, target_kl=0.01, max_log_std=-1.9, end_max_log_std=-2.6, std_anneal_start=0.3,
              progress_start=0.65, caps_t=0.05, caps_s=0.03)


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/exp/team_s0")
    ap.add_argument("--dagger-minutes", type=float, default=45)
    ap.add_argument("--ppo-minutes", type=float, default=90)
    ap.add_argument("--envs", type=int, default=128, help="parallel worlds, 3 UAVs each")
    ap.add_argument("--eval-envs", type=int, default=64)
    ap.add_argument("--final-batches", type=int, default=4, help="final episodes = eval-envs x final-batches, per policy")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--save-minutes", type=float, default=5.0, help="time between periodic checkpoints")
    ap.add_argument("--no-freeze-land", action="store_true", help="let PPO change the landing policy too")
    ap.add_argument("--max-eval-steps", type=int, default=None, help="cut evaluations short (smoke test only)")
    ap.add_argument("--smoke", action="store_true", help="about a minute on a GPU: every stage once, tiny sizes; the numbers mean nothing")
    a = ap.parse_args(argv)
    if a.smoke:
        a.dagger_minutes, a.ppo_minutes, a.envs, a.eval_envs, a.final_batches, a.max_eval_steps = 0.15, 0.15, 8, 2, 1, 20
    return a


def team_row(r):
    """The team's numbers of one `evaluate` result: means over the UAVs, plus every UAV's own success."""
    ag = [r[f"agent{d}"] for d in range(r["agents"])]
    mean = lambda k: (lambda v: sum(v) / len(v) if v else None)([x[k] for x in ag if x[k] is not None])
    big = [x["max_touch_vz_m_s"] for x in ag if x["max_touch_vz_m_s"] is not None]
    return dict(team_success_all=r["team_success_all"], success=mean("success"), success_per_uav=[x["success"] for x in ag],
                collision=mean("collision"), hit_trunk=mean("hit_trunk"), hit_crown=mean("hit_crown"), hit_uav=mean("hit_uav"),
                bad_touchdown=mean("bad_touchdown"), timeout=mean("timeout"), mean_time_success_s=mean("mean_time_success_s"),
                coverage_at_end=r["coverage_at_end"], overlap=r["overlap"], link_rate_at_end=r["link_rate_at_end"],
                time_to_first_detection_s=r["time_to_first_detection_s"], mean_touch_vz_m_s=mean("mean_touch_vz_m_s"),
                max_touch_vz_m_s=max(big) if big else None, mean_touch_dist_m=mean("mean_touch_dist_m"), term_att_rate_deg_s=mean("term_att_rate_deg_s"))


def run(a):
    ck = os.path.join(a.out, "checkpoints")
    os.makedirs(ck, exist_ok=True)
    path = lambda n: os.path.join(ck, n + ".pt")
    have = lambda n: os.path.exists(path(n))
    log_f = open(os.path.join(a.out, "progress.log"), "a", encoding="utf-8")

    def say(*x):
        line = time.strftime("%H:%M:%S ") + " ".join(str(v) for v in x)
        print(line, flush=True); log_f.write(line + "\n"); log_f.flush()

    def save(ppo, name):                                          # never leaves a half-written checkpoint behind
        ppo.save(path(name) + ".tmp"); os.replace(path(name) + ".tmp", path(name))

    def dump(obj, name):
        with open(os.path.join(a.out, name), "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=1, ensure_ascii=False)

    def read(name, default):
        f = os.path.join(a.out, name)
        return json.load(open(f, encoding="utf-8")) if os.path.exists(f) else default

    def write_csv(name, rows):
        if rows:
            with open(os.path.join(a.out, name), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[-1]), extrasaction="ignore", restval=""); w.writeheader(); w.writerows(rows)

    def read_csv(name):
        f = os.path.join(a.out, name)
        return list(csv.DictReader(open(f))) if os.path.exists(f) else []

    if os.name == "nt":                                           # keep Windows awake while this process runs (no system setting is changed)
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    torch.manual_seed(a.seed)
    gpu = torch.cuda.get_device_name(0) if a.device.startswith("cuda") else "cpu"
    say("start", vars(a), gpu, "torch", torch.__version__)
    env, spec = build(TASK, a.device, a.envs, a.seed)
    ppo = PPO(env, spec.groups, spec.keys, scale=PROPRIO_SCALE, **spec.ppo_hp)
    say("env ready, obs_dim", ppo.enc.dim, "| worlds", a.envs, "| UAVs", spec.n_uav)
    dump(dict(vars(a), task=TASK, gpu=gpu, obs_keys=spec.keys, obs_dim=ppo.enc.dim, comm_range=env.task.c.comm_range, ppo_stage=PPO_HP,
              hp={k: str(v) for k, v in ppo.hp.items()}), "config.json")
    every = a.save_minutes * 60

    # ---- 1. imitation
    if not have("dagger"):
        old = read_csv("dagger_log.csv")
        done = float(old[-1]["minutes"]) if old and have("dagger_part") else 0.0
        if done:
            ppo.load(path("dagger_part")); say(f"continuing DAgger after {done:.1f} min")
        rows, last = (old if done else []), [time.time()]

        def cb(p, row):
            rows.append(row)
            if len(rows) <= 3 or len(rows) % 5 == 0:
                say("dagger", {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
            if time.time() - last[0] > every:
                save(p, "dagger_part"); write_csv("dagger_log.csv", rows); last[0] = time.time()
        if done < a.dagger_minutes:
            ppo.dagger(P.team_pilot, minutes=a.dagger_minutes, minutes_done=done, warm=1 if done else 6, callback=cb)
        write_csv("dagger_log.csv", rows)
        ppo.iteration = ppo.steps = 0
        save(ppo, "dagger")

    # ---- 2. PPO from the imitated policy
    if a.ppo_minutes > 0 and not have("ppo_100"):
        old = read_csv("train_log.csv")
        done = float(old[-1]["minutes"]) if old and have("ppo_part") else 0.0
        ppo.load(path("ppo_part" if done else "dagger"))
        if done:
            say(f"continuing PPO after {done:.1f} min")
        else:
            ppo.iteration = ppo.steps = 0
            with torch.no_grad():
                for m in ppo.nets.values():
                    m.log_std_s.fill_(-2.0); m.log_std_l.fill_(-2.0)
        ppo.hp.update(PPO_HP)
        if not a.no_freeze_land:
            ppo.freeze_landing()
        for o in ppo.opts.values():
            o.state.clear()
        ppo.log = old if done else []
        ppo.obs, _ = env.reset()
        marks, last = {f: n for f, n in ((0.25, "ppo_025"), (0.5, "ppo_050"), (0.75, "ppo_075")) if not have(n)}, [time.time()]

        def cb2(p, row):
            for f in [f for f in marks if row["minutes"] / a.ppo_minutes >= f]:
                save(p, marks.pop(f))
            if row["iteration"] <= 3 or row["iteration"] % 10 == 0:
                say("ppo", {k: round(row[k], 4) for k in ("iteration", "steps", "minutes", "sps", "episodes", "success", "collision", "truncated", "reward_agent")},
                    "kl", round(row["agent_approx_kl"], 4))
            if time.time() - last[0] > every:
                save(p, "ppo_part"); write_csv("train_log.csv", p.log); last[0] = time.time()
        if done < a.ppo_minutes:
            ppo.train(minutes=a.ppo_minutes, minutes_done=done, callback=cb2)
        write_csv("train_log.csv", ppo.log)
        save(ppo, "ppo_100")

    # ---- 3. choose on the validation worlds
    act = ppo.policy(deterministic=True)
    names, val_env, res = [n for n in STAGES if have(n)], None, {}
    for n in names:
        r = read(f"val_{n}.json", None)
        if r is None:
            if val_env is None:
                val_env, _ = build(TASK, a.device, a.eval_envs, VAL_WORLD_SEED, auto_reset=False)
            ppo.load(path(n))
            r = evaluate(val_env, act, batches=1, max_steps=a.max_eval_steps)
            dump(r, f"val_{n}.json")
        res[n] = team_row(r)
        say("VAL", n, short(res[n]))
    best = max(names, key=lambda n: (res[n]["team_success_all"] + res[n]["success"] - res[n]["collision"]))
    ppo.load(path(best)); save(ppo, "best")
    say("chosen", best)
    del val_env

    # ---- 4. the fixed evaluation worlds, once
    out = read("eval_final.json", {})
    if out.get("chosen") != best:
        out = dict(chosen=best, world_seed=EVAL_WORLD_SEED, validation=res, summary={}, full={})
    ev, _ = build(TASK, a.device, a.eval_envs, EVAL_WORLD_SEED, auto_reset=False)
    comm = ev.task.c.comm_range
    for label, pol, rng in (("trained", act, comm), ("trained_no_comm", act, 0.0), ("team_pilot", P.team_pilot, comm)):
        if label not in out["summary"]:
            ev.task.c.comm_range = rng
            ev.reset(seed=EVAL_WORLD_SEED)                         # the same worlds and random stream for every row
            r = evaluate(ev, pol, batches=a.final_batches, max_steps=a.max_eval_steps)
            out["full"][label], out["summary"][label] = r, dict(team_row(r), episodes=r["episodes"], comm_range=rng)
            dump(out, "eval_final.json")
        say("FINAL", label, out["summary"][label]["episodes"], "episodes", short(out["summary"][label]))
    report(a, out, gpu)
    try:
        curves(a.out, read_csv("train_log.csv"))
    except Exception as e:                                         # a missing plot must not lose the results
        say("no curves:", repr(e))
    say("ALL DONE")
    return out


def short(m):
    return {k: round(v, 3) for k, v in m.items() if isinstance(v, float)}


def report(a, out, gpu):
    S = out["summary"]
    pc = lambda v: "–" if v is None else f"{100 * v:.1f}%".replace(".", ",")
    nu = lambda v, u="": "–" if v is None else f"{v:.2f}{u}".replace(".", ",")
    cols = [("trained", "Model (`best.pt`)"), ("trained_no_comm", "Model, tắt liên lạc"), ("team_pilot", "Script viết tay")]
    rows = [("Cả đội hạ cánh (`team_success_all`)", lambda m: pc(m["team_success_all"])),
            ("Từng UAV hạ cánh (trung bình)", lambda m: pc(m["success"])),
            ("UAV 0 / 1 / 2", lambda m: " / ".join(pc(v) for v in m["success_per_uav"])),
            ("Va chạm (mỗi UAV)", lambda m: pc(m["collision"])),
            ("– thân cây / tán cây / đồng đội", lambda m: " / ".join(pc(m[k]) for k in ("hit_trunk", "hit_crown", "hit_uav"))),
            ("Chạm đất lỗi", lambda m: pc(m["bad_touchdown"])),
            ("Hết giờ", lambda m: pc(m["timeout"])),
            ("Thời gian hạ cánh thành công", lambda m: nu(m["mean_time_success_s"], " s")),
            ("Thấy bãi lần đầu", lambda m: nu(m["time_to_first_detection_s"], " s")),
            ("Độ phủ cuối (`coverage_at_end`)", lambda m: pc(m["coverage_at_end"])),
            ("Vùng quét trùng (`overlap`)", lambda m: pc(m["overlap"])),
            ("Vận tốc chạm đất, trung bình / lớn nhất", lambda m: nu(m["mean_touch_vz_m_s"]) + " / " + nu(m["max_touch_vz_m_s"], " m/s")),
            ("Sai số tới tâm bãi", lambda m: nu(m["mean_touch_dist_m"], " m"))]
    n, M, N, H = S["trained"]["episodes"], S["trained"], S["trained_no_comm"], S["team_pilot"]
    p = (M["team_success_all"] * n + 2) / (n + 4)                                 # Agresti-Coull: no "± 0" at 0% or 100%
    se = 100 * (p * (1 - p) / (n + 4)) ** 0.5
    gain, lead = 100 * (M["team_success_all"] - N["team_success_all"]), 100 * (M["team_success_all"] - H["team_success_all"])
    dec = lambda v: f"{v:.1f}".replace(".", ",")
    verdict = "nằm trong sai số, chưa thể nói bên nào hơn" if abs(lead) <= se else "lớn hơn sai số chuẩn của một cột"
    L = ["# Mức 3: 3 UAV cùng tìm bãi đáp rồi cùng hạ cánh", "",
         f"Huấn luyện: DAgger {a.dagger_minutes:g} phút, PPO {a.ppo_minutes:g} phút, {a.envs} thế giới × 3 UAV, {gpu}, hạt giống {a.seed}. "
         f"Mốc được chọn trên thế giới kiểm định (`{VAL_WORLD_SEED}`): **{out['chosen']}**.", "",
         f"Đánh giá trên thế giới cố định `EVAL_WORLD_SEED = {EVAL_WORLD_SEED}`: {n} episode mỗi cột, cùng thế giới và hạt giống, chính sách tất định.", "",
         "| | " + " | ".join(t for _, t in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    L += [f"| {name} | " + " | ".join(f(S[k]) for k, _ in cols) + " |" for name, f in rows]
    L += ["", f"Sai số chuẩn của tỉ lệ cả đội: khoảng ±{dec(se)} điểm phần trăm mỗi cột.", "",
          "## Đọc kết quả thế nào", "",
          "- **Chính sách lai**, không phải học hoàn toàn từ đầu: bộ hoạch định viết tay đề xuất lệnh (quan sát `plan`), mạng ra lệnh cuối. Độ cao bay và điểm chạm trên bãi của mỗi UAV do số thứ tự của nó quyết định.",
          f"- **Một hạt giống huấn luyện** (seed {a.seed}): chưa biết kết quả dao động bao nhiêu giữa các lần huấn luyện.",
          "- Nhánh hạ cánh " + ("cũng được PPO chỉnh (`--no-freeze-land`)." if a.no_freeze_land else "được giữ nguyên (`freeze_landing`) trong lúc PPO tinh chỉnh, để giữ chạm đất êm."),
          "- Lúc tìm bãi, UAV bay **trên** tán cây (khoảng 25–30 m), nên không so trực tiếp được với bản mức 2 bay dưới tán.",
          f"- **Liên lạc:** tắt liên lạc (`comm_range = 0`: không gộp bản đồ, không nhận vị trí bãi, không thấy đồng đội qua `others`) thì tỉ lệ cả đội {'giảm' if gain >= 0 else 'tăng'} {dec(abs(gain))} điểm ({pc(M['team_success_all'])} → {pc(N['team_success_all'])}), vùng quét trùng {pc(M['overlap'])} → {pc(N['overlap'])}.",
          f"- **So với script viết tay:** model {'hơn' if lead > 0 else 'kém'} {dec(abs(lead))} điểm, tức {round(abs(lead) * n / 100)} đội trên {n} ({pc(M['team_success_all'])} so với {pc(H['team_success_all'])}), {verdict}.", "",
          "## Các mốc trên thế giới kiểm định", "", "| Mốc | Cả đội | Từng UAV | Va chạm | Hết giờ | Vận tốc chạm đất |", "|---|---|---|---|---|---|"]
    L += [f"| {k} | {pc(m['team_success_all'])} | {pc(m['success'])} | {pc(m['collision'])} | {pc(m['timeout'])} | {nu(m['mean_touch_vz_m_s'], ' m/s')} |" for k, m in out["validation"].items()]
    clips = read_gifs(a.out)
    if clips:
        L += ["", "## Tiến trình huấn luyện (GIF tua nhanh)", "",
              f"Cùng một episode (seed {clips['000']['seed']}) cho cả 4 mốc, tua nhanh khoảng {clips['000']['speed']:.0f}×. Mốc `0` là mạng sau DAgger, trước PPO.", "",
              *[x for i in range(0, len(clips), 2) for x in gif_rows(list(clips.items())[i:i + 2], nu)],
              "Ô màu: vùng đã quét, theo màu UAV quét. Đường trắng: hai UAV đang nghe được nhau. Đĩa vàng chữ H: bãi đáp. Khung nhỏ: phóng to bãi đáp. Cột bên phải: độ cao và trạng thái từng UAV.", "",
              "Đây là lượt đầu tiên mà cả 4 mốc đều hạ cánh đủ 3 UAV và đủ ngắn để xem, nên GIF chỉ minh họa cách bay, **không đại diện cho tỉ lệ thành công**. "
              "Các mốc chọn hướng quét khác nhau, nên thời gian của một lượt không cho biết mốc nào tốt hơn; muốn so sánh hãy xem bảng kiểm định ở trên."]
    if a.smoke:
        L.insert(1, "\n> Bản chạy thử (`--smoke`): các con số không có ý nghĩa.")
    with open(os.path.join(a.out, "report_team.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def gif_rows(pair, nu):
    """A two-column table: two stages side by side stay large enough to read."""
    return ["| " + " | ".join(f"Mốc `{int(t)}` ({c['checkpoint'][:-3]})" for t, c in pair) + " |", "|---" * len(pair) + "|",
            "| " + " | ".join(f"![mốc {int(t)}](gifs/stage_{t}.gif)" for t, _ in pair) + " |",
            "| " + " | ".join(f"thấy bãi {nu(c['first_detection_s'], ' s')}, xong {nu(c['episode_s'], ' s')}" for _, c in pair) + " |", ""]


def read_gifs(out):
    """{"000": facts, ...} of the stage GIFs `showcase_team.py --run` made, or {}."""
    f = os.path.join(out, "gifs", "gifs.json")
    if not os.path.exists(f):
        return {}
    return {k[len("stage_"):-len(".gif")]: v for k, v in json.load(open(f, encoding="utf-8")).items()}


def rebuild_report(out):
    """Write report_team.md again from the saved config.json and eval_final.json of a finished run (nothing is evaluated)."""
    c = json.load(open(os.path.join(out, "config.json"), encoding="utf-8"))
    report(argparse.Namespace(**dict(c, out=out)), json.load(open(os.path.join(out, "eval_final.json"), encoding="utf-8")), c["gpu"])


def curves(out, R, k=15):
    if not R:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [float(r["episodes"]) for r in R]
    roll = lambda c: [100 * sum(float(r[c]) * e for r, e in zip(R[max(0, i - k):i + 1], ep[max(0, i - k):i + 1])) / max(1.0, sum(ep[max(0, i - k):i + 1])) for i in range(len(R))]
    x = [float(r["minutes"]) for r in R]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for c, col, lab in (("success", "#2a7f62", "landed"), ("collision", "#c0392b", "collision"), ("truncated", "#8e8e8e", "timeout")):
        ax.plot(x, roll(c), color=col, lw=1.8, label=lab)
    ax.set(xlabel="PPO minutes", ylabel="% of UAVs (training, with exploration noise)", ylim=(0, 100))
    ax.grid(alpha=0.25); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "curves.png"), dpi=140); plt.close(fig)


if __name__ == "__main__":
    run(parse())
