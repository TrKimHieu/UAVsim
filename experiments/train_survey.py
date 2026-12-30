"""Overnight training of `survey_land`: imitation (DAgger, teacher = policies.survey_pilot) -> PPO fine-tuning -> choose -> final evaluation.

    python experiments/train_survey.py --out outputs/survey_nospyaw/run --dagger-minutes 60 --ppo-minutes 240

Checkpoints are compared on validation worlds (seed 888); EVAL_WORLD_SEED is used once, for the chosen one. A checkpoint that turns faster
than `--max-yaw` deg/s on average is only chosen if all of them do: a spinning UAV would not fly on real hardware or in Isaac Sim. A finished
stage is skipped on restart, so running the same command again continues. Nothing in models/ or reports/ is touched.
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

VAL_WORLD_SEED = 888


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/exp/survey_mem_s0")
    ap.add_argument("--dagger-minutes", type=float, default=60)
    ap.add_argument("--ppo-minutes", type=float, default=240)
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--eval-envs", type=int, default=64)
    ap.add_argument("--val-batches", type=int, default=1)
    ap.add_argument("--final-batches", type=int, default=4)
    ap.add_argument("--max-yaw", type=float, default=15.0, help="deg/s, mean yaw rate allowed for the chosen checkpoint")
    ap.add_argument("--max-eval-steps", type=int, default=None, help="cut evaluation episodes short (smoke tests only)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    ck = os.path.join(a.out, "checkpoints")
    os.makedirs(ck, exist_ok=True)
    path = lambda n: os.path.join(ck, n + ".pt")
    log_f = open(os.path.join(a.out, "progress.log"), "a", encoding="utf-8")

    def say(*x):
        line = time.strftime("%H:%M:%S ") + " ".join(str(v) for v in x)
        print(line, flush=True); log_f.write(line + "\n"); log_f.flush()

    def write(name, rows):
        if rows:
            with open(os.path.join(a.out, name), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[-1]), extrasaction="ignore", restval=""); w.writeheader(); w.writerows(rows)

    if os.name == "nt":                                            # keep Windows awake while this process runs (no system setting is changed)
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    torch.manual_seed(a.seed)
    gpu = torch.cuda.get_device_name(0) if a.device.startswith("cuda") else "cpu"
    say("start", vars(a), gpu, "torch", torch.__version__)
    env, spec = build("survey_land", a.device, a.envs, a.seed)
    env.task.c.curr_mix = 0.0
    ppo = PPO(env, spec.groups, spec.keys, scale=PROPRIO_SCALE, **spec.ppo_hp)
    say("env ready, obs_dim", ppo.enc.dim)
    json.dump(dict(vars(a), gpu=gpu, obs_keys=spec.keys, obs_dim=ppo.enc.dim, hp={k: str(v) for k, v in ppo.hp.items()}),
              open(os.path.join(a.out, "config.json"), "w"), indent=1)
    if not os.path.exists(path("stage_000")):
        ppo.save(path("stage_000"))                                # the untrained network: the 0% stage of the report
    val = [None]

    def score(name, batches=a.val_batches):
        f = os.path.join(a.out, f"val_{name}.json")
        if os.path.exists(f):
            return json.load(open(f))
        if val[0] is None:
            val[0], _ = build("survey_land", a.device, a.eval_envs, VAL_WORLD_SEED, auto_reset=False)
        ppo.load(path(name))
        r = evaluate(val[0], ppo.policy(deterministic=True), batches=batches, max_steps=a.max_eval_steps)
        json.dump(r, open(f, "w"), indent=1)
        say("VAL", name, {k: round(v, 3) for k, v in r["agent0"].items() if v is not None})
        return r

    # ---- 1. imitation
    if not os.path.exists(path("dagger")):
        rows, last = [], [time.time()]

        def cb(p, row):
            rows.append(row)
            if row["iteration"] <= 3 or row["iteration"] % 5 == 0:
                say("dagger", {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
            if time.time() - last[0] > 600:
                p.save(path("dagger_part")); write("dagger_log.csv", rows); last[0] = time.time()
        ppo.dagger(P.survey_pilot, minutes=a.dagger_minutes, callback=cb)
        write("dagger_log.csv", rows)
        ppo.iteration = ppo.steps = 0
        ppo.save(path("dagger"))
    score("dagger")

    # ---- 2. PPO from the imitated policy: small steps, low noise, the critic first
    if a.ppo_minutes > 0 and not os.path.exists(path("ppo_100")):
        ppo.load(path("dagger"))
        ppo.iteration = ppo.steps = 0
        with torch.no_grad():
            for m in ppo.nets.values():
                m.log_std_s.fill_(-2.0); m.log_std_l.fill_(-2.0)
        ppo.hp.update(lr=1e-4, lr_final=0.1, clip=0.12, target_kl=0.01, max_log_std=-1.9, end_max_log_std=-2.6, std_anneal_start=0.3,
                      critic_warmup=12, progress_start=0.65, caps_t=0.05, caps_s=0.03)
        for o in ppo.opts.values():
            o.state.clear()
        ppo.obs, _ = env.reset()
        marks = {0.25: "ppo_025", 0.5: "ppo_050", 0.75: "ppo_075"}

        def cb2(p, row):
            for f in [f for f in marks if row["minutes"] / a.ppo_minutes >= f]:
                p.save(path(marks.pop(f)))
            if row["iteration"] <= 3 or row["iteration"] % 10 == 0:
                say("ppo", {k: round(row[k], 4) for k in ("iteration", "steps", "minutes", "sps", "episodes", "success", "collision", "truncated", "reward_agent")},
                    "kl", round(row["agent_approx_kl"], 4))
            if row["iteration"] % 25 == 0:
                write("train_log.csv", p.log)
        ppo.train(minutes=a.ppo_minutes, callback=cb2)
        write("train_log.csv", ppo.log)
        ppo.save(path("ppo_100"))

    # ---- 3. choose on the validation worlds, then report once on the fixed evaluation worlds
    names = [n for n in ("dagger", "ppo_025", "ppo_050", "ppo_075", "ppo_100") if os.path.exists(path(n))]
    res = {n: score(n)["agent0"] for n in names}
    best = max(names, key=lambda n: (res[n]["mean_yaw_rate_deg_s"] <= a.max_yaw, res[n]["success"] - res[n]["collision"]))
    say("chosen", best)
    ppo.load(path(best)); ppo.save(path("best"))
    val[0] = None
    ev, _ = build("survey_land", a.device, a.eval_envs, EVAL_WORLD_SEED, auto_reset=False)
    out = dict(chosen=best)
    for label, pol in (("trained", ppo.policy(deterministic=True)), ("survey_pilot", P.survey_pilot)):
        out[label] = evaluate(ev, pol, batches=a.final_batches, max_steps=a.max_eval_steps)
        json.dump(out, open(os.path.join(a.out, "eval_final.json"), "w"), indent=1)
        say("FINAL", label, out[label]["episodes"], "episodes", {k: round(v, 3) for k, v in out[label]["agent0"].items() if v is not None})
    say("ALL DONE")


if __name__ == "__main__":
    main()
