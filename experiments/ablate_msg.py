"""Message-cut ablation for `team_learned` policies: does the learned channel carry information the team uses?

    python experiments/ablate_msg.py reports/.../seed0/stage_100.pt reports/.../seed1/stage_100.pt --out reports/comm_ablation.md

Each checkpoint is evaluated on the fixed evaluation worlds under three conditions: normal; zero (nothing arrives); shuffle (the messages
of another env arrive: same statistics, no information about this env). A real drop under zero/shuffle is the evidence that the policy
reads the channel; no drop means the channel is decoration. The unit of replication is the training seed (one checkpoint each)."""
import argparse
import os
import sys

if hasattr(sys.stdout, "reconfigure"):                       # absent in Jupyter's stdout
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aggregate import ci
from missions import EVAL_WORLD_SEED, PROPRIO_SCALE, SPECS, build, evaluate
from uavsim.rl import PPO

COND = (("normal", None), ("tin nhắn = 0", "zero"), ("tin nhắn của env khác (xáo trộn)", "shuffle"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="+")
    ap.add_argument("--task", default="team_learned")
    ap.add_argument("--out", default=None)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--batches", type=int, default=2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    env0, spec = build(args.task, args.device, 1, 0)
    ppo = PPO(env0, spec.groups, spec.keys, scale=PROPRIO_SCALE)
    env, _ = build(args.task, args.device, args.envs, EVAL_WORLD_SEED, auto_reset=False)
    res = {c: {"any": [], "all": [], "agent": []} for c, _ in COND}
    for path in args.ckpt:
        ppo.load(path)
        pol = ppo.policy(deterministic=True)
        for name, mode in COND:
            env.task.ablate_msg = mode
            r = evaluate(env, pol, batches=args.batches)
            res[name]["any"].append(r["team_success_any"]); res[name]["all"].append(r["team_success_all"])
            res[name]["agent"].append(float(np.mean([r[f"agent{d}"]["success"] for d in range(r["agents"])])))
            print(f"{os.path.basename(os.path.dirname(os.path.dirname(path)))} | {name}: per-agent {res[name]['agent'][-1]:.3f} any {r['team_success_any']:.3f} all {r['team_success_all']:.3f}", flush=True)
    f = lambda c: (f"{100 * c[0]:.1f}% ± {100 * c[1]:.1f}%" if not np.isnan(c[1]) else f"{100 * c[0]:.1f}%") + f" (n={c[2]})"
    L = [f"Cắt tin nhắn của {args.task}, {len(args.ckpt)} hạt giống huấn luyện, thế giới đánh giá cố định; trung bình ± khoảng tin cậy 95% theo hạt giống.", "",
         "| điều kiện | thành công mỗi UAV | ≥1 UAV tới | cả đội tới |", "|---|---|---|---|"]
    for name, _ in COND:
        L.append(f"| {name} | {f(ci(res[name]['agent']))} | {f(ci(res[name]['any']))} | {f(ci(res[name]['all']))} |")
    md = "\n".join(L)
    print(md)
    if args.out:
        open(args.out, "w", encoding="utf-8").write(md + "\n")


if __name__ == "__main__":
    main()
