"""Observability / representability diagnostic: can the policy network, fed the task's observation, imitate the hand-written sweep?

    python experiments/bc_diag.py --task find --heading 1 --out outputs/bc/find_heading.json
    python experiments/bc_diag.py --task find --heading 0 --out outputs/bc/find_noheading.json

DAgger: round 0 follows the expert (policies.lawnmower); later rounds follow the learner mixed with the expert (probability beta per step),
the expert labels every visited step, and the learner is retrained on everything so far. `--heading 0` drops (cos yaw, sin yaw) from the
network's input. If the imitator reaches the expert's success with the heading and not without it, the heading is what the observation was
missing; if neither reaches it, the representation or the information about the plan (memory) is the bottleneck, not RL optimisation."""
import argparse
import json
import os
import sys

if hasattr(sys.stdout, "reconfigure"):                       # absent in Jupyter's stdout
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from missions import EVAL_WORLD_SEED, PROPRIO_SCALE, SPECS, build, evaluate
from uavsim import policies as P
from uavsim.rl import PPO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="find")
    ap.add_argument("--heading", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--steps", type=int, default=800, help="control steps collected per round")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    spec = SPECS[args.task]
    keys = [k for k in spec.keys if args.heading or k != "heading"]
    env, _ = build(args.task, args.device, args.envs, args.seed)
    ppo = PPO(env, spec.groups, keys, scale=PROPRIO_SCALE)
    net = ppo.nets["agent"]
    opt = torch.optim.Adam(net.pi.parameters(), lr=1e-3)
    X, Y, log = [], [], []
    P._LAWN.clear()
    obs, _ = env.reset(seed=args.seed)
    for rnd in range(args.rounds):
        beta = 1.0 if rnd == 0 else 0.5 ** rnd
        for _ in range(args.steps):
            x = ppo.enc(obs)
            expert = P.lawnmower(obs, env)
            with torch.no_grad():
                learner = net.pi(x).clamp(-1, 1)
            live = env.active[..., None]
            X.append(x[env.active].cpu()); Y.append(expert[env.active].cpu())
            a = torch.where(torch.rand(x.shape[0], x.shape[1], 1, device=x.device) < beta, expert, learner)
            obs, *_ = env.step(a)
        Xa, Ya = torch.cat(X).to(args.device), torch.cat(Y).to(args.device)
        for ep in range(args.epochs):
            perm = torch.randperm(len(Xa), device=args.device)
            for i in range(0, len(Xa), 2048):
                j = perm[i:i + 2048]
                loss = ((net.pi(Xa[j]) - Ya[j]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            mse = float(((net.pi(Xa) - Ya) ** 2).mean())
        log.append(dict(round=rnd, beta=beta, samples=len(Xa), mse=mse))
        print(f"round {rnd} beta {beta:.2f} samples {len(Xa)} mse {mse:.4f}", flush=True)
    ev, _ = build(args.task, args.device, args.envs, EVAL_WORLD_SEED, auto_reset=False)
    pol = ppo.policy(deterministic=True)
    P._LAWN.clear()
    imit = evaluate(ev, pol, batches=2)
    P._LAWN.clear()
    expert = evaluate(ev, P.lawnmower, batches=2)
    res = dict(task=args.task, heading=bool(args.heading), keys=keys, rounds=log, imitator=imit, expert=expert)
    f = lambda r: r["team_success_any"] if r["agents"] > 1 else r["agent0"]["success"]
    print(f"EXPERT success {f(expert):.3f} | IMITATOR ({'with' if args.heading else 'without'} heading) success {f(imit):.3f}", flush=True)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(res, open(args.out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
