"""Render successful episodes of trained policies (checkpoint -> GIF): the map with the landing pad painted on the ground, the true
field of view of both cameras, and two on-board windows. An episode is picked by running seeds until the policy succeeds (the first
pass renders nothing; the same seed is then replayed with rendering, which is deterministic and never changes the flight).

    python experiments/showcase.py --task land --ckpt reports/task2_land/checkpoints/stage_100.pt --out reports/showcase --n 2
"""
import argparse
import os
import sys

if hasattr(sys.stdout, "reconfigure"):                       # absent in Jupyter's stdout
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from missions import PROPRIO_SCALE, SPECS, build
from uavsim import viz
from uavsim.rl import PPO
from uavsim.task import PointGoalCfg, PointGoalTask

BINS = {"near": (10.0, 30.0), "mid": (40.0, 80.0), "far": (90.0, 140.0)}


def _build(task, seed, device, bins):
    kw = {}
    if task == "pointgoal":
        kw["task_obj"] = PointGoalTask(PointGoalCfg(goal_dist=BINS[bins]))
    return build(task, device, 1, seed, auto_reset=False, **kw)


def episode(task, ppo, seed, device, bins=None, render=False, px=480, max_s=70.0):
    env, spec = _build(task, seed, device, bins)
    pol = ppo.policy(deterministic=True)
    obs, _ = env.reset(seed=seed)
    frames = []
    if render:
        env.trail = []
        frames.append(env.render(px=px))
    for k in range(int(min(env.episode_s, max_s) / env.dt)):
        obs, *_, info = env.step(pol(obs, env))
        if render and k % 2 == 1:
            frames.append(env.render(px=px))
        if bool(info["env_done"][0]):
            break
    succ = env.task.success()
    ok = bool(succ[0].any()) if succ is not None else False
    if render:
        frames.extend([env.render(px=px)] * 8)
    return ok, env.sim.t, frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(SPECS))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="reports/showcase")
    ap.add_argument("--n", type=int, default=1, help="successful episodes per variant")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--px", type=int, default=480)
    ap.add_argument("--max-tries", type=int, default=40)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    env0, spec = build(args.task, args.device, 1, 0)                 # PPO only needs an env with the right spaces (auto_reset=True)
    ppo = PPO(env0, spec.groups, spec.keys, scale=PROPRIO_SCALE)
    ppo.load(args.ckpt)
    for bins in (list(BINS) if args.task == "pointgoal" else [None]):
        got, seed = 0, 1000
        while got < args.n and seed < 1000 + args.max_tries:
            seed += 1
            ok, t, _ = episode(args.task, ppo, seed, args.device, bins)
            if not ok:
                print(f"  seed {seed}: no success", flush=True)
                continue
            ok2, t2, frames = episode(args.task, ppo, seed, args.device, bins, render=True, px=args.px)
            if not ok2:
                print(f"  seed {seed}: replay differed, skipped", flush=True)
                continue
            name = f"{args.task}{'_' + bins if bins else ''}_{got + 1}"
            gif = os.path.join(args.out, name + ".gif")
            viz.save_gif(frames, gif, fps=10)
            Image.fromarray(frames[-1]).save(gif.replace(".gif", ".png"))
            print(f"{name}: seed {seed}, success at {t2:.1f} s, {len(frames)} frames -> {gif}", flush=True)
            got += 1
        if got < args.n:
            print(f"WARNING {args.task} {bins}: only {got}/{args.n} successful episodes in {args.max_tries} tries", flush=True)


if __name__ == "__main__":
    main()
