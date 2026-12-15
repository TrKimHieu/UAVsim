"""Run multiple seeds sequentially via experiments/run.py and aggregate eval + stability metrics (mean +/- std).

Example:
    python experiments/run_seeds.py --seeds 0 1 2 --minutes 40 --envs 256 --device cuda --out-dir /content/exp/land_p2
"""
import argparse
import json
import os
import subprocess
import sys
import tarfile
import time

import numpy as np

METRICS = [
    ("success", "Thành công (%)", 100.0),
    ("collision", "Va chạm (%)", 100.0),
    ("timeout", "Hết giờ (%)", 100.0),
    ("mean_time_success_s", "Thời gian (s)", 1.0),
    ("mean_touch_dist_m", "Sai số tâm (m)", 1.0),
    ("mean_action_rate", "Action rate", 1.0),
    ("mean_att_rate_deg_s", "Att rate (°/s)", 1.0),
    ("mean_yaw_rate_deg_s", "Yaw rate (°/s)", 1.0),
    ("mean_tilt_deg", "Góc nghiêng (°)", 1.0),
]


def _agg(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    if not v:
        return None, None
    return float(np.mean(v)), float(np.std(v, ddof=0))


def _fmt_ms(mean, std, scale=1.0):
    if mean is None:
        return "–"
    return f"{mean * scale:.2f} ± {std * scale:.2f}"


def write_summary(out_dir, seeds, per_seed):
    agg = {}
    policies = list(next(iter(per_seed.values())).keys())
    for pol in policies:
        agg[pol] = {}
        for key, _, _ in METRICS:
            m, s = _agg([per_seed[sd][pol]["agent0"].get(key) for sd in seeds])
            agg[pol][key] = dict(mean=m, std=s)

    summary = dict(seeds=seeds, per_seed=per_seed, aggregate=agg)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    lines = [
        "# Tổng hợp đánh giá đa hạt giống (Multi-Seed Benchmark)",
        "",
        f"- Seeds: `{seeds}` (mỗi seed: 128 episode eval tất định trên thế giới mới `EVAL_WORLD_SEED=777000`).",
        f"- Tạo tự động lúc {time.strftime('%Y-%m-%d %H:%M')}.",
        "",
        "## 1. Trung bình ± độ lệch chuẩn qua các seed",
        "",
        "| Chính sách | " + " | ".join(label for _, label, _ in METRICS) + " |",
        "|---|" + "|".join("---" for _ in METRICS) + "|",
    ]
    for pol in policies:
        row = [_fmt_ms(agg[pol][k]["mean"], agg[pol][k]["std"], sc) for k, _, sc in METRICS]
        lines.append(f"| {pol} | " + " | ".join(row) + " |")

    lines += ["", "## 2. Chi tiết từng seed (`đã huấn luyện`)", ""]
    lines += ["| Seed | " + " | ".join(label for _, label, _ in METRICS) + " |",
              "|---|" + "|".join("---" for _ in METRICS) + "|"]
    for sd in seeds:
        a0 = per_seed[sd]["đã huấn luyện"]["agent0"]
        row = ["–" if a0.get(k) is None else f"{a0[k] * sc:.2f}" for k, _, sc in METRICS]
        lines.append(f"| seed {sd} | " + " | ".join(row) + " |")

    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="land")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--minutes", type=float, default=40.0)
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--eval-envs", type=int, default=64)
    ap.add_argument("--eval-batches", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", default="outputs/exp/land_p2")
    ap.add_argument("--tar-each", action="store_true", help="Archive each seed folder immediately after finishing")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    run_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run.py")
    per_seed = {}

    for sd in args.seeds:
        seed_out = os.path.join(args.out_dir, f"s{sd}")
        cmd = [
            sys.executable, "-u", run_py,
            "--task", args.task,
            "--minutes", str(args.minutes),
            "--envs", str(args.envs),
            "--eval-envs", str(args.eval_envs),
            "--eval-batches", str(args.eval_batches),
            "--device", args.device,
            "--seed", str(sd),
            "--out", seed_out,
        ]
        if args.iters is not None:
            cmd += ["--iters", str(args.iters)]
        print(f"\n========== START SEED {sd} -> {seed_out} ==========", flush=True)
        t0 = time.time()
        subprocess.run(cmd, check=True)
        print(f"========== DONE SEED {sd} in {(time.time() - t0) / 60:.1f} min ==========", flush=True)

        with open(os.path.join(seed_out, "eval.json"), encoding="utf-8") as f:
            per_seed[sd] = json.load(f)

        if args.tar_each:
            tar_path = os.path.join(args.out_dir, f"land_p2_s{sd}.tar.gz")
            with tarfile.open(tar_path, "w:gz") as tf:
                tf.add(seed_out, arcname=f"s{sd}")
            print(f"Archived {tar_path} ({os.path.getsize(tar_path)} bytes)", flush=True)

        # Refresh partial summary after every seed so progress is always preserved
        write_summary(args.out_dir, list(per_seed.keys()), per_seed)

    print(f"\nALL SEEDS COMPLETE -> {os.path.join(args.out_dir, 'summary.md')}", flush=True)


if __name__ == "__main__":
    main()
