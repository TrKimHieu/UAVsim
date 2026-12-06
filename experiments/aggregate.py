"""Combine several training seeds of the same task into mean +- 95% CI (Student t over seeds), per evaluated policy.

    python experiments/aggregate.py reports/find_seeds/seed*/ --out reports/find_seeds/summary.md

Each folder is one `experiments/run.py --seed S` output (it needs eval.json). The unit of replication is the TRAINING SEED, not the episode:
episodes of one run share one network, so pooling them would understate the uncertainty. All runs must use the same evaluation worlds
(EVAL_WORLD_SEED in missions.py), which they do by construction.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy import stats

if hasattr(sys.stdout, "reconfigure"):                       # absent in Jupyter's stdout
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

METRICS = (("success", "thành công"), ("collision", "va chạm"), ("timeout", "hết giờ"))
TEAM = (("team_success_any", "≥1 UAV tới"), ("team_success_all", "cả đội tới"))
TIMES = (("time_to_first_detection_s", "phát hiện đầu (s)"), ("time_to_reach_s", "tới bãi đáp (s)"), ("coverage_at_end", "độ phủ"),
         ("overlap", "trùng lặp"), ("link_rate_at_end", "cặp liên lạc được"))


def ci(x):
    """mean, half-width of the 95% CI (t distribution), n. With one seed the half-width is NaN: no estimate of the spread exists."""
    x = np.asarray([v for v in x if v is not None and not np.isnan(v)], float)
    if len(x) == 0:
        return float("nan"), float("nan"), 0
    if len(x) == 1:
        return float(x[0]), float("nan"), 1
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(h), len(x)


def wilson(p, n, z=1.96):
    """Half-width of the Wilson score interval of a rate p measured on n episodes."""
    if n == 0 or np.isnan(p):
        return float("nan")
    d = 1 + z * z / n
    return float(z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d)


def collect(dirs):
    runs = [json.load(open(os.path.join(d, "eval.json"), encoding="utf-8")) for d in dirs]
    labels = list(runs[0])
    table = {}
    for lab in labels:
        rows = [r[lab] for r in runs if lab in r]
        D = rows[0]["agents"]
        cell = {}
        for k, _ in METRICS:
            cell[k] = ci([np.mean([r[f"agent{d}"][k] for d in range(D)]) for r in rows])
        for k, _ in TEAM + TIMES:
            cell[k] = ci([r.get(k) for r in rows])
        cell["n_seeds"] = len(rows)
        cell["agents"] = D
        # A hand-written baseline does not depend on the training seed: identical across runs. A zero spread then means "no seed
        # to vary", not "no uncertainty", so give the interval that does exist, over the episodes (Wilson), for the rates.
        if len(rows) > 1 and all(len({round(r[f"agent{d}"]["success"], 9) for r in rows}) == 1 for d in range(D)):
            nep = rows[0]["episodes"]
            for k in ("success", "collision", "timeout", "team_success_any", "team_success_all"):
                m = cell[k][0]
                cell[k] = (m, wilson(m, nep * (D if k in ("success", "collision", "timeout") else 1)), cell[k][2])
            cell["deterministic"] = True
        table[lab] = cell
    return table


def fmt(c, pct=False):
    m, h, n = c
    if n == 0 or np.isnan(m):
        return "–"
    f = (lambda v: f"{100 * v:.1f}%") if pct else (lambda v: f"{v:.1f}")
    return f(m) + ("" if np.isnan(h) else f" ± {f(h)}") + f" (n={n})"


def to_markdown(table):
    L = ["Hàng có đánh dấu † là chính sách không phụ thuộc hạt giống huấn luyện: khoảng tin cậy là Wilson 95% theo số episode đánh giá, không phải theo hạt giống.", "",
         "| đối tượng | thành công | va chạm | hết giờ | ≥1 UAV tới | cả đội tới | phát hiện đầu (s) | tới bãi đáp (s) | độ phủ | trùng lặp |", "|---|---|---|---|---|---|---|---|---|---|"]
    for lab, c in table.items():
        team = c["agents"] > 1
        lab = lab + (" †" if c.get("deterministic") else "")
        L.append(f"| {lab} | {fmt(c['success'], True)} | {fmt(c['collision'], True)} | {fmt(c['timeout'], True)} | "
                 f"{fmt(c['team_success_any'], True) if team else '–'} | {fmt(c['team_success_all'], True) if team else '–'} | "
                 f"{fmt(c['time_to_first_detection_s'])} | {fmt(c['time_to_reach_s'])} | {fmt(c['coverage_at_end'], True)} | {fmt(c['overlap'], True) if team else '–'} |")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dirs = sorted(d for pat in args.dirs for d in glob.glob(pat) if os.path.exists(os.path.join(d, "eval.json")))
    if not dirs:
        sys.exit("no folder with eval.json found")
    md = f"{len(dirs)} lần chạy (hạt giống huấn luyện khác nhau, cùng thế giới đánh giá): trung bình ± nửa độ rộng khoảng tin cậy 95% (t, theo hạt giống).\n\n" + to_markdown(collect(dirs))
    print(md)
    if args.out:
        open(args.out, "w", encoding="utf-8").write(md + "\n")


if __name__ == "__main__":
    main()
