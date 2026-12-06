"""One Kaggle notebook per (task, training seed): the multi-seed sweep behind docs/SPEC.md section 7.
    python experiments/make_sweep.py --owner <your-kaggle-username> --tasks find,team --seeds 0,1,2 [--minutes 40] [--out notebooks_sweep]
Writes <out>/<task>_s<seed>/ with the notebook and kernel-metadata.json (id <owner>/uavsim-sweep-<task>-s<seed>); push with `kaggle kernels push -p`.
Every notebook trains with experiments/run.py --seed S and the fixed evaluation worlds, so the seeds are comparable and aggregate.py can combine them."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_notebooks as mn
from missions import SPECS

ROOT = mn.ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", default=mn.OWNER)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--minutes", type=float, default=40.0)
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--out", default="notebooks_sweep")
    ap.add_argument("--tag", default="", help="inserted in the kernel id (uavsim-sweep-<tag>-<task>-s<seed>) so a rerun does not overwrite an earlier sweep")
    args = ap.parse_args()
    for task in args.tasks.split(","):
        for seed in (int(x) for x in args.seeds.split(",")):
            name = f"{task}_s{seed}"
            m = {"task": task, "seed": seed, "envs": args.envs, "minutes": args.minutes, "dataset": mn.DATASET}
            title = f"Quét nhiều hạt giống: {SPECS[task].title} (hạt giống {seed})"
            cells = [mn.md(f"# {title}\n\n`experiments/run.py --task {task} --seed {seed}`, thế giới đánh giá cố định (xem `docs/SPEC.md`). Dataset: `{args.owner}/{mn.DATASET}`.\n"),
                     mn.md("## 1. Chuẩn bị"), mn.code(mn.SETUP % m), mn.md(f"## 2. Huấn luyện + đánh giá ({args.minutes} phút huấn luyện)"), mn.code(mn.RUN % m),
                     mn.md("## 3. Đường cong và kết quả"), mn.code(mn.SHOW % m), mn.code(mn.TABLE),
                     mn.md("## 4. Báo cáo"), mn.code(mn.REPORT)]
            nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
                  "nbformat": 4, "nbformat_minor": 5}
            d = os.path.join(ROOT, args.out, name)
            os.makedirs(d, exist_ok=True)
            json.dump(nb, open(os.path.join(d, f"{name}.ipynb"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            slug = f"uavsim-sweep-{args.tag + '-' if args.tag else ''}{task.replace('_', '-')}-s{seed}"
            meta = {"id": f"{args.owner}/{slug}", "title": slug.replace("-", " "), "code_file": f"{name}.ipynb", "language": "python", "kernel_type": "notebook",
                    "is_private": "true", "enable_gpu": "true", "enable_internet": "true", "dataset_sources": [f"{args.owner}/{mn.DATASET}"],
                    "competition_sources": [], "kernel_sources": []}
            json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
            print(d)


if __name__ == "__main__":
    main()
