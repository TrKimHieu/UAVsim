"""Write one Kaggle notebook per task into notebooks/ (+ kernel-metadata.json for `kaggle kernels push`).
    python experiments/make_notebooks.py [minutes_scale=1.0]
Each notebook: copy the source dataset, install the two Gym libraries, train with experiments/run.py, then show curves, tables, GIFs and the report.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.environ.get("NOTEBOOK_OUT", "notebooks")      # folder under the repo root
SCALE = float(sys.argv[1]) if len(sys.argv) > 1 and __name__ == "__main__" else 1.0
OWNER, DATASET = os.environ.get("KAGGLE_USERNAME", "your-kaggle-username"), "uavsim-src"   # --owner of make_sweep.py overrides it
TASKS = {
    "pointgoal": (1, "Task 1: single agent đi tới điểm đích bất kỳ (gần / trung bình / xa)", 45),
    "land": (2, "Task 2: single agent hạ cánh xuống bãi đáp ở gần trong tầm nhìn", 40),
    "find": (3, "Task 3: single agent khảo sát khu vực để tìm bãi đáp", 30),
    "pursuit": (4, "Task 4: multi-agent đuổi bắt (một đuổi, một chạy trốn)", 35),
    "team": (5, "Task 5: multi-agent cùng khảo sát để tìm bãi đáp (chia sẻ phát hiện)", 35),
}

ENVS = {"pointgoal": 512, "land": 256, "find": 256, "pursuit": 512, "team": 256}


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(True)}


def code(s):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s.splitlines(True)}


SETUP = '''import glob, os, shutil, subprocess, sys
import torch
print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
src = next(p for p in glob.glob("/kaggle/input/**/%(dataset)s", recursive=True) if os.path.isdir(p))
shutil.copytree(src, "/kaggle/working/proj", dirs_exist_ok=True)
os.chdir("/kaggle/working/proj")
if os.path.exists("uavsim.zip"):
    subprocess.run("unzip -q -o uavsim.zip", shell=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gymnasium", "pettingzoo", "matplotlib", "pillow", "scipy"], check=False)
print(sorted(os.listdir(".")))'''

RUN = '''import subprocess, sys
OUT = "/kaggle/working/exp/%(task)s"
cmd = [sys.executable, "experiments/run.py", "--task", "%(task)s", "--minutes", "%(minutes)s", "--device", "cuda" if torch.cuda.is_available() else "cpu",
       "--envs", "%(envs)s", "--seed", "%(seed)s", "--out", OUT, "--eval-envs", "64", "--eval-batches", "2"]
print(" ".join(cmd), flush=True)
subprocess.run(cmd, check=True)'''

SHOW = '''import json, os
from IPython.display import Image, Markdown, display
OUT = "/kaggle/working/exp/%(task)s"
cfg = json.load(open(f"{OUT}/config.json"))
print({k: cfg[k] for k in ("task", "envs", "n_uav", "minutes", "device", "gpu", "obs_dim", "action_dim")})
display(Image(f"{OUT}/curves.png"))'''

TABLE = '''res = json.load(open(f"{OUT}/eval.json"))
for k, v in res.items():
    ag = {a: {m: (round(x, 3) if isinstance(x, float) else x) for m, x in v[a].items()} for a in v if a.startswith("agent") and isinstance(v[a], dict)}
    extra = {m: (round(v[m], 2) if isinstance(v[m], float) else v[m]) for m in ("team_success_any", "team_success_all", "time_to_first_detection_s", "time_to_reach_s", "coverage_at_end")}
    print(k, "\\n   ", ag, "\\n   ", extra)'''

GIFS = '''from IPython.display import Image, display
for tag, label in (("000", "khởi tạo (chưa huấn luyện)"), ("025", "25%"), ("050", "50%"), ("100", "kết thúc")):
    print(label)
    display(Image(f"{OUT}/gifs/stage_{tag}.gif"))'''

REPORT = '''display(Markdown(open(f"{OUT}/report.md", encoding="utf-8").read().replace("](gifs/", f"]({OUT}/gifs/").replace("](curves.png", f"]({OUT}/curves.png")))'''


def main():
    os.makedirs(os.path.join(ROOT, OUT_DIR), exist_ok=True)
    for task, (n, title, minutes) in TASKS.items():
        m = {"task": task, "seed": 0, "envs": ENVS[task], "minutes": round(minutes * SCALE, 1), "dataset": DATASET}
        cells = [md(f"# {title}\n\nHuấn luyện PPO trên GPU với `uavsim` (env Gymnasium/PettingZoo theo lô), đánh giá với các đường cơ sở, dựng GIF các giai đoạn, và báo cáo tự động.\n"
                    f"Mã nguồn: `uavsim/` (mô phỏng, `mission.py`, `rl/ppo.py`) và `experiments/` (`missions.py`, `run.py`). Dataset nguồn: `{OWNER}/{DATASET}` (private).\n"),
                 md("## 1. Chuẩn bị"), code(SETUP % m),
                 md(f"## 2. Huấn luyện + đánh giá + dựng GIF (ngân sách {m['minutes']} phút huấn luyện)"), code(RUN % m),
                 md("## 3. Đường cong huấn luyện"), code(SHOW % m),
                 md("## 4. Kết quả đánh giá (thô)"), code(TABLE),
                 md("## 5. Các giai đoạn huấn luyện"), code(GIFS),
                 md("## 6. Báo cáo"), code(REPORT)]
        nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
              "nbformat": 4, "nbformat_minor": 5}
        d = os.path.join(ROOT, OUT_DIR, f"task{n}_{task}")
        os.makedirs(d, exist_ok=True)
        json.dump(nb, open(os.path.join(d, f"task{n}_{task}.ipynb"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        meta = {"id": f"{OWNER}/uavsim-task{n}-{task}", "title": f"uavsim task{n} {task}", "code_file": f"task{n}_{task}.ipynb", "language": "python",
                "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true", "enable_internet": "true",
                "dataset_sources": [f"{OWNER}/{DATASET}"], "competition_sources": [], "kernel_sources": []}
        json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
        print(d)


if __name__ == "__main__":
    main()
