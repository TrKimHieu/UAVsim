"""Bar chart of the communication ladder: trained policy vs hand-written baselines, mean +- 95% CI over training seeds.
    python experiments/plot_sweep.py reports/search_sweep"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aggregate import collect

root = sys.argv[1]
conds = [("team_none", "không liên lạc"), ("team", "trong tầm 60 m\n(giao thức cài cứng)"), ("team_learned", "tin nhắn học được\n(trong tầm 60 m)"), ("team_oracle", "hoàn hảo\n(mọi khoảng cách)")]
tabs = {c: collect(sorted(glob.glob(f"{root}/raw/{c}_s*/exp/{c}"))) for c, _ in conds}
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
for a, (key, title) in zip(ax, (("team_success_any", "≥1 UAV tới bãi đáp"), ("team_success_all", "cả đội tới bãi đáp"))):
    x = np.arange(len(conds)); w = 0.26
    for i, (lab, col) in enumerate((("đã huấn luyện", "tab:blue"), ("lawnmower (quét luống, viết tay)", "tab:green"), ("random_walk (lang thang mượt)", "tab:gray"))):
        m = [tabs[c][lab][key][0] * 100 for c, _ in conds]; h = [np.nan_to_num(tabs[c][lab][key][1]) * 100 for c, _ in conds]
        a.bar(x + (i - 1) * w, m, w, yerr=h, capsize=3, color=col, label=lab.split(" (")[0] + (" (n hạt giống)" if i == 0 else ""))
    a.set_xticks(x); a.set_xticklabels([t for _, t in conds], fontsize=8); a.set_ylim(0, 105); a.set_title(title); a.set_ylabel("%")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=8, loc="lower center", ncol=3)
fig.suptitle("Bậc giao tiếp (3 UAV, khu vực 200 m, 150 s). Cột lỗi: khoảng tin cậy 95% (t theo hạt giống; Wilson theo episode với quét luống)")
fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(f"{root}/ladder.png", dpi=110)
print("saved", f"{root}/ladder.png")
