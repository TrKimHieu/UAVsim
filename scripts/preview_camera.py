"""What the synthetic sensors see: RGB | thermal | segmentation for each UAV, plus a radar plan view.
    python scripts/preview_camera.py [seed] [mountain]   -> outputs/maps/camera.png
"""
import math
import os
import sys
from dataclasses import replace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from uavsim import Cfg, Sim
from uavsim.sensors import Sensors, SensorCfg

args = [a for a in sys.argv[1:] if a != "mountain"]
cfg = (Cfg.mountain if "mountain" in sys.argv else Cfg)(n_env=1, n_uav=3, seed=int(args[0]) if args else 2)
sim = Sim(cfg)
sim.pos[..., 2] += 4.0                                                # lift above the understory for a nicer view
sc = replace(SensorCfg(), cam_size=(120, 160), cam_pitch=10.0)
s = Sensors(sim, sc, names=("camera", "radar", "rangefinder"))
for _ in range(25):                                                   # fly forward a little
    sim.step(torch.tensor([[[0.4, 0.0, 0.0]] * cfg.n_uav]).float()); out = s.update()
s._camera(0, 15.0); s._radar(0, 20.0); out = s.out

seg_rgb = np.array([[135, 190, 235], [120, 95, 60], [90, 60, 35], [30, 120, 40]], np.uint8)
fig, ax = plt.subplots(cfg.n_uav, 4, figsize=(16, 3.4 * cfg.n_uav))
for u in range(cfg.n_uav):
    ax[u, 0].imshow(out["rgb"][0, u].numpy()); ax[u, 0].set_title(f"UAV_{u} RGB (synthetic)")
    ax[u, 1].imshow(out["thermal"][0, u].numpy(), cmap="inferno"); ax[u, 1].set_title("thermal (K)")
    ax[u, 2].imshow(seg_rgb[out["seg"][0, u].numpy()]); ax[u, 2].set_title("segmentation")
    r, v, k = (out[n][0, u].numpy() for n in ("radar_range", "radar_vel", "radar_kind"))
    az = np.linspace(*sc.radar_az[:2], sc.radar_az[2]); az = np.tile(az, sc.radar_el[2])
    ok = ~np.isnan(r)
    ax[u, 3].scatter(r[ok] * np.sin(np.radians(az[ok])), r[ok] * np.cos(np.radians(az[ok])), c=k[ok], cmap="viridis", s=14, vmin=1, vmax=3)
    ax[u, 3].plot(0, 0, "r^"); ax[u, 3].set_xlim(-30, 30); ax[u, 3].set_ylim(0, 30); ax[u, 3].set_aspect("equal")
    ax[u, 3].set_title(f"radar plan ({ok.sum()} dets; 1 ground, 2 trunk, 3 crown)")
    for a in ax[u, :3]:
        a.axis("off")
os.makedirs("outputs/maps", exist_ok=True)
plt.tight_layout(); plt.savefig("outputs/maps/camera.png", dpi=70)
print("outputs/maps/camera.png")
