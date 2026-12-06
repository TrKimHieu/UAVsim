"""Same seed, several terrain presets -> outputs/maps/sweep.png (hillshade + trees) and slope stats.
    python scripts/sweep_terrain.py            # hills, 200 m
    python scripts/sweep_terrain.py mountain   # mountains, 800 m
"""
import os
import sys
from dataclasses import replace

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from uavsim import Cfg, World

MODE = sys.argv[1] if len(sys.argv) > 1 else "hills"
if MODE == "hills":
    BASE = Cfg(n_env=1, size=200.0, res=1.0, seed=7, density_mean=0.05)
    PRESETS = {
        "A rolling hills": dict(relief=25, ridge_mix=0.0, warp=0.15, wavelength=120),
        "B default": dict(),
        "C ridges 0.5": dict(relief=40, ridge_mix=0.5, wavelength=140),
        "D ridges 0.8": dict(relief=50, ridge_mix=0.8, wavelength=160),
        "E ridges 1.0": dict(relief=60, ridge_mix=1.0, wavelength=160),
        "F eroded ridges": dict(relief=50, ridge_mix=0.8, wavelength=160, erosion=0.8, erosion_iters=10),
    }
else:
    BASE = Cfg(n_env=1, size=800.0, res=2.0, seed=7, density_mean=0.05)
    M = dict(octaves=6, warp=0.1, wavelength=500, erosion=0.5, erosion_iters=12, erosion_pct=90)
    PRESETS = {
        "G low mountain 120": dict(M, relief=120, ridge_mix=0.8),
        "H mountain 250": dict(M, relief=250, ridge_mix=1.0),
        "I alpine 400": dict(M, relief=400, ridge_mix=1.0),
        "J mountain, no erosion": dict(M, relief=250, ridge_mix=1.0, erosion=0.0),
        "K mountain 250 mix .7": dict(M, relief=250, ridge_mix=0.7),
        "L foothills 80": dict(M, relief=80, ridge_mix=0.5),
    }


def shade(H, res, exag=1.5):
    gy, gx = np.gradient(H * exag, res)
    s = (-gx * 0.6 + gy * 0.6 + 1) / np.sqrt(1 + gx ** 2 + gy ** 2) / 1.6
    return np.clip(s, 0, 1)


tiles = []
print(f"{'preset':24s} slope p50 p95  | tree-free  trees")
for name, kw in PRESETS.items():
    cfg = replace(BASE, **kw)
    w = World(cfg)
    H = w.H[0].numpy(); s = np.degrees(w.maps["slope"][0]); n = int(w.n_trees[0])
    print(f"{name:24s} {np.percentile(s, 50):6.1f} {np.percentile(s, 95):4.1f} | {100 * (w.maps['density'][0] == 0).mean():7.1f}%  {n:5d}")
    g = (shade(H, cfg.res) * 255).astype(np.uint8)
    rgb = np.stack([g * 0.9, g, g * 0.8], -1).astype(np.uint8)
    wet = w.maps["wet"][0]
    rgb[..., 2] = np.clip(rgb[..., 2] + 90 * (wet > 0.9), 0, 255)           # blue = drainage channels
    xy = w.tree_xy[0, :n].numpy(); u = ((xy + cfg.size / 2) / cfg.res).astype(int).clip(0, H.shape[0] - 1)
    rgb[u[:, 1], u[:, 0]] = (10, 90, 10)
    img = Image.fromarray(rgb[::-1]).resize((400, 400), Image.NEAREST)
    d = ImageDraw.Draw(img); d.rectangle([0, 0, 400, 16], fill=(0, 0, 0)); d.text((4, 2), f"{name}  p95 {np.percentile(s, 95):.0f}deg", fill=(255, 255, 255))
    tiles.append(np.asarray(img))
os.makedirs("outputs/maps", exist_ok=True)
out = f"outputs/maps/sweep_{MODE}.png"
Image.fromarray(np.concatenate([np.concatenate(tiles[:3], 1), np.concatenate(tiles[3:], 1)], 0)).save(out)
print(out)
