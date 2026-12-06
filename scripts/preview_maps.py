"""Contact sheet of outputs/scene.npz env 0: hillshade | slope | wetness | tree density (+ trees as dots)."""
import sys

import numpy as np
from PIL import Image

sc = np.load(sys.argv[1] if len(sys.argv) > 1 else "outputs/scene.npz")
e, res, size = 0, float(sc["res"]), float(sc["size"])
H = sc["H"][e]
gy, gx = np.gradient(H, res)
shade = np.clip(0.5 + 0.5 * (-gx * 0.7 + gy * 0.7) / np.sqrt(1 + gx ** 2 + gy ** 2), 0, 1)   # light from NW


def g(a, lo=None, hi=None):
    lo = a.min() if lo is None else lo; hi = a.max() if hi is None else hi
    return (np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8)[::-1]          # y up


hs = np.stack([g(shade)] * 3, -1)
n = int(sc["n_trees"][e]); xy = sc["tree_xy"][e, :n]
u = ((xy + size / 2) / res).astype(int).clip(0, H.shape[0] - 1)
hs_t = hs.copy()
for dx in (0, 1):
    for dy in (0, 1):
        hs_t[(H.shape[0] - 1 - u[:, 1] - dy).clip(0, H.shape[0] - 1), (u[:, 0] + dx).clip(0, H.shape[0] - 1)] = (20, 120, 20)
panels = [hs_t, np.stack([g(sc["map_slope"][e], 0, np.pi / 2)] * 3, -1),
          np.stack([g(sc["map_wet"][e], 0, 1)] * 3, -1), np.stack([g(sc["map_density"][e])] * 3, -1)]
Image.fromarray(np.concatenate(panels, 1)).save("outputs/maps/preview.png")
print("outputs/maps/preview.png")
