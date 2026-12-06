"""Measure the sim's tree proxy (trunk cylinder + crown ellipsoid) from the beauty meshes -> assets/species.json.

    python isaac/fit_species.py jacaranda_tree fir_tree_01 tree_small_02

For every root node (variant) of every glTF the proxy is a CONSERVATIVE hull of the real mesh: a vertical cylinder from the
ground to the crown base plus an ellipsoid from the crown base to the top (the same two primitives the sim collides with).
  trunk_r      98th-percentile radius of the vertices between 0.3 and 0.8 m (above root flare, below most branches), +2% +1 cm
  crown_base   searched, not guessed: the base (>= 0.8 m) that MINIMISES the ellipsoid volume while at most 0.5% of all
               vertices fall outside (cylinder U ellipsoid). Flat umbrella crowns therefore get a high base, tall conifers a low one.
  crown_r      the ellipsoid's horizontal radius for that base, covering all but the allowed 0.5% of vertices
Reported: `contain` (share of ALL vertices inside the hull, checked directly) and `fill` (share of hull voxels, 0.5 m,
holding any vertex: low = the hull is much bigger than the foliage, which makes sim collisions pessimistic).
Mesh base is put at z = 0 and the trunk axis at x, y = 0, exactly like gltf_to_usd, so proxy and USD instance coincide.
Vertices are subsampled to 400k (seeded) for speed.
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gltf_to_usd import axis_xy, variant_points

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIN_FILL = 0.15      # a hull with less foliage than this is rejected: sim collisions would be absurdly pessimistic


def fit(P, miss=0.005, sub=400_000):
    """P: (N, 3) Z-up vertices. Returns the proxy dict (metres, mesh base at 0, axis at 0)."""
    P = P - np.array([*axis_xy(P), P[:, 2].min()], np.float32)
    H = float(P[:, 2].max())                            # from the full mesh: a subsample would clip the tip
    if len(P) > sub:
        P = P[np.random.default_rng(0).choice(len(P), sub, replace=False)]
    N = len(P)
    z, rr = P[:, 2], np.hypot(P[:, 0], P[:, 1])
    low = (z > 0.3) & (z < 0.8)                         # above root flare, below the first branches of most trees
    trunk_r = float(np.percentile(rr[low] if low.any() else rr[z < 0.5], 98)) * 1.02 + 0.01
    best = None
    for cb in np.arange(0.8, H - 1.0, 0.25):
        below = z < cb
        miss_below = int((rr[below] > trunk_r).sum())
        if miss_below > miss * N:
            continue
        zc, av = 0.5 * (cb + H), 0.5 * (H - cb)
        w = np.clip(1 - ((z[~below] - zc) / av) ** 2, 0.02, None)
        need = rr[~below] / np.sqrt(w)
        budget = (miss * N - miss_below) / max(len(need), 1)
        cr = float(np.percentile(need, 100 * (1 - budget)))
        vol = cr * cr * av
        if best is None or vol < best[0]:
            best = (vol, float(cb), cr)
    if best is None:                                    # branches stick out of any cylinder: fall back to the lowest base
        cb = 0.8; zc, av = 0.5 * (cb + H), 0.5 * (H - cb)
        best = (0, cb, float((rr[z >= cb] / np.sqrt(np.clip(1 - ((z[z >= cb] - zc) / av) ** 2, 0.02, None))).max()))
    _, cb, cr = best
    zc, av = 0.5 * (cb + H), 0.5 * (H - cb)
    in_crown = (z >= cb) & (rr <= cr * np.sqrt(np.clip(1 - ((z - zc) / av) ** 2, 0, None)))
    contain = float((in_crown | ((z < cb) & (rr <= trunk_r))).mean())
    g = 0.5                                             # fill: occupied 0.5 m voxels / voxels whose centre is inside the hull
    ax = np.arange(-cr + g / 2, cr, g)
    X, Y, Z = np.meshgrid(ax, ax, np.arange(cb + g / 2, H, g), indexing="ij")
    hull = (np.hypot(X, Y) / cr) ** 2 + ((Z - zc) / av) ** 2 <= 1
    occ = np.zeros(X.shape, bool)
    c = z >= cb
    i, j, k = (np.floor((a + o) / g).astype(int) for a, o in ((P[c, 0], cr), (P[c, 1], cr), (z[c], -cb)))
    ok = (i >= 0) & (i < X.shape[0]) & (j >= 0) & (j < X.shape[1]) & (k >= 0) & (k < X.shape[2])
    occ[i[ok], j[ok], k[ok]] = True
    return dict(height=H, trunk_r=trunk_r, crown_base=cb, crown_r=cr, contain=contain,
                fill=float((occ & hull).sum() / max(hull.sum(), 1)), vertices=int(N))


def main(assets):
    out = []
    for a in assets:
        f = glob.glob(os.path.join(ROOT, "assets", "raw", "polyhaven", a, "*.gltf"))[0]
        g = json.load(open(f)); d = os.path.dirname(f)
        bufs = [open(os.path.join(d, b["uri"]), "rb").read() for b in g["buffers"]]
        roots = g["scenes"][g.get("scene", 0)]["nodes"]
        for i, r in enumerate(roots):
            m = fit(variant_points(g, bufs, r))
            name = a if len(roots) == 1 else f"{a}__{i}"
            keep = m["fill"] >= MIN_FILL
            if keep:
                out.append(dict(name=name, source=os.path.relpath(f, ROOT).replace("\\", "/"), root=i, **m))
            print(f"{name:20s} H {m['height']:5.1f}  trunk_r {m['trunk_r']:.2f}  crown {m['crown_base']:5.1f}..{m['height']:5.1f} "
                  f"r {m['crown_r']:.2f}  contain {m['contain']:.3f}  fill {m['fill']:.2f}" + ("" if keep else "  REJECTED (hull >> foliage)"))
    p = os.path.join(ROOT, "assets", "species.json")
    json.dump(out, open(p, "w"), indent=1)
    print(p)


if __name__ == "__main__":
    main(sys.argv[1:])
