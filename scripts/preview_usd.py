"""Quick look at a scene.usda WITHOUT a USD renderer: reads the stage with pxr and draws it with matplotlib.
Shows terrain mesh, forest + decor instance positions, UAV tracks. It checks geometry/placement only, not materials.
    python scripts/preview_usd.py [outputs/scene.usda] [outputs/maps/usd_view.png]
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource
from pxr import Usd, UsdGeom

src = sys.argv[1] if len(sys.argv) > 1 else "outputs/scene.usda"
out = sys.argv[2] if len(sys.argv) > 2 else "outputs/maps/usd_view.png"
s = Usd.Stage.Open(src)
P = np.array(UsdGeom.Mesh(s.GetPrimAtPath("/World/Terrain")).GetPointsAttr().Get())
n1 = int(round(np.sqrt(len(P)))); X, Y, Z = (P[:, k].reshape(n1, n1) for k in range(3))
st = max(1, n1 // 160)
shade = LightSource(315, 40).shade(Z, plt.cm.terrain, vert_exag=1.5, blend_mode="soft")
inst = {p: np.array(UsdGeom.PointInstancer(s.GetPrimAtPath(p)).GetPositionsAttr().Get()) for p in ("/World/Forest", "/World/Decor")}
trees = inst["/World/Forest"][: len(inst["/World/Forest"]) // 2]       # first half = trunks, second = crowns
tracks = []
for d in range(4):
    a = s.GetPrimAtPath(f"/World/UAV_{d}").GetAttribute("xformOp:translate")
    tracks.append(np.array([a.Get(t) for t in a.GetTimeSamples()]))
allp = np.concatenate(tracks)
pad = 25.0                                                              # tracks are small next to the terrain: zoom panel
box = (allp[:, 0].min() - pad, allp[:, 0].max() + pad, allp[:, 1].min() - pad, allp[:, 1].max() + pad)
ext = (X.min(), X.max(), Y.min(), Y.max())
cols = plt.cm.tab10.colors

fig = plt.figure(figsize=(21, 7))
ax = fig.add_subplot(1, 3, 1, projection="3d", computed_zorder=False)   # honour zorder: surface 0, trees 5, tracks 10
ax.plot_surface(X[::st, ::st], Y[::st, ::st], Z[::st, ::st], facecolors=shade[::st, ::st], linewidth=0, antialiased=False, shade=False, zorder=0)
q = trees[np.random.default_rng(0).permutation(len(trees))[:6000]]
ax.scatter(q[:, 0], q[:, 1], q[:, 2] + 6, c="darkgreen", s=2, depthshade=False, zorder=5)
for d, tr in enumerate(tracks):
    ax.plot(tr[:, 0], tr[:, 1], tr[:, 2] + 30, lw=3, color=cols[d], zorder=10)   # lifted 30 m
    ax.scatter(*tr[0, :2], tr[0, 2] + 30, s=120, color=cols[d], edgecolors="k", depthshade=False, zorder=11)   # tracks are ~40 m on an 800 m map: mark them
ax.view_init(38, -60); ax.set_box_aspect((1, 1, 0.25)); ax.set_axis_off()

for k, (title, lim) in enumerate((("top view (full)", ext), ("top view (zoom on tracks)", box))):
    a2 = fig.add_subplot(1, 3, k + 2)
    a2.imshow(shade, extent=ext, origin="lower")
    for p, col, sz in (("/World/Decor", "olive", 0.2), ("/World/Forest", "darkgreen", 3)):
        pts = trees if p == "/World/Forest" else inst[p]
        a2.scatter(pts[:, 0], pts[:, 1], c=col, s=sz if k == 0 else sz * 4, linewidths=0)
    for d, tr in enumerate(tracks):
        a2.plot(tr[:, 0], tr[:, 1], lw=2, color=cols[d], label=f"UAV_{d}")
        a2.scatter(*tr[0, :2], marker="o", s=40, color=cols[d], edgecolors="k", zorder=5)
    a2.set_xlim(lim[0], lim[1]); a2.set_ylim(lim[2], lim[3]); a2.set_title(title); a2.set_aspect("equal")
a2.legend(loc="upper right")
plt.tight_layout(); plt.savefig(out, dpi=80)
print(out, f"terrain {n1}x{n1}, z {Z.min():.0f}..{Z.max():.0f} m; tracks span {np.ptp(allp[:, 0]):.0f} x {np.ptp(allp[:, 1]):.0f} m")
