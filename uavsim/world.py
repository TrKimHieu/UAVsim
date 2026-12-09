"""Terrain heightmap + forest (tree trunks as vertical cylinders), batched over envs.

One `World` holds `n_env` independent random worlds. Everything the 3D viewer
needs is in `World.save()`, so 2D training and 3D replay use identical geometry.
"""
import json

import numpy as np
import torch
from scipy.spatial import cKDTree

from . import terrain
from .config import Cfg


def bilinear(H: torch.Tensor, x: torch.Tensor, y: torch.Tensor, cfg: Cfg):
    """Sample node grid H (E, n+1, n+1) at world (x, y) of shape (E, ...).
    Returns height and its gradient (dh/dx, dh/dy), exact for the bilinear surface."""
    n = cfg.n_cells
    u = ((x + cfg.size / 2) / cfg.res).clamp(0, n - 1e-4)
    v = ((y + cfg.size / 2) / cfg.res).clamp(0, n - 1e-4)
    i, j = u.floor().long(), v.floor().long()      # i: x index, j: y index
    fu, fv = u - i, v - j
    e = torch.arange(H.shape[0], device=H.device).view(-1, *([1] * (x.dim() - 1))).expand_as(i)
    h00, h10 = H[e, j, i], H[e, j, i + 1]
    h01, h11 = H[e, j + 1, i], H[e, j + 1, i + 1]
    h = (1 - fv) * ((1 - fu) * h00 + fu * h10) + fv * ((1 - fu) * h01 + fu * h11)
    dx = ((1 - fv) * (h10 - h00) + fv * (h11 - h01)) / cfg.res
    dy = ((1 - fu) * (h01 - h00) + fu * (h11 - h10)) / cfg.res
    return h, dx, dy


class World:
    FAR = 1e6   # padding position for absent trees

    def __init__(self, cfg: Cfg):
        self.cfg = cfg
        gen = np.random.default_rng(cfg.seed)
        E = cfg.n_env
        maps = [terrain.build(cfg, gen) for _ in range(E)]
        H = np.stack([m["H"] for m in maps])
        self.maps = {k: np.stack([m[k] for m in maps]) for k in ("slope", "accum", "wet", "density")}
        self.species = json.load(open(cfg.species_file)) if cfg.species_file else None
        per_env = [self._forest(gen, m["density"]) for m in maps]
        T = max(1, *(len(p[0]) for p in per_env))
        xy = np.full((E, T, 2), self.FAR)
        r, h, cb, cr = (np.zeros((E, T)) for _ in range(4))
        sp, sc = np.full((E, T), -1), np.ones((E, T))
        for e, (p, rr, hh, bb, rc, ss, cc) in enumerate(per_env):
            n = len(p)
            xy[e, :n], r[e, :n], h[e, :n], cb[e, :n], cr[e, :n], sp[e, :n], sc[e, :n] = p, rr, hh, bb, rc, ss, cc
        d = cfg.device
        t = lambda a: torch.tensor(a, dtype=torch.float32, device=d)
        self.tree_species, self.tree_scale = torch.tensor(sp, device=d), t(sc)     # -1 = no species (procedural proxy only)
        self.H, self.tree_xy, self.tree_r, self.tree_h = t(H), t(xy), t(r), t(h)
        self.crown_cb, self.crown_r = t(cb), t(cr)         # crown base height above tree base, crown radius
        self.tree_z = bilinear(self.H, self.tree_xy[..., 0], self.tree_xy[..., 1], cfg)[0]   # ground under each trunk
        self.n_trees = torch.tensor([len(p[0]) for p in per_env], device=d)

    def _forest(self, gen, dens):
        """Inhomogeneous Poisson trees from a density map (trees/m^2) + hard-core spacing."""
        cfg = self.cfg
        dmax = dens.max()
        n_cand = gen.poisson(dmax * cfg.size ** 2)
        if n_cand == 0:
            return np.zeros((0, 2)), *(np.zeros(0) for _ in range(4)), np.zeros(0, int), np.zeros(0)
        p = (gen.random((n_cand, 2)) - 0.5) * cfg.size
        u = ((p + cfg.size / 2) / cfg.res).astype(int).clip(0, cfg.n_cells)
        keep = gen.random(n_cand) < dens[u[:, 1], u[:, 0]] / dmax     # thinning -> inhomogeneous Poisson
        p = p[keep]
        # hard-core thinning: drop a tree if a kept one is closer than min_tree_gap
        order = gen.permutation(len(p))
        tree, alive, kept = cKDTree(p), np.ones(len(p), bool), []
        for k in order:
            if alive[k]:
                kept.append(k)
                alive[[j for j in tree.query_ball_point(p[k], cfg.min_tree_gap) if j != k]] = False
        p = p[kept]
        if self.species:        # proxy = the measured hull of a real mesh, uniformly scaled: beauty tree and proxy agree by construction
            w = np.array(cfg.species_weights if cfg.species_weights else np.ones(len(self.species)), float)
            idx = gen.choice(len(self.species), size=len(p), p=w / w.sum())
            sc = gen.uniform(*cfg.species_scale, len(p))
            g = lambda k: np.array([s[k] for s in self.species])[idx] * sc
            return p, g("trunk_r"), g("height"), g("crown_base"), g("crown_r"), idx, sc
        r = gen.uniform(*cfg.trunk_r, len(p))
        h = gen.uniform(*cfg.tree_h, len(p))
        cb = h * gen.uniform(*cfg.crown_base_frac, len(p))
        cr = gen.uniform(*cfg.crown_r, len(p))
        return p, r, h, cb, cr, np.full(len(p), -1), np.ones(len(p))

    def subset(self, idx):
        """Shallow view on the envs `idx` (LongTensor): every per-env tensor is sliced, so queries cost only len(idx) envs."""
        import copy
        v = copy.copy(self)
        n = self.H.shape[0]
        for k, a in vars(self).items():
            if torch.is_tensor(a) and a.ndim and a.shape[0] == n:
                setattr(v, k, a[idx])
        return v

    # ---- queries (all batched over env; pos shape (E, D, ...))
    def ground(self, x, y):
        return bilinear(self.H, x, y, self.cfg)

    def clearance(self, x, y, z, margin: float | None = None):
        """3D clearance of world points (E, D) to the forest, brute force over trees.
        Returns (trunk_sdf, crown_q), both (E, D):
          trunk_sdf  signed distance (m) to the nearest trunk, a finite vertical cylinder from the ground to the tree top
          crown_q    min over trees of the normalised radius in the crown ellipsoid inflated by `margin`
                     (default uav_r); crown_q < 1 means the point is inside a crown.
        Cost O(E D T); for training use domains of ~200 m (T ~ 2000), not the 800 m mountain."""
        m = self.cfg.uav_r if margin is None else margin
        dxy = torch.hypot(x.unsqueeze(-1) - self.tree_xy[:, None, :, 0], y.unsqueeze(-1) - self.tree_xy[:, None, :, 1])
        top = self.tree_z[:, None] + self.tree_h[:, None]
        zc = 0.5 * (self.tree_z[:, None] + top)
        zz = z.unsqueeze(-1)
        q1, q2 = dxy - self.tree_r[:, None], (zz - zc).abs() - 0.5 * self.tree_h[:, None]      # cylinder SDF
        sdf = torch.minimum(torch.maximum(q1, q2), torch.zeros_like(q1)) + torch.hypot(q1.clamp(min=0), q2.clamp(min=0))
        zcr = self.tree_z[:, None] + 0.5 * (self.crown_cb[:, None] + self.tree_h[:, None])     # crown ellipsoid centre
        az = 0.5 * (self.tree_h[:, None] - self.crown_cb[:, None])
        q = torch.hypot(dxy / (self.crown_r[:, None] + m), (zz - zcr) / (az + m))
        return sdf.min(-1).values, q.min(-1).values

    def trunk_contact(self, x, y, z):
        """Nearest trunk (finite cylinder) to world points (E, D): signed distance and the unit outward normal (E, D, 3):
        radial on the side, vertical on the caps, a blend at the rim; inside, the nearer face. Brute force over the trees."""
        dxy = torch.hypot(x.unsqueeze(-1) - self.tree_xy[:, None, :, 0], y.unsqueeze(-1) - self.tree_xy[:, None, :, 1])
        zc = (self.tree_z + 0.5 * self.tree_h)[:, None]
        q1, q2 = dxy - self.tree_r[:, None], (z.unsqueeze(-1) - zc).abs() - 0.5 * self.tree_h[:, None]
        sdf = torch.minimum(torch.maximum(q1, q2), torch.zeros_like(q1)) + torch.hypot(q1.clamp(min=0), q2.clamp(min=0))
        i = sdf.argmin(-1, keepdim=True)
        g = lambda a: a.gather(-1, i)[..., 0]
        q1i, q2i, dxyi = g(q1), g(q2), g(dxy)
        px, py = x - g(self.tree_xy[:, None, :, 0].expand_as(dxy)), y - g(self.tree_xy[:, None, :, 1].expand_as(dxy))
        up = torch.sign(z - g(zc.expand_as(dxy)))
        a, b = q1i.clamp(min=0), q2i.clamp(min=0)
        inside = (q1i <= 0) & (q2i <= 0)
        nr = torch.where(inside, (q1i >= q2i).float(), a / (torch.hypot(a, b) + 1e-9))
        nv = torch.where(inside, (q1i < q2i).float(), b / (torch.hypot(a, b) + 1e-9))
        rad = dxyi.clamp(min=1e-6)
        return g(sdf), torch.stack([nr * px / rad, nr * py / rad, nv * torch.where(up == 0, torch.ones_like(up), up)], -1)

    def export_maps(self, out_dir: str, env: int = 0):
        """16-bit grayscale PNGs of env `env`: height, slope, wetness, tree density (for editing / splat material)."""
        import os
        os.makedirs(out_dir, exist_ok=True)
        terrain.save_png16(os.path.join(out_dir, "height16.png"), self.H[env].cpu().numpy())
        for k, hi in (("slope", np.pi / 2), ("wet", 1.0), ("density", float(self.maps["density"][env].max()) or 1.0)):
            terrain.save_png16(os.path.join(out_dir, f"{k}16.png"), self.maps[k][env], 0.0, hi)

    def save(self, path: str):
        np.savez_compressed(
            path, size=self.cfg.size, res=self.cfg.res, H=self.H.cpu().numpy(),
            **{f"map_{k}": v for k, v in self.maps.items()},
            tree_xy=self.tree_xy.cpu().numpy(), tree_r=self.tree_r.cpu().numpy(),
            tree_h=self.tree_h.cpu().numpy(), tree_z=self.tree_z.cpu().numpy(),
            crown_cb=self.crown_cb.cpu().numpy(), crown_r=self.crown_r.cpu().numpy(), n_trees=self.n_trees.cpu().numpy(),
            tree_species=self.tree_species.cpu().numpy(), tree_scale=self.tree_scale.cpu().numpy(),
            species_names=np.array([s["name"] for s in self.species] if self.species else [""]))
