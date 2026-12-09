"""Batched ray casting against the sim's terrain, trunks and crowns (the same geometry the collision code and the USD use).

  terrain  heightmap ray-march (step = grid res) + 8 bisections; a step coarser than a terrain feature can tunnel
  trunk    finite vertical cylinder: exact quadratic for the side, plane test for the top cap
  crown    ellipsoid of leaves = a *participating medium*, not a wall: the first scatter along the chord is sampled from
           an exponential, so P(return) = 1 - exp(-k L) and the mean return depth matches Beer-Lambert exactly.

Cost O(rays x K nearest trees); rays are processed in chunks sized to keep the (E, D, rays, K) tensors under ~4M elements.
"""
import math

import torch

INF = 1e9


def _terrain(world, o, d, max_range, step):
    ox, oy, oz = (o[..., i].unsqueeze(-1) for i in range(3))
    dx, dy, dz = d.unbind(-1)

    def below(t):
        return (oz + t * dz) < world.ground(ox + t * dx, oy + t * dy)[0]

    t0 = torch.zeros_like(dx)
    found = below(t0)                                    # origin already under the ground: hit at 0
    lo, hi, prev = t0.clone(), torch.where(found, t0, torch.full_like(dx, INF)), t0
    for j in range(1, int(math.ceil(max_range / step)) + 1):
        t = torch.full_like(dx, min(j * step, max_range))
        b = below(t) & ~found
        lo, hi, found, prev = torch.where(b, prev, lo), torch.where(b, t, hi), found | b, t
        if bool(found.all()):
            break
    a, b = lo, hi.clamp(max=max_range)
    for _ in range(8):                                   # invariant: below(a) is False, below(b) is True
        m = 0.5 * (a + b)
        u = below(m)
        b, a = torch.where(u & found, m, b), torch.where(~u & found, m, a)
    return torch.where(found, b, torch.full_like(b, INF))


def _near(world, o, reach, K):
    """Per (env, drone) the K trees nearest to the origin (distance to the crown edge), as dict of (E, D, 1, K) tensors.
    Exact whenever fewer than K trees lie within `reach`; beyond that the farthest ones are dropped (shortcut: raise K)."""
    E, D = o.shape[:2]
    names = ("x", "y", "r", "z", "h", "cb", "cr")
    arrs = (world.tree_xy[..., 0], world.tree_xy[..., 1], world.tree_r, world.tree_z, world.tree_h, world.crown_cb, world.crown_r)
    arrs = [a[:, None].expand(E, D, -1) for a in arrs]
    T = arrs[0].shape[-1]
    if T > K:
        dist = torch.hypot(arrs[0] - o[..., 0:1], arrs[1] - o[..., 1:2]) - arrs[6]
        idx = dist.topk(K, largest=False).indices
        arrs = [a.gather(2, idx) for a in arrs]
    return {n: a.unsqueeze(2) for n, a in zip(names, arrs)}


def _trunks(o, d, max_range, nb):
    ox, oy, oz = (o[..., i][..., None, None] for i in range(3))              # (E, D, 1, 1)
    dx, dy, dz = (d[..., i].unsqueeze(-1) for i in range(3))                  # (E, D, R, 1)
    tx, ty, r, tz, h = nb["x"], nb["y"], nb["r"], nb["z"], nb["h"]            # (E, D, 1, K)
    px, py = ox - tx, oy - ty
    a = dx * dx + dy * dy
    b = px * dx + py * dy
    disc = b * b - a * (px * px + py * py - r * r)
    t = (-b - disc.clamp(min=0).sqrt()) / a.clamp(min=1e-9)
    zt = oz + t * dz
    side = (disc > 0) & (a > 1e-9) & (t > 0) & (t < max_range) & (zt >= tz) & (zt <= tz + h)
    tc = (tz + h - oz) / torch.where(dz.abs() > 1e-9, dz, torch.full_like(dz, 1e-9))     # top cap
    cap = (dz < 0) & (oz > tz + h) & (tc > 0) & (tc < max_range) & ((px + tc * dx) ** 2 + (py + tc * dy) ** 2 <= r * r)
    t = torch.minimum(torch.where(side, t, torch.full_like(t, INF)), torch.where(cap, tc, torch.full_like(tc, INF)))
    m = t.min(-1)
    return m.values, m.indices


def _crowns(o, d, max_range, k, gen, nb):
    ox, oy, oz = (o[..., i][..., None, None] for i in range(3))
    dx, dy, dz = (d[..., i].unsqueeze(-1) for i in range(3))
    tx, ty, tz, h, cb, cr = nb["x"], nb["y"], nb["z"], nb["h"], nb["cb"], nb["cr"]
    ah, av = cr.clamp(min=1e-3), (0.5 * (h - cb)).clamp(min=1e-3)
    px, py, pz = (ox - tx) / ah, (oy - ty) / ah, (oz - (tz + 0.5 * (cb + h))) / av   # unit-sphere space
    qx, qy, qz = dx / ah, dy / ah, dz / av
    A = qx * qx + qy * qy + qz * qz
    B = px * qx + py * qy + pz * qz
    disc = B * B - A * (px * px + py * py + pz * pz - 1)
    sq = disc.clamp(min=0).sqrt()
    t1, t2 = ((-B - sq) / A).clamp(min=0), ((-B + sq) / A).clamp(max=max_range)
    L = torch.where((disc > 0) & (h > 0), (t2 - t1).clamp(min=0), torch.zeros_like(t1))   # chord length in metres
    s = -torch.log1p(-torch.rand(L.shape, device=L.device, generator=gen)) / k          # first-scatter depth ~ Exp(k)
    t = torch.where(s < L, t1 + s, torch.full_like(L, INF))
    m = t.min(-1)
    return m.values, m.indices, torch.exp(-k * L.sum(-1))


def _normals(world, nb, p, kind, i_trunk, i_crown):
    """Outward surface normal at hit points p (E, D, R, 3) for the chosen kind. Zero where there is no hit."""
    g = lambda name, i: nb[name].squeeze(2).gather(2, i)
    _, hx, hy = world.ground(p[..., 0], p[..., 1])
    n_ter = torch.stack([-hx, -hy, torch.ones_like(hx)], -1)
    tx, ty, tz, th, r = (g(n, i_trunk) for n in ("x", "y", "z", "h", "r"))
    cap = p[..., 2] >= tz + th - 1e-3
    zero = torch.zeros_like(tx)
    n_trk = torch.where(cap[..., None], torch.stack([zero, zero, torch.ones_like(tx)], -1),
                        torch.stack([p[..., 0] - tx, p[..., 1] - ty, zero], -1))
    cx, cy, cz, ch, cb, cr = (g(n, i_crown) for n in ("x", "y", "z", "h", "cb", "cr"))
    ah, av = cr.clamp(min=1e-3), (0.5 * (ch - cb)).clamp(min=1e-3)
    n_cro = torch.stack([(p[..., 0] - cx) / ah ** 2, (p[..., 1] - cy) / ah ** 2, (p[..., 2] - (cz + 0.5 * (cb + ch))) / av ** 2], -1)
    n = torch.where((kind == 1)[..., None], n_ter, torch.where((kind == 2)[..., None], n_trk,
                                                                torch.where((kind == 3)[..., None], n_cro, torch.zeros_like(n_ter))))
    return n / n.norm(dim=-1, keepdim=True).clamp(min=1e-9)


def raycast(world, o, d, max_range, k=None, gen=None, step=None, K=256):
    """o (E, D, 3), unit directions d (E, D, R, 3) in the world frame. Only the K trees nearest each drone are tested.
    Returns dict (all (E, D, R) unless noted):
      rng      first return (max_range if none)        kind  0 none, 1 terrain, 2 trunk, 3 crown
      nrm      (E, D, R, 3) outward normal at the first return
      t_terrain / t_trunk / t_crown   range to each class separately (INF if none), for sensors that see through foliage
      trans    crown transmittance exp(-k * total chord)"""
    k = world.cfg.crown_extinction if k is None else k
    step = world.cfg.res if step is None else step
    E, D, R, _ = d.shape
    nb = _near(world, o, max_range, K)
    cs = max(8, int(4e6 // max(E * D * nb["x"].shape[-1], 1)))
    out = {n: [] for n in ("rng", "kind", "nrm", "trans", "t_terrain", "t_trunk", "t_crown")}
    for s in range(0, R, cs):
        dc = d[:, :, s:s + cs]
        tt = _terrain(world, o, dc, max_range, step)
        tk, ik = _trunks(o, dc, max_range, nb)
        tc, ic, trans = _crowns(o, dc, max_range, k, gen, nb)
        t, idx = torch.stack([tt, tk, tc], -1).min(-1)
        hit = t <= max_range
        kind = torch.where(hit, idx + 1, 0)
        p = o[:, :, None, :] + torch.where(hit, t, torch.zeros_like(t))[..., None] * dc
        for n, v in (("rng", torch.where(hit, t, torch.full_like(t, max_range))), ("kind", kind),
                     ("nrm", _normals(world, nb, p, kind, ik, ic)), ("trans", trans),
                     ("t_terrain", tt), ("t_trunk", tk), ("t_crown", tc)):
            out[n].append(v)
    return {n: torch.cat(v, 2) for n, v in out.items()}
