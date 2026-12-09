"""Procedural terrain: ridged multifractal + domain warp -> erosion -> derived maps -> forest density.

Everything is a numpy array on the (n+1, n+1) node grid used by `World`:
  H        height (m)
  slope    atan(|grad H|) (rad)
  accum    upstream drainage area in cells (D8 flow accumulation)
  wet      log-scaled drainage in [0, 1] (valley floors ~1, ridges ~0)
  density  trees per m^2 (zero on cliffs and above the tree line)
Heightmaps round-trip through 16-bit grayscale PNG (`save_png16`, `load_png16`).
"""
import json

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import map_coordinates

from .config import Cfg

NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]   # (dj, di)


def fbm(n, size, wavelength, octaves, gen, persistence=0.5):
    """Fractal value noise on an (n+1, n+1) grid, normalised to [0, 1].
    persistence 0.5 with lacunarity 2 gives every octave the same slope (rough); <0.5 smooths."""
    out = np.zeros((n + 1, n + 1)); amp = 1.0
    for o in range(octaves):
        lat = int(np.ceil(size / (wavelength / 2 ** o))) + 3
        z = torch.from_numpy(gen.standard_normal((1, 1, lat, lat))).float()
        out += amp * F.interpolate(z, size=(n + 1, n + 1), mode="bicubic", align_corners=True)[0, 0].numpy()
        amp *= persistence
    out -= out.min()
    return out / max(out.max(), 1e-9)


def perlin(n, cells, gen):
    """2D gradient (Perlin) noise on an (n+1, n+1) grid covering `cells` lattice cells, ~[-1, 1].
    Gradient noise has no blobby extrema at lattice points, unlike interpolated value noise."""
    m = int(np.ceil(cells)) + 1
    ang = gen.uniform(0, 2 * np.pi, (m + 1, m + 1))
    gx, gy = np.cos(ang), np.sin(ang)
    t = np.linspace(0, cells, n + 1)
    i = np.minimum(t.astype(int), m - 1); f = t - i
    u = f * f * f * (f * (f * 6 - 15) + 10)                    # quintic fade
    J, I = np.meshgrid(i, i, indexing="ij"); FY, FX = np.meshgrid(f, f, indexing="ij"); UY, UX = np.meshgrid(u, u, indexing="ij")

    def dot(dj, di):
        return gx[J + dj, I + di] * (FX - di) + gy[J + dj, I + di] * (FY - dj)
    top = dot(0, 0) * (1 - UX) + dot(0, 1) * UX
    bot = dot(1, 0) * (1 - UX) + dot(1, 1) * UX
    return np.clip((top * (1 - UY) + bot * UY) * 1.4, -1, 1)


def octave_fields(n, size, wavelength, octaves, gen):
    """One zero-mean Perlin field per octave (frequency doubling), ~[-1, 1]."""
    return [perlin(n, size / (wavelength / 2 ** o), gen) for o in range(octaves)]


def ridged_multifractal(fields, persistence, gain, offset, round_):
    """Musgrave's ridged multifractal. Per octave: signal = (offset - |noise|)^2, weighted by the previous
    octave's signal so detail only appears on ridges (valley floors stay smooth). `round_` rounds the |.| crease."""
    out, amp, weight = np.zeros_like(fields[0]), 1.0, 1.0
    for f in fields:
        s = (offset - np.sqrt(f * f + round_)) ** 2 * weight
        weight = np.clip(s * gain, 0, 1)
        out += s * amp
        amp *= persistence
    return out


def base_height(cfg: Cfg, gen) -> np.ndarray:
    """Blend of smooth fBm hills and a ridged multifractal (mountains), after a domain warp. In [0, 1]."""
    n = cfg.n_cells
    fields = octave_fields(n, cfg.size, cfg.wavelength, cfg.octaves, gen)
    if cfg.warp > 0:                                            # warp every octave by the same displacement
        wx, wy = (fbm(n, cfg.size, cfg.wavelength / 2, 3, gen) - 0.5 for _ in range(2))
        jj, ii = np.mgrid[0:n + 1, 0:n + 1].astype(float)
        amp = cfg.warp * cfg.wavelength / cfg.res               # in cells
        fields = [map_coordinates(f, [jj + amp * wy, ii + amp * wx], order=1, mode="reflect") for f in fields]
    smooth, a = np.zeros_like(fields[0]), 1.0
    for f in fields:
        smooth += a * f; a *= cfg.persistence
    ridge = ridged_multifractal(fields, cfg.ridge_persistence, cfg.ridge_gain, 1.0, cfg.ridge_round)
    nz = lambda x: (x - x.min()) / max(np.ptp(x), 1e-9)
    return nz(cfg.ridge_mix * nz(ridge) + (1 - cfg.ridge_mix) * nz(smooth))


def flow(H: np.ndarray, res: float):
    """D8 receivers and flow accumulation (cells). Pits drain nowhere (they act as sinks)."""
    n1 = H.shape[0]
    pad = np.pad(H, 1, constant_values=np.inf)      # border = wall, never a receiver
    best = np.full(H.shape, 0.0); rec = np.arange(n1 * n1).reshape(n1, n1)
    jj, ii = np.mgrid[0:n1, 0:n1]
    for dj, di in NB:
        nb = pad[1 + dj:1 + dj + n1, 1 + di:1 + di + n1]
        s = (H - nb) / (res * np.hypot(dj, di))
        better = s > best
        best = np.where(better, s, best)
        rec = np.where(better, (jj + dj).clip(0, n1 - 1) * n1 + (ii + di).clip(0, n1 - 1), rec)
    A = np.ones(n1 * n1); r = rec.ravel().tolist(); a = A.tolist()
    for k in np.argsort(-H.ravel(), kind="stable").tolist():     # high -> low: upstream first
        if r[k] != k:
            a[r[k]] += a[k]
    return rec, best, np.array(a).reshape(n1, n1)


def stream_power(H, cfg: Cfg):
    """Explicit stream-power incision dh = K A^m S, K self-normalised so the total cut is
    cfg.erosion * relief spread over cfg.erosion_iters passes. Never cuts below the receiver."""
    for _ in range(cfg.erosion_iters):
        rec, slope, A = flow(H, cfg.res)
        raw = np.sqrt(A * cfg.res ** 2) * slope
        k = cfg.erosion * cfg.relief / cfg.erosion_iters / max(np.percentile(raw, cfg.erosion_pct), 1e-9)
        cut = np.minimum(k * raw, 0.5 * slope * cfg.res)       # bounded by half the drop to the receiver
        H = H - cut
    return H


def thermal(H, cfg: Cfg):
    """Talus relaxation. Each pass moves excess slope material downhill; volume is conserved exactly."""
    lim = np.tan(np.radians(cfg.talus_deg)) * cfg.res
    H = H.copy()
    for _ in range(cfg.thermal_iters):
        for ax in (0, 1):
            d = np.diff(H, axis=ax)
            t = 0.25 * np.sign(d) * np.clip(np.abs(d) - lim, 0, None)
            lo, hi = (slice(None, -1), slice(1, None))
            if ax == 0:
                H[hi, :] -= t; H[lo, :] += t
            else:
                H[:, hi] -= t; H[:, lo] += t
    return H


def derived(H, res):
    gy, gx = np.gradient(H, res)
    slope = np.arctan(np.hypot(gx, gy))
    _, _, A = flow(H, res)
    wet = np.log1p(A) / np.log1p(A.max())
    return slope, A, wet


def tree_density(cfg: Cfg, H, slope, wet, gen) -> np.ndarray:
    """Suitability = flat * wet * below tree line, times patchy noise; mean pinned to cfg.density_mean."""
    h = (H - H.min()) / max(np.ptp(H), 1e-9)
    suit = np.exp(-(slope / 0.5) ** 2) * (1 + cfg.wet_bonus * wet)
    suit *= np.where(slope < np.radians(cfg.tree_max_slope_deg), 1.0, 0.0)
    suit *= np.clip((1 - h) / max(1 - cfg.tree_line, 1e-6), 0, 1) if cfg.relief > 0 else 1.0
    z = fbm(cfg.n_cells, cfg.size, cfg.density_wavelength, 3, gen)
    z = (z - z.mean()) / max(z.std(), 1e-9)
    d = suit * np.exp(cfg.density_contrast * z / 2)
    d *= cfg.density_mean / max(d.mean(), 1e-12)
    d = np.minimum(d, 3 * cfg.density_mean)                    # no unphysical thickets
    return d * (cfg.density_mean / max(d.mean(), 1e-12))


def build(cfg: Cfg, gen) -> dict:
    if cfg.terrain_png:
        H = load_png16(cfg.terrain_png, cfg.n_cells, cfg.relief)
    else:
        H = cfg.relief * base_height(cfg, gen)
        if cfg.relief > 0:
            H = thermal(stream_power(H, cfg), cfg)
    slope, A, wet = derived(H, cfg.res) if cfg.relief > 0 else (np.zeros_like(H), np.ones_like(H), np.zeros_like(H))
    return dict(H=H, slope=slope, accum=A, wet=wet, density=tree_density(cfg, H, slope, wet, gen))


# ---- 16-bit grayscale PNG
def save_png16(path, arr, lo=None, hi=None):
    lo = np.min(arr) if lo is None else lo; hi = np.max(arr) if hi is None else hi
    u = np.round((np.clip(arr, lo, hi) - lo) / max(hi - lo, 1e-12) * 65535).astype(np.uint16)
    Image.fromarray(u).save(path)
    json.dump({"lo": float(lo), "hi": float(hi)}, open(path + ".json", "w"))


def load_png16(path, n_cells, relief):
    """Grayscale heightmap -> (n+1, n+1) metres. With the `.json` sidecar written by save_png16 the original
    metres are restored exactly; otherwise (any hand-made PNG) it is rescaled to peak-to-peak = relief."""
    im = np.asarray(Image.open(path)).astype(np.float64)
    if im.ndim == 3:
        im = im[..., 0]
    t = torch.from_numpy(im / (65535.0 if im.max() > 255 else 255.0))[None, None].float()
    if t.shape[-1] != n_cells + 1:
        t = F.interpolate(t, size=(n_cells + 1, n_cells + 1), mode="bicubic", align_corners=True)
    t = t[0, 0].numpy().astype(np.float64)
    try:
        side = json.load(open(path + ".json"))
        return side["lo"] + t * (side["hi"] - side["lo"])
    except FileNotFoundError:
        return relief * (t - t.min()) / max(np.ptp(t), 1e-9)
