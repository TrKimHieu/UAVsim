"""Terrain pipeline checks against closed-form / invariant results."""
from dataclasses import replace

import numpy as np
import pytest

from uavsim import Cfg, World, terrain

C = Cfg(n_env=1, size=100.0, res=1.0, relief=20.0, wavelength=60.0, seed=1)


def test_flow_accumulation_on_a_tilted_plane():
    n1 = 21
    H = np.tile(np.arange(n1)[::-1] * 1.0, (n1, 1))        # drops toward +x: slope 1
    _, _, A = terrain.flow(H, 1.0)
    # every cell drains straight along +x, so drainage area grows by one cell per column
    assert np.allclose(A, np.tile(np.arange(1, n1 + 1), (n1, 1)))


def test_thermal_conserves_volume_and_relaxes_to_talus():
    cfg = replace(C, thermal_iters=400)
    H = np.zeros((41, 41)); H[20, 20] = 30.0                # a spike far above the angle of repose
    out = terrain.thermal(H, cfg)
    assert out.sum() == pytest.approx(H.sum(), rel=1e-9)
    lim = np.tan(np.radians(cfg.talus_deg)) * cfg.res
    assert max(np.abs(np.diff(out, axis=0)).max(), np.abs(np.diff(out, axis=1)).max()) < 1.2 * lim


def test_stream_power_only_removes_material_and_deepens_valleys():
    gen = np.random.default_rng(0)
    H0 = C.relief * terrain.base_height(C, gen)
    H1 = terrain.stream_power(H0, replace(C, erosion=0.5))
    assert (H1 <= H0 + 1e-9).all() and (H0 - H1).max() > 0.05 * C.relief
    wet0, wet1 = terrain.derived(H0, C.res)[2], terrain.derived(H1, C.res)[2]
    rel = lambda H, w: (H[w > 0.8].mean() - H.min()) / np.ptp(H)       # valley floors sit low
    assert rel(H1, wet1) < rel(H0, wet0)


def test_density_rules_and_mean():
    cfg = replace(C, density_mean=0.05)
    m = terrain.build(cfg, np.random.default_rng(2))
    d, slope, wet = m["density"], m["slope"], m["wet"]
    assert d.mean() == pytest.approx(cfg.density_mean, rel=0.05)
    assert (d[slope > np.radians(cfg.tree_max_slope_deg)] == 0).all()           # no trees on cliffs
    assert d[wet > 0.7].mean() > d[wet < 0.3].mean()                            # valleys denser than ridges


def test_mountain_preset_is_rugged_but_forested():
    cfg = Cfg.mountain(n_env=1, size=400.0, res=2.0, seed=1)
    m = terrain.build(cfg, np.random.default_rng(1))
    s = np.degrees(m["slope"])
    assert 30 < np.percentile(s, 95) < 55 and (m["density"] == 0).mean() < 0.4       # steep, yet most ground has trees
    assert np.ptp(m["H"]) == pytest.approx(cfg.relief, rel=0.05)                       # relief honoured after erosion


def test_png16_roundtrip(tmp_path):
    H = terrain.build(C, np.random.default_rng(3))["H"]
    p = str(tmp_path / "h.png")
    terrain.save_png16(p, H)
    back = terrain.load_png16(p, C.n_cells, C.relief)
    assert np.abs(back - H).max() < np.ptp(H) / 65535          # one 16-bit quantisation step
    assert np.abs(terrain.load_png16(p.replace(".png", ".png"), 51, 7.0).shape[0] - 52) == 0   # resample path runs


def test_world_uses_png_heightmap(tmp_path):
    H = terrain.build(C, np.random.default_rng(4))["H"]
    p = str(tmp_path / "h.png"); terrain.save_png16(p, H)
    w = World(replace(C, terrain_png=p))
    assert np.abs(w.H[0].numpy() - H).max() < 1e-2
