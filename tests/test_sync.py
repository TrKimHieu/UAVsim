"""2D sim and 3D scene must describe the same forest: read the USD back and compare to the World arrays."""
import os
import sys
from dataclasses import replace

import numpy as np
import torch
import pytest

pytest.importorskip("pxr", reason="pip install -e .[usd] to run the USD export tests")
from pxr import UsdGeom, Usd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "isaac"))
import build_usd

from uavsim import Cfg, Sim
from uavsim.export import rollout, save


def test_usd_forest_matches_sim_geometry(tmp_path):
    cfg = Cfg(n_env=1, n_uav=2, size=100.0, res=1.0, relief=15.0, seed=11, density_mean=0.04)
    sim = Sim(cfg); w = sim.world
    scene, traj, out = (str(tmp_path / n) for n in ("scene.npz", "traj.npz", "scene.usda"))
    w.save(scene); save(traj, rollout(sim, lambda s: torch.zeros(1, 2, 3), 1.0))
    build_usd.main(scene, traj, out)

    n = int(w.n_trees[0])
    s = Usd.Stage.Open(out)                                                      # keep the stage alive while reading prims
    inst = UsdGeom.PointInstancer(s.GetPrimAtPath("/World/Forest"))
    pos, scl = np.array(inst.GetPositionsAttr().Get()), np.array(inst.GetScalesAttr().Get())
    xy, r, h = (getattr(w, k)[0, :n].numpy() for k in ("tree_xy", "tree_r", "tree_h"))
    tz, cb, cr = (getattr(w, k)[0, :n].numpy() for k in ("tree_z", "crown_cb", "crown_r"))
    assert len(pos) == 2 * n
    f = dict(atol=1e-3)
    np.testing.assert_allclose(pos[:n, :2], xy, **f); np.testing.assert_allclose(pos[n:, :2], xy, **f)
    np.testing.assert_allclose(pos[:n, 2], tz + h / 2, **f)                       # trunk cylinder centre
    np.testing.assert_allclose(scl[:n], np.stack([r, r, h], -1), **f)             # cylinder: radius 1, height 1 prototype
    np.testing.assert_allclose(pos[n:, 2], tz + (cb + h) / 2, **f)                # crown ellipsoid centre
    np.testing.assert_allclose(scl[n:], np.stack([cr, cr, (h - cb) / 2], -1), **f)
    # the trunk's ground really is the terrain the USD mesh describes
    P = np.array(UsdGeom.Mesh(s.GetPrimAtPath("/World/Terrain")).GetPointsAttr().Get())
    np.testing.assert_allclose(P[:, 2].reshape(cfg.n_cells + 1, -1), w.H[0].numpy(), atol=1e-3)
