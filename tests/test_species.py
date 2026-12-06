"""The sim's tree proxy must be the measured hull of the beauty mesh, and the USD must place that mesh on the proxy."""
import glob
import json
import os
import sys
from dataclasses import replace

import numpy as np
import pytest
import torch

pytest.importorskip("pxr", reason="pip install -e .[usd] to run the USD export tests")
from pxr import Gf, Usd, UsdGeom

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "isaac"))
import build_usd
import fit_species

from uavsim import Cfg, Sim, World
from uavsim.export import rollout, save


def synthetic_tree(r=0.4, trunk_h=20.0, crown=(8.0, 20.0), ah=4.0, seed=0):
    """Trunk cylinder surface + a filled crown ellipsoid; base at z = 0, axis offset to prove the fit re-centres."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, 2 * np.pi, 6000)
    trunk = np.c_[r * np.cos(a), r * np.sin(a), rng.uniform(0, trunk_h, 6000)]
    zc, av = 0.5 * sum(crown), 0.5 * (crown[1] - crown[0])
    p = rng.uniform(-1, 1, (40000, 3)); p = p[(p ** 2).sum(1) <= 1][:6000]
    cr = np.c_[ah * p[:, 0], ah * p[:, 1], zc + av * p[:, 2]]
    return (np.concatenate([trunk, cr]) + np.array([13.0, -7.0, 0.0])).astype(np.float32)


def test_fit_recovers_a_known_tree_and_is_conservative():
    m = fit_species.fit(synthetic_tree())
    assert m["height"] == pytest.approx(20.0, abs=0.05)
    assert 0.4 <= m["trunk_r"] <= 0.44                                   # never thinner than the trunk; +2% +1 cm of slack
    assert 7.8 <= m["crown_base"] <= 8.8
    assert 3.8 <= m["crown_r"] <= 4.4
    assert m["contain"] >= 0.99 and m["fill"] > 0.5                       # the hull holds the mesh, and is not far larger than it


SPECIES = [dict(name="oak", height=18.0, trunk_r=0.5, crown_base=7.0, crown_r=4.0),
           dict(name="fir", height=22.0, trunk_r=0.3, crown_base=3.0, crown_r=2.2)]


def species_cfg(tmp_path, **kw):
    p = tmp_path / "species.json"; p.write_text(json.dumps(SPECIES))
    return Cfg(n_env=1, n_uav=2, size=100.0, res=1.0, relief=10.0, seed=5, density_mean=0.03, species_file=str(p),
               species_scale=(0.8, 1.25), species_weights=(3.0, 1.0), **kw)


def test_world_trees_are_scaled_species_hulls(tmp_path):
    w = World(species_cfg(tmp_path)); n = int(w.n_trees[0])
    sp, s = w.tree_species[0, :n].numpy(), w.tree_scale[0, :n].numpy()
    assert set(sp) == {0, 1} and 0.8 <= s.min() and s.max() <= 1.25
    for k, name in (("height", "tree_h"), ("trunk_r", "tree_r"), ("crown_base", "crown_cb"), ("crown_r", "crown_r")):
        want = np.array([t[k] for t in SPECIES])[sp] * s
        np.testing.assert_allclose(getattr(w, name)[0, :n].numpy(), want, rtol=1e-5)
    assert abs((sp == 0).mean() - 0.75) < 0.08                            # weights 3:1
    sim = Sim(species_cfg(tmp_path)); st = sim.state()                    # spawns are still collision free with species hulls
    assert not st["hit_tree"].any()


def minimal_usd(path):
    s = Usd.Stage.CreateNew(str(path)); UsdGeom.Xform.Define(s, "/Asset"); s.SetDefaultPrim(s.GetPrimAtPath("/Asset"))
    UsdGeom.Cube.Define(s, "/Asset/c"); s.GetPrimAtPath("/Asset").SetCustomDataByKey("zmin", 0.0); s.GetRootLayer().Save()


def test_usd_beauty_trees_sit_on_the_proxy(tmp_path, monkeypatch):
    usd_dir = tmp_path / "usd"; usd_dir.mkdir()
    for t in SPECIES:
        minimal_usd(usd_dir / f"{t['name']}.usd")
    monkeypatch.setattr(build_usd, "USD_DIR", str(usd_dir))
    sim = Sim(species_cfg(tmp_path)); w = sim.world
    scene, traj, out = (str(tmp_path / n) for n in ("scene.npz", "traj.npz", "scene.usda"))
    w.save(scene); save(traj, rollout(sim, lambda s: torch.zeros(1, 2, 3), 0.5))
    build_usd.main(scene, traj, out)

    n = int(w.n_trees[0])
    s = Usd.Stage.Open(out)
    inst = UsdGeom.PointInstancer(s.GetPrimAtPath("/World/Trees"))
    pos, scl = np.array(inst.GetPositionsAttr().Get()), np.array(inst.GetScalesAttr().Get())
    np.testing.assert_allclose(pos[:, :2], w.tree_xy[0, :n].numpy(), atol=1e-3)
    np.testing.assert_allclose(pos[:, 2], w.tree_z[0, :n].numpy(), atol=1e-3)               # base on the ground, like the proxy
    np.testing.assert_allclose(scl, np.repeat(w.tree_scale[0, :n].numpy()[:, None], 3, 1), atol=1e-5)   # uniform: hull and mesh scale together
    assert list(inst.GetProtoIndicesAttr().Get()) == w.tree_species[0, :n].tolist()
    assert len(inst.GetPrototypesRel().GetTargets()) == 2
    assert UsdGeom.Imageable(s.GetPrimAtPath("/World/Forest")).GetPurposeAttr().Get() == "guide"   # proxies kept, not rendered


FITTED = os.path.join(ROOT, "assets", "species.json")


@pytest.mark.skipif(not glob.glob(os.path.join(ROOT, "assets", "usd_lod", "*.json")), reason="no LODs (blender/make_lod.py)")
def test_decimated_lods_still_sit_inside_the_hull():
    for f in glob.glob(os.path.join(ROOT, "assets", "usd_lod", "*.json")):
        i = json.load(open(f))
        assert i["tris_after"] <= max(i["tris_before"], 250_000), i["name"]
        assert i["contain_hull"] >= 0.98, i["name"]                                    # decimation did not push the mesh out of the proxy
        assert abs(i["contain_hull"] - i["contain_hull_original"]) < 0.01, i["name"]


@pytest.mark.skipif(not os.path.exists(FITTED), reason="assets/species.json not generated (isaac/fit_species.py)")
def test_species_json_is_current_and_conservative():
    """Re-measure every species from its glTF: the committed numbers must match (no stale file) and the hull must contain the mesh."""
    table = json.load(open(FITTED))
    for t in table:
        f = os.path.join(ROOT, t["source"])
        if not os.path.exists(f):
            pytest.skip(f"missing {f}")
        g = json.load(open(f)); d = os.path.dirname(f)
        bufs = [open(os.path.join(d, b["uri"]), "rb").read() for b in g["buffers"]]
        m = fit_species.fit(fit_species.variant_points(g, bufs, g["scenes"][g.get("scene", 0)]["nodes"][t["root"]]))
        for k in ("height", "trunk_r", "crown_base", "crown_r"):
            assert m[k] == pytest.approx(t[k], rel=1e-3, abs=1e-3), (t["name"], k)
        assert m["contain"] >= 0.98, t["name"]
        assert m["fill"] >= 0.15, t["name"]                                # hull not absurdly larger than the foliage
