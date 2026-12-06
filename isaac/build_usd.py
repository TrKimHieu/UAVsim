"""scene.npz + traj.npz  ->  scene.usda (open in Isaac Sim / usdview). Needs only `pxr`.

    python isaac/build_usd.py outputs/scene.npz outputs/traj.npz outputs/scene.usda

Z-up, metres. World frame is identical to the 2D sim (x, y, z=height above datum).
"""
import glob
import os
import sys

import numpy as np
from scipy.spatial import cKDTree
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
from scipy.spatial.transform import Rotation


def material(stage, path, rgb):
    m = UsdShade.Material.Define(stage, path)
    s = UsdShade.Shader.Define(stage, path + "/S")
    s.CreateIdAttr("UsdPreviewSurface")
    s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
    return m


def terrain(stage, H, size, res, mat, splat=None):
    """Heightmap mesh. `splat` (n1*n1, 3) is stored as the vertex primvar `splat` = (slope/90 deg, wetness, tree density / max):
    the renderer blends ground materials with it, so the look follows the same maps that placed the trees."""
    n1 = H.shape[0]
    ax = -size / 2 + res * np.arange(n1)
    X, Y = np.meshgrid(ax, ax)
    pts = np.stack([X, Y, H], -1).reshape(-1, 3)
    idx = np.arange(n1 * n1).reshape(n1, n1)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    quads = np.stack([a, b, c, d], -1).reshape(-1)
    mesh = UsdGeom.Mesh.Define(stage, "/World/Terrain")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(quads) // 4, 4, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(quads.astype(np.int32)))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    if splat is not None:
        pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("splat", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex)
        pv.Set(Vt.Vec3fArray.FromNumpy(splat.astype(np.float32)))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)


def ground_z(H, size, res, x, y):
    u = np.clip((x + size / 2) / res, 0, H.shape[0] - 1.001)
    v = np.clip((y + size / 2) / res, 0, H.shape[0] - 1.001)
    i, j = u.astype(int), v.astype(int)
    fu, fv = u - i, v - j
    return ((1 - fv) * ((1 - fu) * H[j, i] + fu * H[j, i + 1]) + fv * ((1 - fu) * H[j + 1, i] + fu * H[j + 1, i + 1]))


def forest(stage, xy, r, h, tz, cb, cr, mat_trunk, mat_crown):
    """Trunk = cylinder [tz, tz+h] radius r; crown = ellipsoid from tz+cb to tz+h, radius cr: exactly the sim's geometry."""
    inst = UsdGeom.PointInstancer.Define(stage, "/World/Forest")
    for name, mat, geom in (("Trunk", mat_trunk, UsdGeom.Cylinder), ("Crown", mat_crown, UsdGeom.Sphere)):
        g = geom.Define(stage, f"/World/Forest/{name}")
        g.GetPrim().GetAttribute("radius").Set(1.0)
        if name == "Trunk":
            g.GetPrim().GetAttribute("height").Set(1.0)
        UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat)
        inst.GetPrototypesRel().AddTarget(g.GetPath())
    n = len(xy)
    pos = np.concatenate([np.stack([xy[:, 0], xy[:, 1], tz + h / 2], -1),                  # trunks
                          np.stack([xy[:, 0], xy[:, 1], tz + (cb + h) / 2], -1)])          # crowns
    scale = np.concatenate([np.stack([r, r, h], -1), np.stack([cr, cr, (h - cb) / 2], -1)])
    inst.CreateProtoIndicesAttr(Vt.IntArray.FromNumpy(np.r_[np.zeros(n), np.ones(n)].astype(np.int32)))
    inst.CreatePositionsAttr(Vt.Vec3fArray.FromNumpy(pos.astype(np.float32)))
    inst.CreateScalesAttr(Vt.Vec3fArray.FromNumpy(scale.astype(np.float32)))


def beauty(stage, out_p, sc, e, n, seed=0):
    """Real-mesh trees (assets/usd/<species>.usd, base axis at its origin) at the proxy's x, y, ground z and uniform scale.
    The proxy PointInstancer /World/Forest is then marked purpose=guide: still in the file for debugging, not rendered."""
    if "tree_species" not in sc.files or sc["species_names"][0] == "":
        return False
    names = [str(x) for x in sc["species_names"]]
    pick = lambda nm: next((f for f in (os.path.join(LOD_DIR, nm + ".usd"), os.path.join(USD_DIR, nm + ".usd")) if os.path.exists(f)),
                           os.path.join(USD_DIR, nm + ".usd"))               # decimated Blender LOD if present, else the full mesh
    files = [pick(nm) for nm in names]
    if not all(os.path.exists(f) for f in files):
        print("beauty: thiếu", [os.path.basename(f) for f in files if not os.path.exists(f)], "-> giữ proxy"); return False
    inst = UsdGeom.PointInstancer.Define(stage, "/World/Trees")
    for nm, f in zip(names, files):
        p = UsdGeom.Xform.Define(stage, f"/World/Trees/Proto/{nm}")
        p.GetPrim().GetReferences().AddReference(os.path.relpath(f, os.path.dirname(os.path.abspath(out_p))).replace("\\", "/"))
        inst.GetPrototypesRel().AddTarget(p.GetPath())
    xy, tz = sc["tree_xy"][e, :n], sc["tree_z"][e, :n]
    s = sc["tree_scale"][e, :n]
    yaw = np.random.default_rng(seed).uniform(0, 2 * np.pi, n)        # hulls are isotropic about the axis: yaw is free
    inst.CreateProtoIndicesAttr(Vt.IntArray.FromNumpy(sc["tree_species"][e, :n].astype(np.int32)))
    inst.CreatePositionsAttr(Vt.Vec3fArray.FromNumpy(np.c_[xy, tz].astype(np.float32)))
    inst.CreateScalesAttr(Vt.Vec3fArray.FromNumpy(np.repeat(s[:, None], 3, 1).astype(np.float32)))
    inst.CreateOrientationsAttr(Vt.QuathArray([Gf.Quath(float(np.cos(a / 2)), 0.0, 0.0, float(np.sin(a / 2))) for a in yaw]))
    UsdGeom.Imageable(stage.GetPrimAtPath("/World/Forest")).CreatePurposeAttr(UsdGeom.Tokens.guide)
    return True


# (asset, instances per m^2, scale range). Decoration only: no collision in the 2D sim.
DECOR = [("grass_medium_01", 0.10, (0.8, 1.6)), ("fern_02", 0.06, (0.8, 1.5)), ("shrub_01", 0.03, (0.8, 1.8)),
         ("fir_sapling", 0.006, (0.7, 1.5)), ("pine_sapling_small", 0.006, (0.7, 1.5)),
         ("tree_stump_01", 0.003, (0.8, 1.4)), ("tree_stump_02", 0.003, (0.8, 1.4)),
         ("dead_tree_trunk_02", 0.002, (0.7, 1.3)), ("tree_small_02", 0.004, (0.8, 1.6))]
USD_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "usd")
LOD_DIR = os.path.join(os.path.dirname(USD_DIR), "usd_lod")      # blender/make_lod.py output


def decor(stage, out_p, xy, r, H, size, res, seed=0, density=None):
    """Scatter converted Poly Haven assets on the terrain, clear of trunks, following the tree-density map
    (wet valleys thick, cliffs bare). Skips assets not converted yet."""
    rng = np.random.default_rng(seed)
    suit = np.ones_like(H) if density is None else density / max(density.max(), 1e-12)
    inst = UsdGeom.PointInstancer.Define(stage, "/World/Decor")
    pos, idx, scl, yaw, n_by = [], [], [], [], {}
    protos = []
    tree = cKDTree(xy) if len(xy) else None
    variants = []
    for name, dens, sc_rng in DECOR:                      # asset may be split into name__0.usd, name__1.usd...
        fs = sorted(glob.glob(os.path.join(USD_DIR, name + "__*.usd"))) or [os.path.join(USD_DIR, name + ".usd")]
        for f in fs:
            if os.path.exists(f):
                variants.append((os.path.basename(f)[:-4], f, dens / len(fs), sc_rng))
            else:
                print(f"decor: thiếu {f}, bỏ qua")
    for name, f, dens, (s0, s1) in variants:
        p = UsdGeom.Xform.Define(stage, f"/World/Decor/Proto/{name}")
        p.GetPrim().GetReferences().AddReference(os.path.relpath(f, os.path.dirname(os.path.abspath(out_p))).replace("\\", "/"))
        inst.GetPrototypesRel().AddTarget(p.GetPath())
        src = Usd.Stage.Open(f)                               # keep alive while reading the prim
        zmin = src.GetPrimAtPath("/Asset").GetCustomDataByKey("zmin")
        n = rng.poisson(dens * size ** 2 / max(suit.mean(), 1e-9))     # thinned below to ~dens * size^2
        q = (rng.random((n, 2)) - 0.5) * (size - 2)
        u = ((q + size / 2) / res).astype(int).clip(0, suit.shape[0] - 1)
        q = q[rng.random(len(q)) < suit[u[:, 1], u[:, 0]]]              # follow the terrain suitability map
        if tree is not None:                                 # keep clear of trunks (largest r + margin)
            q = q[tree.query(q)[0] > r.max() + 0.4]
        s = rng.uniform(s0, s1, len(q))
        gz = ground_z(H, size, res, q[:, 0], q[:, 1])
        pos.append(np.c_[q, gz - zmin * s]); scl.append(s); yaw.append(rng.uniform(0, 2 * np.pi, len(q)))
        idx.append(np.full(len(q), len(protos), np.int32)); n_by[name] = len(q); protos.append(name)
    if not protos:
        return
    pos, idx, scl, yaw = map(np.concatenate, (pos, idx, scl, yaw))
    inst.CreateProtoIndicesAttr(Vt.IntArray.FromNumpy(idx))
    inst.CreatePositionsAttr(Vt.Vec3fArray.FromNumpy(pos.astype(np.float32)))
    inst.CreateScalesAttr(Vt.Vec3fArray.FromNumpy(np.repeat(scl[:, None], 3, 1).astype(np.float32)))
    inst.CreateOrientationsAttr(Vt.QuathArray([Gf.Quath(float(np.cos(a / 2)), 0.0, 0.0, float(np.sin(a / 2))) for a in yaw]))
    print("decor:", n_by)


def uavs(stage, traj, mat):
    pos, fps = traj["pos"], float(traj["fps"])
    stage.SetTimeCodesPerSecond(fps); stage.SetStartTimeCode(0); stage.SetEndTimeCode(len(pos) - 1)
    for d in range(pos.shape[1]):
        x = UsdGeom.Xform.Define(stage, f"/World/UAV_{d}")
        t_op = x.AddTranslateOp(); o_op = x.AddOrientOp(UsdGeom.XformOp.PrecisionFloat)
        body = UsdGeom.Cube.Define(stage, f"/World/UAV_{d}/Body"); body.GetSizeAttr().Set(1.0)
        UsdGeom.XformCommonAPI(body).SetScale(Gf.Vec3f(0.18, 0.18, 0.06))
        UsdShade.MaterialBindingAPI.Apply(body.GetPrim()).Bind(mat)
        for k, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
            p = UsdGeom.Cylinder.Define(stage, f"/World/UAV_{d}/Prop{k}")
            p.GetRadiusAttr().Set(0.11); p.GetHeightAttr().Set(0.01)
            UsdGeom.XformCommonAPI(p).SetTranslate(Gf.Vec3d(0.16 * sx, 0.16 * sy, 0.04))
        # body frame FLU, intrinsic yaw -> pitch -> roll
        q = Rotation.from_euler("ZYX", np.stack([traj["yaw"][:, d], traj["pitch"][:, d], traj["roll"][:, d]], -1)).as_quat()
        for f in range(len(pos)):
            t_op.Set(Gf.Vec3d(*map(float, pos[f, d])), f)
            o_op.Set(Gf.Quatf(float(q[f, 3]), float(q[f, 0]), float(q[f, 1]), float(q[f, 2])), f)


def main(scene_p, traj_p, out_p):
    sc, tr = np.load(scene_p), np.load(traj_p)
    e = int(tr["env"]); size, res = float(sc["size"]), float(sc["res"])
    H, n = sc["H"][e], int(sc["n_trees"][e])
    stage = Usd.Stage.CreateNew(out_p)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World"); stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    # linear albedo: forest soil + litter is dark (0.3 reads as sand)
    splat = None
    if "map_slope" in sc.files:
        dm = sc["map_density"][e]
        splat = np.stack([sc["map_slope"][e] / (np.pi / 2), sc["map_wet"][e], dm / max(dm.max(), 1e-12)], -1).reshape(-1, 3)
    terrain(stage, H, size, res, material(stage, "/World/Mat/Ground", (0.09, 0.08, 0.045)), splat)
    forest(stage, sc["tree_xy"][e, :n], sc["tree_r"][e, :n], sc["tree_h"][e, :n], sc["tree_z"][e, :n],
           sc["crown_cb"][e, :n], sc["crown_r"][e, :n],
           material(stage, "/World/Mat/Trunk", (0.25, 0.17, 0.10)), material(stage, "/World/Mat/Crown", (0.08, 0.30, 0.10)))
    beauty(stage, out_p, sc, e, n, seed=e)
    decor(stage, out_p, sc["tree_xy"][e, :n], sc["tree_r"][e, :n], H, size, res, seed=e,
          density=sc["map_density"][e] if "map_density" in sc.files else None)
    uavs(stage, tr, material(stage, "/World/Mat/UAV", (0.9, 0.35, 0.05)))
    stage.GetRootLayer().Save()
    print(f"{out_p}: {n} trees, {tr['pos'].shape[1]} UAVs, {len(tr['pos'])} frames @ {float(tr['fps']):.0f} fps")


if __name__ == "__main__":
    main(*sys.argv[1:4])
