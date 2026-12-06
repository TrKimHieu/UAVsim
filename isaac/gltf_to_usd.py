"""glTF (Poly Haven layout) -> USD, no third-party glTF library.

    python isaac/gltf_to_usd.py            # every assets/raw/polyhaven/<id>/*.gltf -> assets/usd/<id>.usd

Handles: node TRS/matrix hierarchy, multi-primitive meshes, float/uint16/uint32 accessors,
base-colour + normal textures, alphaMode MASK/BLEND (both -> cutout at alphaCutoff).
Y-up (glTF) is converted to Z-up (x, y, z) -> (x, -z, y). Roughness is a constant 0.8 (ARM map unused).
Asset height (m) is stored as customData `height` on the root prim.
"""
import glob
import json
import os
import struct
import sys

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

DT = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def accessor(g, bufs, i):
    a = g["accessors"][i]
    bv = g["bufferViews"][a["bufferView"]]
    n, c, dt = a["count"], NC[a["type"]], DT[a["componentType"]]
    isz = np.dtype(dt).itemsize
    stride = bv.get("byteStride", c * isz)
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    raw = np.frombuffer(bufs[bv["buffer"]], dtype=np.uint8)
    idx = off + np.arange(n)[:, None] * stride + np.arange(c * isz)[None]
    return raw[idx].copy().view(dt).reshape(n, c)


def local_matrix(node):
    if "matrix" in node:
        return np.array(node["matrix"], float).reshape(4, 4).T
    m = np.eye(4)
    q = node.get("rotation", [0, 0, 0, 1]); x, y, z, w = q
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m[:3, :3] = r * np.array(node.get("scale", [1, 1, 1]))
    m[:3, 3] = node.get("translation", [0, 0, 0])
    return m


def material(stage, path, g, mi, gdir, usd_dir):
    m = g["materials"][mi] if mi is not None else {}
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/PBR")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    pbr = m.get("pbrMetallicRoughness", {})
    st = UsdShade.Shader.Define(stage, path + "/st")
    st.CreateIdAttr("UsdPrimvarReader_float2")
    st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    st_out = st.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    def tex(name, ti, srgb, bias=None):
        uri = g["images"][g["textures"][ti]["source"]]["uri"]
        rel = os.path.relpath(os.path.join(gdir, uri), usd_dir).replace("\\", "/")
        t = UsdShade.Shader.Define(stage, f"{path}/{name}")
        t.CreateIdAttr("UsdUVTexture")
        t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(rel))
        t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB" if srgb else "raw")
        t.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        t.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_out)
        if bias:
            t.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
            t.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
        return t, uri

    if "baseColorTexture" in pbr:
        t, uri = tex("diffuse", pbr["baseColorTexture"]["index"], True)
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(t.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
        if m.get("alphaMode") in ("MASK", "BLEND") and uri.lower().endswith(".png"):
            sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(t.CreateOutput("a", Sdf.ValueTypeNames.Float))
            sh.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(m.get("alphaCutoff", 0.5))
    else:
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*pbr.get("baseColorFactor", [.5, .5, .5])[:3]))
    if "normalTexture" in m:
        t, _ = tex("normal", m["normalTexture"]["index"], False, bias=True)
        sh.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(t.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def axis_xy(P):
    """Trunk axis of a Z-up point cloud: mean x, y of the vertices in the lowest 0.3 m (the base). Shared with fit_species."""
    base = P[P[:, 2] < P[:, 2].min() + 0.3]
    return float(base[:, 0].mean()), float(base[:, 1].mean())


def variant_points(g, bufs, root):
    """All vertices of one scene root node (with its subtree), Z-up, float32 (N, 3)."""
    yz = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    out = []

    def walk(ni, parent):
        node = g["nodes"][ni]
        M = parent @ local_matrix(node)
        if "mesh" in node:
            for prim in g["meshes"][node["mesh"]]["primitives"]:
                P = accessor(g, bufs, prim["attributes"]["POSITION"]).astype(np.float32)
                out.append(((P @ M[:3, :3].T.astype(np.float32) + M[:3, 3].astype(np.float32)) @ yz.T.astype(np.float32)))
        for c in node.get("children", []):
            walk(c, M)
    walk(root, np.eye(4))
    return np.concatenate(out)


def convert(gltf_path, out_path, only=None):
    """`only`: index into the scene's root nodes. Poly Haven lays variants out side by side
    (grass_medium_01 is a 5.6 m row of 17 clumps); a single variant is re-centred so its trunk/base axis is x, y = 0."""
    g = json.load(open(gltf_path))
    gdir = os.path.dirname(gltf_path)
    bufs = [open(os.path.join(gdir, b["uri"]), "rb").read() for b in g["buffers"]]
    usd_dir = os.path.dirname(out_path)
    stage = Usd.Stage.CreateNew(out_path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/Asset"); stage.SetDefaultPrim(stage.GetPrimAtPath("/Asset"))
    mats, k, zmin, zmax = {}, 0, np.inf, -np.inf
    yz = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)          # glTF Y-up -> Z-up

    def walk(ni, parent):
        nonlocal k, zmin, zmax
        node = g["nodes"][ni]
        M = parent @ local_matrix(node)
        if "mesh" in node:
            for prim in g["meshes"][node["mesh"]]["primitives"]:
                at = prim["attributes"]
                P = accessor(g, bufs, at["POSITION"]).astype(float)
                P = (P @ M[:3, :3].T + M[:3, 3]) @ yz.T
                N = accessor(g, bufs, at["NORMAL"]).astype(float) @ np.linalg.inv(M[:3, :3]) @ yz.T if "NORMAL" in at else None
                if N is not None:
                    N /= np.linalg.norm(N, axis=1, keepdims=True).clip(1e-9)
                UV = accessor(g, bufs, at["TEXCOORD_0"]).astype(float) if "TEXCOORD_0" in at else None
                I = accessor(g, bufs, prim["indices"]).reshape(-1).astype(np.int32) if "indices" in prim else np.arange(len(P), dtype=np.int32)
                mesh = UsdGeom.Mesh.Define(stage, f"/Asset/m{k}"); k += 1
                mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(P.astype(np.float32)))
                mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(I) // 3, 3, np.int32)))
                mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(I))
                mesh.CreateSubdivisionSchemeAttr("none"); mesh.CreateDoubleSidedAttr(True)
                if N is not None:
                    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(N.astype(np.float32)))
                    mesh.SetNormalsInterpolation("vertex")
                if UV is not None:
                    uv = UV.copy(); uv[:, 1] = 1 - uv[:, 1]
                    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
                    pv.Set(Vt.Vec2fArray.FromNumpy(uv.astype(np.float32)))
                mi = prim.get("material")
                if mi not in mats:
                    mats[mi] = material(stage, f"/Asset/Looks/mat{len(mats)}", g, mi, gdir, usd_dir)
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mats[mi])
                zmin, zmax = min(zmin, P[:, 2].min()), max(zmax, P[:, 2].max())
        for c in node.get("children", []):
            walk(c, M)

    roots = g["scenes"][g.get("scene", 0)]["nodes"]
    for ni in (roots if only is None else [roots[only]]):
        walk(ni, np.eye(4))
    if only is not None:                                   # put the variant's base axis at x, y = 0
        cx, cy = axis_xy(variant_points(g, bufs, roots[only]))
        UsdGeom.Xform(stage.GetPrimAtPath("/Asset")).AddTranslateOp().Set(Gf.Vec3d(-cx, -cy, 0.0))
    stage.GetPrimAtPath("/Asset").SetCustomDataByKey("height", float(zmax - zmin))
    stage.GetPrimAtPath("/Asset").SetCustomDataByKey("zmin", float(zmin))
    stage.GetRootLayer().Save()
    return float(zmin), float(zmax), k


if __name__ == "__main__":
    out_dir = os.path.join(ROOT, "assets", "usd"); os.makedirs(out_dir, exist_ok=True)
    only_names = sys.argv[1:]                              # optional: convert just these assets
    for f in sorted(glob.glob(os.path.join(ROOT, "assets", "raw", "polyhaven", "*", "*.gltf"))):
        name = os.path.basename(os.path.dirname(f))
        if only_names and name not in only_names:
            continue
        g = json.load(open(f)); nroot = len(g["scenes"][g.get("scene", 0)]["nodes"])
        jobs = [(name, 0)] if nroot == 1 else [(f"{name}__{i}", i) for i in range(nroot)]     # always re-centre on the base axis
        for nm, only in jobs:
            out = os.path.join(out_dir, nm + ".usd")
            if os.path.exists(out):
                os.remove(out)
            z0, z1, n = convert(f, out, only)
            print(f"{nm:24s} {n:3d} mesh  height {z1 - z0:5.2f} m")
    for old in ("fern_02", "fir_sapling", "grass_medium_01", "pine_sapling_small"):   # whole-row files from the first run
        p = os.path.join(out_dir, old + ".usd")
        if os.path.exists(p):
            os.remove(p)
