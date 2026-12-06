"""Blender (headless): species.json -> assets/usd_lod/<name>.usd, decimated beauty trees whose base axis is at the origin.

    blender -b --python blender/make_lod.py -- [target_tris=250000]

For every species: import its glTF, keep only that variant's node, move the mesh so the base axis (same rule as
gltf_to_usd.axis_xy: mean x, y of the lowest 0.3 m) is at x, y = 0 and the lowest vertex at z = 0, apply a Collapse decimate
down to ~target_tris, export USD (default prim /Asset, materials as UsdPreviewSurface, textures copied next to it) and write
<name>.json with the triangle counts and `contain`: the share of DECIMATED vertices still inside the sim's hull from species.json.
"""
import json
import os
import sys

import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(bpy.data.filepath or __file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if "__file__" in globals() else ROOT
target = int(sys.argv[sys.argv.index("--") + 1]) if "--" in sys.argv and len(sys.argv) > sys.argv.index("--") + 1 else 250_000
table = json.load(open(os.path.join(ROOT, "assets", "species.json")))
out_dir = os.path.join(ROOT, "assets", "usd_lod"); os.makedirs(out_dir, exist_ok=True)


def verts(ob):
    a = np.empty(len(ob.data.vertices) * 3, np.float32); ob.data.vertices.foreach_get("co", a)
    return a.reshape(-1, 3)


def contain(P, s):
    cb, H, trunk_r, cr = s["crown_base"], s["height"], s["trunk_r"], s["crown_r"]
    z, rr = P[:, 2], np.hypot(P[:, 0], P[:, 1])
    zc, av = 0.5 * (cb + H), 0.5 * (H - cb)
    crown = (z >= cb) & (rr <= cr * np.sqrt(np.clip(1 - ((z - zc) / av) ** 2, 0, None)))
    return float((crown | ((z < cb) & (rr <= trunk_r))).mean())


for s in table:
    gltf = os.path.join(ROOT, s["source"])
    g = json.load(open(gltf))
    node_name = g["nodes"][g["scenes"][g.get("scene", 0)]["nodes"][s["root"]]]["name"]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=gltf)
    keep = [o for o in bpy.data.objects if o.type == "MESH" and o.name.split(".")[0] == node_name]
    assert len(keep) == 1, (node_name, [o.name for o in bpy.data.objects])
    ob = keep[0]
    for o in list(bpy.data.objects):
        if o is not ob:
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.context.view_layer.objects.active = ob; ob.select_set(True)
    ob.parent = None
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)         # world-space vertices (glTF Y-up -> Z-up done by the importer)
    P = verts(ob)
    base = P[P[:, 2] < P[:, 2].min() + 0.3]
    ob.location = (-float(base[:, 0].mean()), -float(base[:, 1].mean()), -float(P[:, 2].min()))
    bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)
    P = verts(ob)                                                                      # re-centred, before decimation
    before = len(ob.data.polygons)
    if before > target:
        m = ob.modifiers.new("lod", "DECIMATE"); m.decimate_type = "COLLAPSE"; m.ratio = target / before
        m.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=m.name)
    P2 = verts(ob)
    ob.name = "tree"
    bpy.ops.wm.usd_export(filepath=os.path.join(out_dir, s["name"] + ".usd"), selected_objects_only=True, root_prim_path="/Asset",
                          export_materials=True, generate_preview_surface=True, export_textures_mode="NEW", overwrite_textures=True)
    info = dict(name=s["name"], tris_before=before, tris_after=len(ob.data.polygons), contain_hull=contain(P2, s),
                contain_hull_original=contain(P, s), height=float(P2[:, 2].max()))
    json.dump(info, open(os.path.join(out_dir, s["name"] + ".json"), "w"), indent=1)
    print("LOD", info)
