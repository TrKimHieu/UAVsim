"""Blender (headless): outputs/scene.usda -> one beauty frame from a chase camera behind a UAV.

    blender -b --python blender/render_frame.py -- [frame=200] [uav=0] [out=outputs/render/frame.png] [samples=48] [width=1280]

The world comes from the sim untouched (terrain mesh, tree PointInstancer with the decimated beauty trees, decor, UAV animation).
Only camera, sky, sun, exposure and render settings live here. Proxies are purpose=guide and are not imported as renderable.
"""
import math
import os
import sys
import time

import bpy
from mathutils import Vector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
frame, uav = int(a[0]) if len(a) > 0 else 200, int(a[1]) if len(a) > 1 else 0
out = a[2] if len(a) > 2 else os.path.join(ROOT, "outputs", "render", "frame.png")
samples, width = int(a[3]) if len(a) > 3 else 48, int(a[4]) if len(a) > 4 else 1280
out = out if os.path.isabs(out) else os.path.join(ROOT, out)           # Blender would resolve a relative path against the drive root
os.makedirs(os.path.dirname(out), exist_ok=True)

t0 = time.time()
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.usd_import(filepath=os.path.join(ROOT, "outputs", "scene.usda"), import_cameras=False, import_lights=False,
                      import_materials=True, import_meshes=True, import_shapes=True, import_visible_only=True, read_mesh_colors=True,
                      support_scene_instancing=True, set_frame_range=True)
def splat_terrain():
    """Replace the flat ground colour by three Poly Haven PBR sets blended with the sim's own maps (vertex colour `splat` =
    slope, wetness, tree density): rock on steep ground, moss/forest floor where it is wet, leaf litter elsewhere.
    Box projection in object (= world) space, so cliffs are not stretched; noise breaks up the blend edges and the tiling."""
    ob = bpy.data.objects["Terrain"]
    assert "splat" in ob.data.color_attributes, "terrain has no `splat` colour attribute: rebuild the scene"
    mat = ob.material_slots[0].material; nt = mat.node_tree; nt.nodes.clear()
    N = lambda t, x, y: (lambda n: (setattr(n, "location", (x, y)), n)[1])(nt.nodes.new(t))
    link = lambda a, b: nt.links.new(a, b)
    att = N("ShaderNodeAttribute", -1400, 0); att.attribute_type = "GEOMETRY"; att.attribute_name = "splat"
    sep = N("ShaderNodeSeparateColor", -1200, 0); link(att.outputs["Color"], sep.inputs[0])
    coord = N("ShaderNodeTexCoord", -1400, -400)
    noise = N("ShaderNodeTexNoise", -1200, -400); noise.inputs["Scale"].default_value = 0.35; noise.inputs["Detail"].default_value = 4
    link(coord.outputs["Object"], noise.inputs["Vector"])

    def tex(set_name, kind, tile, x, y, srgb):
        t = N("ShaderNodeTexImage", x, y)
        t.image = bpy.data.images.load(os.path.join(ROOT, "assets", "raw", "polyhaven_tex", set_name, f"{kind}_2k.jpg"))
        t.image.colorspace_settings.name = "sRGB" if srgb else "Non-Color"
        t.projection, t.projection_blend, t.interpolation = "BOX", 0.25, "Cubic"
        m = N("ShaderNodeMapping", x - 220, y); m.inputs["Scale"].default_value = (1 / tile,) * 3
        link(coord.outputs["Object"], m.inputs["Vector"]); link(m.outputs[0], t.inputs["Vector"])
        return t

    sets = (("brown_mud_leaves_01", 5.0), ("forest_ground_04", 6.5), ("aerial_rocks_02", 9.0))      # litter, moss floor, rock
    cols, rough, nrms = [], [], []
    for i, (s, tile) in enumerate(sets):
        y = -200 - i * 700
        c, r, nr = tex(s, "Diffuse", tile, -700, y, True), tex(s, "Rough", tile, -700, y - 230, False), tex(s, "nor_gl", tile, -700, y - 460, False)
        nm = N("ShaderNodeNormalMap", -400, y - 460); link(nr.outputs["Color"], nm.inputs["Color"])
        cols.append(c.outputs["Color"]); rough.append(r.outputs["Color"]); nrms.append(nm.outputs["Normal"])

    def ramp(src, lo, hi, x, y):                      # smoothstep-ish, clamped, with the noise folded into the source
        mr = N("ShaderNodeMapRange", x, y); mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = lo, hi
        mr.interpolation_type = "SMOOTHSTEP"; link(src, mr.inputs["Value"]); return mr.outputs["Result"]

    def jitter(val, amount, x, y):                    # val + (noise - 0.5) * amount
        a = N("ShaderNodeMath", x, y); a.operation = "SUBTRACT"; link(noise.outputs["Fac"], a.inputs[0]); a.inputs[1].default_value = 0.5
        b = N("ShaderNodeMath", x + 160, y); b.operation = "MULTIPLY_ADD"; link(a.outputs[0], b.inputs[0]); b.inputs[1].default_value = amount; link(val, b.inputs[2])
        return b.outputs[0]

    rock = ramp(jitter(sep.outputs["Red"], 0.14, -1000, -700), 0.32, 0.5, -780, -700)          # slope fraction: 29 deg .. 45 deg
    moss0 = ramp(jitter(sep.outputs["Green"], 0.30, -1000, -900), 0.30, 0.80, -780, -900)      # wetness
    inv = N("ShaderNodeMath", -600, -900); inv.operation = "SUBTRACT"; inv.inputs[0].default_value = 1.0; link(rock, inv.inputs[1])
    moss = N("ShaderNodeMath", -440, -900); moss.operation = "MULTIPLY"; link(moss0, moss.inputs[0]); link(inv.outputs[0], moss.inputs[1])

    def mix(kind, a, b, fac, x, y):                   # kind: RGBA / VECTOR / FLOAT
        m = N("ShaderNodeMix", x, y); m.data_type = kind; link(fac, m.inputs[0])
        ia, ib, out = {"RGBA": (6, 7, 2), "VECTOR": (4, 5, 1), "FLOAT": (2, 3, 0)}[kind]
        link(a, m.inputs[ia]); link(b, m.inputs[ib]); return m.outputs[out]

    col = mix("RGBA", mix("RGBA", cols[0], cols[1], moss.outputs[0], -150, -100), cols[2], rock, 50, -100)
    rgh = mix("FLOAT", mix("FLOAT", rough[0], rough[1], moss.outputs[0], -150, -300), rough[2], rock, 50, -300) if False else None
    rgh_in = lambda s: s                                # Rough maps are RGB images: use their red channel
    rs = [N("ShaderNodeSeparateColor", -450, -1500 - 120 * i) for i in range(3)]
    for s_, r_ in zip(rs, rough):
        link(r_, s_.inputs[0])
    rgh = mix("FLOAT", mix("FLOAT", rs[0].outputs["Red"], rs[1].outputs["Red"], moss.outputs[0], -150, -300), rs[2].outputs["Red"], rock, 50, -300)
    nrm = mix("VECTOR", mix("VECTOR", nrms[0], nrms[1], moss.outputs[0], -150, -500), nrms[2], rock, 50, -500)
    bsdf = N("ShaderNodeBsdfPrincipled", 300, 0)
    link(col, bsdf.inputs["Base Color"]); link(rgh, bsdf.inputs["Roughness"]); link(nrm, bsdf.inputs["Normal"])
    out = N("ShaderNodeOutputMaterial", 600, 0); link(bsdf.outputs[0], out.inputs["Surface"])


sc = bpy.context.scene
print(f"IMPORT {time.time() - t0:.1f}s objects {len(bpy.data.objects)} meshes {len(bpy.data.meshes)} "
      f"instancers/instances {sum(1 for o in bpy.data.objects if o.instance_type != 'NONE')}")
splat_terrain()
sc.frame_set(frame)
body = next((o for o in bpy.data.objects if o.name.startswith(f"UAV_{uav}")), None)
assert body is not None, [o.name for o in bpy.data.objects][:20]
p = body.matrix_world.translation.copy()
fwd = body.matrix_world.to_3x3() @ Vector((1, 0, 0)); fwd.z = 0; fwd.normalize()
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam
cam.data.lens, cam.data.clip_end = 28, 2000
cam.location = p - fwd * 7.0 + Vector((0, 0, 2.2))
cam.rotation_euler = (p + fwd * 6 + Vector((0, 0, -0.5)) - cam.location).to_track_quat("-Z", "Y").to_euler()

# the Nishita sky is also the sun: a separate Sun lamp would double the light
w = bpy.data.worlds.new("sky"); sc.world = w; w.use_nodes = True
sky = w.node_tree.nodes.new("ShaderNodeTexSky"); sky.sky_type = "MULTIPLE_SCATTERING"; sky.sun_elevation = math.radians(40); sky.sun_rotation = math.radians(225)
w.node_tree.links.new(sky.outputs[0], w.node_tree.nodes["Background"].inputs[0])

sc.render.engine = "CYCLES"; sc.cycles.samples = samples; sc.cycles.use_denoising = True
prefs = bpy.context.preferences.addons["cycles"].preferences
for kind in ("OPTIX", "CUDA"):
    try:
        prefs.compute_device_type = kind; prefs.get_devices()
        gpus = [d for d in prefs.devices if d.type == kind]
        if gpus:
            for d in prefs.devices:
                d.use = d.type == kind
            sc.cycles.device = "GPU"; break
    except Exception as e:
        print("device", kind, "unavailable:", e)
sc.view_settings.view_transform = "AgX"; sc.view_settings.exposure = float(a[5]) if len(a) > 5 else -2.0   # Nishita noon is very bright
sc.render.resolution_x, sc.render.resolution_y = width, width * 9 // 16
sc.render.filepath = out
t1 = time.time()
bpy.ops.render.render(write_still=True)
print(f"RENDER {time.time() - t1:.1f}s device {sc.cycles.device} -> {out}")
