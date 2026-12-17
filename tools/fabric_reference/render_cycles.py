"""Render the fabric reference scenes of spec.json with Cycles.

    blender --background --factory-startup --python render_cycles.py -- spec.json <fabric_prefix> <outdir>
        [--case name] [--samples N] [--seed N] [--displaced] [--shift] [--no-sheen] [--no-specular]

<fabric_prefix>: the fabric's files are <prefix>_albedo.png, _normal.png, _rough.png, _sheen.png,
_height.png and <prefix>.json (tile_mm, height_mm). They are not part of this repository.

Writes <outdir>/<case>.exr (linear, 32-bit float). Without --displaced the cloth is a smooth surface
carrying the maps, which is what the engine can be held to; with it the height map moves the surface
(adaptive subdivision), which is the cloth the maps stand for.
"""

import json
import math
import os
import sys

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
if len(argv) < 3:
    raise SystemExit(__doc__)
spec_path, prefix, outdir = argv[0], argv[1], argv[2]
only = argv[argv.index("--case") + 1] if "--case" in argv else None
samples = int(argv[argv.index("--samples") + 1]) if "--samples" in argv else None
seed = int(argv[argv.index("--seed") + 1]) if "--seed" in argv else 0
displaced = "--displaced" in argv
shifted = "--shift" in argv
spec = json.load(open(spec_path))
fabric = json.load(open(prefix + ".json"))
tile_m = fabric["tile_mm"] / 1000.0
# repeats of the weave in a tile along u and v: the fabric's own numbers where its file has them
if "yarns" in fabric and "repeat" in fabric:
    weave_repeats = [n // k for n, k in zip(fabric["yarns"], fabric["repeat"])]
else:
    weave_repeats = spec["fabric"]["weave_repeats_per_tile"]
height_lo, height_hi = (h / 1000.0 for h in fabric["height_mm"])
os.makedirs(outdir, exist_ok=True)


def image(suffix, colour):
    img = bpy.data.images.load(f"{prefix}_{suffix}.png", check_existing=True)
    img.colorspace_settings.name = "sRGB" if colour else "Non-Color"
    return img


def cloth_material():
    mat = bpy.data.materials.new("cloth")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    uv = nt.nodes.new("ShaderNodeUVMap")
    uv.uv_map = "metres"
    scale = nt.nodes.new("ShaderNodeMapping")
    scale.inputs["Scale"].default_value = (1.0 / tile_m, 1.0 / tile_m, 1.0)
    nt.links.new(uv.outputs["UV"], scale.inputs["Vector"])

    def tex(suffix, colour):
        node = nt.nodes.new("ShaderNodeTexImage")
        node.image = image(suffix, colour)
        node.extension = "REPEAT"
        nt.links.new(scale.outputs["Vector"], node.inputs["Vector"])
        return node

    nt.links.new(tex("albedo", True).outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex("rough", False).outputs["Color"], bsdf.inputs["Roughness"])
    # (the sheen map is how much of the texel is fibre; the sheen's colour is the fabric's)
    nt.links.new(tex("sheen", False).outputs["Color"], bsdf.inputs["Sheen Weight"])
    bsdf.inputs["Sheen Tint"].default_value = (*fabric["fabric"]["sheen"], 1.0)
    bsdf.inputs["Sheen Roughness"].default_value = fabric["fabric"].get("sheen_rough", 0.5)
    bsdf.inputs["Metallic"].default_value = 0.0
    # (parts of the material left out, to see each term's share)
    if "--no-sheen" in argv:
        nt.links.remove(bsdf.inputs["Sheen Weight"].links[0])
        bsdf.inputs["Sheen Weight"].default_value = 0.0
    if "--no-specular" in argv:
        bsdf.inputs["Specular IOR Level"].default_value = 0.0
    if displaced:
        disp = nt.nodes.new("ShaderNodeDisplacement")
        disp.inputs["Midlevel"].default_value = 0.0
        disp.inputs["Scale"].default_value = 1.0
        span = nt.nodes.new("ShaderNodeMapRange")
        span.inputs["To Min"].default_value = height_lo
        span.inputs["To Max"].default_value = height_hi
        nt.links.new(tex("height", False).outputs["Color"], span.inputs["Value"])
        nt.links.new(span.outputs["Result"], disp.inputs["Height"])
        nt.links.new(disp.outputs["Displacement"], nt.nodes["Material Output"].inputs["Displacement"])
        mat.displacement_method = "DISPLACEMENT"
    else:
        normal = nt.nodes.new("ShaderNodeNormalMap")
        normal.uv_map = "metres"
        nt.links.new(tex("normal", False).outputs["Color"], normal.inputs["Color"])
        nt.links.new(normal.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def cell_shift(cu, cv):
    """spec.json's shift, in tiles."""
    ru, rv = weave_repeats
    m = 0xFFFFFFFF
    h = ((cu & m) * 0x9E3779B1 & m) ^ ((cv & m) * 0x85EBCA77 & m)
    h ^= h >> 15
    h = h * 0x2C1B3C6D & m
    h ^= h >> 12
    h = h * 0x297A2D39 & m
    h ^= h >> 15
    return (h % ru) / ru, ((h >> 16) % rv) / rv


def cells(lo, hi):
    """[lo, hi] in metres cut at the tile's borders: (cell index, from, to)."""
    out, c = [], math.floor(lo / tile_m)
    while c * tile_m < hi:
        out.append((c, max(lo, c * tile_m), min(hi, (c + 1) * tile_m)))
        c += 1
    return out


def patch_mesh(u_range, v_range, position, steps_u):
    """The patch over [u_range] x [v_range] metres of cloth, one piece of mesh per tile-sized cell,
    with a UV layer "metres" (moved per cell with --shift). position(u, v) -> point."""
    verts, faces, uvs = [], [], []
    for cu, u0, u1 in cells(*u_range):
        for cv, v0, v1 in cells(*v_range):
            du, dv = cell_shift(cu, cv) if shifted else (0.0, 0.0)
            base = len(verts)
            for j in range(2):
                for i in range(steps_u + 1):
                    u, v = u0 + (u1 - u0) * i / steps_u, (v0, v1)[j]
                    verts.append(position(u, v))
                    uvs.append((u + du * tile_m, v + dv * tile_m))
            for i in range(steps_u):
                a = base + i
                faces.append((a, a + 1, a + 2 + steps_u, a + 1 + steps_u))
    mesh = bpy.data.meshes.new("patch")
    mesh.from_pydata(verts, [], faces)
    layer = mesh.uv_layers.new(name="metres")
    for loop in mesh.loops:
        layer.data[loop.index].uv = uvs[loop.vertex_index]
    return mesh


def add_patch(kind):
    if kind == "flat":
        w, h = spec["patch"]["flat"]["size_m"]
        mesh = patch_mesh((-w / 2, w / 2), (-h / 2, h / 2), lambda u, v: (u, v, 0.0), 1)
    else:
        r, length = spec["patch"]["cylinder"]["radius_m"], spec["patch"]["cylinder"]["length_m"]
        # the half facing the camera and a little more; its axis is y and its nearest line x = 0, z = 0
        arc = math.radians(100.0) * r
        mesh = patch_mesh((-arc, arc), (-length / 2, length / 2),
                          lambda u, v: (r * math.sin(u / r), v, r * math.cos(u / r) - r), 48)
        # (the cylinder's own normals: the pieces do not share vertices. Not under relief, which they
        # would shade as if it were not there: the middle of a linen cylinder came out 8 % brighter than
        # the same cloth flat)
        normals = [(math.sin(math.atan2(p.co.x, p.co.z + r)), 0.0, math.cos(math.atan2(p.co.x, p.co.z + r)))
                   for p in mesh.vertices]
        if not displaced:
            mesh.normals_split_custom_set_from_vertices(normals)
    ob = bpy.data.objects.new("patch", mesh)
    bpy.context.collection.objects.link(ob)
    return ob


for case in spec["cases"]:
    if only and case["name"] != only:
        continue
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    scene.cycles.samples = samples or spec["image"]["samples"]
    scene.cycles.seed = seed
    scene.cycles.use_denoising = False
    scene.cycles.pixel_filter_type = "BOX"
    scene.render.resolution_x, scene.render.resolution_y = spec["image"]["width"], spec["image"]["height"]
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.view_settings.view_transform = "Raw"

    ob = add_patch(case["patch"])
    ob.data.materials.append(cloth_material())
    finer = 1
    if displaced:
        mod = ob.modifiers.new("subdivide", "SUBSURF")
        mod.subdivision_type = "SIMPLE"
        # (Blender 5 has adaptive subdivision on the modifier; 4.x on the object, as an
        # experimental feature)
        if hasattr(mod, "use_adaptive_subdivision"):
            mod.use_adaptive_subdivision = True
        else:
            scene.cycles.feature_set = "EXPERIMENTAL"
            ob.cycles.use_adaptive_subdivision = True
        # (pieces of an eighth of a millimetre whatever the distance: cut by the pixel, the relief of
        # a far picture would be coarser than a yarn. Cycles cuts no finer than a tenth of a pixel, so
        # a far picture is rendered larger and averaged down)
        pixels_per_metre = spec["image"]["width"] / (
            2.0 * case["camera_distance_m"] * math.tan(math.radians(spec["camera"]["fov_y_deg"]) / 2.0))
        rate = 0.000125 * pixels_per_metre
        finer = max(1, math.ceil(0.1 / rate))
        scene.render.resolution_x *= finer
        scene.render.resolution_y *= finer
        scene.cycles.samples = max(16, scene.cycles.samples // (finer * finer))
        scene.cycles.dicing_rate = min(0.5, rate * finer)

    a = math.radians(case["sun_from_normal_deg"])
    # (a case's "lamps": that many suns in a ring round the camera's axis, sharing the one's strength)
    count = case.get("lamps", 1)
    for i in range(count):
        sun = bpy.data.lights.new("sun", "SUN")
        sun.energy = spec["sun"]["irradiance_linear"] / count
        sun.angle = math.radians(spec["sun"]["angular_diameter_deg"])
        sun_ob = bpy.data.objects.new("sun", sun)
        # (a sun shines along its own -z: turned about y so that the direction to it is (sin a, 0, cos a),
        # then about z to its place in the ring)
        sun_ob.rotation_euler = (0.0, a, 2.0 * math.pi * i / count)
        scene.collection.objects.link(sun_ob)

    world = bpy.data.worlds.new("sky")
    world.use_nodes = True
    sky = spec["sky"]["radiance_linear"]
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (sky, sky, sky, 1.0)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0
    scene.world = world

    cam = bpy.data.cameras.new("camera")
    cam.sensor_fit = "VERTICAL"
    cam.angle_y = math.radians(spec["camera"]["fov_y_deg"])
    cam.clip_start, cam.clip_end = 0.01, 100.0
    cam_ob = bpy.data.objects.new("camera", cam)
    cam_ob.location = (0.0, 0.0, case["camera_distance_m"])
    scene.collection.objects.link(cam_ob)
    scene.camera = cam_ob

    scene.render.filepath = os.path.join(outdir, case["name"] + ".exr")
    bpy.ops.render.render(write_still=True)
    if finer > 1:
        big = bpy.data.images.load(scene.render.filepath)
        w, h = big.size
        pixels = np.empty(w * h * 4, np.float32)
        big.pixels.foreach_get(pixels)
        small = pixels.reshape(h // finer, finer, w // finer, finer, 4).mean(axis=(1, 3))
        out = bpy.data.images.new("small", w // finer, h // finer, float_buffer=True, alpha=True)
        out.colorspace_settings.name = big.colorspace_settings.name
        out.pixels.foreach_set(small.astype(np.float32).ravel())
        out.filepath_raw, out.file_format = scene.render.filepath, "OPEN_EXR"
        out.save()
    print("wrote", scene.render.filepath)
