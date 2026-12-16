"""Render the subsurface-scattering reference scenes of spec.json with Cycles' random walk.

    blender --background --factory-startup --python render_cycles.py -- spec.json <outdir> [--case name] [--samples N] [--calibrated]

Writes <outdir>/<case>.exr (linear, 32-bit float RGBA) and <case>.png (the spec's exposure and view
transform, for looking at). Blender 4.x and 5.x.

--calibrated: the skin's base colour is calibration.json's (calibrate_cycles.py), at which Cycles reflects
the spec's albedo; without it the base colour is the albedo itself.
"""

import json
import math
import os
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
if len(argv) < 2:
    raise SystemExit(__doc__)
spec_path, outdir = argv[0], argv[1]
only = argv[argv.index("--case") + 1] if "--case" in argv else None
samples_override = int(argv[argv.index("--samples") + 1]) if "--samples" in argv else None
spec = json.load(open(spec_path))
os.makedirs(outdir, exist_ok=True)
skin_base_colour = spec["skin"]["albedo_linear"]
if "--calibrated" in argv:
    calibration = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.json")))
    assert calibration["albedo_linear"] == spec["skin"]["albedo_linear"], "calibration.json is for another albedo"
    skin_base_colour = calibration["calibrated_base_colour"]


def principled(name, albedo, roughness, sss=None):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*albedo, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    if sss:
        bsdf.subsurface_method = "RANDOM_WALK"
        bsdf.inputs["Subsurface Weight"].default_value = 1.0
        # radius in metres: the scale input times the per-channel radius
        bsdf.inputs["Subsurface Radius"].default_value = tuple(r / 1000.0 for r in sss["radius_mm"])
        bsdf.inputs["Subsurface Scale"].default_value = 1.0
        bsdf.inputs["IOR"].default_value = sss["ior"]
        bsdf.inputs["Subsurface Anisotropy"].default_value = sss["anisotropy"]
    return mat


def add_geometry(g, materials):
    if g["kind"] == "box":
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=g["center"])
        ob = bpy.context.active_object
        ob.scale = g["size"]
    elif g["kind"] == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(segments=128, ring_count=64, radius=g["radius"], location=g["center"])
        ob = bpy.context.active_object
        bpy.ops.object.shade_smooth()
    else:
        raise ValueError(g["kind"])
    ob.data.materials.append(materials[g["material"]])
    return ob


def look_at(ob, target, up):
    direction = Vector(target) - ob.location
    ob.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    # roll so that the camera's up is the spec's up
    q = direction.to_track_quat("-Z", "Y")
    cam_up = q @ Vector((0, 1, 0))
    want = Vector(up)
    if cam_up.dot(want) < 0.999:
        ob.rotation_euler = direction.to_track_quat("-Z", "Z" if abs(want.z) > 0.5 else "Y").to_euler()


def render_case(case):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            if any(d.type == kind for d in prefs.devices):
                for d in prefs.devices:
                    d.use = True
                scene.cycles.device = "GPU"
                break
        except TypeError:
            continue
    im = spec["image"]
    scene.render.resolution_x = im["width"]
    scene.render.resolution_y = im["height"]
    scene.render.resolution_percentage = 100
    scene.cycles.samples = samples_override or im["samples"]
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 64
    scene.cycles.diffuse_bounces = 8
    scene.cycles.transmission_bounces = 16
    scene.view_settings.view_transform = im["view_transform"]
    scene.view_settings.exposure = im["exposure_ev"]
    scene.view_settings.look = "None"

    world = bpy.data.worlds.new("world")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (*case.get("world_background_linear", spec["world"]["background_linear"]), 1.0)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0
    scene.world = world

    materials = {"skin": principled("skin", skin_base_colour, spec["skin"]["roughness"], spec["skin"])}
    for name, m in spec["materials"].items():
        materials[name] = principled(name, m["albedo_linear"], m["roughness"])
    for g in case["geometry"]:
        add_geometry(g, materials)

    sun = case["sun"]
    light = bpy.data.lights.new("sun", "SUN")
    light.energy = sun["irradiance_w_m2"]
    light.angle = math.radians(sun["angular_diameter_deg"])
    sun_ob = bpy.data.objects.new("sun", light)
    scene.collection.objects.link(sun_ob)
    # a sun shines along its -Z: point -Z away from the spec's toward-the-light direction
    sun_ob.rotation_euler = Vector(sun["direction"]).to_track_quat("Z", "Y").to_euler()

    c = case["camera"]
    cam = bpy.data.cameras.new("cam")
    if c["kind"] == "ortho":
        cam.type = "ORTHO"
        cam.ortho_scale = c["ortho_width"]
    else:
        cam.lens_unit = "FOV"
        cam.angle = math.radians(c["fov_deg"])
    cam.clip_start = 0.001
    cam_ob = bpy.data.objects.new("cam", cam)
    scene.collection.objects.link(cam_ob)
    cam_ob.location = c["position"]
    look_at(cam_ob, c["look_at"], c["up"])
    scene.camera = cam_ob

    base = os.path.join(outdir, case["name"])
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.filepath = base + ".exr"
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images["Render Result"]
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_depth = "8"
    img.save_render(base + ".png", scene=scene)
    print("wrote", base + ".exr")


for case in spec["cases"]:
    if only and case["name"] != only:
        continue
    render_case(case)
