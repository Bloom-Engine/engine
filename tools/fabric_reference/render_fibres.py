"""Measure a layer of fibres: thin white diffuse cylinders standing on a black plane, path traced
with every bounce, lit by a sun of irradiance 1 from a grid of directions and seen from the eight
view angles of the engine's fuzz tables. There is no fuzz or sheen model anywhere in the scene:
what comes back is what such fibres reflect.

    blender --background --factory-startup --python render_fibres.py -- <out.json>
        [--spread 10 20 ...] [--density N] [--radius R] [--samples N] [--fibre strand] [--quick]

The fibres are one unit long, `--radius` thick, `--density` to the square unit, and lean from the
normal by an angle drawn from a normal distribution of `--spread` degrees, any way round. The spread
is what a fabric's fuzz roughness stands for: upright fibres show their sides only to a grazing
view, leaning ones to every view.

Writes {"spread": {"20.0": [{"n_dot_v": .., "lights": [[n_dot_l, phi_deg, radiance], ..]}, ..]}}:
phi is the light's angle round the normal from the side the view is on. fit_fuzz.py fits the
engine's lobe to it.
"""
import json
import math
import os
import sys
import tempfile

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]


def option(name, default):
    return type(default)(argv[argv.index(name) + 1]) if name in argv else default


def options(name, default):
    if name not in argv:
        return default
    values = []
    for a in argv[argv.index(name) + 1:]:
        if a.startswith("--"):
            break
        values.append(float(a))
    return values


out_path = argv[0]
spreads = options("--spread", [5.0, 10.0, 20.0, 30.0, 45.0, 60.0])
density = option("--density", 30.0)
radius = option("--radius", 0.02)
samples = option("--samples", 64)
quick = "--quick" in argv
# (the engine's tables: 1 - n.v = 0, 1/7 .. 1; the last from just above the cloth)
VIEWS = [max(1.0 - i / 7.0, 0.02) for i in range(8)]
LIGHTS = [0.05 + 0.1 * i for i in range(10)]
PHIS = [0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0]
if quick:
    VIEWS, LIGHTS, PHIS = [1.0, 0.571, 0.143], [0.25, 0.85], [0.0, 180.0]
# The camera looks along x and sees SEEN units across; from just above the cloth that is
# SEEN / n.v along x. A fibre's shadow under the lowest light is 1 / tan = 20 units long, so the
# patch has that much more all round.
SEEN = 4.0
HALF_X = SEEN / (2.0 * min(VIEWS)) + 22.0
HALF_Y = SEEN / 2.0 + 22.0

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = samples
scene.cycles.max_bounces = 64
scene.cycles.diffuse_bounces = 64
scene.cycles.glossy_bounces = 64
scene.cycles.transmission_bounces = 64
scene.cycles.sample_clamp_indirect = 0.0
scene.cycles.use_denoising = False
scene.cycles.use_adaptive_sampling = False
scene.render.use_persistent_data = True
scene.render.resolution_x = scene.render.resolution_y = 16
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "OPEN_EXR"
scene.render.image_settings.color_depth = "32"
scene.view_settings.view_transform = "Raw"
world = bpy.data.worlds.new("black")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
scene.world = world


def diffuse(name, value):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    nodes = material.node_tree.nodes
    nodes.clear()
    shader = nodes.new("ShaderNodeBsdfDiffuse")
    shader.inputs["Color"].default_value = (value, value, value, 1.0)
    out = nodes.new("ShaderNodeOutputMaterial")
    material.node_tree.links.new(shader.outputs["BSDF"], out.inputs["Surface"])
    return material


bpy.ops.mesh.primitive_plane_add(size=1.0)
ground = bpy.context.object
ground.scale = (2.0 * HALF_X + 40.0, 2.0 * HALF_Y + 40.0, 1.0)
ground.data.materials.append(diffuse("ground", 0.0))
def strand(name):
    """A fibre that light also passes through, as wool and cotton do: the renderer's hair model,
    pale and rough. (`--fibre strand`; the default is an opaque white diffuse cylinder.)"""
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    nodes = material.node_tree.nodes
    nodes.clear()
    shader = nodes.new("ShaderNodeBsdfHairPrincipled")
    shader.parametrization = "COLOR"
    shader.inputs["Color"].default_value = (0.9, 0.9, 0.9, 1.0)
    shader.inputs["Roughness"].default_value = 0.5
    shader.inputs["Radial Roughness"].default_value = 0.5
    out = nodes.new("ShaderNodeOutputMaterial")
    material.node_tree.links.new(shader.outputs["BSDF"], out.inputs["Surface"])
    return material


kind = option("--fibre", "diffuse")
white = strand("fibre") if kind == "strand" else diffuse("fibre", 1.0)

camera = bpy.data.cameras.new("camera")
camera.type = "ORTHO"
camera.ortho_scale = SEEN
camera.clip_end = 2000.0
camera_ob = bpy.data.objects.new("camera", camera)
scene.collection.objects.link(camera_ob)
scene.camera = camera_ob
sun = bpy.data.lights.new("sun", "SUN")
sun.energy = 1.0
sun.angle = 0.0
sun_ob = bpy.data.objects.new("sun", sun)
scene.collection.objects.link(sun_ob)


def toward(ob, direction, distance):
    """Place `ob` at `direction` from the origin, its -z pointing back at it."""
    from mathutils import Vector
    d = Vector(direction).normalized()
    ob.location = d * distance
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = d.to_track_quat("Z", "Y")


def fibres(spread_deg):
    rng = np.random.default_rng(7)
    count = int(density * 4.0 * HALF_X * HALF_Y)
    roots = np.zeros((count, 3))
    roots[:, 0] = rng.uniform(-HALF_X, HALF_X, count)
    roots[:, 1] = rng.uniform(-HALF_Y, HALF_Y, count)
    lean = np.minimum(np.abs(rng.normal(0.0, math.radians(spread_deg), count)), math.radians(89.0))
    around = rng.uniform(0.0, 2.0 * math.pi, count)
    tips = roots + np.stack([np.sin(lean) * np.cos(around), np.sin(lean) * np.sin(around), np.cos(lean)], axis=1)
    curves = bpy.data.hair_curves.new("fibres")
    curves.add_curves([2] * count)
    points = np.empty((count * 2, 3), dtype=np.float32)
    points[0::2], points[1::2] = roots, tips
    curves.points.foreach_set("position", points.ravel())
    curves.points.foreach_set("radius", np.full(count * 2, radius, dtype=np.float32))
    curves.materials.append(white)
    ob = bpy.data.objects.new("fibres", curves)
    scene.collection.objects.link(ob)
    return ob, count


tmp = os.path.join(tempfile.mkdtemp(), "fibres.exr")
scene.render.filepath = tmp
result = {"fibres": {"kind": kind, "density": density, "radius": radius, "length": 1.0, "samples": samples}, "spread": {}}
for spread in spreads:
    ob, count = fibres(spread)
    rows = []
    for n_dot_v in VIEWS:
        sin_v = math.sqrt(1.0 - n_dot_v * n_dot_v)
        toward(camera_ob, (sin_v, 0.0, n_dot_v), 500.0)
        lights = []
        for n_dot_l in LIGHTS:
            sin_l = math.sqrt(1.0 - n_dot_l * n_dot_l)
            for phi in PHIS if sin_v > 1e-6 else [0.0]:
                a = math.radians(phi)
                toward(sun_ob, (sin_l * math.cos(a), sin_l * math.sin(a), n_dot_l), 500.0)
                bpy.ops.render.render(write_still=True)
                image = bpy.data.images.load(tmp)
                pixels = np.array(image.pixels[:]).reshape(-1, 4)
                bpy.data.images.remove(image)
                lights.append([n_dot_l, phi, float(pixels[:, :3].mean())])
        rows.append({"n_dot_v": n_dot_v, "lights": lights})
        print(f"FIBRES spread {spread} ({count} fibres) n.v {n_dot_v:.3f}: {len(lights)} lights, "
              f"radiance {min(l[2] for l in lights):.4f} to {max(l[2] for l in lights):.4f}", flush=True)
    result["spread"][str(spread)] = rows
    json.dump(result, open(out_path, "w"))
    bpy.data.objects.remove(ob)
print("FIBRES wrote", out_path)
