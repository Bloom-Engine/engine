"""Find the base colour at which Cycles' random-walk skin reflects the spec's albedo.

    blender --background --factory-startup --python calibrate_cycles.py -- spec.json <workdir> [--samples N]

Why: with subsurface weight 1, Cycles' Principled BSDF reflects less than its base colour (the
specular layer and the walk's own losses), by a share that differs per channel. The engine takes a
material's albedo as its diffuse reflectance, which is what a photographed albedo map is, so a
comparison of lit levels needs Cycles to reflect the same.

How: a plain lit skin slab under the spec's 45 degree sun, no occluder (not one of the measured
cases), rendered grey at a ladder of base colours; the diffuse reflectance at each is the centre's
radiance times pi over the irradiance on the slab. For each channel of spec.skin.albedo_linear the
base colour that reflects it is read off the ladder by linear interpolation. Reflectance depends on
the base colour and the IOR only, not on the radius (a slab has no scale), so one grey ladder serves
the three channels.

Writes tools/skin_reference/calibration.json beside spec.json: the ladder as measured, the
calibrated base colour, and the reflectance of the uncalibrated base colour. render_cycles.py
--calibrated uses it.
"""

import json
import math
import os
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
spec_path, workdir = argv[0], argv[1]
samples = int(argv[argv.index("--samples") + 1]) if "--samples" in argv else 1024
spec = json.load(open(spec_path))
os.makedirs(workdir, exist_ok=True)

LADDER = [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 1.00]
SUN = [-0.70710678, 0.0, 0.70710678]
IRRADIANCE = 3.0
here = os.path.dirname(os.path.abspath(__file__))


def reflectance(base):
    variant = dict(spec)
    variant["image"] = dict(spec["image"], width=64, height=64, samples=samples)
    variant["skin"] = dict(spec["skin"], albedo_linear=[base, base, base])
    variant["cases"] = [{
        "name": "lit_patch",
        "geometry": [{"kind": "box", "material": "skin", "center": [0, 0, -0.01], "size": [0.2, 0.2, 0.02]}],
        "sun": {"direction": SUN, "angular_diameter_deg": 0.0, "irradiance_w_m2": IRRADIANCE},
        "camera": {"kind": "perspective", "position": [0.0, 0.0, 4.0], "look_at": [0, 0, 0], "up": [0, 1, 0],
                   "fov_deg": 0.859421, "plane_width": 0.06},
    }]
    path = os.path.join(workdir, "ladder_spec.json")
    json.dump(variant, open(path, "w"))
    sys.argv = ["blender", "--", path, workdir]
    exec(compile(open(os.path.join(here, "render_cycles.py")).read(), "render_cycles.py", "exec"), {"__name__": "__main__"})
    img = bpy.data.images.load(os.path.join(workdir, "lit_patch.exr"))
    w, h = img.size
    px = list(img.pixels)
    acc, n = [0.0, 0.0, 0.0], 0
    for y in range(h // 4, 3 * h // 4):
        for x in range(w // 4, 3 * w // 4):
            i = (y * w + x) * 4
            for c in range(3):
                acc[c] += px[i + c]
            n += 1
    bpy.data.images.remove(img)
    on_slab = IRRADIANCE * SUN[2]
    # (grey in, so the three channels are three samples of one number)
    return sum(a / n for a in acc) / 3.0 * math.pi / on_slab


ladder = [(b, reflectance(b)) for b in LADDER]


def interpolate(points, x):
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    raise SystemExit(f"{x} is outside the ladder {points[0][0]}..{points[-1][0]}")


albedo = spec["skin"]["albedo_linear"]
by_reflectance = [(r, b) for b, r in ladder]
out = {
    "about": "calibrate_cycles.py: the base colour at which Cycles' random-walk skin reflects spec.skin.albedo_linear "
             "(a lit slab under the 45 degree sun, read from a grey ladder by linear interpolation).",
    "samples": samples,
    "ladder_base_colour_to_reflectance": [[b, round(r, 5)] for b, r in ladder],
    "albedo_linear": albedo,
    "uncalibrated_reflectance": [round(interpolate(ladder, a), 5) for a in albedo],
    "calibrated_base_colour": [round(interpolate(by_reflectance, a), 5) for a in albedo],
}
json.dump(out, open(os.path.join(here, "calibration.json"), "w"), indent=2)
print(json.dumps(out, indent=2))
