"""Measure fabric reference pictures: Cycles' (.exr) or the engine's (.pfm), same cases, same camera.

    blender --background --factory-startup --python measure.py -- spec.json <dir> [<dir> ...] [--json out.json]
        [--fabric <prefix>.json]

(--fabric: another fabric than the spec's: its own tile.)

(Blender only because it reads EXR; a folder of .pfm files needs no Blender: python3 measure.py spec.json <dir>.)

Per case: the mean radiance of the measured region, per channel; the pattern contrast (standard deviation
over mean of the region's luminance, for the cylinder after each column is divided by its own mean, which
takes the shading across the cylinder out); the autocorrelation of the pattern at one tile's distance
along u; and for the cylinder the light by the angle of its cloth: the mean luminance of each
ten degrees, from 60 to the left of the line facing the camera to 60 to its right. (Before, the width
at half height of the profile across it: that is still written down and no longer judged. The light of
cloth under one sun climbs slowly over the whole cylinder, so where the profile crosses half its
maximum hangs on the few columns at the limb that set the maximum.)
"""
import json
import math
import os
import sys

import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
spec = json.load(open(argv[0]))
out_path = argv[argv.index("--json") + 1] if "--json" in argv else None
dirs = [a for a in argv[1:] if os.path.isdir(a)]
tile_m = spec["fabric"]["tile_m"]
if "--fabric" in argv:
    tile_m = json.load(open(argv[argv.index("--fabric") + 1]))["tile_mm"] / 1000.0
half_fov = math.radians(spec["camera"]["fov_y_deg"]) / 2.0


def read(path):
    if path.endswith(".pfm"):
        with open(path, "rb") as f:
            kind = f.readline().strip()
            w, h = map(int, f.readline().split())
            scale = float(f.readline())
            a = np.frombuffer(f.read(), "<f4" if scale < 0 else ">f4").reshape(h, w, 3 if kind == b"PF" else 1)
        return a.astype(np.float64)[:, :, :3]  # rows from the bottom, as Blender's
    import bpy
    im = bpy.data.images.load(path)
    w, h = im.size
    a = np.array(im.pixels[:], dtype=np.float64).reshape(h, w, 4)[:, :, :3]
    bpy.data.images.remove(im)
    return a


def lum_all(a, y0, nv):
    return (a[y0:y0 + nv] @ np.array([0.2126, 0.7152, 0.0722])).mean(axis=0)


def cloth_angles(case, w):
    """The angle of the cloth at each column of the picture, in degrees from the line that faces the
    camera, nan beside the cylinder: where the column's ray meets it."""
    r, d = spec["patch"]["cylinder"]["radius_m"], case["camera_distance_m"]
    t = ((np.arange(w) + 0.5) / w * 2.0 - 1.0) * math.tan(half_fov)
    # the camera at (0, d), the axis at (0, -r): |(s t, d - s) - (0, -r)| = r
    a, b, c = t * t + 1.0, -2.0 * (d + r), (d + r) ** 2 - r * r
    under = b * b - 4.0 * a * c
    s = np.where(under >= 0.0, (-b - np.sqrt(np.maximum(under, 0.0))) / (2.0 * a), np.nan)
    return np.degrees(np.arctan2(s * t, d - s + r))


def measure(case, a):
    h, w, _ = a.shape
    span = 2.0 * case["camera_distance_m"] * math.tan(half_fov)  # metres across the picture
    px_per_m = w / span
    want_u = 0.3 if case["patch"] == "flat" else 2.0 * spec["patch"]["cylinder"]["radius_m"]
    nu, nv = min(w, int(want_u * px_per_m)), min(h, int(0.3 * px_per_m))
    x0, y0 = (w - nu) // 2, (h - nv) // 2
    region = a[y0:y0 + nv, x0:x0 + nu]
    lum = region @ np.array([0.2126, 0.7152, 0.0722])
    result = {"mean": [float(v) for v in region.mean(axis=(0, 1))], "px_per_tile": tile_m * px_per_m}
    pattern = lum
    if case["patch"] == "cylinder":
        profile = lum.mean(axis=0)
        # (without the outer twentieth of the diameter each side: the last columns hold the
        # background and the limb's own spike, and one such column would set the height)
        edge = max(1, nu // 20)
        inner = profile[edge:nu - edge]
        result["width_at_half_m"] = float((inner >= 0.5 * inner.max()).sum() / px_per_m)
        angle = cloth_angles(case, w)
        columns = lum_all(a, y0, nv)
        result["light_by_angle"] = {
            str(lo): float(columns[(angle >= lo) & (angle < lo + 10)].mean())
            for lo in range(-60, 60, 10) if ((angle >= lo) & (angle < lo + 10)).any()}
        # (the middle half of the width: at the limbs a column is a few texels of grazing cloth)
        q = nu // 4
        pattern = (lum / np.maximum(profile, 1e-9))[:, q:nu - q]
    result["contrast"] = float(pattern.std() / pattern.mean())
    shift = int(round(tile_m * px_per_m))
    if 2 <= shift < pattern.shape[1] // 2:
        p = pattern - pattern.mean()
        result["autocorrelation_at_one_tile"] = float((p[:, shift:] * p[:, :-shift]).mean() / p.var())
    return result


results = {}
for d in dirs:
    results[d] = {}
    for case in spec["cases"]:
        for ext in (".exr", ".pfm"):
            path = os.path.join(d, case["name"] + ext)
            if os.path.exists(path):
                results[d][case["name"]] = measure(case, read(path))
                pan = os.path.join(d, case["name"] + "_pan" + ext)
                if os.path.exists(pan):
                    # one frame of a slow pan later: the region's mean, and pixel by pixel
                    a, b = read(path), read(pan)
                    r = results[d][case["name"]]
                    h, w, _ = a.shape
                    q = slice(h // 4, 3 * h // 4), slice(w // 4, 3 * w // 4)
                    if case["patch"] == "cylinder":
                        # (the middle half of the cylinder's width: the cloth moves under a region
                        # that stands still, and at its full width the limb and the background
                        # would move in and out of it)
                        half = int(spec["patch"]["cylinder"]["radius_m"] * w / (2.0 * case["camera_distance_m"] * math.tan(half_fov)) / 2)
                        q = slice(h // 4, 3 * h // 4), slice(w // 2 - half, w // 2 + half)
                    r["flicker_of_mean"] = abs(float(b[q][:, :, 1].mean() / a[q][:, :, 1].mean()) - 1.0)
                    r["flicker_per_pixel"] = float(np.abs(a[q] - b[q]).mean() / a[q].mean())
for d, cases in results.items():
    print("==", os.path.basename(os.path.normpath(d)))
    for name, r in cases.items():
        mean = " ".join(f"{v:.4f}" for v in r["mean"])
        extra = "".join(f"  {k} {r[k]:.4f}" for k in ("width_at_half_m", "autocorrelation_at_one_tile", "flicker_of_mean", "flicker_per_pixel") if k in r)
        print(f"{name:22s} mean {mean}  contrast {r['contrast']:.4f}  px/tile {r['px_per_tile']:.0f}{extra}")
if out_path:
    json.dump(results, open(out_path, "w"), indent=1)
