"""Measure a rendered reference case: the numbers spec.json's "measure" entries name.

    blender --background --factory-startup --python measure.py -- spec.json <dir with <case>.exr or .pfm> [--json out.json]

Any linear EXR of the same size and camera can be measured the same way, so the engine's render of a case
(written as EXR) and Cycles' are compared number for number:
- slab_shadow_edge: per channel, where the light falls to 50 %, 10 % and 1 % of the lit level, in mm from
  the geometric shadow edge (positive into the shadow), which the bar's lower face casts. (Taken from
  the bar's middle, as at first, the edge was 1 mm times the sun's tangent off: Cycles' 50 % point read
  -0.55, -1.02, -1.72 mm at 30, 45, 60 degrees from vertical.)
- thin_gaps: on the slab in a thin wall's shadow, at distances along the light from the wall, RGB as a
  fraction of the lit slab: whether a receiver's bias lifts points near their caster out of its shadow;
- fins_backlit: mean RGB at each fin's centre, as a fraction of the sun's irradiance;
- sphere_nose, sphere_cheek: per channel, the arc angle from the terminator (positive on the lit side)
  where the light falls to 10 % and 1 % of its level 30 degrees into the lit side.
"""

import json
import math
import os
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
spec = json.load(open(argv[0]))
folder = argv[1]
out_json = argv[argv.index("--json") + 1] if "--json" in argv else None


def load_pfm(path):
    """A portable float map (the engine's HDR captures): RGB, rows from the bottom up."""
    import struct
    data = open(path, "rb").read()
    parts = data.split(b"\n", 3)
    w, h = (int(t) for t in parts[1].split())
    scale = float(parts[2])
    endian = "<" if scale < 0 else ">"
    floats = struct.unpack(endian + "%df" % (w * h * 3), parts[3][: w * h * 12])
    def at(x, y):
        i = ((h - 1 - y) * w + x) * 3
        return floats[i:i + 3]
    return w, h, at


def load(path):
    if path.endswith(".pfm"):
        return load_pfm(path)
    img = bpy.data.images.load(path)
    w, h = img.size
    px = list(img.pixels)  # rows from the bottom, RGBA floats
    def at(x, y):
        i = ((h - 1 - y) * w + x) * 4
        return px[i:i + 3]
    return w, h, at


def world_to_px(case, w, h, x, y):
    c = case["camera"]
    width = c["plane_width"]
    return (int((x - c["position"][0]) / width * w + w / 2), int(h / 2 - (y - c["position"][1]) / width * h))


def reach(values, level_lit, start, step, frac):
    """Distance in samples from start, walking by step, until the value drops under frac * level_lit."""
    i = start
    while 0 <= i < len(values):
        if values[i] < frac * level_lit:
            return abs(i - start)
        i += step
    return None


results = {}
for case in spec["cases"]:
    path = os.path.join(folder, case["name"] + ".exr")
    if not os.path.exists(path):
        path = path[:-4] + ".pfm"
    if not os.path.exists(path):
        continue
    w, h, at = load(path)
    r = {}
    if case["name"] == "slab_shadow_edge":
        # the shadow of the bar spans x in [x0, x1]: the bar's footprint moved along the sun by its height
        bar = case["geometry"][1]
        d = case["sun"]["direction"]
        # (the edge on the light's side is cast by the bar's lower face)
        shift = -(bar["center"][2] - bar["size"][2] / 2) * d[0] / d[2]
        edge = bar["center"][0] - bar["size"][0] / 2 + shift
        y = h // 2
        mm_per_px = case["camera"]["plane_width"] / w * 1000.0
        ex = world_to_px(case, w, h, edge, 0)[0]
        rows = [[at(x, yy) for x in range(w)] for yy in range(y - 8, y + 8)]
        for ch, name in enumerate("rgb"):
            values = [sum(row[x][ch] for row in rows) / len(rows) for x in range(w)]
            lit = sum(values[: w // 10]) / (w // 10)
            r[name] = {"lit": round(lit, 4)}
            for f in (0.5, 0.1, 0.01):
                x = 0
                while x < w and values[x] >= f * lit:
                    x += 1
                # signed, from the geometric shadow edge: positive into the shadow
                r[name][f"reach_{f * 100:g}pct_mm"] = round((x - ex) * mm_per_px, 3)
    elif case["name"].startswith("cloth_over_skin"):
        m = case["measure"]
        hm = m["sheet_height_m"]
        def val(x):
            px = world_to_px(case, w, h, x, 0.0)
            return [sum(at(px[0] + dx, px[1] + i)[ch] for i in range(-8, 9) for dx in (-1, 0, 1)) / 51 for ch in range(3)]
        far = val(m["far_x_m"])
        half_plane = lambda x: 0.5 * (1.0 + x / math.hypot(x, hm))
        r["seen"] = [
            {
                "heights": k,
                "over_far_rgb": [round(v / max(f, 1e-9), 4) for v, f in zip(val(k * hm), far)],
                "half_plane": round(half_plane(k * hm) / half_plane(m["far_x_m"]), 4),
            }
            for k in m["at_heights"]
        ]
    elif case["name"] == "fins_backlit":
        half = case["measure"]["region_half_m"]
        irr = case["sun"]["irradiance_w_m2"]
        fins = []
        for (cx, cy) in case["measure"]["regions"]:
            x0, y0 = world_to_px(case, w, h, cx - half, cy + half)
            x1, y1 = world_to_px(case, w, h, cx + half, cy - half)
            acc = [0.0, 0.0, 0.0]
            n = 0
            for yy in range(y0, y1):
                for xx in range(x0, x1):
                    p = at(xx, yy)
                    acc = [a + b for a, b in zip(acc, p)]
                    n += 1
            fins.append([round(a / n / irr * math.pi, 5) for a in acc])
        r["fins_rgb_over_irradiance"] = fins
    elif case["name"] == "thin_gaps":
        face = case["geometry"][1]["center"][0] + case["geometry"][1]["size"][0] / 2
        lit_px = world_to_px(case, w, h, 0.026, 0.0)
        lit = [sum(at(lit_px[0], lit_px[1] + i)[ch] for i in range(-5, 6)) / 11 for ch in range(3)]
        gaps = []
        for d in case["measure"]["gaps_mm"]:
            px = world_to_px(case, w, h, face + d / 1000.0 / math.sqrt(2.0), 0.0)
            vals = [sum(at(px[0], px[1] + i)[ch] for i in range(-5, 6)) / 11 for ch in range(3)]
            gaps.append({"gap_mm": d, "shadow_over_lit_rgb": [round(vals[c] / max(lit[c], 1e-9), 4) for c in range(3)]})
        r["gaps"] = gaps
    elif case["name"].startswith("sphere_"):
        g = case["geometry"][0]
        px0, py = world_to_px(case, w, h, g["center"][0], g["center"][1])
        rpx = g["radius"] / case["camera"]["plane_width"] * w
        for ch, name in enumerate("rgb"):
            def val(deg):
                x = px0 + rpx * math.sin(math.radians(deg))
                return sum(at(min(w - 1, max(0, int(round(x)))), yy)[ch] for yy in range(py - 2, py + 3)) / 5
            ref = val(30.0)
            r[name] = {}
            for f in (0.1, 0.01):
                deg = 30.0
                while deg > -89.0 and val(deg) > f * ref:
                    deg -= 0.1
                r[name][f"deg_at_{f * 100:g}pct"] = round(deg, 1)
    results[case["name"]] = r

print(json.dumps(results, indent=2))
if out_json:
    json.dump(results, open(out_json, "w"), indent=2)
