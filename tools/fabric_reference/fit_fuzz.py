"""Fit the engine's fuzz lobe to measurements such as render_fibres.py makes.

    python3 fit_fuzz.py <measured.json> [--rust]

The lobe (native/shared/shaders/common/fabric_layer.wgsl, fabric_sheen_lobe): a clamped cosine
under a linear transform that depends on the view's angle. With x the cloth's tangent toward the
view and y across it, a light direction l is taken to w = (a * l.x + b * n.l, a * l.y, n.l), and
the radiance for a sun of irradiance 1 is R * a^2 * n.l / (pi * |w|^4). Three numbers per view
angle: a (how wide), b (how far thrown forward), R (how much is reflected in all).

Reads nothing but the measurements. Each view angle starts from a plain cosine lobe (a = 1, b = 0)
and the reflectance the measurements themselves sum to. Prints the fit and its error per roughness;
with --rust, as the table the engine holds.
"""
import json
import math
import sys

import numpy as np
from scipy.optimize import least_squares

# (keyed by whatever the measurement varied: a layer of fibres by the spread of their lean)
file = json.load(open(sys.argv[1]))
what = "spread" if "spread" in file else "roughness"
measured = file[what]


def lobe(params, n_dot_v, lights):
    a, b, reflectance = params
    n_dot_l, phi = lights[:, 0], np.radians(lights[:, 1])
    sin_l = np.sqrt(1.0 - n_dot_l * n_dot_l)
    wx = a * sin_l * np.cos(phi) + b * n_dot_l
    wy = a * sin_l * np.sin(phi)
    len2 = wx * wx + wy * wy + n_dot_l * n_dot_l
    return reflectance * a * a * n_dot_l / (math.pi * len2 * len2)


fits = {}
for roughness, rows in measured.items():
    fit, worst, total, count = [], 0.0, 0.0, 0
    for row in rows:
        lights = np.array(row["lights"])
        radiance = lights[:, 2]
        # (the measurements' own sum over the hemisphere, as the first guess of the reflectance:
        # the grid is even in n.l and in phi, so the mean radiance times pi is that sum)
        start = [1.0, 0.0, max(float(radiance.mean()) * math.pi, 1e-4)]
        # (errors as shares of the view angle's mean radiance: no direction is fitted at the
        # others' cost for being dark)
        scale = max(float(radiance.mean()), 1e-6)
        solved = least_squares(
            lambda p: (lobe(p, row["n_dot_v"], lights) - radiance) / scale,
            start, bounds=([0.02, -4.0, 0.0], [4.0, 4.0, 4.0]))
        error = np.abs(lobe(solved.x, row["n_dot_v"], lights) - radiance) / scale
        fit.append([float(v) for v in solved.x])
        worst = max(worst, float(error.max()))
        total += float(error.sum())
        count += len(error)
    fits[roughness] = fit
    print(f"{what} {roughness}: mean error {100 * total / count:.1f} % of a view angle's mean radiance, "
          f"largest {100 * worst:.0f} %")
    for row, (a, b, reflectance) in zip(rows, fit):
        print(f"    n.v {row['n_dot_v']:.3f}  a {a:.4f}  b {b:+.4f}  R {reflectance:.4f}")

if "--rust" in sys.argv:
    print("// (roughness, then per view angle at 1 - n.v = 0, 1/7 .. 1: a, b, reflectance)")
    for roughness, fit in fits.items():
        cells = ", ".join(f"[{a:.4f}, {b:.4f}, {r:.4f}]" for a, b, r in fit)
        print(f"    ({float(roughness):.1f}, [{cells}]),")
if "--json" in sys.argv:
    json.dump(fits, open(sys.argv[sys.argv.index("--json") + 1], "w"))
