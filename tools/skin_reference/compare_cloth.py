"""The cloth_over_skin cases of the skin reference, Cycles against the engine, as Markdown.

    python3 compare_cloth.py <cycles .json> <label>=<engine .json> [...]

The .json files are measure.py's (--json). Each row is the light on the skin at a distance from the
sheet's edge, over the light far from it (x = 90 mm): the share of a uniform sky still seen. The
half-plane column is that share for a sheet without end, (1 + x / sqrt(x^2 + h^2)) / 2.

Tolerance, fixed before the engine was measured (a row that fails stays in the table): the engine's
worst channel within 0.07 of Cycles with the sun overhead, within 0.15 with the sun at 45 degrees.
"""

import json
import sys


def cases(path):
    j = json.load(open(path))
    return j if isinstance(j, dict) else {c["name"]: c for c in j}


cycles = cases(sys.argv[1])
engines = [(a.split("=", 1)[0], cases(a.split("=", 1)[1])) for a in sys.argv[2:]]
print("| case | x | half-plane | Cycles r g b | " + " | ".join(label for label, _ in engines) + " |")
print("|---|---|---|---|" + "---|" * len(engines))
failed = 0
for name, c in cycles.items():
    if not name.startswith("cloth_over_skin"):
        continue
    tol = 0.15 if "_sun_" in name else 0.07
    for i, row in enumerate(c["seen"]):
        cells = [name, f"{row['heights']:g} h", f"{row['half_plane']:.3f}",
                 " ".join(f"{v:.3f}" for v in row["over_far_rgb"])]
        for _, e in engines:
            got = e[name]["seen"][i]["over_far_rgb"]
            worst = max(abs(a - b) for a, b in zip(got, row["over_far_rgb"]))
            failed += worst > tol
            cells.append(" ".join(f"{v:.3f}" for v in got) + f" ({'ok' if worst <= tol else '**FAIL**'}, {worst:.3f})")
        print("| " + " | ".join(cells) + " |")
print(f"\n{failed} failed verdicts")
