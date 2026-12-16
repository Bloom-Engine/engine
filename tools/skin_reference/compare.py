"""The Cycles-against-engine table of the skin reference, as Markdown, with each row judged.

    python3 compare.py <cycles raw .json> <cycles calibrated .json> <label>=<engine .json> [...]

The .json files are measure.py's (--json). Cycles "raw" has the spec's albedo as its base colour;
"calibrated" has calibration.json's, at which it reflects the spec's albedo. A row is judged
against both.

Tolerances, fixed before the engine was measured (a row that fails stays in the table):
- shadow edge: the 10 % and 1 % reach within 0.3 mm or 25 % of Cycles', whichever is larger; the
  50 % point within 0.3 mm;
- fins: 2 and 4 mm red within a factor 1.5 of Cycles'; 8 mm under 0.005; green and blue under 0.01
  at 2 mm;
- spheres: the 10 % and 1 % angles within 2 degrees (sphere_nose, 1 cm) and 1.5 (sphere_cheek, 8 cm);
- lit level within 5 %.
thin_gaps has no tolerance: its numbers are shown.
"""

import json
import sys

raw, cal = (json.load(open(p)) for p in sys.argv[1:3])
engines = [(a.split("=", 1)[0], json.load(open(a.split("=", 1)[1]))) for a in sys.argv[3:]]
rows = []


def verdict(ok):
    return "ok" if ok else "**FAIL**"


def judge(name, r, c, values, test):
    """One row: Cycles raw and calibrated, then each engine value with its verdict against both."""
    cells = [name, f"{r:g}", f"{c:g}"]
    for v in values:
        cells.append("n/a" if v is None else f"{v:g} ({verdict(test(v, r))} / {verdict(test(v, c))})")
    rows.append(cells)


def get(d, *path):
    for k in path:
        if d is None:
            return None
        d = d[k] if isinstance(k, int) else d.get(k)
    return d


for ch in "rgb":
    for key, test in (
        ("lit", lambda v, ref: abs(v / ref - 1.0) <= 0.05),
        ("reach_50pct_mm", lambda v, ref: abs(v - ref) <= 0.3),
        ("reach_10pct_mm", lambda v, ref: abs(v - ref) <= max(0.3, 0.25 * abs(ref))),
        ("reach_1pct_mm", lambda v, ref: abs(v - ref) <= max(0.3, 0.25 * abs(ref))),
    ):
        path = ("slab_shadow_edge", ch, key)
        judge(f"slab_shadow_edge {ch} {key}", get(raw, *path), get(cal, *path),
              [get(e, *path) for _, e in engines], test)
for fin, mm in enumerate((2, 4, 8)):
    for c, ch in enumerate("rgb"):
        path = ("fins_backlit", "fins_rgb_over_irradiance", fin, c)
        if mm == 8:
            test = lambda v, ref: v < 0.005
        elif c == 0:
            test = lambda v, ref: ref / 1.5 <= v <= ref * 1.5
        elif mm == 2:
            test = lambda v, ref: v < 0.01
        else:
            continue
        judge(f"fins_backlit {mm} mm {ch}", get(raw, *path), get(cal, *path),
              [get(e, *path) for _, e in engines], test)
for case, tol in (("sphere_nose", 2.0), ("sphere_cheek", 1.5)):
    for ch in "rgb":
        for key in ("deg_at_10pct", "deg_at_1pct"):
            path = (case, ch, key)
            judge(f"{case} {ch} {key}", get(raw, *path), get(cal, *path),
                  [get(e, *path) for _, e in engines], lambda v, ref, tol=tol: abs(v - ref) <= tol)
for i, gap in enumerate(get(raw, "thin_gaps", "gaps") or []):
    for c, ch in enumerate("rgb"):
        path = ("thin_gaps", "gaps", i, "shadow_over_lit_rgb", c)
        rows.append([f"thin_gaps {gap['gap_mm']} mm {ch} (no tolerance)", f"{get(raw, *path):g}", f"{get(cal, *path):g}"]
                    + [f"{get(e, *path):g}" if get(e, *path) is not None else "n/a" for _, e in engines])

head = ["measure", "Cycles raw", "Cycles calibrated"] + [f"{label} (vs raw / vs calibrated)" for label, _ in engines]
print("| " + " | ".join(head) + " |")
print("|" + "---|" * len(head))
for r in rows:
    print("| " + " | ".join(r) + " |")
fails = sum(c.count("FAIL") for r in rows for c in r)
print(f"\n{fails} failed verdicts")
