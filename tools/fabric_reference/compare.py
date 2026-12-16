"""The fabric reference table: the engine's measured cases against Cycles', by spec.json's tolerances.

    python3 compare.py spec.json reference.json engine.json [--markdown]

Both files are measure.py's --json output of ONE folder each (give the folder's entry with
reference.json#<folder name> when a file holds several). Rows: one per case.
"""
import json
import sys


def load(arg):
    path, _, key = arg.partition("#")
    data = json.load(open(path))
    if key:
        return next(v for k, v in data.items() if k.rstrip("/").endswith(key))
    assert len(data) == 1, f"{path} holds {list(data)}: name one with #<folder>"
    return next(iter(data.values()))


spec = json.load(open(sys.argv[1]))
ref, eng = load(sys.argv[2]), load(sys.argv[3])
failed = 0
print("| case | mean radiance, worst channel (5 %) | pattern contrast (20 %) | width at half height (25 %) | repeat at one tile (0.2) | flicker of the mean (1 %) |")
print("|---|---|---|---|---|---|")
for case in spec["cases"]:
    name = case["name"]
    if name not in ref or name not in eng:
        continue
    r, e = ref[name], eng[name]

    def cell(value, limit, text):
        global failed
        ok = value <= limit
        failed += not ok
        return text if ok else f"**{text} FAIL**"

    mean = max(abs(e["mean"][c] / r["mean"][c] - 1.0) for c in range(3))
    worst = max(range(3), key=lambda c: abs(e["mean"][c] / r["mean"][c] - 1.0))
    row = [name, cell(mean, 0.05, f"{'RGB'[worst]} {100 * (e['mean'][worst] / r['mean'][worst] - 1):+.1f} %")]
    contrast = e["contrast"] / r["contrast"] - 1.0
    row.append(cell(abs(contrast), 0.20, f"{e['contrast']:.3f} against {r['contrast']:.3f} ({100 * contrast:+.0f} %)"))
    if "width_at_half_m" in r:
        width = e["width_at_half_m"] / r["width_at_half_m"] - 1.0
        row.append(cell(abs(width), 0.25, f"{1000 * e['width_at_half_m']:.0f} against {1000 * r['width_at_half_m']:.0f} mm"))
    else:
        row.append("")
    if "autocorrelation_at_one_tile" in e:
        row.append(f"{e['autocorrelation_at_one_tile']:.2f} (reference {r['autocorrelation_at_one_tile']:.2f})")
    else:
        row.append("")
    row.append(cell(e["flicker_of_mean"], 0.01, f"{100 * e['flicker_of_mean']:.2f} % ({100 * e['flicker_per_pixel']:.1f} % pixel by pixel)") if "flicker_of_mean" in e else "")
    print("| " + " | ".join(row) + " |")
print(f"\n{failed} cells failed")
