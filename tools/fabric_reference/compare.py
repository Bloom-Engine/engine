"""The fabric reference table: the engine's measured cases against Cycles', by spec.json's tolerances.

    python3 compare.py spec.json reference.json engine.json [relief.json]

Both files are measure.py's --json output of ONE folder each (give the folder's entry with
reference.json#<folder name> when a file holds several). Rows: one per case.

relief.json: the same fabric path traced as true relief (render_cycles.py --displaced). For the cases it
holds (0.3 m: farther off the relief is cut coarser than a yarn) it judges the mean and the light by
angle, and the smooth reference's figure is written beside it. The smooth one carries the maps on a
plane and does not shade the reflection between the yarns, which under a low sun makes it too bright.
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
relief = load(sys.argv[4]) if len(sys.argv) > 4 else {}
failed = 0
print("| case | mean radiance, worst channel (5 %) | pattern contrast (20 %) | light by angle, worst ten degrees (10 %) | repeat at one tile (0.2) | flicker of the mean (1 %) |")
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

    light = relief.get(name, r)

    def worst_channel(of):
        c = max(range(3), key=lambda c: abs(e["mean"][c] / of["mean"][c] - 1.0))
        return "RGB"[c], e["mean"][c] / of["mean"][c] - 1.0

    def worst_angle(of):
        off = {a: e["light_by_angle"][a] / v - 1.0 for a, v in of["light_by_angle"].items() if a in e["light_by_angle"]}
        a = max(off, key=lambda a: abs(off[a]))
        return int(a), off[a]

    channel, off = worst_channel(light)
    text = f"{channel} {100 * off:+.1f} %"
    if light is not r:
        text += f" (smooth: {100 * worst_channel(r)[1]:+.1f} %)"
    row = [name, cell(abs(off), 0.05, text)]
    contrast = e["contrast"] / r["contrast"] - 1.0
    row.append(cell(abs(contrast), 0.20, f"{e['contrast']:.3f} against {r['contrast']:.3f} ({100 * contrast:+.0f} %)"))
    if "light_by_angle" in r:
        at, off = worst_angle(light)
        text = f"{100 * off:+.1f} % at {at} to {at + 10} degrees"
        if light is not r:
            text += f" (smooth: {100 * worst_angle(r)[1]:+.1f} %)"
        row.append(cell(abs(off), 0.10, text))
    else:
        row.append("")
    if "autocorrelation_at_one_tile" in e:
        row.append(f"{e['autocorrelation_at_one_tile']:.2f} (reference {r['autocorrelation_at_one_tile']:.2f})")
    else:
        row.append("")
    row.append(cell(e["flicker_of_mean"], 0.01, f"{100 * e['flicker_of_mean']:.2f} % ({100 * e['flicker_per_pixel']:.1f} % pixel by pixel)") if "flicker_of_mean" in e else "")
    print("| " + " | ".join(row) + " |")
print(f"\n{failed} cells failed")
