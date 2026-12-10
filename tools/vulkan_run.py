#!/usr/bin/env python3
"""Bloom's Vulkan backend against wgpu's on this computer: golden frames, the validation layer, frame times.

    python3 tools/vulkan_run.py            everything, about 40 minutes; writes vulkan-results-<host>.zip
    python3 tools/vulkan_run.py --quick    two golden tests and 60 frames, to see that it works

Run from a checkout of the branch, nothing else using the GPU. Send back the one .zip it names at the end.
docs/vulkan-run-sheet.md says what must be installed and what the answers settle."""
import json, os, platform, re, shutil, statistics, subprocess, sys, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHARED = ROOT / "native" / "shared"
PERF = ROOT / "tools" / "render-perf"
OUT = ROOT / "vulkan-results"
QUICK = "--quick" in sys.argv
EXE = ".exe" if os.name == "nt" else ""
NATIVE = ["--features", "vulkan-backend"]
# A Mac has Vulkan only over MoltenVK, and wgpu needs a feature for that: BLOOM_RUN_WGPU_FEATURES=vulkan-reference.
WGPU = ["--features", os.environ["BLOOM_RUN_WGPU_FEATURES"]] if os.environ.get("BLOOM_RUN_WGPU_FEATURES") else []
WORKLOADS = ["static-ultra", "visibility-layered-overdraw", "material-draws"]
VALIDATION = {"WGPU_VALIDATION": "1", "WGPU_DEBUG": "1"}
notes = []


def run(args, cwd, log, env=None):
    """Runs to the end whatever happens: a failure is a result to send back."""
    full = dict(os.environ, WGPU_BACKEND="vulkan", **(env or {}))
    if os.name == "nt":
        full.setdefault("INTERPROCEDURAL_OPTIMIZATION", "OFF")
    print("  ", " ".join(args), flush=True)
    with open(OUT / log, "w", errors="replace") as out:
        code = subprocess.run(args, cwd=cwd, env=full, stdout=out, stderr=subprocess.STDOUT).returncode
    if code:
        notes.append(f"{log}: exit {code}")
    return code


def text(args):
    try:
        return subprocess.run(args, capture_output=True, text=True, errors="replace").stdout
    except OSError as error:
        return f"{args[0]}: {error}\n"


def tail(log, pattern):
    lines = [l for l in (OUT / log).read_text(errors="replace").splitlines() if re.search(pattern, l)]
    return lines[-1] if lines else "(no such line)"


def goldens(name, features, env=None, threads="2"):
    frames = OUT / "frames" / name
    frames.mkdir(parents=True, exist_ok=True)
    args = ["cargo", "test", "--release", *features, "--test", "golden_render", "--"]
    args += ["golden_shapes_2d", "golden_lit_primitives_3d"] if QUICK else []
    args += [f"--test-threads={threads}", "--nocapture"]
    run(args, SHARED, f"golden-{name}.log", dict(env or {}, BLOOM_FRAME_DUMP_DIR=str(frames)))
    print("     ", tail(f"golden-{name}.log", r"^test result"))
    return frames


def bytes_compare(a, n, b):
    """Without numpy and Pillow: frames compared as files. The same picture is the same file, since one encoder
    wrote both; a frame that differs is only named, not measured."""
    def files(folder):
        return {frame.name: frame.read_bytes() for frame in folder.glob("*.png")}
    a, n, b = files(a), files(n), files(b)
    noisy = sorted(k for k in a if k in n and a[k] != n[k] and k in b and a[k] != b[k])
    bad = sorted(k for k in a if k in n and a[k] != n[k] and k not in noisy)
    missing = sorted(set(a) ^ set(n))
    same = sum(1 for k in a if k in n and a[k] == n[k])
    lines = [f"{len(a)} frames before, {len(n)} after; {same} bit-identical, {len(noisy)} differ but also differ "
             f"between runs of the same build, {len(bad)} differ, {len(missing)} missing on one side"
             " (compared as files: numpy or Pillow is not installed)"]
    lines += [f"  unstable  {k}" for k in noisy] + [f"  DIFFERS   {k}" for k in bad]
    lines += [f"  MISSING   {k}" for k in missing]
    return "\n".join(lines) + "\n"


def messages(name):
    """How many validation messages of each kind a log has."""
    log = (OUT / f"golden-{name}.log").read_text(errors="replace")
    kinds = {}
    for kind in re.findall(r"VUID-[A-Za-z0-9_-]+|UNASSIGNED-[A-Za-z0-9_-]+|WARNING-[A-Za-z0-9_-]+", log):
        kinds[kind] = kinds.get(kind, 0) + 1
    kinds.pop("VUID-StandaloneSpirv-None-10684", None)
    hidden = re.findall(r"gpu validation: (\d+) messages of VUID-StandaloneSpirv-None-10684", log)
    lines = [f"{count:8} {kind}" for kind, count in sorted(kinds.items())]
    lines.append(f"{sum(map(int, hidden)):8} VUID-StandaloneSpirv-None-10684, counted and not shown (native only)")
    (OUT / f"validation-{name}.txt").write_text("\n".join(lines) + "\n")
    return lines


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    about = [f"commit {text(['git', '-C', str(ROOT), 'rev-parse', 'HEAD']).strip()}",
             f"changed files {len(text(['git', '-C', str(ROOT), 'status', '--short']).splitlines())}",
             text(["rustc", "--version"]).strip(), platform.platform(), "quick" if QUICK else "full"]
    (OUT / "about.txt").write_text("\n".join(about) + "\n")
    (OUT / "vulkaninfo.txt").write_text(text(["vulkaninfo", "--summary"]))

    print("1. golden frames: wgpu's Vulkan twice, Bloom's Vulkan once")
    a = goldens("wgpu-a", WGPU)
    print("     ", tail("golden-wgpu-a.log", r"golden adapter"))
    b = goldens("wgpu-b", WGPU)
    n = goldens("native", NATIVE)
    print("     ", tail("golden-native.log", r"golden adapter"))
    compare = text([sys.executable, str(ROOT / "tools" / "compare_frames.py"), str(a), str(n), "--noise", str(b)])
    if not re.match(r"\d+ frames before", compare):
        compare = bytes_compare(a, n, b)
    (OUT / "compare.txt").write_text(compare)
    print("     ", compare.splitlines()[0])

    print("2. the same with the validation layer")
    goldens("wgpu-validation", WGPU, VALIDATION, "1")
    goldens("native-validation", NATIVE, VALIDATION, "1")
    for name in ("wgpu-validation", "native-validation"):
        print("     ", name)
        for line in messages(name):
            print("       ", line)

    print("3. frame times, the two builds in turn")
    binaries = {}
    for name, features in (("wgpu", WGPU), ("native", NATIVE)):
        run(["cargo", "build", "--release", *features], PERF, f"perf-build-{name}.log")
        built = PERF / "target" / "release" / f"bloom-render-perf{EXE}"
        if built.exists():
            binaries[name] = shutil.copy(built, OUT / f"perf-{name}{EXE}")
    frames, rounds = ("60", 1) if QUICK else ("300", 3)
    times = {}
    for round in range(rounds):
        for workload in WORKLOADS:
            # wgpu held to the lower tier, Bloom's backend, wgpu as it picks: the report names each one's tier.
            for name, binary, env in (("wgpu-modern", "wgpu", {"BLOOM_FORCE_RENDER_TIER": "modern"}),
                                      ("native", "native", {}), ("wgpu-as-picked", "wgpu", {})):
                if binary not in binaries:
                    continue
                report = OUT / f"perf-{name}-{workload}-{round}.json"
                run([str(binaries[binary]), "--workload", workload, "--width", "1280", "--height", "720",
                     "--warmup", "120", "--frames", frames, "--out", str(report)], ROOT,
                    f"perf-{name}-{workload}-{round}.log", env)
                if report.exists():
                    data = json.loads(report.read_text())
                    tier = data["adapter"].get("capability_tier", "?")
                    times.setdefault((workload, name, tier), []).append(data["cpu_end_frame_ms"]["p50"])
    table = [f"{w:28} {n:15} tier {t:9} end_frame p50 {statistics.median(v):8.3f} ms  rounds {v}"
             for (w, n, t), v in times.items()]
    (OUT / "perf.txt").write_text("\n".join(table) + "\n")
    print("\n".join("      " + line for line in table))

    for binary in binaries.values():
        os.remove(binary)
    # The frames are large: only those that differ go back, from each run.
    named = set(re.findall(r"^\s+(?:differs?|unstable|missing)\S*\s+(\S+\.png)", compare, re.M | re.I))
    for folder in (a, b, n):
        for frame in folder.glob("*.png"):
            if frame.name not in named:
                frame.unlink()
    (OUT / "notes.txt").write_text("\n".join(notes) + "\n")
    packed = ROOT / f"vulkan-results-{platform.node() or 'computer'}.zip"
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as out:
        for file in sorted(OUT.rglob("*")):
            if file.is_file():
                out.write(file, file.relative_to(ROOT))
    print(f"\nSend back: {packed}  ({packed.stat().st_size >> 20} MB)")
    if notes:
        print("Commands that did not exit with 0 (expected for the golden runs if a test fails):")
        print("\n".join("  " + note for note in notes))


main()
