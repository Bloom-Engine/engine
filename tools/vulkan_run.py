#!/usr/bin/env python3
"""Bloom's Vulkan backend on this computer: golden frames against the stored pictures, the validation layer, frame times.

    python3 tools/vulkan_run.py --first    Bloom's backend alone: one golden test and three frames of render-perf.
                                           Under a minute once it is built; says "first pass" or the first error
    python3 tools/vulkan_run.py --quick    two golden tests and 60 frames, to see that it all works
    python3 tools/vulkan_run.py            everything, about 40 minutes; writes vulkan-results-<system>.zip

Run from a checkout of the branch, nothing else using the GPU. Send back the one .zip it names at the end.
docs/vulkan-run-sheet.md says what must be installed and what the answers settle.

The golden tests compare with the pictures stored in native/shared/tests/golden/, through the gate in
tests/golden_render.rs that every backend is held to. wgpu, the second backend this compared with, is being
removed (issue 402)."""
import builtins, json, os, platform, re, shutil, statistics, subprocess, sys, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHARED = ROOT / "native" / "shared"
PERF = ROOT / "tools" / "render-perf"
OUT = ROOT / "vulkan-results"
QUICK = "--quick" in sys.argv
FIRST = "--first" in sys.argv
EXE = ".exe" if os.name == "nt" else ""
NATIVE = ["--features", "vulkan-backend"]
WORKLOADS = ["static-ultra", "visibility-layered-overdraw", "material-draws"]
VALIDATION = {"BGPU_VALIDATION": "1", "BGPU_DEBUG": "1"}
notes = []
# What a run could not prove at all (no adapter, nothing drawn, no validation layer): said in one
# wording at the end ("KIT PROVED NOTHING: <why>"), and the tool then exits with 2. A person running this elsewhere must not
# have to know where to look.
nothing = []


def private():
    """What the results must not carry, since they are attached to public issues: where the checkout and the
    home folder are, the user's name and the computer's. Longest first, in both spellings of a path."""
    found = []
    for value, stands in ((str(ROOT), "<checkout>"), (str(Path.home()), "<home>")):
        for spelling in {value, value.replace("\\", "/"), value.replace("\\", "\\\\")}:
            found.append((spelling, stands))
    for value, stands in ((Path.home().name, "<user>"), (platform.node(), "<computer>"),
                          (platform.node().split(".")[0], "<computer>")):
        if len(value) >= 3:
            found.append((value, stands))
    return sorted(set(found), key=lambda pair: -len(pair[0]))


PRIVATE = private()


def plain(content):
    for value, stands in PRIVATE:
        content = re.sub(re.escape(value), lambda _: stands, content, flags=re.IGNORECASE)
    return content


def print(*args, **options):
    """Everything said on screen may be pasted into an issue too."""
    builtins.print(*(plain(str(arg)) for arg in args), **options)


def run(args, cwd, log, env=None):
    """Runs to the end whatever happens: a failure is a result to send back."""
    full = dict(os.environ, BGPU_BACKEND="vulkan", **(env or {}))
    if os.name == "nt":
        full.setdefault("INTERPROCEDURAL_OPTIMIZATION", "OFF")
    print("  ", " ".join(args), flush=True)
    with open(OUT / log, "w", encoding="utf-8", errors="replace") as out:
        code = subprocess.run(args, cwd=cwd, env=full, stdout=out, stderr=subprocess.STDOUT).returncode
    if code:
        notes.append(f"{log}: exit {code}")
    return code


def text(args):
    try:
        return subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
    except OSError as error:
        return f"{args[0]}: {error}\n"


def read(log):
    return (OUT / log).read_text(encoding="utf-8", errors="replace")


def write(name, content):
    (OUT / name).write_text(content, encoding="utf-8")


def tail(log, pattern):
    lines = [l for l in read(log).splitlines() if re.search(pattern, l)]
    return lines[-1] if lines else "(no such line)"


def goldens(name, features, env=None, threads="2"):
    frames = OUT / "frames" / name
    frames.mkdir(parents=True, exist_ok=True)
    args = ["cargo", "test", "--release", *features, "--test", "golden_render", "--"]
    args += ["golden_shapes_2d", "golden_lit_primitives_3d"] if QUICK else []
    args += [f"--test-threads={threads}", "--nocapture"]
    run(args, SHARED, f"golden-{name}.log", dict(env or {}, BLOOM_FRAME_DUMP_DIR=str(frames)))
    print("     ", tail(f"golden-{name}.log", r"^test result"))
    log = read(f"golden-{name}.log")
    if "golden adapter:" not in log:
        nothing.append(f"golden-{name}: no adapter line, so no test drew anything")
    elif not any(frames.iterdir()):
        nothing.append(f"golden-{name}: no frame was written")
    if "BGPU_VALIDATION" in (env or {}) and "bloom vulkan: validation layer on" not in log:
        nothing.append(f"golden-{name}: the validation layer was not on, so its silence means nothing")
    return frames


def messages(name):
    """How many validation messages of each kind a log has."""
    log = read(f"golden-{name}.log")
    kinds = {}
    for kind in re.findall(r"VUID-[A-Za-z0-9_-]+|UNASSIGNED-[A-Za-z0-9_-]+|WARNING-[A-Za-z0-9_-]+", log):
        kinds[kind] = kinds.get(kind, 0) + 1
    # Synchronization validation names no VUID in the text the callbacks print: its kind is in the sentence.
    for kind in re.findall(r"\b([A-Z]+(?:_[A-Z]+)*) hazard detected", log):
        kinds[f"SYNC-HAZARD-{kind}"] = kinds.get(f"SYNC-HAZARD-{kind}", 0) + 1
    kinds.pop("VUID-StandaloneSpirv-None-10684", None)
    hidden = re.findall(r"gpu validation: (\d+) messages of VUID-StandaloneSpirv-None-10684", log)
    lines = [f"{count:8} {kind}" for kind, count in sorted(kinds.items())]
    lines.append(f"{sum(map(int, hidden)):8} VUID-StandaloneSpirv-None-10684, counted and not shown")
    write(f"validation-{name}.txt", "\n".join(lines) + "\n")
    return lines


def pack():
    """One file to send back. Named by the system, not by the computer."""
    write("notes.txt", "\n".join(notes) + "\n")
    for file in OUT.rglob("*"):
        if file.is_file() and file.suffix != ".png":
            content = file.read_text(encoding="utf-8", errors="replace")
            if plain(content) != content:
                file.write_text(plain(content), encoding="utf-8")
    kind = "-first" if FIRST else "-quick" if QUICK else ""
    packed = ROOT / f"vulkan-results-{platform.system().lower() or 'computer'}{kind}.zip"
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as out:
        for file in sorted(OUT.rglob("*")):
            if file.is_file():
                out.write(file, file.relative_to(ROOT))
    print(f"\nSend back: {packed}  ({packed.stat().st_size >> 10} KB)")


def first():
    """Bloom's backend alone, as little as shows that it draws: the first pass or the first error, on screen."""
    print("Building (the long part, the first time: 10 to 20 minutes) ...")
    test = ["cargo", "test", "--release", *NATIVE, "--test", "golden_render"]
    if run([*test, "--no-run"], SHARED, "first-build-test.log"):
        return failed("first-build-test.log", "the build of the golden tests")
    built = run(["cargo", "build", "--release", *NATIVE], PERF, "first-build-perf.log") == 0

    print("1. one golden test on Bloom's backend, validation layer on")
    code = run([*test, "--", "golden_lit_primitives_3d", "--exact", "--nocapture"], SHARED, "first-golden.log",
               VALIDATION)
    log = read("first-golden.log")
    print("     ", tail("first-golden.log", r"^golden adapter:"))
    said = [l for l in log.splitlines() if "gpu validation:" in l and "were not shown" not in l]
    print(f"      validation layer: {len(said)} lines" + ("" if said else " (silent, or not installed: see the sheet)"))
    for line in said[:5]:
        print("       ", line[:300])
    if code:
        # The test compares with a picture stored in the repository, made on another GPU.
        stored = "mean" in log and "golden" in log and "panicked" in log and "gpu:" not in log
        if stored and re.search(r"differs|mismatch|tolerance", log, re.I):
            print("      It drew, and the picture is not the stored one within the tolerance (the full run says for")
            print("      which tests). The pictures were made on other GPUs: the frame it drew is in the results.")
        else:
            return failed("first-golden.log", "the golden test")
    else:
        print("      first pass: the golden test drew its picture")

    print("2. render-perf on Bloom's backend: one frame to warm up, two counted (its least)")
    binary = PERF / "target" / "release" / f"bloom-render-perf{EXE}"
    if not built or not binary.exists():
        return failed("first-build-perf.log", "the build of render-perf")
    report = OUT / "first-perf.json"
    code = run([str(binary), "--workload", "static-ultra", "--width", "1280", "--height", "720", "--warmup", "1",
                "--frames", "2", "--out", str(report)], ROOT, "first-perf.log")
    if code or not report.exists():
        return failed("first-perf.log", "render-perf")
    data = json.loads(report.read_text(encoding="utf-8"))
    print(f"      first pass: three frames, tier {data['adapter'].get('capability_tier', '?')}")
    print("\nBoth ran. Next: python3 tools/vulkan_run.py --quick")
    pack()


def failed(log, what):
    """The first lines that say why, on screen; the whole log goes back in the file."""
    lines = read(log).splitlines()
    why = [l for l in lines if re.search(r"panicked|^error|gpu: |gpu validation: ERROR|FATAL|Segmentation|exception|"
                                         r"not found|No such file|LINK :|cannot find", l)]
    print(f"\n*** first error, in {what} ({log}):")
    for line in (why[:8] or lines[-12:]):
        print("   ", line[:400])
    pack()


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    about = [f"commit {text(['git', '-C', str(ROOT), 'rev-parse', 'HEAD']).strip()}",
             f"changed files {len(text(['git', '-C', str(ROOT), 'status', '--short']).splitlines())}",
             text(["rustc", "--version"]).strip(), platform.platform(), "quick" if QUICK else "full"]
    about.append("first" if FIRST else "")
    write("about.txt", "\n".join(about) + "\n")
    # The SDK's installer for Windows names the tool vulkaninfoSDK.
    info = text(["vulkaninfo", "--summary"])
    write("vulkaninfo.txt", info if "Vulkan" in info else text(["vulkaninfoSDK", "--summary"]))
    if FIRST:
        return first()

    print("1. golden frames on Bloom's Vulkan, against the stored pictures")
    n = goldens("native", NATIVE)
    print("     ", tail("golden-native.log", r"^golden adapter:"))
    failed_tests = re.findall(r"^test (\S+) \.\.\. FAILED", read("golden-native.log"), re.M)
    write("failed.txt", "".join(f"{t}\n" for t in failed_tests))

    print("2. the same with the validation layer")
    # With synchronization validation too: a missing barrier is a hazard, which the default checks do not see.
    settings = OUT / "vk_layer_settings.txt"
    settings.write_text("khronos_validation.validate_sync = true\n", encoding="utf-8")
    goldens("native-validation", NATIVE, dict(VALIDATION, VK_LAYER_SETTINGS_PATH=str(settings)), "1")
    for line in messages("native-validation"):
        print("       ", line)

    # A software rasterizer (Mesa's lavapipe in CI) has no frame times worth reading, and render-perf refuses it.
    software = ", Cpu)" in tail("golden-native.log", r"golden adapter:")
    print("3. frame times: not measured, the adapter is a software rasterizer" if software else "3. frame times")
    binary = None
    if not software:
        run(["cargo", "build", "--release", *NATIVE], PERF, "perf-build-native.log")
        built = PERF / "target" / "release" / f"bloom-render-perf{EXE}"
        if built.exists():
            binary = shutil.copy(built, OUT / f"perf-native{EXE}")
    frames, rounds = ("60", 1) if QUICK else ("300", 3)
    times = {}
    for round in range(rounds if binary else 0):
        for workload in WORKLOADS:
            report = OUT / f"perf-native-{workload}-{round}.json"
            run([str(binary), "--workload", workload, "--width", "1280", "--height", "720",
                 "--warmup", "120", "--frames", frames, "--out", str(report)], ROOT,
                f"perf-native-{workload}-{round}.log")
            if report.exists():
                data = json.loads(report.read_text())
                tier = data["adapter"].get("capability_tier", "?")
                times.setdefault((workload, tier), []).append(data["cpu_end_frame_ms"]["p50"])
    table = [f"{w:28} tier {t:9} end_frame p50 {statistics.median(v):8.3f} ms  rounds {v}"
             for (w, t), v in times.items()]
    write("perf.txt", "\n".join(table) + "\n")
    print("\n".join("      " + line for line in table))

    if binary:
        os.remove(binary)
    # The frames are large: only those of the tests that failed go back (frames are named <test>-<n>.png,
    # the test with or without its golden_ prefix). The validation run's frames never do.
    keep = {t.split("::")[-1] for t in failed_tests}
    keep |= {t[len("golden_"):] for t in keep if t.startswith("golden_")}
    for frame in n.glob("*.png"):
        if not any(frame.name.startswith(f"{t}-") for t in keep):
            frame.unlink()
    for frame in (OUT / "frames" / "native-validation").glob("*.png"):
        frame.unlink()
    pack()
    if notes:
        print("Commands that did not exit with 0 (expected for the golden runs if a test fails):")
        print("\n".join("  " + note for note in notes))
    # The wording and the exit codes are the same in every kit (tools/gpu_kit_apple.sh):
    # 2 proved nothing, 1 ran and something failed, 0 ran and passed.
    if nothing:
        lines = "\n".join("KIT PROVED NOTHING: " + line for line in nothing)
        print(lines)
        (OUT / "result.txt").write_text(lines + "\n", encoding="utf-8")
        sys.exit(2)
    (OUT / "result.txt").write_text(
        f"vulkan-backend | {tail('golden-native.log', r'golden adapter:')} | {tail('golden-native.log', r'^test result')}"
        f" | {'ok' if not notes else 'failures: ' + str(len(notes))}\n",
        encoding="utf-8")
    if notes:
        sys.exit(1)


main()
