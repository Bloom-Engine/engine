#!/usr/bin/env python3
"""The golden tests on an Android phone, tablet or emulator, run from this computer through adb: the test kit
for Bloom's Vulkan backend on Android. No app is installed and no game is needed.

    android_goldens.py <arm64|x86_64> [--serial <adb serial>] [names of tests]

Builds the golden test program for that ABI on Bloom's own Vulkan, the default of both ABIs,
copies it with the golden pictures to a folder of its own under /data/local/tmp, runs it there, brings back
one log and the frames, and removes the folder. Writes android-results/<abi>-<backend>/:

    kit.log      everything the tests printed       frames/     every frame a test captured
    result.txt   one line: what ran and how it ended

Each test compares its frame with the picture stored in native/shared/tests/golden/, through the gate in
tests/golden_render.rs that every backend is held to (issue 402: there is no second backend to compare with).
The pictures were made on desktop GPUs, and some tests measure against references drawn in the same run; on a
phone or an emulator some of either may fail without a fault of the backend, and the frames are brought back
to tell which.

Exit code 0: ran and passed. 1: ran, and tests failed. 2: "KIT PROVED NOTHING: <why>", which is also the one
line of result.txt then (no device, no adapter line, nothing drawn).

Needs: the Android NDK (ANDROID_NDK_HOME), the Rust target of the ABI (rustup target add ...), adb, and a
device with USB debugging that `adb devices` lists as "device"."""
import json, os, platform, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHARED = ROOT / "native" / "shared"
ABIS = {
    "arm64": ("aarch64-linux-android", "aarch64-linux-android24-clang"),
    "x86_64": ("x86_64-linux-android", "x86_64-linux-android24-clang"),
}
ON_DEVICE = "/data/local/tmp/bloom-golden-kit"


def nothing(out, why):
    line = f"KIT PROVED NOTHING: {why}"
    print(line)
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.txt").write_text(line + "\n", encoding="utf-8")
    sys.exit(2)


def main():
    args = sys.argv[1:]
    if not args or args[0] not in ABIS:
        sys.exit(__doc__)
    abi = args.pop(0)
    if "--wgpu" in args:
        sys.exit("android_goldens.py: --wgpu is gone with wgpu (issue 402); every run is Bloom's Vulkan")
    serial = args[args.index("--serial") + 1] if "--serial" in args else None
    tests = [a for i, a in enumerate(args) if a != "--serial" and (i == 0 or args[i - 1] != "--serial")]
    triple, clang = ABIS[abi]
    backend = "vulkan"
    out = ROOT / "android-results" / f"{abi}-{backend}"
    shutil.rmtree(out, ignore_errors=True)
    (out / "frames").mkdir(parents=True)

    adb = [shutil.which("adb") or "adb"] + (["-s", serial] if serial else [])
    state = subprocess.run([*adb, "get-state"], capture_output=True, text=True)
    if state.stdout.strip() != "device":
        nothing(out, f"adb finds no device ready ({(state.stderr or state.stdout).strip() or 'no answer'})")

    ndk = os.environ.get("ANDROID_NDK_HOME") or os.environ.get("ANDROID_NDK_LATEST_HOME")
    if not ndk:
        nothing(out, "ANDROID_NDK_HOME is not set")
    host = {"Darwin": "darwin-x86_64", "Linux": "linux-x86_64", "Windows": "windows-x86_64"}[platform.system()]
    tools = Path(ndk) / "toolchains" / "llvm" / "prebuilt" / host / "bin"
    suffix = ".cmd" if platform.system() == "Windows" else ""
    under = triple.replace("-", "_")
    env = dict(os.environ, **{
        f"CC_{under}": str(tools / (clang + suffix)), f"CXX_{under}": str(tools / (clang + "++" + suffix)),
        f"AR_{under}": str(tools / "llvm-ar"), f"CARGO_TARGET_{under.upper()}_LINKER": str(tools / (clang + suffix))})
    # Bloom's Vulkan is both ABIs' default, so it is not named: the kit builds what a game gets.
    features = "mp3,hot-reload,models3d,image-extras"
    build = subprocess.run(
        ["cargo", "test", "--release", "--no-run", "--test", "golden_render", "--target", triple, "--no-default-features",
         "--features", features, "--message-format=json-render-diagnostics"], cwd=SHARED, env=env, stdout=subprocess.PIPE, text=True)
    programs = []
    for line in build.stdout.splitlines():
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if message.get("executable") and message.get("target", {}).get("name") == "golden_render":
            programs.append(message["executable"])
    if build.returncode or not programs:
        nothing(out, f"the golden tests did not build for {triple} with {features}")

    def shell(command, **options):
        return subprocess.run([*adb, "shell", command], capture_output=True, text=True, **options)

    there = f"{ON_DEVICE}/{abi}-{backend}"
    try:
        shell(f"rm -rf {there} && mkdir -p {there}/tests {there}/frames")
        subprocess.run([*adb, "push", programs[-1], f"{there}/golden_render"], check=True, capture_output=True)
        for folder in ("golden", "fixtures"):
            if (SHARED / "tests" / folder).is_dir():
                subprocess.run([*adb, "push", str(SHARED / "tests" / folder), f"{there}/tests/"], check=True, capture_output=True)
        # One test at a time: a phone's driver compiles shaders on few threads and its memory is small.
        # BLOOM_GOLDEN_CPU: an emulator's GPU may call itself a CPU; without it the suite would skip and pass.
        run = shell(f"cd {there} && chmod 755 golden_render && BLOOM_FRAME_DUMP_DIR={there}/frames BLOOM_GOLDEN_CPU=1 "
                    f"BGPU_BACKEND=vulkan ./golden_render {' '.join(tests)} --test-threads=1 --nocapture 2>&1; echo \"kit exit $?\"")
        log = run.stdout
        (out / "kit.log").write_text(log, encoding="utf-8")
        subprocess.run([*adb, "pull", f"{there}/frames/.", str(out / "frames")], capture_output=True)
    finally:
        shell(f"rm -rf {there}; rmdir {ON_DEVICE} 2>/dev/null")

    adapter = next((line[line.index("golden adapter:"):] for line in log.splitlines() if "golden adapter:" in line), "")
    result = next((line for line in reversed(log.splitlines()) if line.startswith("test result")), "")
    frames = len(list((out / "frames").glob("*.png")))
    if not adapter:
        nothing(out, "no \"golden adapter:\" line, so no test drew anything (see kit.log)")
    if "skip: no GPU adapter" in log:
        nothing(out, "tests skipped for want of a GPU adapter")
    if not result or " 0 passed" in result and " 0 failed" in result:
        nothing(out, "no golden test ran to its end (see kit.log)")
    if not frames:
        nothing(out, "no frame was captured")
    ok = result.startswith("test result: ok")
    line = f"{backend} on {abi} | {adapter} | {result} | {frames} frames | {'ok' if ok else 'tests failed'}"
    print(line)
    (out / "result.txt").write_text(line + "\n", encoding="utf-8")
    sys.exit(0 if ok else 1)


main()
