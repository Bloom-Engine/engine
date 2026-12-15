#!/usr/bin/env python3
"""The golden tests as an app on an attached iPhone, iPad, Apple TV or Vision Pro, or in a simulator, judged against the
stored pictures; two runs' frames can be compared too.

    device_goldens.py build <name> [--target <triple>] [cargo arguments]
        the app, e.g. `build native --features metal-native`
    device_goldens.py run <name> <UDID> <folder> [--target <triple>] <tests>
        installs it, runs it, copies its frames to <folder>/<name>, and removes it. Names of tests, as --list has them
Two runs (two builds, or one build twice): compare_frames.py <folder>/<one> <folder>/<other>

<triple> is one of aarch64-apple-ios (the default), aarch64-apple-tvos, aarch64-apple-visionos, or a simulator's:
aarch64-apple-ios-sim, aarch64-apple-tvos-sim, aarch64-apple-visionos-sim. Give the same one to build and run. A device
is reached with `xcrun devicectl` (its UDID from `xcrun devicectl list devices`), a simulator with `xcrun simctl` (a
booted one's UDID from `xcrun simctl list devices booted`).

The goldens in the repository are a Mac's, so some tests fail on a device; the frames are what counts. The app has a
bundle id of its own and no other app is touched. A device needs an Apple Development identity and a wildcard
development profile that lists it:
    SIGN="Apple Development: ..." PROFILE=/path/to/x.mobileprovision TEAM=XXXXXXXXXX
A simulator needs neither (the app is signed ad hoc).

`run` ends with one line, and its exit code says the same: 0 when every test passed, 1 when some failed (the frames
still count), 2 with "KIT PROVED NOTHING: <why>" when no test ran or no frame came back."""
import json, os, plistlib, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHARED = ROOT / "native/shared"
TARGET = Path(os.environ.get("CARGO_TARGET_DIR", SHARED / "target"))
BUNDLE = "com.bloomengine.gpulayer.tier"

# triple: (CFBundleSupportedPlatforms, UIDeviceFamily, minimum system, its deployment variable, simulator)
TARGETS = {
    "aarch64-apple-ios": ("iPhoneOS", [1, 2], "16.0", "IPHONEOS_DEPLOYMENT_TARGET", False),
    "aarch64-apple-ios-sim": ("iPhoneSimulator", [1, 2], "16.0", "IPHONEOS_DEPLOYMENT_TARGET", True),
    "aarch64-apple-tvos": ("AppleTVOS", [3], "16.0", "TVOS_DEPLOYMENT_TARGET", False),
    "aarch64-apple-tvos-sim": ("AppleTVSimulator", [3], "16.0", "TVOS_DEPLOYMENT_TARGET", True),
    "aarch64-apple-visionos": ("XROS", [7], "1.0", "XROS_DEPLOYMENT_TARGET", False),
    "aarch64-apple-visionos-sim": ("XRSimulator", [7], "1.0", "XROS_DEPLOYMENT_TARGET", True),
}


def app(name, triple):
    return ROOT / f"target/gpu-layer/device/{triple}/{name}.app"


def run(*a, **k):
    return subprocess.run([str(x) for x in a], check=True, **k)


def nothing(why):
    print(f"KIT PROVED NOTHING: {why}")
    sys.exit(2)


def build(name, triple, arguments):
    platform, family, minimum, deployment, simulator = TARGETS[triple]
    out = run("cargo", "test", "--release", "--no-run", "--test", "golden_render", "--target", triple, "--no-default-features",
              "--features", "mp3,models3d,image-extras", "--message-format=json-render-diagnostics", *arguments, cwd=SHARED,
              env=dict(os.environ, CARGO_TARGET_DIR=str(TARGET), **{deployment: minimum}), stdout=subprocess.PIPE, text=True).stdout
    tests = [m["executable"] for m in map(json.loads, out.splitlines()) if m.get("executable") and m["target"]["name"] == "golden_render"]
    to = app(name, triple)
    shutil.rmtree(to, ignore_errors=True)
    to.mkdir(parents=True)
    shutil.copy(tests[-1], to / "goldens")
    for folder in ("golden", "fixtures"):
        shutil.copytree(SHARED / "tests" / folder, to / "tests" / folder)
    info = {"CFBundleIdentifier": BUNDLE, "CFBundleExecutable": "goldens", "CFBundleName": "GpuTier",
            "CFBundleDisplayName": "Bloom GPU Tier Test", "CFBundlePackageType": "APPL", "CFBundleVersion": "1",
            "CFBundleShortVersionString": "1.0", "MinimumOSVersion": minimum, "UIDeviceFamily": family,
            "CFBundleSupportedPlatforms": [platform], "UILaunchScreen": {}}
    if platform.startswith("iPhone"):
        info["LSRequiresIPhoneOS"] = True
    (to / "Info.plist").write_bytes(plistlib.dumps(info))
    if simulator:
        run("codesign", "--force", "--sign", "-", to)
        return
    shutil.copy(os.environ["PROFILE"], to / "embedded.mobileprovision")
    team, entitlements = os.environ["TEAM"], to.with_suffix(".entitlements")
    entitlements.write_bytes(plistlib.dumps({"application-identifier": f"{team}.{BUNDLE}",
                                             "com.apple.developer.team-identifier": team, "get-task-allow": True}))
    run("codesign", "--force", "--sign", os.environ["SIGN"], "--entitlements", entitlements, "--generate-entitlement-der", to)
    run("codesign", "--verify", "--strict", to)


def on(device, name, folder, triple, tests):
    simulator = TARGETS[triple][4]
    bundle = app(name, triple)
    if not bundle.exists():
        nothing(f"no app at {bundle} (run `build {name} --target {triple}` first)")
    Path(folder).mkdir(parents=True, exist_ok=True)
    variables = {"MTL_DEBUG_LAYER": "1", "MTL_DEBUG_LAYER_ERROR_MODE": "nslog", "MTL_DEBUG_LAYER_WARNING_MODE": "ignore"}
    if simulator:
        run("xcrun", "simctl", "install", device, bundle)
        container = subprocess.run(["xcrun", "simctl", "get_app_container", device, BUNDLE, "data"], check=True,
                                   stdout=subprocess.PIPE, text=True).stdout.strip()
        frames = Path(container) / "Documents/frames"
        variables["BLOOM_FRAME_DUMP_DIR"] = str(frames)
        # simctl hands the app the variables named SIMCTL_CHILD_*.
        environment = dict(os.environ, **{f"SIMCTL_CHILD_{k}": v for k, v in variables.items()})
        # simctl passes every word after the bundle id to the app, a "--" too, which the test harness would take
        # as the end of its options (and --test-threads, --exact as names to match).
        launch = ["xcrun", "simctl", "launch", "--console-pty", "--terminate-running-process", device, BUNDLE]
    else:
        control = ["xcrun", "devicectl", "device"]
        run(*control, "install", "app", "--device", device, bundle)
        variables["BLOOM_FRAME_DUMP_DIR"] = "Documents/frames"
        environment = None
        launch = [*control, "process", "launch", "--console", "--terminate-existing", "--device", device,
                  "--environment-variables", json.dumps(variables), BUNDLE, "--"]
    to = Path(folder) / name
    whole = ""
    try:
        # iOS kills an app that does this for long. The next launch goes on with what is left; a test
        # that is killed at the start of a launch too is given up.
        left, log = list(tests), open(str(to) + ".log", "w")
        while left:
            command = [*launch, "--test-threads=1", "--exact", *left]
            try:
                out = subprocess.run(command, timeout=300, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                     errors="replace", env=environment).stdout
            except subprocess.TimeoutExpired as late:
                out = (late.stdout or b"").decode(errors="replace")
            log.write(out)
            whole += out
            begun = [t for t in left if f"test {t} ..." in out]
            if "test result:" in out or not begun:
                print(out[-400:] if not begun else "the rest ran")
                break
            last = max(begun, key=lambda t: out.index(f"test {t} ..."))
            alone = begun == [last]
            print(f"killed in {last}" + (", alone" if alone else f" after {len(begun) - 1} others"), flush=True)
            left = [t for t in left if t not in begun or (t == last and not alone)]
        log.close()
        shutil.rmtree(to, ignore_errors=True)
        if simulator:
            if frames.exists():
                shutil.copytree(frames, to)
        else:
            run(*control, "copy", "from", "--device", device, "--domain-type", "appDataContainer", "--domain-identifier",
                BUNDLE, "--source", "Documents/frames", "--destination", to)
    finally:
        if simulator:
            run("xcrun", "simctl", "uninstall", device, BUNDLE)
        else:
            run(*control, "uninstall", "app", "--device", device, BUNDLE)
    ran = [t for t in tests if f"test {t} ..." in whole]
    if not ran:
        nothing(f"no test ran on {device} ({triple}); see {to}.log")
    count = sum(1 for f in to.rglob("*") if f.is_file()) if to.exists() else 0
    if count == 0:
        nothing(f"no frames came back from {device} ({triple}); see {to}.log")
    failed = [t for t in ran if f"test {t} ... FAILED" in whole]
    print(f"{triple} on {device}: {len(ran)} of {len(tests)} tests ran, {len(failed)} failed, {count} frames in {to}")
    sys.exit(1 if failed else 0)


def take_target(arguments):
    if "--target" not in arguments:
        return "aarch64-apple-ios", arguments
    i = arguments.index("--target")
    if i + 1 >= len(arguments) or arguments[i + 1] not in TARGETS:
        sys.exit(f"--target is one of: {', '.join(TARGETS)}")
    return arguments[i + 1], arguments[:i] + arguments[i + 2:]


if len(sys.argv) > 2 and sys.argv[1] == "build":
    triple, rest = take_target(sys.argv[3:])
    build(sys.argv[2], triple, rest)
elif len(sys.argv) > 5 and sys.argv[1] == "run":
    triple, rest = take_target(sys.argv[5:])
    if not rest:
        sys.exit(__doc__)
    on(sys.argv[3], sys.argv[2], sys.argv[4], triple, rest)
else:
    sys.exit(__doc__)
