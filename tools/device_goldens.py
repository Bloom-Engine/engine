#!/usr/bin/env python3
"""The golden tests as an app on an attached iPad or iPhone, so two backends can be compared on its GPU.

    device_goldens.py build <name> [cargo arguments]     the app, e.g. `build native --features metal-native`
    device_goldens.py run <name> <UDID> <folder> <tests>  installs it, runs it, copies its frames to <folder>/<name>,
                                                          and removes it. Names of tests, as --list has them
Then: compare_frames.py <folder>/wgpu <folder>/native

The goldens in the repository are a Mac's, so some tests fail on a device; the frames are what counts. The app has a
bundle id of its own and no other app is touched. Needs an Apple Development identity and a wildcard development
profile that lists the device:
    SIGN="Apple Development: ..." PROFILE=/path/to/x.mobileprovision TEAM=XXXXXXXXXX"""
import json, os, plistlib, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHARED = ROOT / "native/shared"
TARGET = Path(os.environ.get("CARGO_TARGET_DIR", SHARED / "target"))
BUNDLE = "com.bloomengine.gpulayer.tier"
TRIPLE = "aarch64-apple-ios"


def app(name):
    return ROOT / f"target/gpu-layer/device/{name}.app"


def run(*a, **k):
    return subprocess.run([str(x) for x in a], check=True, **k)


def build(name, arguments):
    out = run("cargo", "test", "--release", "--no-run", "--test", "golden_render", "--target", TRIPLE, "--no-default-features",
              "--features", "mp3,models3d,image-extras", "--message-format=json-render-diagnostics", *arguments, cwd=SHARED,
              env=dict(os.environ, CARGO_TARGET_DIR=str(TARGET), IPHONEOS_DEPLOYMENT_TARGET="16.0"), stdout=subprocess.PIPE, text=True).stdout
    tests = [m["executable"] for m in map(json.loads, out.splitlines()) if m.get("executable") and m["target"]["name"] == "golden_render"]
    to = app(name)
    shutil.rmtree(to, ignore_errors=True)
    to.mkdir(parents=True)
    shutil.copy(tests[-1], to / "goldens")
    for folder in ("golden", "fixtures"):
        shutil.copytree(SHARED / "tests" / folder, to / "tests" / folder)
    (to / "Info.plist").write_bytes(plistlib.dumps({
        "CFBundleIdentifier": BUNDLE, "CFBundleExecutable": "goldens", "CFBundleName": "GpuTier",
        "CFBundleDisplayName": "Bloom GPU Tier Test", "CFBundlePackageType": "APPL", "CFBundleVersion": "1",
        "CFBundleShortVersionString": "1.0", "MinimumOSVersion": "16.0", "UIDeviceFamily": [1, 2],
        "CFBundleSupportedPlatforms": ["iPhoneOS"], "LSRequiresIPhoneOS": True, "UILaunchScreen": {}}))
    shutil.copy(os.environ["PROFILE"], to / "embedded.mobileprovision")
    team, entitlements = os.environ["TEAM"], to.with_suffix(".entitlements")
    entitlements.write_bytes(plistlib.dumps({"application-identifier": f"{team}.{BUNDLE}",
                                             "com.apple.developer.team-identifier": team, "get-task-allow": True}))
    run("codesign", "--force", "--sign", os.environ["SIGN"], "--entitlements", entitlements, "--generate-entitlement-der", to)
    run("codesign", "--verify", "--strict", to)


def on(device, name, folder, tests):
    control = ["xcrun", "devicectl", "device"]
    Path(folder).mkdir(parents=True, exist_ok=True)
    run(*control, "install", "app", "--device", device, app(name))
    try:
        variables = {"BLOOM_FRAME_DUMP_DIR": "Documents/frames", "MTL_DEBUG_LAYER": "1", "MTL_DEBUG_LAYER_ERROR_MODE": "nslog",
                     "MTL_DEBUG_LAYER_WARNING_MODE": "ignore"}
        # iOS kills an app that does this for long. The next launch goes on with what is left; a test
        # that is killed at the start of a launch too is given up.
        left, log = list(tests), open(str(Path(folder) / name) + ".log", "w")
        while left:
            command = [*control, "process", "launch", "--console", "--terminate-existing", "--device", device,
                       "--environment-variables", json.dumps(variables), BUNDLE, "--", "--test-threads=1", "--exact", *left]
            try:
                out = subprocess.run(command, timeout=300, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace").stdout
            except subprocess.TimeoutExpired as late:
                out = (late.stdout or b"").decode(errors="replace")
            log.write(out)
            begun = [t for t in left if f"test {t} ..." in out]
            if "test result:" in out or not begun:
                print(out[-400:] if not begun else "the rest ran")
                break
            last = max(begun, key=lambda t: out.index(f"test {t} ..."))
            alone = begun == [last]
            print(f"killed in {last}" + (", alone" if alone else f" after {len(begun) - 1} others"), flush=True)
            left = [t for t in left if t not in begun or (t == last and not alone)]
        log.close()
        to = Path(folder) / name
        shutil.rmtree(to, ignore_errors=True)
        run(*control, "copy", "from", "--device", device, "--domain-type", "appDataContainer", "--domain-identifier", BUNDLE,
            "--source", "Documents/frames", "--destination", to)
    finally:
        run(*control, "uninstall", "app", "--device", device, BUNDLE)


if len(sys.argv) > 2 and sys.argv[1] == "build":
    build(sys.argv[2], sys.argv[3:])
elif len(sys.argv) > 5 and sys.argv[1] == "run":
    on(sys.argv[3], sys.argv[2], sys.argv[4], sys.argv[5:])
else:
    sys.exit(__doc__)
