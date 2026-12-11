#!/usr/bin/env python3
"""The `tier` test as an app on an attached device: device.py build | run <UDID> | remove <UDID>

Its own bundle id, so no other app on the device is touched; `run` removes it when the test is over. Needs an
Apple Development identity and a wildcard development profile that lists the device:
    SIGN="Apple Development: ..." PROFILE=/path/to/x.mobileprovision TEAM=XXXXXXXXXX ./device.py build
WGSL is the folder of shaders to compile on the device."""
import os, plistlib, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
TARGET = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "native/shared/target"))
WGSL = Path(os.environ.get("WGSL", ROOT / "target/gpu-layer/wgsl"))
APP = ROOT / "target/gpu-layer/BloomGpuTier.app"
BUNDLE = "com.bloomengine.gpulayer.tier"


def run(*a, **k):
    return subprocess.run([str(x) for x in a], check=True, **k)


def build():
    triple = "aarch64-apple-ios"
    run("cargo", "build", "--release", "--target", triple, cwd=HERE, env=dict(os.environ, CARGO_TARGET_DIR=str(TARGET)))
    shutil.rmtree(APP, ignore_errors=True)
    APP.mkdir(parents=True)
    shutil.copy(TARGET / triple / "release/bloom-metal-prototype", APP / "tier")
    shutil.copytree(WGSL, APP / "wgsl")
    (APP / "Info.plist").write_bytes(plistlib.dumps({
        "CFBundleIdentifier": BUNDLE, "CFBundleExecutable": "tier", "CFBundleName": "GpuTier",
        "CFBundleDisplayName": "Bloom GPU Tier Test", "CFBundlePackageType": "APPL", "CFBundleVersion": "1",
        "CFBundleShortVersionString": "1.0", "MinimumOSVersion": "16.0", "UIDeviceFamily": [1, 2],
        "CFBundleSupportedPlatforms": ["iPhoneOS"], "LSRequiresIPhoneOS": True, "UILaunchScreen": {},
        "UIApplicationSceneManifest": {"UIApplicationSupportsMultipleScenes": False, "UISceneConfigurations": {}}}))
    shutil.copy(os.environ["PROFILE"], APP / "embedded.mobileprovision")
    team, entitlements = os.environ["TEAM"], APP.with_suffix(".entitlements")
    entitlements.write_bytes(plistlib.dumps({"application-identifier": f"{team}.{BUNDLE}",
                                             "com.apple.developer.team-identifier": team, "get-task-allow": True}))
    run("codesign", "--force", "--sign", os.environ["SIGN"], "--entitlements", entitlements, "--generate-entitlement-der", APP)
    run("codesign", "--verify", "--strict", APP)


def remove(device):
    run("xcrun", "devicectl", "device", "uninstall", "app", "--device", device, BUNDLE)


if sys.argv[1] == "build":
    build()
elif sys.argv[1] == "remove":
    remove(sys.argv[2])
else:
    device = sys.argv[2]
    run("xcrun", "devicectl", "device", "install", "app", "--device", device, APP)
    try:
        subprocess.run(["xcrun", "devicectl", "device", "process", "launch", "--console", "--terminate-existing",
                        "--device", device, BUNDLE], timeout=560)
    finally:
        remove(device)
