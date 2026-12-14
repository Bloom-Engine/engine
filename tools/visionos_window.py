#!/usr/bin/env python3
"""The visionOS presentation check: the visionOS crate's flat window shows a frame Bloom drew.

    visionos_window.py build [cargo arguments]      e.g. `build --features metal-native,models3d,image-extras`
    visionos_window.py run <UDID> <folder>          a booted visionOS simulator's UDID

`build` builds the visionOS crate (native/visionos, --no-default-features plus the arguments) for
aarch64-apple-visionos-sim and links tools/visionos_window/host.c against it into an app signed ad
hoc. The host stands in for Perry's game loop on UIKit and draws a known frame: cleared to
(26, 77, 153), a red rectangle in the middle third.

`run` installs it on the simulator, runs it, and checks two pictures:
  - Bloom's own swapchain, read back at frame 300 (<folder>/readback.png): the centre is the
    rectangle's red (within 24 of 255 a channel) and a corner clearly blue;
  - the simulator's screen (<folder>/screen.png, `simctl io screenshot`): the rectangle shows as
    clearly red pixels (over 1% of the screen) with the window's blue above them. The window sits in
    a room and visionOS tints it, so the screen is checked by shape, not by Bloom's exact colours.
Then it removes the app. The device is the caller's: make one and delete it afterwards.

One line at the end, and the exit code says the same: 0 when both pictures show the frame, 1 when
either does not, 2 with "KIT PROVED NOTHING: <why>" when the app drew no frame or no picture came
back."""
import os, plistlib, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CRATE = ROOT / "native/visionos"
TRIPLE = "aarch64-apple-visionos-sim"
TARGET = Path(os.environ.get("CARGO_TARGET_DIR", CRATE / "target"))
APP = TARGET / "visionos-window/WindowTest.app"
BUNDLE = "com.bloomengine.gpulayer.window"
RED = (255, 0, 0)
FRAMEWORKS = ["UIKit", "Metal", "QuartzCore", "Foundation", "CoreFoundation", "CoreText", "AVFoundation",
              "AudioToolbox", "GameController", "CoreGraphics", "IOSurface", "CoreVideo"]


def run(*cmd, **kw):
    print("+", " ".join(map(str, cmd)), flush=True)
    return subprocess.run(list(map(str, cmd)), check=True, **kw)


def nothing(why):
    print(f"KIT PROVED NOTHING: {why}")
    sys.exit(2)


def build(arguments):
    run("cargo", "build", "--release", "--target", TRIPLE, "--no-default-features", *arguments, cwd=CRATE,
        env=dict(os.environ, CARGO_TARGET_DIR=str(TARGET), XROS_DEPLOYMENT_TARGET="1.0"))
    lib = TARGET / TRIPLE / "release/libbloom_visionos.a"
    shutil.rmtree(APP, ignore_errors=True)
    APP.mkdir(parents=True)
    sdk = subprocess.run(["xcrun", "--sdk", "xrsimulator", "--show-sdk-path"], check=True,
                         stdout=subprocess.PIPE, text=True).stdout.strip()
    frameworks = [x for f in FRAMEWORKS for x in ("-framework", f)]
    run("xcrun", "--sdk", "xrsimulator", "clang", "-target", "arm64-apple-xros1.0-simulator", "-isysroot", sdk, "-O1",
        Path(__file__).parent / "visionos_window/host.c", lib, *frameworks, "-lc++", "-lobjc", "-o", APP / "windowtest")
    info = {"CFBundleIdentifier": BUNDLE, "CFBundleExecutable": "windowtest", "CFBundleName": "WindowTest",
            "CFBundlePackageType": "APPL", "CFBundleVersion": "1", "CFBundleShortVersionString": "1.0",
            "MinimumOSVersion": "1.0", "UIDeviceFamily": [7], "CFBundleSupportedPlatforms": ["XRSimulator"],
            "UILaunchScreen": {}, "UIApplicationSceneManifest": {"UIApplicationSupportsMultipleScenes": False}}
    (APP / "Info.plist").write_bytes(plistlib.dumps(info))
    run("codesign", "--force", "--sign", "-", APP)
    print(f"built {APP}")


def near(pixel, want):
    return all(abs(a - b) <= 24 for a, b in zip(pixel[:3], want))


def check_readback(path):
    """Bloom's own swapchain: the rectangle fills the middle third exactly. The clear colour is not
    compared exactly: the renderer takes it as linear and the frame's path (the sRGB surface and
    what is applied before it) changes it, (26, 77, 153) reading about (100, 146, 180); it must be
    clearly blue."""
    from PIL import Image
    image = Image.open(path).convert("RGB")
    w, h = image.size
    red, clear = image.getpixel((w // 2, h // 2)), image.getpixel((w // 10, h // 10))
    blue = clear[2] > 120 and clear[2] > clear[0] + 40
    return near(red, RED) and blue, f"{w}x{h} centre {red}, corner {clear}"


def check_screen(path):
    """The simulator's screen: the window sits in a room and visionOS tints its glass, so the
    colours are not Bloom's own and the window is not at a fixed place. The rectangle shows as
    clearly red pixels (more than 1% of the screen; the room has none, a black window none), with
    the window's blue just above them."""
    from PIL import Image
    image = Image.open(path).convert("RGB")
    w, h = image.size
    px = image.load()
    red = [(x, y) for y in range(0, h, 4) for x in range(0, w, 4)
           if px[x, y][0] > 180 and px[x, y][1] < 110 and px[x, y][2] < 110]
    share = len(red) / ((w // 4) * (h // 4))
    if share <= 0.01:
        return False, f"{w}x{h} red {share:.2%} of the screen"
    xs, ys = [x for x, _ in red], [y for _, y in red]
    above = px[(min(xs) + max(xs)) // 2, max(0, min(ys) - 60)]
    blue = above[2] > 120 and above[2] > above[0] + 30
    return blue, f"{w}x{h} red {share:.2%} of the screen, above it {above}"


def run_check(udid, folder):
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    readback, screen, log = folder / "readback.png", folder / "screen.png", folder / "app.log"
    for f in (readback, screen):
        f.unlink(missing_ok=True)
    if not APP.exists():
        nothing(f"no app at {APP}: run `build` first")
    run("xcrun", "simctl", "install", udid, APP)
    env = dict(os.environ, SIMCTL_CHILD_WINDOW_TEST_CAPTURE=str(readback))
    with open(log, "w") as out:
        app = subprocess.Popen(["xcrun", "simctl", "launch", "--console-pty", "--terminate-running-process", udid,
                                BUNDLE], stdout=out, stderr=subprocess.STDOUT, env=env)
        # The first frame waits for pipelines compiled at run time (no shader pack in the simulator).
        deadline = time.time() + 600
        while time.time() < deadline and "[window-test] done" not in log.read_text(errors="replace"):
            if app.poll() is not None:
                break
            time.sleep(5)
        time.sleep(3)
        subprocess.run(["xcrun", "simctl", "io", udid, "screenshot", str(screen)], check=False)
        subprocess.run(["xcrun", "simctl", "terminate", udid, BUNDLE], check=False)
        app.wait(timeout=30)
    subprocess.run(["xcrun", "simctl", "uninstall", udid, BUNDLE], check=False)
    if "[window-test] done" not in log.read_text(errors="replace"):
        nothing(f"the app drew no 600 frames (its log: {log})")
    if not readback.exists() or not screen.exists():
        nothing("no read-back or no screenshot came back")
    bloom_ok, bloom_says = check_readback(readback)
    screen_ok, screen_says = check_screen(screen)
    print(f"read-back: {bloom_says} {'ok' if bloom_ok else 'WRONG'}")
    print(f"screen: {screen_says} {'ok' if screen_ok else 'WRONG'}")
    ok = bloom_ok and screen_ok
    print(f"visionOS window on {udid}: {'the window shows the frame' if ok else 'the window does not show the frame'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "build":
        build(sys.argv[2:])
    elif len(sys.argv) == 4 and sys.argv[1] == "run":
        run_check(sys.argv[2], sys.argv[3])
    else:
        print(__doc__)
        sys.exit(2)
