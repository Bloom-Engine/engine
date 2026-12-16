#!/usr/bin/env python3
"""A development build of the game for an attached iPad/iPhone, symbols kept, under its own bundle id
(installs next to the TestFlight build, does not replace it). Uses tools/release/release.py's steps."""
import os, sys, shutil, plistlib, subprocess, time
from pathlib import Path
os.environ.setdefault("BLOOM_ENGINE", str(Path(__file__).resolve().parents[3]))   # the checkout this script is in
GAME_REPO = Path(os.environ["GAME_REPO"])   # the game's repository (with tools/release)
sys.path.insert(0, str(GAME_REPO / "tools/release"))
import release as R
R.WORK = R.GAME / "build/devprobe"
R.DEVICE_ASTC = R.WORK / "astc_dev"
TEAM = os.environ["TEAM"]        # the ten-character team id
BID = os.environ["PROBE_BUNDLE_ID"]   # its own id, beside the store build's
PROFILE = os.environ["PROFILE"]  # a wildcard development .mobileprovision
SIGN = os.environ["SIGN"]        # "Apple Development: ..."
t0 = time.time()
d = R.WORK / "ios"
app = d / f"{R.EXE}.app"
if "--package-only" not in sys.argv:
    shutil.rmtree(app, ignore_errors=True)
    d.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PERRY_RUNTIME_DIR=str(Path.home() / "projects/toolchain/perry/target/aarch64-apple-ios/release"),
               PERRY_CODEGEN_UNITS="1", PERRY_KEEP_SYMBOLS="1")
    with open(d / "compile.log", "w") as f:
        r = subprocess.run(["perry", "compile", "src/main.ts", "-o", str(d / R.EXE), "--target", "ios", "--features", "ios-game-loop"],
                           cwd=R.GAME, env=env, stdout=f, stderr=subprocess.STDOUT)
    print(f"compile exit {r.returncode} after {time.time()-t0:.0f}s", flush=True)
    if r.returncode != 0:
        sys.exit("\n".join((d / "compile.log").read_text().splitlines()[-30:]))
    R.device_assets(app / "assets")
    print(f"assets done after {time.time()-t0:.0f}s", flush=True)
version, number = R.read_version()
shutil.rmtree(app / "_CodeSignature", ignore_errors=True)
R.finish_plist(app / "Info.plist", "ios", version, number, R.compile_catalog("ios", app))
p = plistlib.loads((app / "Info.plist").read_bytes())
p.update({"CFBundleIdentifier": BID, "CFBundleDisplayName": "Probe", "CFBundleName": "Probe"})
(app / "Info.plist").write_bytes(plistlib.dumps(p))
shutil.copy(PROFILE, app / "embedded.mobileprovision")
for junk in list(app.rglob(".DS_Store")) + list(app.rglob(".gitkeep")):
    junk.unlink()
ent = d / "entitlements.plist"
ent.write_bytes(plistlib.dumps({"application-identifier": f"{TEAM}.{BID}", "com.apple.developer.team-identifier": TEAM,
                                "get-task-allow": True}))
R.run(["xattr", "-cr", str(app)])
R.run(["codesign", "--force", "--sign", SIGN, "--entitlements", str(ent), "--generate-entitlement-der", str(app)])
R.run(["codesign", "--verify", "--strict", "--deep", str(app)])
size = subprocess.run(["du", "-sh", str(app)], capture_output=True, text=True).stdout.split()[0]
print(f"DEVBUILD OK {app} {size} after {time.time()-t0:.0f}s", flush=True)
