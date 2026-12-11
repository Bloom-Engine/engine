#!/bin/zsh
# How many Vulkan framebuffers the engine holds and makes on a phone, across scene changes and a new surface.
#   GAME=<copy of one-night-in-bethlehem/regular> count.sh build   builds $GAME/count.apk
#   GAME=... count.sh run                                          installs it, 95 s without taps, prints the counts
# GAME has to be a COPY: its node_modules/@bloomengine/engine links to this checkout and its
# android/app/build.gradle.kts has applicationIdSuffix = ".gpulayer", so the real app and its data stay untouched.
# Build needs a clean checkout: hal.patch (logging) and tour.ts (scene changes) are applied and taken out again.
# Lines: FBCOUNT every 2 s of drawing; FBMADE names what was made. Steady frames must show created=0.
set -e
H=$(cd "$(dirname "$0")" && pwd); E=$(cd "$H/../../../.." && pwd); : ${GAME:?set GAME to a copy of the game}
export PATH=$HOME/Library/Android/sdk/platform-tools:$PATH
P=com.bloomengine.onenightinbethlehem.gpulayer; ACT=$P/com.bloomengine.onenightinbethlehem.BloomActivity
case $1 in
build)
  [ "$(cd $GAME/node_modules/@bloomengine/engine && pwd -P)" = "$(cd $E && pwd -P)" ] || { echo "GAME does not link to this engine"; exit 1; }
  grep -q 'applicationIdSuffix = ".gpulayer"' $GAME/android/app/build.gradle.kts || { echo "GAME has no .gpulayer id"; exit 1; }
  [ -z "$(git -C $E status --porcelain native)" ] || { echo "native/ has changes"; exit 1; }
  cp $GAME/src/main.ts $GAME/main.ts.orig
  trap 'git -C $E apply -R $H/hal.patch; mv $GAME/main.ts.orig $GAME/src/main.ts' EXIT
  git -C $E apply $H/hal.patch
  python3 - $GAME/src/main.ts $H/tour.ts <<'P'
import sys
p, t = sys.argv[1:]; s = open(p).read()
for at, new in (("let primaryTouch=-1", open(t).read()), ("  advance(dt);\n  updateJuice(dt);", "  tour(dt);\n")):
    assert s.count(at) == 1, at
    s = s.replace(at, new + at)
open(p, "w").write(s)
P
  rm -rf $GAME/node_modules/.cache $GAME/android/app/build/outputs/apk/debug
  (cd $GAME && bash tools/build-android.sh)
  cp $GAME/android/app/build/outputs/apk/debug/*.apk $GAME/count.apk;;
run)
  [ "$(adb shell dumpsys trust | grep -o 'deviceLocked=.' | head -1)" = deviceLocked=0 ] || { echo "the phone is locked"; exit 1; }
  adb install -r $GAME/count.apk; adb logcat -c; adb shell am start -n $ACT; sleep 62
  adb shell pidof $P > /dev/null || echo "it died"
  adb shell input keyevent HOME; sleep 4; adb shell am start -n $ACT; sleep 25
  adb logcat -d | grep -E "FBCOUNT|FBMADE|TOUR|BloomPanic|Fatal signal" | sed 's/BloomWGPU: wgpu_hal::vulkan::framebuffer_cache: //' | cut -c7-
  adb uninstall $P;;
*) sed -n 2,9p $0;;
esac
