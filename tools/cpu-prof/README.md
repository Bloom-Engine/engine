# CPU profiles of a game, by owner (wgpu / GPU driver / engine / game)

Scripts behind the measurements of 10 December 2026 for the render backend layer. Captures go to
`target/cpu-prof/` (not in git). Builds must keep their symbols (`PERRY_KEEP_SYMBOLS=1`).

| Device | Capture | Attribute |
|---|---|---|
| Mac | `mac/run.sh` (takes the game lock; `sample`) | `mac/attr.py`, `mac/incl.py`, `mac/ops.py` |
| iPad | `ios/ios_dev.py` builds and signs "Bethlehem Probe"; Instruments Time Profiler through `xctrace`, exported to XML | `ios/ipad_attr.py`, `ios/ipad_game.py` |
| Android | `android/android_prof.sh <name> <seconds>` (simpleperf; the game on screen, phone unlocked) | `android/android_attr.py` |

Framebuffers held and made on Android, across scene changes and a new surface:
`GAME=<copy of the game> android/framebuffer-count/count.sh build`, then `run` (what the copy needs is at its top).

Wall-clock numbers depend on what else the Mac is doing. `tools/render-perf` reports the engine's recording and
submission times headless, and `/usr/bin/time -l` its retired instructions, which hardly depend on the load.
To compare golden renders pixel for pixel between two builds, see `tools/compare_frames.py`.
