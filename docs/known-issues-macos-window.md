# Known issue: a window on macOS that never draws

Now and then a game starts, macOS reports its window as not visible for the whole run, and the engine skips every frame. The log says
`bloom: surface acquire occluded (count=300)`, and the count goes on. The game runs on behind it and ends normally.

## What is known (11 December 2026, M1 Max, games started from a command line)

- **How often.** Started plainly: 4 of 93 starts on `metal-native` and 1 of 91 on wgpu; in a later round 1 of 60 and 0 of 60. With another
  app (Terminal) brought to the front 0.5 to 1.5 s after the window appears: 3 of 40, 1 of 60 and 2 of 60 (the last two runs on wgpu
  only). So about 1 start in 30 to 60 when another app takes the front while the game starts; both backends meet it.
- **The signals, the same every time.** The window is ordered in (`isVisible` 1), on screen by the window server
  (`kCGWindowIsOnscreen` 1), on the active space, not minimised, the app not hidden, its drawable size normal, no window covering it
  that does not cover it in a start that draws. Its `occlusionState` stays `0x2000` (the Visible bit `0x2` clear) for the whole run, and
  `nextDrawable` is never called, because both backends ask `occlusionState` first.
- **No nudge from AppKit wakes it.** In two stuck starts each of these was tried, two seconds apart, and the state stayed `0x2000`:
  `setViewsNeedDisplay` and `displayIfNeeded`; a one-point resize and back; a window level change and back; `orderFront:`;
  `orderFrontRegardless`; `activateIgnoringOtherApps:` (the window became key and the app active); `orderOut:` then
  `orderFrontRegardless`. Making the app active or the window key does not change it either.
- **Cause: not known.** It is the window server's occlusion state that is stale, not the engine's. What triggers it is likely, not proven:
  another app taking the front while the window is first shown.

## What the engine does about it

- **`metal-native` (our Metal backend):** it stops trusting `occlusionState` in this one state. When the window has said "not visible" for
  3 s while it is ordered in, not minimised and the app is not hidden, the backend asks the window server once a second which window is
  at five points of ours (`windowNumberAtPoint:belowWindowWithWindowNumber:`); if ours is the front one at any of them, it draws. It logs
  once when that happens: `bloom: window reported not visible for … s while in front of all others at a sampled point: drawing anyway`.
  A window really covered, minimised or hidden behaves as before (`native/shared/src/gpu/metal/native/surface.rs`, `Surface::hidden`).
  Proof (11 December): of 76 forced starts, all drew; in 2 the rule fired, `occlusionState` stayed `0x2000` to the end of the run,
  and the backend drew from 2 s after the firing on. Minimised or hidden, it asks for no more drawables and uses no more CPU than
  before the change.
- **wgpu on the Mac:** the check is upstream wgpu-hal's (`metal` backend, `Surface::acquire_texture`, which returns `Occluded` before it
  asks for a drawable), and the Mac links wgpu-hal unpatched. No fix is planned there: the Mac's shipping path is meant to be
  `metal-native`, with wgpu as the reference. A player on a wgpu build can still meet it; moving the window to another space and back,
  or minimising and restoring it, is the thing to try (not measured).
