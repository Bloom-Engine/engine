# Gamepads

One contract on every platform: a game written against it runs unchanged on
any pad the platform can read.

## For games

```ts
import { GamepadButton, GamepadAxis, getGamepadAxisAt, isGamepadButtonPressedAt,
         getGamepadButtonLabel, setGamepadDeadzone, isGamepadJustDisconnected,
         gamepadRumbleAt } from "@bloomengine/engine/core";

setGamepadDeadzone(0.15);                       // off (raw sticks) by default
const x = getGamepadAxisAt(0, GamepadAxis.LEFT_X);
if (isGamepadButtonPressedAt(0, GamepadButton.SOUTH)) jump();
drawText("Press " + getGamepadButtonLabel(0, GamepadButton.SOUTH), …); // "A", "Cross", "B"
if (isGamepadJustDisconnected(0)) pause();
gamepadRumbleAt(0, 0.5, 0.5, 0.2);
```

- **Pads** 0..3. Pad 0 is also what the id-less calls (`getGamepadAxis`,
  `isGamepadButtonDown`, …) read. A pad keeps its number while it stays
  connected.
- **Axes**: 0/1 left stick, 2/3 right stick (-1..1, x right, **y down
  positive**), 4/5 left/right trigger (0..1).
- **Buttons** are named by position, as on an Xbox pad:

  | # | `GamepadButton` | Xbox | PlayStation | Nintendo |
  |---|---|---|---|---|
  | 0 | SOUTH | A | Cross | B |
  | 1 | EAST | B | Circle | A |
  | 2 | WEST | X | Square | Y |
  | 3 | NORTH | Y | Triangle | X |
  | 4 / 5 | LEFT/RIGHT_BUMPER | LB / RB | L1 / R1 | L / R |
  | 6 | BACK | View | Create | Minus |
  | 7 | START | Menu | Options | Plus |
  | 8 / 9 | LEFT/RIGHT_STICK | LS / RS | L3 / R3 | LS / RS |
  | 10–13 | DPAD_UP/DOWN/LEFT/RIGHT | | | |
  | 14 | GUIDE | Xbox | PS | Home |
  | 15 | MISC | Share | Touchpad click | Capture |

  GUIDE and MISC are reported only where the platform lets a game read them.
- **Kind** (`getGamepadKindAt`): `GAMEPAD_KIND_XBOX`, `_PLAYSTATION`,
  `_NINTENDO`, `_OTHER`, `_REMOTE` (Apple TV remote), `_UNKNOWN`.
- **Dead zone** (`setGamepadDeadzone`): radial, on both sticks of every pad,
  rescaled so its edge reads 0. Triggers are never dead-zoned. Off by default,
  so a game with its own dead zone (the shooter's is a player setting) is
  unaffected.
- **Connection edges**: `isGamepadJustConnected(pad)` /
  `isGamepadJustDisconnected(pad)` are true for one frame. A pad that was
  connected at launch reports connected on the first frame. Disconnecting
  releases every held button, so `isGamepadButtonReleased` fires.
  A lost pad is always reported, even when another takes its number: the number
  is empty for one frame (disconnected), and the other pad connects on the next.
  On tvOS a full pad that takes pad 0 from a remote that is still there reports
  no disconnect; only the kind changes. When the remote moves back to pad 0, the
  number it leaves does report one.

- **The Apple TV remote**: the touch surface is the left stick, the click SOUTH
  and play/pause START. Play/pause sends no key; until December 2026 it was
  also Escape, so a game that paused with it must listen for
  `GamepadButton.START`. Menu is Escape (or leaves the app, with
  `setMenuButtonExits(true)`), and the click is also Enter and Space.

`examples/gamepad-test` shows everything Bloom reads from every pad.

## Extras

What only some pads have. Every call names its pad. Where a pad or platform lacks something, a request
does nothing and a reading is 0, so a game needs no platform checks; `getGamepadFeatures(pad)` says what is
there, for example to offer motion aiming in a menu.

```ts
import { GamepadFeature, GamepadTilt, GamepadTrigger, GamepadTriggerEffect, getGamepadFeatures,
         getGamepadTilt, isGamepadJustConnected, setGamepadLight, setGamepadMotionEnabled,
         setGamepadTriggerEffect } from "@bloomengine/engine/core";

if (isGamepadJustConnected(0)) {                // again after every reconnect
  setGamepadLight(0, 255, 120, 0);
  setGamepadTriggerEffect(0, GamepadTrigger.RIGHT, GamepadTriggerEffect.WEAPON, 0.3, 0.8, 0.6);
  if (getGamepadFeatures(0) & GamepadFeature.MOTION) setGamepadMotionEnabled(0, true);
}
const steer = -getGamepadTilt(0, GamepadTilt.ROLL);  // radians, right = positive
```

| Call | What it does |
|---|---|
| `getGamepadFeatures(pad)` | `GamepadFeature` bits: `LIGHT`, `PLAYER_LIGHTS`, `TRIGGER_EFFECTS`, `MOTION`, `TOUCHPAD`, `HAPTICS` |
| `setGamepadLight(pad, r, g, b)` | light bar, 0..255 |
| `setGamepadPlayerLights(pad, n)` | player 1..4, 0 = none lit |
| `setGamepadTriggerEffect(pad, trigger, mode, start, strength, end, frequency)` | `OFF`, `RESISTANCE`, `WEAPON` (gives way at `end`), `VIBRATION` (`frequency`); all numbers 0..1 |
| `setGamepadMotionEnabled(pad, on)` | the sensors; off until asked for |
| `getGamepadTilt(pad, axis)` | how the pad is held: `PITCH` and `ROLL`, radians |
| `getGamepadGyro(pad, axis)` | how fast it turns, rad/s |
| `getGamepadAccel(pad, axis)` | acceleration with gravity, g |
| `getGamepadTouchCount(pad)`, `getGamepadTouch(pad, finger, part)` | fingers 0 and 1: `X`, `Y` (0..1 from the top left), `ACTIVE` |

- **Requests belong to the pad**: they are forgotten when it disconnects. Every effect ends, and the
  sensors go off, when the game exits, the pad leaves or the app goes to the background; back in front, the requests
  a pad still has apply again. A light nobody set is left to the system.
- **Motion** drains the pad's battery, so switch it off when the game stops reading it. While it is off all
  motion reads 0.
- **Which way is positive**, on every platform. The axes are right-handed, for a pad lying in front of the
  player: **X points right, Y up out of the buttons, Z towards the player**, as in SDL and in Sony's reports. A
  turn is positive counter-clockwise, seen from the positive end of its axis.

  | The player | Tilt | Gyro |
  |---|---|---|
  | raises the top edge (cable, triggers) | `PITCH` positive | X positive |
  | turns it left like a steering wheel: left side down, right side up | `ROLL` positive | Z positive |
  | turns the pad to the left, flat on the table | none | Y positive |

  Lying face up, pitch and roll are 0 and the acceleration is (0, 1, 0). Held upright facing the player, pitch is
  PI/2, and roll is still the angle of a steering wheel (the gyro then counts that turn about Y, the axis
  that points at the player).
- **Tilt or gyro?** Tilt answers "how is it held" and does not drift: the gyro carries it from moment to moment and
  gravity corrects it, less the harder the pad is shaken. Gyro answers "how fast is it
  turning" and is the one for quick aiming. **There is no yaw angle**: nothing in a pad knows which way it faces, so
  a yaw added up from the gyro drifts within seconds. A game that adds one up itself needs a button to centre it.
- **Tests**: `injectGamepadMotion(pad, gx, gy, gz, ax, ay, az)` and `injectGamepadTouch(pad, finger, x, y, active)`
  work like `injectGamepadAxis`, without a pad. Each motion sample counts as 1/60 s.

| Platform | Extras |
|---|---|
| macOS, iOS, tvOS, visionOS | all of them through GameController, as far as pad and system have them. **Not run with a real pad yet** |
| macOS, PlayStation pads read over HID | all of them from the pad's own reports. **Not run with a real pad yet** |
| Windows | PlayStation pads: all of them from the pad's own reports, USB and Bluetooth. Xbox-style pads (XInput): `HAPTICS`, nothing else. **Not run with a real pad yet** |
| Linux | what the kernel's driver and the player's access rights allow (below): rumble, motion and touch as a rule, light, player lights and trigger effects often not. **Not run with a real pad yet** |
| Android | rumble (Android 8), light, player lights and motion (Android 12), once the game's Activity has the current `BloomGamepads.kt` (below). **Not run with a real pad yet, and the Kotlin side is not compiled by CI** |
| Web | `HAPTICS` where the browser can; the Gamepad API has nothing for the others |

- **Apple**: trigger effects are the DualSense's. Whether a pad can show a player number is not something
  GameController says, so `PLAYER_LIGHTS` is reported for the DualSense, Nintendo and MFi pads. A
  finger exactly in the middle of the touchpad reads as none: GameController has no other sign for "not
  touching". The remote may report motion too, without a gyro (GCMotion says which); its axes are not checked.

## For platform backends

A backend reports each pad once per poll through
`InputState::set_pad(pad, Some(&PadFrame) | None)` (`native/shared/src/input.rs`):
a `PadFrame` carries the kind, the six axes in the convention above and a
`u16` with bit `n` set for button `n` (`input::BUTTON_*`). `set_pad` handles
pad 0 versus pads 1..3, release-on-disconnect, and leaves injected input alone
when there is no pad 0. Edges, dead zone and connection events then come from
the shared code; a backend never computes them.

Rumble: `pad_rumble_mut(pad)` returns the request `(low, high, seconds left)`;
the backend drives the motors and counts `seconds` down.

Extras: after `set_pad`, a backend calls `pad_extras[pad].report(&ExtrasFrame, dt)`
(`native/shared/src/pad_extras.rs`) with the pad's `FEATURE_*` bits, a `MotionSample` in the axes above and the
fingers, and makes the pad show `pad_extras[pad].outputs()` whenever that changes. Tilt, clamping
and forgetting on disconnect are done there. A backend that is not in front, or is ending, shows
`PadOutputs::default()`. The sensors run only while `outputs().motion` is set.

Pad numbers: a backend reading several kinds of source hands numbers out with
`input::PadSlots` (lowest free number on connect, kept until disconnect, never
handed on in the poll that lost the pad; call `begin_poll` first), so a
lone pad is pad 0 whatever it is. Apple platforms use `pad_maps::ApplePadNumbers`
instead: the same rules, except that a remote gives pad 0 up to a full pad and
takes it back when no full pad is left.

Mapping: `native/shared/src/pad_maps.rs` turns raw values into a `PadFrame` for
Apple, XInput, Linux and the web (`pad_maps_hid.rs`: for a pad read element by
element over HID), with no I/O, so it is tested without a pad. A new
backend puts its mapping there, with a test that names every button. One more
test there checks that the names in `src/core/pads.ts` are `input::BUTTON_*`.

PlayStation pads from raw HID reports: `native/shared/src/hid_pads.rs` parses
DualShock 4 / DualSense input reports (USB and Bluetooth), motion with the pad's
calibration and touchpad included, and builds one output report for rumble, light, player lights
and trigger effects together (`HidOutput::next`, `output_report`), with no I/O, for any platform that can read HID
(`native/windows/src/hid_pads.rs` does the Windows I/O). `hid_writer.rs` is what stands between the frame and the
thread that writes: the latest wish only, and a `rest` at exit that waits until the effects have ended.

## Platform status

| Platform | Source | Pads | Kind | Rumble |
|---|---|---|---|---|
| Windows | XInput (Xbox-style pads) + HID (DualShock 4, DualSense; any other gamepad without rumble, by the layouts of `pad_maps_hid.rs`) | 4 | yes | yes |
| macOS | GameController + HID (pads it leaves out, below) | 4 | yes | pads with haptics, and every DualShock 4 and DualSense, over HID where need be (below) |
| iOS | GameController | 4 | yes | pads with haptics; else pad 0 as taps of the phone |
| tvOS / visionOS | GameController, remotes too | 4 | yes | pads with haptics (below) |
| Linux | evdev (`/dev/input/event*`); `/dev/input/js0` where that may not be read | 4 (js0: 1) | from its name | pads whose driver has force feedback |
| Web | Gamepad API, pads with the "standard" mapping | 4 | from the id | where the browser has `playEffect("dual-rumble")` |
| Android | key and motion events, once the game's Activity passes them on (below) | 4 | from the vendor id | pads whose motors Android drives (below) |

- **Windows**: a PlayStation pad's output reports are written by a thread of its own, so a frame never waits for a
  slow Bluetooth pad. All effects end, on XInput pads too, while a window of another program is in front, and when
  the game ends: at the first `windowShouldClose()` that says so, or when the program returns from its main function. A
  game that calls `process.exit()` without having closed its window, or crashes, may leave a PlayStation
  pad's last effect running. Buttons and sticks are read in the background too, motion and touch are not.
  A pad that another program holds exclusively (some pad remappers do that) is not seen.
- **Android**: the engine side is ready but has never run with a pad. The events
  arrive in the game's own Activity, so each game copies
  `docs/android/BloomGamepads.kt` and follows the two steps at its top. Without
  that no pad is read, and B on a pad acts as Back. MISC is the DualShock 4's
  touchpad click only.
- **Android, rumble, lights and motion**: the same file does them, with three more functions of the bridge. A
  shell with an older copy goes on working without them. The engine gives the Activity one number per pad
  (`nativePadOutput`), which a thread there asks for sixty times a second while the Activity is in front, so everything ends
  in onPause and comes back in onResume. Motion is reported for PlayStation and Nintendo pads, whose axes the kernel's
  drivers document. What Android has no way for: trigger effects, the touchpad (it moves the mouse
  pointer), and giving a light back the colour it had (it goes dark). A DualSense shows a player's number as one of its five
  lamps, and `setGamepadPlayerLights(pad, 0)` leaves them as they are.
- **macOS, pads GameController leaves out**: some pads are listed by the system's
  HID layer but never turn up in GameController (an 8BitDo Ultimate 2C Wired on
  macOS 27, though GameController says it supports it). Those are read over HID
  (`native/macos/src/hid_pads.rs`), two seconds after they appear without
  GameController listing them, and given back the moment it does, so no pad
  counts twice. A GCController doesn't say which device it stands for, so the two
  lists are matched by name, then kind, then number of pads.
  The layout comes from SDL's database of known pads
  (`native/shared/assets/gamepads/macos_mappings.txt`, zlib licence, notice
  inside); an unknown gamepad gets the common layout, and an unknown joystick is
  left alone. GUIDE is read here. A PlayStation pad read over HID rumbles
  (the reports of `native/shared/src/hid_pads.rs`); the others do not. Such a
  pad keeps its last report, so its motors and other effects stop while another app is in front
  (a request still running resumes when the game is back) and when the game
  exits; a crash cannot stop them.
  `BLOOM_PAD_HID_DUMP=1` prints each pad HID lists, once: its ids, its report
  descriptor and its output and feature elements (what rumble would be written
  to). It opens nothing, so it asks for no permission.
  **Permissions:** opening a HID device can make macOS ask the player for "Input
  Monitoring". The engine opens only a pad that GameController leaves out, and a
  PlayStation pad whose rumble GameController can't play, at its first rumble (next
  point), so nobody else is asked. If the player refuses, the pad stays silent and the log
  says where to allow it, once; nothing is opened again for rumble before the app's next start. A sandboxed app (the Mac App Store) also needs the
  entitlements `com.apple.security.device.usb` and, for wireless pads,
  `com.apple.security.device.bluetooth`.
- **macOS, rumble when the system's haptics refuse**: on some Macs no haptic engine of any pad starts
  (`NSCocoaErrorDomain` 4097: the system's haptics service can't be reached), in any app. The log gives the
  error, once per pad. A DualShock 4 or DualSense then rumbles through its own output reports
  (`native/macos/src/hid_pads_rumble.rs`); other pads stay still.
  - GameController comes first. After a refusal while the game is in front it isn't asked again until the pad
    connects anew, so the two never play together and no request waits for another failure.
  - The pad is opened beside GameController, not seized, and nothing is read from it. The reports name the motors
    only, so light, player lights and trigger effects stay. The rumble ends as that of the pads above does: at its
    time, while another app is in front, and at exit.
  - Which HID device a GCController is, is worked out by model, then name, once both lists have been the same for two
    seconds (`native/shared/src/pad_hid_match.rs`); a rumble before that is not felt. Equal pads
    are told apart when they were connected one after the other. **Equal pads that were all there when the
    game started, or came together, do not rumble**, since it could be the wrong player's; the log says to
    unplug one and connect it again.
  - Tried by hand: a DualSense over USB takes such reports while GameController has it, in an app that already had
    the permission. Not tried: Bluetooth, a DualShock 4, two equal pads, an app without the permission.
- **Apple rumble**: a GameController pad with haptics of its own (`GCController.haptics`, Core
  Haptics; DualSense, Xbox and other current pads) plays its rumble there
  (`native/shared/src/apple_pad_haptics.rs`). With left and right handle haptics the low motor plays
  on the left and the high one on the right; with one, the stronger of the two plays. The engines run
  on a thread of their own, so a frame never waits for one to start. Remotes and older pads have no
  haptics and play nothing.
- **Apple**: MISC is the touchpad click of a DualShock 4 or DualSense. GUIDE (Xbox, PS, Home) is
  read, but the system comes first: it may open its own overlay or launcher and pass nothing on, and then GUIDE never
  reads as held. Don't put anything a player needs on it. Neither has run with a real pad yet. Until December 2026 the d-pad was
  12–15 there; a game that uses those numbers must switch to the names.
- **Linux, what a pad needs** (`native/linux/src/pads.rs`, `pad_writer.rs`; not run with a real pad yet):

  | | From | Access |
  |---|---|---|
  | sticks, buttons | the pad's evdev node | systems with logind give it to whoever sits at the machine |
  | rumble | force feedback of the same node; ends by itself if the game crashes | the same, for writing |
  | motion, touchpad, touchpad click (MISC) | the driver's other nodes: hid-playstation, hid-sony (DualShock 4), hid-nintendo (motion), hid-steam (Steam Deck's motion) | the same |
  | light, player lights | `/sys/class/leds`; the player lights of hid-nintendo too | root as a rule: needs a udev rule |
  | trigger effects, and lights without such a rule | `/dev/hidraw*` of a DualSense or DualShock 4 | needs a udev rule; Steam's package brings one |

  `getGamepadFeatures` says what is there; lights and hidraw are looked for until five seconds after the pad appeared. The
  desktop may use the touchpad as a mouse at the same time. Pads are looked for once a second, on a thread of its own, and written to
  on another, so no frame waits. Effects end while another window has the keyboard (X11's focus) and when
  the game exits. Under Steam Input the pads Steam passes on as virtual ones are left out
  (`SDL_GAMECONTROLLER_IGNORE_DEVICES`).
- **Linux** maps by the kernel's button and axis codes, not by the driver's
  order. A device that reports joystick codes (`BTN_TRIGGER` and up) instead of
  gamepad codes has no known layout: its buttons are ignored. A pad without a
  driver of its own reports gamepad codes in whatever order its maker chose, so
  its buttons can be in the wrong place. Wheels and pedals are read too, after the pads found with them:
  X is the left stick, Z and RZ the right one, accelerator and brake the triggers; an axis the kernel
  calls wheel, throttle or rudder has no place and is ignored. Pedals without a button count only on USB,
  since a laptop's accelerometer looks the same.
- **Web**: the browser lists a pad only after the player has pressed a button on
  it, and none inside a frame whose permissions policy forbids `gamepad`. A pad
  the browser has no standard mapping for is ignored. MISC is the button after
  the standard 17, on Xbox, PlayStation and Nintendo pads only.
  Rumble goes through `Gamepad.vibrationActuator`; whether a browser has that for a pad is what `HAPTICS`
  says. The browser may refuse it until the player has touched the page or the pad, and ends it when the page is
  hidden. Its trigger motors (`"trigger-rumble"`, Xbox pads) are not used: they are not what
  `setGamepadTriggerEffect` promises. **Not run with a real pad yet.**
