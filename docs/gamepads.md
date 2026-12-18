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
DualShock 4 / DualSense input reports (USB and Bluetooth) and builds their
rumble reports, with no I/O, for any platform that can read HID
(`native/windows/src/hid_pads.rs` does the Windows I/O).

## Platform status

| Platform | Source | Pads | Kind | Rumble |
|---|---|---|---|---|
| Windows | XInput (Xbox-style pads) + HID (DualShock 4, DualSense) | 4 | yes | yes |
| macOS | GameController + HID (pads it leaves out, below) | 4 | yes | pads with haptics, and PlayStation pads read over HID (below) |
| iOS | GameController | 4 | yes | pads with haptics; else pad 0 as taps of the phone |
| tvOS / visionOS | GameController, remotes too | 4 | yes | pads with haptics (below) |
| Linux | `/dev/input/js0` | 1 | from its name | no |
| Web | Gamepad API, pads with the "standard" mapping | 4 | from the id | no |
| Android | key and motion events, once the game's Activity passes them on (below) | 4 | from the vendor id | no |

- **Android**: the engine side is ready but has never run with a pad. The events
  arrive in the game's own Activity, so each game copies
  `docs/android/BloomGamepads.kt` and follows the two steps at its top. Without
  that no pad is read, and B on a pad acts as Back. MISC is the DualShock 4's
  touchpad click only.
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
  pad keeps its last report, so its motors stop while another app is in front
  (a request still running resumes when the game is back) and when the game
  exits; a crash cannot stop them.
  `BLOOM_PAD_HID_DUMP=1` prints each pad HID lists, once: its ids, its report
  descriptor and its output and feature elements (what rumble would be written
  to). It opens nothing, so it asks for no permission.
  **Permissions:** opening a HID device can make macOS ask the player for "Input
  Monitoring". The engine opens only a pad that GameController leaves out, so
  nobody else is asked. If the player refuses, the pad stays silent and the log
  says where to allow it. A sandboxed app (the Mac App Store) also needs the
  entitlements `com.apple.security.device.usb` and, for wireless pads,
  `com.apple.security.device.bluetooth`.
- **Apple rumble**: a GameController pad with haptics of its own (`GCController.haptics`, Core
  Haptics; DualSense, Xbox and other current pads) plays its rumble there
  (`native/shared/src/apple_pad_haptics.rs`). With left and right handle haptics the low motor plays
  on the left and the high one on the right; with one, the stronger of the two plays. The engines run
  on a thread of their own, so a frame never waits for one to start. Remotes and older pads have no
  haptics and play nothing.
- **Apple**: GUIDE and MISC are not read through GameController. Until December 2026 the d-pad was
  12–15 there; a game that uses those numbers must switch to the names.
- **Linux** maps by the kernel's button and axis codes, not by the driver's
  order. A device that reports joystick codes (`BTN_TRIGGER` and up) instead of
  gamepad codes has no known layout: its buttons are ignored. A pad without a
  driver of its own reports gamepad codes in whatever order its maker chose, so
  its buttons can be in the wrong place.
- **Web**: the browser lists a pad only after the player has pressed a button on
  it, and none inside a frame whose permissions policy forbids `gamepad`. A pad
  the browser has no standard mapping for is ignored. MISC is the button after
  the standard 17, on Xbox, PlayStation and Nintendo pads only.
