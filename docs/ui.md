# Runtime UI

Import from `@bloomengine/engine/ui`, the package root or `@bloomengine/engine/core`.
Create the context after the engine window exists. Register styles once and keep
their numeric handles. Declare the current screen between `uiBegin` and `uiEnd`
each frame, then call `uiDraw` before `endDrawing`.

## Menu

```ts
import {
  uiCreate, uiDestroy, uiStyle, uiBegin, uiEnd, uiDraw, uiPop,
  uiBeginColumn, uiBeginOverlay, uiText, uiButton, uiProgress,
  uiSlider, uiToggle, uiFocus, uiBack, UiAlign
} from '@bloomengine/engine/ui'

const ui = uiCreate(128)
const centre = uiStyle(ui, { align: UiAlign.CENTER })
const panel = uiStyle(ui, {
  width: -90, maxWidth: 480, padding: 24, gap: 12, background: 0x0d1b32ef
})
const heading = uiStyle(ui, { fontSize: 36, foreground: 0xffd18aff })
const control = uiStyle(ui, { minHeight: 56, accent: 0xffd18aff })
let page = 0
let music = 70
let subtitles = true

function menu() {
  uiBeginColumn(ui, 1, panel, 0, "Main menu")
  uiText(ui, 2, "Last Light", heading)
  if (uiButton(ui, 3, "Continue voyage", control)) page = 1
  if (uiButton(ui, 4, "Settings", control)) page = 2
  uiPop(ui)
}

// Call once per frame after beginDrawing() and scene submission.
function drawInterface() {
  uiBegin(ui)
  uiBeginOverlay(ui, 100, centre)
  if (page === 0) menu()
  else if (page === 1) hud()
  else if (page === 2) settings()
  else dialogue()
  uiPop(ui)
  uiEnd(ui)
  uiDraw(ui)
}

// During shutdown, before closeWindow()
function closeInterface() { uiDestroy(ui) }
```

The overlay centres its child on both axes. With an automatic height the
column fits its content. Call `uiFocus(ui, 3)` **once** when restoring focus
on the menu, during that screen's declaration. Repeating it every frame
would override the player's navigation.

## HUD

```ts
const gauge = uiStyle(ui, { height: 38, fontSize: 16 })
let hull = 0.82
let oil = 0.43

function hud() {
  uiBeginColumn(ui, 10, panel, 0, "Ship")
  uiText(ui, 11, "Cape Meridian")
  uiProgress(ui, 12, "Hull", hull, gauge)
  uiProgress(ui, 13, "Lantern oil", oil, gauge)
  uiPop(ui)
}
```

A HUD with no interactive controls leaves keyboard and controller navigation
to gameplay. To pin it to the top left, declare it directly in the implicit
safe root with a fixed height and an `x` and `y` offset.

## Settings

```ts
function settings() {
  uiBeginColumn(ui, 20, panel, 0, "Settings")
  uiText(ui, 21, "Settings", heading)
  music = uiSlider(ui, 22, "Music", music, 0, 100, 5, control)
  subtitles = uiToggle(ui, 23, "Subtitles", subtitles, control)
  if (uiButton(ui, 24, "Back", control) || uiBack(ui)) page = 0
  uiPop(ui)
}
```

## Dialogue

```ts
function dialogue() {
  uiBeginColumn(ui, 30, panel, 0, "Dialogue")
  uiText(ui, 31, "Keeper", heading)
  uiText(ui, 32, "The tide is turning. Guide the fleet through the channel before dawn.")
  if (uiButton(ui, 33, "Continue", control)) page = 1
  uiPop(ui)
}
```

## Declaration and layout

* `uiCreate(capacity = 512, tv = false)` reserves two reusable node arenas.
  Capacity counts all declarations including containers, up to 65,536.
  A context handle becomes invalid at `uiDestroy(ui)`. Each widget needs a
  stable positive 32-bit integer ID unique within its context. Use item IDs
  in reordered lists. Omitted nodes leave the tree at the next publication.
* `uiBegin(ui, dt)` routes the frame’s events against the last published layout. The optional
  delta is in seconds and defaults to the engine frame delta. The first
  declaration establishes the hit targets. `uiEnd(ui)` lays out and publishes.
  `uiErrors(ui)` reports rejected declarations and unbalanced pushes or pops.
  An invalid or over-capacity container skips its subtree through its matching pop.
* `uiBeginRow`, `uiBeginColumn`, `uiBeginOverlay` and `uiBeginScroll` take
  `(ui, id, style = 0, flags = 0, label = "")`. Close each with `uiPop(ui)`.
  Rows and columns pack on one axis. Overlay children use absolute offsets
  and paint in declaration order. Scroll is a vertical clipped column with
  wheel, touch drag and focus reveal. Give it a bounded height.
* `uiText(ui, id, text, style, flags)` wraps to its available width using
  Bloom's Unicode line breaks. All labels use rustybuzz, including Latin
  kerning when the font supplies it. Control labels occupy a single line.
  `uiImage(ui, id, texture.handle, style, flags, label)` stretches a texture
  to the content box. Supply meaningful alternative text.
* `uiButton(ui, id, label, style, flags)` returns activation for this frame.
  Toggle returns the next boolean and slider the next number. Pass the
  current value after the label and, for sliders, the minimum, maximum
  and positive step. Progress takes a fraction in [0, 1]. Style and flags
  are optional and default to zero. Combine `UiState.DISABLED` and
  `UiState.HIDDEN` with bitwise OR. Both propagate to descendants.
  Hidden nodes take no layout space.
* `uiStyle(ui, record)` registers a context-local style. Width and height
  are logical pixels, zero for automatic sizing, or negative percentages
  (`-50` means half the parent's inner extent). Set `minWidth`, `maxWidth`,
  `minHeight`, `maxHeight`, uniform `padding`, `margin` and `gap`. Positive
  `grow` weights share spare space. Automatic children shrink to their
  minimum when space is short. Use `align` across the flow and `justify`
  along it with `UiAlign.START`, `CENTER` or `END`. The default cross-axis
  alignment is `STRETCH`. Containers with `clip: true` intersect their
  inner rectangle with the inherited clip. `x` and `y` offset a child.
* Theme fields are `font` (font handle), `fontSize`, `foreground`,
  `background`, `accent`, `hover`, `pressed` and `scrim`. Colours are sRGB
  `0xRRGGBBAA`. Pressed fill takes priority over hover. Focus adds a ring.
  For focused, hovered, pressed or disabled controls, if the label contrast
  on the selected fill is below 4.5:1, the renderer uses whichever of black
  and white gives higher contrast. Use opaque fills for predictable contrast
  over arbitrary scenes. Reuse styles and strings. A new shaped run, wrap
  width, glyph or longer label can allocate when it first appears.

## Input and TV

The first meaningful D-pad, left-stick, SOUTH or EAST input claims one
seat until disconnect. `uiActiveSeat(ui)` returns its pad index or -1.
The stick engages at 0.55 and releases at 0.35. Directions repeat after
350 ms and every 90 ms thereafter. SOUTH, Enter, Space and Siri Remote
click confirm. EAST, Escape and the remote Menu button set `uiBack(ui)`.
On tvOS keep the platform's Menu exit policy at the top level and use
`setMenuButtonExits(false)` from core on inner screens.

Tab advances in declaration order. Arrows move spatially, with priority
for perpendicular overlap, then centre distance, then lower ID.
`uiNeighbours(ui, up, down, left, right)` after a control sets explicit
destinations. Zero leaves a direction automatic. Left and right adjust
a focused slider. `uiFocused(ui)` returns the ID or zero. The two-tone
ring follows focus. Each mouse press or touch targets the topmost eligible
control and activates on release over it. A slider keeps drag capture
outside its bounds.

Poll gameplay **after** UI input. Gate pointer and keyboard handling with
`uiWantsPointer(ui)` and `uiWantsKeyboard(ui)`. Check
`uiButtonConsumed(ui, button, pad = 0)` and `uiKeyConsumed(ui, key)`
before acting on individual controls. Keep the context alive when closing
a menu. Consumed presses stay latched until release even on an empty screen.
Scroll views claim the wheel over their content.

## Output and safe area

`uiMetric(ui, UiMetric.REVISION)` changes when the frame's display metrics
change. Read `WIDTH`, `HEIGHT`, `OUTPUT_WIDTH`, `OUTPUT_HEIGHT`, `TOP`,
`RIGHT`, `BOTTOM` and `LEFT` from that same snapshot. The safe root uses
platform screen units. Layout snaps edges using the actual output-to-logical
ratio. Do not multiply by display scale again.

Desktop minimum text and ring thickness are 12 and 2 logical pixels.
Mobile GPU classes use 16 and 3. tvOS selects TV mode automatically.
Pass `true` as the second argument of `uiCreate` for another TV host.
TV mode uses 5% title-safe margins on each edge when all four system
insets are zero. Minimum text size is the larger of 24 and height / 36.
Ring thickness is the larger of 4 and height / 240. Read them with
`UiMetric.MIN_TEXT` and `UiMetric.RING`.

`uiDraw` uses the identity 2D transform and restores the camera and clip.
The display-referred sRGB overlay follows tonemapping and all post effects.
Scene render scale, TAA, upscalers, exposure, bloom and depth of field do
not process UI. **Output scale below 1 reduces the actual output surface.
Text is then upscaled with the frame.**

## Semantics and scope

`uiSemanticRevision(ui)` changes at publication. Until the next `uiEnd`,
read the immutable snapshot in declaration order from index zero through
`uiSemanticCount(ui) - 1`. Use `uiSemanticLabel(ui, index)` for a string
and `uiSemantic(ui, index, UiField.ROLE)` for a numeric field. Other fields
include ID, PARENT (zero for the safe root), VALUE, MIN, MAX, STEP, STATE,
ACTIONS, X, Y, WIDTH, HEIGHT, SCROLL and SCROLL_MAX. Decode roles with
`UiRole`, flags with `UiState` and the action mask with `UiAction`.
Label queries copy strings and belong outside a per-frame drawing loop.

Editable fields, IME and font fallback chains remain future work. The
separate watchOS renderer has ABI stubs only.

## Screen readers

On iOS, tvOS and macOS the UI is exposed to VoiceOver. Nothing needs to be
switched on: the controls, texts with a label and images with a label are
read in declaration order with their widget labels, and sliders and progress
bars say their number. Add what a label alone does not say:

```ts
uiText(ui, 43, strings.settings, heading);
uiAccessibility(ui, 43, "", "", "", UiAccessibility.HEADER);
music = uiSlider(ui, 45, strings.music, music, 0, 100, 5, button);
uiAccessibility(ui, 45, "", music.toString() + "%");
subtitles = uiToggle(ui, 48, strings.subtitles, subtitles, button);
uiAccessibility(ui, 48, "", "", strings.subtitleHint);
```

`uiAccessibility(ui, id, label, value, hint, flags)` applies to a node
declared this frame, after it and before `uiEnd`. Empty strings keep the
defaults. `UiAccessibility.HEADER` marks a heading, `DECORATIVE` hides a node
from screen readers and `CHECKBOX` presents a toggle as a checkbox. Texture
handles, key codes and dropdown indices are never spoken: give a binding or
dropdown its current choice as the value. VoiceOver reads the contents of
rows, columns and scroll views flat; a scroll view with something to scroll
pages with VoiceOver's scroll gesture on iOS and tvOS. Rows of a virtual list
are exposed only while they are declared.

VoiceOver's actions arrive in the ordered input queue and act on the node
they name, whatever has the controller focus: activate, increment and
decrement, scroll a page, and Escape (one Back, never two when the remote's
Menu reports the same press). A node removed or replaced by another under
the same id refuses an action that was meant for the old one:
`UiField.GENERATION` changes when an id is reused.

VoiceOver has its own focus. It never moves the controller focus or a seat.
While VoiceOver runs, the controller ring is not drawn, so only VoiceOver's
frame shows. Navigating the UI with a key or pad brings the ring back until
VoiceOver next moves or acts. Without VoiceOver the ring always follows focus.
`uiAccessibilityFocused(ui)` is the id it is on (`uiFocused(ui)` stays the
controller's), and `uiAccessibilityFocus(ui, id)` moves it at the next
`uiEnd`. Opening a modal moves it into the modal; closing it returns it to
where it was. When its node goes away it moves to the next one. A
VoiceOver-focused node that is scrolled out of view is scrolled in.

`uiAnnounce(ui, message)` speaks a short message; the newest 16 wait while
VoiceOver is busy. Value changes update in place without moving VoiceOver.

On tvOS, while VoiceOver runs and accessible UI is on screen, the Siri
Remote's directions and Select belong to VoiceOver: Bloom's own remote
navigation stops, anything held is released, and it resumes once the remote
has been let go. A full gamepad keeps Bloom's navigation. Menu works as
before (`setMenuButtonExits`).

`getAccessibilityPreference(AccessibilityPreference.SCREEN_READER_RUNNING)`
tells whether VoiceOver runs, and `SUPPORTED` (`AccessibilityCapability`
bits) whether this platform has a bridge and can tell. `REVISION` changes
when either does. Text scale, contrast and reduced motion report their
defaults until they are read from the system.

Not yet: the web, Android, Windows and Linux report no bridge, and a UIKit
or AppKit view supplied by a host (`bloom_attach_native`) gets no elements.

## Ordered input

Platforms write to `InputState.events` alongside the existing polling state.
`EventQueue::push` stamps a monotonic time in seconds. Use `push_at` for a
recorded timestamp. Each call to `InputState::begin_frame` publishes a
read-only batch, numbered from 1. Arrivals after the fence go into the next
frame. Each context processes the batch once against the last committed
geometry. A resize suppresses fresh presses on stale rectangles.

The ring and read buffer each hold 512 records. On overflow the oldest
pending record drops, `uiQueueOverflow(ui)` counts the losses and the UI
cancels ongoing gestures before routing the remaining batch. The queue
holds key edges and OS repeats, Unicode scalar values, pointer phases and
positions, wheel deltas, pad transitions, device changes, Back, remote
presses and focus loss. Characters are available for future editing.
The legacy character and wheel accumulators remain available to raw callers.

A pad poll emits device changes, then changed buttons in number order,
then axis crossings, all at the poll time. Right Y also reports changes of
speed. A polled controller cannot report transitions the hardware never
exposed between samples. Remote Enter and its Space mirror represent one
click. Apple and Android touch-to-mouse mirrors stay in the legacy state.

`uiButton` still returns a boolean. `uiActivationCount(ui, id)` counts all
activations in the current batch, even when both press and release arrive
between frames. Two taps toggle twice and leave the original value.
Read results before the next `uiBegin`.

## Focus scopes and Back

`uiBeginScope(ui, id, flags, defaultFocus = 0, style = 0)` lays out children
as an overlay. End with `uiPop(ui)`. Set `UiScope.MODAL` to restrict keyboard,
controller navigation, explicit neighbours and pointer targets to the
topmost scope. Declare it after the content it covers. Combine with
`UiScope.RESTORE_FOCUS` to return to the opener when the game omits the
scope. If that ID is gone or disabled the enclosing scope's default or
first eligible child takes focus. Nest scopes for submenus.

Only controls inside the top modal show focus, hover and press. A modal's
optional `scrim` tints the whole viewport, including the safe insets, before
its own background and children draw. It defaults to transparent. For
example, use `scrim: 0x020817b8` to dim the scene behind a popup.

`uiBack(ui)` reports Escape, EAST or remote Menu. `uiBackScope(ui)` gives
the top scope ID, or zero without a scope. The game decides when to omit
a modal. Check the ID so one press cannot dismiss both a popup and its
settings screen. Key capture handles cancellation first.

## Scroll and virtual rows

Scroll containers draw a proportional thumb and clip their children.
A wheel notch requests 36 logical pixels. Unused movement bubbles to
the enclosing scroll view. A touch moving over six logical pixels vertically
cancels the child click. A slider keeps drag capture. After a flick,
velocity decays exponentially with time in seconds. The right stick scrolls
the focused container. Focus movement reveals clipped descendants.
`uiSetReducedMotion(ui, true)` removes inertia and applies wheel movement
immediately. Focus reveal is always immediate.

Give a virtual list an explicit height for an exact range on its first
frame. Use a single fixed-height control for each logical row. The list
sets its height and removes row margins, growth and gaps. Declare stable
IDs based on the item, never the recycled slot. The range includes one
extra row on either side when available. `uiFocusListRow` takes a zero-based
index and must precede `uiBeginList` in the frame that should reveal it.

```ts
// Register once
const list = uiStyle(ui, { height: 320 })
// During declaration, jump once on a search result
if (found >= 0) uiFocusListRow(ui, 70, found)
let row = uiBeginList(ui, 70, tracks.length, 40, list)
while (uiListRow(ui, row)) {
  if (uiButton(ui, 1000 + row, tracks[row])) selected = row
  row++
}
uiPop(ui)
```

## Ownership and controllers

Query after routing. `uiKeyConsumed`, `uiButtonConsumed` and
`uiPointerConsumed(ui, pointerId)` stay true through the release frame,
even if the control disappears. Touch IDs are the sparse slots 0–9.
`UiPointer.MOUSE` is 10 for the primary mouse button. Additional buttons
use 10 plus their button index. `uiRemainingWheel(ui)` returns unclaimed
notches for this frame without draining the raw accumulator. Use one
wheel source in gameplay to avoid handling a delta twice.

`uiGameKeyDown(ui, key)` and `uiGamePadButtonPressed(ui, button, pad = 0)`
filter the corresponding raw polls by ownership and modal state. A passive
HUD leaves gameplay input alone. For virtual controls, skip a touch slot
when `uiPointerConsumed` is true.

To opt into split screen, call `uiBindSeat(ui, scopeId, pad)` once per
player, using four distinct non-modal scope IDs and pads 0–3. Each player
navigates and repeats in that scope. `uiSeatFocused(ui, pad)` gives its
focused ID. A global modal suspends those seats. Bind scope zero to
release a pad. Disconnect cancels held activation and repeat. Rebuild
cached labels from `getGamepadButtonLabel` when `uiPromptRevision(ui)`
changes.

## Dropdown, rebinding and diagnostics

`uiDropdown` returns the selected index. Declare `uiDropdownPopup` once
after leaving the clipped content so it can overlay the whole screen.
It creates a modal scroll list while open, focuses the selected option
and returns focus on selection or Back. Reserve the popup ID, the next
ID for its list and one ID per option starting at popup ID + 2.
`uiDropdownOpen(ui)` gives the trigger ID, or zero.

Activating `uiKeyBinding(ui, id, label, value, style)` arms capture.
Show a prompt while `uiCapturing(ui) === id`. The next key or pad button
replaces the value. Escape and Back keep the original binding. Values
0–511 are key codes. Decode higher values with
`pad = Math.floor((value - 512) / 16)` and `button = value % 16`.

Combine `UiDebug.FOCUS`, `UiDebug.HIT` and `UiDebug.ROUTING` with bitwise
OR in `uiSetDebug(ui, flags)` for focus outlines, hit rectangles and
routing logs respectively. Zero disables them and is the default.

## Full example · Last Light

[The runnable example](../examples/runtime-ui/main.ts) uses one UI context
for the whole voyage. Begin voyage opens the keeper's dialogue. Either
choice enters the HUD. Pause or Back opens the pause menu above it.
Settings is reachable from the title and pause screens. Its last option
starts focused, so scroll up to reach Music. Try a new lantern key,
change the dialogue text size or turn on reduced motion. The audio
sliders and subtitle toggle demonstrate storing preferences.

The complete interface below uses the example's window, coast drawing
and imports. The Rust golden fixture uses the same controls over the
deterministic Phase 1 coast.


```ts
const ui = uiCreate(48);
const phone = getScreenWidth() < getScreenHeight();
const gold = 0xffd18aff;
const ink = 0x0d1b32f5;
const modal = uiStyle(ui, { width: -100, height: -100, align: UiAlign.CENTER, background: 0x07132577 });
const overlay = uiStyle(ui, { width: -100, height: -100, align: UiAlign.CENTER, scrim: 0x020817b8 });
const panel = uiStyle(ui, { width: -92, maxWidth: 460, padding: 24, gap: 12, background: ink });
const title = uiStyle(ui, { width: -92, maxWidth: 460, x: phone ? 16 : 76, y: phone ? 314 : 172,
  padding: 24, gap: 12, background: ink });
const hud = uiStyle(ui, { width: 274, height: 202, x: 16, y: 16, padding: 16, gap: 8, background: ink });
const heading = uiStyle(ui, { fontSize: phone ? 34 : 40 });
const small = uiStyle(ui, { fontSize: 15, foreground: gold });
const copy = uiStyle(ui, { fontSize: 18, foreground: 0xc0d7eaff });
const button = uiStyle(ui, { height: 52, fontSize: 18, accent: gold });
const primary = uiStyle(ui, { height: 52, fontSize: 18, background: gold, foreground: 0x14223aff });
const modalAction = uiStyle(ui, { height: 52, fontSize: 22, background: gold, foreground: 0x000000ff });
const gauge = uiStyle(ui, { height: 28, fontSize: 16, accent: gold });
const scroll = uiStyle(ui, { height: 292, gap: 8 });
const popup = uiStyle(ui, { width: -80, maxWidth: 340, height: 212, padding: 20, gap: 8, background: 0x081329ff });
const sizes = ["Small", "Medium", "Large"];
const flags = UiScope.MODAL | UiScope.RESTORE_FOCUS;
const TITLE = 0, VOYAGE = 1, PAUSE = 2, SETTINGS = 3, DIALOGUE = 4;
let page = TITLE;
let previous = TITLE;
let music = 70;
let effects = 45;
let subtitles = true;
let reduced = false;
let size = 1;
let binding = 76;
let oil = 0.43;
let hull = 0.82;
let lantern = false;

function titleScreen(): void {
  uiBeginColumn(ui, 1, title);
  uiText(ui, 2, "THE  NORTHERN  PASSAGE", small);
  uiText(ui, 3, "Last Light", heading);
  uiText(ui, 4, "Carry the last flame to Cape Meridian before the tide turns.", copy);
  if (uiButton(ui, 5, "Begin voyage", primary)) page = DIALOGUE;
  if (uiButton(ui, 6, "Settings", button)) { previous = TITLE; page = SETTINGS; }
  uiPop(ui);
}

function voyage(): void {
  uiBeginColumn(ui, 10, hud);
  uiText(ui, 11, "03   /   CAPE  MERIDIAN", small);
  uiProgress(ui, 12, "Hull", hull, gauge);
  uiProgress(ui, 13, "Lamp oil", oil, gauge);
  if (uiButton(ui, 14, "Pause", button) || (page === VOYAGE && uiBack(ui))) page = PAUSE;
  uiPop(ui);
}

function pause(): void {
  uiBeginScope(ui, 20, flags, 24, overlay);
  uiBeginColumn(ui, 21, panel);
  uiText(ui, 22, "VOYAGE   /   03", small);
  uiText(ui, 23, "Paused", heading);
  if (uiButton(ui, 24, "Resume voyage", modalAction) || uiBackScope(ui) === 20) page = VOYAGE;
  if (uiButton(ui, 25, "Settings", button)) { previous = PAUSE; page = SETTINGS; }
  if (uiButton(ui, 26, "Return to title", button)) page = TITLE;
  uiPop(ui);
  uiPop(ui);
}

function bindingLabel(): string {
  if (uiCapturing(ui) === 50) return "Press a key or button...";
  if (binding === 76) return "Lantern     /     L";
  if (binding < 512) return "Lantern     /     Key " + binding.toString();
  return "Lantern     /     " + getGamepadButtonLabel(Math.floor((binding - 512) / 16), binding % 16);
}

function settings(): void {
  uiBeginScope(ui, 40, flags, 47, modal);
  uiBeginColumn(ui, 41, panel);
  uiText(ui, 42, "LAST  LIGHT   /   OPTIONS", small);
  uiText(ui, 43, "Settings", heading);
  uiBeginScroll(ui, 44, scroll);
  music = uiSlider(ui, 45, "Music", music, 0, 100, 5, button);
  effects = uiSlider(ui, 46, "Effects", effects, 0, 100, 5, button);
  subtitles = uiToggle(ui, 48, "Subtitles", subtitles, button);
  reduced = uiToggle(ui, 49, "Reduce motion", reduced, button);
  uiSetReducedMotion(ui, reduced);
  binding = uiKeyBinding(ui, 50, bindingLabel(), binding, button);
  size = uiDropdown(ui, 47, "Text size  /  " + sizes[size] + "  +", size, button);
  uiPop(ui);
  const backStyle = uiDropdownOpen(ui) === 47 ? button : primary;
  if (uiButton(ui, 51, "Back", backStyle) || uiBackScope(ui) === 40) page = previous;
  uiPop(ui);
  uiDropdownPopup(ui, 47, 60, size, sizes, overlay, popup, button);
  uiPop(ui);
}

const compact = uiStyle(ui, { fontSize: 16, foreground: 0xc0d7eaff });
const large = uiStyle(ui, { fontSize: 22, foreground: 0xc0d7eaff });
function dialogue(): void {
  uiBeginScope(ui, 30, flags, 35, modal);
  uiBeginColumn(ui, 31, panel);
  uiText(ui, 32, "LIGHTHOUSE   /   03", small);
  uiText(ui, 33, "The keeper", heading);
  uiText(ui, 34, "The outer channel is clear, but the fleet is still in the fog. Will you light the beacon or sail out to meet them?",
    size === 0 ? compact : size === 1 ? copy : large);
  if (uiButton(ui, 35, "Light the beacon", modalAction)) { oil = 0.43; hull = 0.82; page = VOYAGE; }
  if (uiButton(ui, 36, "Sail into the fog", button)) { oil = 0.78; hull = 0.61; page = VOYAGE; }
  if (uiBackScope(ui) === 30) page = TITLE;
  uiPop(ui);
  uiPop(ui);
}

while (!windowShouldClose()) {
  beginDrawing();
  clearBackground(Colors.BLACK);
  coast(getScreenWidth(), getScreenHeight());
  setMenuButtonExits(page === TITLE);
  uiBegin(ui);
  if (page === TITLE) titleScreen();
  else if (page === SETTINGS) settings();
  else if (page === DIALOGUE) dialogue();
  else {
    voyage();
    if (page === PAUSE) pause();
  }
  uiEnd(ui);
  if (page === VOYAGE) {
    if (binding < 512) lantern = uiGameKeyDown(ui, binding);
    else if (uiGamePadButtonPressed(ui, binding % 16, Math.floor((binding - 512) / 16))) lantern = !lantern;
  }
  uiDraw(ui);
  endDrawing();
}
uiDestroy(ui);
closeWindow();
```

## Reproducing the checks

From `native/shared` on a GPU host, run
`cargo test --release --test golden_render -- ui:: --nocapture`.
The matrix compares both TAA render scales byte for byte and checks
nine original PNGs plus ten full-sample references. Example captures go to `target/ui/` at the repository root.
Run `cargo test --release --test ui_perf -- --ignored --nocapture` for
native CPU timings through the scalar exports. This measures input,
declaration, layout, publication and CPU draw submission. The List-55 and
List-10000 workloads declare the same 54 visible rows and one guard.
The queue microbenchmark times timestamped pushes and draining separately
from rendering. Allocation counts cover warmed native code. These tests
exclude Perry execution, platform event collection and GPU submission.
