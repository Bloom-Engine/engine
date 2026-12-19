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
* `uiBegin(ui, dt)` polls input against the last published layout. The optional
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
  `background`, `accent`, `hover` and `pressed`. Colours are sRGB
  `0xRRGGBBAA`. Reuse styles and strings. A new shaped run, wrap width,
  glyph or longer label can allocate when it first appears.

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
ring follows focus. Mouse or one active touch presses the topmost eligible
control and activates on release over it. A slider keeps drag capture
outside its bounds.

Poll gameplay **after** UI input. Gate pointer and keyboard handling with
`uiWantsPointer(ui)` and `uiWantsKeyboard(ui)`. Check
`uiButtonConsumed(ui, button, pad = 0)` and `uiKeyConsumed(ui, key)`
before acting on individual controls. Keep the context alive when closing
a menu. Consumed presses stay latched until release even on an empty screen.
The UI reads the wheel only over a scroll container.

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

Phase 0+1 exposes semantic data for inspection. Platform accessibility
bridges, action dispatch, editable fields, IME, font fallback chains,
ordered input events, independent multiplayer focus, virtual lists and
modal focus scopes remain future work. The separate watchOS renderer
has ABI stubs only.

## Reproducing the checks

From `native/shared` on a GPU host, run
`cargo test --release --test golden_render -- ui:: --nocapture`.
The matrix compares both TAA render scales byte for byte and checks
nine PNG references. Example captures go to `target/ui/` at the repository root.
Run `cargo test --release --test ui_perf -- --ignored --nocapture` for
native CPU timings through the scalar exports. This measures input,
declaration, layout, publication and CPU draw submission. The benchmark
excludes Perry execution, platform event collection and GPU submission.
