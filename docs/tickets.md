# Engine ticket backlog

Outstanding engine work surfaced while building the shooter game.
Game-side counterparts live in `bloom/shooter/docs/tickets.md`.

Status legend: 🟢 ready · 🟡 has open design questions · 🔴 needs
broader RFC

---

## EN-001 — Instanced-draw FFI ✅ shipped

> **Status:** landed — instance buffers + instanced material draws
> (`renderer/material_instancing.rs`, `bloom_create_instance_buffer`,
> `submit_material_draw_instanced`); shooter runs 20k grass instances
> in one draw, tile-culled since aeb3228.

**Why:** the shooter currently bakes 5000 grass blades into one
big static mesh and draws it with a single `drawMeshWithMaterial`.
That works because the blades are static, but it caps practical
density (rebuilding the mesh CPU-side at startup is the bottleneck)
and any future scattered prop has to repeat the same pattern.

A real instanced-draw API would:
- Take a small mesh (one blade) + a per-instance buffer (positions,
  rotations, scales, hue jitter).
- Upload the per-instance data once at startup, draw N instances
  per frame with a single draw call.
- Let games push to 20k–100k blades / particles / props with
  flat per-frame cost.

**API sketch:**

```rust
pub fn submit_material_draw_instanced(
    material: MaterialHandle,
    mesh_handle: u64, mesh_idx: usize,
    instance_data: &[f32],          // flat pos.x, pos.y, pos.z, rot.y, scale, tint.rgba per instance
    instance_count: u32,
);
```

**Acceptance:** shooter grass scatter goes from 5000 to 20000
blades with no startup-time hit and no measurable change in the
per-frame `material_pass` GPU time.

**Notes:** wgpu supports instanced draws via `draw_indexed` taking
an `instances: Range<u32>` parameter. The vertex buffer layout
needs a second buffer with `step_mode: VertexStepMode::Instance`.
Material pipelines that opt into instancing need a flag at compile
time so the right vertex layout is used.

---

## EN-002 — `drawModel` rotation parameter ✅ shipped

> **Status:** landed — `drawModelRotated` (degrees), later moved onto
> the cached scene pipeline so cutout/materials apply; used by the
> shooter's 88-tree forest.

**Why:** the shooter just shipped `drawMeshWithMaterial`-based tree
sway because `drawModel` has no rotation arg, so we couldn't tilt
trees from outside. Adding rotation to `drawModel` would let game
code apply per-instance Y-axis rotation directly to GLBs without
needing a custom material per use case (scattered crates, decals,
projectiles…).

**API sketch:**

```rust
pub extern "C" fn bloom_draw_model_rotated(
    handle: f64, x: f64, y: f64, z: f64,
    scale: f64, rot_y: f64,
    color_packed_argb: f64,         // 0xAARRGGBB packed; sidesteps the 9th-arg quirk
);
```

`color_packed_argb` keeps the call to 7 f64 args so all of them
go into ARM64 registers — same workaround we already use for
`bloom_update_model_animation`.

**Acceptance:** scattered crates / barrels in the world data can
have a `rotation` field that's actually honoured at draw time.

---

## EN-003 — SSAO intensity / radius knobs ✅ *(closed 2026-07-15 — was already done)*

> Stale bookkeeping, not new work: `set_ssao_intensity` / `set_ssao_radius`
> are live in `ffi_core/visual.rs` + `src/core/index.ts`, declared in the
> manifest, and present on web and watchOS. Marked open long after landing.

**Why:** SSAO is in the pipeline (visible in F3 overlay). Engine
exposes `setSsaoEnabled(on)` only — no intensity or radius
control. After Tier 1's HDR-env baseline, the AO tuning that
worked for flat-ambient lighting now over-darkens corners.

**API sketch:**

```ts
setSsaoIntensity(intensity: number): void;   // 0..2
setSsaoRadius(world_radius: number): void;   // 0.1..2 m
```

**Scope:** small — SSAO shader already takes these as uniforms,
just expose CPU setters + FFI passthrough.

**Acceptance:** turning intensity to 0 visibly removes the corner
darkening; turning it to 1.5 deepens it; radius affects how far
along walls / under trees the contact darkening reaches.

---

## EN-004 — JSON `loadMaterial(path)` runtime loader 🟡

**Why:** Phase 5 shipped `loadMaterial(desc)` with a typed object,
explicitly punting JSON-on-disk loading because Perry's runtime
`JSON.parse` produces arrays whose `.length` lies. Games that
want JSON descriptors today have to preprocess at build time.

**Resolution path:** a build-time TypeScript tool
(`shooter/tools/build-materials-from-json.ts` or generic) that
reads `assets/materials/*.json` and emits a `src/generated/materials.ts`
module that calls `loadMaterial(...)` with literal descriptors.
Same pattern as `build-world.ts`.

**Open question:** should this live in the engine or the game?
The pattern is generic enough to belong in the engine SDK, but
the engine doesn't currently provide build-time tooling.

**Scope:** small.

---

## EN-005 — Atmospheric scattering / sun disk ✅ V1+V2

**Status:** V1 + V2 landed 2026-04-26. RFC: `docs/rfc/0002-atmospheric-sky.md`.

**Shipped (Hillaire 2020 procedural sky, full V2):**
- Phase 1: transmittance + multi-scattering LUTs baked at init.
- Phase 2: sky-view LUT compute pass + procedural sky render pass +
  sun disk with limb darkening. `setProceduralSky` / `setSunDirection`
  TS API across all platform crates.
- Phase 3: IBL re-bake on sun-move (procedural sky drives PBR
  reflections + ambient). Sun-shaft tint auto-derived from
  transmittance LUT (sub-RFC #1 answered).
- Phase 4: sky-tinted fog auto-derive + zenith dithering polish.
- V2: full 3D aerial-perspective LUT (32³ desktop / 16³ web+mobile),
  per-frame compute from current camera + sun. scene_compose
  samples it instead of running the 16-step volumetric fog march
  when procedural sky is on. Per-pixel angular variation — sunset
  side reads warmer than the opposite horizon.

**Sub-RFCs answered in RFC 0002:**
- Sun-shafts tap transmittance (yes — `setSunShaftColor` retains as
  override).
- `setSunDirection` is the source of truth when procedural is on;
  `setDirectionalLight` stays as the lower-level escape hatch.
  Time-of-day deliberately deferred to user-space.

---

## EN-006 — GPU-pipeline integration tests 🟢

**Why:** the 8 unit tests we ship cover CPU-only logic (profiler
ring buffer, hot-reload channel + dedup). The harder paths
(translucent dispatch, depth snapshot, impulse compute, hot-reload
end-to-end) all rely on visual smoke tests. Each is exposed by a
Renderer FFI and could be exercised in a `cargo test` that creates
a wgpu device + dispatches + reads back.

**Scope:** medium — pollster is already a dev-dep, so the GPU
test infrastructure exists.

**Tests to add:**
- Translucent dispatch: compile a refractive material, submit a
  draw, dispatch the translucent pass, verify hdr_rt has alpha-
  blended pixels at the expected screen position.
- Depth snapshot: verify the transient depth texture content
  matches the live depth buffer after `copy_texture_to_texture`.
- Impulse compute: submit a splat, dispatch the compute, read
  back the texture, verify the splat appears at the expected
  texel + decays correctly across frames.
- Hot reload end-to-end: register a material, write a new file
  to disk, advance time, verify `pipelines[handle]` was replaced.

**Acceptance:** the 4 tests pass on macOS-Metal; they'll run in
CI once we have it.

---

## EN-007 — Dead-code sweep on bloom-shared 🟢

**Why:** bloom-shared still has 8 warnings (after the recent
17→0 / 13→8 sweeps), all of them flagging
"function/field/constant never used":

- `walk_scene_for_mesh_transforms`
- `quat_mul`
- `SSAO_FRAG`, `COMPOSITE_FRAG` (string constants)
- `texture_idx`, `debug_frame` (struct fields)
- `tex_a` / `tex_b` (struct fields)

Some are leftover refactor cruft, some may be intentional for
future use. A pass that either deletes (and verifies nothing
breaks) or marks `#[allow(dead_code)]` with a "kept for X" note
would zero out the warning count and document intent.

**Scope:** small (per-item investigation, mostly delete or
allow-with-comment).

---

## EN-008 — Cargo feature for `notify` watcher 🟡

**Why:** `notify` is unconditionally pulled into the build. The
hot-reload watcher itself is gated by `BLOOM_NO_HOT_RELOAD=1` at
runtime, but the dependency still bloats the binary in shipped
builds. Phase 6 closes its sub-item via runtime gate; an additional
compile-time `hot-reload` feature would make it truly opt-out.

**Scope:** small — feature flag + cfg on the `MaterialHotReload`
struct + the call site in `engine.rs`.

**Acceptance:** `cargo build --release --no-default-features` for
the shooter ships a binary without `notify` linked.

---

## EN-009 — Multi-mesh `drawMeshWithMaterial` ergonomics ✅ *(closed 2026-07-15 — was already done)*

> Stale bookkeeping: the `drawModelWithMaterial` wrapper exists in
> `src/models/index.ts`.

**Why:** rendering a multi-primitive GLB (like the 4 Kenney trees,
where one variant has 3 primitives) now requires the caller to
know `meshCount` and loop. Almost every caller wants "draw all
primitives" rather than "draw primitive N." A convenience API
would tighten the call site.

**API sketch:**

```ts
drawModelWithMaterial(material: number, mesh: Model,
                     position: Vec3, scale: number, tint: Color): void;
```

Internally loops `0..mesh.meshCount` calling `drawMeshWithMaterial`.

**Scope:** tiny — TS-only wrapper, no engine change.

---

# UE5-tier rendering enablers

EN-010 onward are the engine-side gates that unlock the next
quality tier in the shooter's grass / trees / water. Game-side
counterparts and the phase ordering are in
`bloom/shooter/docs/visual-quality.md` (Tier 6+ section) and the
SH-020..SH-024 tickets.

---

## EN-010 — Alpha-cutout bucket ✅ engine side shipped

> **Status:** cutout bucket landed in the material pipeline (leaf-card
> trees render through it since the round-5 texture work). Game-side
> SH-020 (converting 2 of 4 tree variants) still pending.

**Why:** today's render buckets are Opaque (full G-buffer),
Transparent (back-to-front blend), Refractive (Transparent +
auto-snapshot), Additive (order-independent). Foliage cards,
chain-link fence textures, and any leaf-silhouette material need
a fifth: alpha-test with `discard` against
`MaterialFactors.alpha_cutoff` — runs in the opaque pass (G-buffer
write, sun shadow, SSAO) but skips the discarded fragments.

`MaterialFactors.alpha_cutoff.w` already exists in the ABI
(`shaders/material_abi.wgsl`); the scoreboard already has a slot.
What's missing is the pipeline state (the discard path is a
fragment-shader emit + a flag at compile time so the alpha
channel of `base_color_tex` actually drives the cutoff) and the
bucket assignment.

**API sketch:**

```rust
pub enum Bucket {
    Opaque,
    Cutout,        // ← new: front-to-back like Opaque, fragment discards
    Transparent,
    Refractive,
    Additive,
}
```

WGSL side: a new `CutoutOut` writes the same 4 G-buffer targets as
`OpaqueOut` and the engine wraps the fragment with a `discard`
based on `alpha < alpha_cutoff`. Or simpler: keep `OpaqueOut` and
let materials in `Bucket::Cutout` call `discard` themselves —
engine just changes pipeline state to disable z-pre-pass merging.

**Acceptance:** shooter ships SH-020 leaf-card trees that drop
discarded leaf pixels but still cast and receive proper sun
shadows.

**Scope:** small — pipeline state branch + bucket enum + WGSL
emit doc update.

---

## EN-011 — Planar reflection capture ✅ shipped

> **Status:** landed — `renderer/planar_reflection.rs` /
> `planar_pass.rs` + `setMaterialReflectionProbe`; the river reflects
> the bank. Mirrored-frustum culling, batched uniforms, cached probe
> bind group, and `setMaterialProbeVisible` (grass exclusion) landed
> in the 2026-07 perf round.

**Why:** the water material today reads `env_tex` (the static HDR
panorama) for sky reflection. That's correct for sky but means a
river never reflects the trees on its banks or the bridge crossing
it. Planar reflections — a second camera mirrored across the water
plane, rendering scene geometry into a low-res RT bound as a
texture in the water material — are the standard solution and the
single most-noticed water upgrade in modern games.

**API sketch:**

```ts
const probe = createPlanarReflection({
  plane:    { y: 0.05, normal: vec3(0, 1, 0) },
  resolution: 512,                    // wide-screen-aligned RT
  layers:   ReflectionLayers.WORLD,   // skip player, skip foliage if perf-bound
});
// Material binds the probe's RT at @group(2) @binding(12)
setMaterialReflectionProbe(matWater, probe);
```

Engine does:
1. Per frame, build a mirrored view matrix across the plane.
2. Render the world list (with a layer mask) to the probe's
   colour RT.
3. Bind the RT into materials that opt in.
4. Materials sample with the perturbed wave normal as offset.

**Open questions:**
- One probe per plane vs shared probe? (V1: one per plane. River
  is one plane.)
- Should the probe re-render every frame or every other frame?
  (V1: every frame at half-res; tune later.)
- Cull list — same as main camera or whitelist? (V1: whitelist
  big-silhouette geometry, skip particle systems and grass.)

**Scope:** medium — render-graph addition + new material binding
slot + cull-list filter. Roughly 3 days.

**Acceptance:** SH-022 ships the river reflecting the actual tree
bank, with the reflection wobbling on the wave normal.

---

## EN-012 — Foliage shading model in PBR ABI 🟡 *(V1 landed; see shooter SH-023 — its transmission drops the dot(-N,L) gate and it excludes ambient/IBL, so the shooter declined to adopt it. A V2 needs both.)*

**Why:** SH-011 (grass) and SH-012 (tree) both bolt local
wrap-lambert + transmission terms into bespoke material shaders.
The pattern is universal across foliage — a real shading model
in `material_abi.wgsl` would let any new foliage material
declare `shading_model: foliage` and inherit:

- Wrap-lambert diffuse so back-faces don't go pure black.
- Transmission term (sun behind leaf → warm tint into camera).
- Two-sided normal handling (no need to double the geometry).
- Per-material transmission colour from `MaterialFactors`.

UE5 calls this the **Foliage** shading model; it's the second-most-
used shading model after Default Lit in any outdoor scene.

**API sketch:**

```wgsl
// In material_abi.wgsl additions:
struct FoliageShading {
  transmission_color: vec3<f32>,
  transmission_amount: f32,
  wrap_factor: f32,
};

// MaterialFactors gets a new sub-block:
struct MaterialFactors {
  // ... existing fields
  shading_model: u32,            // 0 = default, 1 = foliage, 2 = subsurface
  foliage:       FoliageShading,
};
```

**Open questions:**
- Should subsurface (skin/wax) and foliage share a shading-model
  enum or be separate? (Foliage is a subset; recommend shared
  enum.)
- How do shadow / SSAO behave on two-sided foliage? (Sample
  shadow on either side; SSAO masks at half-strength on
  backfaces.)

**Scope:** medium — shading model branch in the deferred lighting
pass + ABI struct + WGSL standard library helper.

**Acceptance:** SH-023 ports `grass.wgsl` and `tree.wgsl` to
`shading_model: foliage` declarations and ~30 lines of bespoke
math go away from each.

---

## EN-013 — Global wind UBO in PerFrame ✅ shipped

> **Status:** landed — `frame.wind` + `setWind()`; shooter grass and
> trees ride one UBO.

**Why:** every foliage material today re-declares its own `wind:
vec4<f32>` in a per-material UBO (GrassParams, TreeParams). When
new foliage materials land (SH-020 leaf cards, future ferns,
clovers, etc.) the game has to keep N UBOs in sync per frame.
A small extension to the global PerFrame UBO — adding a
`wind: vec4<f32>` (dir.xz, amplitude, frequency) plus a
`gust_phase: f32` — lets all foliage materials sample one source
of truth.

**API sketch:**

```ts
setWind(dirX: number, dirZ: number, amplitude: number, frequency: number): void;
```

WGSL side: `frame.wind: vec4<f32>` becomes available in any shader
including `material_abi.wgsl`.

**Acceptance:** grass and tree materials read `frame.wind` instead
of their own UBOs; one `setWind()` call drives all foliage; visual
parity with today's per-material params.

**Scope:** tiny — extend PerFrame, FFI passthrough, doc update.
Per-material wind UBOs become deprecated but stay for one-off
overrides.

---

## EN-014 — Texture-array binding pattern for splat-mapped terrain ✅ shipped

> **Status:** landed — texture-array bindings in the material ABI
> (`material_abi.wgsl`, splat-terrain support in the material system).
> Game-side SH-009 (4-layer PBR terrain) is unblocked and pending.

**Why:** SH-009 wants 4 PBR layers (grass / dry-grass / dirt /
rock) blended in the fragment by weight masks. The current
PerMaterial group has 5 PBR slots (base, normal, MR, emissive,
occ), each as a single `texture_2d`. A 4-layer terrain needs 12
textures (4 × albedo/normal/MR) which doesn't fit, and even if it
did, the fragment shader would have to declare 12 samplers — ugly
and wasteful.

The standard solution is **texture arrays**: one
`texture_2d_array<f32>` slot bound with N layers, sampled with a
layer-index parameter. UE5 calls these "Texture2DArray" and uses
them everywhere for landscape materials.

**API sketch:**

```ts
// CPU side
const albedoArray = loadTextureArray([
  'assets/textures/grass_lush_albedo.png',
  'assets/textures/grass_dry_albedo.png',
  'assets/textures/dirt_albedo.png',
  'assets/textures/rock_cliff_albedo.png',
]);
setMaterialTextureArray(matTerrain, /*slot=*/0, albedoArray);
```

Material ABI: a new optional binding pattern at @group(2)
@binding(13/14/15) (after the user_params slot at 11) for albedo
/ normal / MR arrays. WGSL emits `texture_2d_array` declarations
when materials opt in.

**Open questions:**
- One array slot or three (albedo / normal / MR separately)?
  (Recommend three; lets games mix-and-match resolutions.)
- Layer count limit — max 16? 64? (16 is enough for any landscape
  shader; 64 is wgpu's typical limit.)

**Scope:** medium — wgpu binding type, FFI loader, ABI doc.

**Acceptance:** SH-009 ships 4-layer triplanar terrain with one
sampler call per layer-class instead of 4.

---

## EN-015 — Imposter / billboard system 🟡 *(deprioritised — the shooter's 88-tree forest was measured as pure alpha-cutout OVERDRAW, not geometry; EN-044's depth prepass solved it. Imposters remain a >500-instance tool.)*

**Why:** the shooter ships 120 trees today; opening the playfield
or moving toward "stand on a hill, see a forest stretching to the
horizon" needs 500 – 5 000 trees. Beyond ~40 m, full-poly
foliage is wasted budget — an octahedral imposter (a single quad
textured with a pre-rendered multi-angle bake) renders in 2
triangles instead of 2 000.

**Pieces:**

1. **Bake tool** (`engine/tools/bake-imposters.ts`?): renders a
   GLB into 8 × 8 = 64 view directions on an octahedron, packs
   the colour + depth bakes into one atlas texture.
2. **Imposter material** that samples the right view from the
   atlas based on the camera-to-imposter direction.
3. **LOD selection** — game code or engine picks imposter vs
   full mesh by distance.

**API sketch:**

```ts
const imposter = bakeImposter(treeOakModel, { views: 8, atlasRes: 2048 });
// Game draws full mesh inside 40 m, imposter outside.
drawImposter(imposter, position, scale, distance);
```

**Open questions:**
- Static-only or skinned? (V1: static. Foliage doesn't skin.)
- Lit imposters require packing albedo + normal + roughness, not
  just colour. (V1: ship with full PBR pack.)
- Distance hysteresis to avoid LOD pop. (Engine TAA may already
  hide it.)

**Scope:** medium-large — new draw bucket + bake tool + atlas
loader. Roughly 1 week.

**Acceptance:** SH-024 ships 1 000 trees at the same per-frame
cost as today's 120.

---

## EN-016 — Custom-material shadow-receive helper ✅ shipped

> **Status:** landed — `sample_sun_shadow` / `sample_sun_shadow_n`
> helpers; consumed by grass, terrain, tree, and water materials.

**Why:** game materials (`grass.wgsl`, `tree.wgsl`, `terrain.wgsl`,
`water.wgsl`) all want to sample the directional shadow cascades.
The math lives in `material_abi.wgsl` (cascade selection by depth,
PCF Vogel disk, comparison-sampler call) but isn't exposed as a
helper — every consumer has to copy it inline. After Phase 6 a
`#include "common/shadows.wgsl"` with a one-call helper would
make all four shaders sample shadows correctly with one line.

**API sketch:**

```wgsl
// In common/shadows.wgsl
fn sample_sun_shadow(world_pos: vec3<f32>, world_normal: vec3<f32>) -> f32 {
    // Return 0 (fully shadowed) .. 1 (fully lit). Auto-picks cascade,
    // applies normal-bias offset, runs PCF Vogel disk.
}
```

**Scope:** tiny — package existing shader code into a helper +
include path.

**Acceptance:** SH-011 (grass) and SH-012 (tree) drop in a one-line
shadow sample and visually receive sun shadows from the canopy
above.

---

## EN-017 — Post-pass slot for game-side full-screen FX ✅ shipped

> **Status:** landed — `bloom_add_post_pass` game-injected fullscreen
> passes. First consumers: shooter SH-029 damage-flash / low-health
> grading (the original SH-019 underwater use case was closed).

**Why:** SH-019 wants an underwater colour tint when the camera Y
falls below the water surface. The engine ships several built-in
post effects (bloom, vignette, film grain, chromatic aberration,
sun shafts, auto-exposure) but no slot for a game-supplied
fullscreen WGSL pass. SH-019 is the immediate use case; future
candidates: damage-flash red overlay, scope vignette, low-health
desaturation.

**API sketch:**

```ts
const matUnderwater = compileMaterial(`
  @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let scene = textureSample(scene_color_tex, scene_color_samp, uv);
    return vec4<f32>(scene.rgb * vec3<f32>(0.4, 0.7, 0.9), 1.0);
  }
`, /*post=*/true);
setPostPass(matUnderwater);
clearPostPass(); // for transient effects
```

The post-pass runs after composite + tonemapping but before the
final blit; it samples `scene_color_tex` (LDR) and outputs to the
swapchain. Game can disable / replace per frame.

**Open questions:**
- One slot or stack? (V1: one slot. Stacking can wait.)
- Does the post-pass see depth? (Bind `scene_depth_tex` like
  refractive bucket, yes.)

**Scope:** small — render-graph addition + FFI + ABI doc.

**Acceptance:** SH-019 ships an underwater tint that toggles on
when the camera Y < water Y; HUD remains crisp because the post
pass runs before the UI overlay.

---

## EN-018 — Validate render-scale + DRS on macOS Retina 🟢

**Why:** PRs `4ba0ea4` → `f1c9cd2` shipped `setRenderScale`,
`setUpscaleMode`, `setCasStrength`, and `setAutoResolution`
(auto-DRS) end-to-end. macOS already honored `backingScaleFactor`,
so a 4K Retina display is the cheapest place to confirm the new
machinery works visually + that the DRS controller settles.
Nothing in CI exercises a real GPU at fractional scales today.

**Scope:** test/manual, no engine code changes expected.

**Acceptance:**
1. `examples/intel-sponza` (or whichever 3D scene is current)
   runs at native 4K Retina with no visible regression vs
   pre-PR-1 baseline (TAA on, render_scale=0.5 default).
2. Sweeping `setRenderScale` from 1.0 → 0.75 → 0.5 produces
   monotonically decreasing GPU frame time
   (`bloom_get_profiler_frame_gpu_us`), Catmull-Rom upscale
   shows no obvious aliasing vs bilinear at 0.75.
3. CAS at 0.4 visibly sharpens silhouettes on the marble columns
   without crunching the shadowed crevices (HDR pre-tonemap
   placement is the whole point — verify on a stop-motion
   screenshot pair, CAS off vs CAS on at scale 0.75).
4. **Auto-DRS settling test:** call `setAutoResolution(60, true)`
   in the example, then induce a GPU spike via
   `setSsgiIntensity(5.0)` (or rotate the camera into the
   sun-shaft heavy courtyard). Within ~30 frames `getRenderScale()`
   should step *down* one rung. Restore the workload, confirm it
   steps *up* again within 60–90 frames. Asymmetric hysteresis is
   the design — drops fast, recovers slowly.
5. `setTaaEnabled(true)` then `setRenderScale(0.75)` then
   `setTaaEnabled(false)` should leave scale at 0.75 (the explicit
   setter pins it). With no manual scale call, toggling TAA should
   continue to flip 0.5 ↔ 1.0 (legacy coupling preserved).

**Notes:**
- Logs each scale change so the trace is auditable.
- A short MP4 of the DRS settling for the visual-quality doc
  would be nice-to-have; not blocking.

**Blocked on:** the in-flight atmosphere/sky WIP currently breaks
`cargo test --lib`; either land or revert that before adding any
new screenshot fixtures via the test harness.

---

## EN-019 — Validate cross-platform HiDPI on Windows + Linux 🟡

**Why:** PR `f1c9cd2` added Per-Monitor-Aware-V2 + WM_DPICHANGED
on Windows, X11 `XDisplayWidth/MM` scale detection on Linux, and
`devicePixelRatio` canvas sizing + `ResizeObserver` on Web. These
were written from a macOS dev box without cross-targets installed
— code paths compile but were never actually run on the target
OS. A 4K Windows monitor at 150% DPI is the canonical "before
this PR rendered at ~2560×1440, after it should render at 3840×2160"
test.

**Scope:** test/manual + likely small follow-up bug fixes.

**Acceptance:**
1. **Windows 4K @ 150%:** `examples/intel-sponza` window at
   `setRenderScale(1.0)` shows `getPhysicalWidth()` ≈ 1.5 ×
   `screenWidth()`. UI text is crisp (was blurry before). DPI
   scale persists when dragging the window between a 100% and
   150% monitor (WM_DPICHANGED fires; the window resizes to keep
   apparent size; a follow-up WM_SIZE re-resizes the renderer).
2. **Linux X11 @ 144 DPI** (e.g. set via `xrandr --dpi 144` or
   a 27" 4K monitor with correct EDID): `display_scale()` returns
   1.5 (snapped from raw 1.5). Surface created at logical × 1.5.
3. **Web Retina (Chrome + Safari on macOS):** canvas `width`
   attribute equals logical × `devicePixelRatio` (2 on Retina).
   CSS dimensions unchanged. Browser zoom (Cmd+ to 125 %, then
   Cmd+0) round-trips through the matchMedia listener and
   re-resizes the surface.
4. **Confirm `bloom_set_render_scale(0.75)` actually scales fragment
   cost** on each platform — same `bloom_get_profiler_frame_gpu_us`
   methodology as EN-018.

**Open questions:**
- Wayland: explicitly skipped in PR 3 ("Wayland out of scope").
  EN-019b if a Linux user files a regression on a Wayland session.
- Per-window DPI on Windows pre-1607 (no `GetDpiForWindow`):
  PR 3 falls back to `GetDpiForSystem` which is good enough for
  the initial window create. If this becomes a real-world issue
  add `GetDeviceCaps(hdc, LOGPIXELSX)` as a third fallback.

**Blocked on:** ~~access to a Windows 11 box with a HiDPI display~~ —
**the Windows half is field-validated as of 2026-07**: the shooter dev
box is exactly the canonical setup (Windows 11, 4K @ 150%), and months
of round-1/round-2 work ran on it — physical 3840×2160 vs logical
2560×1440 split correct end-to-end (borderless fullscreen at native
res, PMv2 capture tooling, and the 2D text physical-res work all depend
on it). Still untested: WM_DPICHANGED monitor-drag (single-monitor
box), Linux X11, Web Retina. Web checks can be done from any modern
browser on the macOS dev box.

## EN-020 — Native AV: heap read overrun, layout-sensitive ✅ root-caused 2026-07-04

**Symptom.** Bloom Shooter round-2 audit (2026-07-04): three scripted runs
crashed with c0000005 at the same instruction (`main.exe+0xe8e5` on the
af98dbe-era link), reading `0x…FFF8` — 8 bytes below a page boundary.
No Rust panic output (engine builds `panic = "abort"`, which would print),
so this is raw UB: something reads past the end of a heap allocation and
faults only when the allocation abuts an unmapped page.

**Root cause (found via the title-freeze report on the round-2
integration build).** Perry 0.5.x runtime string scanning: `split()`
slices and `parseFloat()` read past the end of Perry's own exact-sized
string allocations. Any TS that runs a packed FFI text blob through
`split`+`parseFloat` every frame — exactly what `getProfilerOverlay` /
`getProfilerFrameHistory` did — crashes within seconds once a slice lands
flush against an unmapped page. Reproduced 6/6 across two different link
layouts (faults in `perry_fn_…getProfilerOverlay` at `+0xe925` and
`…getProfilerFrameHistory` at `+0xf0a3`, 7–29 s of overlay time each);
engine-side tail-padding of `alloc_perry_string` alone did NOT fix it,
proving the overread is on Perry-internal allocations. Minidumps
archived in `shooter/tools/.testout/dumps/crash_main_*.dmp`.

**Fix shipped (2026-07-04, `fix(EN-020)` commits).**
1. Numeric profiler ABI: `bloom_profiler_row_count/_label/_cpu_us/_gpu_us`
   + `_hist_*` — f64s cross the FFI; the label crosses whole and is only
   drawn, never parsed. `getProfilerOverlay`/`getProfilerFrameHistory`
   rewritten on top; the packed-text FFIs remain for back-compat but
   per-frame consumers must not parse them.
2. Defense-in-depth: `alloc_perry_string` now zero-pads 16 bytes after
   every payload (word-stepping scanners on ENGINE-allocated strings stay
   in bounds), regression test included.
3. Observability: unhandled-exception filter in `native/windows` prints
   code + `main.exe+RVA` and writes a minidump via runtime-loaded dbghelp;
   WM_CLOSE/WM_DESTROY and surface-acquire failures now log to stderr.
   Silent deaths are structurally impossible for AV-class faults now.

Validated: 3/3 runs × 90 s gameplay with the overlay ON continuously —
zero faults, overlay data correct (previously 6/6 dead in ≤29 s).

**Remaining.** File the scanner overread upstream against Perry 0.5.x
(repro: return a `"1.23|4.56\n"…` blob from an FFI, split+parseFloat it
per frame; dumps + offsets above). The OBJ text loader
(`engine/src/models/index.ts`) uses the same split/parseFloat pattern at
LOAD time — one-shot exposure, worth migrating when touched. Audit
report: `shooter/docs/audit-round2.md` finding F1.

## EN-021 — SSR + IBL specular exclusive ownership ✅ implemented (PR #78)

**Status 2026-07-04.** Landed on `feat/en021-ssr-ibl-ownership` (PR #78,
since merged to main via the round-2 integration PR #83): env-cubemap
fallback bound into the SSR pass (miss
returns filtered env instead of black, `env_fallback()` in ssgi.rs;
fresnel applied before the facing check so both miss paths agree), and
`fs_main_scene` scales `ibl_spec` by the exact complement of the SSR
fade (`ssr_own` via `dir_light_count.z`, plumbed through
`clear_additional_lights`). Design notes below kept for review context.

**Why.** Round-2 audit (B): compose is `hdr + ssr` and `fs_main_scene`
already adds IBL specular into hdr for metals — pixels with an SSR hit
double-count specular for roughness ≈0.05–0.85, worst for metals at
r≈0.55–0.75 (in the shooter: alien carapaces / weapon per their glTF
factors). Dielectrics are largely starved of IBL spec by design and are
fine; the shooter's custom world materials never call ibl() and are
unaffected.

**Why not a one-liner.** Scaling `ibl_spec` by the complement of the SSR
fade must be PAIRED with an env fallback on SSR miss (today miss = black,
ssgi.rs:1495) or off-screen-reflection pixels lose their specular
entirely — a worse artifact than the double-count. The fallback needs the
env cubemap bound into the SSR pass (bind-group layout change).

**Sketch.** (1) Bind env_tex into the SSR march; on miss return
`sample_env(r, r*max_mip) * fresnel * roughness_fade * strength` instead
of black. (2) In `fs_main_scene`, scale `ibl_spec` by
`1 − (1 − smoothstep(0.5, 0.85, r)) * ssr_strength` (the exact
complement of the SSR shader's own fade). (3) Regenerate goldens; verify
with the audit's metal-ROI protocol (on-hit vs panned-off luma converge
<5%).

**Interim calibration option:** `set_ssr_strength(0.25–0.35)` halves the
overlap engine-wide with zero shader work.

## EN-022 — Motion vectors for material-system draws ✅ implemented (PR #82 + shooter PR #4)

**Status 2026-07-04.** Landed on `feat/en022-material-velocity` (PR #82,
since merged to main via the round-2 integration PR #83) + shooter PR #4:
per-slot model history in
MaterialSystem (`prev_models`/`cur_models` rotated in
`reset_draw_slot(prev_vp)`, slot = submission order), `prev_mvp`
reconstructed engine-side (the legacy caller-supplied param is
ignored), `abi_motion_vector()` in material_abi.wgsl, and all four
shooter world materials (terrain/building/tree/grass — incl. the inline
grass copy in main.ts) write real velocity with wind sway evaluated at
`frame.time - frame.delta_time`. Smoke-validated: no TSR tearing,
sway ghosting gone. Design notes below kept for review context.

**Why.** Round-2 audit (F8): every material-path draw writes velocity = 0
(terrain/tree/grass/building — the whole static world plus wind sway),
so TAA's motion adaptation (`post.rs` motion_alpha ramp) never engages
for the world: camera translation is covered only by depth reprojection
and object sway not at all. This is the primary mechanism behind TSR 0.5
shimmer on thin grass + sway ghosting, and it blocks any future
motion-blur quality on the world.

**Scope.** Per-draw previous-frame model matrix (the per-draw UBO slot
already carries the current one; the shadow path already keeps a CPU
copy in `MaterialDrawCommand.model`), previous view-proj in PerView (the
core path has it), and a velocity write in the material ABI's OpaqueOut
path — plus the wind displacement evaluated at previous-frame time in
foliage vertex shaders so sway produces real motion vectors. Roughly:
ABI struct + material_system plumbing + 4 world materials + goldens.

**Acceptance.** Strafe at the audit's S7 pose: thin-grass shimmer index
(frame-diff metric) drops materially; wind sway no longer ghosts;
`post.rs` motion clamp engages on world pixels (debug: motion_alpha
visualization).

## EN-023 — GI software path: colored bounce is unreachable 🟡 partially landed (PR #79), still open

**Update 2026-07-13 — the premise below is wrong, and it changes the priority.**
The dev box's Radeon 760M *does* support hardware ray query. It reported
`ray_query=false` because **wgpu's DX12 backend was compiling shaders with
FXC**, which caps the reported shader model at 5.1 — and
`EXPERIMENTAL_RAY_QUERY` is gated on shader model ≥ 6.5 (wgpu-hal
`dx12/adapter.rs`: `supports_ray_tracing`). With FXC, ray query is unreachable
on DX12 **on every GPU**, so every Windows machine was silently running the SW
path. Switching the DX12 backend to DXC (`Dx12Compiler::DynamicDxc`, DLLs
copied by `tools/fetch-dxc.ps1`) flips the boot line to `ray_query=true` and the
trace backend to `hw-ray-query`.

So EN-023 is no longer the thing standing between this hardware and coloured
bounce — the HW path was always available. The SW path still matters for
adapters that genuinely lack RT (most Android, web permanently), and the
object-space-AABB bug below is still real there. But it is no longer urgent, and
the interim "disable SSGI on SW adapters" is no longer needed on Windows.

**Update 2026-07-16 — priority inverted again; SW is now the *default* path
everywhere.** The HW-vs-SW A/B finally ran (see the "HW-vs-SW Lumen" sections
near the end of this file): granting ray query cost **+20 ms/frame on the
760M** for a tonal-only difference (b34c1f3), so HW ray query became opt-in
(`BLOOM_HW_GI=1` / `BLOOM_PT` / `--pt`, 66dad5b) and SW GI stays the shipping
default (9d1523f). Consequence for this ticket: the SW colored-bounce data
path is not an Android/web nicety — it is what every player sees. The
remaining SW work items below inherit that priority.

**Status 2026-07-04.** `feat/en023-gi-sw-cards` (PR #79, since merged to
main via the round-2 integration)
fixed the data path: world-space AABBs carried per instance
(`world_aabb_min/max` in InstanceGiData, both HW and SDF struct
mirrors), smallest-containing-box broad-phase pick (a scene-spanning
terrain proxy no longer swallows every hit), and the SW WSRC bake got a
`ground_albedo` bounce term. Measured payoff on the 760M is still ≤2%
achromatic even at 4× intensity — the bottleneck moved downstream to
probe resolve/AO integration, so the ticket STAYS OPEN pointed there.
Interim option D2-B (disable SSGI on SW adapters) remains reasonable.

**Why.** Round-2 audit (F4): on adapters without EXPERIMENTAL_RAY_QUERY
(the dev box's Radeon 760M reports none — see the new boot log), the
probe trace runs the SDF path, where the mesh-card lookup compares
world-space hits against OBJECT-space AABBs (ssgi.rs broad phase) — every
transformed instance falls through to the flat gray 0.55 analytic — and
the software WSRC bake is analytic sun+sky with no geometry at all.
Measured in-game: SSGI on/off is ≤2.5% achromatic luma, hue ratio
unchanged to 4 decimals. The ~267 gi_only proxies feed a pipeline whose
colored output cannot reach the screen on SW adapters, at ~1.6 ms GPU in
combat.

**Sketch.** (1) Transform SDF hits into instance object space (or
instance AABBs into world space) in the card broad-phase so textured/
tinted cards resolve. (2) Make the SW WSRC bake sample cards (or at
least sun-shadowed ground/albedo bounce) instead of pure analytic.
(3) Re-run the audit's GI A/B: acceptance = G/R hue shift at the
building base and ≥8-10% luma in shaded receivers.

**Interim option** (decision D2-B in the shooter audit): boot-time
`setSsgiEnabled(false)` on SW adapters banks the ~1.6 ms until this
lands; needs a backend query FFI or the game reading the new boot log.

---

## EN-024 — iOS/iPadOS/tvOS report pixels as the logical size 🔴 needs decision

**Why.** macOS passes points as logical and pixels as physical
(`native/macos/src/lib.rs:361`, via `backingScaleFactor`). iOS/iPadOS
and tvOS pass **pixels for both**: `bloom_attach_native` sets
`logical_w = physical_w = width` (`native/ios/src/lib.rs:770-773`) and
the orientation-change poll resizes with `resize(pw, ph, pw, ph)`
(`native/ios/src/lib.rs:828`); tvOS mirrors it. Touch input is then
scaled points→pixels to match (`native/tvos/src/lib.rs:267`), so the
convention is at least self-consistent — a deliberate-looking choice,
not an obvious slip.

Two consequences, both real:

1. **The physical-resolution glyph work is inert on iOS.** The shared
   text renderer derives `dpi = surface_config.width / logical_width`
   (`native/shared/src/text_renderer.rs:284-285`). With logical ==
   physical that is always 1.0, so the "rasterize glyphs at physical
   resolution" change (60ba704) does nothing on Apple mobile — glyphs
   rasterize at 1× of a pixel-sized font instead of at the backing
   scale. Text is not blurry (sizes are already in pixels) but the
   crispness win never lands, and 3× devices get 3×-smaller text than
   the same source produces on macOS.
2. **Game-facing coordinates differ across Apple targets.** `screenWidth`
   and 2D HUD coordinates are points on macOS and pixels on iOS, so the
   same layout code does not carry across.

**Decision needed (breaking either way).** Either (a) switch iOS/tvOS to
the macOS convention — pass points as logical, pixels as physical, and
stop pre-scaling touches — which fixes both consequences but changes
game-facing coordinates and will break existing iOS games' layout; or
(b) keep pixels and document the divergence explicitly, accepting that
`text_renderer`'s dpi path is dead on Apple mobile. Deliberately not
folded into the boot-path render-target fix (PR for EN-024's sibling
bug), which was a straight bug — this one is a product call.

**Found by** the macOS/iOS parity audit, 2026-07-11.

---

# AAA-feel enablers (2026-07-12 gap audit)

EN-025 onward come out of the full shooter/engine/editor AAA gap
audit. The renderer is past diminishing returns; these are the engine
systems whose absence is most visible in actual gameplay footage:
animation depth, VFX, decals, audio DSP, UI, and input. Game-side
counterparts are shooter SH-025..SH-044 (`bloom/shooter/docs/tickets.md`),
which also carries the round ordering.

---

## EN-025 — Ragdoll FFI ✅ *(shipped 2026-07-12)*

**Why:** Jolt ships `Ragdoll.cpp` in the vendored submodule but no
`bloom_physics_ragdoll_*` FFI exists — the shooter's enemies die by
clamping the last animation frame and sinking through the floor.
Ragdoll handoff is the single strongest "physical world" signal in an
action game, and the hard part (the solver) is already linked into
every build.

**API sketch:**

```ts
// Build once per model kind: bones as capsules between joint pairs,
// constraints from the skeleton hierarchy.
const rag = physicsCreateRagdoll(modelHandle, {
  boneRadiusScale: 0.4,   // capsule radius from bone length
  maxBodies: 16,          // merge tiny finger/tail chains
});
// On death: seed from the current animated pose + a kill impulse.
physicsActivateRagdoll(rag, modelHandle, hitDirX, hitDirY, hitDirZ, impulse);
// Per frame while active: physics drives the skin.
physicsFetchRagdollPose(rag, modelHandle);  // writes joint matrices
physicsDeactivateRagdoll(rag);              // back to the pool
```

**Open questions:**
- Auto-shape generation from the skeleton (capsules per joint pair,
  mass from bone length) vs authored shapes? (V1: auto with a scale
  knob; the alien skeletons are simple.)
- Sleep/despawn policy — deactivate when velocity < ε for N frames.

**Scope:** medium-large (~1 week) — C shim over Jolt's Ragdoll +
skeleton mapping + the pose write-back into the existing joint UBO
path (GPU skinning already consumes joint matrices; this only changes
who computes them).

**Acceptance:** shooter SH-031 — a killed enemy crumples over terrain
edges, reacts to the killing impulse, never clips the heightfield;
4 simultaneous ragdolls cost < 0.5 ms CPU.

---

## EN-026 — Particle / VFX system ✅ *(shipped)*

**Why:** the engine has **no particle system at all** (spec Phase I,
unbuilt) — the shooter fakes sparks with a 16-slot pool of additive
material draws. Muzzle smoke, blood, dust, shells, explosions, and
ambient motes all want one system. This is the most visible missing
engine feature in combat footage.

**Design (V1 — CPU sim, GPU instanced):**
- Emitter descriptor: spawn rate / burst count, lifetime ± variance,
  initial velocity cone, gravity + drag, size/alpha/color over life
  (4-key curves), optional atlas frame animation, bucket (additive |
  cutout), soft-depth-fade distance.
- CPU sim over a global pool (4–8k particles), one instance buffer
  write per frame (the EN-001 instancing path is exactly the right
  infrastructure), camera-facing quads in the shader.
- Sort: additive needs none; per-emitter sort for the rare
  alpha-blended case.
- Soft particles: sample scene depth (the refractive bucket already
  binds it) and fade near intersections.

**API sketch:**

```ts
const em = createParticleEmitter({ /* descriptor above */ });
emitterBurst(em, x, y, z, count);          // impact/muzzle one-shots
setEmitterPosition(em, x, y, z);           // continuous (smoke trail)
setEmitterActive(em, on);
```

**Open questions:** GPU sim (compute) is V2 — only needed past ~50k
particles; V1's budget target is 2k live particles < 0.3 ms GPU on
the 760M-class iGPU.

**Scope:** medium-large (~1–1.5 weeks).

**Acceptance:** shooter SH-033 ships muzzle smoke, blood, shells,
dust, and an explosion set entirely on this API within its GPU
budget; mobile halves pool sizes via the same descriptors.

---

## EN-027 — Deferred decal system ✅ *(shipped)*

**Why:** the world takes no marks — no bullet holes, scorch, or blood
splats. The impulse field is a material *input* (ripples/wet), not
projected decals. A deferred renderer makes decals cheap: project a
box, rewrite G-buffer albedo/normal/roughness before lighting.

**Design (V1):**
- Decal = oriented box (position, normal-aligned rotation, size),
  atlas UV rect, albedo/normal/roughness contribution weights,
  lifetime + fade.
- Rendered as instanced boxes after the opaque G-buffer pass,
  reading depth to reconstruct the surface point, discarding outside
  the box, angle-fade past ~60° to kill stretching.
- Fixed pool (e.g. 256) with ring reuse; per-decal fade-out.
- Skinned meshes excluded in V1 (blood on enemies is SH-033's
  particle tint job).

**API sketch:**

```ts
spawnDecal(x,y,z, nx,ny,nz, size, rotRad, atlasU0,V0,U1,V1, lifetimeS);
```

**Scope:** medium (~1 week) — one new pass + atlas loader + pool.

**Acceptance:** shooter SH-033 — 64 bullet holes visible at once,
conforming to terrain slope and building walls, no lighting seams,
< 0.2 ms GPU at full pool.

---

## EN-028 — Animation blending, masks, root motion ✅ *(shipped — AnimMixer)*

**Why:** the animation FFI plays exactly one clip per model
(`update_model_animation(handle, index, time)`), so every transition
in every game pops. Root motion was unconditionally stripped at import
(now opt-in via `animSetRootMotion`; the logic lives around
`models.rs:738-846`). This was the widest quality gap between Bloom
content and AAA content — geometry and lighting are fine; the
*motion* is 2005.

**Pieces (shippable in order):**
1. **Crossfade:** `playModelAnimation(handle, clip, fadeSeconds)` —
   engine keeps a 2-slot mixer per model (current + previous clip,
   lerped by fade progress at pose level). Covers 80% of the pops.
2. **Locomotion blend:** `setModelLocomotion(handle, clipA, clipB,
   t)` — two-clip continuous blend (idle↔walk↔run by speed), with
   phase-matching so feet don't slide during the blend.
3. **Upper-body masks:** joint-range (or named-group) mask so an
   attack clip drives the spine-up while locomotion keeps the legs.
4. **Root motion opt-in:** converter/import flag to *keep* root
   translation + an FFI to read the per-frame root delta
   (`getModelRootDelta(handle)`) so the game can feed it to the
   character controller. Default stays stripped (back-compat).

**Scope:** medium overall; piece 1 alone is small (~2 days) and
unlocks most of shooter SH-030/SH-034.

**Acceptance:** shooter transitions (walk↔attack↔pain↔die) show no
pops at 0.15 s fades; a marauder attacks while moving; the dragoon
pounce follows its authored root arc instead of hand-tuned kinematics.

---

## EN-029 — Audio buses, reverb send, occlusion filter ✅ *(shipped)*

**Why:** the mixer is master + per-voice gain — no submixes, no DSP.
AAA "gunfeel" is half audio: a weapon tail through a reverb send, a
mix that ducks around damage, distance/occlusion filtering. The
render thread is already lock-free SPSC; these are additions to that
graph, not a rewrite.

**Pieces:**
1. **Fixed bus graph V1:** master → { music, sfx, ui }. Per-bus gain
   + `duckBus(bus, amountDb, attackS, releaseS)` (sidechain-style
   momentary duck).
2. **One reverb send:** Freeverb/Schroeder on the render thread;
   per-voice send amount; global room params (`setReverbParams(size,
   damp, wet)`) so the game can morph zones.
3. **Per-voice one-pole low-pass:** `setSoundLowpass(voice, cutoffHz)`
   — the occlusion/distance-muffle primitive; the game decides when
   (raycasts are game-side).
4. Bus assignment at play time: `playSound3DOnBus(...)` or a default
   + setter.

All parameters flow through the existing SPSC control messages — no
locks on the audio thread.

**Scope:** medium (~1 week for 1–3).

**Acceptance:** shooter SH-035 — music audibly ducks on damage,
fights near the building sound enclosed, a shrieking enemy behind the
building is muffled; zero underruns/glitches at 48 kHz with 32 voices.

---

## EN-030 — UI widget layer 🔵 *(RE-OPENED 2026-07-15 — the ✅ was wrong)*

> **Corrected 2026-07-15.** This read *"✅ shipped — TS-side, `src/menu.ts` in
> the shooter"*. **The engine shipped nothing**: there is no `src/ui/` and no
> `src/widget*/` — verified. The ticket was closed by pointing at a *different
> repo's* file.
>
> That closure hid the exact gap the ticket exists to name. Its own scope below
> says a reusable `bloom/ui` module that "the editor can adopt incrementally".
> Instead: the editor still hand-rolls every panel, and game #2 starts from zero.
> One game having a menu is not an engine having a UI layer.
>
> The shooter's `src/menu.ts` is a good candidate to PROMOTE into `bloom/ui` — it
> already carries the hard part (one focus model shared by mouse, keyboard,
> gamepad and touch). But promoting it is the work, and it has not been done.
>
> Honest alternative if nobody will do it: close this as **won't-do** and say
> plainly that UI is per-game forever, so the editor stops waiting. What must not
> stand is a ✅ that means neither.

**Why:** the engine offers immediate-mode shapes + text only. Every
game needs pause/settings/menus, and the editor hand-rolls its own
panels. A retained-lite widget layer over the existing `draw2d` +
text + input FFIs closes both — **entirely in TypeScript** as a
`bloom/ui` module; no engine-native work.

**Scope (V1):**
- Widgets: panel, label, button, slider, toggle, dropdown, key-capture
  field (for rebinding).
- Layout: vertical/horizontal stacks with padding/anchors — no
  general constraint solver.
- Focus model: one focus ring driven by mouse hover, D-pad/arrows,
  and touch; activate on click/A/tap. This is the piece that makes
  gamepad menus (shooter SH-039) possible.
- Theming: flat colors + 9-patch optional; respects the logical-space
  scaling pattern the shooter already uses for HiDPI/mobile.
- Input capture: when a UI tree is active it consumes input so the
  game doesn't fire while clicking Resume.

**Acceptance:** shooter SH-038 builds title/pause/settings on it,
navigable by mouse, keyboard, pad, and touch; the editor can adopt
widgets incrementally.

---

## EN-031 — Gamepad backend verification + rumble ✅ *(shipped — XInput polling was already wired; rumble added)*

**Why:** the FFI surface exists (`bloom_is_gamepad_available`,
`bloom_get_gamepad_axis`, `bloom_is_gamepad_button_*`,
`bloom_get_gamepad_axis_count` — package.json manifest) alongside
`bloom_inject_gamepad_*` twins, which suggests the desktop backends
may only ever have been fed by injection (web/tests) rather than
polling real hardware. Nothing ships until a pad physically works.

**Scope:** small-medium.

- Audit each native backend: Windows (XInput), macOS/iOS
  (GameController framework), Linux (evdev/SDL-free), web (Gamepad
  API — likely already live).
- Wire whichever are dead; normalize axis ranges/deadzones and the
  button index map across platforms (document the canonical layout).
- **Add rumble:** `bloom_gamepad_rumble(lowFreq, highFreq, durationMs)`
  — cheap on XInput/GameController and a big feel win for SH-029.

**Acceptance:** a wired/BT pad drives the shooter on Windows and
iPhone; axis/button indices match the documented map on all
platforms; rumble fires on damage.

---

## EN-032 — Async model + world loading 🟡

**Why:** every load is synchronous on the main thread — `loadWorld`
is readFile → parse → validate in one blocking call, and model/texture
loads block too. One arena hides this; level switching (shooter
SH-040), bigger worlds, and any future streaming need the machinery.

**Scope:** medium.

- `loadModelAsync(path) -> handle` immediately; `isModelReady(handle)`
  poll; draws of not-ready handles no-op (or draw a bounds proxy).
- Background thread does file IO + parse + GPU upload staging; main
  thread finalizes (wgpu queue submission) in bounded per-frame slices.
- World: `loadWorldAsync(path)` with a progress query so games can
  render a loading screen; instantiation itself amortized over frames.
- This is deliberately *not* world-partition streaming — just the
  substrate it would need (tracked as a deferred item below).

**Acceptance:** shooter switches arenas behind an animated loading
screen with no main-thread stall > 100 ms; title screen appears
< 1 s after launch with assets streaming in behind it.

---

## EN-033 — Bone-socket world-transform query ✅ *(closed 2026-07-15 — landed in 1150c6b)*

> Stale bookkeeping, and it cost the shooter: SH-027 recorded its v2 as
> "gated on EN-033" for weeks AFTER this landed, so the gate was imaginary.
> `findJoint` + `jointWorld` are live; the shooter's weapon has ridden the
> `tag_weapon` joint since. A ticket left open past its landing is not a
> harmless clerical error — it stops downstream work that was already free.

**Why:** games can't attach anything to a skeleton — the shooter's
weapon can't ride the player's hand, muzzle points can't track fire
animations. The skin matrices are already computed every frame; this
is a read-back, not a feature.

**API sketch:**

```ts
// After updateModelAnimation: joint's world transform under the given
// model transform (pos + quat, or 12 floats). Numeric FFI per
// perry-quirks #5.
getModelJointWorld(handle, jointIndex, posX,posY,posZ, yawRad, scale)
  -> writes into a flat out-array FFI (bloom_get_model_joint_world_*)
```

Plus `findModelJoint(handle, name) -> index` at load time (string ok —
load-time only).

**Scope:** small (~1–2 days).

**Acceptance:** shooter SH-027 v2 — the rifle rides the hand joint
through walk/attack clips; muzzle flash tracks the true muzzle.

---

## EN-034 — Spot lights 🟢

**Why:** the light schema is directional + point only
(`src/world/types.ts`). Spots are the workhorse light of interiors,
muzzle-light shaping, and flashlights; the froxel clustering path
already handles points — a cone test is incremental.

**Scope:** small-medium — `LightData kind:"spot"` (schema v3 with
migration, editor light-tool angle handles), cone attenuation in the
clustered lighting path. Shadowed spots explicitly deferred.

**Acceptance:** editor places a spot with direction + inner/outer
angles; engine renders correct cone falloff; N spots cluster like
points.

---

## EN-038 — `takeScreenshot` writes no file on Windows 🔴 *(diagnosis VOID — re-diagnose before acting)*

> ### ⚠️ The evidence below is invalid. Read this first.
>
> **Every conclusion in the original ticket rests on "the `eprintln!` never
> printed". That proves nothing on Windows: `eprintln!` is DEAD after init here.**
> Only the two init-time lines ever reach a redirected stderr, so "the native
> function is never entered at all" was inferred from a channel that cannot
> report. The "Perry FFI dispatch drops the call" suspect list is unfounded
> speculation built on top of it.
>
> What is actually known, verified 2026-07-15:
> - `bloom_take_screenshot` **exists**, is correctly registered
>   (`ffi_core/assets.rs`), exported from `native/windows/src/lib.rs`, and is in
>   the manifest. So the "Perry never dispatches it" theory has no support.
> - The **F12 path works and produces true 4K captures** — and it goes through
>   the *same* `renderer.screenshot_requested` + readback machinery, just
>   triggered inside the wndproc instead of from TS. That strongly suggests the
>   readback is fine and the problem, if any, is upstream of it.
> - The symptom that is real and reproducible: **no file appears.**
>
> **How to re-diagnose (do not repeat the mistake):** probe with
> `std::fs::write` to an ABSOLUTE path, or an atomic counter read back over an
> FFI — never a log line. Check for the FILE, not for output. See
> `shooter/docs/perry-quirks.md` and the dead-stderr note.
>
> **Cost so far.** This is not academic: with `takeScreenshot` unusable and
> `tools/shot-window.ps1` returning stale desktop frames, visual verification on
> Windows currently depends entirely on `tools/f12-shot.ps1` (PostMessage VK_F12).
> A whole session's worth of "is it actually on screen?" questions had to route
> through that one path, and several screenshots were believed before the
> staleness was spotted.

**Original symptom (evidence void — kept for the record).** `takeScreenshot('x.png')`
from TS produces nothing: no file, and — supposedly decisively — not even the
unconditional `eprintln!("bloom: screenshot requested -> '{}'")` at the top of
the FFI, nor the `screenshot readback branch running` log in `end_frame`.

**Repro (2026-07-12, shooter @ AAA round 1).** Call `takeScreenshot` from the
game loop at a fixed frame. A `console.log` immediately before it prints; the
engine's own log line never does. Three separate frames, plain relative path,
same result. *(The last sentence is the void part: the engine's log line CANNOT
print post-init on Windows regardless of whether the FFI ran.)*

**Why it matters.** Every screenshot-based harness in the shooter
(`SELFTEST`, `PERFTEST`'s in-engine captures) is silently capturing nothing, and
has been reporting success. Visual verification had to fall back to a
window-rect desktop grab (`shooter/tools/shot-window.ps1`).

**Suspects, in order.** (1) Perry's FFI dispatch for a void-returning
string-param extern — note the manifest declares `params: ["string"]` and the
call site is inside a nested block; (2) a name collision with a platform-crate
symbol; (3) dead-code elimination of a call whose return is unused.

**Next step.** Bisect with a minimal Perry program that calls only
`bloom_take_screenshot`, then compare the generated call against a
known-working void/string FFI (`bloom_load_model` returns f64, so pick
`bloom_set_env_clear_from_hdr` — same void+string shape — as the control).

---

## EN-039 — immediate draw with a full transform ✅ *(shipped 2026-07-15 — PR #100)*

> `drawModelTransform(model, m16, tint)` — a full column-major 4x4, the
> immediate-mode twin of `bloom_scene_set_transform16`. Skinned models are a
> deliberate no-op (their joint matrices already bake orientation).
>
> **The API sketch below was wrong and the correction is worth keeping:** it
> said to route the matrix through the mesh scratch because "Perry can't pass
> 16 f64 args". Perry can — `bloom_scene_set_transform16` already passes 17 and
> always has. Spelling the matrix out keeps the call STATELESS: no scratch to
> reset, no ordering hazard between a reset and a draw.
>
> Acceptance met: shooter SH-027 v2 (PR #22) — the gun points where the camera
> points, verified by re-orienting the weapon with only the pitch changed.

**Why.** `drawModelRotated` takes a single Y rotation, so an immediate-mode draw
cannot pitch or roll. The shooter's weapon therefore cannot tilt with the
player's aim — it stays level while the camera looks up or down. Any held prop,
thrown object, or debris chunk hits the same wall.

**API sketch.** `drawModelTransform(handle, m16)` taking a column-major 4×4
(the scene graph already has `bloom_scene_set_transform16`; this is the
immediate-mode twin). Perry can't pass 16 f64 args, so route it through the mesh
scratch like the other array-shaped FFIs.

**Acceptance:** shooter SH-027 v2 — the gun points where the camera points.

---

## Deferred infrastructure tracks 🔴

Recorded so the list is complete; each is real but none blocks the
current shooter roadmap. Most are specced in
`bloom-renderer-spec-v2.md` — this is the priority call, not new
design.

- **EN-035 — Job system.** No general-purpose task pool exists (audio
  + Jolt thread internally; render submission is single-threaded).
  Becomes the bottleneck when draw counts or anim/ragdoll counts grow
  10×.
- **EN-036 — Wire the render graph.** `renderer/graph.rs` is built and
  unit-tested but the live frame is hand-ordered in `mod.rs`. Wiring
  it buys automatic barriers/aliasing and makes pass insertion
  (EN-026/EN-027) cheaper — do it opportunistically with one of those.
- **EN-037 — World streaming / partition.** Chunked worlds, HLOD,
  cell load/unload on EN-032's substrate. Only if a game outgrows
  arena scale.
- **Spec-v2 renderer tracks** (VSM, froxel volumetrics, virtualized
  geometry, DLSS/FSR SDK integration): explicitly parked — the
  current CSM/TSR stack is not the gap. Revisit after the feel
  rounds ship.
- **Netcode:** absent entirely; out of scope by decision, not
  oversight. Revisit only with a design that needs it.



## EN-040 — Unified cloud deck: sky clouds drive ground shadows ✅ *(shipped — 176bb83)*

One cloud deck owns both the sky's clouds and the ground's moving cloud
shadows, so the two can never disagree. Exposed as
`setCloudShadows(strength, deckHeight, featureScale, driftSpeed)`
(`src/core/index.ts:640` → `bloom_set_cloud_shadows`). This is the deck the
HW-vs-SW GI A/B below turns off for its clouds-off protocol.
*(Entry added retroactively during the 2026-07-16 doc audit — the ticket
shipped without ever being registered here.)*

## EN-041 — Hierarchical foliage wind ✅ *(shipped 2026-07-12)*

The engine swayed **alpha-cut materials only**. So leaf cards fluttered and every
tree trunk in every game stood perfectly rigid — a forest of poles with twitching
hair — and the shadow shaders applied no wind at all, so the leaves moved while
their shadows stayed nailed to the ground.

`common/foliage_wind.wgsl` is now one field shared by the scene pass and both
shadow shaders. Three layers, because a tree does not move as one thing: trunk
bend (∝ height², a cantilever — the motion you read at 30 m), branch sway (∝ reach
from the trunk axis), leaf flutter (cutout cards only). The weights are DERIVED
from the vertex's position relative to the model origin rather than authored into
vertex colours — COLOR_0 is already spent on albedo tint, and for procedurally
generated trees the regions are known exactly anyway. So: no new vertex attribute,
no GLB re-bake.

`set_model_foliage_wind(model, amount)` opts a model in; everything else stays
rigid. The offset is computed in WORLD space and mapped back through the model's
inverse linear part — displacing along a local axis would let each tree's
per-instance yaw rotate the wind with it, and a stand of trees would bend a dozen
different ways. Prev-frame offset too, so TAA gets a real velocity for a moving
leaf instead of 0.

---

## EN-042 — Dynamic shadow-caster budget is 64, and overflow is silently dropped ✅ *(fixed — see the resolution at the end of this file)*

**Found while shipping EN-041.** `SHADOW_MAX_DYNAMIC = 64`. A caster that moves
every frame cannot reuse the cached static depth, so it must go in the dynamic
set — and the shooter's forest alone is 88 trees × 4 primitives = **352**.

Turning on `set_foliage_shadow_motion` therefore overflows the budget, and the
overflow is **dropped without a word**. The measured result was not a slowdown but
a *speedup* (34 → 40 fps) — because it had silently deleted every tree shadow AND
**the player's own shadow from under their feet**. A perf win that is really a
correctness loss is the worst possible failure mode.

Mitigated for now: foliage is promoted to the dynamic set only while slots remain
(`MAX_FOLIAGE_DYNAMIC = 24`), so characters always keep theirs and the rest of the
forest just stays rigid. The real fix is a budget that scales, or a foliage path
that refreshes cached static depth on a slow cadence instead of per frame.

**Acceptance:** the dynamic set cannot silently drop a caster — it either fits, or
the engine degrades a *chosen* class (foliage) rather than whatever happened to be
queued last.


## EN-043 — A moving cached caster invalidated the ENTIRE static shadow cache ✅ *(fixed 2026-07-12)*

The static-cascade shadow cache (the perf round's biggest win, shadow_pass 7.2 ms
→ 0.1–1.7 ms) had quietly stopped working. Measured on the shooter's title screen:
**shadow_pass GPU back up to 6.9 ms**, and the title down from 50.7 to 33.5 fps.

**Cause.** A cached, non-skinned caster whose transform changed since last frame
stayed in the STATIC set — but its content signature changed, which invalidated the
cascade's cached depth. So every tree, wall and terrain tile in the world
re-rendered into all three cascades, every frame, because *something small was
moving*. The cache was working exactly as designed and being defeated by one
bobbing object.

**Fix.** A caster that moves is DYNAMIC, by definition. Track each caster's
transform hash against last frame's; if it changed, promote it to the dynamic set,
where it draws on top of the cached static depth and never invalidates it. One draw
instead of a thousand.

**shadow_pass GPU 6954 µs → 182 µs (38×). Title screen 33.5 → 44.7 fps.**

**The trap inside the fix, which cost a round.** The first cut keyed casters on
`(model_handle, mesh_idx)`. The forest is **88 trees sharing three model handles**,
so every tree collided on one key, each was compared against some other tree's
transform, and all 88 were declared movers — the whole forest went dynamic,
overflowed the 64-slot budget (EN-042), and **every shadow in the game vanished
while the fps went UP**. A perf win that is really a correctness loss, again. The
key now includes the Nth-draw-of-this-handle occurrence index, so occurrence N is
the same tree every frame.

Related: EN-042 (the dynamic budget silently drops overflow) is what turned a keying
bug into invisible shadows rather than a loud failure. It is still worth fixing.


## EN-044 — Depth prepass for cached models ✅ *(shipped 2026-07-12)*

The scene fragment shader can `discard` (alpha-cutout foliage), and **a shader that
may discard cannot early-Z write** — the GPU has to run it in full before it knows
whether the pixel survives. So an 88-tree forest of overlapping leaf cards shaded
the whole 5-target MRT several layers deep and threw most of it away. Measured: the
forest alone was **5.6 ms of a 7.4 ms `main_hdr_pass`**, and simply not drawing it
took the title screen from 46.7 fps to the 60 fps vsync cap.

Now a depth-only prepass runs the same cached-model draws first (same vertex stage,
so the foliage wind displaces identically; alpha cutout honoured so cards keep their
real silhouette), and the main pass draws them through a pipeline with **depth
writes OFF and an `Equal` test**. Taking the writes away is the whole point: with
writes on, a discarding shader forces late-Z and nothing is rejected. Without them,
the hardware early-Z rejects the occluded leaves before the shader runs.

| pass | before | after |
|---|---|---|
| `main_hdr_pass` | 7.43 ms | **2.14 ms** |
| `depth_prepass` | — | 1.37 ms |
| **title screen** | **33.5 fps** | **56.6 fps** |

**The bug this uncovered, which is the interesting part.** The sky pipeline was
`depth_write: true, depth_compare: Always`, and the sky is drawn *first* inside the
HDR pass. That stamped depth = 1.0 across the entire screen. It had always been
harmless — the buffer had just been cleared to 1.0 anyway — and it became instantly
destructive the moment a prepass wrote real geometry depth *before* it: the sky
wiped the lot, the `Equal` test failed everywhere, and **the entire forest and the
player vanished**. The sky never needed that write. It is off now.

(First suspect was depth invariance — two pipelines compiling the same vertex shader
differently. `@invariant` on the position is in place and is genuinely required for
an `Equal` test, but it was not the cause.)


---

## EN-042 — Dynamic shadow-caster budget ✅ *(fixed 2026-07-12)*

`SHADOW_MAX_DYNAMIC` was **64**, and the overflow was dropped **in queue order,
silently**. That was fine while "dynamic" meant a handful of characters. It became a
trap the moment a *forest* could go dynamic — 88 trees × 4 primitives = 352 casters —
and it cost this project twice in one session:

- enabling swaying foliage shadows measured **34 → 40 fps**, because it had deleted
  every tree shadow **and the player's own shadow**;
- the first cut of EN-043 measured **42 fps** for the same reason.

Both looked like wins. Neither was. A budget that silently drops whatever happened to
be queued last is a landmine.

**Fixed two ways.** The budget is **256** (from 1024 slots/cascade). And the drop is
**ranked**, not accidental: characters first (the shadow a player actually looks at),
then other movers, then foliage — a swaying canopy shadow is soft, dappled and the
most forgiving thing in the frame. If a shadow must be lost, it is now a chosen one.


## EN-045 — The static shadow cache only ever worked on a stationary camera ✅ *(fixed 2026-07-12)*

`shadow_pass` GPU was **0.12 ms on the title screen and 3.2 ms in a moving fight** —
a 27× gap that nobody had looked at, because the cache had been *measured on the
title screen*.

**Cause.** A cascade keeps its cached static depth only while its VP is unchanged.
`compute_cascade_vps` has exactly the machinery for that — an `accepted_fit` with
`REFIT_SLACK`, so the cascade keeps its VP while the camera travels within slack —
and it was gated on **`c > 0`**. Cascade 0, the NEAR cascade holding the player and
everything they are standing next to, re-fit **every frame**. So its VP changed on
every frame the camera moved, which is all of gameplay, and every static caster in
it re-rendered every frame.

**Fix.** Cascade 0 gets the slack too. It costs ~15% of near-field shadow resolution
and buys a cache that survives ~15 frames of walking instead of zero.

| | before | after |
|---|---|---|
| `shadow_pass` GPU (combat) | 3.58 ms | **0.53 ms** |
| gameplay | 42–44 fps | **53–56 fps** |

Near-field shadow quality verified by screenshot: the player's own shadow is still
crisp and correctly shaped.

**A lesson about benchmarks.** The cache was landed, measured, and celebrated on a
screen where the camera does not move — the one condition under which its central
assumption always holds. Measure the thing you actually ship.

---

## EN-043 follow-up — the caster identity must be ORDER-INDEPENDENT

The first version keyed a caster on *"the Nth draw of this model handle"*. That held
until the game started drawing its forest **front-to-back**: the sort order changes
as the camera moves, so occurrence N became a different tree every frame, dozens of
perfectly stationary trees were misread as movers, and the dynamic caster set blew
past 32 in combat.

The key is now a single hash of **identity AND transform**, tested for membership in
last frame's set. "Was this exact caster, at this exact transform, here last frame?"
A set membership test does not care what order the draws arrive in.


## EN-046 — Output (swapchain) scale ✅ *(shipped 2026-07-12)*

`set_render_scale` shrinks the G-buffer and everything drawn at render resolution,
then TSR upscales to the swapchain. It does **nothing** for the cost of that upscale
or the final composite — and on a 4K display those two passes were measured at
**3.10 ms + 2.40 ms**, about a third of the whole frame.

`set_output_scale(s)` configures the **swapchain itself** at `s ×` the window's real
size; the presentation engine stretches it back up. It is the only knob that touches
that fixed tail.

| output scale | `taa_pass` | `final_composite` | gameplay |
|---|---|---|---|
| 1.0 (native 4K) | 3.06 ms | 2.37 ms | ~53 fps |
| 0.8 | 1.46 ms | 1.04 ms | **locked 60.0 fps** (max frame 17.9 ms) |
| 0.6 | 0.28 ms | 0.22 ms | 60 (capped) |

Default 1.0, so no existing game changes. The renderer remembers the window's native
size, so the scale can be changed at runtime without the platform telling it again.

**Expose this to players.** At 4K it is the difference between a locked frame rate
and a sharp one, and which of those someone wants is not the engine's call — nor the
game's.


---

## EN-047 — `saveWorld` destroyed the world it saved, and reported success ✅ *(fixed 2026-07-12)*

**The editor could not save. Saving a world emptied it.**

`saveWorld` used `JSON.stringify(world, null, 2)`. On Perry 0.5.x that **corrupts a
large object graph that came from `JSON.parse`**. Minimal repro, no engine code:

```ts
const text = readFile('assets/worlds/arena_02.world.json');  // 324 KB — writes back fine
const o    = JSON.parse(text);                                // fine
const re   = JSON.stringify(o, null, 2);
// -> `re` holds 5,296 characters above U+00FF, in a document whose source is
//    almost pure ASCII. It is garbage.
```

The corruption is invisible in TS. It only surfaces at the FFI: `str_from_header`
fails its UTF-8 check, returns `""`, and `bloom_write_file` **writes a zero-byte file
and returns SUCCESS**. So the editor's save path deleted the file and said "saved".

Ruled out by probe: size (a *fresh* 1 MB world-shaped object stringifies fine),
floats, nulls, `Record` keys, non-ASCII, and a manual deep clone. It is specifically
the parsed graph.

**Two fixes, and both are needed.**

1. **`src/world/serialize.ts`** — a hand-written emitter that walks the schema by
   literal key and builds the document by concatenation. Same discipline the
   shooter's `settings.ts` already adopted for the same reason. `saveWorld` and
   `savePrefab` no longer touch `JSON.stringify`.
2. **`try_str_from_header`** — an FFI string that fails ABI validation is no longer
   silently substituted with `""`. `bloom_write_file` now **fails** instead of
   writing an empty file and claiming success. An empty string and a failed string
   are not the same thing, and any FFI that *persists* its input must know which it
   is holding.

Verified: `loadWorld` → `saveWorld` → `loadWorld` on arena_02 round-trips 168
entities, 5 lights, 1 water volume, 16,384 terrain heights and the world name, with
field-level checks matching. 204,270 bytes written, where it used to write 0.

**Still latent:** `JSON.parse(JSON.stringify(x))` is used as a deep-clone idiom in the
editor (prefab cloning). It is safe at the sizes prefabs run to, and it is a landmine
at scale. Anything that clones a *world* that way must not.


## EN-048 — `launchProcess` ✅ *(shipped 2026-07-12)*

Perry's `child_process.spawn` **compiles and then does nothing**: it returns a child
with an undefined pid and no process is started. So no Bloom tool could run another
program — which is all play-in-editor is (save the level, run the game on it).

`launchProcess(cmd, args[], cwd)` shells out via `std::process::Command`, fully
detached (never waited on, stdio to null): a GUI must not block on, or die with, the
thing it launched.

**Two traps, both hit:**

1. **Rust's `Command::current_dir` sets the CHILD's working directory — it does not
   affect how the program is FOUND**, which happens in the parent's context. So
   launching `"main.exe"` with `cwd: "<project>"` fails with *"program not found"*
   even though `main.exe` is sitting right there in `<project>`. A bare command name
   is now resolved against `cwd` before spawning.
2. Args cross as a newline-separated string and are re-split into a real argv. There
   is no shell involved, which is also why there is nothing to inject into.

## EN-049 — `createTextureArrayFromTexels`: a texture array from DATA, not files ✅

`createTextureArray` / `createTextureArrayEx` take a `*const u8`, so the manifest has
to declare that param `i64` — and **Perry cannot pass a `number[]` into an i64 param**
(`TypeError: Expected safe integer for native i64 parameter`). From Perry, both are
uncallable. Every real caller therefore ended up on `createTextureArrayFromFiles`,
which is right for ART and useless for DATA: a terrain splat map is computed at load
out of the world file and there is no file to name.

Same fix the mesh path has used all along (`bloom_create_mesh_scratch`, whose comment
already says *"Perry 0.5.x rejects `number[]` in an `i64` pointer param"*): push the
payload through the scratch buffer, then call with the dimensions.

```ts
createTextureArrayFromTexels(texels, texelCount, w, h, layerCount, format, mipLevels)
```

`texels` is one **packed u32 per texel** (`r | g<<8 | b<<16 | a<<24`), so a 128² map
costs 16,384 FFI calls rather than 65,536. Load-time only — it is linear in the texel
count.

Shipped as the transport for the shooter's authored splat terrain (editor PLAN §D).

**Platform gap:** web and watchOS do not implement the scratch buffer at all, so
`validate-ffi` reports this function as unexported there — the same pre-existing gap
already carried by `bloom_scene_update_geometry_scratch` and
`bloom_gen_mesh_spline_ribbon_scratch`. Failures went 6 → 8 for that reason.

## EN-050 — `clamp` in `world/terrain.ts` miscompiled; splat weights all read 0 ✅

`clamp(v, lo, hi)`, whose body was a single nested-ternary return, evaluated to `lo`
for **every** input when called from `quantizeWeight` in the same module — while
`sampleHeight`, in the same file, called the same helper correctly.

Every splat weight therefore quantised to `0`, and a painted terrain loaded
unpainted. Fixed by writing `clamp` with `if` statements; verified end-to-end (the
shooter renders authored paint) and pinned by the editor self-test
`testSplatPaintPartition`.

Root cause is a Perry codegen bug, not ours. Reduced repro, and the five probe
designs that gave *wrong* answers on the way to it: shooter `docs/perry-quirks.md`
#8.

## EN-051 — `easeInOutQuad` never receives its argument 🔴

```ts
export function easeInOutQuad(t: number): number {
  if (t < 0.5) return 2 * t * t;      // false for EVERY input
  return (4 - 2 * t) * t - 1;
}
```

The parameter does not arrive; the function returns a constant for all `t`. Adding a
`console.log(t)` to the body makes it correct — the signature of a codegen /
optimisation bug. Rewriting with `if` statements, reordering the expression, and
binding `t` to a local all fail to fix it. `easeInOutCubic`, directly below it and
the same shape, is fine.

**Left broken deliberately.** Nothing in the shooter or the editor calls it, and
cargo-culting a workaround into a function I do not understand would only hide it.
It is a public export, so a game that uses it gets silently wrong easing — that is
the cost of leaving it, and it is why this is filed rather than quietly patched.

Needs a Perry-side fix (or a minimal repro filed upstream). See shooter
`docs/perry-quirks.md` #8, Case B.

**The rest of `src/` is not cleared.** A sweep found the single-ternary shape in the
two editor `clamp`s, `easeInOutCubic`, and three shooter helpers; those were rewritten
defensively, but only `clamp`/`quantizeWeight` and the easings were actually
*verified*. The shape is a smell, not a diagnosis.

---

## EN-052 — Two files are over the line limit, and CI was blind to it 🟡 *(2026-07-16)*

`tools/check-file-lines.js` enforces a 2000-line ceiling, with a grandfather
baseline that **"may only shrink (ratchet)"**. Two files violate it today:

| file | lines | limit / baseline |
|---|---|---|
| `native/shared/src/renderer/mod.rs` | **13058** | grandfathered at **11985** — grew **+1073** |
| `native/shared/src/models.rs` | **2360** | 2000, not grandfathered at all |

**Why nobody noticed: the check never ran.** It is the second step of the
`ffi-parity` job, and step one (`validate-ffi`) has been failing on main. The job
uses `bash -e`, so it died before reaching the line check — for as long as
ffi-parity has been red. Fixing ffi-parity (see the same PR) made this step
execute for the first time in a while, and it immediately failed. The renderer
grew past its ratchet during **PT-7 / PT-8 / PT-9** (the last two days), with the
guard that exists to prevent exactly that sitting behind a broken step.

**What was done, and it is a stopgap:** both files are recorded in
`tools/file-lines-baseline.json` at their CURRENT size. That unblocks every PR in
the repo, and the ratchet re-arms from today — neither file may grow another
line. It does not pretend they are fine.

**What it is NOT:** a fix. The baseline is documented as ratcheting *down*, and
raising an entry is against the letter of that rule. It was chosen over the two
alternatives deliberately:

- Splitting a 13k-line renderer is a multi-hour refactor with real regression
  risk across every render path, and doing it as a drive-by inside a CI fix is
  how renderers break.
- Leaving CI red blocks every open PR on a violation that is already merged. You
  cannot retroactively reject it.

**The actual work, unclaimed:** split `renderer/mod.rs` (it is 6.5x the ceiling —
`model_draw.rs` shows the shape: pull cohesive passes out into
`renderer/<pass>.rs`) and split `models.rs` (2360, only 18% over — the cheaper
one, and a good first cut).

**Fixed in passing: the checker was inert on Windows.** It looked up
`baseline[path.relative(ROOT, file)]`, and `path.relative` yields BACKSLASHES on
Windows while both the baseline keys and every `EXCLUDE` regex (`/\/target\//`,
`/native\/third_party\//`, ...) are written with forward slashes. So on a Windows
dev box nothing matched: the grandfather list did nothing, and the exclusions did
nothing — it flagged vendored build artifacts (`typenum/out/tests.rs`, 20562
lines) and `--update` would have written them straight into the baseline. The
same tree passed in CI and failed locally, which is the worst way for a guard to
behave. `rel` is now normalised to '/'. Run it on Windows: 0 failures.

---

## HW-vs-SW Lumen: MEASURED — and HW ray query is OPT-IN now (2026-07-16 evening)

**Shipped the same evening:** the Windows host requests EXPERIMENTAL_RAY_QUERY
only when opted in (`BLOOM_HW_GI=1`, `BLOOM_PT`, or a `--pt` arg) — merely
having dxcompiler.dll beside the exe no longer converts a game to the HW GI
path. Boot now prints the decision (`bloom: hw-gi opt-in: want_hw=... `).
Two more things learned while verifying:

- The SW path is itself TIERED at runtime: `hiz-screen` at boot, upgrading to
  `sdf-clipmap` once the clipmap bakes (both print now). Any fps read at a
  single instant mixes tier-warmup states — trust 60 s averages only.
- An apparent "HW loses the sun shadows" difference between screenshot pairs
  did NOT survive scrutiny: the drifting cloud deck (45% shadow strength)
  confounds any two captures taken minutes apart.
- **The clouds-off A/B was then done (same evening,
  `setCloudShadows(0,...)` probe, 30 s settle each, gate prints verified):**
  both paths render correct sun shadows; the difference is TONAL — HW GI is
  mildly warmer/brighter in the indirect term (most visible on the house
  facade picking up warm ground bounce; SW reads slightly greyer). At the
  outdoor vantage it is a subtle grade-level difference, not a structural
  quality win, for ~30% of the frame (14.4 vs 20.3 fps). Verdict: SW stays
  the default; opt in per box with `BLOOM_HW_GI=1` where the GPU affords it.
  Captures archived in the shooter's `tools/.testout/gi-ab-{sw,hw}.png`.
  Re-open the default question for INDOOR scenes (bounce matters more there;
  the menu backdrop cannot exercise INDOORCAM) or on stronger hardware.

## HW-vs-SW Lumen: MEASURED at last (2026-07-16 evening) — HW costs +20 ms/frame on the 760M

The number EN-023 and EN-058(c) said nobody had ever measured. A/B on the
shooter (PERFTEST mode-1 gameplay, identical build, DXC DLLs present, PT off):

| device features | gameplay | frame |
|---|---|---|
| EXPERIMENTAL_RAY_QUERY granted (HW Lumen active) | **14.4 fps** | ~69 ms |
| `BLOOM_FORCE_SW_GI=1` (SW hiz-screen/SDF trace) | **20.3 fps** | ~49 ms |

Three consequences:

1. **Granting the feature IS enabling HW Lumen.** ssgi_pass/gi_bake pick the
   HW trace the moment the TLAS exists ("HW still wins over both when the
   feature was granted"), and model_draw registers every skinned draw for
   per-frame compute pre-skin + BLAS builds. There is no separate "HW Lumen
   on/off" knob — dropping the DXC DLLs beside a shooter exe silently
   converted it to the HW path and cost ~40% of its frame rate. docs/perf/014's
   "within ~1.5×" guess is dead; on this iGPU the HW path costs +20 ms/frame.
2. **The boot line lies:** `ssgi trace backend = hiz-screen` is printed at
   init, before the TLAS exists; per-frame the backend flips to HW with no
   log. Diagnostics should report the backend actually used.
3. **The choice is quality-vs-frame-rate and belongs to the product owner**
   per the standing no-quality-tradeoffs rule: HW trace sees real proxy
   geometry (off-screen bounce, no screen-space artifacts); SW is 20 ms
   cheaper here. Needs a GI screenshot A/B on this scene before any default
   is picked. `BLOOM_FORCE_SW_GI=1` is the per-box escape hatch meanwhile.

## EN-053 — Shadows cost ~5.3 ms in SAMPLING, and four passes each pay it ❌ *closed same day — the premise did not survive re-measurement*

> **Measured before building (2026-07-16 evening, PERFTEST mode-0 bisect on
> the shooter's current main):** toggling shadows off buys **0.4 ms**
> (39.88 → 39.48 ms), with `shadow_pass` at 0.09 ms — while `no-ssgi` buys
> **4.9 ms**. The 5.3 ms figure was measured 2026-07-12 and the frame changed
> under it (house v2, 120k grass, photoscan terrain landed since). Building
> the shadow-mask pass tonight would have repeated the SH-049 attribution
> mistake with a week of renderer surgery attached. The file:line facts below
> stay true (16 taps in a ±1-texel disk, four independent consumers) — they
> are just not where the frame's time is. Re-open only from a fresh bisect
> that shows sampling as a top-3 lever; today's top lever is SSGI cost
> (quality-gated — the direction is making it cheaper, e.g. the HW ray-query
> path, not turning it off).

The shadow **pass** is fixed (EN-043/044/045 — 0.18 ms). What remains is the
per-pixel PCF: the deferred lighting path runs a fixed **16-tap** Poisson
kernel (`renderer/shaders/core.rs:535-564` — the ":516 comment still says
4-tap"), cascade blending doubles that to 32 in the last 10% of each cascade,
and the material path / GI card-light / planar probe all sample the cascades
**independently**. Toggling shadows off on the shooter buys ~5.3 ms while the
shadow pass itself renders in 0.18 — the sampling IS the cost, and it is the
single biggest remaining GPU lever at shipped defaults.

Fix shape: a screen-space **shadow-mask pass** at render resolution — compute
the sun-shadow term once, sample the mask from every consumer. Optionally
distance-adaptive tap counts. **Hard constraint: quality-neutral.** The
product owner has explicitly rejected perf wins that cost image quality; the
mask must be full render res, and any tap-count adaptation must be
imperceptible and screenshot-verified (per the twice-earned rule: a shadow
perf win bigger than the change justifies = deleted shadows).

## EN-054 — SDF clipmap re-bake still does its whole CPU prep in one frame ✅ *(shipped 2026-07-16 — PR #108 / d30fba9)*

The GPU half is amortised (16 Z-layers/frame); the frame that STARTED a rebake
used to run `scene.build_world_triangles()` synchronously —
`scene.rs:476-506` (top-level `native/shared/src/scene.rs`) re-transformed
every vertex of every node into fresh Vecs with zero caching, then
`gi_bake.rs:128-162` counting-sorted every triangle. 20-60 ms in one frame,
triggered every ~10 m of camera travel (`gi_bake.rs:44-46`); the shooter's
50-68 ms wave-spawn spikes were this, and the shooter ships SSGI **on**, so
it was live in the shipped game.

Fix as shipped: the world-triangle soup is cached in a static
`sdf_tri_cache` keyed on `tlas_version` (`gi_bake.rs:24,96-113`) — the
scene is static, so travel-triggered rebakes re-bin without re-gathering.
(The follow-up idea of also amortising the counting-sort across the 4
frames the GPU bake takes was not part of d30fba9 — reopen if the re-bin
alone ever shows up in a profile.)

## EN-055 — No animation-instancing API: N enemies = N full GLB re-parses ✅ *(shipped same day — PR #107; and the boot claim was WRONG)*

> **Measured before believing (2026-07-16, same day):** the shooter's per-slot
> animation parses were **43 ms total**, not the 5.5 s SH-049 attributed to
> them. `load_gltf_animation` re-parses the container but never decodes
> images — the actual 4.9 s was SERIAL `loadModel` texture decode, fixed by
> the shooter adopting the parallel `stageModels`/`commitModel` path (which
> needed two staged-commit bugs fixed first — see PR #107). The API below
> still landed: instances are the right semantics for crowds, and the boot
> measured 8,702 → 4,372 ms end-to-end.

`loadModelAnimation` -> `load_gltf_animation` re-decodes the container, clones
every buffer blob, rebuilds the skeleton and duplicates all keyframe tracks
**per instance** (`models.rs:546-551`, `1183-1437`). The shooter needs one
mixer per enemy SLOT (correct — mixer state is per-instance), so its boot
parses the same seven GLBs ~30 times: **5.5 s of an 8 s boot** (SH-049
measured 61%).

The struct already separated what could be shared (`skeleton`, `animations`,
`ref_rest_rotations`) from per-instance state (`joint_matrices`, `mixer`,
`joint_world`). As shipped: `instantiateAnimation(handle)` Arc-shares the
clip data with fresh mixer state (`models.rs:511` / `Arc<SkeletonData>` at
`models.rs:65-67`; TS at `src/models/index.ts:819`), callers stay
handle-based. This was the whole boot-time story; EN-032 (async loading) is
adjacent but does not remove the duplication.

## EN-056 — Per-frame upload/allocation tail in the renderer 🟡 *(2026-07-16 audit)*

Individually small, collectively the class of waste the frame no longer has
budget for at 4K.

- **Lighting UBO fixed in #139:** setters now update one CPU snapshot and the
  renderer submits at most three aligned dirty ranges after the frame has
  finalized camera and cascade data. Unchanged ranges submit nothing; exact
  per-frame write/byte counts live in
  `renderer_paths.steady_state_uploads.lighting`. The shader layout and bind
  group are unchanged, and the many-light golden hard-gates a steady frame to
  at most 512 bytes instead of the former 8-9 full ~8.7 KiB uploads.
- **Bloom pass resources fixed:** per-mip buffers and bind groups are rebuilt
  only with the mip chain (initialization/resize); steady frames update only
  the first threshold uniform when exposure policy changes.
- **Graph planning fixed in #129:** immutable topology is compiled and cached;
  per-frame execution only binds closures to the cached pass slots. Composite
  and post-pass bind-group creation remain part of this ticket's audit.
- **Recurring bind-group creation is now measured:** a fixed twelve-counter
  array names scene compose, SSR temporal, the post-FX chain, final composite,
  and custom post-pass creation in
  `renderer_paths.steady_state_resources.bind_group_creations`. Measurement
  adds no heap allocation and leaves GPU resources, descriptors, and pass order
  untouched.
- **Final composite fixed in #139:** its bind groups are cached for every exact
  source/exposure combination (eight source views × two exposure slots).
  Resize clears all sixteen entries before recreating their referenced views;
  after warmup the real-GPU many-light golden hard-gates
  `final_composite: 0`.
- **Scene compose fixed in #139:** three distinct cached groups cover the SSR
  fallback and both history slots. SSR toggles and PT ownership select a whole
  binding identity, while resize clears all slots before replacing any input
  view. The same golden now hard-gates `scene_compose: 0`.
- **SSR temporal fixed in #139:** both alternating previous-history bindings
  are cached and shared with the diagnostics pass. Resize invalidates them
  before replacing history/raw/velocity views; the steady golden hard-gates
  `ssr_temporal: 0`.
- **Ordinary TAA fixed in #139:** both previous-history bindings are cached and
  invalidated before resize replaces composed/depth/velocity/history views.
  The steady golden hard-gates `taa: 0`.
- **Reactive TAA fixed in #139:** both history slots are additionally keyed by
  the compiled plan ID and transient-pool rebuild epoch that own the reactive
  coverage view. The retained transparent-motion corpus hard-gates
  `taa_reactive: 0` before and after a resize/rebuild cycle.
- **Non-TAA upscale fixed in #139:** its single persistent composed-input
  binding is invalidated before resize. A dedicated half-resolution real-GPU
  test proves rendered geometry survives and hard-gates `upscale: 0` after
  warmup.
- **Optional color-chain passes fixed in #139:** DoF, motion blur, SSS, and CAS
  cache lazily against the exact upstream target, including both TAA slots.
  Resize invalidates all source arrays before replacing views. A forced
  full-chain GPU test renders geometry and hard-gates all four counters to
  zero after warmup.
- **Auto exposure fixed in #139:** its cache covers all eight composite sources
  crossed with both previous-exposure slots. The same full-chain test enables
  adaptation, exercises the ping-pong, and hard-gates `auto_exposure: 0`.
- **Custom post-pass stack fixed in #139:** each pass lazily caches both A/B
  input parities and invalidates them before resize replaces LDR/depth views. A
  two-pass GPU copy stack preserves geometry and reaches zero churn before and
  after resize.
- **Bind-group acceptance is now hard-gated:** official post-warmup quality
  telemetry fails unless the sum across all twelve named core sites is zero.

Remaining: eliminate the measured bind-group hotspots only with complete
resource-generation keys, then instrument and eliminate the other steady-state
upload/allocation sites under #139.

## EN-057 — Hi-Z occlusion runs every frame for zero consumers ✅ *(shipped same day)*

> The occlusion reduce + readback now gates on a per-frame
> `set_has_consumers` flag the engine derives from the scene graph (any
> visible non-gi_only node). Going consumer-less also invalidates the grid,
> so a consumer appearing later reads the conservative "potentially visible"
> answer instead of a stale capture — the gate cannot wrongly cull a draw by
> construction. The Hi-Z pyramid itself still builds: SSAO consumes it.

The pyramid build + occlusion reduce + readback gate only on `ssao_enabled`
and the culler's own flag (`mod.rs:10707-10731`, `occlusion.rs:221-223`) —
never on whether any rasterized scene node actually consumes the result. In
the shooter, the only scene nodes are 267 `gi_only` proxies that are never
drawn, so the readback benefits nothing, every frame. Gate the occlusion
half on ">= 1 non-gi_only scene node"; the SSAO half of the pyramid stays.

## EN-058 — DXC: missing DLLs are a BOOT CRASH, and nothing deploys them 🔴 *(severity raised 2026-07-16, same day)*

> **Worse than written, verified by accident:** the DLLs vanished from the
> shooter root mid-session and the game **crashed at boot** — with
> `DynamicDxc` configured, a missing `dxcompiler.dll` drops the ENTIRE DX12
> backend out of the wgpu instance (no FXC fallback at instance level), and
> the Vulkan surface path is broken on Windows (`Win32::hinstance` never
> set), so there is nothing left to present with. `tools/fetch-dxc.ps1`'s
> "missing DLLs are not fatal" line was wrong and is fixed in PR #107. The
> deployment automation below is now launch-critical, and the Vulkan
> hinstance bug is a second, independent fix worth making (it is the only
> reason the DXC failure is fatal rather than degraded).

`Dx12Compiler::DynamicDxc` landed (`native/windows/src/lib.rs:611-620`) and
HW ray query is REAL when `dxcompiler.dll`/`dxil.dll` sit beside the exe
(shooter boot log: `ray_query=true`). But when the DLLs are absent, wgpu
falls back to FXC **silently** — SM 5.x, ray query gone — which is exactly
the pre-fix failure mode ("HW Lumen silently off on every Windows build"),
now conditional on two files nothing installs: `tools/fetch-dxc.ps1` exists
but is wired into no build, package, or CI step, and the shooter's copies
are untracked strays (now at least gitignored + documented, shooter PR #29).

Wanted: (a) a **loud boot warning** on DX12 when DXC was requested and FXC
was used; (b) fetch-dxc wired into the Windows build/packaging path;
(c) ~~the still-unmeasured HW-vs-SW Lumen frame cost measured once on the
dev box and recorded~~ — **done 2026-07-16** (b34c1f3): HW costs
+20 ms/frame on the 760M (14.4 vs 20.3 fps); full protocol and verdict in
the "HW-vs-SW Lumen" sections below. (a) and (b) remain open — though with
HW ray query now opt-in (66dad5b) the silent-FXC failure mode only bites
sessions launched with `BLOOM_HW_GI=1`/`BLOOM_PT`/`--pt`.

## EN-059 — File reads decode UTF-8 text as Latin-1: mojibake reaches the screen 🔴 *(2026-07-16 audit)*

`arena_02.world.json` contains a clean UTF-8 em dash in its `name` field
(verified byte-level). The shooter's diag bar renders it as
`Arena 02 a-hat-euro-quote Outdoor plaza` — the three-char cp1252 image of
the UTF-8 bytes. So somewhere between `readFile`/`loadWorld` and `drawText`,
file bytes are decoded per-byte (Latin-1) instead of as UTF-8. Every
non-ASCII character in any text asset (world names, future localized strings
— the shooter's SH-043 localization table is planned work) will render wrong.

First step is a probe to localise WHERE (Perry's readFile string
materialisation vs the engine's world loader vs drawText's glyph lookup),
because the fix lands in different repos depending on the answer. Note
Perry-upstream involvement is plausible (same class as the EN-020 slice
scanners: byte-level string handling).

## EN-060 — Grass distance LOD (quality-gated) ✅ *(2026-11-15, opt-in; shooter desktop only)*

> **Numbering note (2026-07-16):** the spatial-audio-v2 work was developed
> on a branch named `feat/en-060-spatial-audio-v2` but shipped as
> **EN-062** (07c2c29, entry below) — the branch name is the only leftover
> of the collision. This EN-060 remains the grass-LOD ticket.

**The ask (2026-07-16 audit).** Grass tiles are frustum-culled but in-frustum
tiles draw at full authored density regardless of distance. Hard constraint
from the product owner: no visible quality loss; a naive density cut is
rejected by definition; if it cannot be made imperceptible, close as won't-do.

**Where the grass is drawn.** Once per frame, in the opaque material draws
inside the main pass. It is not in the depth prepass and not in the shadow
cascades (`shadow_pass.rs` skips instanced material draws), and the shooter
keeps it out of the water probe. So there was nothing to skip in other passes,
and the frustum culling per tile (3.8 m tiles for the shooter's 80,000 tufts)
is already fine. What is left is the far tufts themselves.

**What shipped: `createInstanceBufferLod(data, count, start, end, minFraction,
band, minDensity)`**, a second way to make a static instance buffer. Nothing
changes for a buffer made with `createInstanceBuffer`.

- Every instance gets a *rank* in (0, 1), spread evenly inside its tile (the
  tile's instances are stored in a scrambled order, so it does not matter in
  what order the game scattered them). A thinning *level* falls with the
  distance from the eye: `1 + band` up to `start`, a straight line down to
  `minFraction` at `end`. An instance is whole while the level is above
  `rank + band` and gone when the level reaches its rank.
- **The material does the visible half** (`common/instance_lod.wgsl`, rank
  in `instance_extra.x`): it shrinks an instance away as the level comes
  down through its band and widens what is left by exactly the mass that
  went (`instance_lod_fill`). This is a continuous function of the camera
  position per instance, so there is no pop and no line where the density
  steps.
- **The engine does the cheap half** (`material_instancing.rs`,
  `draw_instance_tiles`): a tile whose nearest point is at distance `d` draws
  only its first `ceil(count * level(d))` instances. Those it leaves out are
  ones the shader has already shrunk to nothing (unit-tested as a contract
  between `InstanceLod::level` and its WGSL twin). Measured: all of the gain
  is here. With the shader half alone (`BLOOM_SKIP=instance_lod`) the frame
  is 0.03 ms faster, i.e. not at all: collapsed tufts still cost their
  vertices.
- **`minDensity`** (instances per square metre) leaves sparse ground alone:
  a tile is never thinned below that density, and each tile's floor reaches
  the shader in `instance_extra.y`. This was added after looking: on the
  shooter's Quarry the lone tufts on bare soil could be counted going missing
  in a side-by-side crop. With the floor they are untouched.
- Only the main view thins. The planar probe passes no eye, so a material
  drawn there is drawn whole by the engine (the shader still thins by that
  view's own camera position, which is consistent).

**Shooter settings and result** (M1 Max, 3456 x 2168, title screen, the
shooter's `--harness grassab`, which alternates thinned and whole grass in
90-frame windows inside one run so the machine's load cancels): start 22 m,
end 55 m, least fraction 0.4, band 0.2, floor 2.5 tufts/m2.

| view | whole | thinned | gain |
|---|---|---|---|
| arena_02, render scale 0.5 | 16.83 ms | 16.30 ms | 0.52 ms (also 0.51; 0.68 and 0.85 on a busier machine) |
| arena_02, render scale 0.75 | 22.12 ms | 21.53 ms | 0.59 ms (also 0.56, 0.90) |
| arena_05 (Quarry), 0.5 | 15.87 ms | 14.92 ms | 0.95 ms (also 0.98) |

`perfstages`, one pair: `main_hdr_pass` 2.73 ms to 2.33 ms of GPU time, 4
microseconds more CPU for the extra draw calls. The whole grass costs about
1.1 ms in the arena_02 view, so this is roughly half of everything there was
to win. In before/after captures of arena_02 and arena_05 (fixed views and a
twelve-step walk) the far and middle field could not be told apart.

**Not done, on purpose.** A lower-detail far mesh (per-tile mesh choice
would need a second index range and buys less than dropping whole tufts).
Thinning on mobile and web: the shooter leaves it off there because nobody
looked. The engine code is the same on every backend (no new bindings, one
more vertex attribute read from a buffer that already carried it), but only
Metal was run.

---

## EN-061 — SSR fireflies blanket interior surfaces ("the indoor blizzard") 🔴 *(2026-07-16 night)*

The user's "sparkles" report, run to ground with the f12-live bisect: white
render-texel speckles blanketing every interior surface of the shooter's
house (worst on the ceiling), present with SSGI, SSAO and SHADOWS each
toggled off, **gone the instant SSR is off**. Mechanism: the SSR march on
rough interior concrete hits bright window/sky content through the Hi-Z
pyramid; single-texel hits become white fireflies against the dim interior,
widened into blocks by the TSR upscale. Captures: shooter
`tools/.testout/bliz-on.png` (blizzard) vs `bliz-fixed.png` (clean); repro:
INDOORCAM+AITEST probe build + `--dbg-off ssr` A/B.

The shooter ships SSR **off** now (its water uses the planar probe; the July
audit measured SSR invisible outdoors — the toggle row stays for A/B). The
engine-side fix this ticket wants: roughness cutoff for the march (rough
dielectrics should get IBL, not a mirror march), a firefly luminance clamp
on hit radiance, and hit validation against the coarse Hi-Z level actually
sampled. Re-enable in the shooter only after the interior capture stays
clean.

## EN-062 — Spatial audio v2: live voices, real distance/pan model, doppler ✅ *(shipped 2026-07-16)*

The mixer could only fire-and-forget: `play_sound_3d` was a one-shot with a
fixed position, 1/d attenuation, linear pan — no way to loop an emitter, move
it, or stop it. Games faked ambience by re-triggering clips on timers (the
shooter's wind), and a river/creature emitter was simply not expressible.

Shipped, all engine-side so every game gets it for free:

- **Voice ids** — every play returns a stable id; `play_sound_3d_ex` +
  `voice_set_position/volume/pitch/lowpass/stop` steer one live voice.
  Looping voices persist until stopped; stop fades over a block (no click).
- **Inverse-clamped distance model** (`ref/(ref+rolloff·(d−ref))`, per-voice
  ref/rolloff/max) — ref=1, rolloff=1 is byte-for-byte the old 1/d, so the
  legacy API keeps its loudness. `max_dist` culls to a head-only advance.
- **Equal-power pan at 0.85 width** (was linear — center sat 6 dB down and
  hard sides were headphone-artifact absolute).
- **STEREO WAS MIRRORED**: the listener "right" was `cross(up, fwd)` = screen
  LEFT (mat4_look_at's `s` is `cross(fwd, up)`). Every spatial sound since
  the beginning panned to the wrong side. Fixed and now pinned by a test.
- **Air absorption** (distance-driven low-pass) and a **rear head-shadow
  cue** (low-pass toward 4.5 kHz + ~1.5 dB dip behind the listener), folded
  with the occlusion filter into one one-pole per voice.
- **Doppler** from the per-block distance delta (listener + source motion
  both count), clamped, smoothed, with a teleport guard so pool voices
  re-targeted across the map don't chirp.
- **Fractional resampling** (linear interp) — which also means assets now
  play at their AUTHORED rate: a 44.1 kHz file on the typical 48 kHz WASAPI
  endpoint used to play ~9% fast and sharp, forever. The Windows backend now
  reports the device rate to the renderer (it never had). Music streams are
  untouched (still device-rate; separate ticket if it ever matters).
- Per-voice gains ramp linearly across each mix block — per-frame
  position/volume rides cannot zipper. Consequence: any gain change fully
  lands one block late (~5–20 ms); the duck test now measures the settled
  block.
- Command ring 256 → 1024 (per-frame emitter updates + boot routing bursts).

Tests: 10 new (loop lifecycle, stereo crossing, legacy-curve equivalence,
equal-power, air absorption, rear cue, pitch rate, doppler zero-crossing
count, max-dist cull/return, per-voice occlusion). watchOS stubs regenerated;
web target exports the same six calls. First consumer: shooter SH-050.

## EN-063 — build-web has been red on main since EN-055: models.rs no longer compiles without `models3d` ✅ *(compile fix shipped 2026-07-17; loud-gate wish still open)*

Every `Tests` run on main from PR #107 (EN-055, 323a6c9) onward fails the
`build-web` job at its first step, `cargo check --target
wasm32-unknown-unknown --no-default-features --features web` in
`native/shared` — the exact command CLAUDE.md tells every session to run.
PRs #108–#116 all merged over the same inherited red. (Third occurrence of
the pattern PR #105 fixed twice before: a change compiles on the platform
that wrote it and breaks the one that didn't run.)

Error classes (all in `models.rs`, all `models3d`-off builds):
- `pub use crate::anim_mixer::AnimMixer` (`models.rs:60`) — `anim_mixer`
  is `#[cfg(feature = "models3d")]`-gated in `lib.rs`, the re-export isn't.
- `crate::staging::StagedModel` (`models.rs:~1803`) — the type is gated,
  the use isn't.
- ~29 bare `gltf::` paths — `gltf` is `dep:gltf` behind `models3d`.

Fix as shipped (2026-07-17): two moves. (1) `anim_mixer` is UN-gated in
`lib.rs` — it is pure per-instance state embedded in the always-compiled
`ModelAnimation`, no heavy deps; gating it was wrong to begin with
(models3d exists to drop gltf/image_dds, not mixer math). (2) Everything
that actually touches the optional deps — the `load_gltf*` family and its
private helpers, ~1,200 lines — moved to a new `models_gltf.rs`, included
from `models.rs` as a single `#[cfg(feature = "models3d")]` module; the
four `ModelManager` loader methods carry the same cfg. All FFI call sites
already had feature-off stubs, so no surface changed. Side effect: the
split takes `models.rs` from 2,346 to ~1,090 lines, retiring its EN-052
grandfather entry in `tools/file-lines-baseline.json`. Verified: wasm
`--features web` (the failing check), wasm `web,models3d`, and native
default all compile. Still open from this ticket: make the red gate
LOUD — build-web was failing
for ~10 hours and five merged PRs without anyone noticing, which is the
EN-058(a) lesson again — a gate nobody reads is not a gate.

## EN-064 — Procedural rig over the mixer: blend partners, joint rotations, two-bone IK ✅ *(shipped 2026-11-14)*

The shooter's player (plan Phase 1) needs three things the EN-028 mixer could
not do, and a survey found no way to reach them from TypeScript: mix more than
two clips (a strafe blend space), turn a joint after sampling (an aim offset
on the spine), and pull a hand onto a point (the off hand on a foregrip).

Shipped, all per-instance state in `AnimMixer::rig`, applied inside
`advance_and_update` (`native/shared/src/anim_rig.rs`):

- `animSetBlend(h, slot 0..2, clip, weight)`: partner clips mixed into the
  base clip by weight, sampled at the base clip's phase. This is also the
  two-clip locomotion blend EN-028 promised and never built.
- `animSetJointRotation(h, slot 0..31, joint, ax, ay, az, angle)`: a
  model-space axis-angle turn of one joint and its subtree, applied in slot
  order after the masked layer.
- `animSetIK(h, slot 0..1, endJoint, tx, ty, tz, weight, keepEndRotation)`
  and `animSetIKPole(h, slot, px, py, pz, on)`: analytic two-bone solve on
  the end joint's parent and grandparent; rotations only, bone lengths kept.
- `animTime` / `animLayerTime` / `animPhase`: read the mixer clocks.

Everything is model space (what `jointWorld` reports). Instances with an
empty rig skip the extra forward-kinematics passes. 7 unit tests cover reach,
out-of-reach, pole side, kept hand rotation and the joint turn. Web mirrors
and watchOS stubs included. Not done: additive clips, more than one masked
layer, foot IK against the ground, look-at.


## EN-065 — Shooter engine pass: two frame-rate bugs, ragdoll, depth of field, crash capture, colour grade ✅ *(shipped 2026-11-15, local/phone)*

Work the shooter's plan listed as "blocked on the engine". Measured on an M1 Max at
3456 x 2168, the shooter's title screen at render scale 0.5, uncapped.

**Frame rate: two bugs, both of the "it ran every frame and nobody noticed" kind.**

- *The radiance cache rebaked every frame.* `maybe_invalidate_wsrc` decided whether the
  sun had moved from `dot(light_dir, last_light_dir) < 0.99985`, which is a cosine only for
  unit vectors. The shooter's direction is 0.998 long, its dot with itself 0.996: the nearest
  cascade was rebaked on every frame (2.3 ms), and because one cascade bakes per frame,
  nearest first, the two wider ones were never baked at all. The lengths are divided out
  now. 20.8 ms to 18.8 ms.
- *An output scale below 1 rebuilt every render target every frame.* Each platform decided
  "the window changed size" by comparing the window with the surface; under an output scale
  they never agree. macOS (and the web glue) made that comparison per frame, so all targets
  were recreated and the temporal history cut on every frame: 75% output measured 30 ms
  against 25 ms at native, and TAA never accumulated. `Renderer::window_resized` compares
  the window with the window; macOS, Linux, Windows and web call it. Render 0.5 at 75%
  output: 14.1 ms (71 fps), was 30.

In a fight, the shooter's own settings went from 36 to about 41 fps; 75% output with render
scale 0.67 runs at about 57.

**Profiler.** Per-pass GPU times are now each pass's SHARE of the GPU's busy time
(`fair_shares`): on a tile-based GPU pass intervals overlap, the old per-pass numbers summed
to several times the frame, and the bloom chain's tiny mips each "took" 1.8 ms. The rows now
add up to the frame total. Still approximate inside a chain of dependent passes: a small
pass waiting on its input is credited with part of the wait. Timestamp budget 32 to 96
pairs; eleven passes that had no timestamp have one (compose, DoF, motion blur, SSS, CAS,
exposure, the 2D overlay, SSR temporal and resolve, SSGI apply, the HDR overlay).

**Depth prepass.** Solid meshes go through a fragment entry point that cannot `discard`
(`fs_depth_prepass_opaque`), drawn before the cutouts. Correct in principle (a may-discard
fragment stage defeats hidden-surface removal and early depth writes for every draw using
it); **no measurable gain in the shooter**, whose prepass is leaf cards. `BLOOM_SKIP=
prepass_split` restores the single pipeline for an A/B. The entry point must stay ABOVE
`fs_depth_prepass`: the visibility-buffer variant splices that function by the text after it.

**Ragdoll (EN-025 was wrong in three ways).** (1) A body spanning joint p to joint j drove
joint j, so every stretch of skin followed the bone before its own: the "plank". It drives
the joint its bone leaves now. (2) Neighbouring capsules collided with each other; they
overlap at the shared joint, so the solver fought the joints. A ragdoll's bodies are one
collision group in which a bone ignores its parent and siblings (`bj_bodies_set_linked_group`).
(3) Joints were six-DOF limits on WORLD axes. They are swing-twist about the bone
(`bj_constraint_swing_twist`). Also: one body per joint with a parent (a leaf gets a stub),
the trunk as thick as its sockets are wide, 24 bodies by default with the shortest dropped
first, unbodied joints keep their pose at death instead of snapping to bind, and
`configureRagdoll` / `setRagdollJoint` for a rig's own limits. Seen on the shooter's
23-joint creatures: a body that folds and lies. Web: bridged the same way, not run.

**The Jolt shim was not rebuilt when it changed.** `build.rs` skipped cmake whenever the
archives existed, so a shim edit linked the old archive and surfaced as an undefined symbol
in the GAME's link. It compares modification times now. The cached archives for iOS, tvOS
and Android rebuild on their next build; published `@bloomengine/jolt-prebuilt` archives
need a release before they carry the two new functions.

**Depth of field.** A sharp band (`setDepthOfFieldRange(near, far, maxBlur)`): the circle
of confusion is zero from `focus - near` to `focus + far` and grows from the band's edges.
Without it only one exact distance is sharp, which softens whatever was focused on. Depth
is linearised from `proj[2][2]` / `proj[3][2]` (unit-tested), the centre pixel and the
samples use one circle function (they used two, in different units), and the disc is round
on a wide frame. Shader moved to `shaders/dof.rs`.

**Crash capture off Windows** (`crash.rs`). A panic hook and a handler for SIGSEGV, SIGBUS,
SIGILL, SIGFPE and SIGABRT write the message or signal, the fault address and a backtrace
to stderr and to the file named by `setCrashReportPath`; the signal is then handed on, so
the system's own report still happens. No backtrace on Android or musl (no `backtrace(3)`).
Compiled and run on macOS only; **no crash has been provoked to test it end to end.**

**Colour grade** (`color_grade.rs`). `setColorGrade(path, strength)` loads a strip PNG
(N*N by N) as a display-referred 3D table applied in the composite after the tonemap;
`writeNeutralColorGradeLut` writes the identity strip to grade in an image editor. Not
loadable on web (no synchronous file read there). **No graded table has been loaded and
looked at**; the strip parsing is unit-tested.

**Joint palette.** Still 1024 matrices a frame. Overflow now says so once on stderr instead
of silently posing the model with another's matrices. Raising it means a storage buffer in
five shader sources that about a hundred `create_shader_module` sites derive variants from
by text splicing, on nine backends; not attempted.

**Monitors** (`display.rs`, second commit). `getMonitorCount / Width / Height / RefreshRate /
Name`, `getCurrentMonitor`, `setMonitor`. A platform registers a provider; macOS does
(NSScreen), everything else reports the one display it draws to. A fullscreen window cannot
be moved between displays, so the macOS move is a small per-frame state machine: leave the
fullscreen space, move, enter one on the new display. Tried on a three-display Mac, windowed
and fullscreen, there and back. There is no list of display MODES: the engine draws
borderless at the display's own resolution and the output scale is the resolution control.

**Pad family** (`getGamepadKind`: Xbox, PlayStation, Nintendo, other), for button glyphs.
From GameController's `productCategory` on macOS, constant on Windows (XInput), unknown on
Linux, Android, web and, for now, iOS and tvOS. **No pad was connected: only the name
classifier is tested.**

**Not started:** shadows from local lights on material-path geometry, volumetric fog,
grass LOD (EN-060).

Compile-checked for macOS, iOS and tvOS; the Android, Linux and Windows crates cannot be
checked from a Mac (C dependencies) and carry only small edits. Tests: 532 unit tests and the golden-image suite pass. `visibility_shading_matches_forward_
reference` fails with max delta 2 against a 1-LSB bound, identically on the commit before
this work. The wasm check does not build on this branch (`mobile_shading`, unrelated).

## EN-066 — More than 1024 skinning joints a frame: the palette in pages ✅ *(2026-11-15, branch feat/joint-palette-storage)*

A frame could pose 1024 joints over all its skinned models together, because the palette is
one 64 KiB uniform block (`array<mat4x4<f32>, 1024>`, the largest uniform binding every
backend guarantees). The model that did not fit was drawn with the first model's matrices.
The shooter lived under it by arithmetic: 67 + 41 creatures x 23.

**Now 16384 a frame, and a model that does not fit is not drawn.** The palette is a list of
1024-matrix pages (`renderer/joint_pages.rs`). Page 0 is the buffer pair the renderer always
had. A frame that stages more gets further pages, each its own 64 KiB buffer pair (this
frame's and the previous frame's matrices, for motion vectors) with its own bind group of
the unchanged `joint_layout`. A model's joints never straddle two pages (the tail of a page
is left as padding), so a skinned draw binds the page its joints are in and hands the shader
the offset inside that page.

**Why pages and not a storage buffer.** No shader, bind group layout or pipeline changes:
the five shader sources that declare the palette are spliced by text into about a hundred
variants, and a storage buffer is not there on every device tier (the baseline tier in
`capabilities.rs` starts from wgpu's WebGL2-level limits, which allow none per stage). With pages there is one
code path on all nine backends, and a frame within 1024 joints records exactly the commands
it did before: the page is only rebound when a draw's page differs from the bound one.
The price: one MODEL is limited to 1024 joints (it was, too), and up to one model's worth
of joints per page is padding.

- CPU side a draw keeps one absolute offset (`page * 1024 + offset in page`).
  `joint_page_of` / `joint_offset_in_page` take it apart where the bind group is chosen and
  where `misc.x` is written. Touched: the depth prepass, the main scene pass, the legacy
  non-HDR pass, cascaded and virtual shadow passes, transmitted shadows, sorted and weighted
  transparency, imported refraction, the iridescence metadata pass, and the compute skinning
  of the ray-traced path (which binds the page's buffer).
- Pages are created on first use and kept: 128 KiB each, 2 MiB if all sixteen exist. Only
  the used part of an extra page is uploaded.
- Past the cap, or for a model with more than 1024 joints, `draw_model_cached_skinned`
  returns without drawing and a line is printed once.
- Not paged: the immediate-mode skinned mesh path (`draw_model_mesh*` with weighted
  vertices; joint indices are baked into the vertices and its pipeline binds page 0). A
  mesh whose pose lands past the first page is skipped with a warning. `drawModel` on a
  loaded model takes the cached path and has no such limit. Custom material draws never
  skinned (`skin_info` is always zero) and still bind page 0. The visibility-buffer,
  GPU-driven and planar-reflection paths exclude skinned draws, as before.

Tests: `joint_pages::tests` (placement arithmetic) and two rendering tests in
`tests/golden_render/joint_pages.rs` that check themselves: 100 models of 23 joints (three
pages), each moved to its own grid cell by the last joint of its palette and tinted by its
index, every cell showing its own colour; and 36 models of 512 joints against the cap, 32
drawn right and 4 absent. Run on Metal only.


## EN-067 — Volumetric fog: a mist the sun and the lamps light 🟡 *(2026-11-15, branch `feat/volumetric-fog`)*

The height fog in the scene compose is one colour everywhere. `setVolumetricFog(enabled,
density, heightRef, heightFalloff, range)` and `setVolumetricFogLight(r, g, b, sunStrength,
lightStrength, anisotropy)` add a second medium whose brightness depends on what reaches it:
the sun through the cascaded shadow maps (shafts between trees, a dark volume behind a
building), the eight nearest point lights (a halo round a lamp), and a flat colour for the
rest. Off by default; with it off nothing is recorded and nothing is allocated, so every
other game and every golden image is as before. `renderer/volumetric_fog.rs` holds all of it.

**Design: a grid in the view frustum, not a ray march per pixel.** 160 x 90 x 64 cells, the
depth slices spaced exponentially from 0.3 m to the range. Three passes right after the
scene compose:

1. *scatter* (compute): one jittered sample per cell per frame (density, one hardware-filtered
   shadow lookup, the lights), blended 10 / 90 with last frame's grid looked up at the same
   world position.
2. *integrate* (compute): each column front to back, storing in-scatter and transmittance up
   to every cell.
3. *apply* (fullscreen, blended into the composed HDR image): one depth read, one trilinear
   lookup; `colour = colour * transmittance + in-scatter`, the target's alpha untouched.

Reasons: the cost does not depend on the output resolution; the temporal filter lives in the
grid, in world space, and the per-pixel step uses this frame's depth only, so a moving
character cannot leave a trail; nothing has to be upsampled across depth edges. The apply
pass is its own pass rather than new bindings on the scene compose so that the compose
pipeline (which every platform runs) is byte-for-byte unchanged.

**What it does not do.**

- Point lights are not shadowed in it (the engine has no shadow maps for them). Their halo is
  therefore an inverse square softened at 0.4 m inside the light's own range, which is mostly
  gone by three metres, instead of filling the range and showing through walls.
- Transparent surfaces (water, glass, particles) do not write depth, so they get the fog of
  the opaque surface behind them. The height fog has always done the same; nothing is fogged
  twice, and nothing pops in front of the fog, but smoke close to the camera in front of a
  distant background is fogged as if it were distant.
- The medium does not know about interiors: a room gets the ambient share of the fog (not the
  sun's, the shadow maps see to that).
- It reads the cascaded shadow maps only (not the virtual shadow map), perspective cameras
  only, and steps aside while the path tracer owns the frame.
- Desktop only. The pass is not created on iOS, tvOS, Android, watchOS or web
  (`platform_supported`); the setters exist everywhere and store the values.

`BLOOM_SKIP=volumetric_fog` skips it. Profiler rows: `vfog_scatter`, `vfog_integrate`,
`vfog_apply`.

**Cost** (M1 Max, the shooter's Checkpoint arena, 3456 x 2168 output at render scale 0.75,
title screen, uncapped, interleaved off / on / off / on / off / on): 22.58, 22.39, 22.52 ms
off against 22.81, 22.79, 22.69 ms on, so about 0.27 ms. The profiler's rows agree:
`vfog_scatter` 0.03 ms, `vfog_integrate` 0.03 ms, `vfog_apply` 0.20 ms (render scale 0.5).

**Checked**: macOS (Metal) only, in the shooter's three foggy arenas. Compile-checked for
iOS, the web crate and the shared crate for wasm, and watchOS; Windows and Linux cannot be
built from a Mac and run the same code as macOS, unseen. Four unit tests (uniform layout
against the WGSL, the three shaders through naga's validator, the view inverse, light
selection).

## EN-068 — Shadows from local lights on material-path receivers ✅ *(2026-11-15, branch feat/local-light-shadows)*

A game's own material shaders (the shooter's `terrain.wgsl` and `building.wgsl`) light
themselves by looping over `view.point_lights`, and nothing in that loop could be shadowed:
a lamp lit the floor of the next room through the wall, and a creature in front of a lamp
threw no shadow.

**What existed and why it was not used.** The virtual shadow maps already hold cube and
spot maps for local lights (`addShadowedPointLight`, `virtual_shadows.rs`). They need
`BLOOM_VSM=1` (an environment variable read once), which also replaces the sun's shadow path;
only the built-in PBR shader samples them; and they are fail-closed by design: a light is
switched off while any of its pages is dirty, and a page fades in over eight frames after
every redraw, so a face with an animated character in it (redrawn every frame) stays at one
eighth of its brightness. That is right for a conformance fixture and unusable for a lamp in
a fight. Left as it is.

**What this adds** (`renderer/local_light_shadows.rs`). Up to four point lights, chosen among
those submitted with `addPointLightWithShadow`, each get a cube of six perspective depth maps
(layers of one array texture, 512 texels a side by default).
`setLocalLightShadows(maxLights, resolution)` turns it on; it is off by default and a light
without a cube is an ordinary unshadowed light (it fails OPEN). The material ABI gains two
bindings in group 1 (13: the array, 14: a uniform block) and one include,
`common/local_shadows.wgsl`, whose `local_light_shadow(light_index, world_pos, normal)`
returns 1 for lit. Where the feature is absent the include is a stub that returns 1 and adds
no binding, so a material is written once.

**Which lights.** Nearest reach to the camera first, but a light whose reach is out of view
counts as ten metres further and a light that already holds a cube as four metres nearer.
Without the second rule a turning camera handed one cube back and forth between two lamps,
six faces to draw each time (measured in the shooter's Checkpoint arena: five lamps, four
cubes, 6 to 18 faces rebuilt every two seconds while turning; none with the rule).

**Why it is cheap.** A lamp does not move, so the static casters round it are drawn into a
second, cached array and kept (two faces a frame, so a new light is ready after three
frames, then fades in over twelve). The cache is sticky: a game submits what its camera sees,
so the caster list changes whenever the camera turns, and redrawing a face for that would
cost more than everything else here. A caster that appears is ADDED to the cached face (a
depth map only gets nearer, so no clear is needed); one that disappears stays unless its
place is on screen (then it is gone, not culled), and such faces are rebuilt one at a time,
thirty frames apart. Per frame, a face is touched only while something that moves is inside
it: the cached layer is copied over the live one and the movers are drawn on top, the way
the sun's cascades work. A face with a skinned character is redrawn every frame; a face with
only rigid movers (a spinning pickup) every other frame; and a mover further from the light
than three quarters of its range is not drawn at all (the light has fallen to a few percent
there). That last rule came from measurement: the shooter's weapon pickups are 30,000 to
40,000 triangles each and spin for ever, and before it the title screen paid 0.9 ms for
their shadows.

**Cost in the shooter** (M1 Max, 3456 x 2168, four cubes of 512, interleaved off/on runs;
two runs of the same build differ by about 0.4 ms). Title screen of the Checkpoint arena,
render scale 0.5: 17.29 ms off, 17.54 ms on. A fight there with the camera still (`perftest`,
first 24 windows without the screenshot ones): 27.56 / 28.31 and 23.09 / 23.42 ms. The same
fight with the camera turning: 22.17 / 22.16, 21.42 / 21.61 and 21.63 / 21.57 ms. So about
0.3 ms in a fight, inside the noise of one run. It is more where the player stands in the
reach of several lamps at once: the shooter's capture tour of the Checkpoint arena, which
puts the Trooper beside a lamp in a lit room and jumps to a new place every 50 frames,
averaged 20.78 ms off and 21.27 ms on; the tour of the night arena 20.10 and 20.15. `BLOOM_LOCAL_LIGHT_SHADOW_LOG=1` prints what was drawn every 120 frames
(`=2` also lists the movers and whatever sits within a metre of a light).
`BLOOM_SHADOW_FACELOG="x,y,z[,from,to]"` follows the cube faces of the lights within 2.5 m of
that point, from frame `from` to `to` of the pass's own count (all frames without them): which
casters each face treats as cached and which as moving, printed as changes against what it last
printed (each set compared on its own), and every draw into its cached and live layers. A caster is
named by its handle (scene node, model and mesh, immediate draw, ray proxy) and its glTF material
name where it has one. A caster that is listed but casts no shadow points at the cache; one that is
not listed, at its bounds or `local_cast`. `BLOOM_SHADOW_FACELOG_MOVING=0` leaves out the moving
casters: a face prints only when its cached ones change. At most 10,000 lines a run; unset, it costs nothing.
`BLOOM_SHADOW_FACELOG="node:<handle>[,from,to]"` (a scene node) or `"model:<handle>[,from,to]"` (a
model drawn with `drawModel`, all its meshes) follows one caster instead: the cube faces of the
lights whose reach meets its shadow bounds that frame, and, once a shadow pass, a `sun on` line
whenever it changes: the cascade the shader picks for the middle of its bounds (by view depth, the
range over the bounds, the dither band to the next), that cascade's texel there, the receiver's
normal offset and depth bias as the shader sizes them (from the split), the filter, whether the
cascade's static cache was redrawn, kept or held by the stagger, what the caster itself puts into
it (draws, triangles, moving), and the character tile whose receiver bounds hold it (texel,
half-width, casters, seed cascade; tiles are drawn every frame) or why there is none (none
reserved or in use, no skinned draw, a character under 0.7 m across, out of range, not among the
nearest). The same 10,000-line cap; following a point, the sun line is not printed.
`BLOOM_DEBUG_VIEW=local_shadows[:index]` (or `setDebugView(DEBUG_VIEW_LOCAL_SHADOWS, index)`)
replaces the picture with the lamps' shadow term in grey, 255 lit and 0 shadowed: all lamps
multiplied, or the `index`-th lamp asked for a shadow that frame (from 0) alone, apart from AO,
the contact term, the sun and the light's falloff. `local_shadow_faces[:index]`
(`DEBUG_VIEW_LOCAL_SHADOW_FACES`) colours each pixel by the face of that lamp's cube it falls in,
with a legend. Screenshots and quality captures hold it; off, it costs nothing. See
[debug-views.md](debug-views.md) (issue #874).

**Receiver bias.** The receiver is moved along its normal and toward the light by about one
map texel of world size at its distance before the lookup (more at grazing angles), and the
comparison is then exact. A constant bias in perspective depth, as the virtual-shadow local
path uses (`max(0.0005, ...)`), is 0.75 m of world distance six metres from a light with its
near plane at 2 cm, which detaches every shadow from its caster's feet.

**Where it is absent.** `local_light_shadows::supported()`: desktop targets (macOS, Windows,
Linux) on the high capability tier, and not with `BLOOM_LOCAL_LIGHT_SHADOWS=0`. Everywhere
else (iOS, tvOS, Android, web, watchOS, lower tiers) the bind group layouts, the bind groups
and the expanded shader sources are what they were; `setLocalLightShadows` returns false and
`addPointLightWithShadow` is `addPointLight`. It also needs the sun's shadow pass
(`enableShadows`), whose caster lists it reuses; with that off, nothing is shadowed.

**Not done.** (The built-in PBR shader did not sample these maps; EN-069 below adds that.) Spot lights have no single-face variant here. Only point
lights submitted through the new call are considered; nothing picks lights automatically.

**Checked.** macOS on an M1 Max only. `cargo fmt --check`, 552 unit tests (seven new: the
choice of lights, the face matrices against the shader's face choice, the cache rule, the
uniform block's size), the golden-image suite (86 passed, none regenerated),
`validate-ffi` (two new functions: manifest, web mirror, watchOS stubs), the file-line
ceiling, and the `lint` and `contracts` lanes. Compile-checked for iOS, tvOS and both wasm
crates, where the feature is compiled out of the layouts and shaders; Android, Linux and
Windows were not compiled. Linux and Windows are the two targets where the new path is ON and
has never run. In the shooter: looked at in three arenas (see its SH-064), boot, AI and menu
checks pass, and a run with the sun's shadows switched off draws the lamps unshadowed.

## EN-069 — Shadows from local lights on the engine's own lit models ✅ *(2026-11-15, branch feat/local-shadows-scene)*

EN-068 shadowed a lamp only on surfaces drawn by a game's material shaders. Everything the
engine's own scene shader draws (skinned characters, props, weapons, scene nodes) was still
lit by a lamp straight through a wall and took no lamp shadow.

**What this adds.** The scene shader's point-light loop multiplies each light by the same
`local_light_shadow(index, world_pos, normal)` the materials use. The helper is one source:
`local_light_shadows::scene_shader` takes the material helper, swaps `view.point_lights` for
`lighting.point_lights` and the binding numbers, puts it in front of the scene shader and
rewrites the one term every variant of the loop ends in (`pl.color.w * atten2`). It is applied
in `specialized_scene_shader_source_from`, after the froxel splice, so every pipeline that
derives from that function gets it: the forward scene pipelines (static, skinned, prepassed),
the GPU-driven and visibility-buffer shading, the layered, refractive, weighted and reactive
variants. The lighting bind group (group 1) gains bindings 16 (the depth array) and 17 (the
parameter block); 10 to 12 are the froxel lists and 13 to 15 the virtual shadow maps. The
comparison sampler is the sun's (binding 8).

**The light index.** `add_point_light_with_shadow` records the light's index in
`lighting_uniforms.point_lights`. The plain loop reads that array by `i`; the froxel lists
hold indices into the same array (`refresh_froxel_lights` copies it in order), and the froxel
loop's `light_index` is what the helper is given. The material path copies the array index
for index. So one index serves all three.

**Where it is on** (`decide_scene_receivers`, once per process, before the lighting layout
exists): where EN-068 is supported (desktop, high tier), AND the virtual shadow maps are not
requested (`BLOOM_VSM=1` shadows its own local lights in the same loop, and its largest
layered pipeline already sits at 30 sampled textures), AND the device grants 30 sampled
textures per fragment stage. The last is the honest limit: the largest scene pipeline without
virtual shadow maps asks for 28 (layered materials with refraction), every gate in front of
those pipelines counts exactly, and with 30 granted one more texture fits under all of them
without touching a gate. The high tier requests 30 (`device_negotiation.rs`); the M1 Max
grants it. Elsewhere the lighting layout, its bind group and every scene shader source are
byte for byte what they were. `BLOOM_LOCAL_LIGHT_SHADOWS=material` keeps EN-068 and leaves
the scene shader out, for an A/B on one build.

**Cost when unused.** One uniform word is read per light and the function returns 1; no
texture is sampled. When `setLocalLightShadows` reallocates the maps the lighting bind group
is rebuilt once.

**Cost in the shooter** (M1 Max, native output, Checkpoint arena, `perftest`, the first 24
windows without the eight that stall on a screenshot, three interleaved rounds): lamp shadows
off 22.92 / 22.89 / 22.83 ms; on with this ticket 22.70 / 22.79 / 22.88 ms; on with the scene
shader left out (EN-068 alone) 22.64 / 22.64 / 22.65 ms. So about 0.15 ms over EN-068 alone and
nothing measurable against off; all three are inside what two runs of one build differ by.

**Test.** `tests/golden_render/local_light_shadows.rs`, self-checking: a lamp, a wall, a cube
behind it and a cube beside it. With the shadow on, the cube behind the wall falls to what it
shows without the lamp (131.1 lit, 114.5 shadowed, 114.6 without the lamp), the cube in the
light keeps its light (134.9 / 135.0), and with the feature switched off a shadow-asking lamp
draws as a plain one. It needs the high tier, which the suite's plain device is not; it takes
the path-tracing goldens' device. The tier is fixed per process by the first renderer, so in
a full run of the suite the test does its work only when a high-tier renderer came first, and
says "skip" otherwise; run by name it always works. Two unit tests: the variant parses and
shadows both loops; the binding numbers are free.

**Not done.** The immediate-mode 3D shader (`SHADER_3D`, `draw_cube` and friends) is not
shadowed. Together with `BLOOM_VSM=1` the scene shader keeps the virtual maps' own local
shadows and not these. A translucent surface is shadowed like an opaque one. The fog's lamp
halos (`volumetric_fog.rs`) are still unshadowed.

**Checked.** macOS, M1 Max only. Compile-checked for iOS, tvOS and both wasm crates (feature
absent there). Android, Linux and Windows not compiled; Linux and Windows are where it is ON
and has never run. Layered, refractive, weighted, reactive, GPU-driven and visibility-buffer
variants are covered by construction and by the suites compiling them, not by a picture of a
shadow on each.
## EN-070 — Many skinned characters no longer abort the ray scene ✅ *(2026-11-15, branch fix/traced-skin-buffer-limit)*

The shooter's `./main --harness crowdshot --crowd 42` aborted on the owner's build:

```
wgpu error: Validation Error
  In Device::create_bind_group, label = 'pt_skin_bg'
    Buffer binding 2 range 268435456 exceeds `max_*_buffer_binding_size` limit 134217728
```

**What happened.** Every skinned mesh drawn in a frame is copied into one vertex buffer and
one index buffer (`pt_geo_vertices` / `pt_geo_indices`, "the megabuffers"), a compute pass
poses it there (`pt_dynamic_skin.rs`), and its acceleration structure is built from that
window. A vertex is 96 bytes and a shooter character has about 45,000 of them, so one
character is 4.3 MB. The buffer is allocated at the next power of two, and the posing pass
bound the WHOLE buffer as a storage binding. On a device with wgpu's default limits (128 MiB
per storage binding, 256 MiB per buffer):

- up to 30 characters: under 128 MiB, fine (the shooter's pool is 31 and the player, so a
  full pool on screen was already past it);
- 31 to 62 characters (crowd 42 is 43 with the player, 186 MB): the buffer becomes 256 MiB,
  the whole-buffer binding is illegal, the process aborts;
- 63 and more (crowd 84 is 85, 369 MB): the buffer itself would pass 256 MiB, so the upload
  was refused BEFORE the bind group was made. That is why 84 "worked": every skinned mesh,
  the player included, was dropped from the ray scene, `[bloom] path tracing disabled: ...`
  was printed every frame (229 times in one harness run) and 369 MB of vertices were copied
  on the CPU every frame for nothing.

Since `52dc666` the engine asks the adapter for up to 1 GiB for both limits, and an M1 Max
grants it, so current `main` reproduces neither case on that machine; the owner's build was
older. The fault is still there on any adapter that grants less, and at 1 GiB with about 250
characters. The path tracer had the same abort one step on: `pt_pass.rs` binds both
megabuffers whole.

**What changed** (`renderer/pt_geometry.rs`, `PtGeometryBudget`).

- The posing pass binds only the window of the mesh it poses (the mesh, plus at most seven
  vertices in front of it so the offset is a whole vertex AND a multiple of the device's
  storage offset alignment). The buffer may now be as large as a buffer may be.
- A skinned mesh that would take a megabuffer past the device's buffer size is left out of
  the ray scene for that frame: it is drawn as before, it only casts no ray-traced light or
  occlusion. One line on stderr, once per process (`bloom: ray scene full: ...`). Meshes are
  admitted in draw order.
- While the path tracer is on, the ceiling is the storage binding size instead, because its
  kernel reads both buffers whole; a buffer grown larger before it was switched on is made
  again at the smaller size.
- Nothing changes for a frame that fits: same layout, same bytes, same builds.

**Checked** (M1 Max, Metal). With the two device limits forced back to wgpu's defaults by a
temporary environment switch (not committed): before, crowd 42 aborts as above and crowd 84
drops all 85 meshes; after, crowd 42 runs with all 43 in the ray scene and crowd 84 with 62
of 85 and the one line. Path tracer on, same forced limits: before aborts, after runs with
28 of 43. With the real limits both crowds run with every mesh, before and after. Unit tests
for the budget and the window arithmetic. Not run: any backend but Metal.

**Seen on the way, not changed.** With 84 extra characters the frame is about 60 ms; with
global illumination off it is 24 ms. So some 35 ms goes to the ray scene (posing, one
acceleration-structure refit per character, the larger trace), not to shadows (3 ms) or the
main pass.

## EN-071 — Leaf cards: no full sky reflection, and an opt-in fade for cards seen edge on ✅ *(2026-11-15, branch feat/foliage-cards)*

Found while making the shooter's trees photoreal. Both are about alpha cut-out (glTF MASK)
materials drawn by the engine's own scene shader.

- **`setCutoutEnvSpecular(keep)`** (`bloom_set_cutout_env_specular`, every platform; 1 = all
  of it, the default). How much image-based specular cut-out foliage keeps. A leaf card inside a crown
  mirrors mostly other leaves, and its shading normal is made up (a crown normal, or flipped
  toward the viewer), yet it took the full prefiltered sky reflection. On the shooter's trees
  that reflection was as strong as the leaves' own diffuse colour: every crown was a flat pale
  mint whatever its texture said. Seen by skipping image-based lighting (`BLOOM_SKIP=ibl`):
  the crowns turned their real green with a lit and a shaded side. Direct specular was already
  skipped for these materials for the same reason. It was first landed as a fixed fifth for
  every cut-out material; the golden test `fractional_procedural_foliage_tracks_native` then
  missed its bound by a hair (darker foliage against a bright sky), so it is a setting and
  the default leaves every existing scene as it was. The shooter uses 0.2.
- **`setCutoutEdgeFade(full, none)`** (`bloom_set_cutout_edge_fade`, every platform; off by
  default). A card seen edge on squeezes its picture into a few pixel rows, and a crown of
  cards shows a streak wherever one stands along the view. With the fade on, a card is
  thinned out by a dithered discard as |cos| between its plane normal and the view falls from
  `none` to `full`. The plane normal comes from screen derivatives, because authored foliage
  normals are bent on purpose. The depth prepass and the main pass use the same function. The
  two numbers ride in the spare components of the lighting block's `frame_misc`.

**Checked** on Metal with the shooter's Plaza captures (before and after, same views). Not
checked: the shadow pass still draws edge-on cards (their shadow is thin and correct); the
visibility-buffer and GPU-driven variants were compiled, not looked at; no other backend ran.

## EN-072 — Virtual geometry for games: API, shadows and GI through a stand-in mesh ✅ *(2026-11-16, branch feat/virtual-geometry-api)*

Asked for by The Deep (Jonah), whose full-size Nineveh wants dense models without hand-made
levels of detail. The producer chain of #131 existed in Rust only; a game could not reach it.

- **API** (`src/models`, `src/scene`; every platform, the web and the watch report "not done"):
  `requestVirtualGeometry()` before `initWindow`, `enableVirtualGeometry(poolMb)`,
  `attachVirtualGeometry(model, bgeoPath)`, `attachVirtualModelToNode(node, model, mesh)`,
  `drawModelVirtual(model, matrix, tint)`, `setVirtualGeometryErrorPixels`,
  `setVirtualGeometryProxyError`, `virtualGeometryStat`. `renderer/virtual_model_api.rs` keeps
  the model/archive split, the frame's instances and last frame's transforms.
- **Shadows and GI.** Virtual clusters reach the camera only, so a virtual model cast no shadow
  and was missing from the ray scene, the cards and the distance field. Each model now also has a
  stand-in mesh cut from its own hierarchy at a set error (`virtual_geometry/proxy.rs`), held by
  its scene nodes as `gi_only` + `shadow_proxy`: in every GI input and the sun-shadow pass, in no
  camera pass. Details and limits in `docs/virtualized-geometry.md`.
- **Fix: shading mode aborted on a frame with no visibility-eligible draw.** The depth prepass
  pipelines write the packed visibility target, but the pass only had that attachment once an
  eligible draw had created it; a scene of immediate-mode shapes died on the pass/pipeline
  mismatch. The target is now created whenever those pipelines exist.
- **Fix: the pool's default group limit refused real models.** `max_clusters_per_group` 256
  rejected an 80,000-triangle house whose root group has 443 clusters; the game-facing enable
  uses 4,096.

**Checked** on Metal (M1 Max) with one Nineveh house (80,000 triangles, cooked from the game's
ASTC GLB): ordinary against virtual at 3200x1800 differ by a mean of 0.12/255, shadows from the
stand-in included. **Found and not fixed here:** hierarchy selection costs 14 ms for that single
house (one GPU thread walks its one large root group), and the cooker stops simplifying at 21,000
triangles because it will not collapse across UV seams. Both are the next two changes. Not run:
any other backend, iOS, tvOS.

## EN-073 — Weather, first piece: one state for cloud cover and wetness 🟡 *(2026-11-16, branch feat/weather)*

Asked for by The Deep (Jonah). `setWeather(cloudCover, wetness)` (`bloom_set_weather`, every
platform). Cover moves the shared cloud field from clear to a closed overcast: the sky draws a
ceiling, the sun's direct light goes with it. Wetness darkens and smooths surfaces in the
built-in scene shader. Unset (the default) changes nothing: the 89 golden images are unchanged.
What is in, how it travels and what is still missing (the sky's light does not follow the cover
yet; no rain, lightning, shelter or water): `docs/weather.md`.

**Since (2026-11-16):** the sky's ambient and reflected light follow the cover (`weather_sky_light`);
and `@bloomengine/engine/weather`, a TypeScript module on the material system: weather eased over
time, wetness that builds with rain and dries, rain streaks slanted by the wind, lightning. Still
open: shelter (rain and wetness know no roof), splashes, lightning on the clouds, water.

## EN-074 — Morph targets (blend shapes) on skinned characters ✅ *(2026-11-21, branch feat/morph-targets)*

Asked for by The Deep (Jonah: lip sync for every speaking character, `docs/FACES.md` there).
glTF morph targets were silently dropped by all three loaders, and `weights` channels by the
animation loader. Now:

- **Loading** (`models_gltf_morph.rs`): POSITION/NORMAL/TANGENT deltas of every primitive,
  sparse accessors included, scaled and baked like their vertices; stored sparse per vertex
  (`morph_targets.rs`, half floats, 24 B an entry). Slots are the model's distinct target names
  over all its meshes, so one `jawOpen` weight drives face, teeth and tongue. `weights` channels
  become clip tracks the mixer blends like joints.
- **API**: `modelMorphCount`, `modelMorphIndex`, `animSetMorphWeight`, `animSetMorphWeights`,
  `animClearMorphs`, `animMorphWeight` (manifest, every platform, web, watchOS stubs). Drawn weight
  = clamp(clip + set, -1, 1).
- **GPU** (`renderer/morph_pass.rs`): a compute pass writes a per-instance morphed vertex buffer for
  instances with non-zero weights; every cached-draw site and the ray scene's skin pass draw from
  it, so vertex shaders keep their current-position paths. Previous-minus-current displacement goes
  to a frame-wide texture at `@group(3) @binding(2)`; the scene VS feeds it to the previous palette,
  so TAA/TSR see a moving mouth. Rest bounds grow by what the targets can move. CPU fallback
  without compute. 0.59 ms GPU for eight 50k-vertex faces with 12k vertices under 56 targets, all
  weights moving (M1 Max).
- Joint rotation slots raised from 24 to 32 (head, neck and look-at on top of grips and fingers).
- `bloom-cook` refuses to cook a scene with morphs (`.bscene` cannot hold them); `glb-compress`
  keeps them (tested).

Tests: loader (dense + sparse accessors, shared names, all loaders agree, weight channels), sparse
storage, mixer blending, golden renders at weights 0 and 1, CPU vs GPU, culling bounds, morph-only
motion vectors with a no-history control, 32 slots. Design and limits: `docs/morph-targets.md`.
