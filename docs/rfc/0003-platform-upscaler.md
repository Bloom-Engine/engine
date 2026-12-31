# RFC 0003 — A platform upscaler, first MetalFX

**Status:** approved, 15 December 2026. Step 1 comes in two PRs:
- **First PR (this state):** the seam (section 1) and MetalFX's temporal scaler on Bloom's Metal (section 2's encoding and
  loading), with `tests/platform_upscaler.rs`. Nothing in the renderer uses it yet. Two changes from the design: the limits are
  `None` where MetalFX lacks the scale-range queries (macOS 13, iOS 16), since the range is not known there; and the
  capability report (`renderer/capabilities.rs`) comes with the renderer wiring, in the second PR.
- **Second PR (this state):** the renderer wiring, the switch and the proof (sections 2 and 5), in
  `src/renderer/platform_upscale.rs` and `tests/golden_render/platform_upscaler.rs`. Off by default. What differs from the
  design below, from building and measuring it (M1 Max, macOS 27.2):
  - **The limits on the device too.** The renderer holds a `Device`, never the `Adapter`, so `Device::platform_upscaler_limits`
    joins the seam (every backend, the external template, `interface.rs`).
  - **No AO before the upscale.** MetalFX writes alpha 1 whatever the colour's alpha (measured in `tests/platform_upscaler.rs`).
    Rather than move AO into compose, the composite reads the indirect weight from `composed_rt.a` itself, bilinear at its
    own pixel: the weight the plain upscale gives it. With motion blur, depth of field or chromatic aberration on, a
    bilinear alpha-only pass carries it into the upscaled picture first: motion blur hands on a still pixel's alpha and
    writes 1 where it blurs, and chromatic aberration reads the weight between pixels. AO stays after the upscale, as on
    every path; compose is unchanged.
  - **Reactive mask:** nothing new is allocated each frame. The translucent pass's `transparency-reactive` is handed over on
    frames that have it, and a render-size mask cleared to 0 once on frames without.
  - **Exposure:** a 1x1 R16Float, cleared to the manual multiplier when it changes, or copied from auto exposure's last value.
  - **Jitter sign:** settled by the still-camera measurement: x negated, y kept (of Bloom's NDC jitter times half the size).
    The other three signs are 3.4 to 6.2 dB further from the native frame.
  - **The sky's motion:** written on the platform path only, as recommended. It brings a turning frame under a checkered sky
    2.7 dB closer to native (39.3 against 36.6 dB). The design's statement that our TAA ignores sky velocity is wrong: its
    heuristics read it (in an experiment, a sky velocity written moved its turning frame from 23.9 to 34.0 dB). The gate keeps TAA's
    frames unchanged. The same measurement shows TAA's own sky far from native at 0.75 on a high-frequency sky (26.1 dB
    still, 23.9 dB turning): a separate issue.
  - **The pan:** at 2 cm a frame the motion's convention could not be told apart (flipped motion scored no worse); the test
    pans 10 cm a frame (about 4 output pixels).
  - **Dynamic input size:** not used yet; a render-scale change recreates the upscaler with the targets, as it recreates them.
  - **For the default's comparison:** with `BLOOM_PLATFORM_UPSCALER=on` across the golden suite, 9 tests fail for reading
    TAA's own diagnostics (which no longer run), and 4 on quality: at render scale 1.0, where MetalFX runs as the
    anti-aliaser, native detail and settled flicker are past TAA's floors; at fractional scale, glossy textured detail
    (5.19 against 7.25 for the reference) and fast-orbit recovery.

**Aim.** Where Apple's MetalFX is available, Apple does the reconstruction and upscale, and later the denoising of the
ray-traced lighting. Bloom's own reconstruction stays the path for every other backend, and the fallback on Apple
wherever MetalFX is missing. Bloom keeps everything that describes the frame: jitter, motion, depth, the reactive mask,
exposure and history resets. It is opt-in first. No default changes until the comparison in section 5 has been read.

## 1. The seam: an optional platform upscaler in the gpu interface

The renderer reaches the GPU through `gpu::`, whose types are the build's backend's own: static dispatch, no traits
(`src/gpu/mod.rs`). The upscaler fits that model as one optional capability. Its names say what it does, never whose
it is, so a later vendor upscaler on Vulkan or D3D12, or one in an external backend (section 6a of
`gpu-interface.md`), fills the same entries without changing them.

**Shared vocabulary** (`src/gpu/vocab/`, the same for every backend):

```rust
pub struct PlatformUpscalerLimits {
    pub min_scale: f32,          // smallest input/output ratio the device takes
    pub max_scale: f32,          // largest (1.0 when it can run as an anti-aliaser at native size)
    pub reactive_mask: bool,     // takes a per-pixel "trust the current frame" mask
}
pub struct PlatformUpscalerDescriptor {
    pub max_input: Extent2d,     // render targets' size at the largest scale used
    pub output: Extent2d,
    pub color: TextureFormat, pub depth: TextureFormat, pub motion: TextureFormat,
    pub output_format: TextureFormat,
    pub reactive: Option<TextureFormat>,
    pub dynamic_scale: Option<(f32, f32)>, // the input size may vary per frame inside these bounds
}
pub struct PlatformUpscaleInputs<'a> {
    pub color: &'a Texture, pub depth: &'a Texture, pub motion: &'a Texture,
    pub reactive: Option<&'a Texture>, pub exposure: Option<&'a Texture>,
    pub output: &'a Texture,
    pub input_size: Extent2d,    // this frame's content size, for a dynamic render scale
    pub jitter_px: [f32; 2],     // in input pixels, in the convention the backend documents
    pub motion_scale: [f32; 2],  // multiplies the motion texture into input pixels pointing to the previous frame
    pub depth_reversed: bool,
    pub reset: bool,
}
```

**Per backend** (each backend's `native`):

- `Adapter::platform_upscaler_limits(&self) -> Option<PlatformUpscalerLimits>`;
- `Device::create_platform_upscaler(&self, &PlatformUpscalerDescriptor) -> Option<PlatformUpscaler>`;
- `CommandEncoder::platform_upscale(&mut self, &mut PlatformUpscaler, &PlatformUpscaleInputs)`: its own step
  between passes, like a copy, never inside a render pass.

**What it costs where there is none.** A backend without one declares `pub enum PlatformUpscaler {}`, an uninhabited
type. Its `create_platform_upscaler` returns `None`, and its `platform_upscale` body is `match *upscaler {}`.

- The renderer keeps an `Option<PlatformUpscaler>`, decided once at setup and again at a resize.
- Where the type is uninhabited, the compiler knows the option is always `None`, so the branch and the call compile to
  nothing.
- Where it exists, the frame pays one branch in the post chain, in place of the TAA pass. No draw pays anything.

The external backend template gets the three entries with the uninhabited type, so a backend outside the repo compiles
unchanged until it offers one. `src/gpu/interface.rs` gets one entry each, so a mismatch is a compile error under the
entry's name.

**Capability report.** `renderer/capabilities.rs` gains `platform_upscaler: Option<PlatformUpscalerLimits>`, so the game
and the quality presets can see it.

## 2. First use: MetalFX's temporal scaler

### What it needs, and what we produce today

The MetalFX column is from the SDK 27.2 headers (`MTLFXTemporalScaler.h`). The "ours" column is from the survey of
`native/shared/src/renderer` on main 6312ff29.

| MetalFX input | What it wants | What we have today | Fit |
|---|---|---|---|
| `colorTexture` | jittered colour at input size; usage from `colorTextureUsage` | `composed_rt`, Rgba16Float, render size, linear HDR, not exposed (HDR + SSR + SSGI + bloom + fog + shafts) | as is |
| `depthTexture`, `depthReversed` | depth at input size; whether 0 is far | `depth_texture`, Depth32Float, render size, sampled; `Less` compare, cleared to 1.0: not reversed | as is, `depthReversed = false` |
| `motionTexture`, `motionVectorScaleX/Y` | per pixel, times the scale, gives pixels to the pixel's place in the previous frame, in Metal's y-down coordinates | `velocity_rt`, Rg16Float, render size, `(curr_ndc - prev_ndc) * 0.5`: current minus previous, UV units, y up; jitter-free | as is, with scale `(-render_w, +render_h)`; `jitteredMotionVectorsEnabled` off (the default) |
| `jitterOffsetX/Y` | the sub-pixel offset used for the colour, in pixels | Halton 2,3, 16 frames, `(h - 0.5) * spread` render pixels, on the CPU each frame (`current_jitter_ndc`) | as is; the sign is settled by the still-camera test (below) |
| `exposureTexture` or `autoExposureEnabled` | a 1×1 **R16Float** whose R multiplies the colour; or MetalFX's own | auto exposure writes a 1×1 **Rg16Float** ping-pong pair (r = smoothed exposure) from the post-TAA image; manual exposure is a uniform | **new**: a 1×1 R16Float written alongside, from last frame's value. Not MetalFX's auto exposure: it would disagree with ours |
| `reactiveMaskTexture` | 0..1, where 1 means ignore history; format fixed in the descriptor; macOS 14.4 / iOS 17.4 | `transparency-reactive`, R8Unorm, render size, the same meaning, but only allocated while a translucent writer is visible | **change**: allocated and cleared every frame while the platform path is on |
| `reset` | discard history | `reset_temporal_history()` (FFI `bloom_reset_temporal_history`), resize and scale changes, PT/raster switches, TAA toggles | as is: every place that drops TAA history sets `reset` |
| `inputContentWidth/Height` | this frame's size, with `inputContentPropertiesEnabled` and min/max scale | dynamic resolution changes `render_scale` (0.50–1.00) and recreates targets | **change**: allocate at the largest scale and vary the content size, so a DRS step doesn't recreate the scaler or its history |
| `outputTexture` | private storage, usage from `outputTextureUsage` | TAA upsample writes surface-size history | **new**: a private Rgba16Float at surface size |

### What has no MetalFX equivalent and must be handled

- **Sky motion.** The sky writes zero velocity (`shaders/env.rs:867`). Our TAA reprojects sky pixels by view direction
  (`post_taa.rs:279-294`). MetalFX would take the sky as fixed to the screen, so it would smear when the camera turns.
  - Fix: the sky writes its rotation-only motion: where its direction was last frame, with the previous view-projection.
  - This is the one shader change the first step needs. It also lets our own TAA drop that special case later.
- **The alpha channel.** `composed_rt.a` carries `indirect_weight`. TAA blends it, and the final composite uses it to
  weight AO (`post.rs:872-897`). MetalFX's handling of colour alpha is not stated in the headers.
  - Under the platform path, AO is applied at render size in the compose step, before the upscale, so nothing after the
    upscale needs alpha.
  - This changes where AO lands relative to reconstruction. The comparison in section 5 measures that.
- **Translucents.** They write neither depth nor velocity (`material_pipeline.rs:913-929`), the same as for our TAA.
  The reactive mask is how both upscalers learn of them.
  - Particles and additive materials have no reactive writer today. That gap is shared with our TAA, and filling it
    is a separate task.
- **Morph targets.** No previous weights; only model or skin motion. The same gap as today.

### The two shared-code changes: the MetalFX path only, or both paths

The sky's motion and AO before the upscale both change shared code. Each can be made for the platform path only or
for both paths. **Recommendation: the platform path only, for both changes, in the first step.**

They are gated on one value decided at setup: "a platform upscaler is active". That is not the same as "the switch is
on". Where the switch is on and no upscaler exists, the gate stays off, so the fallback is today's renderer, bit for bit.

**The sky's rotation motion.**

- *Platform path only.* The sky pass writes rotation motion when the gate is on, through a uniform flag or a pipeline
  variant chosen at setup. Otherwise it keeps writing zero.
  - The fallback's goldens don't change.
  - The cost when off is one uniform-flag branch in the sky shader, or none with a variant.
- *Both paths.* Our TAA isn't affected: it finds sky pixels by depth and reprojects them by view direction, whatever
  `velocity_rt` holds. But other passes read `velocity_rt`:
  - **Motion blur** would start blurring the sky when the camera turns. Any golden with motion blur and a turning
    camera would change. That is arguably more correct, but it's a change of look.
  - **SSR, SSGI and the path tracer** read velocity for their own history. Sky pixels have no surface there, and the
    path tracer leaves the sky alone, so I expect no change. That's not verified until the suite runs.
  - Which goldens change can only be known by running the suite. I haven't run it.

**AO before the upscale.**

- *Platform path only.* With the gate on, compose multiplies AO, weighted by `indirect_weight`, into the colour at
  render size, and the final composite skips its AO step. With the gate off, both run as today.
  - The fallback's goldens don't change.
- *Both paths.* AO would land before our TAA, not after it. Every golden with AO and TAA on would change, which is
  most of the 3D ones. A look change would get mixed into the upscaler work, and many goldens would be regenerated at
  once.
  - It would also lose what applying AO after TAA gives today: AO's noise resolved by TAA's history first.

**What the fallback test asserts.** The test in section 5 is "the switch on, no upscaler: today's goldens bit for
bit". It is exactly what proves that both changes stay on the platform path. Whether either change later goes to both
paths is a separate decision, made with its own golden update and a picture of the difference.

### What our TAA does that moves or is skipped on the platform path

- **Skipped, still compiled for the fallback:**
  - the TAA shader and the reconstruction in `post_taa.rs` and `taa_reconstruction.wgsl`: closest-depth velocity,
    sky reprojection, Catmull-Rom/Lanczos2 resampling, the YCoCg variance clamp, disocclusion and velocity
    rejection, rectification and detail lock;
  - its targets: two surface-size Rgba16Float history textures, the provenance texture and the previous-depth/confidence
    texture;
  - the separate upscale pass.
- **Kept:** jitter, velocity, the reactive mask, exposure, depth, resets.
- **Unchanged, after the upscale at output size:** DoF, motion blur, SSS, CAS, auto exposure, the composite,
  the game's post pass and UI.
  - CAS and the composite's sharpen are left as they are, and the comparison decides whether to keep them on the
    platform path.
- **No other pass reads TAA's history.** SSR, SSGI and the path tracer keep their own (survey item 8), so nothing else
  moves.

### Encoding on Bloom's Metal

- **Encoding:** the scaler encodes into an `MTLCommandBuffer` between encoders. Bloom's Metal `CommandEncoder` holds the
  command buffer, so `platform_upscale` closes the open encoder and calls `encodeToCommandBuffer:`. The renderer cannot
  reach any MTL handle today (survey item 10), and with this design it still doesn't.
- **Loading:** MetalFX is opened at run time with `dlopen` and found with `AnyClass::get`, the way `asset_packs_apple.rs`
  opens BackgroundAssets. So nothing links it:
  - the simulator SDKs ship no MetalFX at all;
  - the temporal scaler is unavailable on visionOS;
  - on tvOS it needs 27.1, above our tvOS 16 minimum.
- **Capability:** `platform_upscaler_limits` is `Some` only when the class exists, `supportsDevice:` says yes, and the
  scale range comes from `supportedInputContentMin/MaxScaleForDevice:`.
- **API:** the classic `MTLFX*` API, not `MTL4FX*`, which needs Metal 4 command buffers, which Bloom's Metal does not use.
- **First-frame cost:** by default, creation returns at once and compiles a faster scaler in the background
  (`requiresSynchronousInitialization` off, the default). The first frames run slower but look the same. We keep that
  default and create the scaler at setup, not on first use.

### When it falls back to TAA by itself

MetalFX has no way to say that it failed: Apple documents no error for
[`encodeToCommandBuffer:`](https://developer.apple.com/documentation/metalfx/mtlfxtemporalscaler/encode(commandbuffer:)),
and none of its properties tells one. Seen on macOS 27.2.1: an assertion inside Apple's code, on a thread of its own,
ended the process. The engine cannot catch that.

So the renderer watches for two signs and goes back to Bloom's TAA from the next frame on
(`renderer/platform_upscale_fallback.rs`):

- The system stopped a command because the GPU took too long
  ([`MTLCommandBufferError.timeout`](https://developer.apple.com/documentation/metal/mtlcommandbuffererror-swift.struct/timeout),
  counted by `gpu::commands_timed_out`). One is enough. A command that iOS refuses in the background does not count.
- The system's memory pressure is critical. The engine asks once a second. A warning does not count, because a busy
  desktop is there for hours.

What happens then:

- The render scale stays. The upscaler is let go, and the frames still on the GPU hold it until they are done. Only
  TAA's own targets are made, and its history starts clean.
- One line in the log gives the reason. `platform_upscaler_active` says false.
- It stays off until the game turns the switch off and on again. A later resize does not bring it back.

**This lowers the risk; it does not remove it.** A failure that comes without one of these signs still ends the game.
It is also not proven that a shortage of memory causes the failure. A game that must not take the risk leaves the switch
off.

## 3. Apple's availability (from the headers, not from memory)

**Source:** the SDK headers of Xcode's 27.2 SDKs (macOS, iOS, tvOS, visionOS), `MetalFX.framework/Headers`. Apple's
web documentation pages could not be read here: they are rendered in the browser, and the fetch returned titles only.

| Effect | macOS | iOS / iPadOS | tvOS | visionOS | Simulators |
|---|---|---|---|---|---|
| Spatial scaler (`MTLFXSpatialScaler`) | 13.0 | 16.0 | 27.1 | no visionOS mark (Clang then takes iOS's) | no MetalFX in the simulator SDKs |
| Temporal scaler (`MTLFXTemporalScaler`) | 13.0 | 16.0 | 27.1 | unavailable | none |
| Reactive mask on the temporal scaler | 14.4 | 17.4 | 27.1 | unavailable | none |
| Dynamic input size (min/max scale queries) | 14.0 | 17.0 | 27.1 | unavailable | none |
| Temporal denoised scaler (`MTLFXTemporalDenoisedScaler`) | 26.0 | 18.0 on the class, 26.0 on one member | 27.1 | unavailable | none |
| Frame interpolator (`MTLFXFrameInterpolator`) | 26.0 | 26.0 | 27.1 | unavailable | none |

**Formats:**
- **Temporal scaler:** the colour, depth, motion, output and reactive formats are set in the descriptor and must match
  the textures. The headers name exactly one required format: R16Float for the exposure texture. The output must be
  private storage. Each input's usage is read at run time from `*TextureUsage`.
- **Spatial scaler:** has three colour modes: perceptual (the default), linear and HDR.

**Device minimums:** each effect has `+supportsDevice:`, and the denoiser and frame interpolator each have their own.
The headers give no list of GPU families.

**Our minimums:** macOS 13, iOS 16, tvOS 16 (`MACOSX_DEPLOYMENT_TARGET`, `device_goldens.py`). So the temporal scaler's
floor equals ours on macOS and iOS. On tvOS it is a run-time check.

**Not verified:**
- which GPUs `supportsDevice:` accepts on each platform, including Intel and AMD Macs and the oldest A-series chips we
  support;
- the denoiser's iOS 18 versus 26 mismatch: as written in the header, I can't tell whether it is a typo;
- whether the spatial scaler really runs on visionOS: there is no mark either way;
- what the temporal scaler does with colour alpha;
- the jitter offset's sign: the header says "the sub-pixel sampling coordinate you use to generate the color texture"
  and "the pixel offset this scaler samples to return to the frame's reference frame", which allows either sign;
- whether the scaler's GPU time can be timestamped on its own, inside the command buffer.

**Spatial scaler:** it could replace our separate upscale pass where TAA is off. It is not part of this design, but the
seam takes it the same way.

## 4. End state on Apple, once proven

**Default:** where `platform_upscaler_limits()` is `Some` (macOS 13+, iOS 16+, tvOS 27.1+, a supported GPU) and the
render scale is below 1, the renderer creates the MetalFX temporal scaler at setup and does not run the TAA pass, its
history or the upscale pass.

- **At render scale 1.0:** the platform scaler is also used as the anti-aliaser if its `max_scale` reaches 1.0 on
  that device. Otherwise our TAA stays at native size.
- **Not run on these devices:** the TAA and upscale shaders and their four targets. They stay compiled for:
  - visionOS (temporal scaler unavailable);
  - every simulator (no MetalFX);
  - unsupported GPUs and older tvOS;
  - a run with the switch forced off.

**What Bloom still owns on Apple:**
- the jitter sequence;
- motion vectors, now including the sky's;
- the reactive mask and its writers;
- exposure, ours and not MetalFX's;
- history resets and camera cuts;
- depth;
- applying AO before the upscale;
- everything after the upscale.

**Everywhere else:** unchanged.

## 5. Proof plan

**Switch:** `set_platform_upscaler(bool)` plus `BLOOM_PLATFORM_UPSCALER=on|off`, off by default. It is decided at setup
and at a resize, never per frame. `--off platformupscaler` in the game, as for the other A/B switches.

**Golden suite.** A proprietary scaler can't be compared bit for bit, so the test checks that it runs and how close it is.

- `platform_upscaler_runs_and_agrees` renders a lit test scene at scale 0.75 for 32 frames with a still camera, then
  32 with a slow pan, on both paths.
- It passes when:
  - the platform path's last frame is the output size, non-black and finite;
  - against our path's frame at the same scale: PSNR at or above a floor and SSIM at or above a floor, both set from the
    first measured run with headroom, and recorded;
  - against a native-scale reference: the platform path is no worse than our path by more than a margin.
- The jitter sign is fixed here: the wrong sign gives a still-camera image visibly softer than the right one, and the
  test measures both on the first run.
- Where there is no platform upscaler, the test is still meaningful. It checks that `platform_upscaler_limits()` is
  `None` and that the switch, turned on, gives the current goldens bit for bit: the fallback is exact.
- **Where each runs:**
  - the Mac, on Bloom's Metal: the platform path, through `gpu_kit_apple.sh`;
  - the iOS, tvOS and visionOS simulators and Catalyst: the fallback check. Catalyst could take the platform path,
    since it has the iOS SDK's MetalFX; to be seen in its kit run.
  - an iPhone or iPad, and an Apple TV on 27.1, when a device is at hand: `device_goldens.py`.

**Game comparison.** For a game's session, at render scale 0.75 on the Mac and on an iPad:

- a still camera and a moving camera at 250–400 m over the town, both paths;
- stills from the same frames, and a short capture of the moving camera for shimmer and ghosting;
- GPU time for the upscale step on both paths, from `BLOOM_PASS_STATS` (#379): our `taa` (plus `upscale` when it runs)
  against the platform step's own label. If MetalFX's work can't be timed on its own inside the command buffer (not
  verified), the whole frame's GPU ms is measured A/B in one session;
- memory: the targets freed (TAA history, provenance, confidence) against MetalFX's own allocations, from the
  process's footprint.

**Default.** No default changes until these are read. Then the default flips on Apple in one PR, with the switch still
able to turn it off.

## 6. Second step, sized, not built: the denoising upscaler for the ray-traced lighting

`MTLFXTemporalDenoisedScaler` denoises and upscales in one step: macOS 26, iOS 26 (or 18), tvOS 27.1, not visionOS.

**What it takes beyond the temporal scaler** (headers):
- diffuse albedo, specular albedo, normals and roughness textures;
- optionally a specular hit distance, a denoise-strength mask and a transparency overlay;
- the world-to-view and view-to-clip matrices;
- `shouldResetHistory` in place of `reset`.

**What we have:**
- **Noisy lighting:** in realtime mode the path tracer replaces the lit opaque colour in `hdr_rt`. It then runs its own
  temporal accumulation (SVGF-style history) and two à-trous passes (`pt_pass.rs`, `pt_atrous*`).
- **Diffuse albedo:** `albedo_rt` exists at render size.
- **Roughness:** the G channel of `material_rt` (Rg8Unorm: metallic, roughness).
- **Normals:** no normal target. The path tracer computes them in its kernel. **New:** one render-size target written by
  the opaque pass or by the kernel.
- **Specular albedo:** none. **New:** from metallic, albedo and the BRDF LUT, which we already have.
- **Matrices:** on the CPU each frame.
- **Hit distance:** the kernel has it. **New:** an optional output.
- **Whether the colour must be demodulated** (divided by albedo) before it is given: not stated in the headers. To be
  found from Apple's documentation or a test.

**What it would replace:** the path tracer's temporal accumulation and à-trous passes, plus the TAA or upscale step,
in one platform step.

**Size, roughly:**
- two new render-size targets (normals, specular albedo) and an optional hit-distance output;
- AO and the transparency overlay need a decision of their own;
- the seam gains a denoiser variant: inputs that extend `PlatformUpscaleInputs` with the guide textures and matrices,
  behind its own `limits` query;
- the proof is the same shape as section 5, against our SVGF output.
- My estimate is about twice the first step's work, once the first step has landed. Its OS floor (macOS 26, iOS 26)
  covers only recent systems, so the fallback matters more here.

**Not considered here:** the frame interpolator. It generates frames rather than reconstructing them, and changes
latency and pacing. Whether to use it is a decision for later.
