# Octahedral impostors

Impostors are **off by default**: GPU resources are allocated when a game first loads one or sets a custom atmosphere. Two limits apply to the GPU split (`setModelImposter`): it supports **rigid single-primitive models only**, and it **assumes placements don't move** when it writes motion vectors. Anything else keeps drawing the mesh. Known follow-up: at 300 m with a low sun, a few extra highlights can appear at deep doorways.

Cook a rigid model once. Place it manually or attach its atlas to a model for per-instance selection. Nothing is baked during play. EN-015's colour atlas and billboard helpers still work independently.

```sh
bloom-cook imposter olive.glb olive.bimp --grid 13 --size 128 --format bc7
bloom-cook imposter olive.glb olive-mobile.bimp --grid 9 --size 96 --format astc
bloom-cook imposter block.gltf block.bimp --building
```

Build the command with `cargo build --release` in `tools/bloom-cook`. The default is a 9 by 9 grid of 128-pixel squares. Choose an odd grid from 3 to 15 so the zenith, horizon and fold vertices are represented. Choose 96 or a power of two from 8 through 256. At 96 the last reduction covers all nine children of the 3×3 mip. Trees have a full sphere of captures. Buildings use the upper hemisphere, including its rim.

The offline software rasterizer uses Bloom's staged glTF scene, including each node placement, vertex colour times base factor, decoded base, normal, roughness and occlusion textures, MASK and double-sided faces. Use ordinary RGBA-decodable textures and repeating UVs. It rejects skins, animations, morphs, blended and refractive surfaces. The stored material is dielectric. Emission, metal, wind, special material layers and custom shaders are outside this format.

## Placement

```ts
const olive = loadImposter("olive.bimp");
const mesh = loadModel("olive.glb");

// Each frame after setting up the camera and sun
drawImposter(olive, position, yawDegrees, scale, 42);

// Or let the camera decide which representation to draw
drawImposterLod(mesh, olive, 42, position, yawDegrees, scale);

// When the asset is no longer needed
unloadImposter(olive);
```

Use one call per placement per frame. The last argument of the direct draw is optional. Give moving placements a unique, stable positive integer key per asset. With zero, motion history follows draw order. Scale must be positive. Web uses the usual byte preloads. A failed load returns zero. The helper keeps the mesh for missing packages, skinned models, active ray scenes and buildings viewed from below their centre. Use the helper wherever the original geometry is required. Direct draws have no associated ray geometry.

The helper uses the largest projected pixels per metre across cameras, multiplied by scale and the bias set by `setImposterLodBias` (default 1). The reference threshold is 6.24 px/m, capped so the sphere spans at most 80% of a capture at the threshold. In perspective the projection factor is render height times the absolute vertical projection scale divided by twice the eye distance. Orthographic cameras omit the distance. Enter below 90%, return above 110%, and hold for half a second after a switch. Opposing noise thresholds fade over 0.25 s. The camera's choice switches shadow casters halfway through. The mesh and impostor use the same TAA frame count modulo 64 for their noise, even after a resize or a history reset. They draw each pixel covered by both silhouettes exactly once. The silhouettes can still differ at the edges.

## GPU selection for instanced materials

```ts
// Once, with the same model and atlas as above
setModelImposter(mesh, olive);
setMaterialCastsShadow(material, 3, 1, true);

// Each frame, with the same origin the material adds in its vertex shader
drawMeshWithMaterialInstancedAt(material, mesh, 0, instances, count,
  origin.x, origin.y, origin.z, 0);

// To return to the ordinary instanced path
setModelImposter(mesh, 0);
```

Use a rigid single-primitive model and an opaque or cutout instanced material. The atlas represents the entire model. Combine trunk and cards into one cutout primitive for this path. Use the normal 48-byte instance record and the engine's position, Y rotation, positive uniform scale and RGB tint conventions. The quad assumes stationary instances for velocity. It cannot reproduce procedural deformation, arbitrary shading or effects driven by `instance_extra`. All three extra components stay intact. The material variant expects one vertex input struct with locations 7–9 and either shared vertex/fragment varyings with builtin position, or position alone with a zero-argument fragment. It reserves location 12 for a flat dissolve. Specialization is lazy and leaves the authored shadow shader alone.

No attachment uses the ordinary #770 path. Missing atlases, incompatible shader layouts, multi-primitive or skinned models, scene/impulse reads, thinning, fractional caster shares, ray scenes, oversized buffers and devices with fewer than five compute storage bindings keep the mesh. Unloading the atlas detaches it. A building stays mesh when any camera is below its centre. Shadow casting is opt-in. Set the desired number of directional cascades and full share. Planar probes keep the mesh. The existing virtual and local shadow limitations below apply.

Selection runs on the original instance buffer before the shadow and HDR passes. Each source index owns a level and age, keyed by model, material, instance buffer and ordinal among draws sharing those handles. Keep source order and this relative draw order stable. Moving the origin preserves history. Releasing the buffer or changing the attachment drops it. Unused batches expire after 180 frames. The compute shader takes the maximum demand across the current camera and split cameras, using the same render height, unjittered projection, distance, scale, bias and threshold as the manual helper. The first sample uses the threshold directly. Subsequent switches use the 90%/110% band and 0.5 s hold.

Selection updates invisible sources too. The camera frustum compacts into separate mesh and indexed quad lists. During the 0.25 s fade both lists receive the instance. A parallel float per output packs the threshold, fade direction and TAA frame phase for both pipelines. Both use the scene shader’s interleaved gradient noise. The incoming level takes values at or above the threshold and the outgoing level takes values below it. This partitions the mask exactly wherever both silhouettes cover the pixel. Geometry and cutout differences can still change coverage at edges.

Once the cascade matrices are fitted, a second compute pass tests **all original instances** against each enabled light frustum. It reads the camera state, switching casters at 0.125 s without fading or making a light-space level decision. Split casters use fresh moving overlays. A compute pass boundary separates each producer from its consumers. Camera and cascades each have two disjoint indexed indirect draws with first instance zero. There is no runtime readback. The eight record ranges, state and two camera dissolve ranges cost 400 bytes per source slot plus 384 bytes per draw (4,000,384 bytes at 10,000 slots). A 288-byte light uniform and 12-byte index buffer are shared.

## Custom atmosphere

Import `loadImposter`, `unloadImposter`, `drawImposter`, `drawImposterLod`, `setImposterLodBias`, `setModelImposter`, `setImposterAtmosphere` and `getImposterAtmosphereError` from `@bloomengine/engine/core` or the package root.

If your opaque material adds haze, give `setImposterAtmosphere(wgsl: string): number` the same WGSL function. One hook covers all manual and GPU-selected impostors, including assets loaded later. It runs after lighting, just before the camera pass writes HDR. It leaves depth, coverage, motion, albedo and shadow casters alone. Bloom still applies its own aerial perspective and height fog from depth in the composite afterwards. Games using only those effects can leave the hook unset.

Supply a single function with the signature below. `hdr` is linear, scene-referred RGB before exposure. Return colour in the same space. `world_pos` is the reconstructed surface point and `camera_pos` is the eye, both in world-space metres.

- `sample_env(dir: vec3<f32>, lod: f32) -> vec3<f32>` takes a world-space direction and explicit mip level. It samples the same prefiltered specular sky as the material helper in `common/pbr.wgsl`, including seam clamping and environment intensity.
- `env_mip_count() -> f32` returns the number of levels. The last level is `env_mip_count() - 1.0`. In a custom material you can define the equivalent helper with `return f32(textureNumLevels(env_tex));`.

This example starts at 400 m, uses an exponential scale of 850 m and increases the haze weight between 600 m and 2 km. It lifts the view direction toward the sky and samples 35% of the way along the mip chain.

```wgsl
fn imposter_atmosphere(hdr: vec3<f32>, world_pos: vec3<f32>, camera_pos: vec3<f32>) -> vec3<f32> {
    let ray = world_pos - camera_pos;
    let d = length(ray);
    let direction = normalize(ray / max(d, 0.001) + vec3<f32>(0.0, 0.18, 0.0));
    let sky = sample_env(direction, 0.35 * (env_mip_count() - 1.0));
    let amount = 1.0 - exp(-max(d - 400.0, 0.0) / 850.0);
    return mix(hdr, sky, amount * mix(0.8, 1.0, smoothstep(600.0, 2000.0, d)));
}
```

Set the hook at load time. Pass `""` to restore the original pipelines. Success returns zero and clears the previous diagnostic. On WGSL parse, validation or pipeline creation failure the setter returns nonzero, logs the diagnostic and keeps the previous pair of colour pipelines. Read the message with `getImposterAtmosphereError()`. On the web, WGSL checks are synchronous. For valid WGSL, zero means the browser accepted the request for validation. WebGPU reports device errors asynchronously, so the previous pair stays active until the browser clears both pipelines. A late failure is logged and available through the same getter. A later call supersedes any pending change.

```ts
if (setImposterAtmosphere(hazeSource) !== 0) {
  console.error(getImposterAtmosphereError());
}
```

## BIMP v1

The 80-byte little-endian manifest precedes the base, surface and depth arrays. Use `--format bc7` (default) for desktop, `--format astc` for ASTC 4×4 on mobile or `--format raw` for uncompressed output. Ship one package per target. If the device lacks the chosen block format, a models3d build decodes every level to RGBA8 before upload. Recook first-round packages because the surface and depth packing changed.

| Byte | Field |
| --- | --- |
| 0 | Four bytes `BIMP`, one-byte version 1 |
| 5 | `Y+XZ` followed by NUL, the basis convention below |
| 10 | `s8r8d2` for raw or `k2k2d2` for compressed |
| 16, 20, 24 | u32 grid width, frame width and projection (0 full, 1 hemisphere) |
| 28 | f32 silhouette cutoff |
| 32, 44 | Three f32 centre coordinates, then f32 radius including 5% margin |
| 48 | 32-byte source geometry hash, zero for procedural input |

Map grid indices inclusively to [-1, 1]. Full views decode X,Z with Y as the octahedral pole. Hemi views first rotate to X,Z = ((u+v)/2, (u-v)/2). D points toward the viewer. Right is normalized Y cross D, using Z instead of Y when |D.y| exceeds 0.999. Up is D cross right. The first row is at the top. Each raw array is layer-major, layer y × grid + x, each layer largest mip through 1×1 with no padding. Compressed base and surface are each a u32 byte count followed by a KTX2 array. Their Vulkan formats select the same block family with sRGB and linear transfer respectively. R16Float depth always follows in raw order.

* Base is RGBA8 sRGB with linear coverage. Lower mips average coverage only. The winning depth sample supplies RGB, normal, roughness and occlusion together. Empty borders borrow visible RGB. Recook old packages to get this change.
* Surface is linear. RA stores the octahedral object normal as round(128 + 127 × coordinate), giving zero an exact code. G holds continuous roughness across the full byte. B combines authored occlusion with cosine-weighted visibility against other captures.
* Depth is R16Float. Its magnitude is 0.5 + dot(P − C, D) / (2R). A negative sign marks masked foliage on full-sphere assets. Uncovered texels are zero. The selected depth is an actual sample from the strongest covered depth cluster. Coverage alpha determines validity.

For each mip of width W and grid G, count G² × (2W² + 32 ceil(W/4)²) bytes compressed or 10 G² W² raw, before GPU alignment. A 13×13 grid at 128 px uses 14.09 MiB compressed and 35.21 MiB raw. Assets are fully resident. Manual placement buffers grow by powers of two at 96 bytes per placement.

## Rendering

The GPU split, Desktop and MobileHigh use the containing octahedral triangle. Manual placements on MobileMid and MobileLow keep the nearest view until another is better by 0.04 radians. A depth sample corrects the projected coordinate once. Foliage blends the covered front group. A building chooses the hit with the strongest coverage times triangle weight. Other hits taper to zero by 0.65 mip texel of separation along the same ray. A minified vertical return can disappear from every coarse hit. The perspective building shader checks five horizontal fine texels and only accepts a grazing plane whose intersection projects inside its source texel. Both passes use a stable cutoff for solids and a 0.39 contour for foliage (0.30 from mip 2). The camera rounds minified opaque depth toward the eye by one representable step to resolve ties at terrain contact. A single opaque pass writes jittered fragment depth, HDR, metallic zero and roughness, reconstructed velocity and albedo with indirect weight. No impostor prepass is needed.

Within shadow reach the existing cascade and virtual receiver filters own the shadow, avoiding a second, coarser occlusion test on the same surface. Outside, two light captures compare the reconstructed point with four bilinearly weighted depth taps each. On buildings the shader offsets the receiver along the normal, then compares each tap against the receiver plane at that texel centre. The tolerance includes half-float rounding. For overhead light or a wall facing the sun directly, reproject the two maps onto a common estimated blocker along the sun ray. With low oblique light the views can see different side blockers, so keep the two original comparisons. At grazing angles test the eye-facing edge of the receiver footprint. A light-facing draw overlays the live cascades. It does not populate virtual pages or local light maps. Virtual pages have their own residency and invalidation budget. A moving or fading placement would have to invalidate both its previous and current pages.

The camera layout binds three arrays plus six shared lighting textures (environment, BRDF table, cascade array, diffuse environment, GTAO history and depth history), two optional virtual shadow textures and one optional local shadow texture. The existing group 1 environment is an equirectangular HDR texture. The stock shader reads its dimensions for seam clamping. Only the hook samples its specular radiance. Both layouts use at most 12 of WebGPU's 16 sampled textures (3 + 6 + 2 + 1). The caster layout uses three. Material ABI v4 is unchanged. The rest of the engine still has its own texture requirements.

## Reproducing the proof

For the atmosphere comparison, run `cargo test --release --manifest-path native/shared/Cargo.toml --lib imposter::proof::haze -- --include-ignored --nocapture --test-threads=1`. The tests use a raw atlas and need no external assets. The colour test compares mean display RGB (0–255) over tree pixels selected by depth at 600 m and 2 km. At the midpoint of the 0.25 s fade it uses the two reference depths to identify the mesh and impostor pixels in the same frame. The hill test writes `target/haze/hill.png` with hazed mesh terrain on both sides, stock impostors on the left and the hook on the right.

Run from the repository root with a shared target directory.

```sh
export CARGO_TARGET_DIR="$PWD/target/build"
cargo build --release --manifest-path tools/bloom-cook/Cargo.toml
cargo test --release --manifest-path native/shared/Cargo.toml --lib imposter::proof -- --ignored --nocapture --test-threads=1
```

The test binary expects `bloom-cook` beside its `deps` directory. Timing needs a timestamp-capable BC7 GPU. With ASTC available the proof also compares that format. The proof pipes raw procedural packages through `bloom-cook imposter - - --format bc7` or `astc`. Both dashes denote standard streams. The hill test writes paired full-size views under `target/imposter/` at the repository root. The mesh is on the left. The per-picture CSV uses display RGB weighted by 0.2126, 0.7152 and 0.0722 and counts pixels closer than the same terrain without the object. Contrast is the brightest third's mean minus the darkest third's mean over the crown or block. The shadow test counts visible ground pixels darkened by more than 0.05. The manual draw benchmark in `timing.csv` uses separate 1080p camera and light passes with GPU timestamps, 16 warmup frames and 128 alternating frames. It includes attachment loads and stores, excludes CPU submission, post effects and normal scene culling, and compares cached mesh draws with one instanced draw. A separate light uniform buffer avoids truncating mesh casters at the normal cascade limit.

The proof writes 12 paired views for 100, 150, 300 and 600 m under east, noon and west light. `crops_round3.png` uses the reviewer's four rows at 3× nearest. Preserve `crops_round2.png` from the v1 proof in the same folder to also generate `defects_round3.png`. Its columns are mesh, v1, current at 4× nearest. `defects.txt` contains the measurements. The original source pixels are measured before enlargement.

### Round three measurements

Apple M1 Max, Metal, 1920×1080 per view, 13×13 captures at 128 px, BC7. All rectangles below are half-open in one view. Luma is in display codes from 0 to 255. High pass is the mean absolute difference from the four axial neighbours' mean, excluding the rectangle's border.

At 150 m noon the visible error was above the left doorway. The outside sunlit pier was already flat. With blending disabled, the nearest view (layer 9) at (980,551) gave an object normal of (0, −0.007935, 0.9995). The three-view result was identical. The three ray distances were 0.10750, 0.10736 and 0.10736 diameters, a spread below 0.02 capture texel. The normal was also identical at (980,545), but self-shadow visibility changed from 0.000 there to 0.199 at (980,551). The two displaced overhead shadow edges caused the band. Reprojection aligns these edges. The depth agreement rule separately limits contamination at genuine depth steps.

| Noon region | Mesh mean / high pass | v1 | Round 3 |
| --- | ---: | ---: | ---: |
| Above door [976,987) × [541,553) | 105.103 / 0.051 | 107.621 / 0.969 | 105.321 / 0.120 |
| Outside pier [970,974) × [537,563) | 140.575 / 0.091 | 139.447 / 0.000 | 139.448 / 0.000 |

At 300 m west, v1 averaged normals within the winning cluster and RGB across the footprint. Roughness and AO already followed depth. At (984,532) even the nearest capture sampled the front wall, with a Z normal of 0.9995. Keeping the winning material alone raised the missing strip's peak to only 105.604, still zero bright pixels wide. Fine grazing-plane recovery and the receiver correction restored the return. The outer tower edge was already lit. Two rows of the recovered strip are a pixel wider than the mesh, and some fine hits at the right doorway also catch the sun. The table averages the row maximum and the number of pixels above 155 per row.

| West region | Mesh peak / px | v1 | Round 3 |
| --- | ---: | ---: | ---: |
| Tower return [982,987) × [530,540) | 180.673 / 1.000 | 104.832 / 0.000 | 180.043 / 1.200 |
| Tower outer [972,978) × [529,536) | 180.796 / 3.286 | 181.477 / 3.000 | 180.703 / 3.143 |
| Left edge [960,966) × [539,551) | 180.796 / 3.000 | 180.669 / 3.000 | 180.699 / 3.000 |

For the manual switch the trunk rows agreed at 568 (130 m) and 561 (170 m). Mesh/impostor depths were 129.903/129.967 m and 169.892/170.003 m. Both crossings repeated with 0.951 and 0.830 codes of mean change respectively. The shadow check found 2,876 mesh and 2,623 impostor ground pixels. The memory check counted 14,776,346 bytes for each compressed format and 36,918,050 bytes for the raw or decoded arrays. The depth payload survived compression byte for byte.

### Split proof

`split_hill.png` places 10,000 olives and 164 blocks on rolling ground out to roughly 600 m. The initial visible lists contained 343 mesh and 6,911 impostor olives plus 71 mesh and 49 impostor blocks. `split_lists` compares each output record, its source identity, extra fields, dissolve and all eight counts to a CPU reference over ten time and bias samples. Initial olive mesh/impostor counts were 530/3,226, 530/9,470 and 530/9,470 for the three cascades. Each sample included 6,997 off-camera caster entries summed across cascades. See `split_counts.txt` for the hold, midpoint changes and reverse transition. All 4,765 fade pairs agreed. The test checks all 65,536 fixed-point noise samples and runs both production predicates over all 2,073,600 pixels for each of eight observed masks on the GPU. There were zero holes or overlaps. Only the tests read these buffers back.

`split_cost` moves the eye back so all visible olives qualify for the atlas. It times the real selection and culling, three fresh cascades with 900 m shadow distance, and the 1080p opaque material pass together, excluding post effects, CPU submission and readback. The ordinary and attached models share the geometry, material and input records. There are 16 warmups and 128 alternating measured frames, 64 per mode. GPU timestamps and per-frame totals are in `split_timing.csv` and quartiles in `split_timing.txt`. The far camera submitted 9,689 quads and the cascades submitted 761, 8,632 and 10,000.

| 10,000 far olives, camera + cascades | Q1 (ms) | Median (ms) | Q3 (ms) |
| --- | ---: | ---: | ---: |
| Mesh | 6.107 | 7.065 | 7.970 |
| GPU split | 4.876 | 5.272 | 5.663 |

On this run the split saved 1.793 ms at the median (25.4%). The same comparison on a different GPU or a hill with a different fraction of near trees can change substantially.

For the no-attachment check, run the `instance_cull` integration test on each revision with separate `BLOOM_TEST_PICTURES` directories. The four 160×160 PNGs (whole, culled, margin and no margin) were byte-identical to both the branch base `6f0fe5b6` and local `origin/main` at `b3e10408`. All 307,200 decoded RGB bytes matched per comparison. The origin test kept 170 of 441 instances and lit 8,332 pixels in both paths.
