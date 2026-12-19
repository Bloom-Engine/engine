# Octahedral impostors

Cook a rigid model once and place it manually. The renderer creates the pipelines on the first successful load. Nothing is baked during play. EN-015's colour atlas and billboard helpers still work independently.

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

The helper uses the largest projected pixels per metre across cameras, multiplied by scale and the bias set by `setImposterLodBias` (default 1). The reference threshold is 6.24 px/m, capped so the sphere spans at most 80% of a capture at the threshold. In perspective the projection factor is render height times the absolute vertical projection scale divided by twice the eye distance. Orthographic cameras omit the distance. Enter below 90%, return above 110%, and hold for half a second after a switch. Opposing noise thresholds fade over 0.25 s. The camera's choice switches shadow casters halfway through. The impostor advances the dissolve with its own rendered frame index. Scene geometry still uses elapsed wind time at 60 Hz. At different rates or during a pause the phases can diverge, so individual fade pixels can overlap or leave gaps.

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

* Base is RGBA8 sRGB with linear coverage. Lower mips carry surviving area and average visible colours in linear light. Empty borders borrow visible RGB.
* Surface is linear. RA stores the octahedral object normal as round(128 + 127 × coordinate), giving zero an exact code. G holds continuous roughness across the full byte. B combines authored occlusion with cosine-weighted visibility against other captures.
* Depth is R16Float. Its magnitude is 0.5 + dot(P − C, D) / (2R). A negative sign marks masked foliage on full-sphere assets. Uncovered texels are zero. The selected depth is an actual sample from the strongest covered depth cluster. Coverage alpha determines validity.

For each mip of width W and grid G, count G² × (2W² + 32 ceil(W/4)²) bytes compressed or 10 G² W² raw, before GPU alignment. A 13×13 grid at 128 px uses 14.09 MiB compressed and 35.21 MiB raw. Assets are fully resident. Instance buffers grow by powers of two at 96 bytes per placement.

## Rendering

Desktop and MobileHigh use the containing octahedral triangle. MobileMid and MobileLow keep the nearest view until another is better by 0.04 radians. A depth sample corrects the projected coordinate once. Coverage weights the front group of compatible surfaces. Both passes use a stable cutoff for solids and a 0.39 contour for foliage (0.30 from mip 2). The camera rounds minified opaque depth toward the eye by one representable step to resolve ties at terrain contact. A single opaque pass writes jittered fragment depth, HDR, metallic zero and roughness, reconstructed velocity and albedo with indirect weight. No impostor prepass is needed.

Within shadow reach the existing cascade and virtual receiver filters own the shadow, avoiding a second, coarser occlusion test on the same surface. Outside, two light captures compare the reconstructed point with four bilinearly weighted depth taps each. On buildings the shader offsets the receiver along the normal, then compares each tap against the receiver plane at that texel centre. The tolerance includes half-float rounding. A light-facing draw overlays the live cascades. It does not populate virtual pages or local light maps. Virtual pages have their own residency and invalidation budget. A moving or fading placement would have to invalidate both its previous and current pages.

The camera layout binds three arrays plus six shared lighting textures (environment, BRDF table, cascade array, diffuse environment, GTAO history and depth history), two optional virtual shadow textures and one optional local shadow texture. The maximum is 12 of WebGPU's 16. The caster layout uses three. Material ABI v4 is unchanged. The rest of the engine still has its own texture requirements.

## Reproducing the proof

Run from the repository root with a shared target directory.

```sh
export CARGO_TARGET_DIR="$PWD/target/build"
cargo build --release --manifest-path tools/bloom-cook/Cargo.toml
cargo test --release --manifest-path native/shared/Cargo.toml --lib imposter::proof -- --ignored --nocapture --test-threads=1
```

The test binary expects `bloom-cook` beside its `deps` directory. Timing needs a timestamp-capable BC7 GPU. With ASTC available the proof also compares that format. The proof pipes raw procedural packages through `bloom-cook imposter - - --format bc7` or `astc`. Both dashes denote standard streams. The hill test writes paired full-size views under `target/imposter/` at the repository root. The mesh is on the left. The per-picture CSV uses display RGB weighted by 0.2126, 0.7152 and 0.0722 and counts pixels closer than the same terrain without the object. Contrast is the brightest third's mean minus the darkest third's mean over the crown or block. The shadow test counts visible ground pixels darkened by more than 0.05. Timing uses separate 1080p camera and light passes with GPU timestamps, 16 warmup frames and 128 alternating frames. It includes attachment loads and stores, excludes CPU submission, post effects and normal scene culling, and compares cached mesh draws with one instanced draw. A separate light uniform buffer avoids truncating mesh casters at the normal cascade limit.
