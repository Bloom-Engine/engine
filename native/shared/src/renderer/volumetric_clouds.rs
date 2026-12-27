//! Volumetric clouds: a layer of cumulus marched at a quarter of the pixels, carried over frames.
//!
//! The sky's cloud deck (`common/clouds.wgsl`) is a flat picture on a plane. This is the same deck
//! given a body: a slab from `base` to `top` metres whose cover, seen from above, is the deck's own
//! field (so the shadow the ground takes from `cloud_shadow_at` falls under these clouds), shaped
//! into heaped tops and frayed edges by a tiling 3D noise. Off by default; a frame with it off
//! records nothing and allocates nothing.
//!
//! Two passes, recorded right after the scene compose (before the lit fog):
//!
//! 1. **march** (compute, half width by half height): per pixel a ray through the slab, up to 96
//!    steps placed by a per-frame offset, each lit by seven steps toward the sun (with the
//!    multiple-scattering approximation of a second, slower extinction) and by the sky's ambient.
//!    The ray stops at the scene's farthest depth in its 2x2 block, so clouds behind a hill are not
//!    marched. Each frame one of these pixels in sixteen is marched, in turn (Bayer order over
//!    4x4 blocks, each block starting at its own turn); a marched pixel is blended with last frame's value looked up where its cloud
//!    was then (0.75 history), the others carry that value over, and those new on screen (or
//!    whose cloud was within half a pixel of the edge) are marched at once. That hides the per-frame offset and cuts the cost sixteenfold.
//! 2. **apply** (fullscreen, blended into the composed HDR image): where the scene lies beyond the
//!    cloud's distance, `colour = colour * transmittance + in-scatter`.
//!
//! The noise volume (64³, RGBA8) is made on the CPU once, the first time the clouds are on:
//! R a Perlin-Worley shape, G B A Worley at three higher frequencies for the edges.
//!
//! The environment (reflections, probes, the sky's light) gets the clouds too: `env`
//! (`volumetric_clouds_env.rs`).
//!
//! Point lights that reach the layer light the clouds (in the apply pass, at full rate).
//!
//! Not yet: clouds seen from far above the slab over a curved earth; spot lights on the clouds.

#[path = "volumetric_clouds_env.rs"]
pub(super) mod env;

use super::lazy_pipeline::{LazyComputePipeline, LazyRenderPipeline};
use super::{Renderer, HDR_FORMAT};
use crate::gpu;

/// Side of the tiling noise volume, texels.
pub(super) const NOISE_SIZE: u32 = 64;
/// Share of last frame's value kept per frame.
/// Share of last frame's value kept in a pixel marched this frame (one in sixteen is, each frame).
const HISTORY_WEIGHT: f32 = 0.75;
const COLOR_FORMAT: gpu::TextureFormat = gpu::TextureFormat::Rgba16Float;
const DEPTH_FORMAT: gpu::TextureFormat = gpu::TextureFormat::R32Float;

/// What the game sets. See `Renderer::set_volumetric_clouds`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(super) struct Settings {
    pub enabled: bool,
    /// Bottom and top of the layer, metres. A negative base follows the deck (`set_cloud_shadows`'
    /// height), the top then `top` metres above it.
    pub base: f32,
    pub top: f32,
    /// Share of the sky covered, 0 to 1; negative follows the weather (`set_weather`).
    pub coverage: f32,
    /// Extinction per metre inside a dense cloud.
    pub density: f32,
    /// Multipliers of the scene's ambient and sun on the clouds.
    pub ambient_strength: f32,
    pub sun_strength: f32,
    /// How far the march reaches, metres.
    pub range: f32,
    /// How much work a frame does (`Quality`), by device unless the game sets it.
    pub quality: Quality,
    /// Metres across one tile of the shape noise (the heaps a cloud is built of) and of the detail noise
    /// (how big its billows are); 0 follows the layer's thickness (4 and 0.25 times it).
    pub shape_size: f32,
    pub detail_size: f32,
    /// How deep the detail eats into a cloud's edge, 0 (smooth) to 1 (ragged).
    pub detail_strength: f32,
    /// Over how much of the shaped noise a cloud's density rises from its skin: 0.06 a cutout's
    /// hard edge, 1.4 (the default) the soft one of a cumulus in a photograph.
    pub edge_softness: f32,
    /// How flat the clouds' undersides are, 0 (as the noise carves them, the default) to 1: the
    /// bottom ramp of the layer's profile closes to a near step, the body noise is stretched
    /// upright over the lowest fifth of the layer, and the detail erosion bites less deep there.
    pub base_flatness: f32,
    /// The edge softness at a cloud's base (the top keeps its share of `edge_softness`); negative:
    /// the same as `edge_softness`.
    pub base_softness: f32,
}

/// The clouds' work per frame. `High`: a march target of half the render resolution each way, one
/// pixel in 4x4 marched a frame, 48 to 96 long steps and seven toward the sun. `Low` (phones, the TV,
/// the web): the same half-resolution target, one pixel in 8x8 a frame and two thirds of the long
/// steps (the seven toward the sun stay: fewer reached too short a way and lit every cloud through):
/// about a sixth of the march's work. (A quarter-resolution target, a sixteenth of the work, drew
/// clouds too soft for the edges' antialiasing to keep them crisp.)
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Quality {
    Low,
    High,
}

impl Quality {
    /// The device's own: low where a phone's, the TV's or a browser's GPU draws.
    pub fn for_device() -> Self {
        if cfg!(any(
            target_arch = "wasm32",
            target_os = "android",
            target_os = "ios",
            target_os = "tvos"
        )) {
            Quality::Low
        } else {
            Quality::High
        }
    }

    /// How many times longer a step through a cloud's thin fringe is than one through its body:
    /// the soft edges' fringes took most of the march's steps.
    pub(super) fn thin_steps(self) -> f32 {
        match self {
            Quality::High => 6.0,
            Quality::Low => 8.0,
        }
    }

    /// (march target divisor, log2 of the turn block's side, share of the steps, sun steps)
    pub(super) fn plan(self) -> (u32, u32, f32, f32) {
        match self {
            Quality::High => (2, 2, 1.0, 7.0),
            Quality::Low => (2, 3, 0.67, 7.0),
        }
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            enabled: false,
            base: -1.0,
            top: 900.0,
            coverage: -1.0,
            density: 0.04,
            ambient_strength: 1.0,
            sun_strength: 1.0,
            range: 30_000.0,
            quality: Quality::for_device(),
            shape_size: 0.0,
            detail_size: 0.0,
            detail_strength: 0.7,
            edge_softness: 1.4,
            base_flatness: 0.0,
            base_softness: -1.0,
        }
    }
}

/// Mirrors `CloudParams` in `COMMON_WGSL`.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct CloudParams {
    inv_view: [[f32; 4]; 4],
    prev_view_proj: [[f32; 4]; 4],
    /// This frame's unjittered projection times view, for the motion the apply pass writes.
    view_proj: [[f32; 4]; 4],
    /// p00, p11, p20, p21 of the unjittered projection.
    proj: [f32; 4],
    /// base, top, density, range.
    slab: [f32; 4],
    /// coverage (negative: the deck's own threshold), shape frequency, detail frequency, detail strength.
    shape: [f32; 4],
    /// The deck's parameters (`cloud_params`).
    deck: [f32; 4],
    /// xy = wind, z = unused, w = time.
    wind: [f32; 4],
    /// Toward the sun; w = 1 when it is above the horizon.
    sun_dir: [f32; 4],
    sun_color: [f32; 4],
    ambient: [f32; 4],
    /// frame, history weight, march width, march height.
    misc: [f32; 4],
    /// proj[2][2], proj[3][2] of the scene's projection, for its depth.
    lin: [f32; 4],
    /// log2 of the turn block's side, share of the long steps, sun steps, the target's divisor.
    tier: [f32; 4],
    /// The fringe: x = how many times longer a step through thin cloud is, y = how many point
    /// lights reach the clouds (`lights`), z = the share of the edge softness over a cloud's upper
    /// part, w = the transmittance a ray ends at.
    fringe: [f32; 4],
    /// x = base flatness, y = the base's edge softness as a multiple of the edge softness.
    base: [f32; 4],
    /// The air before the clouds (`sky_air::cloud_air`): x = 1 on, y = the aerial volume's range.
    air: [f32; 4],
    /// `sky_air::ambient_tint`: rgb the ambient light's factors; w = 1: a march that missed keeps the
    /// history's distance (`set_volumetric_cloud_depth_history`).
    amb_tint: [f32; 4],
    /// Up to `MAX_CLOUD_LIGHTS` point lights that reach the layer: position and range, then
    /// colour times intensity.
    lights: [[f32; 4]; 2 * MAX_CLOUD_LIGHTS],
}

/// The point lights the clouds take, at most (the first that reach the layer).
const MAX_CLOUD_LIGHTS: usize = 4;

const COMMON_WGSL: &str = "
struct CloudParams {
    inv_view: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    proj: vec4<f32>,
    slab: vec4<f32>,
    shape: vec4<f32>,
    deck: vec4<f32>,
    wind: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_color: vec4<f32>,
    ambient: vec4<f32>,
    misc: vec4<f32>,
    lin: vec4<f32>,
    tier: vec4<f32>,
    fringe: vec4<f32>,
    base: vec4<f32>,
    air: vec4<f32>,
    amb_tint: vec4<f32>,
    lights: array<vec4<f32>, 8>,
};
@group(0) @binding(0) var<uniform> p: CloudParams;

// Sky is the cleared depth (as the lit fog and TAA test it).
const SKY_DEPTH: f32 = 0.99999994;

// Interleaved gradient noise (Jimenez 2014).
fn ign(q: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(q, vec2<f32>(0.06711056, 0.00583715))));
}
// View-space position per metre of view depth for a screen uv.
fn view_ray(uv: vec2<f32>) -> vec3<f32> {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    return vec3<f32>((ndc.x + p.proj.z) / p.proj.x, (ndc.y + p.proj.w) / p.proj.y, -1.0);
}
// Where a point of cloud at `world` was last frame: the deck drifts with the wind (the shapes ride
// on it), so a cloud's history and motion follow that drift as well as the camera. Without it a
// drifting edge moved in jumps of the 4x4 blocks its pixels are marched in, one frame in sixteen.
fn cloud_then(world: vec3<f32>) -> vec3<f32> {
    let moved = cloud_drift(p.wind.xy, p.wind.w, p.deck.w) - cloud_drift(p.wind.xy, p.wind.z, p.deck.w);
    return world - vec3<f32>(moved.x, 0.0, moved.y);
}

// Metres from the camera along the pixel's ray to the scene, or a very long way for the sky.
fn scene_distance(depth: f32, ray_len: f32) -> f32 {
    if (depth >= SKY_DEPTH) {
        return 1.0e9;
    }
    return p.lin.y / (depth + p.lin.x) * ray_len;
}
";

const MARCH_WGSL: &str = "
@group(0) @binding(1) var noise_tex: texture_3d<f32>;
@group(0) @binding(2) var noise_samp: sampler;
@group(0) @binding(3) var depth_tex: texture_depth_2d;
@group(0) @binding(4) var history_color: texture_2d<f32>;
@group(0) @binding(5) var lin_samp: sampler;
@group(0) @binding(6) var out_color: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var out_depth: texture_storage_2d<r32float, write>;
@group(0) @binding(8) var history_depth: texture_2d<f32>;
@group(0) @binding(9) var sky_irradiance: texture_2d<f32>;

fn remap(v: f32, lo: f32, hi: f32) -> f32 {
    return clamp((v - lo) / max(hi - lo, 1e-4), 0.0, 1.0);
}

// The deck's cover above a point: the field `cloud_shadow_at` darkens the ground with, its three
// broad octaves only (the noise volume gives the clouds their small detail; the two finest octaves
// were half the march's time). Their mean stands in for the two left out.
fn cover_fbm(p0: vec2<f32>) -> f32 {
    var s = 0.0;
    var amp = 0.5;
    var q = p0;
    for (var i = 0; i < 3; i = i + 1) {
        s = s + amp * cloud_noise(q);
        q = q * 2.03;
        amp = amp * 0.5;
    }
    return s + 0.046875;
}
fn cover_at(xz: vec2<f32>) -> f32 {
    let f = cover_fbm((xz - cloud_drift(p.wind.xy, p.wind.w, p.deck.w)) * p.deck.z);
    let cover = p.shape.x;
    if (cover < 0.0) {
        return smoothstep(0.56, 1.04, f);
    }
    let c = clamp(cover, 0.0, 1.0);
    let lo = mix(0.86, -0.26, c);
    return smoothstep(lo, lo + mix(0.42, 0.20, c), f);
}

// Extinction per metre at `pos`, its cover `cov` above it. `fine`: with the eroded edges.
fn density_at(pos: vec3<f32>, cov: f32, fine: bool) -> f32 {
    let h = (pos.y - p.slab.x) / max(p.slab.y - p.slab.x, 1.0);
    if (h <= 0.0 || h >= 1.0 || cov <= 0.0) {
        return 0.0;
    }
    // A flat base and tops that rise with the cover: thin cloud stays low, a dense one towers.
    let top = mix(0.3, 1.0, cov);
    // `base.x`, the base's flatness: the profile's bottom ramp closes to a near step (84 m of a
    // 1200 m layer at 0, 24 m at 0.8), so every cloud begins at the one condensation level.
    // `low` weighs the lowest eighth of the layer, smoothly (no zone edge to band at).
    let flat = p.base.x;
    let low = flat * (1.0 - smoothstep(0.0, 0.12, h));
    let profile = smoothstep(0.0, 0.07 * (1.0 - 0.9 * flat), h)
        * (1.0 - smoothstep(top * 0.55, top, h));
    let c = cov * profile;
    if (c <= 0.0) {
        return 0.0;
    }
    // The noise rides with the deck's drift, so the clouds keep their shape as they travel.
    let drift = cloud_drift(p.wind.xy, p.wind.w, p.deck.w);
    let q = pos - vec3<f32>(drift.x, 0.0, drift.y);
    // Under a flat base the body noise is stretched upright over the lowest fifth of the layer
    // (up to 1 / (1 - flatness) times at the base, easing back to none at a fifth, smoothly): a
    // cloud's lower part becomes a column under its body, so the step at the base cuts the body
    // flat instead of leaving thin pancakes of noise that has no cloud above it.
    var qb = q;
    let rise = max(0.2 - h, 0.0);
    qb.y = q.y + flat * rise * rise * 2.5 * (p.slab.y - p.slab.x);
    let n = textureSampleLevel(noise_tex, noise_samp, qb * p.shape.y, 0.0).r;
    // The cover decides where there is cloud, not how thin it is: inside, a cumulus is as dense
    // as any (it was scaled by the cover, so at 0.4 every cloud was a mist the sun lit through:
    // no shadow side, no dark base, soft edges).
    var s = remap(n, 1.0 - c, 1.0);
    if (fine && s > 0.0) {
        let d4 = textureSampleLevel(noise_tex, noise_samp, q * p.shape.z, 0.0);
        let detail = d4.g * 0.625 + d4.b * 0.25 + d4.a * 0.125;
        // Wisps at the base, billows higher up.
        let erode = mix(detail, 1.0 - detail, clamp(h * 4.0, 0.0, 1.0));
        // Near a flat base the erosion bites less deep (to a third at the base, smoothly): it
        // frays the rim and textures the underside but no longer carves up into the cloud, and
        // the density inside still follows the noise, so the base keeps its texture.
        s = remap(s, erode * p.shape.w * (1.0 - 0.65 * low), 1.0);
    }
    // Density rises from a cloud's skin over `lin.w` of the remapped noise (the edge softness),
    // as a power 0.7 of a smoothstep: soft at the fringe, most of the density soon inside. At
    // 0.06 (as it was) the edge was a cutout: the 10-90 % rise across it a few pixels wide where
    // a photograph's is tens. Over a cloud's upper part the softness falls to `fringe.z` of
    // itself: the tops stay a cumulus' heaped, sunlit skin (soft throughout, a top seen from
    // above was a fifth darker than a white surface in the same sun, its base as bright as it).
    // `base.y`: the softness at the base as a multiple of the same (1 unless baseSoftness is set).
    let soft = p.lin.w * mix(p.base.y, p.fringe.z, smoothstep(0.35, 0.8, h / top));
    return pow(smoothstep(0.0, soft, s), 0.7) * p.slab.z;
}

fn hg(cos_t: f32, g: f32) -> f32 {
    let g2 = g * g;
    return (1.0 - g2) / (12.566371 * pow(max(1.0 + g2 - 2.0 * g * cos_t, 1e-4), 1.5));
}

// Optical depth from `pos` toward the sun through the cloud above it. The deck's cover is taken as
// `cov` all along the way (it changes over kilometres; the seven steps span a kilometre),
// which spares seven evaluations of its field per step.
fn sun_depth(pos: vec3<f32>, cov: f32) -> f32 {
    let thick = p.slab.y - p.slab.x;
    var od = 0.0;
    var t = 0.0;
    // From 8 m, doubling (8 to 512 m, a kilometre in all): the first step decides how bright
    // the sunlit skin of a cloud is (a long one, 3 % of the layer, put every sample a few optical
    // depths deep and the sun never reached the clouds). Longer reaches, with one sample standing
    // for hundreds of metres, found some neighbouring cloud from nearly every point and put every
    // cloud in full shadow. The last, 512 m, reaches through a tower to its top: with half a
    // kilometre a base under a kilometre of cloud saw half its optical depth and stayed as bright
    // as a thin cloud's (base against sunlit top 0.54 seen from the ground; 0.48 with it).
    var dt = 8.0;
    for (var i = 0; i < i32(p.tier.z); i = i + 1) {
        let s = pos + p.sun_dir.xyz * (t + dt * 0.5);
        // The first four (8 to 64 m) with the eroded detail, as the eye sees the cloud: without it
        // the skin the eye sees lay inside the cloud's smoother body, an optical depth of 10 or
        // more from the sun even on the sunlit side, and no side of a cloud was lit.
        od += density_at(s, cov, i < 4) * dt;
        t += dt;
        dt *= 2.0;
    }
    return od;
}


// Sun light scattered toward the eye at a point `od` deep toward the sun, `sigma` its extinction.
// Two parts:
// - once scattered: the sun through `od`, Beer's law, with the two-lobe phase (the silver lining);
// - many times scattered: in a cloud of albedo nearly 1 every photon comes out somewhere, so a
//   thick cloud's sunlit side is about as bright as a white wall and its far side still gets light
//   through. Diffused light falls off with depth as the two-stream model gives it,
//   1 / (1 + 0.75 (1 - g) od) with g 0.85, not exponentially, and scatters about evenly. Its
//   strength, 10 times an isotropic single scatter in a dense cloud, is measured, not derived:
//   it makes a thick cloud's sunlit top reflect 0.9 as much as a white surface (0.8) in the same
//   sun, compared in linear light (tests/volumetric_clouds.rs, the white-surface test; a cumulus
//   reflects 0.7 to 0.9). Thin wisps, where light leaves after a scatter or two, get less of it.
// That alone lit a cloud's far side almost as its near one: lit from the left and then from the
// right, a pixel changed by 0.12 of its light on average (|L - R| / (L + R)), and the clouds looked
// evenly lit from every side. Half of it is taken instead by octaves of scattering (each half as
// strong, its extinction and the phase's lean halved): light that has scattered a few times, still
// falling off exponentially with depth and still leaning the sun's way. With both the shading
// follows the sun (0.22) and a sunlit top stays as bright against a white surface.
// The two-lobe phase at the octaves' four leans (1, 1/2, 1/4, 1/8 of it), for one ray: the angle
// to the sun is the same all along it, so they are worked out once, not at every step.
fn octave_phases(cos_t: f32) -> vec4<f32> {
    return vec4<f32>(
        mix(hg(cos_t, 0.75), hg(cos_t, -0.25), 0.3),
        mix(hg(cos_t, 0.375), hg(cos_t, -0.125), 0.3),
        mix(hg(cos_t, 0.1875), hg(cos_t, -0.0625), 0.3),
        mix(hg(cos_t, 0.09375), hg(cos_t, -0.03125), 0.3),
    );
}

fn sun_scatter(od: f32, ph: vec4<f32>, sigma: f32) -> f32 {
    let single = exp(-od) * ph.x;
    let thick = 1.0 - exp(-sigma * 120.0);
    // (times `thick` again: a thin fringe scatters a few times, not many; lit whole, the soft
    // fringes on a cloud's far side were as bright as on its sunlit one)
    let many = (1.0 + 9.0 * thick) * thick * 0.0795775 / (1.0 + 0.1125 * od);
    // (the octaves: a^i, b^i, c^i for weight, extinction and lean, a = b = c = 0.5; their 7 is measured
    // as the 10 above is)
    let oct = dot(ph, vec4<f32>(1.0, 0.5, 0.25, 0.125)
        * exp(-od * vec4<f32>(1.0, 0.5, 0.25, 0.125)));
    return 0.5 * (single + many) + 0.5 * 7.0 * oct;
}

// Last frame's clouds at `uv`, Catmull-Rom filtered (nine bilinear taps). A pixel is carried over
// for fifteen frames in sixteen: bilinear lookups, one after another while the camera turns, would
// blur the clouds a little more each frame.
fn history_at(uv: vec2<f32>) -> vec4<f32> {
    let size = p.misc.zw;
    let pos = uv * size;
    let c1 = floor(pos - 0.5) + 0.5;
    let f = pos - c1;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let w12 = w1 + w2;
    let o12 = w2 / w12;
    let t0 = (c1 - 1.0) / size;
    let t3 = (c1 + 2.0) / size;
    let t12 = (c1 + o12) / size;
    var r = vec4<f32>(0.0);
    r += textureSampleLevel(history_color, lin_samp, vec2<f32>(t0.x, t0.y), 0.0) * w0.x * w0.y;
    r += textureSampleLevel(history_color, lin_samp, vec2<f32>(t12.x, t0.y), 0.0) * w12.x * w0.y;
    r += textureSampleLevel(history_color, lin_samp, vec2<f32>(t3.x, t0.y), 0.0) * w3.x * w0.y;
    r += textureSampleLevel(history_color, lin_samp, vec2<f32>(t0.x, t12.y), 0.0) * w0.x * w12.y;
    r += textureSampleLevel(history_color, lin_samp, vec2<f32>(t12.x, t12.y), 0.0) * w12.x * w12.y;
    r += textureSampleLevel(history_color, lin_samp, vec2<f32>(t3.x, t12.y), 0.0) * w3.x * w12.y;
    r += textureSampleLevel(history_color, lin_samp, vec2<f32>(t0.x, t3.y), 0.0) * w0.x * w3.y;
    r += textureSampleLevel(history_color, lin_samp, vec2<f32>(t12.x, t3.y), 0.0) * w12.x * w3.y;
    r += textureSampleLevel(history_color, lin_samp, vec2<f32>(t3.x, t3.y), 0.0) * w3.x * w3.y;
    // The filter's lobes can overshoot: no negative light, transmittance within 0..1.
    return vec4<f32>(max(r.rgb, vec3<f32>(0.0)), clamp(r.a, 0.0, 1.0));
}

// The march's view of pixel `px`: its ray, from the camera.
struct Ray { dir: vec3<f32>, cam: vec3<f32>, ray_len: f32 };
fn pixel_ray(px: vec2<u32>) -> Ray {
    return ray_at(px, vec2<f32>(0.5));
}

// A ray through `at` inside pixel `px` (0..1 each way).
fn ray_at(px: vec2<u32>, at: vec2<f32>) -> Ray {
    let uv = (vec2<f32>(px) + at) / p.misc.zw;
    let rv = view_ray(uv);
    return Ray(normalize((p.inv_view * vec4<f32>(rv, 0.0)).xyz), p.inv_view[3].xyz, length(rv));
}

// The side of the block one pixel of which is marched a frame (4 or 8), as a mask.
fn block_mask() -> u32 {
    return (1u << u32(p.tier.x)) - 1u;
}

// The pixel marched this frame in each block, in the order of a Bayer matrix (every frame's pixel
// lies far from the last few frames'): the frame's index within the block, its bits reversed,
// de-interleaved into x ^ y (even bits) and y (odd bits). For 4x4 it gives the table
// (0,0) (2,2) (2,0) (0,2) (1,1) ... (`bayer_offset` in Rust, tested against it).
// Each block starts the order at its own turn (`block_phase`): with one phase for all, a column of
// every block was marched in the same frames, so each column of the picture had its own age. While
// the camera turns, the carry's resampling smooths a carried pixel's noise more the longer it is
// carried, which a fresh march then puts back: the columns came out as faint vertical bars with
// the turn's 4-pixel period, seen in the ambient-lit clouds at night (and hidden by the sun by day).
fn turn_offset(block: vec2<u32>) -> vec2<u32> {
    let bits = u32(p.tier.x);
    let k = (u32(p.misc.x) + block_phase(block)) % (1u << (2u * bits));
    let r = reverseBits(k) >> (32u - 2u * bits);
    var a = 0u;
    var y = 0u;
    for (var i = 0u; i < bits; i = i + 1u) {
        a |= ((r >> (2u * i)) & 1u) << i;
        y |= ((r >> (2u * i + 1u)) & 1u) << i;
    }
    return vec2<u32>(a ^ y, y);
}

// The turn block `block` starts its order at (0 .. turns - 1), from interleaved gradient noise, so
// neighbouring blocks, along a column as well as a row, are at different turns.
fn block_phase(block: vec2<u32>) -> u32 {
    let turns = 1u << (2u * u32(p.tier.x));
    return min(u32(ign(vec2<f32>(block)) * f32(turns)), turns - 1u);
}

// How many times the pixels of `block` have been marched (their turns through the order so far).
fn block_turns(block: vec2<u32>) -> f32 {
    let turns = 1u << (2u * u32(p.tier.x));
    return floor((p.misc.x + f32(block_phase(block))) / f32(turns));
}

// One pixel in sixteen is marched each frame, in turn (4x4); `cs_carry` gives the others last
// frame's value, looked up where their cloud was then, and marches those that have none (new on
// screen). (Two dispatches rather than one with a
// branch: in one, every SIMD group would hold marching lanes and wait for them.)
@compute @workgroup_size(8, 8, 1)
fn cs_carry(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = vec2<u32>(p.misc.zw);
    if (gid.x >= size.x || gid.y >= size.y || all((gid.xy & vec2<u32>(block_mask())) == turn_offset(gid.xy >> vec2<u32>(u32(p.tier.x))))) {
        return;
    }
    let r = pixel_ray(gid.xy);
    let dir = r.dir;
    let cam = r.cam;
    {
        let was = textureLoad(history_depth, vec2<i32>(gid.xy), 0).r;
        let reach0 = select(min(p.slab.w, 20000.0), was, was < 1.0e8);
        let prev_clip0 = p.prev_view_proj * vec4<f32>(cloud_then(cam + dir * reach0), 1.0);
        if (prev_clip0.w > 0.0) {
            let ndc0 = prev_clip0.xy / prev_clip0.w;
            let prev_uv0 = vec2<f32>(ndc0.x * 0.5 + 0.5, 0.5 - ndc0.y * 0.5);
            // Carried only from inside the history's outer half pixel. Nearer its edge the filter
            // repeats the edge pixel, which holds nothing of the cloud coming on screen from beyond
            // it: an edge pixel carried that way kept its own value while the cloud slid in under
            // it, and dragged it across the picture as streaks (along the top, where a turning camera
            // brings the sky in from above, in the 4-pixel period of the turn's columns). The
            // tolerance keeps a still camera's edge pixels carried.
            let prev_px0 = prev_uv0 * p.misc.zw;
            let inside = vec2<f32>(0.5 - EDGE_SLACK);
            if (all(prev_px0 >= inside) && all(prev_px0 <= p.misc.zw - inside)) {
                let at0 = min(vec2<i32>(prev_px0), vec2<i32>(p.misc.zw) - vec2<i32>(1));
                textureStore(out_color, vec2<i32>(gid.xy), history_at(prev_uv0));
                textureStore(out_depth, vec2<i32>(gid.xy), textureLoad(history_depth, at0, 0));
                return;
            }
        }
    }
    // Nothing to carry over (off screen last frame, or at the edge of what was on screen): marched
    // now, every frame while it lasts, with a new offset each frame (`march_pixel`'s history then
    // averages them, as the turn's pixels average theirs over their turns).
    march_pixel(gid.xy, p.misc.x);
}

// How far into the history's outer half pixel (march pixels) a carried pixel may still look: a
// still camera's edge pixels land on their own centres, give or take rounding.
const EDGE_SLACK: f32 = 0.05;

// Light scattered toward `cam` along `dir` by the clouds before `scene_t` metres, and what is left
// of what lies behind them: rgb in-scatter, a transmittance; `dist` their mean distance (1e9: none).
// `jitter` (0..1) places the first step; `step_share` scales the number of long steps and
// `fine_scale` the length of the short ones in cloud.
struct Marched { value: vec4<f32>, dist: f32 };
fn march_ray(cam: vec3<f32>, dir: vec3<f32>, scene_t: f32, jitter: f32, step_share: f32, fine_scale: f32) -> Marched {
    // The slab along the ray.
    let base = p.slab.x;
    let top = p.slab.y;
    var t0 = 0.0;
    var t1 = -1.0;
    if (cam.y < base) {
        if (dir.y > 1e-4) { t0 = (base - cam.y) / dir.y; t1 = (top - cam.y) / dir.y; }
    } else if (cam.y > top) {
        if (dir.y < -1e-4) { t0 = (top - cam.y) / dir.y; t1 = (base - cam.y) / dir.y; }
    } else {
        t1 = p.slab.w;
        if (dir.y > 1e-4) { t1 = (top - cam.y) / dir.y; }
        if (dir.y < -1e-4) { t1 = (base - cam.y) / dir.y; }
    }
    t1 = min(min(t1, p.slab.w), scene_t);

    var light = vec3<f32>(0.0);
    var trans = 1.0;
    var depth_sum = 0.0;
    var weight_sum = 0.0;
    if (t1 > t0) {
        // Adaptive: long steps through clear air (the slab over its length in 48 to 96 steps,
        // hundreds of metres toward the horizon), and on meeting cloud one long step back and on
        // in short ones (a tenth, 12 to 60 m) until well past it. With long steps only, the first
        // sample in a cloud lay hundreds of metres inside: its sunlit skin was never seen, and
        // every cloud was the even grey of its depths, soft at the edge.
        let coarse = (t1 - t0) / (mix(48.0, 96.0, 1.0 - abs(dir.y)) * step_share);
        let fine = clamp(coarse * 0.1, 12.0, 60.0) * fine_scale;
        let cos_t = dot(dir, p.sun_dir.xyz);
        let ph = octave_phases(cos_t);
        // The sky's light from above and the ground's from below (radiance: irradiance / pi).
        let sky_up = textureSampleLevel(sky_irradiance, lin_samp, vec2<f32>(0.25, 0.02), 0.0).rgb;
        let sky_down = textureSampleLevel(sky_irradiance, lin_samp, vec2<f32>(0.25, 0.98), 0.0).rgb;
        var t = t0 + jitter * coarse;
        // Short steps left before going back to long ones (refreshed in cloud).
        var close = 0;
        for (var i = 0; i < 256; i = i + 1) {
            if (t >= t1) {
                break;
            }
            let pos = cam + dir * t;
            let cov = cover_at(pos.xz);
            var sigma = 0.0;
            if (cov > 0.0) {
                sigma = density_at(pos, cov, true);
            }
            if (sigma <= 0.0) {
                if (close > 0) {
                    close -= 1;
                }
                t += select(coarse, fine, close > 0);
                continue;
            }
            if (close == 0) {
                // Into cloud on a long step: back to where that step began, on in short ones.
                close = 12;
                t = max(t - coarse, t0) + fine * jitter;
                continue;
            }
            close = 12;
            // Thin cloud (a soft edge's fringe) in longer steps, up to fringe.x times: the
            // soft edges' wide fringes took most of the march's steps, each lit by seven toward
            // the sun.
            let dense = smoothstep(0.0, 0.5, sigma / max(p.slab.z, 1e-6));
            let dt = fine * mix(max(p.fringe.x, 1.0), 1.0, dense);
            let h = clamp((pos.y - base) / max(top - base, 1.0), 0.0, 1.0);
            // Ambient: the sky's own irradiance (the scene's environment), more of it toward the top,
            // the ground's below, and the game's ambient.
            // The sky's light enters a cloud as the sun's does and fades with depth the same way:
            // the optical depth toward the sun stands in for the way out toward the sky above
            // (both lead up and out of the cloud). Without it every point inside got the whole
            // sky, and a cloud's base and shaded side were as bright as its top.
            let od_sun = sun_depth(pos, cov);
            let sky_seen = 1.0 / (1.0 + 0.1125 * od_sun);
            // The game's ambient stands for the same light all around and fades in the same way:
            // taken whole at every depth, it lit a cloud's inside and base as its skin.
            var src = ((sky_up * sky_seen * h + sky_down * (1.0 - h)) * p.lin.z / 3.14159265
                + p.ambient.rgb * mix(0.5, 1.0, h) * sky_seen) * p.amb_tint.rgb;
            if (p.sun_dir.w > 0.0) {
                src += p.sun_color.rgb * sun_scatter(od_sun, ph, sigma);
            }
            let step_t = exp(-sigma * dt);
            let absorbed = trans * (1.0 - step_t);
            light += src * absorbed;
            depth_sum += t * absorbed;
            weight_sum += absorbed;
            trans *= step_t;
            if (trans < p.fringe.w) {
                break;
            }
            t += dt;
        }
        // Far clouds fade into the haze rather than ending at the range.
        let fade = 1.0 - smoothstep(p.slab.w * 0.5, p.slab.w, t0);
        light *= fade;
        trans = mix(1.0, trans, fade);
    }
    var dist = 1.0e9;
    if (weight_sum > 1e-4) {
        dist = depth_sum / weight_sum;
    }
    return Marched(vec4<f32>(light, trans), dist);
}

// `turns`: how many times this pixel has been marched (the frame's turn, or the frame for a pixel
// marched every frame), for its offsets.
fn march_pixel(px: vec2<u32>, turns: f32) {
    let gid = vec3<u32>(px, 0u);
    // A different place inside the pixel each time it is marched (an R2 sequence over its turns):
    // the history then holds the cloud's cover of the whole pixel, not of its centre, so an edge
    // comes out antialiased and the upsample has no steps to blow up. Marched at the centre every
    // time, a sharp edge followed the march grid in steps of a pixel of it.
    let sub = fract(vec2<f32>(0.5) + turns * vec2<f32>(0.7548777, 0.5698403));
    let r = ray_at(gid.xy, sub);
    let dir = r.dir;
    let cam = r.cam;
    let ray_len = r.ray_len;
    // The farthest scene depth under this block of full-resolution pixels: past it nothing shows.
    let full = vec2<i32>(textureDimensions(depth_tex));
    // (the block is the march target's divisor to the side, 2 or 4: tier.w)
    let div = i32(p.tier.w);
    let at = vec2<i32>(gid.xy) * div;
    var far_depth = 0.0;
    for (var k = 0; k < div * div; k = k + 1) {
        let q = min(at + vec2<i32>(k % div, k / div), full - vec2<i32>(1));
        far_depth = max(far_depth, textureLoad(depth_tex, q, 0));
    }
    let scene_t = scene_distance(far_depth, ray_len);

    // The offset advances by the golden ratio each time THIS pixel is marched (one frame in
    // sixteen), not each frame: stepped per frame, a pixel saw only a few offsets, each pixel
    // of a 4x4 block a different few, and the clouds' edges showed the blocks as steps.
    let jitter = fract(ign(vec2<f32>(gid.xy)) + turns * 0.61803399);
    let m = march_ray(cam, dir, scene_t, jitter, p.tier.y, 1.0);
    var dist = m.dist;
    var value = m.value;

    // Last frame's value where this pixel's cloud was then (or where the sky far away was).
    let reach = select(min(p.slab.w, 20000.0), dist, dist < 1.0e8);
    let world = cam + dir * reach;
    let prev_clip = p.prev_view_proj * vec4<f32>(cloud_then(world), 1.0);
    if (p.misc.y > 0.0 && prev_clip.w > 0.0) {
        let prev_ndc = prev_clip.xy / prev_clip.w;
        let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
        if (all(prev_uv >= vec2<f32>(0.0)) && all(prev_uv <= vec2<f32>(1.0))) {
            let history = history_at(prev_uv);
            value = mix(value, history, p.misc.y);
            // Missed this turn (a thin cloud, hit from some of the pixel's offsets only), with the
            // history's cloud still in the blend: its distance stays too. Without one the apply
            // pass leaves the pixel out wherever the scene lies behind.
            if (p.amb_tint.w > 0.5 && dist >= 1.0e8 && value.a < 0.999) {
                let at = min(vec2<i32>(prev_uv * p.misc.zw), vec2<i32>(p.misc.zw) - vec2<i32>(1));
                dist = textureLoad(history_depth, at, 0).r;
            }
        }
    }
    textureStore(out_color, vec2<i32>(gid.xy), value);
    textureStore(out_depth, vec2<i32>(gid.xy), vec4<f32>(dist, 0.0, 0.0, 0.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_march(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2<u32>(p.misc.zw);
    var px = id.xy;
    if (p.misc.y > 0.0) {
        px = id.xy * (block_mask() + 1u) + turn_offset(id.xy);
    }
    if (px.x >= size.x || px.y >= size.y) {
        return;
    }
    march_pixel(px, block_turns(px >> vec2<u32>(u32(p.tier.x))));
}
";

const APPLY_WGSL: &str = "
@group(0) @binding(1) var depth_tex: texture_depth_2d;
@group(0) @binding(2) var cloud_color: texture_2d<f32>;
@group(0) @binding(3) var cloud_depth: texture_2d<f32>;
@group(0) @binding(4) var lin_samp: sampler;
// The aerial-perspective volume: in-scatter, and the mean transmittance in alpha.
@group(0) @binding(5) var aerial_tex: texture_3d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let x = f32((vid & 1u) * 4u) - 1.0;
    let y = f32((vid >> 1u) * 4u) - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

struct ApplyOut {
    // Blended: rgb = in-scatter + dst * transmittance; dst alpha is kept.
    @location(0) color: vec4<f32>,
    // The motion of the cloud (or of the sky far behind it): the sky draws none, and without it
    // the temporal resolve drags the clouds behind a turning camera.
    @location(1) velocity: vec2<f32>,
};

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> ApplyOut {
    let dims = vec2<f32>(textureDimensions(depth_tex));
    let uv = frag.xy / dims;
    let depth = textureLoad(depth_tex, vec2<i32>(frag.xy), 0);
    let rv = view_ray(uv);
    let scene_t = scene_distance(depth, length(rv));
    let small = vec2<i32>(p.misc.zw);
    let q = min(vec2<i32>(uv * p.misc.zw), small - vec2<i32>(1));
    let cloud_t = textureLoad(cloud_depth, q, 0).r;
    // The scene stands in front of the cloud: leave it, and its motion, as they are.
    if (scene_t < cloud_t) {
        discard;
    }
    var out: ApplyOut;
    out.color = textureSampleLevel(cloud_color, lin_samp, uv, 0.0);
    let reach = select(min(p.slab.w, 20000.0), cloud_t, cloud_t < 1.0e8);
    let dir = normalize((p.inv_view * vec4<f32>(rv, 0.0)).xyz);
    // Point lights that reach the layer (a fire under a low base, a flash inside a cloud), here
    // at full rate rather than in the march: the march's pixels are each marched one frame in 16
    // and carried between, so a light switched on would come up in a sparkle over 16 frames. The
    // cloud is taken as a surface at its mean distance, covering 1 - transmittance of the pixel,
    // lit as a white diffuse surface (albedo 0.8) by the light's falloff as the scene's surfaces
    // are, half of it on average facing the light; from behind, the light reaches the eye only
    // through the cloud, as its transmittance lets it.
    let lights = i32(p.fringe.y);
    if (lights > 0 && cloud_t < 1.0e8) {
        // Where the light falls: the layer's base seen from below it (its top from above), not
        // the march's mean distance, which moves a little each time a pixel is marched again
        // (with a light's falloff, the lit clouds flickered: 12 % of them a frame).
        let cam = p.inv_view[3].xyz;
        var lit_t = cloud_t;
        if (cam.y < p.slab.x && dir.y > 1e-4) {
            lit_t = min((p.slab.x - cam.y) / dir.y, cloud_t);
        } else if (cam.y > p.slab.y && dir.y < -1e-4) {
            lit_t = min((p.slab.y - cam.y) / dir.y, cloud_t);
        }
        let at = cam + dir * lit_t;
        var lit = vec3<f32>(0.0);
        for (var i = 0; i < lights; i = i + 1) {
            let lp = p.lights[i * 2];
            let to = lp.xyz - at;
            let d = length(to);
            if (d < lp.w) {
                let a = 1.0 - d / lp.w;
                let facing = dot(to / max(d, 1e-3), -dir) * 0.5 + 0.5;
                lit += p.lights[i * 2 + 1].rgb * (a * a) * mix(out.color.a, 1.0, facing);
            }
        }
        out.color = vec4<f32>(out.color.rgb + lit * (1.0 - out.color.a) * 0.8 / 3.14159265 * 0.5, out.color.a);
    }
    // The air between the eye and the cloud, as scene_compose lays it over the scene (which has its
    // own already): the cloud's light through it, and its in-scatter over the share of the pixel
    // the cloud covers (alpha is what the cloud lets through).
    if (p.air.x > 0.5 && out.color.a < 1.0) {
        // The colour is filtered, the distance is one march pixel's: at a cloud's rim that one may
        // have missed, and the rim would stand out unhazed. The nearest of the four then.
        var air_t = cloud_t;
        if (air_t >= 1.0e8) {
            let corner = vec2<i32>(floor(uv * p.misc.zw - 0.5));
            for (var i = 0; i < 4; i = i + 1) {
                let at = clamp(corner + vec2<i32>(i & 1, i >> 1), vec2<i32>(0), small - vec2<i32>(1));
                air_t = min(air_t, textureLoad(cloud_depth, at, 0).r);
            }
        }
        if (air_t < 1.0e8) {
            // The volume's slices as scene_compose reads them; the ramp before the first one's centre too.
            let far = p.air.y < 0.0;
            let max_km = abs(p.air.y);
            let dist_km = air_t * 0.001;
            let reach_km = clamp(dist_km / max_km, 0.0, 1.0);
            let air = textureSampleLevel(aerial_tex, lin_samp, vec3<f32>(uv, select(reach_km, sqrt(reach_km), far)), 0.0);
            let half_slice = 0.5 / f32(textureDimensions(aerial_tex).z);
            let first_km = select(half_slice, half_slice * half_slice, far) * max_km;
            let near = clamp(dist_km / first_km, 0.0, 1.0);
            out.color = vec4<f32>(
                out.color.rgb * mix(1.0, air.a, near) + air.rgb * near * (1.0 - out.color.a),
                out.color.a,
            );
        }
    }
    let world = vec4<f32>(p.inv_view[3].xyz + dir * reach, 1.0);
    let now = p.view_proj * world;
    let then = p.prev_view_proj * vec4<f32>(cloud_then(world.xyz), 1.0);
    // As the material ABI's compute_motion_vector: NDC motion, halved.
    out.velocity = (now.xy / now.w - then.xy / then.w) * 0.5;
    return out;
}
";

struct Targets {
    size: (u32, u32),
    /// `color[i]`, `depth[i]`: frame i's (ping-pong).
    color: [gpu::TextureView; 2],
    depth: [gpu::TextureView; 2],
}

struct Gpu {
    params: gpu::FrameBuffer<CloudParams>,
    march: LazyComputePipeline,
    carry: LazyComputePipeline,
    march_layout: gpu::BindGroupLayout,
    apply: LazyRenderPipeline,
    apply_layout: gpu::BindGroupLayout,
    noise_view: gpu::TextureView,
    noise_sampler: gpu::Sampler,
    lin_sampler: gpu::Sampler,
    targets: Option<Targets>,
    /// The scene depth view the bind groups hold, and the bind groups: made again when it changes.
    bound_depth: Option<gpu::TextureView>,
    /// The sky irradiance view the march's bind groups hold.
    bound_sky: Option<gpu::TextureView>,
    /// The aerial volume's view the apply pass's bind groups hold.
    bound_aerial: Option<gpu::TextureView>,
    march_bgs: Option<[gpu::BindGroup; 2]>,
    apply_bgs: Option<[gpu::BindGroup; 2]>,
}

pub(super) struct VolumetricClouds {
    pub(super) settings: Settings,
    gpu: Option<Gpu>,
    /// Unjittered projection times view of the last frame marched.
    prev_view_proj: [[f32; 4]; 4],
    history_valid: bool,
    frame: u32,
    /// Last frame's time (the deck's clock), for its drift since (`cloud_then`).
    prev_time: f32,
    /// The clouds in the environment (reflections, probes, IBL).
    pub(super) env: env::EnvClouds,
    /// `set_cloud_aerial_perspective`.
    pub(super) aerial: bool,
    /// `set_volumetric_cloud_ambient_tint`, `set_volumetric_cloud_depth_history`.
    pub(super) ambient_tint: [f32; 3],
    pub(super) depth_history: bool,
}

impl VolumetricClouds {
    /// GPU bytes of the noise volume and the march's targets (`BLOOM_MEM_STATS`); 0 before the
    /// clouds first draw.
    pub(super) fn gpu_bytes(&self) -> u64 {
        use crate::app_services::memory_figures::texture_bytes;
        self.gpu.as_ref().map_or(0, |gpu| {
            let targets = gpu.targets.as_ref().map_or(0, |targets| {
                targets
                    .color
                    .iter()
                    .chain(&targets.depth)
                    .map(|view| texture_bytes(view.texture()))
                    .sum()
            });
            texture_bytes(gpu.noise_view.texture()) + targets
        })
    }

    /// Forget the clouds' history: the next frame marches every pixel afresh (a camera cut).
    pub(super) fn invalidate_history(&mut self) {
        self.history_valid = false;
        self.env.invalidate_history();
    }

    pub(super) fn new() -> Self {
        Self {
            settings: Settings::default(),
            gpu: None,
            prev_view_proj: [[0.0; 4]; 4],
            history_valid: false,
            frame: 0,
            prev_time: 0.0,
            env: env::EnvClouds::new(),
            aerial: false,
            ambient_tint: [1.0; 3],
            depth_history: false,
        }
    }

    /// Whether the sky's flat deck should step aside for these clouds this frame.
    pub(super) fn replaces_deck(&self) -> bool {
        self.settings.enabled && self.settings.density > 0.0 && platform_supported()
    }
}

/// Every platform with a GPU that computes: phones, the TV and the web at `Quality::Low`.
fn platform_supported() -> bool {
    cfg!(not(target_os = "watchos"))
}

/// The Bayer order's offset of turn `k` in a block of side 2^`bits` (the shader's `turn_offset`).
#[cfg(test)]
fn bayer_offset(k: u32, bits: u32) -> (u32, u32) {
    let r = k.reverse_bits() >> (32 - 2 * bits);
    let (mut a, mut y) = (0, 0);
    for i in 0..bits {
        a |= ((r >> (2 * i)) & 1) << i;
        y |= ((r >> (2 * i + 1)) & 1) << i;
    }
    (a ^ y, y)
}

// --- the noise volume ---------------------------------------------------------

fn hash3(x: i32, y: i32, z: i32, seed: u32) -> u32 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343)
        ^ (y as u32).wrapping_mul(0xd816_3841)
        ^ (z as u32).wrapping_mul(0xcb1a_b31f)
        ^ seed.wrapping_mul(0x9e37_79b9);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^ (h >> 15)
}

fn unit(h: u32) -> f32 {
    (h >> 8) as f32 / (1u32 << 24) as f32
}

/// Worley noise of a cell grid `cells` to the side, tiling: 1 at a feature point, 0 far from one.
fn worley(p: [f32; 3], cells: i32, seed: u32) -> f32 {
    let q = [
        p[0] * cells as f32,
        p[1] * cells as f32,
        p[2] * cells as f32,
    ];
    let c = [
        q[0].floor() as i32,
        q[1].floor() as i32,
        q[2].floor() as i32,
    ];
    // A smooth minimum of the distances (the exponential one, k = 6 per cell): the plain
    // minimum's value is creased along the cells' borders, which are flat, and a cloud thresholded
    // from it had flat faces, straight runs of outline and corners.
    let k = worley_k();
    let mut sum = 0.0f32;
    let mut best = f32::MAX;
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let n = [c[0] + dx, c[1] + dy, c[2] + dz];
                let w = |v: i32| v.rem_euclid(cells);
                let h = hash3(w(n[0]), w(n[1]), w(n[2]), seed);
                let f = [
                    n[0] as f32 + unit(h),
                    n[1] as f32 + unit(hash3(h as i32, 1, 0, seed)),
                    n[2] as f32 + unit(hash3(h as i32, 2, 0, seed)),
                ];
                let d = (f[0] - q[0]).powi(2) + (f[1] - q[1]).powi(2) + (f[2] - q[2]).powi(2);
                best = best.min(d);
                sum += (-k * d.sqrt()).exp();
            }
        }
    }
    let d = if k > 0.0 {
        -sum.max(1e-30).ln() / k
    } else {
        best.sqrt()
    };
    (1.0 - d).clamp(0.0, 1.0)
}

fn worley_k() -> f32 {
    6.0
}

/// Gradient (Perlin) noise with period `period` cells, in -1..1 roughly.
fn perlin(p: [f32; 3], period: i32, seed: u32) -> f32 {
    let q = [
        p[0] * period as f32,
        p[1] * period as f32,
        p[2] * period as f32,
    ];
    let c = [
        q[0].floor() as i32,
        q[1].floor() as i32,
        q[2].floor() as i32,
    ];
    let f = [q[0] - c[0] as f32, q[1] - c[1] as f32, q[2] - c[2] as f32];
    let fade = |t: f32| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let grad = |ix: i32, iy: i32, iz: i32, x: f32, y: f32, z: f32| {
        let w = |v: i32| v.rem_euclid(period);
        let h = hash3(w(ix), w(iy), w(iz), seed) % 12;
        let (a, b) = match h {
            0 => (x + y, 0.0),
            1 => (-x + y, 0.0),
            2 => (x - y, 0.0),
            3 => (-x - y, 0.0),
            4 => (x + z, 0.0),
            5 => (-x + z, 0.0),
            6 => (x - z, 0.0),
            7 => (-x - z, 0.0),
            8 => (y + z, 0.0),
            9 => (-y + z, 0.0),
            10 => (y - z, 0.0),
            _ => (-y - z, 0.0),
        };
        a + b
    };
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let (u, v, w) = (fade(f[0]), fade(f[1]), fade(f[2]));
    let mut x = [0.0f32; 8];
    for (k, slot) in x.iter_mut().enumerate() {
        let (i, j, l) = ((k & 1) as i32, ((k >> 1) & 1) as i32, ((k >> 2) & 1) as i32);
        *slot = grad(
            c[0] + i,
            c[1] + j,
            c[2] + l,
            f[0] - i as f32,
            f[1] - j as f32,
            f[2] - l as f32,
        );
    }
    let x00 = lerp(x[0], x[1], u);
    let x10 = lerp(x[2], x[3], u);
    let x01 = lerp(x[4], x[5], u);
    let x11 = lerp(x[6], x[7], u);
    lerp(lerp(x00, x10, v), lerp(x01, x11, v), w)
}

/// The noise volume, RGBA8, `size`³ texels, tiling on every axis: R Perlin-Worley (cloud shape),
/// G B A Worley fBm at rising frequencies (edges).
pub(super) fn noise_volume(size: u32) -> Vec<u8> {
    let n = size as usize;
    let mut out = vec![0u8; n * n * n * 4];
    let to8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let p = [
                    (x as f32 + 0.5) / n as f32,
                    (y as f32 + 0.5) / n as f32,
                    (z as f32 + 0.5) / n as f32,
                ];
                let mut pf = 0.0;
                let mut amp = 0.5;
                for (o, period) in [4, 8, 16].into_iter().enumerate() {
                    pf += amp * perlin(p, period, 11 + o as u32);
                    amp *= 0.5;
                }
                let pf = (pf * 0.5 + 0.5).clamp(0.0, 1.0);
                let wf = |cells: i32, seed: u32| {
                    worley(p, cells, seed) * 0.625
                        + worley(p, cells * 2, seed + 1) * 0.25
                        + worley(p, cells * 4, seed + 2) * 0.125
                };
                let shape_w = wf(4, 31);
                // Perlin-Worley: Perlin's billows cut by Worley's cells.
                let r =
                    ((pf - (1.0 - shape_w)) / shape_w.max(1e-3) * 0.5 + 0.5 * pf).clamp(0.0, 1.0);
                let i = ((z * n + y) * n + x) * 4;
                out[i] = to8(r);
                out[i + 1] = to8(wf(4, 41));
                out[i + 2] = to8(wf(8, 51));
                out[i + 3] = to8(wf(16, 61));
            }
        }
    }
    out
}

// --- GPU ------------------------------------------------------------------------

fn uniform_entry(visibility: gpu::ShaderStages) -> gpu::BindGroupLayoutEntry {
    gpu::BindGroupLayoutEntry {
        binding: 0,
        visibility,
        ty: gpu::BindingType::Buffer {
            ty: gpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn texture_entry(
    binding: u32,
    visibility: gpu::ShaderStages,
    sample_type: gpu::TextureSampleType,
    view_dimension: gpu::TextureViewDimension,
) -> gpu::BindGroupLayoutEntry {
    gpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: gpu::BindingType::Texture {
            sample_type,
            view_dimension,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32, visibility: gpu::ShaderStages) -> gpu::BindGroupLayoutEntry {
    gpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn storage_entry(binding: u32, format: gpu::TextureFormat) -> gpu::BindGroupLayoutEntry {
    gpu::BindGroupLayoutEntry {
        binding,
        visibility: gpu::ShaderStages::COMPUTE,
        ty: gpu::BindingType::StorageTexture {
            access: gpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: gpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

/// The shaders with the deck's field (`common/clouds.wgsl`) in front.
fn source(body: &str) -> String {
    format!(
        "{}\n{COMMON_WGSL}{body}",
        include_str!("../../shaders/common/clouds.wgsl")
    )
}

impl Gpu {
    fn new(device: &gpu::Device, queue: &gpu::Queue) -> Self {
        let noise = device.create_texture(&gpu::TextureDescriptor {
            label: Some("vclouds_noise"),
            size: gpu::Extent3d {
                width: NOISE_SIZE,
                height: NOISE_SIZE,
                depth_or_array_layers: NOISE_SIZE,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D3,
            format: gpu::TextureFormat::Rgba8Unorm,
            usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            gpu::TexelCopyTextureInfo {
                texture: &noise,
                mip_level: 0,
                origin: gpu::Origin3d::ZERO,
                aspect: gpu::TextureAspect::All,
            },
            &noise_volume(NOISE_SIZE),
            gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * NOISE_SIZE),
                rows_per_image: Some(NOISE_SIZE),
            },
            gpu::Extent3d {
                width: NOISE_SIZE,
                height: NOISE_SIZE,
                depth_or_array_layers: NOISE_SIZE,
            },
        );
        let noise_view = noise.create_view(&gpu::TextureViewDescriptor::default());
        let noise_sampler = device.create_sampler(&gpu::SamplerDescriptor {
            label: Some("vclouds_noise_sampler"),
            address_mode_u: gpu::AddressMode::Repeat,
            address_mode_v: gpu::AddressMode::Repeat,
            address_mode_w: gpu::AddressMode::Repeat,
            mag_filter: gpu::FilterMode::Linear,
            min_filter: gpu::FilterMode::Linear,
            ..Default::default()
        });
        let lin_sampler = device.create_sampler(&gpu::SamplerDescriptor {
            label: Some("vclouds_sampler"),
            address_mode_u: gpu::AddressMode::ClampToEdge,
            address_mode_v: gpu::AddressMode::ClampToEdge,
            address_mode_w: gpu::AddressMode::ClampToEdge,
            mag_filter: gpu::FilterMode::Linear,
            min_filter: gpu::FilterMode::Linear,
            ..Default::default()
        });
        let params = device.create_frame_buffer::<CloudParams>("vclouds_params");
        let module = |label: &str, body: &str| {
            device.create_shader_module(gpu::ShaderModuleDescriptor {
                label: Some(label),
                source: gpu::ShaderSource::Wgsl(source(body).into()),
            })
        };
        let compute = gpu::ShaderStages::COMPUTE;
        let float = gpu::TextureSampleType::Float { filterable: true };
        let d2 = gpu::TextureViewDimension::D2;

        let march_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("vclouds_march_layout"),
            entries: &[
                uniform_entry(compute),
                texture_entry(1, compute, float, gpu::TextureViewDimension::D3),
                sampler_entry(2, compute),
                texture_entry(3, compute, gpu::TextureSampleType::Depth, d2),
                texture_entry(4, compute, float, d2),
                sampler_entry(5, compute),
                storage_entry(6, COLOR_FORMAT),
                storage_entry(7, DEPTH_FORMAT),
                texture_entry(
                    8,
                    compute,
                    gpu::TextureSampleType::Float { filterable: false },
                    d2,
                ),
                texture_entry(9, compute, float, d2),
            ],
        });
        let march_module = module("vclouds_march_shader", MARCH_WGSL);
        let march_pl = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("vclouds_march_pl"),
            bind_group_layouts: &[Some(&march_layout)],
            ..Default::default()
        });
        let entry = |label: &str, entry: &str| {
            LazyComputePipeline::new(
                device,
                &gpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(&march_pl),
                    module: &march_module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                },
            )
        };
        let march = entry("vclouds_march_pipeline", "cs_march");
        let carry = entry("vclouds_carry_pipeline", "cs_carry");

        let fragment = gpu::ShaderStages::FRAGMENT;
        let apply_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("vclouds_apply_layout"),
            entries: &[
                uniform_entry(fragment),
                texture_entry(1, fragment, gpu::TextureSampleType::Depth, d2),
                texture_entry(2, fragment, float, d2),
                texture_entry(
                    3,
                    fragment,
                    gpu::TextureSampleType::Float { filterable: false },
                    d2,
                ),
                sampler_entry(4, fragment),
                texture_entry(5, fragment, float, gpu::TextureViewDimension::D3),
            ],
        });
        let apply_module = module("vclouds_apply_shader", APPLY_WGSL);
        let apply_pl = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("vclouds_apply_pl"),
            bind_group_layouts: &[Some(&apply_layout)],
            ..Default::default()
        });
        let apply = LazyRenderPipeline::new(
            device,
            &gpu::RenderPipelineDescriptor {
                label: Some("vclouds_apply_pipeline"),
                layout: Some(&apply_pl),
                vertex: gpu::VertexState {
                    module: &apply_module,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(gpu::FragmentState {
                    module: &apply_module,
                    entry_point: Some("fs_main"),
                    targets: &[
                        Some(gpu::ColorTargetState {
                            format: HDR_FORMAT,
                            // colour = in-scatter + colour * transmittance; the target's alpha (the
                            // scene's indirect-light share for the final composite) is kept.
                            blend: Some(gpu::BlendState {
                                color: gpu::BlendComponent {
                                    src_factor: gpu::BlendFactor::One,
                                    dst_factor: gpu::BlendFactor::SrcAlpha,
                                    operation: gpu::BlendOperation::Add,
                                },
                                alpha: gpu::BlendComponent {
                                    src_factor: gpu::BlendFactor::Zero,
                                    dst_factor: gpu::BlendFactor::One,
                                    operation: gpu::BlendOperation::Add,
                                },
                            }),
                            write_mask: gpu::ColorWrites::ALL,
                        }),
                        Some(gpu::ColorTargetState {
                            format: super::formats::VELOCITY_FORMAT,
                            blend: None,
                            write_mask: gpu::ColorWrites::ALL,
                        }),
                    ],
                    compilation_options: Default::default(),
                }),
                primitive: gpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: gpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );
        Self {
            params,
            march,
            carry,
            march_layout,
            apply,
            apply_layout,
            noise_view,
            noise_sampler,
            lin_sampler,
            targets: None,
            bound_depth: None,
            bound_sky: None,
            bound_aerial: None,
            march_bgs: None,
            apply_bgs: None,
        }
    }

    /// The march's targets at `size`, and bind groups around them and `depth`.
    fn prepare(
        &mut self,
        device: &gpu::Device,
        size: (u32, u32),
        depth: &gpu::TextureView,
        sky: &gpu::TextureView,
        aerial: &gpu::TextureView,
    ) {
        if self.targets.as_ref().map(|t| t.size) != Some(size) {
            let make = |label: &str, format: gpu::TextureFormat| {
                device
                    .create_texture(&gpu::TextureDescriptor {
                        label: Some(label),
                        size: gpu::Extent3d {
                            width: size.0,
                            height: size.1,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: gpu::TextureDimension::D2,
                        format,
                        usage: gpu::TextureUsages::STORAGE_BINDING
                            | gpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    })
                    .create_view(&gpu::TextureViewDescriptor::default())
            };
            self.targets = Some(Targets {
                size,
                color: [
                    make("vclouds_color_0", COLOR_FORMAT),
                    make("vclouds_color_1", COLOR_FORMAT),
                ],
                depth: [
                    make("vclouds_depth_0", DEPTH_FORMAT),
                    make("vclouds_depth_1", DEPTH_FORMAT),
                ],
            });
            self.march_bgs = None;
            self.apply_bgs = None;
        }
        if self.bound_depth.as_ref() != Some(depth) || self.bound_sky.as_ref() != Some(sky) {
            self.bound_depth = Some(depth.clone());
            self.bound_sky = Some(sky.clone());
            self.march_bgs = None;
            self.apply_bgs = None;
        }
        if self.bound_aerial.as_ref() != Some(aerial) {
            self.bound_aerial = Some(aerial.clone());
            self.apply_bgs = None;
        }
        let t = self.targets.as_ref().expect("made above");
        if self.march_bgs.is_none() {
            let bg = |write: usize| {
                device.create_bind_group(&gpu::BindGroupDescriptor {
                    label: Some("vclouds_march_bg"),
                    layout: &self.march_layout,
                    entries: &[
                        gpu::BindGroupEntry {
                            binding: 0,
                            resource: self.params.as_entire_binding(),
                        },
                        gpu::BindGroupEntry {
                            binding: 1,
                            resource: gpu::BindingResource::TextureView(&self.noise_view),
                        },
                        gpu::BindGroupEntry {
                            binding: 2,
                            resource: gpu::BindingResource::Sampler(&self.noise_sampler),
                        },
                        gpu::BindGroupEntry {
                            binding: 3,
                            resource: gpu::BindingResource::TextureView(depth),
                        },
                        gpu::BindGroupEntry {
                            binding: 4,
                            resource: gpu::BindingResource::TextureView(&t.color[1 - write]),
                        },
                        gpu::BindGroupEntry {
                            binding: 5,
                            resource: gpu::BindingResource::Sampler(&self.lin_sampler),
                        },
                        gpu::BindGroupEntry {
                            binding: 6,
                            resource: gpu::BindingResource::TextureView(&t.color[write]),
                        },
                        gpu::BindGroupEntry {
                            binding: 7,
                            resource: gpu::BindingResource::TextureView(&t.depth[write]),
                        },
                        gpu::BindGroupEntry {
                            binding: 8,
                            resource: gpu::BindingResource::TextureView(&t.depth[1 - write]),
                        },
                        gpu::BindGroupEntry {
                            binding: 9,
                            resource: gpu::BindingResource::TextureView(sky),
                        },
                    ],
                })
            };
            self.march_bgs = Some([bg(0), bg(1)]);
        }
        if self.apply_bgs.is_none() {
            let bg = |read: usize| {
                device.create_bind_group(&gpu::BindGroupDescriptor {
                    label: Some("vclouds_apply_bg"),
                    layout: &self.apply_layout,
                    entries: &[
                        gpu::BindGroupEntry {
                            binding: 0,
                            resource: self.params.as_entire_binding(),
                        },
                        gpu::BindGroupEntry {
                            binding: 1,
                            resource: gpu::BindingResource::TextureView(depth),
                        },
                        gpu::BindGroupEntry {
                            binding: 2,
                            resource: gpu::BindingResource::TextureView(&t.color[read]),
                        },
                        gpu::BindGroupEntry {
                            binding: 3,
                            resource: gpu::BindingResource::TextureView(&t.depth[read]),
                        },
                        gpu::BindGroupEntry {
                            binding: 4,
                            resource: gpu::BindingResource::Sampler(&self.lin_sampler),
                        },
                        gpu::BindGroupEntry {
                            binding: 5,
                            resource: gpu::BindingResource::TextureView(aerial),
                        },
                    ],
                })
            };
            self.apply_bgs = Some([bg(0), bg(1)]);
        }
    }
}

/// `size` metres, or `or` where it is 0 (follows the layer).
fn size_or(size: f32, or: f32) -> f32 {
    if size > 0.0 {
        size
    } else {
        or.max(1.0)
    }
}

/// Inverse of a rigid (rotation + translation) column-major matrix.
fn rigid_inverse(m: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let t = [m[3][0], m[3][1], m[3][2]];
    let mut out = [[0.0f32; 4]; 4];
    for c in 0..3 {
        for r in 0..3 {
            out[c][r] = m[r][c];
        }
    }
    for r in 0..3 {
        out[3][r] = -(m[r][0] * t[0] + m[r][1] * t[1] + m[r][2] * t[2]);
    }
    out[3][3] = 1.0;
    out
}

impl Renderer {
    /// Whether this platform has the volumetric clouds at all. For tests that need them.
    pub fn volumetric_clouds_supported() -> bool {
        platform_supported()
    }

    /// Switch the volumetric clouds on or off and shape the layer: from `base` to `top` metres
    /// (a negative `base` follows the cloud deck's height, `set_cloud_shadows`, with `top` then
    /// the layer's thickness), `coverage` the share of the sky covered (0 to 1; negative follows
    /// the weather, `set_weather`), `density` the extinction per metre inside a dense cloud
    /// (about 0.02 to 0.1). The cover seen from above is the deck's field, so the cloud shadows
    /// the ground takes (`cloud_shadow_at`) lie under these clouds; while they are on, the sky's
    /// flat deck is not drawn. Off by default. Ignored on mobile and web.
    pub fn set_volumetric_clouds(
        &mut self,
        enabled: bool,
        base: f32,
        top: f32,
        coverage: f32,
        density: f32,
    ) {
        let s = &mut self.volumetric_clouds.settings;
        let fin = |v: f32, or: f32| if v.is_finite() { v } else { or };
        s.enabled = enabled;
        s.base = fin(base, -1.0);
        s.top = fin(top, 900.0).max(1.0);
        s.coverage = fin(coverage, -1.0).min(1.0);
        s.density = fin(density, 0.0).clamp(0.0, 10.0);
        if !enabled {
            self.volumetric_clouds.history_valid = false;
        }
    }

    /// How the volumetric clouds are lit: multipliers of the scene's ambient light and of its sun
    /// (1 = as the ground gets them), and how far the march reaches in metres (2 to 80 km).
    pub fn set_volumetric_cloud_light(&mut self, ambient: f32, sun: f32, range: f32) {
        let clean = |v: f32, lo: f32, hi: f32, or: f32| {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                or
            }
        };
        let s = &mut self.volumetric_clouds.settings;
        s.ambient_strength = clean(ambient, 0.0, 100.0, 1.0);
        s.sun_strength = clean(sun, 0.0, 100.0, 1.0);
        s.range = clean(range, 2_000.0, 80_000.0, 30_000.0);
    }

    /// The deck's parameters as the sky shader gets them: x (the shadow strength, which the sky
    /// does not use) is -1 while the volumetric clouds replace the sky's flat deck.
    pub(super) fn sky_deck_params(&self) -> [f32; 4] {
        let mut deck = self.cloud_params;
        if self.volumetric_clouds.replaces_deck() {
            deck[0] = -1.0;
        }
        deck
    }

    /// The clouds' shape: `size` metres across one tile of the noise that builds each cloud's body
    /// (its heaps and towers; where the clouds are and how far apart is the deck's field,
    /// `set_cloud_shadows`' scale), `detail_size` metres across one of the detail noise that
    /// frays their edges and heaps their tops, `detail_strength` how deep it eats in (0 smooth,
    /// 1 ragged; 0.7 by default), and `softness` over how much of the shaped noise the density
    /// rises from a cloud's skin (0.06 a cutout's hard edge, 1.4 by default, 0.02 to 3). A size
    /// of 0 or less follows the layer's thickness: 4 and 0.25 times it.
    pub fn set_volumetric_cloud_shape(
        &mut self,
        size: f32,
        detail_size: f32,
        detail_strength: f32,
        softness: f32,
    ) {
        let s = &mut self.volumetric_clouds.settings;
        let metres = |v: f32| {
            if v.is_finite() && v > 0.0 {
                v.clamp(50.0, 200_000.0)
            } else {
                0.0
            }
        };
        s.shape_size = metres(size);
        s.detail_size = metres(detail_size);
        s.detail_strength = if detail_strength.is_finite() {
            detail_strength.clamp(0.0, 1.0)
        } else {
            0.7
        };
        s.edge_softness = if softness.is_finite() {
            softness.clamp(0.02, 3.0)
        } else {
            1.4
        };
    }

    /// How flat the clouds' undersides are: `flatness` 0 (as the noise carves them; the default)
    /// to 1 (a flat, shaded base at one height, the heaped tops unchanged), and `softness` the
    /// edge softness at the base (0.02 to 3; negative or not finite: the same as the shape's).
    pub fn set_volumetric_cloud_base(&mut self, flatness: f32, softness: f32) {
        let s = &mut self.volumetric_clouds.settings;
        s.base_flatness = if flatness.is_finite() {
            flatness.clamp(0.0, 1.0)
        } else {
            0.0
        };
        s.base_softness = if softness.is_finite() && softness > 0.0 {
            softness.clamp(0.02, 3.0)
        } else {
            -1.0
        };
    }

    /// How much work the clouds do a frame (`Quality`): 0 low (phones, the TV, the web by
    /// default), 1 high (the desktop's default). Anything else: the device's own.
    pub fn set_volumetric_cloud_quality(&mut self, quality: u32) {
        self.volumetric_clouds.settings.quality = match quality {
            0 => Quality::Low,
            1 => Quality::High,
            _ => Quality::for_device(),
        };
        self.volumetric_clouds.history_valid = false;
        self.volumetric_clouds.env.invalidate_history();
    }

    /// The slab's bottom and top this frame, metres.
    fn cloud_slab(&self) -> (f32, f32) {
        let s = &self.volumetric_clouds.settings;
        if s.base < 0.0 {
            let deck = self.cloud_params[1];
            (deck, deck + s.top)
        } else {
            (s.base, s.top.max(s.base + 1.0))
        }
    }

    /// March the clouds and blend them into the composed HDR image. Called right after the scene
    /// compose, before the lit fog.
    pub(super) fn record_volumetric_clouds(
        &mut self,
        encoder: &mut gpu::CommandEncoder,
        profiler: &mut crate::profiler::Profiler,
    ) {
        self.refresh_env_clouds();
        // The sky's light for the march: the clear sky's while the environment holds the clouds
        // (they would light themselves).
        let clear = self.cloud_sky_light_view();
        let s = self.volumetric_clouds.settings;
        let perspective = self.current_proj_matrix[2][3] < -0.5;
        if !self.volumetric_clouds.replaces_deck()
            || !perspective
            || self.pt_owns_frame()
            || self.dbg_skip("volumetric_clouds")
        {
            self.volumetric_clouds.history_valid = false;
            return;
        }
        profiler.begin("volumetric_clouds");
        if self.volumetric_clouds.gpu.is_none() {
            self.volumetric_clouds.gpu = Some(Gpu::new(&self.device, &self.queue));
        }
        let (rw, rh) = self.render_extent();
        let (divisor, block_bits, step_share, sun_steps) = s.quality.plan();
        let thin_steps = s.quality.thin_steps();
        let size = (rw.div_ceil(divisor).max(1), rh.div_ceil(divisor).max(1));
        let view = self.current_view_matrix;
        let proj = self.current_proj_matrix_unjittered;
        let inv_view = rigid_inverse(&view);
        let (base, top) = self.cloud_slab();
        let lu = &self.lighting_uniforms;
        let dir = [lu.light_dir[0], lu.light_dir[1], lu.light_dir[2]];
        let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        let inv_len = if len > 1e-6 { 1.0 / len } else { 0.0 };
        let sun_dir = [dir[0] * inv_len, dir[1] * inv_len, dir[2] * inv_len];
        let sun_k = (lu.light_dir[3] * s.sun_strength).max(0.0);
        let amb_k = lu.ambient[3] * s.ambient_strength;
        // The deck's cover threshold: the game's coverage, else the weather's, else the deck's own.
        let coverage = if s.coverage >= 0.0 {
            s.coverage
        } else {
            self.weather_params[0]
        };
        let thickness = (top - base).max(1.0);
        // The point lights whose reach overlaps the layer, the first MAX_CLOUD_LIGHTS of them.
        let mut lights = [[0.0f32; 4]; 2 * MAX_CLOUD_LIGHTS];
        let mut light_count = 0;
        for l in &lu.point_lights[..(lu.point_light_count[0] as usize).min(lu.point_lights.len())] {
            let (y, range, power) = (l.position[1], l.position[3], l.color[3]);
            if light_count < MAX_CLOUD_LIGHTS
                && range > 0.0
                && power > 0.0
                && y + range > base
                && y - range < top
            {
                lights[light_count * 2] = l.position;
                lights[light_count * 2 + 1] = [
                    l.color[0] * power,
                    l.color[1] * power,
                    l.color[2] * power,
                    0.0,
                ];
                light_count += 1;
            }
        }
        let air = super::sky_air::cloud_air(
            self.volumetric_clouds.aerial && self.procedural_sky_enabled,
            self.aerial_far,
        );
        let clouds = &mut self.volumetric_clouds;
        let prev_time = if clouds.history_valid {
            clouds.prev_time
        } else {
            lu.wind[3]
        };
        clouds.prev_time = lu.wind[3];
        let history_ok = clouds.history_valid
            && clouds
                .gpu
                .as_ref()
                .and_then(|g| g.targets.as_ref())
                .map(|t| t.size)
                == Some(size);
        clouds.frame = (clouds.frame + 1) % 1024;
        let write = (clouds.frame & 1) as usize;
        let params = CloudParams {
            inv_view,
            prev_view_proj: clouds.prev_view_proj,
            view_proj: super::util::mat4_multiply(proj, view),
            proj: [proj[0][0], proj[1][1], proj[2][0], proj[2][1]],
            slab: [base, top, s.density, s.range],
            // By default one noise tile across about four times the layer's thickness for the
            // shape, a sixteenth of that for the edges (set_volumetric_cloud_shape): at 0.6 of
            // the thickness (as it was) the billows were too coarse to fray an edge.
            shape: [
                coverage,
                1.0 / size_or(s.shape_size, thickness * 4.0),
                1.0 / size_or(s.detail_size, thickness * 0.25),
                s.detail_strength,
            ],
            deck: self.cloud_params,
            // z: last frame's time, for the deck's drift since then (cloud_then)
            wind: [lu.wind[0], lu.wind[1], prev_time, lu.wind[3]],
            sun_dir: [
                sun_dir[0],
                sun_dir[1],
                sun_dir[2],
                if sun_dir[1] > 0.0 && sun_k > 0.0 {
                    1.0
                } else {
                    0.0
                },
            ],
            sun_color: [
                lu.light_color[0] * sun_k,
                lu.light_color[1] * sun_k,
                lu.light_color[2] * sun_k,
                0.0,
            ],
            ambient: [
                lu.ambient[0] * amb_k,
                lu.ambient[1] * amb_k,
                lu.ambient[2] * amb_k,
                0.0,
            ],
            misc: [
                clouds.frame as f32,
                if history_ok { HISTORY_WEIGHT } else { 0.0 },
                size.0 as f32,
                size.1 as f32,
            ],
            lin: [
                self.current_proj_matrix[2][2],
                self.current_proj_matrix[3][2],
                // The environment's intensity (as the scene's diffuse light takes it) times the game's
                // ambient strength for the clouds.
                lu.camera_pos[3] * s.ambient_strength,
                s.edge_softness,
            ],
            tier: [block_bits as f32, step_share, sun_steps, divisor as f32],
            fringe: [thin_steps, light_count as f32, 0.4, 0.02],
            base: [
                s.base_flatness,
                if s.base_softness > 0.0 {
                    s.base_softness / s.edge_softness
                } else {
                    1.0
                },
                0.0,
                0.0,
            ],
            air,
            amb_tint: super::sky_air::ambient_tint(clouds.ambient_tint, clouds.depth_history),
            lights,
        };
        clouds.prev_view_proj = super::util::mat4_multiply(proj, view);
        clouds.history_valid = true;
        let gpu = clouds.gpu.as_mut().expect("created above");
        // The sky's irradiance as the scene's diffuse light reads it (the procedural sky's, or the
        // loaded environment's).
        let env_owned = (!self.lighting_bg_is_procedural)
            .then(|| self.env_diffuse_texture.as_ref())
            .flatten()
            .map(|t| t.create_view(&Default::default()));
        let sky = if let Some(clear) = clear.as_ref() {
            clear
        } else if self.lighting_bg_is_procedural {
            &self.procedural_env_diffuse_view
        } else {
            env_owned.as_ref().unwrap_or(&self.scene_env_default_view)
        };
        gpu.prepare(
            &self.device,
            size,
            &self.depth_view,
            sky,
            &self.aerial_perspective_view,
        );
        gpu.params.write(&self.queue, &params);

        let bg = &gpu.march_bgs.as_ref().expect("made in prepare")[write];
        if history_ok {
            crate::graph_step!(encoder, "vclouds_carry");
            {
                let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
                    label: Some("vclouds_carry"),
                    timestamp_writes: profiler.compute_pass_timestamp_writes("vclouds_carry"),
                });
                pass.set_bind_group(0, bg, &[]);
                pass.set_pipeline(&gpu.carry);
                pass.dispatch_workgroups(size.0.div_ceil(8), size.1.div_ceil(8), 1);
            }
            crate::graph_leave!(encoder, "vclouds_carry");
        }
        crate::graph_step!(encoder, "vclouds_march");
        {
            let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
                label: Some("vclouds_march"),
                timestamp_writes: profiler.compute_pass_timestamp_writes("vclouds_march"),
            });
            pass.set_bind_group(0, bg, &[]);
            pass.set_pipeline(&gpu.march);
            // With history one pixel in each block (4x4 or 8x8); without, all.
            let block = 1u32 << block_bits;
            let (w, h) = if history_ok {
                (size.0.div_ceil(block), size.1.div_ceil(block))
            } else {
                size
            };
            pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }
        crate::graph_leave!(encoder, "vclouds_march");
        crate::graph_step!(encoder, "vclouds_apply");
        {
            let mut pass = encoder.begin_render(&gpu::RenderTargets {
                label: Some("vclouds_apply"),
                color: &[
                    Some(gpu::ColorTarget::new(
                        &self.composed_rt_view,
                        gpu::LoadOp::Load,
                        gpu::StoreOp::Store,
                    )),
                    Some(gpu::ColorTarget::new(
                        &self.velocity_rt_view,
                        gpu::LoadOp::Load,
                        gpu::StoreOp::Store,
                    )),
                ],
                depth: None,
                timestamps: profiler.pass_timestamp_writes("vclouds_apply"),
            });
            pass.set_pipeline(&gpu.apply);
            pass.set_bind_group(
                0,
                &gpu.apply_bgs.as_ref().expect("made in prepare")[write],
                &[],
            );
            pass.draw(0..3, 0..1);
        }
        crate::graph_leave!(encoder, "vclouds_apply");
        self.record_env_clouds(encoder, profiler, write);
        profiler.end("volumetric_clouds");
    }
}

#[cfg(test)]
#[path = "volumetric_clouds_tests.rs"]
mod tests;
