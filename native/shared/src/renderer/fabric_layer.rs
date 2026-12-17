//! Tiling fabric layer, opt-in: a registered fabric's yarns tiled over a garment's second
//! texture coordinates (`extras.cloth` on the glTF material; TEXCOORD_1 in metres of cloth,
//! u across the warps, v along the warp). The garment's own maps keep what is unique to it,
//! the dye, the folds, the dirt and the wear; the fabric brings the yarns at a texel density
//! no unique map of a whole garment can hold.
//!
//! A fabric is three textures with full mip chains: a colour multiplier with mean 1 (stored
//! over a per-channel range, in an sRGB format) with the occlusion between the yarns in
//! alpha; roughness, height, fuzz coverage and the warp's share packed; and the normals.
//! Each level holds the mean normal of the yarns under a texel and their spread along u and v, built
//! here from the fabric's ordinary normal map (`normal_moment_mips`), so that a light on a
//! pixel's worth of yarns is the mean of what each takes, at every distance. The variant is the scene shader with a few
//! edits (`fabric_shader_source`) and shaders/common/fabric_layer.wgsl appended: no pass, and
//! nothing in the ordinary shader. Without a registered fabric nothing here is built.
//!
//! What the variant does with the garment's own material:
//! - base colour: multiplied by the fabric's multiplier;
//! - roughness: multiplied by the fabric's roughness over the fabric's mean;
//! - the metal-rough map's blue channel is wear, 0 to 1 (cloth is no metal: the variant
//!   shades it as a non-metal whatever the texel says). Wear takes the yarn relief, the
//!   roughness variation and the occlusion out, and lets the garment's colour stand alone,
//!   in the hollows first;
//! - its red channel stays the thin sheet's thickness, times the yarn's height;
//! - the scene shader's own weave (`set_fiber_material_profile` -2) never runs.
//!
//! Skinned cached models in this version. The reduced (mobile) shader reads colour and
//! packed, not the normal; so does the low-tier shader, which takes the colour and the fuzz
//! from them and leaves roughness, occlusion and wear, whose maps it does not read.

use super::*;
use crate::gpu;

/// A fabric as registered. Sizes are of the cloth, not of the garment.
#[derive(Clone, Debug, PartialEq)]
pub struct FabricDesc {
    /// The tile's edge in metres.
    pub tile_m: f32,
    /// Yarns in one tile, across u (the warps) and along v (the wefts).
    pub yarns: [u32; 2],
    /// Yarns in one repeat of the weave, the same way: 2 and 2 for a plain weave, 4 and 4
    /// for a 2/2 twill. The tile must hold a whole number of repeats.
    pub weave_repeat: [u32; 2],
    /// The colour multiplier's range per channel: the colour texture stores multiplier /
    /// range (`encode_colour` gives both).
    pub range: [f32; 3],
    /// The fuzz's sheen: its colour and roughness.
    pub sheen: [f32; 3],
    pub sheen_roughness: f32,
    /// (None: the default lobe at `sheen_roughness`, fabric_fuzz_fit.rs.)
    /// A fitted lobe for the fuzz in place of the default: a clamped cosine under a linear
    /// transform, as multiple scattering in a layer of fibres is fitted with. Per view angle,
    /// at n.v = 1, 6/7 .. 0: the transform's two terms and the lobe's reflectance.
    pub sheen_fit: Option<[[f32; 3]; 8]>,
}

/// The three maps, square, `size` texels a side, four bytes a texel.
pub struct FabricMaps<'a> {
    pub size: u32,
    /// rgb: multiplier / range, sRGB encoded. a: occlusion between the yarns.
    pub colour: &'a [u8],
    /// r: roughness. g: height, 0 the deepest hollow. b: how much of the texel is fuzz.
    /// Registration fills alpha from the normal map.
    pub packed: &'a [u8],
    /// Tangent space, +Y up, as glTF's.
    pub normal: &'a [u8],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FabricError {
    /// An empty name.
    Name,
    /// The tile's size is not a positive length.
    Tile,
    /// The weave's repeat does not close the tile: a cell moved by a repeat would cut yarns.
    Weave,
    /// A range that is not positive, or a sheen outside 0 to 1.
    Values,
    /// A map whose length is not size x size x 4, or a size that is no power of two.
    Maps,
    /// A fabric's file that is missing, is no image, or is not the size of the others.
    Files,
}

struct Fabric {
    tile_m: f32,
    yarns: [f32; 2],
    repeats: [f32; 2],
    range: [f32; 3],
    mean_roughness: f32,
    mean_occlusion: f32,
    sheen: [f32; 4],
    sheen_fit: [[f32; 3]; 8],
    /// The spread of the whole tile's normals along u and v.
    relief: [f32; 2],
    light: TileLight,
    seen: visible::VisibleYarns,
    views: [gpu::TextureView; 3],
}

/// A cached mesh's part in the layer: what its material asked for, and what it is drawn
/// with once that fabric is registered.
pub(super) struct MeshFabric {
    asked: crate::models::MaterialFabric,
    textures: [u32; 5],
    uv1: gpu::Buffer,
    bound: Option<(gpu::Buffer, gpu::BindGroup)>,
}

impl MeshFabric {
    /// The second coordinates' vertex buffer and the fabric's material group, when the
    /// fabric is registered.
    pub(super) fn drawn(&self) -> Option<(&gpu::Buffer, &gpu::BindGroup)> {
        self.bound.as_ref().map(|(_, group)| (&self.uv1, group))
    }

    /// One repeat of the weave along u and v, in metres, when the fabric is registered.
    pub(super) fn repeat(&self, fabrics: &FabricLayer) -> Option<[f32; 2]> {
        let fabric = fabrics.fabrics.get(&*self.asked.name)?;
        Some(fabric.repeats.map(|n| fabric.tile_m / n.max(1.0)))
    }
}

#[derive(Default)]
pub(super) struct FabricLayer {
    fabrics: HashMap<String, Fabric>,
    /// Material name endings whose cells are not moved (`set_fabric_material_shift`).
    unshifted: Vec<String>,
    layout: Option<gpu::BindGroupLayout>,
    thread_shade: Option<gpu::TextureView>,
    /// Every form a frame can ask for, made when it is first asked for (`Renderer::fabric_pipeline`).
    pipelines: Option<[std::sync::OnceLock<MeshPipelines>; FORMS]>,
    /// `set_fabric_level_by_size(false)`.
    one_level: bool,
    /// `fine` of the frame's cloth draws, by uniform slot (`Renderer::fabric_draw_fine`).
    fine: Vec<f32>,
    /// They were made since the last frame, and nothing has started compiling them.
    cold: bool,
    /// `set_fabric_facet_shading(false)`.
    facets_unshaded: bool,
    /// How far below the whole the light on the yarns is worked out (`set_fabric_detail`).
    detail_below: u8,
}

/// Cloth that a lamp reaches or not, the three ways of `Level2`, after a depth prepass or not.
const FORMS: usize = 12;

/// How a figure's cloth is lit when the level is 2: by the size of the weave in the picture.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Level2 {
    Whole,
    /// Between the two: both worked out, and mixed by `fine`.
    Between,
    /// The weave is too small for the difference to show: level 1.
    Given,
}

/// How much of level 2 a figure keeps whose weave's repeat is `pixels` wide in the picture: all
/// from three pixels up, none (so level 1) from 1.7 down.
fn fine_at(pixels: f32) -> f32 {
    let t = ((pixels - 1.7) / (3.0 - 1.7)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl FabricLayer {
    /// Once after the fabrics' shaders changed: whether to start compiling them in the background,
    /// so that neither the first garment nor the first lamp near one waits for it.
    fn take_cold(&mut self) -> bool {
        std::mem::take(&mut self.cold)
    }
}

#[repr(C, align(16))]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FabricUniforms {
    tile: [f32; 4],
    range: [f32; 4],
    sheen: [f32; 4],
    sheen_albedo: [f32; 8],
    relief: [f32; 4],
    sheen_a: [f32; 8],
    sheen_b: [f32; 8],
    sheen_far: [[f32; 4]; 8],
    sheen_far_turn: [[f32; 4]; 8],
    seen_base: [[f32; 4]; 8],
    seen_base_turn: [[f32; 4]; 8],
    seen_fuzz: [[f32; 4]; 8],
    seen_fuzz_turn: [[f32; 4]; 8],
    seen_sky: [f32; 8],
    threads: [f32; 4],
    level0_diffuse: [[f32; 4]; 8],
    level0_diffuse_turn: [[f32; 4]; 8],
    level0_fuzz: [[f32; 4]; 8],
    level0_fuzz_turn: [[f32; 4]; 8],
}

fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(v: f32) -> f32 {
    if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// A fabric's colour map from its albedo: the multiplier about the albedo's own mean, over
/// the range that holds its brightest texel, sRGB encoded, with `occlusion` (one byte a
/// texel) in alpha. `albedo` is sRGB, four bytes a texel. Returns the range and the map.
pub fn encode_colour(albedo: &[u8], occlusion: &[u8]) -> ([f32; 3], Vec<u8>) {
    let texels = albedo.len() / 4;
    let mut mean = [0.0f64; 3];
    for texel in albedo.chunks_exact(4) {
        for c in 0..3 {
            mean[c] += srgb_to_linear(texel[c] as f32 / 255.0) as f64;
        }
    }
    let mean = mean.map(|m| (m / texels.max(1) as f64).max(1e-6) as f32);
    let mut range = [1.0f32; 3];
    for texel in albedo.chunks_exact(4) {
        for c in 0..3 {
            range[c] = range[c].max(srgb_to_linear(texel[c] as f32 / 255.0) / mean[c]);
        }
    }
    let mut map = Vec::with_capacity(albedo.len());
    for (i, texel) in albedo.chunks_exact(4).enumerate() {
        for c in 0..3 {
            let multiplier = srgb_to_linear(texel[c] as f32 / 255.0) / mean[c];
            map.push((linear_to_srgb(multiplier / range[c]) * 255.0).round() as u8);
        }
        map.push(occlusion.get(i).copied().unwrap_or(255));
    }
    (range, map)
}

/// The colour map's mip chain, largest first: rgb averaged as light (the stored values are
/// sRGB), alpha as it is. A plain average of the bytes would darken every level a little
/// more, and far cloth would lose the dye its near cloth has.
pub fn colour_mips(size: u32, level0: &[u8]) -> Vec<Vec<u8>> {
    let mut levels = vec![level0.to_vec()];
    let mut linear: Vec<[f32; 4]> = level0
        .chunks_exact(4)
        .map(|t| {
            [
                srgb_to_linear(t[0] as f32 / 255.0),
                srgb_to_linear(t[1] as f32 / 255.0),
                srgb_to_linear(t[2] as f32 / 255.0),
                t[3] as f32 / 255.0,
            ]
        })
        .collect();
    let mut edge = size as usize;
    while edge > 1 {
        let half = edge / 2;
        let mut next = Vec::with_capacity(half * half);
        for y in 0..half {
            for x in 0..half {
                let mut sum = [0.0f32; 4];
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let t = linear[(2 * y + dy) * edge + 2 * x + dx];
                    for c in 0..4 {
                        sum[c] += t[c] * 0.25;
                    }
                }
                next.push(sum);
            }
        }
        levels.push(
            next.iter()
                .flat_map(|t| {
                    [
                        (linear_to_srgb(t[0]) * 255.0).round() as u8,
                        (linear_to_srgb(t[1]) * 255.0).round() as u8,
                        (linear_to_srgb(t[2]) * 255.0).round() as u8,
                        (t[3] * 255.0).round() as u8,
                    ]
                })
                .collect(),
        );
        linear = next;
        edge = half;
    }
    levels
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn unit(a: [f32; 3]) -> [f32; 3] {
    let length = dot3(a, a).sqrt().max(1e-12);
    a.map(|c| c / length)
}

/// A light's share on a yarn's side, dimmed where the side faces the light more than the cloth
/// does (the shader's `fabric_facet`).
pub(super) fn facet_share(cosine: f32, facing: f32, cloth: f32) -> f32 {
    if cosine <= 0.0 {
        return 0.0;
    }
    let g = (cloth / (cosine * facing).max(1e-6)).clamp(0.0, 1.0);
    cosine * (g + g * g - g * g * g)
}

/// A fabric's fuzz lobe as the shader works it out (`fabric_view_of`, `fabric_sheen_lobe`).
pub(super) struct SheenLobe<'a> {
    fit: &'a [[f32; 3]; 8],
}

impl<'a> SheenLobe<'a> {
    pub(super) fn new(fit: &'a [[f32; 3]; 8]) -> Self {
        Self { fit }
    }

    /// (n.v, the lobe's two terms, its reflectance)
    pub(super) fn view_of(&self, cosine: f32) -> [f32; 4] {
        let n_dot_v = cosine.max(1e-4);
        let x = (1.0 - n_dot_v).clamp(0.0, 1.0) * 7.0;
        let i = (x as usize).min(6);
        let term =
            |k: usize| self.fit[i][k] + (self.fit[i + 1][k] - self.fit[i][k]) * (x - i as f32);
        [n_dot_v, term(0), term(1), term(2)]
    }

    pub(super) fn at(&self, n: [f32; 3], view: [f32; 4], v: [f32; 3], l: [f32; 3]) -> f32 {
        let n_dot_l = dot3(n, l);
        if n_dot_l <= 0.0 {
            return 0.0;
        }
        let cosine = dot3(n, v);
        let toward = [0, 1, 2].map(|c| v[c] - n[c] * cosine);
        let x = if dot3(toward, toward) > 1e-8 {
            unit(toward)
        } else {
            unit([1.0 - n[0] * n[0], -n[1] * n[0], -n[2] * n[0]])
        };
        let y = [
            n[1] * x[2] - n[2] * x[1],
            n[2] * x[0] - n[0] * x[2],
            n[0] * x[1] - n[1] * x[0],
        ];
        let w = [
            view[1] * dot3(l, x) + view[2] * n_dot_l,
            view[1] * dot3(l, y),
            n_dot_l,
        ];
        let len2 = dot3(w, w);
        view[3] * w[2] * view[1] * view[1]
            / (std::f32::consts::PI * len2 * len2 * n_dot_l.max(1e-4))
    }
}

/// What the fuzz of a whole tile's yarns has over the fuzz of their mean normal: the sum over
/// five facets of the tile's normals (the mean and one deviation each way along u and v), each
/// with its share of the light, less the one lobe the shader takes below its highest level of
/// detail, both per unit of the light the tile takes. By the view's cosine to the cloth (rows,
/// at 1 - n.v = 0, 1/7 .. 1) and the light's (at 1/8, 3/8, 5/8, 7/8), averaged over their
/// directions round the normal: the first table is that average, the second how it turns with
/// the cosine of the angle between the view and the light round the normal (the fuzz throws
/// its light forward: a light behind the viewer gets less than the average, one ahead more).
/// The shader adds it to its one lobe by how much of the tile's
/// spread of normals a pixel holds, so that cloth at a distance keeps what its yarn sides
/// reflect. `mean` and `spread` are the last level of `normal_moment_mips`; `fit` is the
/// fabric's lobe by view angle. The arithmetic is the shader's (fabric_layer.wgsl: fabric_facet, fabric_n_dot_l,
/// fabric_sheen_lobe), with the dimming of facets on.
pub fn far_fuzz(mean: [f32; 2], spread: [f32; 2], fit: &[[f32; 3]; 8]) -> [[[f32; 4]; 8]; 2] {
    tile_light(mean, spread, fit).sheen_far
}

type LightTable = [[[f32; 4]; 8]; 2];

struct TileLight {
    sheen_far: LightTable,
    level0_diffuse: LightTable,
    level0_fuzz: LightTable,
}

// The plain light turns too when the mean normal tilts.
#[derive(Default)]
struct LightRatio {
    q0: f64,
    q1: f64,
    s0: f64,
    s1: f64,
    s2: f64,
}

impl LightRatio {
    fn add(&mut self, light: f32, plain: f32, turn: f64) {
        let (light, plain) = (light as f64, plain as f64);
        self.q0 += light;
        self.q1 += light * turn;
        self.s0 += plain;
        self.s1 += plain * turn;
        self.s2 += plain * turn * turn;
    }

    // Fit both parts together as in fabric_visible::fit_column.
    fn fit(self) -> (f64, f64) {
        let Self { q0, q1, s0, s1, s2 } = self;
        if s0 <= 1e-9 {
            return (1.0, 0.0);
        }
        let det = s0 * s2 - s1 * s1;
        if det <= 1e-6 * s0 * s0 {
            return ((q0 / s0).clamp(0.0, 4.0), 0.0);
        }
        let mut level = (q0 * s2 - q1 * s1) / det;
        let mut turned = (q1 * s0 - q0 * s1) / det;
        if turned.abs() > level {
            // Hold the dark side at zero and fit the other side again.
            let sign = turned.signum();
            let weight = s0 + 2.0 * sign * s1 + s2;
            level = ((q0 + sign * q1) / weight).max(0.0);
            turned = sign * level;
        }
        if level > 4.0 {
            return (4.0, ((q1 - 4.0 * s1) / s2).clamp(-4.0, 4.0));
        }
        (level, turned)
    }

    fn write(self, table: &mut LightTable, i: usize, j: usize) {
        let (level, turned) = self.fit();
        table[0][i][j] = level as f32;
        table[1][i][j] = turned as f32;
    }
}

// The same five facets give the extra fuzz at level 1 and the whole fuzz at level 0.
fn tile_light(mean: [f32; 2], spread: [f32; 2], fit: &[[f32; 3]; 8]) -> TileLight {
    use std::f32::consts::TAU;
    let sheen = SheenLobe::new(fit);
    let view_of = |cosine: f32| sheen.view_of(cosine);
    let lobe = |n, view, v, l| sheen.at(n, view, v, l);
    let facet = facet_share;
    let z = (1.0
        - mean[0] * mean[0]
        - mean[1] * mean[1]
        - spread[0] * spread[0]
        - spread[1] * spread[1])
        .max(0.0025)
        .sqrt();
    let m = [mean[0], mean[1], z];
    let length = dot3(m, m).sqrt();
    let step = [3f32.sqrt() * spread[0], 3f32.sqrt() * spread[1]];
    let facets = [
        (unit(m), 1.0 / 3.0),
        (unit([m[0] + step[0], m[1], m[2]]), 1.0 / 6.0),
        (unit([m[0] - step[0], m[1], m[2]]), 1.0 / 6.0),
        (unit([m[0], m[1] + step[1], m[2]]), 1.0 / 6.0),
        (unit([m[0], m[1] - step[1], m[2]]), 1.0 / 6.0),
    ];
    let around = 16;
    let direction = |cosine: f32, turn: usize| {
        let sine = (1.0 - cosine * cosine).max(0.0).sqrt();
        let angle = (turn as f32 + 0.5) / around as f32 * TAU;
        [sine * angle.cos(), sine * angle.sin(), cosine]
    };
    let unchanged = [[[1.0; 4]; 8], [[0.0; 4]; 8]];
    let mut out = TileLight {
        sheen_far: [[[0.0; 4]; 8]; 2],
        level0_diffuse: unchanged,
        level0_fuzz: unchanged,
    };
    for i in 0..8 {
        for j in 0..4 {
            let (view_cosine, light_cosine) =
                ((1.0 - i as f32 / 7.0).max(0.02), j as f32 / 4.0 + 0.125);
            let (mut summed, mut turned, mut one) = (0.0f64, 0.0f64, 0.0f64);
            let mut diffuse = LightRatio::default();
            let mut fuzz = LightRatio::default();
            for turn_v in 0..around {
                let v = direction(view_cosine, turn_v);
                let views = facets.map(|(n, _)| view_of(dot3(n, v)));
                // (the shader's one lobe: the mean normal, its tables read at the yarns' mean
                // cosine to the view)
                let mean_view = view_of(dot3(facets[0].0, v) * length);
                for turn_l in 0..around {
                    let l = direction(light_cosine, turn_l);
                    let spread_l = ((spread[0] * l[0]).powi(2) + (spread[1] * l[1]).powi(2)).sqrt();
                    let (cosine, by) = (dot3(m, l), 3f32.sqrt() * spread_l);
                    let whole = 2.0 / 3.0 * facet(cosine, z, l[2])
                        + (facet(cosine - by, z, l[2]) + facet(cosine + by, z, l[2])) / 6.0;
                    let sum: f32 = facets
                        .iter()
                        .zip(&views)
                        .map(|((n, weight), view)| {
                            weight * facet(dot3(*n, l), n[2], l[2]) * lobe(*n, *view, v, l)
                        })
                        .sum();
                    let between =
                        (turn_l as f64 - turn_v as f64) / around as f64 * std::f64::consts::TAU;
                    let turn = between.cos();
                    let plain = dot3(facets[0].0, l).max(0.0);
                    diffuse.add(whole, plain, turn);
                    fuzz.add(sum, mean_view[3] / std::f32::consts::PI * plain, turn);
                    if whole <= 1e-5 {
                        continue;
                    }
                    // (the shader multiplies by `whole`)
                    let over = (sum - lobe(facets[0].0, mean_view, v, l) * whole) as f64;
                    summed += over;
                    turned += over * turn;
                    one += whole as f64;
                }
            }
            if one > 1e-9 {
                out.sheen_far[0][i][j] = ((summed / one) as f32).clamp(-64.0, 64.0);
                // (the first harmonic's weight is twice its mean product)
                out.sheen_far[1][i][j] = ((2.0 * turned / one) as f32).clamp(-64.0, 64.0);
            }
            // A flat tile never needs the change from plain fuzz to the fitted lobe.
            if spread[0] * spread[0] + spread[1] * spread[1] > 1e-6 {
                diffuse.write(&mut out.level0_diffuse, i, j);
                fuzz.write(&mut out.level0_fuzz, i, j);
            }
        }
    }
    out
}

/// A warp curves across u, a weft across v. Their shares follow how much the normals
/// vary each way over a third of a yarn, across the tile's edges too.
fn packed_with_warp(maps: &FabricMaps<'_>, yarns: [u32; 2]) -> Vec<u8> {
    let size = maps.size as usize;
    let [rx, ry] = yarns.map(|n| (size as f32 / (6.0 * n as f32)).round().max(1.0) as usize);
    let count = ((2 * rx + 1) * (2 * ry + 1)) as f64;
    let mut packed = maps.packed.to_vec();
    // Keep column sums so even a wide window costs two rows per row of cloth.
    let mut columns = vec![[0.0; 4]; size];
    let add_row = |columns: &mut [[f64; 4]], row: usize, sign: f64| {
        let start = (row % size) * size * 4;
        for (sum, texel) in columns.iter_mut().zip(maps.normal[start..].chunks_exact(4)) {
            // The scale cancels in the ratio, as does the sign of y in rows running down.
            let (x, y) = (texel[0] as f64, texel[1] as f64);
            sum[0] += sign * x;
            sum[1] += sign * y;
            sum[2] += sign * x * x;
            sum[3] += sign * y * y;
        }
    };
    for row in size - ry..size + ry {
        add_row(&mut columns, row, 1.0);
    }
    for y in 0..size {
        add_row(&mut columns, y + ry, 1.0);
        let mut sum = [0.0; 4];
        for col in size - rx..size + rx {
            for c in 0..4 {
                sum[c] += columns[col % size][c];
            }
        }
        for x in 0..size {
            for c in 0..4 {
                sum[c] += columns[(x + rx) % size][c];
            }
            let [u, v, uu, vv] = sum.map(|s| s / count);
            let (vx, vy) = (uu - u * u, vv - v * v);
            // Below half a byte of spread there is little to tell the two apart.
            let warp = if vx + vy <= 0.25 { 0.5 } else { vx / (vx + vy) };
            packed[(y * size + x) * 4 + 3] = (warp * 255.0).round() as u8;
            for c in 0..4 {
                sum[c] -= columns[(x + size - rx) % size][c];
            }
        }
        add_row(&mut columns, y + size - ry, -1.0);
    }
    packed
}

/// The normal map's mip chain, largest first, as the variant reads it: xy the mean normal's
/// (the mean of the unit normals under the texel, so shorter than one where they disagree),
/// zw the standard deviation of their x and y about it. A light on a pixel's worth of yarns
/// is the mean of what each takes, which the mean normal alone does not give.
pub fn normal_moment_mips(size: u32, normal: &[u8]) -> Vec<Vec<u8>> {
    // per texel: the sums' means of x, y, x^2, y^2
    let mut moments: Vec<[f32; 4]> = normal
        .chunks_exact(4)
        .map(|t| {
            let n = [0, 1, 2].map(|c| t[c] as f32 / 127.5 - 1.0);
            let length = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-6);
            let (x, y) = (n[0] / length, n[1] / length);
            [x, y, x * x, y * y]
        })
        .collect();
    let encode = |moments: &[[f32; 4]]| -> Vec<u8> {
        moments
            .iter()
            .flat_map(|m| {
                let spread = |second: f32, mean: f32| (second - mean * mean).max(0.0).sqrt();
                [
                    ((m[0] * 0.5 + 0.5) * 255.0).round() as u8,
                    ((m[1] * 0.5 + 0.5) * 255.0).round() as u8,
                    (spread(m[2], m[0]) * 255.0).round().min(255.0) as u8,
                    (spread(m[3], m[1]) * 255.0).round().min(255.0) as u8,
                ]
            })
            .collect()
    };
    let mut levels = vec![encode(&moments)];
    let mut edge = size as usize;
    while edge > 1 {
        let half = edge / 2;
        let mut next = Vec::with_capacity(half * half);
        for y in 0..half {
            for x in 0..half {
                let mut sum = [0.0f32; 4];
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let m = moments[(2 * y + dy) * edge + 2 * x + dx];
                    for c in 0..4 {
                        sum[c] += m[c] * 0.25;
                    }
                }
                next.push(sum);
            }
        }
        levels.push(encode(&next));
        moments = next;
        edge = half;
    }
    levels
}

/// Whether a cached mesh takes the layer: a skinned, opaque, metal-rough primitive whose
/// material names a fabric and whose second coordinates came with it.
fn candidate(
    mesh: &crate::models::MeshData,
    skinned: bool,
) -> Option<&crate::models::MaterialFabric> {
    let coords = mesh.secondary_tex_coords.as_ref()?;
    (skinned
        && coords.len() == mesh.vertices.len()
        && !mesh.vertices.is_empty()
        && mesh.alpha_mode == MaterialAlphaMode::Opaque
        && !mesh.transmission.is_active()
        && !mesh.layered_pbr.is_active()
        && mesh.specular_glossiness_factor.is_none())
    .then_some(mesh.fabric.as_ref())
    .flatten()
}

fn layout(device: &gpu::Device) -> gpu::BindGroupLayout {
    let texture = |binding| gpu::BindGroupLayoutEntry {
        binding,
        visibility: gpu::ShaderStages::FRAGMENT,
        ty: gpu::BindingType::Texture {
            sample_type: gpu::TextureSampleType::Float { filterable: true },
            view_dimension: gpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    let sampler = |binding| gpu::BindGroupLayoutEntry {
        binding,
        visibility: gpu::ShaderStages::FRAGMENT,
        ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
        count: None,
    };
    let uniform = |binding, visibility| gpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: gpu::BindingType::Buffer {
            ty: gpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    // 0 to 10 as the scene's own material group, so the scene shader's bindings hold.
    device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
        label: Some("fabric_material_layout"),
        entries: &[
            texture(0),
            sampler(1),
            texture(2),
            sampler(3),
            texture(4),
            sampler(5),
            texture(6),
            sampler(7),
            uniform(8, gpu::ShaderStages::VERTEX_FRAGMENT),
            texture(9),
            sampler(10),
            texture(11),
            texture(12),
            texture(13),
            sampler(14),
            uniform(15, gpu::ShaderStages::FRAGMENT),
            texture(16),
        ],
    })
}

fn upload(
    device: &gpu::Device,
    queue: &gpu::Queue,
    label: &'static str,
    format: gpu::TextureFormat,
    [width, height]: [u32; 2],
    levels: &[&[u8]],
) -> gpu::TextureView {
    let texture = device.create_texture(&gpu::TextureDescriptor {
        label: Some(label),
        size: gpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: levels.len() as u32,
        sample_count: 1,
        dimension: gpu::TextureDimension::D2,
        format,
        usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let bytes_per_texel = format.block_copy_size(None).unwrap();
    for (level, data) in levels.iter().enumerate() {
        let width = (width >> level).max(1);
        let height = (height >> level).max(1);
        debug_assert_eq!(data.len(), (width * height * bytes_per_texel) as usize);
        queue.write_texture(
            gpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: level as u32,
                origin: gpu::Origin3d::ZERO,
                aspect: gpu::TextureAspect::All,
            },
            data,
            gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_texel * width),
                rows_per_image: Some(height),
            },
            gpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
    }
    texture.create_view(&gpu::TextureViewDescriptor::default())
}

/// The levels of a chain `build_rgba_mip_chain` built, largest first.
fn chain_levels(chain: &super::texture_store::RgbaMipChain) -> Vec<&[u8]> {
    (0..chain.mip_count as usize)
        .map(|level| {
            let edge = (chain.width >> level).max(1) as usize;
            let start = chain.offsets[level];
            &chain.data[start..start + edge * edge * 4]
        })
        .collect()
}

/// What `register_fabric` refuses, before anything is built; else the weave's repeats in a tile.
fn checked(name: &str, desc: &FabricDesc, maps: &FabricMaps<'_>) -> Result<[f32; 2], FabricError> {
    if name.is_empty() {
        return Err(FabricError::Name);
    }
    if !(desc.tile_m.is_finite() && desc.tile_m > 0.0) {
        return Err(FabricError::Tile);
    }
    if desc.weave_repeat.contains(&0)
        || desc.yarns.contains(&0)
        || desc.yarns[0] % desc.weave_repeat[0] != 0
        || desc.yarns[1] % desc.weave_repeat[1] != 0
    {
        return Err(FabricError::Weave);
    }
    if desc.range.iter().any(|r| !(r.is_finite() && *r > 0.0))
        || desc.sheen.iter().any(|s| !(0.0..=1.0).contains(s))
        || !(0.0..=1.0).contains(&desc.sheen_roughness)
    {
        return Err(FabricError::Values);
    }
    let texels = (maps.size as usize).pow(2) * 4;
    if !maps.size.is_power_of_two()
        || [maps.colour, maps.packed, maps.normal]
            .iter()
            .any(|map| map.len() != texels)
    {
        return Err(FabricError::Maps);
    }
    Ok([
        (desc.yarns[0] / desc.weave_repeat[0]) as f32,
        (desc.yarns[1] / desc.weave_repeat[1]) as f32,
    ])
}

impl Renderer {
    /// Register a fabric under the name glTF materials ask for it by
    /// (`extras.cloth.fabric`), or replace it. The tile's size is the fabric's: a material's
    /// own `tile_m` that differs is warned about and not used.
    pub fn register_fabric(
        &mut self,
        name: &str,
        desc: &FabricDesc,
        maps: &FabricMaps<'_>,
    ) -> Result<(), FabricError> {
        let repeats = checked(name, desc, maps)?;
        let texels = (maps.size as usize).pow(2) * 4;
        let colour = colour_mips(maps.size, maps.colour);
        let colour: Vec<&[u8]> = colour.iter().map(Vec::as_slice).collect();
        let packed = super::texture_store::build_rgba_mip_chain(
            maps.size,
            maps.size,
            &packed_with_warp(maps, desc.yarns),
            false,
            false,
            None,
        );
        let normal = normal_moment_mips(maps.size, maps.normal);
        let normal_levels: Vec<&[u8]> = normal.iter().map(Vec::as_slice).collect();
        // (the last level is the whole tile's)
        let whole = normal.last().expect("a level");
        let mean_occlusion = maps
            .colour
            .chunks_exact(4)
            .map(|t| t[3] as f64)
            .sum::<f64>()
            / (texels / 4) as f64
            / 255.0;
        let mean_roughness = maps
            .packed
            .chunks_exact(4)
            .map(|t| t[0] as f64)
            .sum::<f64>()
            / (texels / 4) as f64
            / 255.0;
        let views = [
            upload(
                &self.device,
                &self.queue,
                "fabric_colour",
                gpu::TextureFormat::Rgba8UnormSrgb,
                [maps.size; 2],
                &colour,
            ),
            upload(
                &self.device,
                &self.queue,
                "fabric_packed",
                gpu::TextureFormat::Rgba8Unorm,
                [maps.size; 2],
                &chain_levels(&packed),
            ),
            upload(
                &self.device,
                &self.queue,
                "fabric_normal",
                gpu::TextureFormat::Rgba8Unorm,
                [maps.size; 2],
                &normal_levels,
            ),
        ];
        // (a fabric that brings no lobe of its own has the default at its roughness)
        let sheen_fit = desc
            .sheen_fit
            .unwrap_or_else(|| fuzz_fit(desc.sheen_roughness));
        let brightness = |t: usize| {
            [0.2126, 0.7152, 0.0722]
                .iter()
                .enumerate()
                .map(|(c, part)| {
                    part * srgb_to_linear(maps.colour[t * 4 + c] as f32 / 255.0) * desc.range[c]
                })
                .sum::<f32>()
        };
        // (the garment's colour is not known here: cloth between wool and linen)
        let seen = visible::visible_yarns(
            maps.size as usize,
            brightness,
            maps.packed,
            maps.normal,
            0.2,
            0.2126 * desc.sheen[0] + 0.7152 * desc.sheen[1] + 0.0722 * desc.sheen[2],
            &sheen_fit,
        );
        let mean = [whole[0] as f32 / 127.5 - 1.0, whole[1] as f32 / 127.5 - 1.0];
        let relief = [whole[2] as f32 / 255.0, whole[3] as f32 / 255.0];
        self.fabric_layer.fabrics.insert(
            name.to_owned(),
            Fabric {
                tile_m: desc.tile_m,
                yarns: desc.yarns.map(|n| n as f32),
                repeats,
                range: desc.range,
                mean_roughness: (mean_roughness as f32).max(0.01),
                mean_occlusion: mean_occlusion as f32,
                sheen: [
                    desc.sheen[0],
                    desc.sheen[1],
                    desc.sheen[2],
                    desc.sheen_roughness,
                ],
                sheen_fit,
                relief,
                light: tile_light(mean, relief, &sheen_fit),
                seen,
                views,
            },
        );
        if self.fabric_layer.pipelines.is_none() {
            self.fabric_layer.layout = Some(layout(&self.device));
            self.fabric_layer.thread_shade = Some(thread_shade::table(&self.device, &self.queue));
            self.fabric_layer.pipelines = Some(Default::default());
            self.fabric_layer.cold = true;
        }
        self.rebind_fabrics();
        Ok(())
    }

    /// Whether cloth can be drawn without waiting for its shaders, which compile in the
    /// background; asked early, it starts that. True with no fabric registered, and on the web,
    /// where nothing compiles ahead of its first use.
    pub fn fabrics_ready(&mut self) -> bool {
        if cfg!(target_arch = "wasm32") || self.fabric_layer.pipelines.is_none() {
            return true;
        }
        let cold = self.fabrics_to_warm();
        if !cold.is_empty() {
            super::lazy_pipeline::prewarm(&mut self.prewarming, cold);
        }
        self.fabrics_drawn_with().iter().all(|p| p.is_built())
    }

    /// Whether materials whose name ends with `suffix` have their tile-sized cells moved by
    /// a hashed whole number of weave repeats (the default), which breaks the tile's repeat
    /// up. Off for cloth whose pattern must run on across cells: bands, stripes, checks.
    pub fn set_fabric_material_shift(&mut self, suffix: &str, shifted: bool) -> bool {
        if suffix.is_empty() {
            return false;
        }
        let listed = self.fabric_layer.unshifted.iter().position(|s| s == suffix);
        match (shifted, listed) {
            (true, Some(at)) => {
                self.fabric_layer.unshifted.remove(at);
            }
            (false, None) => self.fabric_layer.unshifted.push(suffix.to_owned()),
            _ => return true,
        }
        self.rebind_fabrics();
        true
    }

    /// Whether a yarn facet that faces a light more than the cloth itself does is dimmed, as
    /// yarns standing in their neighbours' shade are (on by default). It stands in for the
    /// yarns' shadows on each other at a low sun; off for comparison, and when a term that
    /// computes those shadows from the height map takes its place.
    pub fn set_fabric_facet_shading(&mut self, on: bool) {
        if self.fabric_layer.facets_unshaded == on {
            self.fabric_layer.facets_unshaded = !on;
            if self.fabric_layer.pipelines.is_some() {
                self.fabric_layer.pipelines = Some(Default::default());
                self.fabric_layer.cold = true;
            }
        }
    }

    /// Whether level 2 goes over to level 1 on figures whose weave is small in the picture: from
    /// three pixels to a repeat of the weave down to 1.7, without a step (on by default). Off, every
    /// figure is lit at level 2 whatever its distance, for comparison.
    pub fn set_fabric_level_by_size(&mut self, on: bool) {
        if self.fabric_layer.one_level == on {
            self.fabric_layer.one_level = !on;
            self.fabric_layer.cold = self.fabric_layer.pipelines.is_some();
        }
    }

    /// How much of the light on the yarns is worked out, for every fabric: 2 (the default)
    /// sums the sun's light, specular and fuzz over the yarns' normals, on figures near enough for
    /// it to show (`set_fabric_level_by_size`); 1 sums the sun's light
    /// alone and takes the fuzz of the mean normal. At 0 the full shader uses the tile's
    /// tables for the sun where a pixel covers several yarns.
    /// Where a point or spot light reaches the cloth, the two strongest lights at the pixel take
    /// the sun's place in this, and the rest are corrected by what it changed on those. The reduced shadings (mobile and low
    /// tier) read no normals: above level 0 they take the whole tile's figures for every pixel.
    pub fn set_fabric_detail(&mut self, level: u32) {
        let below = 2 - level.min(2) as u8;
        if self.fabric_layer.detail_below != below {
            self.fabric_layer.detail_below = below;
            if self.fabric_layer.pipelines.is_some() {
                self.fabric_layer.pipelines = Some(Default::default());
                self.fabric_layer.cold = true;
            }
        }
    }

    /// A newly cached mesh's part in the layer.
    pub(super) fn mesh_fabric(
        &self,
        mesh: &crate::models::MeshData,
        skinned: bool,
        textures: [u32; 5],
        material_uniform: &gpu::Buffer,
    ) -> Option<MeshFabric> {
        use crate::gpu::util::DeviceExt;
        let asked = candidate(mesh, skinned)?.clone();
        let uv1 = self
            .device
            .create_buffer_init(&gpu::util::BufferInitDescriptor {
                label: Some("fabric_uv1_vb"),
                contents: bytemuck::cast_slice(mesh.secondary_tex_coords.as_deref()?),
                usage: gpu::BufferUsages::VERTEX,
            });
        let mut fabric = MeshFabric {
            asked,
            textures,
            uv1,
            bound: None,
        };
        fabric.bound = self.bind_fabric(&fabric, mesh.material_name.as_deref(), material_uniform);
        Some(fabric)
    }

    /// Match every cached mesh against the registered fabrics again.
    fn rebind_fabrics(&mut self) {
        let mut cache = std::mem::take(&mut self.model_gpu_cache);
        for mesh in cache.values_mut().flatten().flatten() {
            if let Some(mut fabric) = mesh.fabric.take() {
                fabric.bound = self.bind_fabric(
                    &fabric,
                    mesh.profile_name.as_deref(),
                    &mesh._material_uniform,
                );
                mesh.fabric = Some(fabric);
            }
        }
        self.model_gpu_cache = cache;
    }

    fn bind_fabric(
        &self,
        mesh: &MeshFabric,
        material_name: Option<&str>,
        material_uniform: &gpu::Buffer,
    ) -> Option<(gpu::Buffer, gpu::BindGroup)> {
        use crate::gpu::util::DeviceExt;
        let fabric = self.fabric_layer.fabrics.get(&*mesh.asked.name)?;
        if (mesh.asked.tile_m - fabric.tile_m).abs() > 1e-4 * fabric.tile_m {
            log::warn!(
                "bloom fabric: a material asks for {:?} at a tile of {} m; the fabric is \
                 registered at {} m, which is used",
                mesh.asked.name,
                mesh.asked.tile_m,
                fabric.tile_m
            );
        }
        let shifted = !material_name.is_some_and(|name| {
            self.fabric_layer
                .unshifted
                .iter()
                .any(|suffix| name.ends_with(suffix.as_str()))
        });
        let uniform = self
            .device
            .create_buffer_init(&gpu::util::BufferInitDescriptor {
                label: Some("fabric_uniforms"),
                contents: bytemuck::bytes_of(&FabricUniforms {
                    tile: [
                        1.0 / fabric.tile_m,
                        fabric.repeats[0],
                        fabric.repeats[1],
                        shifted as u8 as f32,
                    ],
                    range: [
                        fabric.range[0],
                        fabric.range[1],
                        fabric.range[2],
                        fabric.mean_roughness,
                    ],
                    sheen: fabric.sheen,
                    sheen_albedo: fabric.sheen_fit.map(|at| at[2]),
                    relief: [
                        fabric.relief[0],
                        fabric.relief[1],
                        fabric.mean_occlusion,
                        0.0,
                    ],
                    sheen_a: fabric.sheen_fit.map(|at| at[0]),
                    sheen_b: fabric.sheen_fit.map(|at| at[1]),
                    sheen_far: fabric.light.sheen_far[0],
                    sheen_far_turn: fabric.light.sheen_far[1],
                    seen_base: fabric.seen.base[0],
                    seen_base_turn: fabric.seen.base[1],
                    seen_fuzz: fabric.seen.fuzz[0],
                    seen_fuzz_turn: fabric.seen.fuzz[1],
                    seen_sky: fabric.seen.sky,
                    threads: [
                        mesh.asked.thread_width,
                        mesh.asked.thread_shade,
                        fabric.yarns[0],
                        fabric.yarns[1],
                    ],
                    level0_diffuse: fabric.light.level0_diffuse[0],
                    level0_diffuse_turn: fabric.light.level0_diffuse[1],
                    level0_fuzz: fabric.light.level0_fuzz[0],
                    level0_fuzz_turn: fabric.light.level0_fuzz[1],
                }),
                usage: gpu::BufferUsages::UNIFORM,
            });
        // (the garment's own five maps as the scene's material group binds them)
        let own = |slot: usize| -> Option<gpu::TextureView> {
            let idx = mesh.textures[slot] as usize;
            (idx != 0 && idx < self.textures.len())
                .then(|| self.textures[idx].create_view(&gpu::TextureViewDescriptor::default()))
        };
        let white = self.textures[0].create_view(&gpu::TextureViewDescriptor::default());
        let own = [own(0), own(1), own(2), own(3), own(4)];
        let view = |slot: usize| -> &gpu::TextureView {
            own[slot].as_ref().unwrap_or(if slot == 1 {
                &self.default_normal_view
            } else {
                &white
            })
        };
        fn texture(binding: u32, view: &gpu::TextureView) -> gpu::BindGroupEntry<'_> {
            gpu::BindGroupEntry {
                binding,
                resource: gpu::BindingResource::TextureView(view),
            }
        }
        let sampler = |binding| gpu::BindGroupEntry {
            binding,
            resource: gpu::BindingResource::Sampler(&self.sampler),
        };
        let group = self.device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("fabric_material_bg"),
            layout: self.fabric_layer.layout.as_ref()?,
            entries: &[
                texture(0, view(0)),
                sampler(1),
                texture(2, view(1)),
                sampler(3),
                texture(4, view(2)),
                sampler(5),
                texture(6, view(3)),
                sampler(7),
                gpu::BindGroupEntry {
                    binding: 8,
                    resource: material_uniform.as_entire_binding(),
                },
                texture(9, view(4)),
                sampler(10),
                texture(11, &fabric.views[0]),
                texture(12, &fabric.views[1]),
                texture(13, &fabric.views[2]),
                sampler(14),
                gpu::BindGroupEntry {
                    binding: 15,
                    resource: uniform.as_entire_binding(),
                },
                texture(16, self.fabric_layer.thread_shade.as_ref()?),
            ],
        });
        Some((uniform, group))
    }

    /// What to draw cloth with: `lamps` (whether one reaches it, `lamp_reaches`) and `fine`
    /// (`fabric_draw_fine`) choose the shader.
    pub(super) fn fabric_pipeline(
        &self,
        lamps: bool,
        fine: f32,
        prepassed: bool,
    ) -> &MeshPipelines {
        let way = match fine {
            f if f >= 1.0 => Level2::Whole,
            f if f > 0.0 => Level2::Between,
            _ => Level2::Given,
        };
        let at = way as usize * 4 + lamps as usize * 2 + prepassed as usize;
        self.fabric_layer
            .pipelines
            .as_ref()
            .expect("registered fabric")[at]
            .get_or_init(|| self.create_fabric_pipelines(lamps, way, prepassed))
    }

    /// Whether the level is chosen by the weave's size: level 2, on a shading that has it.
    fn fabric_level_by_size(&self) -> bool {
        static FULL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        self.fabric_layer.detail_below == 0
            && !self.fabric_layer.one_level
            && *FULL.get_or_init(|| {
                !super::low_tier::low_tier() && !mobile_shading::mobile_shading_enabled()
            })
    }

    /// How much of level 2 the cloth of a skinned draw keeps, 1 where the size does not choose.
    /// `lo`, `hi`: the posed figure's box; its nearest point counts. Kept for the pass that draws
    /// it, and returned for the draw's uniform (`misc.z`).
    pub(super) fn fabric_draw_fine(
        &mut self,
        slot: usize,
        cloth: Option<[f32; 2]>,
        bounds: Option<([f32; 3], [f32; 3])>,
    ) -> f32 {
        let fine = match (cloth, bounds) {
            (Some(repeat), Some((lo, hi))) if self.fabric_level_by_size() => {
                let eye = self.lighting_uniforms.camera_pos;
                let apart = (0..3)
                    .map(|a| (lo[a] - eye[a]).max(eye[a] - hi[a]).max(0.0).powi(2))
                    .sum::<f32>()
                    .sqrt();
                // (the picture as it is shown: upscaling brings back detail finer than the pixels
                // that are drawn)
                let focal =
                    0.5 * self.current_proj_matrix[1][1].abs() * self.pipeline_size().1 as f32;
                fine_at((repeat[0] * repeat[1]).sqrt() * focal / apart.max(1e-3))
            }
            _ => 1.0,
        };
        let kept = &mut self.fabric_layer.fine;
        if kept.len() <= slot {
            kept.resize(slot + 1, 1.0);
        }
        kept[slot] = fine;
        fine
    }

    pub(super) fn fabric_fine(&self, slot: usize) -> f32 {
        self.fabric_layer.fine.get(slot).copied().unwrap_or(1.0)
    }

    /// What a frame can draw cloth with, for the background compile.
    fn fabrics_drawn_with(&self) -> Vec<super::lazy_pipeline::WarmHandle> {
        let prepassed = super::scene_pass::depth_prepass_draws_default();
        // (cloth is skinned: the full vertex layout alone)
        let full = super::vertex_formats::VertexLayout::Full96;
        let ways: &[f32] = if self.fabric_level_by_size() {
            &[1.0, 0.5, 0.0]
        } else {
            &[1.0]
        };
        ways.iter()
            .flat_map(|fine| [false, true].map(|lamps| (lamps, *fine)))
            .map(|(lamps, fine)| {
                self.fabric_pipeline(lamps, fine, prepassed)
                    .get(full)
                    .warm_handle()
            })
            .collect()
    }

    /// Once after the fabrics' shaders changed: what to compile in the background.
    pub(super) fn fabrics_to_warm(&mut self) -> Vec<super::lazy_pipeline::WarmHandle> {
        if self.fabric_layer.take_cold() {
            self.fabrics_drawn_with()
        } else {
            Vec::new()
        }
    }

    fn create_fabric_pipelines(&self, lamps: bool, way: Level2, prepassed: bool) -> MeshPipelines {
        let base = specialized_scene_shader_source_from(
            mobile_shading::scene_shader(SCENE_SHADER),
            self.froxel.is_some(),
            self.shadow_map.virtual_map.requested(),
        );
        // (cloth is a character's: with tiles reserved, its shader has their lookup)
        let base: std::borrow::Cow<'static, str> = if crate::character_shadows::decided() > 0 {
            crate::character_shadows::scene_shader(&base).into()
        } else {
            base
        };
        let level = 2 - self.fabric_layer.detail_below - (way == Level2::Given) as u8;
        let source = fabric_shader_source(&base, lamps, level);
        let source = if self.fabric_layer.facets_unshaded {
            replace_once(
                &source,
                "const FABRIC_FACET_SHADE: bool = true;",
                "const FABRIC_FACET_SHADE: bool = false;",
            )
        } else {
            source
        };
        let source = match way {
            Level2::Between => blended(&source),
            _ => source,
        };
        let layout = self
            .device
            .create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                label: Some("fabric_material_layout"),
                bind_group_layouts: &[
                    Some(&self.uniform_3d_layout),
                    Some(&self.lighting_layout),
                    self.fabric_layer.layout.as_ref(),
                    Some(&self.joint_layout),
                ],
                immediate_size: 0,
            });
        let code = if prepassed {
            layered_pbr_scene::strip_prepassed_discard(&source)
        } else {
            source.clone()
        };
        let shader = self
            .device
            .create_shader_module(gpu::ShaderModuleDescriptor {
                label: Some("fabric_material_shader"),
                source: gpu::ShaderSource::Wgsl(code.into()),
            });
        layered_pbr_scene::opaque_material_pipeline(
            &self.device,
            &layout,
            &shader,
            &shader,
            Some(gpu::VertexBufferLayout {
                array_stride: 8,
                step_mode: gpu::VertexStepMode::Vertex,
                attributes: &gpu::vertex_attr_array![7 => Float32x2],
            }),
            prepassed,
            // (cloth is seen from both sides: a sleeve's inside, a hem turned up)
            None,
            false,
            "fabric_material",
        )
    }
}

/// A level 2 `source` that mixes level 1 in, by the draw's `misc.z`: it comes to the fragment as
/// `sheet`, which is a plant's and no skinned draw sets.
fn blended(source: &str) -> String {
    let source = replace_once(
        source,
        "const FABRIC_BLEND: bool = false;",
        "const FABRIC_BLEND: bool = true;",
    );
    let source = source.replace("in.sheet", "0.0");
    let source = replace_once(
        &source,
        "        o.tangent = vec4<f32>(safe_scene_tangent(tan4.xyz), in.tangent.w);\n",
        "        o.tangent = vec4<f32>(safe_scene_tangent(tan4.xyz), in.tangent.w);\n        o.sheet = u.misc.z;\n",
    );
    replace_once(
        &source,
        "    fabric_begin(in.fabric_uv,",
        "    fabric_fine = in.sheet;\n    fabric_begin(in.fabric_uv,",
    )
}

/// Whether a point or spot light reaches into the box. (A box without bounds: yes.)
pub(super) fn lamp_reaches(lights: &super::LightingUniforms, lo: [f32; 3], hi: [f32; 3]) -> bool {
    let near = |position: &[f32; 4], color: &[f32; 4]| {
        let apart: f32 = (0..3)
            .map(|a| {
                (lo[a] - position[a])
                    .max(position[a] - hi[a])
                    .max(0.0)
                    .powi(2)
            })
            .sum();
        color[3] > 0.0 && apart < position[3] * position[3]
    };
    let points = lights.point_light_count[0] as usize;
    let spots = lights.spot_light_count[0] as usize;
    if points + spots == 0 {
        return false;
    }
    lo[0] > hi[0]
        || lights
            .point_lights
            .iter()
            .take(points)
            .any(|l| near(&l.position, &l.color))
        || lights
            .spot_lights
            .iter()
            .take(spots)
            .any(|l| near(&l.position, &l.color))
}

fn replace_once(source: &str, from: &str, to: &str) -> String {
    let count = source.matches(from).count();
    assert_eq!(
        count, 1,
        "fabric layer: shader anchor {from:?} found {count} times"
    );
    source.replacen(from, to, 1)
}

/// The cost test's switch: lamps told apart by a flag inside the one light function, the form
/// the lamps' copy replaced, so that the two can alternate in one run.
#[cfg(test)]
pub(super) static LAMPS_BY_FLAG: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// The cost test's proof that its clock sees the layer's work: how often a pixel reads the
/// fabric and works out its yarns, shifted a little each time so that no read can be shared.
#[cfg(test)]
pub(super) static READ_TIMES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);

/// `source` with a second copy of its light function for the lamps, `shade_pbr_f0_lamp`: the
/// surface lit by its mean normal, the fuzz a cosine lobe (`fabric_plain_fuzz`). Made before
/// the sun's copy takes the yarn sums, and marked so that their anchors stay single.
fn with_lamp_copy(source: &str) -> String {
    let start = source
        .find("fn shade_pbr_f0(")
        .expect("fabric layer: the light function");
    let end = start
        + source[start..]
            .find("\n}\n")
            .expect("fabric layer: the light function's end")
        + 3;
    let lamp = replace_once(
        &source[start..end],
        "fn shade_pbr_f0(",
        "fn shade_pbr_f0_lamp(",
    );
    let lamp = replace_once(
        &lamp,
        "    let n_dot_l = max(dot(n, l_dir), 0.0);\n    var transmission",
        "    fabric_consider(l_dir, light_color * intensity);\n    let n_dot_l = fabric_lamp_n_dot_l(n, l_dir); // (a lamp: not summed)\n    var transmission",
    );
    let lamp = replace_once(
        &lamp,
        "    } else if (strand_strength < 0.0) {\n        specular += -strand_strength * sqrt(diffuse_color) * pow(1.0-n_dot_v, 2.0) * 0.32;\n    }",
        "    }\n    specular += fabric_plain_fuzz;",
    );
    // (nor what the sun's reflection has besides: each read in the lamps' loop costs per lamp)
    let lamp = lamp
        .replace("fabric_masking(alpha2)", "alpha2")
        .replace(" * fabric_base_seen", "");
    format!("{}{}\n{}", &source[..end], lamp, &source[end..])
}

fn sun_call(source: &str) -> std::ops::Range<usize> {
    let start = source
        .find("lit += shade_pbr_f0(n, v, legacy_dir,")
        .expect("fabric layer: the sun's call");
    let end = start
        + source[start..]
            .find("* direct_shadow;")
            .expect("fabric layer: the sun's shadow")
        + "* direct_shadow;".len();
    start..end
}

/// `source` with the sum over the yarns given to the strongest lights at the pixel, whichever
/// they are. The sun and the directional lights are lit as a lamp is and stand for choice with the
/// lamps; what the sum changes comes after the last light.
fn with_strongest_lights(source: &str) -> String {
    let std::ops::Range { start, end } = sun_call(source);
    let sun = &source[start..end];
    let source = format!(
        "{}if (FABRIC_DETAIL < 1) {{\n            {sun}\n        }} else {{\n            \
         fabric_plain = shade_pbr_f0_lamp(n, v, legacy_dir, lighting.light_color.rgb,\n                \
         lighting.light_dir.w * direct_shadow, light_diffuse, light_f0, roughness);\n            \
         lit += fabric_plain;\n        }}{}",
        &source[..start],
        &source[end..]
    );
    let first = [
        "    let dir_count = u32(",
        "    // BEGIN-POINT-LIGHT-LOOP",
        "    // Froxel-clustered point lights",
    ]
    .iter()
    .filter_map(|anchor| source.find(anchor))
    .min()
    .expect("fabric layer: the lights' loops");
    let source = format!(
        "{}    let fabric_before = lit;\n{}",
        &source[..first],
        &source[first..]
    );
    let start = source
        .find("lit += shade_spot_lights(")
        .expect("fabric layer: the last lights' call");
    let end = start
        + source[start..]
            .find(");")
            .expect("fabric layer: the last lights' end")
        + 2;
    format!(
        "{}\n    lit += fabric_strongest(fabric_plain + lit - fabric_before, n, v, light_diffuse, light_f0, roughness);{}",
        &source[..end],
        &source[end..]
    )
}

const MR_SAMPLE: &str = "    let mr_tex_sample = textureSample(mr_tex, mr_samp, mr_uv);";
const SHEET: &str = "    mr_sheet_thickness = mr_tex_sample.r;";

/// The fabric variant of a specialised scene shader, whichever shading it has (full, mobile
/// or low tier): the second coordinates at vertex location 7, the fabric read at the head of
/// the fragment shader, and its parts put where the scene shader takes its own.
/// `lamps`: for cloth that a point or spot light reaches, the strongest lights are chosen at the
/// pixel and summed; without, the sun is, and nothing is spent on the choice.
pub(super) fn fabric_shader_source(base: &str, lamps: bool, level: u8) -> String {
    // What every shading has.
    const ALWAYS: [(&str, &str); 8] = [
        ("    let n_dot_l = max(dot(n, l_dir), 0.0);\n    var transmission = vec3<f32>(0.0);",
         "    let n_dot_l = fabric_n_dot_l(n, l_dir);\n    var transmission = vec3<f32>(0.0);"),
        // (the fuzz under the ambient light, and the yarns' share of it)
        ("    var lit = lighting.ambient.rgb * lighting.ambient.a * base_color;",
         "    var lit = lighting.ambient.rgb * lighting.ambient.a * fabric_sky_share() * (base_color + fabric_sheen_ambient());"),
        ("struct VertexInputScene {", "struct VertexInputScene {\n    @location(7) fabric_uv: vec2<f32>,"),
        ("struct VertexOutputScene {", "struct VertexOutputScene {\n    @location(7) fabric_uv: vec2<f32>,"),
        ("o.uv = in.uv;", "o.uv = in.uv; o.fabric_uv = in.fabric_uv;"),
        ("out.uv = in.uv;", "out.uv = in.uv; out.fabric_uv = in.fabric_uv;"),
        ("srgb_to_linear_v(base_tex.rgb) * in.color.rgb * eye_tissue(optical_uv,eye_strength);",
         "srgb_to_linear_v(base_tex.rgb) * in.color.rgb * eye_tissue(optical_uv,eye_strength) * fabric_colour;"),
        // (the fuzz's lobe in place of the woven profiles' grazing term, which a fabric
        // material never has: its weave does not run)
        ("    } else if (strand_strength < 0.0) {\n        specular += -strand_strength * sqrt(diffuse_color) * pow(1.0-n_dot_v, 2.0) * 0.32;\n    }",
         "    }\n    specular = fabric_lobes(l_dir, h, f, n_dot_l, specular);"),
    ];
    // What the shadings that read the metal-rough map have (full and mobile).
    const WITH_MR: [(&str, &str); 5] = [
        (MR_SAMPLE, "    let mr_tex_sample = fabric_mr;"),
        ("    let yarn = costume_weave(in.uv, in.tangent, n, mr_tex_sample.r, material.uv_transforms[0].w);",
         "    let yarn = fabric_yarn(n);"),
        ("clamp(mr_tex_sample.b * material.metal_rough.x, 0.0, 1.0),", "0.0,"),
        ("max(roughness_raw + yarn.w,", "max(fabric_roughness(roughness_raw) + yarn.w,"),
        ("    let occlusion = mix(1.0, sampled_occlusion, material.uv_transforms[8].w) * vertex_occlusion;",
         "    let occlusion = mix(1.0, sampled_occlusion, material.uv_transforms[8].w) * vertex_occlusion * fabric_sky_light();"),
    ];
    // The fuzz under light from all around, as each of the two writes its diffuse term.
    const AMBIENT: [(&str, &str); 2] = [
        ("irradiance * base_color * kd * occlusion", "irradiance * (base_color * kd + fabric_sheen_ambient()) * occlusion"),
        ("irradiance * light_diffuse * (vec3<f32>(1.0) - env_brdf) * occlusion",
         "irradiance * (light_diffuse * (vec3<f32>(1.0) - env_brdf) + fabric_sheen_ambient()) * occlusion"),
    ];
    // Where each of the two looks up how much of the sky its surface reflects.
    const SKY_REFLECTION: [&[(&str, &str)]; 2] = [
        &[(
            "vec2<f32>(n_dot_v_ibl, roughness)).rg;",
            "vec2<f32>(fabric_sky_cosine(n_dot_v_ibl), fabric_sky_roughness())).rg * fabric_kept;",
        )],
        &[
            (
                "vec2<f32>(-1.04, 1.04) * a004 + rc.zw;",
                "(vec2<f32>(-1.04, 1.04) * a004 + rc.zw) * fabric_kept;",
            ),
            (
                "let rc = roughness * c0 + c1;",
                "let rc = fabric_sky_roughness() * c0 + c1;",
            ),
            (
                "exp2(-9.28 * n_dot_v))",
                "exp2(-9.28 * fabric_sky_cosine(n_dot_v)))",
            ),
        ],
    ];
    let with_mr = base.contains(MR_SAMPLE);
    let full = base.contains(SHEET);
    let mr = if with_mr {
        "textureSample(mr_tex, mr_samp, material_uv(in.uv, material.uv_transforms[4], material.uv_transforms[5])), material.metal_rough.z > 0.5 && material.metal_rough.z < 1.5"
    } else {
        // (the low tier reads one texture a pixel and not this one: no wear)
        "vec4<f32>(0.0), false"
    };
    let mut source = replace_once(
        base,
        "fn shade_main_scene(in: VertexOutputScene, front_facing: bool) -> SceneOut {",
        &format!(
            "fn shade_main_scene(in: VertexOutputScene, front_facing: bool) -> SceneOut {{\n    \
             fabric_begin(in.fabric_uv, in.world_pos, in.normal, {mr}, lighting.shadow_cascade_splits.w);"
        ),
    );
    #[cfg(test)]
    {
        let times = READ_TIMES.load(std::sync::atomic::Ordering::Relaxed);
        if times > 1 {
            let begin = format!(
                "fabric_begin(in.fabric_uv, in.world_pos, in.normal, {mr}, lighting.shadow_cascade_splits.w);"
            );
            let shifted = begin.replace("in.fabric_uv", "in.fabric_uv + f32(i) * 0.00137");
            source = replace_once(
                &source,
                &begin,
                &format!(
                    "var again = 0.0;\n    for (var i = 1; i < {times}; i++) {{\n        {shifted}\n        \
                     again += fabric_colour.g + fabric_thread + fabric_variance + fabric_mean.x;\n    }}\n    \
                     {begin}\n    fabric_colour += vec3<f32>(again * 1e-6);"
                ),
            );
        }
    }
    #[cfg(test)]
    let by_flag = LAMPS_BY_FLAG.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(test))]
    let by_flag = false;
    if with_mr {
        // (the sun's: the lamps' copy takes it out again)
        source = replace_once(
            &source,
            "authored_f0);\n    let d = d_ggx(n_dot_h, alpha2);\n    let vis = v_smith_ggx_correlated(n_dot_l, n_dot_v, alpha2);",
            "authored_f0);\n    let d = d_ggx(n_dot_h, alpha2);\n    let vis = v_smith_ggx_correlated(n_dot_l, n_dot_v, fabric_masking(alpha2));",
        );
    }
    source = replace_once(
        &source,
        "    let diffuse = (vec3<f32>(1.0) - f) * diffuse_color / PI;",
        "    let diffuse = (vec3<f32>(1.0) - f) * diffuse_color / PI * fabric_base_seen;",
    );
    if !by_flag {
        source = with_lamp_copy(&source);
    }
    for (from, to) in ALWAYS {
        source = replace_once(&source, from, to);
    }
    if lamps && !by_flag {
        source = with_strongest_lights(&source);
    }
    if with_mr {
        for (from, to) in WITH_MR {
            source = replace_once(&source, from, to);
        }
        let ambient = AMBIENT
            .iter()
            .find(|(from, _)| source.contains(from))
            .expect("fabric layer: the diffuse environment term");
        source = replace_once(&source, ambient.0, ambient.1);
        let reflection = SKY_REFLECTION
            .iter()
            .find(|edits| source.contains(edits[0].0))
            .expect("fabric layer: the sky's reflection");
        for (from, to) in *reflection {
            source = replace_once(&source, from, to);
        }
    }
    if full {
        source = replace_once(
            &source,
            SHEET,
            "    mr_sheet_thickness = mr_tex_sample.r * fabric_thread;",
        );
    }
    // A lamp is not summed over the yarns in its loop (there may be many): the point lights' loop
    // or its clustered form and the spot lights' call the lamps' own copy of the light function.
    // What the sum adds for the strongest comes after them (`with_strongest_lights`).
    for lamp in [
        "lit += shade_pbr_f0(n, v, l, pl.color.rgb",
        "lit += shade_pbr_f0(n, v, l, dl.color.rgb",
        "sum += shade_pbr_f0(",
    ] {
        // (the low tier has no directional lights besides the sun; without lamps they are summed)
        if lamp.contains("dl.") && !(lamps && source.contains(lamp)) {
            continue;
        }
        assert!(source.contains(lamp), "fabric layer: no lamp call {lamp:?}");
        source = if by_flag {
            source.replace(lamp, &format!("fabric_lamp = true;\n            {lamp}"))
        } else {
            source.replace(lamp, &lamp.replace("shade_pbr_f0(", "shade_pbr_f0_lamp("))
        };
    }
    if by_flag {
        // (the form this replaced, for the cost test alone: one light function, which asks
        // per light whether it is a lamp)
        source = replace_once(
            &source,
            "    let n_dot_l = fabric_n_dot_l(n, l_dir);\n",
            "    var n_dot_l = max(dot(n, l_dir), 0.0);\n    if (!fabric_lamp) { n_dot_l = fabric_n_dot_l(n, l_dir); }\n",
        );
        source = replace_once(
            &source,
            "    specular = fabric_lobes(l_dir, h, f, n_dot_l, specular);",
            "    if (!fabric_lamp) { specular = fabric_lobes(l_dir, h, f, n_dot_l, specular); } else { specular += fabric_plain_fuzz; fabric_base_seen = 1.0; }",
        );
        source = format!("var<private> fabric_lamp: bool = false;\n{source}");
    }
    let layer = include_str!("../../shaders/common/fabric_layer.wgsl");
    let mut layer = if full && level == 0 {
        let call = sun_call(&source);
        let flagged = format!(
            "fabric_sun = true;\n        {}\n        fabric_sun = false;",
            &source[call.clone()]
        );
        match source.find("    lit += fabric_strongest(") {
            // Where lamps reach, the sun comes after their loops: kept until then, its tables'
            // result held registers through every lamp and cost a third of their price there.
            Some(after_lamps) if lamps => {
                source.insert_str(after_lamps, &format!("    {flagged}\n"));
                source.replace_range(call, "");
            }
            _ => source.replace_range(call, &flagged),
        }
        layer.to_owned()
    } else {
        // Keep the other shaders byte for byte the same.
        let (before, sun) = layer
            .split_once("var<private> fabric_sun:")
            .expect("fabric layer: the sun's flag");
        let (_, after) = sun
            .split_once("fn fabric_tile_factors(")
            .expect("fabric layer: the tile's factors");
        format!("{before}fn fabric_level0({after}")
    };
    if !full {
        layer = replace_once(
            &layer,
            "const FABRIC_NORMAL: bool = true;",
            "const FABRIC_NORMAL: bool = false;",
        );
    }
    if level != 2 {
        layer = replace_once(
            &layer,
            "const FABRIC_DETAIL: i32 = 2;",
            &format!("const FABRIC_DETAIL: i32 = {level};"),
        );
    }
    format!("{source}\n{layer}")
}

#[path = "fabric_files.rs"]
mod files;
#[path = "fabric_fuzz_fit.rs"]
mod fuzz_fit;
#[path = "fabric_thread_shade.rs"]
mod thread_shade;
#[path = "fabric_visible.rs"]
mod visible;
pub use files::FabricFiles;
pub use fuzz_fit::fuzz_fit;

#[cfg(test)]
#[path = "fabric_layer_cost_tests.rs"]
mod cost_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fabric_uniform_matches_the_shader() {
        use std::mem::{align_of, offset_of, size_of};
        let source = fabric_shader_source(SCENE_SHADER, false, 2);
        let module = gpu::naga::front::wgsl::parse_str(&source).unwrap();
        let uniform = module
            .types
            .iter()
            .map(|(_, ty)| ty)
            .find(|ty| ty.name.as_deref() == Some("FabricUniforms"))
            .unwrap();
        let gpu::naga::TypeInner::Struct { members, span } = &uniform.inner else {
            panic!("expected a uniform struct");
        };
        assert_eq!(align_of::<FabricUniforms>(), 16);
        assert_eq!(size_of::<FabricUniforms>(), 1488);
        assert_eq!(*span as usize, size_of::<FabricUniforms>());
        let offsets = [
            offset_of!(FabricUniforms, tile),
            offset_of!(FabricUniforms, range),
            offset_of!(FabricUniforms, sheen),
            offset_of!(FabricUniforms, sheen_albedo),
            offset_of!(FabricUniforms, sheen_albedo) + 16,
            offset_of!(FabricUniforms, relief),
            offset_of!(FabricUniforms, sheen_a),
            offset_of!(FabricUniforms, sheen_a) + 16,
            offset_of!(FabricUniforms, sheen_b),
            offset_of!(FabricUniforms, sheen_b) + 16,
            offset_of!(FabricUniforms, sheen_far),
            offset_of!(FabricUniforms, sheen_far_turn),
            offset_of!(FabricUniforms, seen_base),
            offset_of!(FabricUniforms, seen_base_turn),
            offset_of!(FabricUniforms, seen_fuzz),
            offset_of!(FabricUniforms, seen_fuzz_turn),
            offset_of!(FabricUniforms, seen_sky),
            offset_of!(FabricUniforms, seen_sky) + 16,
            offset_of!(FabricUniforms, threads),
            offset_of!(FabricUniforms, level0_diffuse),
            offset_of!(FabricUniforms, level0_diffuse_turn),
            offset_of!(FabricUniforms, level0_fuzz),
            offset_of!(FabricUniforms, level0_fuzz_turn),
        ];
        assert_eq!(members.len(), offsets.len());
        for (member, offset) in members.iter().zip(offsets) {
            assert_eq!(member.offset as usize, offset, "{:?}", member.name);
        }
    }

    #[test]
    fn level_zero_fits_both_parts_when_the_plain_light_turns() {
        for side in [-1.0, 1.0] {
            let fit = |[a, b, c]: [f32; 3]| {
                let mut ratio = LightRatio::default();
                ratio.add(a, 1.0, -side);
                ratio.add(b, 1.0, 0.0);
                ratio.add(c, 2.0, side);
                ratio.fit()
            };
            assert_eq!(fit([1.5, 2.0, 5.0]), (2.0, side * 0.5));
            assert_eq!(fit([0.0, 0.0, 4.0]), (8.0 / 9.0, side * 8.0 / 9.0));
            assert_eq!(fit([5.0, 5.0, 10.0]), (4.0, side / 3.0));
        }
    }

    #[test]
    fn a_flat_fabric_keeps_its_plain_light_at_level_zero() {
        let light = tile_light([0.0; 2], [0.0; 2], &fuzz_fit(0.5));
        for [level, turn] in [light.level0_diffuse, light.level0_fuzz] {
            assert_eq!(level, [[1.0; 4]; 8]);
            assert_eq!(turn, [[0.0; 4]; 8]);
        }
    }

    #[test]
    fn the_packed_map_finds_the_upper_yarn_from_its_curve() {
        let size = 64;
        let packed = [12, 34, 56, 255].repeat(size * size);
        // Round warps on the left, round wefts on the right. Rows run down.
        let mut normal = Vec::new();
        for y in 0..size {
            for x in 0..size {
                let across = |i: usize| (i % 16) as f32 / 8.0 - 0.9375;
                let (u, v) = if x < 32 {
                    (across(x), 0.0)
                } else {
                    (0.0, -across(y))
                };
                let z = (1.0 - u * u - v * v).sqrt();
                normal.extend([u, v, z].map(|n| ((n + 1.0) * 127.5).round() as u8));
                normal.push(255);
            }
        }
        let maps = FabricMaps {
            size: size as u32,
            colour: &packed,
            packed: &packed,
            normal: &normal,
        };
        let map = packed_with_warp(&maps, [4, 4]);
        for (x, y, warp) in [(4, 8, 255), (27, 8, 255), (40, 4, 0), (40, 59, 0)] {
            let at = (y * size + x) * 4;
            assert_eq!(map[at..at + 4], [12, 34, 56, warp]);
        }
        let flat = packed_with_warp(
            &FabricMaps {
                normal: &packed,
                ..maps
            },
            [4, 4],
        );
        assert!(flat.chunks_exact(4).all(|t| t[3] == 128));
    }

    #[test]
    fn the_variant_validates_on_every_scene_shader_with_and_without_the_prepass() {
        let shaders = mobile_shading::every_scene_shader(SCENE_SHADER);
        for (name, shading) in ["full", "mobile", "low tier"].into_iter().zip(shaders) {
            let mut most = [[[0usize; 2]; 2]; 2];
            for clustered in [false, true] {
                for virtual_shadows in [false, true] {
                    let base = specialized_scene_shader_source_from(
                        shading.clone().into(),
                        clustered,
                        virtual_shadows,
                    );
                    let tiles = crate::character_shadows::scene_shader(&base);
                    for (source, near_lamps) in [
                        (base.to_string(), false),
                        (base.to_string(), true),
                        (tiles.clone(), false),
                        (tiles, true),
                    ] {
                        let fabric = fabric_shader_source(&source, near_lamps, 2);
                        assert_eq!(
                            fabric.contains("lit += fabric_strongest(fabric_plain"),
                            near_lamps
                        );
                        // every lamp calls the lamps' copy, on every shading
                        let lamps = fabric
                            .matches("lit += shade_pbr_f0(n, v, l, pl.color.rgb")
                            .count()
                            + fabric.matches("sum += shade_pbr_f0(").count();
                        assert_eq!(lamps, 0, "a lamp calls the summed light function");
                        let lamps = fabric
                            .matches("lit += shade_pbr_f0_lamp(n, v, l, pl.color.rgb")
                            .count()
                            + fabric.matches("sum += shade_pbr_f0_lamp(").count();
                        assert!(lamps >= 2, "point and spot lights: {lamps}");
                        assert_eq!(fabric.matches("fn shade_pbr_f0_lamp(").count(), 1);
                        let level0 = fabric_shader_source(&source, near_lamps, 0);
                        assert!(!fabric.contains("fabric_sun"));
                        if name == "full" {
                            let (_, flagged) = level0.split_once("fabric_sun = true;").unwrap();
                            let (sun, _) = flagged.split_once("fabric_sun = false;").unwrap();
                            assert_eq!(sun.trim(), &level0[sun_call(&level0)]);
                            // where lamps reach, after their loops
                            if near_lamps {
                                let sun = level0.find("fabric_sun = true;").unwrap();
                                let spots = level0.find("lit += shade_spot_lights(").unwrap();
                                assert!(sun > spots, "the sun before the lamps");
                            }
                        } else {
                            assert!(!level0.contains("fabric_sun"));
                        }
                        for (prepass, code) in [
                            (false, fabric.clone()),
                            (false, fabric_shader_source(&source, near_lamps, 1)),
                            (true, layered_pbr_scene::strip_prepassed_discard(&level0)),
                            (false, level0),
                            (false, blended_if_whole(&fabric)),
                            (true, layered_pbr_scene::strip_prepassed_discard(&fabric)),
                        ] {
                            let module = gpu::naga::front::wgsl::parse_str(&code)
                                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
                            gpu::naga::valid::Validator::new(
                                gpu::naga::valid::ValidationFlags::all(),
                                gpu::naga::valid::Capabilities::all(),
                            )
                            .validate(&module)
                            .expect("validates");
                            // what a fragment stage may be given everywhere: 16 sampled
                            // textures and 16 samplers (the web's limits, the lowest)
                            let count = |sampler: bool| {
                                module
                                    .global_variables
                                    .iter()
                                    .filter(|(_, global)| match module.types[global.ty].inner {
                                        gpu::naga::TypeInner::Image { class, .. } => {
                                            !sampler
                                                && !matches!(
                                                    class,
                                                    gpu::naga::ImageClass::Storage { .. }
                                                )
                                        }
                                        gpu::naga::TypeInner::Sampler { .. } => sampler,
                                        _ => false,
                                    })
                                    .count()
                            };
                            let peak = &mut most[prepass as usize][virtual_shadows as usize];
                            peak[0] = peak[0].max(count(false));
                            peak[1] = peak[1].max(count(true));
                        }
                    }
                }
            }
            for (prepass, counts) in [false, true].into_iter().zip(most) {
                println!("fabric {name}, prepass {prepass}, most textures and samplers without and with virtual shadows: {counts:?}");
                for [textures, samplers] in counts {
                    assert!(textures <= 16 && samplers <= 16, "{counts:?}");
                }
            }
        }
    }

    /// The scene shader's own weave is not in the variant of a shading that had it, and the
    /// variant takes wear from the texel as it is, before the material's metallic factor.
    #[test]
    fn the_variant_never_runs_the_built_in_weave_and_reads_wear_raw() {
        let [full, mobile, low] = mobile_shading::every_scene_shader(SCENE_SHADER);
        for (shading, had_weave) in [(full, true), (mobile, true), (low, false)] {
            assert_eq!(shading.contains("= costume_weave("), had_weave);
            let fabric = fabric_shader_source(&shading, true, 2);
            assert!(!fabric.contains("= costume_weave("));
            assert!(!fabric.contains("mr_tex_sample.b * material.metal_rough.x"));
            assert!(fabric.contains("let wear = select(0.0, clamp(mr.b, 0.0, 1.0), own_map);"));
        }
    }

    /// The mixture of the two levels where the shading has both (the reduced ones do not).
    fn blended_if_whole(fabric: &str) -> String {
        if fabric.contains("const FABRIC_NORMAL: bool = true;") {
            blended(fabric)
        } else {
            fabric.to_owned()
        }
    }

    #[test]
    fn the_level_goes_over_without_a_step() {
        assert_eq!((fine_at(3.0), fine_at(50.0)), (1.0, 1.0));
        assert_eq!((fine_at(1.7), fine_at(0.1)), (0.0, 0.0));
        let steps: Vec<f32> = (0..=200).map(|i| fine_at(1.5 + i as f32 * 0.01)).collect();
        assert!(steps
            .windows(2)
            .all(|w| w[1] >= w[0] && w[1] - w[0] < 0.013));
    }

    #[test]
    fn a_lamp_counts_only_where_its_range_reaches_the_cloth() {
        let mut lights: crate::renderer::LightingUniforms = bytemuck::Zeroable::zeroed();
        let figure = ([-0.4, 0.0, -0.3], [0.4, 1.8, 0.3]);
        let reaches = |l: &_| lamp_reaches(l, figure.0, figure.1);
        assert!(!reaches(&lights));
        lights.point_light_count[0] = 1.0;
        lights.point_lights[0].position = [5.4, 1.0, 0.0, 4.9];
        lights.point_lights[0].color = [1.0, 0.8, 0.6, 2.0];
        assert!(!reaches(&lights), "5 m away, 4.9 m of light");
        lights.point_lights[0].position[3] = 5.1;
        assert!(reaches(&lights));
        lights.point_lights[0].color[3] = 0.0;
        assert!(!reaches(&lights), "put out");
        lights.spot_light_count[0] = 1.0;
        lights.spot_lights[0].position = [0.0, 1.0, 0.0, 1.0];
        lights.spot_lights[0].color = [1.0, 1.0, 1.0, 1.0];
        assert!(reaches(&lights), "inside the box");
        lights.spot_lights[0].position[1] = 50.0;
        assert!(!reaches(&lights));
        // a box without bounds
        assert!(lamp_reaches(&lights, [0.0; 3], [-1.0; 3]));
    }

    #[test]
    fn every_level_of_the_colour_map_keeps_the_mean_of_one() {
        // a weave-like map: yarns twice the mean beside hollows a fifth of it
        let size = 64u32;
        let albedo: Vec<u8> = (0..size * size)
            .flat_map(|i| {
                let (x, y) = (i % size, i / size);
                let yarn = (x / 2 + y / 3) % 3 == 0;
                let v = if yarn {
                    200
                } else {
                    70 + ((x * 7 + y * 13) % 23) as u8
                };
                [v, v / 2 + 20, v / 3 + 10, 255]
            })
            .collect();
        let (range, map) = encode_colour(&albedo, &[]);
        assert!(range.iter().all(|r| *r > 1.0 && *r < 8.0), "{range:?}");
        let levels = colour_mips(size, &map);
        assert_eq!(levels.len(), 7);
        for (level, data) in levels.iter().enumerate() {
            for c in 0..3 {
                let mean = data
                    .chunks_exact(4)
                    .map(|t| srgb_to_linear(t[c] as f32 / 255.0) * range[c])
                    .sum::<f32>()
                    / (data.len() / 4) as f32;
                // (8 bits: a level's texels each round by up to half a step)
                assert!(
                    (mean - 1.0).abs() < 0.02,
                    "level {level} channel {c}: {mean}"
                );
            }
        }
    }

    #[test]
    fn a_fabric_whose_weave_does_not_close_the_tile_is_refused() {
        let wool = FabricDesc {
            tile_m: 0.04,
            yarns: [28, 52],
            weave_repeat: [2, 2],
            range: [2.0; 3],
            sheen: [0.5; 3],
            sheen_roughness: 0.55,
            sheen_fit: None,
        };
        let map = vec![128u8; 4 * 4 * 4];
        let maps = FabricMaps {
            size: 4,
            colour: &map,
            packed: &map,
            normal: &map,
        };
        assert_eq!(checked("wool", &wool, &maps), Ok([14.0, 26.0]));
        let twill = FabricDesc {
            yarns: [40, 40],
            weave_repeat: [4, 4],
            ..wool.clone()
        };
        assert_eq!(checked("twill", &twill, &maps), Ok([10.0, 10.0]));
        for yarns in [[27, 52], [28, 51]] {
            let cut = FabricDesc {
                yarns,
                ..wool.clone()
            };
            assert_eq!(checked("wool", &cut, &maps), Err(FabricError::Weave));
        }
        assert_eq!(checked("", &wool, &maps), Err(FabricError::Name));
        let flat = FabricDesc {
            tile_m: 0.0,
            ..wool.clone()
        };
        assert_eq!(checked("wool", &flat, &maps), Err(FabricError::Tile));
        let short = FabricMaps { size: 8, ..maps };
        assert_eq!(checked("wool", &wool, &short), Err(FabricError::Maps));
    }
}
