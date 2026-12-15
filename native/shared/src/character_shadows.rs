//! Character shadow tiles: an opt-in, high-resolution sun shadow map per nearby
//! character.
//!
//! The near cascade spreads one map over the whole near field (about a
//! centimetre a texel at 2048 over 11 m): on a neck about ten centimetres
//! across, the shadow under a chin is a few texels wide and steps, and the
//! receiver's normal offset (1.5 texels) is three centimetres. A tile is one
//! more layer of the cascade array, fitted to one character's bounds (about a
//! millimetre a texel at 2048 over two metres) and drawn each frame with every
//! caster over that character, its own body, a hood, a held prop, a neighbour,
//! the eaves above. A receiver inside a tile's bounds samples the tile, with the
//! sun's penumbra measured in the tile's texels; outside, the cascades as
//! before, with an ordered-dither handover across a margin so no seam shows.
//!
//! Two calls:
//! - [`store_capacity`] (`setCharacterShadowCapacity`), before the window: how
//!   many tiles the cascade array holds. Each costs one cascade-sized Depth32
//!   layer (`setShadowMapSize`): 16 MB at 2048, 64 MB at 4096, 4 MB at 1024. With
//!   0, the default, nothing of this module exists in the renderer: no layer, no
//!   binding, no shader text.
//! - `Renderer::set_character_shadows(count, range)`: how many of those tiles
//!   are in use, for the nearest characters within `range` metres.
//!
//! The tiles shadow the sun (the primary directional light) only. Local lights
//! (lamps, fires) keep their own shadows.
//!
//! Where the tiles exist, the scene shader is specialised once at startup
//! ([`scene_shader`]): binding 7 of the lighting group (the tiles' projections
//! and bounds) and a branch at the head of `sample_shadow`, gated on
//! `BLOOM_DETAILED_SURFACE` and on the active count. With the count at 0 it is
//! never taken; the default (non-detailed) pipelines compile it out.

use crate::gpu;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

/// Most tiles the cascade array can hold.
pub const MAX_TILES: u32 = 8;
/// Most casters drawn into one tile in a frame. A tile whose casters do not fit
/// is not drawn that frame; its receivers keep the cascades.
pub const TILE_MAX_CASTERS: usize = 512;
/// The lighting group's binding of the tiles' parameters.
pub const PARAMS_BINDING: u32 = 7;
/// How far toward the sun from a character's bounds a caster still lands in its
/// tile, in metres (eaves, a tree, an awning).
const CASTER_REACH: f32 = 40.0;
/// Extra half-width around a character's light-space extent, in metres: room for
/// a gesture between refits.
const FIT_PAD: f32 = 0.15;
/// The tile's half-width moves in steps of this, in metres, and shrinks only
/// after a drop of two steps: the texel size, and with it the shadow's edge,
/// stays fixed while a character idles.
const FIT_STEP: f32 = 0.125;
/// Receivers this far outside a character's bounds still take the tile, fading to
/// the cascades over the distance (metres).
const RECEIVER_MARGIN: f32 = 0.12;

static CAPACITY: AtomicU32 = AtomicU32::new(0);
static LATE_LOGGED: AtomicBool = AtomicBool::new(false);
static DECIDED: std::sync::OnceLock<u32> = std::sync::OnceLock::new();

/// Reserve `tiles` character shadow tiles (0 to [`MAX_TILES`]). Only before the
/// window is created, as the cascade map size: the cascade array and the lighting
/// layout are built once. A late call returns false and says so once in the log.
pub fn store_capacity(tiles: u32) -> bool {
    if crate::shadows::cascade_size_locked() || DECIDED.get().is_some() {
        if !LATE_LOGGED.swap(true, Ordering::Relaxed) {
            eprintln!(
                "bloom: setCharacterShadowCapacity({tiles}) came after the shadow maps were built; \
                 call it before initWindow. Ignored."
            );
        }
        return false;
    }
    CAPACITY.store(tiles.min(MAX_TILES), Ordering::Relaxed);
    true
}

/// The uniform buffers one scene pipeline already binds at most, before the
/// tiles' own (group 0, the lighting group with the virtual and local-light
/// shadow parameters, the material group).
const SCENE_UNIFORM_BUFFERS: u32 = 8;

/// Decide, once per process and before the lighting layout or the shadow maps
/// are created, how many tiles exist: the reserved capacity, where the device has
/// room for one more uniform buffer per stage. 0 leaves every layout, bind group
/// and shader source as it was.
pub(crate) fn decide(device: &gpu::Device) -> u32 {
    *DECIDED.get_or_init(|| {
        let capacity = CAPACITY.load(Ordering::Relaxed);
        // (the low-tier and mobile scene shaders keep their own shadow filters)
        if capacity > 0
            && !crate::renderer::scene_shading_reduced()
            && device.limits().max_uniform_buffers_per_shader_stage > SCENE_UNIFORM_BUFFERS
        {
            capacity
        } else {
            0
        }
    })
}

/// What [`decide`] decided; 0 before any renderer exists (shader-source unit
/// tests then see the canonical sources).
pub(crate) fn decided() -> u32 {
    DECIDED.get().copied().unwrap_or(0)
}

/// One tile as the scene shader reads it.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TileParams {
    pub vp: [[f32; 4]; 4],
    /// xyz: the receiver bounds' minimum; w: the tile's texel in metres.
    pub lo: [f32; 4],
    /// xyz: the receiver bounds' maximum; w: the handover margin in metres.
    pub hi: [f32; 4],
}

/// Binding 7: x the active count, y the array layer of the first tile.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Params {
    pub count: [u32; 4],
    pub tiles: [TileParams; MAX_TILES as usize],
}

/// A tile's projection, held between frames so it moves only in whole texels and
/// changes size only in steps.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TileFit {
    pub vp: [[f32; 4]; 4],
    /// Half-width of the tile in metres.
    pub radius: f32,
    /// The texel in metres.
    pub texel: f32,
    light_dir: [f32; 3],
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = dot3(v, v).sqrt();
    if len > 1e-12 {
        v.map(|c| c / len)
    } else {
        [0.0, 1.0, 0.0]
    }
}

/// Fit a tile of `size` texels to a character's bounds, seen from the light
/// (`light_dir` points from the scene toward the light, as the cascades take it).
/// `previous` is the last frame's fit of the same character: its half-width is
/// kept while the character's extent stays within it and does not drop by two
/// steps, so the texel holds still; the centre snaps to whole texels.
pub fn fit_tile(
    light_dir: [f32; 3],
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
    size: u32,
    previous: Option<&TileFit>,
) -> TileFit {
    let d = normalize3(light_dir);
    let up_hint = if d[1].abs() > 0.99 {
        [1.0f32, 0.0, 0.0]
    } else {
        [0.0f32, 1.0, 0.0]
    };
    let right = normalize3([
        up_hint[1] * d[2] - up_hint[2] * d[1],
        up_hint[2] * d[0] - up_hint[0] * d[2],
        up_hint[0] * d[1] - up_hint[1] * d[0],
    ]);
    let ortho_up = [
        d[1] * right[2] - d[2] * right[1],
        d[2] * right[0] - d[0] * right[2],
        d[0] * right[1] - d[1] * right[0],
    ];
    let center: [f32; 3] = std::array::from_fn(|c| 0.5 * (bounds_min[c] + bounds_max[c]));
    let half: [f32; 3] = std::array::from_fn(|c| 0.5 * (bounds_max[c] - bounds_min[c]).max(0.0));
    // the box's half-extent along each light-space axis
    let extent = |axis: [f32; 3]| -> f32 {
        half[0] * axis[0].abs() + half[1] * axis[1].abs() + half[2] * axis[2].abs()
    };
    let need = extent(right).max(extent(ortho_up)) + FIT_PAD;
    let stepped = (need / FIT_STEP).ceil() * FIT_STEP;
    let radius = match previous {
        Some(p)
            if p.light_dir == light_dir && need <= p.radius && need > p.radius - 2.0 * FIT_STEP =>
        {
            p.radius
        }
        _ => stepped,
    };
    let texel = 2.0 * radius / size as f32;
    let ls_x = dot3(center, right);
    let ls_y = dot3(center, ortho_up);
    let dx = (ls_x / texel).floor() * texel - ls_x;
    let dy = (ls_y / texel).floor() * texel - ls_y;
    let snapped: [f32; 3] = std::array::from_fn(|c| center[c] + dx * right[c] + dy * ortho_up[c]);
    let depth_half = extent(d);
    let back = depth_half + CASTER_REACH;
    let far = depth_half + 1.0;
    let eye: [f32; 3] = std::array::from_fn(|c| snapped[c] + d[c] * back);
    let view = crate::renderer::mat4_look_at(eye, snapped, up_hint);
    let proj = crate::renderer::mat4_ortho(-radius, radius, -radius, radius, 0.0, back + far);
    TileFit {
        vp: crate::renderer::mat4_multiply(proj, view),
        radius,
        texel,
        light_dir,
    }
}

/// The receiver bounds of a tile: the character's bounds; the margin beyond them
/// is the handover to the cascades.
pub fn tile_params(fit: &TileFit, bounds_min: [f32; 3], bounds_max: [f32; 3]) -> TileParams {
    TileParams {
        vp: fit.vp,
        lo: [bounds_min[0], bounds_min[1], bounds_min[2], fit.texel],
        hi: [bounds_max[0], bounds_max[1], bounds_max[2], RECEIVER_MARGIN],
    }
}

/// The GPU side, where tiles exist.
pub(crate) struct CharacterShadowGpu {
    /// Layers `NUM_CASCADES..` of the cascade array, one per tile.
    pub(crate) tile_views: Vec<gpu::TextureView>,
    /// Binding 7 of the lighting group.
    pub(crate) params_buffer: gpu::Buffer,
    /// Per-caster shadow uniforms, one region of `TILE_MAX_CASTERS` per tile.
    pub(crate) caster_uniforms: gpu::Buffer,
    pub(crate) caster_bind_group: gpu::BindGroup,
}

/// Renderer-side state.
#[derive(Default)]
pub(crate) struct CharacterShadows {
    /// Tiles in use (at most the capacity).
    pub(crate) active: u32,
    /// Characters farther than this from the camera, in metres, get none.
    pub(crate) range: f32,
    /// Last frame's fits, by character (the joint-buffer offset of its pose).
    pub(crate) fits: Vec<(u32, TileFit)>,
    /// The parameters last written to binding 7.
    pub(crate) written: Option<Params>,
    /// Characters whose tile has been dropped for too many casters (logged once each).
    pub(crate) overflow_logged: Vec<u32>,
    /// Scratch kept between frames: the frame's casters and one tile's caster uniforms.
    pub(crate) casters: Vec<Caster>,
    pub(crate) uniform_data: Vec<u8>,
}

/// What the tiles need to know of one shadow caster of the frame.
pub(crate) struct Caster {
    pub(crate) wmin: [f32; 3],
    pub(crate) wmax: [f32; 3],
    /// The character it belongs to (a skinned draw's pose offset), if any.
    pub(crate) character: Option<u32>,
}

/// One tile to draw this frame: its parameters and its casters (indices into
/// the frame's caster list).
pub(crate) struct TilePlan {
    pub(crate) params: TileParams,
    pub(crate) casters: Vec<usize>,
}

impl CharacterShadows {
    /// Pick the nearest characters within `range` (up to the active count), fit
    /// their tiles and gather each tile's casters: every caster whose bounds
    /// meet the tile's volume, taken from the whole frame's list (before the
    /// cascades' culling, which may have dropped a hood or a prop from the near
    /// cascade). A tile whose casters overflow `TILE_MAX_CASTERS` is left out.
    pub(crate) fn plan(
        &mut self,
        casters: &[Caster],
        light_dir: [f32; 3],
        camera_pos: [f32; 3],
        size: u32,
    ) -> Vec<TilePlan> {
        if self.active == 0 {
            self.fits.clear();
            return Vec::new();
        }
        let mut characters: Vec<(u32, [f32; 3], [f32; 3])> = Vec::new();
        for c in casters {
            let Some(key) = c.character else { continue };
            if c.wmin[0] > c.wmax[0] {
                continue;
            }
            match characters.iter_mut().find(|(k, _, _)| *k == key) {
                Some((_, lo, hi)) => {
                    for a in 0..3 {
                        lo[a] = lo[a].min(c.wmin[a]);
                        hi[a] = hi[a].max(c.wmax[a]);
                    }
                }
                None => characters.push((key, c.wmin, c.wmax)),
            }
        }
        let distance2 = |lo: &[f32; 3], hi: &[f32; 3]| {
            (0..3)
                .map(|a| {
                    let d = camera_pos[a] - camera_pos[a].clamp(lo[a], hi[a]);
                    d * d
                })
                .sum::<f32>()
        };
        let range2 = self.range * self.range;
        characters.retain(|(_, lo, hi)| distance2(lo, hi) <= range2);
        characters.sort_by(|a, b| distance2(&a.1, &a.2).total_cmp(&distance2(&b.1, &b.2)));
        characters.truncate(self.active as usize);
        let mut fits = Vec::with_capacity(characters.len());
        let mut plans = Vec::with_capacity(characters.len());
        for (key, lo, hi) in characters {
            let previous = self.fits.iter().find(|(k, _)| *k == key).map(|(_, f)| f);
            let fit = fit_tile(light_dir, lo, hi, size, previous);
            let planes = crate::scene::extract_frustum_planes(&fit.vp);
            let tile_casters: Vec<usize> = casters
                .iter()
                .enumerate()
                .filter(|(_, c)| {
                    c.wmin[0] > c.wmax[0]
                        || !crate::scene::aabb_outside_frustum(&planes, c.wmin, c.wmax)
                })
                .map(|(i, _)| i)
                .collect();
            fits.push((key, fit));
            if tile_casters.len() <= TILE_MAX_CASTERS {
                plans.push(TilePlan {
                    params: tile_params(&fit, lo, hi),
                    casters: tile_casters,
                });
            } else if !self.overflow_logged.contains(&key) {
                // its receivers fall back to the cascades: say why, once per character
                self.overflow_logged.push(key);
                log::warn!(
                    "character shadows: a character's tile has {} casters (at most {TILE_MAX_CASTERS}); \
                     it keeps the cascades' shadow while it has more",
                    tile_casters.len()
                );
            }
        }
        self.fits = fits;
        plans
    }
}

/// Binding 7's contents for this frame's tiles. `temporal`: the frame is
/// resolved by temporal AA, so the filter's noise may move on each frame (without
/// it the noise stays put, and a still picture does not turn to grain).
pub(crate) fn params_for(plans: &[TilePlan], temporal: bool) -> Params {
    let mut params = Params {
        count: [
            plans.len() as u32,
            crate::shadows::NUM_CASCADES as u32,
            u32::from(temporal),
            0,
        ],
        tiles: [bytemuck::Zeroable::zeroed(); MAX_TILES as usize],
    };
    for (slot, plan) in params.tiles.iter_mut().zip(plans) {
        *slot = plan.params;
    }
    params
}

impl CharacterShadowGpu {
    pub(crate) fn new(
        device: &gpu::Device,
        depth_texture: &gpu::Texture,
        tiles: u32,
        uniform_layout: &gpu::BindGroupLayout,
    ) -> Self {
        let tile_views = (0..tiles)
            .map(|i| {
                depth_texture.create_view(&gpu::TextureViewDescriptor {
                    label: Some(&format!("shadow_depth_character_tile_{i}")),
                    dimension: Some(gpu::TextureViewDimension::D2),
                    base_array_layer: crate::shadows::NUM_CASCADES as u32 + i,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        use crate::gpu::util::DeviceExt;
        let params_buffer = device.create_buffer_init(&gpu::util::BufferInitDescriptor {
            label: Some("character_shadow_params"),
            contents: bytemuck::bytes_of(&Params {
                count: [0, crate::shadows::NUM_CASCADES as u32, 0, 0],
                tiles: [bytemuck::Zeroable::zeroed(); MAX_TILES as usize],
            }),
            usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
        });
        let stride = crate::shadows::SHADOW_UNIFORM_STRIDE as u64;
        let caster_uniforms = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("character_shadow_caster_uniforms"),
            size: stride * TILE_MAX_CASTERS as u64 * tiles.max(1) as u64,
            usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let caster_bind_group = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("character_shadow_caster_bg"),
            layout: uniform_layout,
            entries: &[gpu::BindGroupEntry {
                binding: 0,
                resource: gpu::BindingResource::Buffer(gpu::BufferBinding {
                    buffer: &caster_uniforms,
                    offset: 0,
                    size: std::num::NonZeroU64::new(std::mem::size_of::<
                        crate::shadows::ShadowUniforms,
                    >() as u64),
                }),
            }],
        });
        Self {
            tile_views,
            params_buffer,
            caster_uniforms,
            caster_bind_group,
        }
    }
}

/// The lighting layout's entry for binding 7.
pub(crate) fn layout_entry() -> gpu::BindGroupLayoutEntry {
    gpu::BindGroupLayoutEntry {
        binding: PARAMS_BINDING,
        visibility: gpu::ShaderStages::FRAGMENT,
        ty: gpu::BindingType::Buffer {
            ty: gpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<Params>() as u64),
        },
        count: None,
    }
}

const SCENE_HELPER: &str = include_str!("../shaders/common/character_shadows.wgsl");
const SAMPLE_SHADOW_HEAD: &str =
    "fn sample_shadow(world_pos: vec3<f32>, geo_n: vec3<f32>, frag_xy: vec2<f32>) -> f32 {";

/// The scene shader with the tiles: the helper (binding 7 and the tile lookup)
/// just before `sample_shadow`, and the lookup at its head.
pub(crate) fn scene_shader(source: &str) -> String {
    let count = source.matches(SAMPLE_SHADOW_HEAD).count();
    assert_eq!(
        count, 1,
        "character shadows: sample_shadow found {count} times"
    );
    source.replacen(
        SAMPLE_SHADOW_HEAD,
        &format!(
            "{SCENE_HELPER}\n{SAMPLE_SHADOW_HEAD}\n    if (BLOOM_DETAILED_SURFACE && character_shadows.count.x > 0u) {{\n        let tile = sample_character_shadow(world_pos, geo_n, frag_xy);\n        if (tile.y > 0.0) {{ return tile.x; }}\n    }}"
        ),
        1,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shader_holds_as_many_tiles_as_the_engine() {
        let tiles = format!("array<CharacterShadowTile, {MAX_TILES}>");
        let count = format!("min(character_shadows.count.x, {MAX_TILES}u)");
        assert!(
            SCENE_HELPER.contains(&tiles),
            "the WGSL tile array is not {MAX_TILES} long"
        );
        assert!(
            SCENE_HELPER.contains(&count),
            "the WGSL tile loop is not clamped to {MAX_TILES}"
        );
        assert_eq!(std::mem::size_of::<Params>(), 16 + MAX_TILES as usize * 96);
    }

    fn apply(vp: &[[f32; 4]; 4], p: [f32; 3]) -> [f32; 3] {
        let mut out = [0.0f32; 4];
        for (r, o) in out.iter_mut().enumerate() {
            *o = vp[0][r] * p[0] + vp[1][r] * p[1] + vp[2][r] * p[2] + vp[3][r];
        }
        [out[0] / out[3], out[1] / out[3], out[2] / out[3]]
    }

    #[test]
    fn a_tile_covers_its_character_at_millimetre_texels() {
        let sun = [0.4f32, 0.8, 0.3];
        let (lo, hi) = ([-0.3f32, 0.0, -0.2], [0.3f32, 1.75, 0.2]);
        let fit = fit_tile(sun, lo, hi, 2048, None);
        assert!(fit.texel < 0.0015, "texel {} m", fit.texel);
        for x in [lo[0], hi[0]] {
            for y in [lo[1], hi[1]] {
                for z in [lo[2], hi[2]] {
                    let n = apply(&fit.vp, [x, y, z]);
                    assert!(n[0].abs() <= 1.0 && n[1].abs() <= 1.0, "{n:?}");
                    assert!((0.0..=1.0).contains(&n[2]), "{n:?}");
                }
            }
        }
        // a caster 30 m toward the sun is still inside the depth range
        let up: [f32; 3] =
            std::array::from_fn(|c| 0.5 * (lo[c] + hi[c]) + normalize3(sun)[c] * 30.0);
        assert!((0.0..=1.0).contains(&apply(&fit.vp, up)[2]));
    }

    #[test]
    fn an_idling_character_keeps_its_texel_and_moves_in_whole_texels() {
        let sun = [0.4f32, 0.8, 0.3];
        let first = fit_tile(sun, [-0.3, 0.0, -0.2], [0.3, 1.75, 0.2], 2048, None);
        // a sway of a centimetre and a half
        let second = fit_tile(
            sun,
            [-0.285, 0.0, -0.2],
            [0.315, 1.74, 0.2],
            2048,
            Some(&first),
        );
        assert_eq!(first.radius, second.radius);
        // a fixed world point lands on the same sub-texel position in both
        let p = [0.1f32, 1.5, 0.05];
        let (a, b) = (apply(&first.vp, p), apply(&second.vp, p));
        let texels = |n: f32| n * 1024.0;
        for k in 0..2 {
            let shift = texels(a[k]) - texels(b[k]);
            assert!(
                (shift - shift.round()).abs() < 1e-2,
                "axis {k}: {shift} texels"
            );
        }
    }

    #[test]
    fn the_scene_shader_gets_one_lookup() {
        let source = format!("fn other() {{}}\n{SAMPLE_SHADOW_HEAD}\n    return 1.0;\n}}\n");
        let out = scene_shader(&source);
        assert_eq!(
            out.matches("sample_character_shadow(world_pos, geo_n, frag_xy)")
                .count(),
            1
        );
        assert!(out.contains("@group(1) @binding(7) var<uniform> character_shadows"));
    }
}
