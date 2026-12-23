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
//! the eaves above. The receivers are the characters' own surfaces, their
//! skinned draws: a pixel of one inside a tile's bounds samples the tile, with
//! the sun's penumbra measured in the tile's texels; outside, the cascades as
//! before, with an ordered-dither handover across a margin so no seam shows.
//! Everything else (the street, the walls, a held jar) keeps the cascades.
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
//! Where the tiles exist, the skinned draws' pipelines and the skin profile's
//! take a variant of the scene shader ([`scene_shader`]): binding 7 of the
//! lighting group (the tiles' projections and bounds) and a branch at the head of `sample_shadow`. The rest of the
//! scene's pipelines never hold the lookup. Measured in a town street at night
//! (M1 Max, each pass timed alone): with the lookup in every pipeline, merely
//! present and never taken, the scene pass ran 0.8 ms slower, every pixel of it
//! paying for the registers the lookup holds.

use crate::gpu;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

/// Most tiles the cascade array can hold.
pub const MAX_TILES: u32 = 8;
/// Most casters drawn into one tile in a frame. A tile whose casters do not fit
/// is not drawn that frame; its receivers keep the cascades.
pub const TILE_MAX_CASTERS: usize = 512;
/// The lighting group's binding of the tiles' parameters.
pub const PARAMS_BINDING: u32 = 7;
/// How far toward the sun from a character's bounds a moving caster still lands
/// in its tile, in metres (a neighbour, a cart, a swinging sign). Static casters
/// are never drawn into a tile: its pass starts from the cascades' static depth
/// (see [`SEED_SHADER`]). Measured in a town street with 8 tiles, drawing the
/// static houses into every tile cost 17 M triangles by day and 28 M by night.
pub const TILE_REACH: f32 = 40.0;
/// Static casters this near a character's bounds (metres) are drawn into its tile at the tile's
/// resolution, not only seeded from the cascades: a doorway's edge or a branch beside a face casts
/// a penumbra narrower than a cascade texel, whose blocks showed on the skin (issue 570).
pub const NEAR_STATIC_REACH: f32 = 0.6;
/// Most triangles of such static casters drawn into one tile a frame; past it the rest stay
/// seeded only. (Drawing every static house into every tile cost 17 M triangles a frame.)
pub const NEAR_STATIC_TRIANGLES: u32 = 200_000;
/// Another figure in a tile is drawn from its proxy (a mesh named `renderer::RAY_PROXY_MATERIAL`),
/// a few thousand triangles for some hundred thousand. Not the nearest one within this many metres
/// of the part in view: there the sun's penumbra is narrower than a proxy's error (2 mm at 0.25 m),
/// so a hand by a face or a shoulder it leans on casts its full meshes.
pub const NEAR_FIGURE: f32 = 0.25;
/// The near figure keeps its full meshes until it is this much farther than [`NEAR_FIGURE`], or
/// another is this much nearer: neither line flickers as the figures breathe.
pub const NEAR_FIGURE_HOLD: f32 = 0.1;
/// The least largest extent of a skinned draw's bounds that gets a tile, in metres.
pub const MIN_CHARACTER: f32 = 0.7;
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

/// Binding 7: x the active count, y the array layer of the first tile, z 1
/// under temporal AA.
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
    /// The texels a side the tile draws with (`tile_resolution`): a square at the layer's corner.
    pub res: u32,
    light_dir: [f32; 3],
}

/// Tile texels a side for each picture pixel the fitted part of a character spans: the tile's
/// filter is soft and the picture is resolved by TAA, so a quarter over one texel a pixel. A
/// close-up (a face at 0.8 m) still takes the whole layer; a character across the street takes a
/// corner of it, and the seed and the casters fill that corner only.
pub const TEXELS_PER_PIXEL: f32 = 1.25;
/// Tile sizes go in steps of this many texels, never below `MIN_RESOLUTION`.
const RESOLUTION_STEP: u32 = 256;
const MIN_RESOLUTION: u32 = 512;

/// The texels a side for a tile whose fitted width spans `pixels` picture pixels, at most `size`
/// (the layer's), and all of it once the need is within a quarter of it (a close-up keeps the
/// texels it had). It grows at once, so a character walking up never shows coarse texels; it
/// shrinks only once the need is a quarter below the size it has (`previous`), so a character
/// standing at a distance does not flip between two sizes.
pub fn tile_resolution(pixels: f32, size: u32, previous: Option<u32>) -> u32 {
    let floor = MIN_RESOLUTION.min(size);
    let want = pixels.max(0.0) * TEXELS_PER_PIXEL;
    let stepped =
        ((want / RESOLUTION_STEP as f32).ceil() as u32 * RESOLUTION_STEP).clamp(floor, size);
    // (within a quarter of the layer: a close-up, the whole layer as before)
    let stepped = if want >= 0.75 * size as f32 {
        size
    } else {
        stepped
    };
    match previous {
        Some(had) if stepped < had && want > 0.75 * had as f32 => had.min(size),
        _ => stepped,
    }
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
    fit_points(
        light_dir,
        &box_corners(bounds_min, bounds_max),
        size,
        previous,
    )
}

fn box_corners(lo: [f32; 3], hi: [f32; 3]) -> [[f32; 3]; 8] {
    std::array::from_fn(|i| std::array::from_fn(|a| if i >> a & 1 == 1 { hi[a] } else { lo[a] }))
}

/// As [`fit_tile`], to the points a tile must hold.
fn fit_points(
    light_dir: [f32; 3],
    points: &[[f32; 3]],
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
    // the points' middle and half-extent along each light-space axis
    let span = |axis: [f32; 3]| {
        let (lo, hi) = points.iter().fold((f32::MAX, f32::MIN), |(lo, hi), p| {
            let x = dot3(*p, axis);
            (lo.min(x), hi.max(x))
        });
        (0.5 * (lo + hi), 0.5 * (hi - lo).max(0.0))
    };
    let ((mid_x, half_x), (mid_y, half_y), (mid_d, depth_half)) =
        (span(right), span(ortho_up), span(d));
    let center: [f32; 3] =
        std::array::from_fn(|c| right[c] * mid_x + ortho_up[c] * mid_y + d[c] * mid_d);
    let need = half_x.max(half_y) + FIT_PAD;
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
    let back = depth_half + TILE_REACH;
    let far = depth_half + 1.0;
    let eye: [f32; 3] = std::array::from_fn(|c| snapped[c] + d[c] * back);
    let view = crate::renderer::mat4_look_at(eye, snapped, up_hint);
    let proj = crate::renderer::mat4_ortho(-radius, radius, -radius, radius, 0.0, back + far);
    TileFit {
        vp: crate::renderer::mat4_multiply(proj, view),
        radius,
        texel,
        res: size,
        light_dir,
    }
}

/// The corners of the part of a box a camera sees (`camera_vp`, depth 0 to 1): of the box's faces
/// clipped to the view, and of the view's faces clipped to the box. None where it sees none.
///
/// A tile fitted to them puts its texels where the picture is: in a close-up of a face the visible
/// part of the character is a tenth of it, and a whole-character tile's texel, stretched by a low
/// sun's slant on the skin, showed as steps of about 5 mm (issue 570).
pub fn visible_corners(lo: [f32; 3], hi: [f32; 3], camera_vp: &[[f32; 4]; 4]) -> Vec<[f32; 3]> {
    let row = |r: usize| {
        [
            camera_vp[0][r],
            camera_vp[1][r],
            camera_vp[2][r],
            camera_vp[3][r],
        ]
    };
    let mix =
        |a: [f32; 4], b: [f32; 4], s: f32| -> [f32; 4] { std::array::from_fn(|i| a[i] + s * b[i]) };
    let (r0, r1, r2, r3) = (row(0), row(1), row(2), row(3));
    let view_planes = [
        mix(r3, r0, 1.0),
        mix(r3, r0, -1.0),
        mix(r3, r1, 1.0),
        mix(r3, r1, -1.0),
        r2,
        mix(r3, r2, -1.0),
    ];
    let box_planes: [[f32; 4]; 6] = std::array::from_fn(|i| {
        let (axis, upper) = (i / 2, i % 2 == 1);
        let mut plane = [0.0; 4];
        plane[axis] = if upper { -1.0 } else { 1.0 };
        plane[3] = if upper { hi[axis] } else { -lo[axis] };
        plane
    });
    // the six faces of a cube of eight corners (bit a of a corner's index: its side on axis a)
    const FACES: [[usize; 4]; 6] = [
        [0, 2, 6, 4],
        [1, 3, 7, 5],
        [0, 1, 5, 4],
        [2, 3, 7, 6],
        [0, 1, 3, 2],
        [4, 5, 7, 6],
    ];
    let mut out = Vec::new();
    let mut clip_faces = |corners: &[[f32; 3]; 8], planes: &[[f32; 4]; 6]| {
        for face in FACES {
            let mut polygon: Vec<[f32; 3]> = face.iter().map(|&i| corners[i]).collect();
            for plane in planes {
                polygon = clip_polygon(&polygon, *plane);
            }
            out.extend(polygon);
        }
    };
    clip_faces(&box_corners(lo, hi), &view_planes);
    if let Some(inverse) = invert(camera_vp) {
        let view_corners: [[f32; 3]; 8] = std::array::from_fn(|i| {
            let ndc = [
                if i & 1 == 1 { 1.0 } else { -1.0 },
                if i & 2 == 2 { 1.0 } else { -1.0 },
                if i & 4 == 4 { 1.0 } else { 0.0 },
                1.0,
            ];
            let p: [f32; 4] = std::array::from_fn(|r| (0..4).map(|c| inverse[c][r] * ndc[c]).sum());
            std::array::from_fn(|a| p[a] / p[3])
        });
        clip_faces(&view_corners, &box_planes);
    }
    out
}

/// The part of a convex polygon on the side of `plane` where `n . p + w >= 0`.
fn clip_polygon(polygon: &[[f32; 3]], plane: [f32; 4]) -> Vec<[f32; 3]> {
    let side = |p: &[f32; 3]| plane[0] * p[0] + plane[1] * p[1] + plane[2] * p[2] + plane[3];
    let mut out = Vec::with_capacity(polygon.len() + 1);
    for (i, a) in polygon.iter().enumerate() {
        let b = &polygon[(i + 1) % polygon.len()];
        let (sa, sb) = (side(a), side(b));
        if sa >= 0.0 {
            out.push(*a);
        }
        if (sa >= 0.0) != (sb >= 0.0) {
            let t = sa / (sa - sb);
            out.push(std::array::from_fn(|c| a[c] + t * (b[c] - a[c])));
        }
    }
    out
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
    /// The seed pass: the cascades' static depth, reprojected into a tile.
    pub(crate) seed_pipeline: gpu::RenderPipeline,
    /// The same seed drawn as one quad a cascade texel, depth only (`vs_cells`).
    pub(crate) seed_cells_pipeline: gpu::RenderPipeline,
    /// One [`SeedParams`] per tile, `SEED_STRIDE` apart.
    pub(crate) seed_uniforms: gpu::Buffer,
    /// Per cascade: its static depth and the seed uniforms (dynamic offset).
    pub(crate) seed_bind_groups: Vec<gpu::BindGroup>,
}

/// What a tile's seed pass needs: `tile_to_cascade` maps the tile's NDC to the
/// cascade's (both orthographic along one light direction, so a texel's
/// cascade x and y do not depend on its depth); `misc` x the tile's size in
/// texels, y the cascade's, z the push away from the light in tile depth.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SeedParams {
    pub tile_to_cascade: [[f32; 4]; 4],
    pub misc: [f32; 4],
    /// The inverse: the cascade's NDC to the tile's (x and y; the seed by cells).
    pub cascade_to_tile: [[f32; 4]; 4],
    /// The cascade texels the tile covers: first x, first y, columns, rows.
    pub cells: [u32; 4],
}

/// The seed by cells ([`SEED_SHADER`]'s `vs_cells`) once a cascade texel covers at least this
/// many tile texels: below it, the full-tile triangle loads fewer texels.
pub const SEED_CELL_TEXELS: u32 = 16;

static SEED_BY_CELLS: AtomicBool = AtomicBool::new(true);

/// Seed the tiles by cells where that is cheaper (the default), or always with the full-tile
/// triangle (`false`: for comparisons; the picture is the same).
pub fn set_seed_by_cells(on: bool) {
    SEED_BY_CELLS.store(on, Ordering::Relaxed);
}

static FULL_TILES: AtomicBool = AtomicBool::new(false);

/// `true` draws the tiles without their two savings, for comparisons (tests, benches): every
/// figure from its full meshes, and a tile for a figure the camera does not see too.
pub fn set_full_tiles(on: bool) {
    FULL_TILES.store(on, Ordering::Relaxed);
}

impl SeedParams {
    /// Instances of the seed by cells, or 0 where the full-tile triangle seeds the tile of `res`
    /// texels a side: one quad a cascade texel, which costs its vertices' 9 loads each
    /// instead of 9 loads for every tile texel.
    pub fn cell_instances(&self, res: u32) -> u32 {
        let cells = self.cells[2] * self.cells[3];
        if SEED_BY_CELLS.load(Ordering::Relaxed)
            && cells > 0
            && u64::from(res) * u64::from(res) >= u64::from(SEED_CELL_TEXELS) * u64::from(cells)
        {
            cells
        } else {
            0
        }
    }
}

/// Bytes between two tiles' [`SeedParams`] (the dynamic-offset alignment).
pub const SEED_STRIDE: u64 = 256;

/// A tile's pass starts from the static casters' depth as the cascade that
/// covers it cached it (`ShadowMap::static_depth_textures`): walls, eaves and
/// houses at the cascades' resolution, at any distance, at the cost of one
/// full-tile triangle. The moving casters are then drawn over it at the tile's.
/// The static depth is pushed back two cascade texels, so that a static
/// receiver in the tile (the ground at a character's feet) does not read its
/// own coarse depth as a caster.
pub const SEED_SHADER: &str = "
struct Seed {
    tile_to_cascade: mat4x4<f32>,
    misc: vec4<f32>,
    cascade_to_tile: mat4x4<f32>,
    cells: vec4<u32>,
};
@group(0) @binding(0) var static_depth: texture_depth_2d;
@group(0) @binding(1) var<uniform> seed: Seed;

@vertex
fn vs_seed(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let corner = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);
}

// The same depth drawn as geometry: one quad a cascade texel (instance), at the depth fs_seed
// gives every tile texel whose centre falls in that cascade texel, and no fragment stage. Its
// depth is affine across the quad (both projections orthographic along one direction), so the
// rasteriser reproduces fs_seed's. A cascade texel with nothing in it draws nothing.
@vertex
fn vs_cells(@builtin(vertex_index) v: u32, @builtin(instance_index) n: u32) -> @builtin(position) vec4<f32> {
    let cell = vec2<i32>(seed.cells.xy + vec2<u32>(n % seed.cells.z, n / seed.cells.z));
    let size = vec2<i32>(textureDimensions(static_depth));
    var d = 0.0;
    for (var i = 0; i < 9; i = i + 1) {
        let c = clamp(cell + vec2<i32>(i % 3 - 1, i / 3 - 1), vec2<i32>(0), size - vec2<i32>(1));
        d = max(d, textureLoad(static_depth, c, 0));
    }
    if (d >= 1.0) {
        return vec4<f32>(2.0, 2.0, 2.0, 1.0);
    }
    // corners (0,0) (1,0) (0,1), (1,0) (1,1) (0,1)
    let k = array<vec2<f32>, 6>(vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0));
    let uv = (vec2<f32>(cell) + k[v]) / seed.misc.y;
    let tile = (seed.cascade_to_tile * vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0)).xy;
    let at = seed.tile_to_cascade * vec4<f32>(tile, 0.0, 1.0);
    return vec4<f32>(tile, clamp((d - at.z) / seed.tile_to_cascade[2][2] + seed.misc.z, 0.0, 1.0), 1.0);
}

@fragment
fn fs_seed(@builtin(position) position: vec4<f32>) -> @builtin(frag_depth) f32 {
    let ndc = vec2<f32>(position.x / seed.misc.x * 2.0 - 1.0, 1.0 - position.y / seed.misc.x * 2.0);
    let at = seed.tile_to_cascade * vec4<f32>(ndc, 0.0, 1.0);
    let uv = vec2<f32>(at.x * 0.5 + 0.5, 0.5 - at.y * 0.5);
    if (any(uv < vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) {
        return 1.0;
    }
    // The farthest of the 3x3 cascade texels around: every static silhouette shrinks by one
    // cascade texel (a few millimetres near the camera), so its blocks never reach past the
    // caster's own edge. Static casters near the character are drawn into the tile at its own
    // resolution and give the edge back exactly; a farther one's penumbra is wider than the texel.
    let size = vec2<i32>(textureDimensions(static_depth));
    let centre = vec2<i32>(uv * seed.misc.y);
    var d = 0.0;
    for (var i = 0; i < 9; i = i + 1) {
        let c = clamp(centre + vec2<i32>(i % 3 - 1, i / 3 - 1), vec2<i32>(0), size - vec2<i32>(1));
        d = max(d, textureLoad(static_depth, c, 0));
    }
    if (d >= 1.0) {
        return 1.0;
    }
    // cascade depth = at.z + tile depth * (d cascade depth / d tile depth)
    return clamp((d - at.z) / seed.tile_to_cascade[2][2] + seed.misc.z, 0.0, 1.0);
}
";

/// A column-major 4x4 inverse (`m[column][row]`), or None for a singular one.
fn invert(m: &[[f32; 4]; 4]) -> Option<[[f32; 4]; 4]> {
    // rows of the augmented [M | I], M[r][c] = m[c][r]
    let mut a = [[0.0f64; 8]; 4];
    for r in 0..4 {
        for c in 0..4 {
            a[r][c] = m[c][r] as f64;
        }
        a[r][4 + r] = 1.0;
    }
    for col in 0..4 {
        let pivot = (col..4).max_by(|&x, &y| a[x][col].abs().total_cmp(&a[y][col].abs()))?;
        if a[pivot][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, pivot);
        let p = a[col][col];
        for v in a[col].iter_mut() {
            *v /= p;
        }
        for r in 0..4 {
            if r != col {
                let f = a[r][col];
                let pivot_row = a[col];
                for (v, pv) in a[r].iter_mut().zip(pivot_row) {
                    *v -= f * pv;
                }
            }
        }
    }
    let mut out = [[0.0f32; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            out[c][r] = a[r][4 + c] as f32;
        }
    }
    Some(out)
}

/// The direction toward the light of an orthographic light projection (its
/// depth grows away from the light).
pub fn light_dir_of(vp: &[[f32; 4]; 4]) -> [f32; 3] {
    normalize3([-vp[0][2], -vp[1][2], -vp[2][2]])
}

/// The seed of a tile from the cascade `cascade_vp` (of `cascade_size`
/// texels), or None when the tile is not wholly inside it.
pub fn seed_params(
    tile_vp: &[[f32; 4]; 4],
    tile_size: u32,
    cascade_vp: &[[f32; 4]; 4],
    cascade_size: u32,
) -> Option<SeedParams> {
    let m = crate::renderer::mat4_multiply(*cascade_vp, invert(tile_vp)?);
    // (the cascade texels under the tile's corners, in texels from the cascade's top left)
    let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
    for (x, y) in [(-1.0f32, -1.0f32), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
        let cx = m[0][0] * x + m[1][0] * y + m[3][0];
        let cy = m[0][1] * x + m[1][1] * y + m[3][1];
        if cx.abs() > 0.98 || cy.abs() > 0.98 {
            return None;
        }
        for (a, t) in [(0, 0.5 * cx + 0.5), (1, 0.5 - 0.5 * cy)] {
            lo[a] = lo[a].min(t * cascade_size as f32);
            hi[a] = hi[a].max(t * cascade_size as f32);
        }
    }
    let first = lo.map(|t| (t.floor() as u32).min(cascade_size - 1));
    let last = hi.map(|t| (t.floor() as u32).min(cascade_size - 1));
    let row_len = |v: [f32; 3]| dot3(v, v).sqrt();
    let cascade_texel =
        2.0 / row_len([cascade_vp[0][0], cascade_vp[1][0], cascade_vp[2][0]]) / cascade_size as f32;
    let tile_ndc_per_m = row_len([tile_vp[0][2], tile_vp[1][2], tile_vp[2][2]]);
    Some(SeedParams {
        tile_to_cascade: m,
        misc: [
            tile_size as f32,
            cascade_size as f32,
            2.0 * cascade_texel * tile_ndc_per_m,
            0.0,
        ],
        cascade_to_tile: invert(&m)?,
        cells: [
            first[0],
            first[1],
            last[0] - first[0] + 1,
            last[1] - first[1] + 1,
        ],
    })
}

/// A tile's projection as the scene shader samples it: drawn into the `res` texels at the layer's
/// corner (a viewport), its picture is that corner of the layer's `size`. x and y scale by
/// `k = res / size` toward the corner at uv (0, 0) (NDC x -1, y +1); depth is as drawn. The
/// shader's texels a metre (`0.5 |vp row 0| size`) are then the tile's own.
pub(crate) fn corner_vp(vp: &[[f32; 4]; 4], res: u32, size: u32) -> [[f32; 4]; 4] {
    let k = res as f32 / size.max(1) as f32;
    if k >= 1.0 {
        return *vp;
    }
    // ndc x' = k x + (k - 1) w, ndc y' = k y + (1 - k) w (orthographic: w = 1)
    let mut out = *vp;
    for column in &mut out {
        let w = column[3];
        column[0] = k * column[0] + (k - 1.0) * w;
        column[1] = k * column[1] + (1.0 - k) * w;
    }
    out
}

/// Renderer-side state.
#[derive(Default)]
pub(crate) struct CharacterShadows {
    /// Tiles in use (at most the capacity).
    pub(crate) active: u32,
    /// Tiles drawn this frame (the shadow pass's plans): the characters' draws take the tiles'
    /// pipelines only while one is. 0 while no character is within `range`, and then the tiles
    /// cost no GPU work: no pass, no lookup.
    pub(crate) assigned: u32,
    /// The texels a side of each tile drawn this frame (`TileFit::res`).
    pub(crate) drawn_sizes: Vec<u32>,
    /// Each tile's draws this frame: [moving casters, their triangles, still casters, theirs].
    pub(crate) drawn_load: Vec<[u32; 4]>,
    /// Each tile's figures this frame: triangles of [its own, others' full meshes, others' proxies].
    pub(crate) drawn_figures: Vec<[u32; 3]>,
    /// The cascade texels drawn as each tile's seed by cells this frame (0: the full-tile
    /// triangle, or no seed).
    pub(crate) seed_cells: Vec<u32>,
    /// Characters farther than this from the camera, in metres, get none.
    pub(crate) range: f32,
    /// This frame's poses drawn so far, by their offset in the joint buffer: who each is of.
    pub(crate) poses: Vec<(u32, FigureId)>,
    /// Last frame's fits, by character.
    pub(crate) fits: Vec<(FigureId, TileFit)>,
    /// The other figure each character's tile drew in full last frame: (character, figure).
    pub(crate) near: Vec<(FigureId, FigureId)>,
    /// The parameters last written to binding 7.
    pub(crate) written: Option<Params>,
    /// Characters whose tile has been dropped for too many casters (logged once each).
    pub(crate) overflow_logged: Vec<FigureId>,
    /// Scratch kept between frames: the frame's casters and one tile's caster uniforms.
    pub(crate) casters: Vec<Caster>,
    pub(crate) uniform_data: Vec<u8>,
}

/// A figure from one frame to the next. Its pose's offset in the joint buffer says who is who within
/// a frame only: it moves with every figure drawn before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FigureId {
    /// The key its pose is staged with, and how many poses before it this frame had the same one.
    Keyed(u64, u32),
    /// A pose without a key: its offset is all there is.
    Offset(u32),
}

/// What the tiles need to know of one shadow caster of the frame.
pub(crate) struct Caster {
    pub(crate) wmin: [f32; 3],
    pub(crate) wmax: [f32; 3],
    /// The character it belongs to (a skinned draw's pose offset), if any.
    pub(crate) character: Option<u32>,
    /// The figure's model it is a mesh of: the pose's offset (as `character`) and the model.
    pub(crate) figure: Option<(u32, u64)>,
    /// The figure's proxy, drawn in place of its other meshes or not at all.
    pub(crate) stand_in: bool,
    /// Drawn again every frame (characters, moving props). The rest is in the
    /// cascades' static cache, which seeds the tiles.
    pub(crate) dynamic: bool,
    /// Its triangles (the budget for static casters drawn into a tile).
    pub(crate) triangles: u32,
}

impl Caster {
    /// A caster no tile draws: a virtual model's stand-in mesh where its
    /// clusters cast instead (they come to the tiles through their own views).
    pub(crate) const NONE: Self = Self {
        wmin: [1.0; 3],
        wmax: [-1.0; 3],
        character: None,
        figure: None,
        stand_in: false,
        dynamic: false,
        triangles: 0,
    };
}

/// One tile to draw this frame: its parameters and its casters (indices into
/// the frame's caster list).
pub(crate) struct TilePlan {
    /// The texels a side it draws with, at the layer's corner (`TileFit::res`).
    pub(crate) res: u32,
    pub(crate) params: TileParams,
    pub(crate) casters: Vec<usize>,
    /// Triangles of [its own figure, other figures' full meshes, other figures' proxies].
    pub(crate) figures: [u32; 3],
}

/// How far two boxes are apart (0 where they meet).
fn box_gap(a: ([f32; 3], [f32; 3]), b: ([f32; 3], [f32; 3])) -> f32 {
    (0..3)
        .map(|k| (a.0[k] - b.1[k]).max(b.0[k] - a.1[k]).max(0.0).powi(2))
        .sum::<f32>()
        .sqrt()
}

/// The figures' models a proxy stands in for this frame: those with a proxy, casting, and with more
/// triangles than it. (A figure that casts no sun shadow has none here, and its proxy is not drawn.)
fn proxied_figures(casters: &[Caster]) -> Vec<(u32, u64)> {
    let mut load: Vec<((u32, u64), u64, u64)> = Vec::new();
    for c in casters.iter().filter(|c| c.stand_in) {
        let Some(figure) = c.figure else { continue };
        match load.iter_mut().find(|(k, _, _)| *k == figure) {
            Some((_, _, proxy)) => *proxy += u64::from(c.triangles),
            None => load.push((figure, 0, u64::from(c.triangles))),
        }
    }
    if load.is_empty() {
        return Vec::new();
    }
    for c in casters.iter().filter(|c| !c.stand_in) {
        if let Some((_, full, _)) = load.iter_mut().find(|(k, _, _)| c.figure == Some(*k)) {
            *full += u64::from(c.triangles);
        }
    }
    load.retain(|&(_, full, proxy)| full > proxy);
    load.into_iter().map(|(figure, _, _)| figure).collect()
}

impl CharacterShadows {
    /// A pose was packed at `offset` in the joint buffer (as bits), staged with `key` if it has one.
    pub(crate) fn note_pose(&mut self, offset: u32, key: Option<u64>) {
        let Some(key) = key.filter(|_| self.active > 0) else {
            return;
        };
        let same = |(_, id): &&(u32, FigureId)| matches!(id, FigureId::Keyed(k, _) if *k == key);
        let before = self.poses.iter().filter(same).count() as u32;
        self.poses.push((offset, FigureId::Keyed(key, before)));
    }

    /// Who the pose at `offset` is of.
    fn figure_id(&self, offset: u32) -> FigureId {
        (self.poses.iter().find(|(at, _)| *at == offset))
            .map_or(FigureId::Offset(offset), |&(_, id)| id)
    }

    /// No tile this frame, and nothing in one.
    pub(crate) fn draw_none(&mut self) {
        self.assigned = 0;
        self.drawn_sizes.clear();
        self.drawn_load.clear();
        self.drawn_figures.clear();
        self.seed_cells.clear();
    }

    /// Pick the nearest characters within `range` (up to the active count), fit
    /// their tiles and gather each tile's casters: every caster whose bounds
    /// meet the tile's volume, taken from the whole frame's list (before the
    /// cascades' culling, which may have dropped a hood or a prop from the near
    /// cascade). A tile whose casters overflow `TILE_MAX_CASTERS` is left out.
    ///
    /// A character the camera does not see gets no tile: its own surfaces are a tile's only
    /// receivers. It still casts into the others'. In a tile every other figure with a proxy is
    /// drawn from it, but for the nearest one by the part in view ([`NEAR_FIGURE`]).
    pub(crate) fn plan(
        &mut self,
        casters: &[Caster],
        light_dir: [f32; 3],
        camera_pos: [f32; 3],
        camera_vp: Option<&[[f32; 4]; 4]>,
        size: u32,
        pixels_per_m_at_1m: Option<f32>,
    ) -> Vec<TilePlan> {
        if self.active == 0 {
            self.fits.clear();
            self.near.clear();
            return Vec::new();
        }
        let full_tiles = FULL_TILES.load(Ordering::Relaxed);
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
        let proxied = match full_tiles {
            true => Vec::new(),
            false => proxied_figures(casters),
        };
        // (the figures that can be a tile's near one: any size, in range or not)
        let others: Vec<_> = characters
            .iter()
            .filter(|(key, _, _)| proxied.iter().any(|(figure, _)| figure == key))
            .copied()
            .collect();
        let distance2 = |lo: &[f32; 3], hi: &[f32; 3]| {
            (0..3)
                .map(|a| {
                    let d = camera_pos[a] - camera_pos[a].clamp(lo[a], hi[a]);
                    d * d
                })
                .sum::<f32>()
        };
        let range2 = self.range * self.range;
        // people, not hens and doves: a skinned thing smaller than this keeps the
        // cascades' shadow and leaves the tile to a person
        characters.retain(|(_, lo, hi)| {
            distance2(lo, hi) <= range2
                && (0..3).map(|a| hi[a] - lo[a]).fold(0.0f32, f32::max) >= MIN_CHARACTER
        });
        characters.sort_by(|a, b| distance2(&a.1, &a.2).total_cmp(&distance2(&b.1, &b.2)));
        let mut fits = Vec::with_capacity(characters.len());
        let mut near_figures = Vec::new();
        let mut plans = Vec::with_capacity(self.active as usize);
        let mut taken = 0;
        for (key, lo, hi) in characters {
            let id = self.figure_id(key);
            let previous = self.fits.iter().find(|(k, _)| *k == id).map(|(_, f)| f);
            // Fitted to the part of the character the camera sees.
            let mut seen = match camera_vp {
                Some(vp) if taken < self.active => visible_corners(lo, hi, vp),
                _ => Vec::new(),
            };
            if seen.is_empty() && (camera_vp.is_none() || full_tiles) {
                seen.extend(box_corners(lo, hi));
            }
            if seen.is_empty() || taken == self.active {
                // (its fit is kept: it takes up the same texels when it is back)
                fits.extend(previous.map(|&fit| (id, fit)));
                continue;
            }
            taken += 1;
            let fit_at = |res: u32| fit_points(light_dir, &seen, res, previous);
            let mut fit = fit_at(size);
            // The tile's texels for the pixels its width spans at the character's nearest point.
            if let Some(at_1m) = pixels_per_m_at_1m {
                let pixels = 2.0 * fit.radius * at_1m / distance2(&lo, &hi).sqrt().max(0.1);
                let res = tile_resolution(pixels, size, previous.map(|p| p.res));
                if res != size {
                    fit = fit_at(res);
                }
            }
            let planes = crate::scene::extract_frustum_planes(&fit.vp);
            // (static casters near the character, nearest first, within the triangle budget)
            let gap = |c: &Caster| box_gap((lo, hi), (c.wmin, c.wmax));
            let mut near_static: Vec<(f32, usize)> = casters
                .iter()
                .enumerate()
                .filter(|(_, c)| {
                    !c.dynamic
                        && c.wmin[0] <= c.wmax[0]
                        && gap(c) <= NEAR_STATIC_REACH
                        && !crate::scene::aabb_outside_frustum(&planes, c.wmin, c.wmax)
                })
                .map(|(i, c)| (gap(c), i))
                .collect();
            near_static.sort_by(|a, b| a.0.total_cmp(&b.0));
            // The one other figure drawn in full though it has a proxy.
            let seen_box = seen
                .iter()
                .fold(([f32::MAX; 3], [f32::MIN; 3]), |(lo, hi), p| {
                    (
                        std::array::from_fn(|a| lo[a].min(p[a])),
                        std::array::from_fn(|a| hi[a].max(p[a])),
                    )
                });
            let near = others
                .iter()
                .filter(|(k, lo, hi)| {
                    *k != key && !crate::scene::aabb_outside_frustum(&planes, *lo, *hi)
                })
                .map(|&(k, lo, hi)| {
                    let held = self.near.contains(&(id, self.figure_id(k)));
                    let hold = if held { NEAR_FIGURE_HOLD } else { 0.0 };
                    (box_gap(seen_box, (lo, hi)) - hold, k)
                })
                .filter(|(gap, _)| *gap <= NEAR_FIGURE)
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .map(|(_, k)| k);
            near_figures.extend(near.map(|k| (id, self.figure_id(k))));
            // Full meshes or proxy, never both; its own figure never by proxy.
            let as_drawn = |c: &Caster| {
                let by_proxy = c.figure.is_some_and(|figure| {
                    figure.0 != key && near != Some(figure.0) && proxied.contains(&figure)
                });
                c.stand_in == by_proxy
            };
            let mut budget = NEAR_STATIC_TRIANGLES;
            let mut tile_casters: Vec<usize> = casters
                .iter()
                .enumerate()
                .filter(|(_, c)| {
                    c.dynamic
                        && as_drawn(c)
                        && (c.wmin[0] > c.wmax[0]
                            || !crate::scene::aabb_outside_frustum(&planes, c.wmin, c.wmax))
                })
                .map(|(i, _)| i)
                .collect();
            for (_, i) in near_static {
                if casters[i].triangles <= budget {
                    budget -= casters[i].triangles;
                    tile_casters.push(i);
                }
            }
            let mut figures = [0u32; 3];
            for c in tile_casters.iter().map(|&i| &casters[i]) {
                if let Some((figure, _)) = c.figure {
                    let kind = match (figure == key, c.stand_in) {
                        (true, _) => 0,
                        (false, false) => 1,
                        (false, true) => 2,
                    };
                    figures[kind] = figures[kind].saturating_add(c.triangles);
                }
            }
            fits.push((id, fit));
            if tile_casters.len() <= TILE_MAX_CASTERS {
                plans.push(TilePlan {
                    res: fit.res,
                    params: tile_params(&fit, lo, hi),
                    casters: tile_casters,
                    figures,
                });
            } else if !self.overflow_logged.contains(&id) {
                // its receivers fall back to the cascades: say why, once per character
                self.overflow_logged.push(id);
                log::warn!(
                    "character shadows: a character's tile has {} casters (at most {TILE_MAX_CASTERS}); \
                     it keeps the cascades' shadow while it has more",
                    tile_casters.len()
                );
            }
        }
        self.fits = fits;
        self.near = near_figures;
        plans
    }
}

/// Binding 7's contents for this frame's tiles. `temporal`: the frame is
/// resolved by temporal AA, so the filter's noise may move on each frame (without
/// it the noise stays put, and a still picture does not turn to grain).
pub(crate) fn params_for(plans: &[TilePlan], temporal: bool, size: u32) -> Params {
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
        slot.vp = corner_vp(&plan.params.vp, plan.res, size);
    }
    params
}

impl CharacterShadowGpu {
    /// The bytes of the tiles' buffers (`BLOOM_MEM_STATS`); their layers are the cascade array's.
    pub(crate) fn buffer_bytes(&self) -> u64 {
        self.params_buffer.size() + self.caster_uniforms.size() + self.seed_uniforms.size()
    }

    pub(crate) fn new(
        device: &gpu::Device,
        depth_texture: &gpu::Texture,
        tiles: u32,
        uniform_layout: &gpu::BindGroupLayout,
        static_depth_views: &[gpu::TextureView],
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
        let seed_uniforms = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("character_shadow_seed_uniforms"),
            size: SEED_STRIDE * tiles.max(1) as u64,
            usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let seed_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("character_shadow_seed_layout"),
            entries: &[
                gpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: gpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Depth,
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: gpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: gpu::BindingType::Buffer {
                        ty: gpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: std::num::NonZeroU64::new(
                            std::mem::size_of::<SeedParams>() as u64,
                        ),
                    },
                    count: None,
                },
            ],
        });
        let seed_bind_groups = static_depth_views
            .iter()
            .map(|view| {
                device.create_bind_group(&gpu::BindGroupDescriptor {
                    label: Some("character_shadow_seed_bg"),
                    layout: &seed_layout,
                    entries: &[
                        gpu::BindGroupEntry {
                            binding: 0,
                            resource: gpu::BindingResource::TextureView(view),
                        },
                        gpu::BindGroupEntry {
                            binding: 1,
                            resource: gpu::BindingResource::Buffer(gpu::BufferBinding {
                                buffer: &seed_uniforms,
                                offset: 0,
                                size: std::num::NonZeroU64::new(
                                    std::mem::size_of::<SeedParams>() as u64
                                ),
                            }),
                        },
                    ],
                })
            })
            .collect();
        let shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("character_shadow_seed_shader"),
            source: gpu::ShaderSource::Wgsl(SEED_SHADER.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("character_shadow_seed_pipeline_layout"),
            bind_group_layouts: &[Some(&seed_layout)],
            immediate_size: 0,
        });
        let seed_pipeline = device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
            label: Some("character_shadow_seed_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: gpu::VertexState {
                module: &shader,
                entry_point: Some("vs_seed"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(gpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_seed"),
                targets: &[],
                compilation_options: Default::default(),
            }),
            primitive: gpu::PrimitiveState::default(),
            depth_stencil: Some(gpu::DepthStencilState {
                format: gpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(gpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: gpu::DepthBiasState::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let seed_cells_pipeline = device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
            label: Some("character_shadow_seed_cells_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: gpu::VertexState {
                module: &shader,
                entry_point: Some("vs_cells"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: gpu::PrimitiveState::default(),
            depth_stencil: Some(gpu::DepthStencilState {
                format: gpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(gpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: gpu::DepthBiasState::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        Self {
            tile_views,
            params_buffer,
            caster_uniforms,
            caster_bind_group,
            seed_pipeline,
            seed_cells_pipeline,
            seed_uniforms,
            seed_bind_groups,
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

/// The scene shader with the tiles, for characters' pipelines: the helper
/// (binding 7 and the tile lookup) just before `sample_shadow`, and the
/// lookup at its head.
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
#[path = "character_shadow_plan_tests.rs"]
mod plan_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// A camera at `eye` looking at `at` with a vertical field of `fov` degrees, square.
    fn camera(eye: [f32; 3], at: [f32; 3], fov: f32) -> [[f32; 4]; 4] {
        let view = crate::renderer::mat4_look_at(eye, at, [0.0, 1.0, 0.0]);
        let proj = crate::renderer::mat4_perspective(fov.to_radians(), 1.0, 0.05, 100.0);
        crate::renderer::mat4_multiply(proj, view)
    }

    fn extent(points: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
        points
            .iter()
            .fold(([f32::MAX; 3], [f32::MIN; 3]), |(lo, hi), p| {
                (
                    std::array::from_fn(|a| lo[a].min(p[a])),
                    std::array::from_fn(|a| hi[a].max(p[a])),
                )
            })
    }

    #[test]
    fn a_close_up_sees_a_small_part_of_a_character() {
        let (lo, hi) = ([-0.25, 0.0, -0.2], [0.25, 1.7, 0.0]);
        // From 0.8 m in front of the face, 8 degrees: about 11 cm across at the face.
        let vp = camera([0.0, 1.57, 0.8], [0.0, 1.57, 0.0], 8.0);
        let (min, max) = extent(&visible_corners(lo, hi, &vp));
        assert!(
            max[1] - min[1] < 0.2 && max[0] - min[0] < 0.2,
            "{min:?} {max:?}"
        );
        assert!(min[1] > 1.4 && max[1] < 1.75, "{min:?} {max:?}");
        // and its tile's texel is a fraction of the whole character's
        let sun = [-0.9, 0.3, 0.6];
        let whole = fit_tile(sun, lo, hi, 2048, None);
        let seen = fit_points(sun, &visible_corners(lo, hi, &vp), 2048, None);
        assert!(
            seen.texel < 0.4 * whole.texel,
            "{} against {}",
            seen.texel,
            whole.texel
        );
    }

    #[test]
    fn a_whole_character_in_view_and_one_out_of_it() {
        let (lo, hi) = ([-0.25, 0.0, -0.2], [0.25, 1.7, 0.0]);
        let vp = camera([0.0, 0.85, 6.0], [0.0, 0.85, 0.0], 40.0);
        let (min, max) = extent(&visible_corners(lo, hi, &vp));
        for a in 0..3 {
            assert!(
                (min[a] - lo[a]).abs() < 1e-4 && (max[a] - hi[a]).abs() < 1e-4,
                "{min:?} {max:?}"
            );
        }
        // the same fit as from the box
        let sun = [-0.9, 0.3, 0.6];
        let from_box = fit_tile(sun, lo, hi, 2048, None);
        let from_points = fit_points(sun, &visible_corners(lo, hi, &vp), 2048, None);
        assert_eq!(from_box.radius, from_points.radius);
        let behind = camera([0.0, 0.85, 6.0], [0.0, 0.85, 12.0], 40.0);
        assert!(visible_corners(lo, hi, &behind).is_empty());
        // the camera inside the box, looking out through its side
        let inside = camera([0.0, 1.0, -0.1], [0.0, 1.0, 5.0], 40.0);
        let (min, max) = extent(&visible_corners(lo, hi, &inside));
        assert!(
            max[2] <= hi[2] + 1e-4 && min[2] >= -0.1 - 1e-3,
            "{min:?} {max:?}"
        );
    }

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
        // a moving caster 30 m toward the sun is still inside the depth range
        let up: [f32; 3] =
            std::array::from_fn(|c| 0.5 * (lo[c] + hi[c]) + normalize3(sun)[c] * 30.0);
        assert!((0.0..=1.0).contains(&apply(&fit.vp, up)[2]));
    }

    #[test]
    fn a_seed_maps_tile_texels_to_the_cascade_and_depths_through_it() {
        // a cascade 40 m across and a tile 1.3 m across, both from the same light
        let sun = [0.4f32, 0.8, 0.3];
        let cascade = fit_tile(sun, [-20.0, -2.0, -20.0], [20.0, 6.0, 20.0], 2048, None);
        let tile = fit_tile(
            light_dir_of(&cascade.vp),
            [-0.3, 0.0, -0.2],
            [0.3, 1.75, 0.2],
            2048,
            None,
        );
        let seed = seed_params(&tile.vp, 2048, &cascade.vp, 2048).expect("inside");
        let m = seed.tile_to_cascade;
        // no depth-to-xy coupling: one light direction
        assert!(m[2][0].abs() < 1e-4 && m[2][1].abs() < 1e-4, "{m:?}");
        // a world point lands where both projections put it, depth included
        for p in [[0.1f32, 1.2, 0.05], [-0.2, 0.3, 0.1], [0.0, 2.5, 0.0]] {
            let t = apply(&tile.vp, p);
            let c = apply(&cascade.vp, p);
            let via = apply(&m, t);
            for k in 0..3 {
                assert!((via[k] - c[k]).abs() < 1e-4, "{p:?}: {via:?} vs {c:?}");
            }
            // the seed's inverse: tile depth from cascade depth
            let at = apply(&m, [t[0], t[1], 0.0]);
            assert!(((c[2] - at[2]) / m[2][2] - t[2]).abs() < 1e-4);
        }
        // the push is two cascade texels, in tile depth
        let tile_ndc_per_m = (0..3)
            .map(|k| tile.vp[k][2] * tile.vp[k][2])
            .sum::<f32>()
            .sqrt();
        assert!((seed.misc[2] / tile_ndc_per_m - 2.0 * cascade.texel).abs() < 1e-5);
        // a tile outside the cascade has no seed
        let far = fit_tile(
            light_dir_of(&cascade.vp),
            [60.0, 0.0, 60.0],
            [60.6, 1.75, 60.4],
            2048,
            None,
        );
        assert!(seed_params(&far.vp, 2048, &cascade.vp, 2048).is_none());
    }

    #[test]
    fn a_seed_by_cells_covers_the_tile_with_its_cascade_texels() {
        let sun = [0.4f32, 0.8, 0.3];
        let cascade = fit_tile(sun, [-20.0, -2.0, -20.0], [20.0, 6.0, 20.0], 2048, None);
        let tile = fit_tile(
            light_dir_of(&cascade.vp),
            [-0.3, 0.0, -0.2],
            [0.3, 1.75, 0.2],
            2048,
            None,
        );
        let seed = seed_params(&tile.vp, 2048, &cascade.vp, 2048).expect("inside");
        let [x0, y0, w, h] = seed.cells;
        // the inverse takes the cascade's NDC back to the tile's
        for t in [[-1.0f32, -1.0, 0.0], [1.0, 0.3, 0.0], [0.2, 1.0, 0.0]] {
            let back = apply(&seed.cascade_to_tile, apply(&seed.tile_to_cascade, t));
            assert!((back[0] - t[0]).abs() < 1e-3 && (back[1] - t[1]).abs() < 1e-3);
        }
        // every tile texel's cascade texel (fs_seed's `centre`) is one of the cells
        for (x, y) in [
            (0.5f32, 0.5f32),
            (2047.5, 0.5),
            (0.5, 2047.5),
            (2047.5, 2047.5),
            (1024.0, 700.0),
        ] {
            let ndc = [x / 2048.0 * 2.0 - 1.0, 1.0 - y / 2048.0 * 2.0, 0.0];
            let at = apply(&seed.tile_to_cascade, ndc);
            let cx = ((at[0] * 0.5 + 0.5) * 2048.0).floor() as u32;
            let cy = ((0.5 - at[1] * 0.5) * 2048.0).floor() as u32;
            assert!(
                (x0..x0 + w).contains(&cx) && (y0..y0 + h).contains(&cy),
                "{cx},{cy} {:?}",
                seed.cells
            );
        }
        // a 1.4 m tile in a 40 m cascade: about 70 cells a side, far fewer than its texels
        assert!(w < 120 && h < 120, "{:?}", seed.cells);
        assert_eq!(seed.cell_instances(2048), w * h);
        // texels about the size of the cells: the full-tile triangle
        assert_eq!(seed.cell_instances(w.max(h) * 2), 0);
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

    #[test]
    fn a_tile_takes_the_texels_its_character_spans_on_screen() {
        // a face filling the picture: the whole layer, and near it too
        assert_eq!(tile_resolution(1800.0, 2048, None), 2048);
        assert_eq!(tile_resolution(1300.0, 2048, None), 2048);
        // a character across a street: a corner
        assert_eq!(tile_resolution(700.0, 2048, None), 1024);
        // never below 512, never above the layer
        assert_eq!(tile_resolution(10.0, 2048, None), 512);
        assert_eq!(tile_resolution(10.0, 256, None), 256);
        // grows at once
        assert_eq!(tile_resolution(900.0, 2048, Some(1024)), 1280);
        // shrinks only a quarter below
        assert_eq!(tile_resolution(800.0, 2048, Some(1280)), 1280);
        assert_eq!(tile_resolution(500.0, 2048, Some(1280)), 768);
    }

    #[test]
    fn the_shader_finds_a_corner_tile_where_it_was_drawn() {
        let fit = fit_tile(
            [0.3, 0.8, 0.5],
            [-0.3, 0.0, -0.2],
            [0.3, 1.8, 0.2],
            1024,
            None,
        );
        let vp = corner_vp(&fit.vp, 1024, 2048);
        // a point at the tile's NDC (x, y): drawn in the viewport at pixel ((x+1)/2, (1-y)/2) * 1024
        let apply = |m: &[[f32; 4]; 4], p: [f32; 3]| -> [f32; 3] {
            std::array::from_fn(|r| (0..3).map(|c| m[c][r] * p[c]).sum::<f32>() + m[3][r])
        };
        for p in [[0.0, 1.0, 0.0], [0.25, 0.2, -0.1], [-0.2, 1.7, 0.15]] {
            let tile = apply(&fit.vp, p);
            let layer = apply(&vp, p);
            let drawn = [
                (tile[0] + 1.0) * 0.5 * 1024.0,
                (1.0 - tile[1]) * 0.5 * 1024.0,
            ];
            let sampled = [
                (layer[0] * 0.5 + 0.5) * 2048.0,
                (0.5 - layer[1] * 0.5) * 2048.0,
            ];
            for a in 0..2 {
                assert!(
                    (drawn[a] - sampled[a]).abs() < 1e-2,
                    "{p:?}: {drawn:?} vs {sampled:?}"
                );
            }
            assert!((tile[2] - layer[2]).abs() < 1e-6);
        }
        // the full layer is left as it was
        assert_eq!(corner_vp(&fit.vp, 2048, 2048), fit.vp);
    }
}
