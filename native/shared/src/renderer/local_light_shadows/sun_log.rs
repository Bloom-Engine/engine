//! The sun's part of `BLOOM_SHADOW_FACELOG="node:<handle>"` (or `"model:<handle>"`):
//! once a shadow pass, a line on where the sun's shadow of the followed caster's
//! surface comes from, printed when it differs from the last one printed.
//!
//! ```text
//! bloom: shadow facelog: frame 812 sun on node 42: bounds [..] - [..], view depth 0.61-0.95 m;
//!   cascade 0 (split 6.3 m, texel 6.1 mm, receiver offset 9.2 mm, bias 6.1 mm, filter penumbra,
//!   cache kept; casts 3 draws, 21040 triangles, moving); tile 0 (texel 0.9 mm, half-width 0.38 m,
//!   212 casters, 14 of them its own, 160214 triangles (figures: its own 88120, others in full 0,
//!   others by proxy 15210), seed cascade 0, drawn every frame)
//! ```
//!
//! What it reports is the shader's own choice (shaders/core.rs `sample_shadow`,
//! shaders/common/character_shadows.wgsl) worked out on the CPU for the middle of
//! the caster's bounds: the cascade its view depth selects (with the depth range
//! of the whole bounds, and whether it is in the dither band to the next one),
//! that cascade's texel there, the receiver's normal offset and depth bias (both
//! sized from the cascade's split, as the shader sizes them), the filter, whether
//! the cascade's static cache was drawn again this frame, and what the caster
//! itself puts into it. Then the character tile whose receiver bounds hold that
//! middle, or why there is none for it.
//!
//! Unset or following a point, [`wanted`] is false and the shadow pass does
//! nothing more. The lines count toward the face log's [`MAX_LINES`].

use super::super::{CasterNames, ShadowDrawEntry};
use super::{caster_bounds, config, emit, Named, Target, MAX_LINES};
use crate::character_shadows::{TileParams, MIN_CHARACTER};
use crate::shadows::NUM_CASCADES;
use std::sync::Mutex;

/// One character tile drawn this frame.
pub(crate) struct Tile {
    pub params: TileParams,
    pub casters: usize,
    /// How many of them are the followed caster's own draws.
    pub own: usize,
    /// The cascade whose static depth seeded it.
    pub seed: Option<usize>,
    /// The triangles of its casters (ordinary ones; virtual clusters are not counted).
    pub triangles: u64,
    /// Those of figures (`TilePlan::figures`).
    pub figures: [u32; 3],
}

/// What the cascade's static cache did this frame.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum CacheWork {
    /// Its static casters were drawn again.
    Redrawn,
    /// It was kept as it was.
    Kept,
    /// It was stale but held for a later frame (staggered cascades).
    Held,
}

/// The shadow pass's state for the line.
pub(crate) struct SunFrame<'a> {
    pub frame: u64,
    pub nodes: &'a [ShadowDrawEntry],
    pub names: &'a CasterNames<'a>,
    pub cascade_indices: &'a [Vec<usize>; NUM_CASCADES],
    pub cache: [CacheWork; NUM_CASCADES],
    pub light_vps: &'a [[[f32; 4]; 4]; NUM_CASCADES],
    /// The far edge of each cascade, view depth in metres.
    pub splits: [f32; NUM_CASCADES],
    pub map_size: u32,
    pub view: [[f32; 4]; 4],
    pub camera_pos: [f32; 3],
    /// The sun's angular size (the penumbra filter), 0 for none.
    pub light_size: f32,
    /// The four-tap tent filter (`setShadowFilter4Tap`).
    pub tent4: bool,
    /// A portrait shadow range is set: cascade 0's detailed surfaces take a
    /// Poisson disc four texels wide.
    pub portrait: bool,
    /// The character tiles drawn this frame; `None` where none are reserved.
    pub tiles: Option<&'a [Tile]>,
    /// The tiles in use, and the reach of a character from the camera.
    pub tiles_active: u32,
    pub tile_range: f32,
}

struct State {
    last: String,
    lines: u32,
}

static STATE: Mutex<State> = Mutex::new(State {
    last: String::new(),
    lines: 0,
});

/// A node or model is followed: the shadow pass gathers a [`SunFrame`].
pub(crate) fn wanted() -> bool {
    config().is_some_and(|config| !matches!(config.target, Target::Point(_)))
}

/// The followed caster's line for this frame, if it differs from the last.
pub(crate) fn log(sun: &SunFrame<'_>) {
    let Some(config) = config() else { return };
    if !(config.from..=config.to).contains(&sun.frame) {
        return;
    }
    let Ok(mut state) = STATE.lock() else { return };
    if state.lines >= MAX_LINES {
        return;
    }
    let line = describe(config.target, sun);
    #[cfg(test)]
    CAPTURED.with_borrow_mut(|lines| lines.push(line.clone()));
    if line != state.last {
        emit(&mut state.lines, format_args!("frame {} {line}", sun.frame));
        state.last = line;
    }
}

/// What each cascade's static cache does this frame, before the cascades are
/// recorded: the test of `shadow_cascades.rs`'s `record` (a cascade whose cache
/// holds only the clear and has still nothing to draw counts as redrawn here).
pub(crate) fn cache_work(
    sm: &crate::shadows::ShadowMap,
    force_all: bool,
    sigs: &[u64; NUM_CASCADES],
    stagger_skip: &[bool; NUM_CASCADES],
    far: Option<usize>,
    far_due: bool,
) -> [CacheWork; NUM_CASCADES] {
    std::array::from_fn(|cascade| {
        let vp_changed = sm
            .rendered_light_vps
            .is_none_or(|vps| vps[cascade] != sm.light_vps[cascade]);
        let stale = if far == Some(cascade) {
            far_due
        } else {
            force_all || vp_changed || sm.rendered_cascade_sig[cascade] != sigs[cascade]
        };
        match (stale, stagger_skip[cascade]) {
            (false, _) => CacheWork::Kept,
            (true, true) => CacheWork::Held,
            (true, false) => CacheWork::Redrawn,
        }
    })
}

#[cfg(test)]
thread_local! {
    /// Every line described on this thread, printed or not (the tests read them).
    static CAPTURED: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The frame's character tiles as the log reads them; `caster` the caster at an index of the
/// tiles' lists.
pub(crate) fn tiles<'a>(
    plans: &[crate::character_shadows::TilePlan],
    seeds: &[Option<(usize, u32)>],
    caster: impl Fn(usize) -> &'a ShadowDrawEntry,
) -> Vec<Tile> {
    let target = config().map(|config| config.target);
    plans
        .iter()
        .zip(seeds)
        .map(|(plan, &seed)| Tile {
            params: plan.params,
            casters: plan.casters.len(),
            own: plan
                .casters
                .iter()
                .filter(|&&index| target.is_some_and(|t| t.is(caster(index).origin)))
                .count(),
            seed: seed.map(|(cascade, _)| cascade),
            triangles: plan
                .casters
                .iter()
                .map(|&index| u64::from(caster(index).index_count / 3))
                .sum(),
            figures: plan.figures,
        })
        .collect()
}

fn transform(m: &[[f32; 4]; 4], p: [f32; 3]) -> [f32; 4] {
    std::array::from_fn(|r| m[0][r] * p[0] + m[1][r] * p[1] + m[2][r] * p[2] + m[3][r])
}

/// The cascade the shader selects at a view depth.
fn cascade_at(depth: f32, splits: &[f32; NUM_CASCADES]) -> usize {
    splits[..NUM_CASCADES - 1]
        .iter()
        .position(|&split| depth <= split)
        .unwrap_or(NUM_CASCADES - 1)
}

/// A cascade's texel at the receiver, in metres: one over its texels per metre
/// across the map (as `sample_cascade_penumbra` measures it).
fn texel_of(vp: &[[f32; 4]; 4], map_size: u32) -> f32 {
    let uv_per_m = 0.5 * (vp[0][0].powi(2) + vp[1][0].powi(2) + vp[2][0].powi(2)).sqrt();
    1.0 / (uv_per_m * map_size as f32).max(1e-12)
}

fn mm(metres: f32) -> String {
    format!("{:.1} mm", metres * 1000.0)
}

fn describe(target: Target, sun: &SunFrame<'_>) -> String {
    let name = match target {
        Target::Node(bits) => format!("node {}", f64::from_bits(bits)),
        Target::Model(bits) => format!("model {}", f64::from_bits(bits)),
        Target::Point(_) => unreachable!("wanted() leaves points out"),
    };
    let Some((lo, hi)) = caster_bounds(target, sun.nodes) else {
        return format!("sun on {name}: not among this frame's shadow casters");
    };
    let mid: [f32; 3] = std::array::from_fn(|a| 0.5 * (lo[a] + hi[a]));
    let depth = |p: [f32; 3]| (-transform(&sun.view, p)[2]).max(0.0);
    let (near, far) = (0..8).fold((f32::MAX, 0.0f32), |(near, far), corner| {
        let d = depth(std::array::from_fn(|a| {
            if corner >> a & 1 == 1 {
                hi[a]
            } else {
                lo[a]
            }
        }));
        (near.min(d), far.max(d))
    });
    let mid_depth = depth(mid);
    let cascade = cascade_at(mid_depth, &sun.splits);
    let mut out = format!(
        "sun on {name}: bounds {lo:.3?} - {hi:.3?}, view depth {near:.2}-{far:.2} m (middle {mid_depth:.2})"
    );
    let unbounded = sun
        .nodes
        .iter()
        .filter(|entry| target.is(entry.origin) && entry.wmin[0] > entry.wmax[0])
        .count();
    if unbounded > 0 {
        out += &format!(" ({unbounded} draws without bounds: their origins taken)");
    }
    let (first, last) = (cascade_at(near, &sun.splits), cascade_at(far, &sun.splits));
    if first != last {
        out += &format!(", spans cascades {first}-{last}");
    }
    // the shader's offset and bias are sized from the split, as if the
    // cascade's half-width were its split distance
    let fit_r = sun.splits[cascade];
    let assumed = 2.0 * fit_r / sun.map_size as f32;
    let filter = if cascade == 0 && sun.portrait {
        "portrait Poisson 16 taps at 4 texels"
    } else if sun.tent4 {
        "tent 4 taps"
    } else if sun.light_size > 0.0 {
        "penumbra"
    } else {
        "Poisson 16 taps at 1 texel"
    };
    let cache = match sun.cache[cascade] {
        CacheWork::Redrawn => "redrawn",
        CacheWork::Kept => "kept",
        CacheWork::Held => "stale, held",
    };
    out += &format!(
        "; cascade {cascade} (split {fit_r:.2} m, texel {}, receiver offset {}, bias {}, filter {filter}, cache {cache}",
        mm(texel_of(&sun.light_vps[cascade], sun.map_size)),
        mm(1.5 * assumed),
        mm(assumed),
    );
    let lower = if cascade + 1 < NUM_CASCADES {
        if cascade == 0 {
            0.0
        } else {
            sun.splits[cascade - 1]
        }
    } else {
        f32::MAX
    };
    if cascade + 1 < NUM_CASCADES && sun.splits[cascade] - mid_depth < 0.1 * (fit_r - lower) {
        out += &format!(", in the dither band to cascade {}", cascade + 1);
    }
    let own: Vec<&ShadowDrawEntry> = sun.cascade_indices[cascade]
        .iter()
        .map(|&index| &sun.nodes[index])
        .filter(|entry| target.is(entry.origin))
        .collect();
    let moving = own.iter().filter(|entry| entry.dynamic).count();
    out += &format!(
        "; casts {} draws, {} triangles, {moving} moving)",
        own.len(),
        own.iter().map(|entry| entry.index_count / 3).sum::<u32>(),
    );
    out += &tile_part(target, sun, mid);
    if let Some(entry) = own.first() {
        out += &format!("; first draw {}", Named(entry.origin, sun.names));
    }
    out
}

/// The character tile over the caster's middle, or why there is none.
fn tile_part(target: Target, sun: &SunFrame<'_>, mid: [f32; 3]) -> String {
    let Some(tiles) = sun.tiles else {
        return "; no character tiles (none reserved)".into();
    };
    let inside = |tile: &&Tile| {
        let p = &tile.params;
        (0..3).all(|a| mid[a] >= p.lo[a] - p.hi[3] && mid[a] <= p.hi[a] + p.hi[3])
    };
    if let Some((index, tile)) = tiles.iter().enumerate().find(|(_, tile)| inside(tile)) {
        let half = 1.0
            / (tile.params.vp[0][0].powi(2)
                + tile.params.vp[1][0].powi(2)
                + tile.params.vp[2][0].powi(2))
            .sqrt();
        let seed = tile
            .seed
            .map_or("none".to_string(), |cascade| format!("cascade {cascade}"));
        return format!(
            "; tile {index} (texel {}, half-width {half:.3} m, {} casters, {} of them its own, {} triangles (figures: its own {}, others in full {}, others by proxy {}), seed {seed}, drawn every frame)",
            mm(tile.params.lo[3]),
            tile.casters,
            tile.own,
            tile.triangles,
            tile.figures[0],
            tile.figures[1],
            tile.figures[2],
        );
    }
    if sun.tiles_active == 0 {
        return "; no tile (character tiles reserved, none in use)".into();
    }
    // the characters the caster's skinned draws belong to, by pose
    let keys: Vec<u32> = sun
        .nodes
        .iter()
        .filter(|entry| target.is(entry.origin) && entry.skinned && entry.wmin[0] <= entry.wmax[0])
        .map(|entry| entry.joint_offset.to_bits())
        .collect();
    let Some(&key) = keys.first() else {
        return "; no tile (it has no skinned draw, and no tile's receiver bounds hold it)".into();
    };
    let (lo, hi) = sun
        .nodes
        .iter()
        .filter(|entry| {
            entry.skinned && entry.joint_offset.to_bits() == key && entry.wmin[0] <= entry.wmax[0]
        })
        .fold(([f32::MAX; 3], [f32::MIN; 3]), |(lo, hi), entry| {
            (
                std::array::from_fn(|a| lo[a].min(entry.wmin[a])),
                std::array::from_fn(|a| hi[a].max(entry.wmax[a])),
            )
        });
    let extent = (0..3).map(|a| hi[a] - lo[a]).fold(0.0f32, f32::max);
    let distance = (0..3)
        .map(|a| (sun.camera_pos[a] - sun.camera_pos[a].clamp(lo[a], hi[a])).powi(2))
        .sum::<f32>()
        .sqrt();
    let why = if extent < MIN_CHARACTER {
        format!("its character's bounds are {extent:.2} m across, under the {MIN_CHARACTER} m a tile needs")
    } else if distance > sun.tile_range {
        format!(
            "its character is {distance:.1} m away, past the tiles' {:.1} m",
            sun.tile_range
        )
    } else {
        format!(
            "its character ({extent:.2} m, {distance:.1} m away) is out of the picture, not among the {} nearest in it, or has too many casters",
            sun.tiles_active
        )
    };
    format!("; no tile ({why})")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cascade_is_the_shaders_choice_by_view_depth() {
        let splits = [6.0, 20.0, 80.0];
        assert_eq!(cascade_at(0.8, &splits), 0);
        assert_eq!(cascade_at(6.0, &splits), 0);
        assert_eq!(cascade_at(6.01, &splits), 1);
        assert_eq!(cascade_at(500.0, &splits), 2);
    }

    #[test]
    fn a_texel_is_the_maps_width_over_its_size() {
        // an ortho projection 12 m across (x scale 2 / 12), turned about y
        let s = 2.0 / 12.0;
        let (c, n) = (0.6f32, 0.8f32);
        let vp = [
            [s * c, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [s * n, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        assert!((texel_of(&vp, 2048) - 12.0 / 2048.0).abs() < 1e-7);
    }
}

#[cfg(test)]
#[path = "sun_log_tests.rs"]
mod model_tests;
