//! The world streamer: one connected world, resident in tiles round a focus.
//!
//! Off until a game opens a world (`open`); a game that never does pays one
//! empty struct. The game registers tiles (a box and, per level of detail,
//! the files that show it), then calls `update` once a frame with where the
//! player is. From that the streamer keeps, for every tile:
//!
//! * the **far** level (a simplified stand-in, `bloom-cook world-tiles`)
//!   resident whenever the tile is within the far radius, and
//! * the **near** level (full detail, with the tile's collision) resident
//!   whenever it is within the near radius,
//!
//! showing the near level where it is ready and the far one elsewhere, so
//! something is always drawn. A level goes
//! `Absent -> Reading -> Committing -> Ready`:
//!
//! * *Reading* happens on worker threads (`loader.rs`): the file, the glTF
//!   parse, mesh building, PNG decoding and mip building, and the read of a
//!   KTX2 image's small levels. Images are shared between tiles
//!   (`textures.rs`).
//! * *Committing* happens on the frame in slices of `commit_ms`: textures
//!   are registered one at a time, scene nodes are created hidden, and then
//!   *warmed* a bounded number of bytes a frame (their buffers and bind
//!   groups are made while they are still hidden, `SceneNode::warm`).
//! * The switch between a tile's levels is one frame: the new level's nodes
//!   are shown and the old one's hidden together.
//!
//! Radii have hysteresis (load nearer than drop) and loads are ordered by
//! distance from the focus led along its velocity.
//!
//! Parts of a level with class 0 become scene nodes. Parts with another
//! class are models the game draws with its own material (`draw_class`):
//! terrain, water.

pub mod collision;
pub mod entities;
#[cfg(feature = "models3d")]
mod loader;
#[cfg(feature = "models3d")]
mod textures;

#[cfg(feature = "models3d")]
pub mod api;
#[cfg(not(feature = "models3d"))]
#[path = "api_off.rs"]
pub mod api;

use std::path::PathBuf;

pub const LEVEL_NEAR: usize = 0;
pub const LEVEL_FAR: usize = 1;

#[derive(Clone, Debug)]
pub struct Config {
    pub near_load: f32,
    pub near_drop: f32,
    pub far_load: f32,
    pub far_drop: f32,
    /// Milliseconds of a frame the commit may take.
    pub commit_ms: f32,
    /// Bytes of vertex and index data warmed per frame.
    pub warm_bytes: usize,
    /// Worker threads.
    pub readers: usize,
    /// Levels being read at once.
    pub in_flight: usize,
    /// Seconds of travel the load order looks ahead.
    pub lead_seconds: f32,
    /// Ticks a texture nobody holds stays loaded.
    pub texture_linger: u64,
    /// Triangles of ray-tracing geometry (BLAS) built per frame for the
    /// tiles' nodes (where the renderer traces rays at all).
    pub blas_triangles: u32,
    /// Draw the tiles' nodes batched: shared material bind groups and
    /// uniform slots, sorted by material (`SceneGraph::set_static_batch`).
    pub batch: bool,
    /// Seconds a tile's two levels are cross-faded over when it switches
    /// (0: a one-frame switch).
    pub fade_seconds: f32,
    /// Far stand-ins cast the sun's shadow (where a cascade reaches them).
    pub far_shadows: bool,
    /// A tile's far stand-in stays resident under its near level. False: it
    /// is dropped once the near level is shown alone and the focus is within
    /// `FAR_RELEASE` of the near load radius, and read again when the focus
    /// is beyond `FAR_RETURN` of it, well before the near level can go.
    pub far_under_near: bool,
    /// Seconds after the last level was dropped at which the allocator is
    /// asked to hand its emptied pages back to the system (0: never). Freed
    /// meshes and decoded images otherwise stay with the process as free
    /// lists: the footprint then holds at its highest point instead of
    /// following what is resident. Runs on a thread of its own.
    pub heap_return_seconds: f32,
}

/// Ask the system allocator to return the pages it holds free, on a thread of
/// its own (it walks every zone; milliseconds). Apple platforms only: there
/// the default zones keep freed pages mapped until asked.
pub(crate) fn return_free_heap() {
    #[cfg(any(target_os = "macos", target_os = "ios", target_os = "tvos"))]
    {
        use std::sync::atomic::{AtomicBool, Ordering};
        static RUNNING: AtomicBool = AtomicBool::new(false);
        extern "C" {
            fn malloc_zone_pressure_relief(zone: *mut std::ffi::c_void, goal: usize) -> usize;
        }
        if RUNNING.swap(true, Ordering::AcqRel) {
            return;
        }
        let spawned = std::thread::Builder::new()
            .name("bloom-heap-return".to_string())
            .spawn(|| {
                // SAFETY: a null zone means every zone, a goal of 0 as much as
                // can be returned; the call is documented as thread-safe.
                let returned = unsafe { malloc_zone_pressure_relief(std::ptr::null_mut(), 0) };
                RUNNING.store(false, Ordering::Release);
                if std::env::var_os("BLOOM_MEM_STATS").is_some() {
                    eprintln!("bloom mem: returned {} MB of freed heap", returned >> 20);
                }
            });
        if spawned.is_err() {
            RUNNING.store(false, Ordering::Release);
        }
    }
}

/// Shares of the near load radius inside which a far stand-in under a shown
/// near level is let go, and beyond which it is fetched back.
pub(crate) const FAR_RELEASE: f32 = 0.6;
pub(crate) const FAR_RETURN: f32 = 0.75;

impl Default for Config {
    fn default() -> Self {
        Self {
            near_load: 96.0,
            near_drop: 128.0,
            far_load: 2500.0,
            far_drop: 2800.0,
            commit_ms: 2.0,
            warm_bytes: 1_500_000,
            readers: 2,
            in_flight: 2,
            lead_seconds: 2.0,
            texture_linger: 1800,
            blas_triangles: 40_000,
            batch: true,
            fade_seconds: 0.7,
            far_shadows: true,
            far_under_near: true,
            heap_return_seconds: 0.0,
        }
    }
}

/// Numbers for the game's diagnostics; `stat(i)` reads them in this order.
#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub tiles: u32,
    pub near_shown: u32,
    pub far_shown: u32,
    pub reading: u32,
    pub committing: u32,
    /// Milliseconds the commit took this frame, and the most it ever took.
    pub commit_ms: f32,
    pub commit_ms_max: f32,
    pub levels_loaded: u32,
    pub levels_dropped: u32,
    pub bytes_read: u64,
    pub texture_bytes_uploaded: u64,
    pub textures_resident: u32,
    pub nodes: u32,
    /// Mean milliseconds a worker spent on a level.
    pub read_ms_mean: f32,
    pub read_ms_max: f32,
    /// Tiles with nothing shown though a level is wanted (should stay 0
    /// after the first load).
    pub holes: u32,
    pub collision_tiles: u32,
    pub warm_bytes_frame: u32,
    pub switches: u32,
    pub triangles_shown: u64,
    /// Tiles cross-fading between their levels this frame.
    pub fading: u32,
    /// Bytes of vertex and index data of the levels resident now.
    pub mesh_bytes: u64,
    /// Bytes of the streamed textures resident now, and what they would be
    /// whole (the renderer's mip streamer: every streamed texture).
    pub texture_bytes: u64,
    pub texture_bytes_whole: u64,
    /// Instances resident in the tiles' instance buffers.
    pub instances: u64,
}

#[cfg(feature = "models3d")]
pub use tiles::WorldStream;

#[cfg(not(feature = "models3d"))]
#[derive(Default)]
pub struct WorldStream {
    pub collision: collision::Collision,
    pub entities: entities::Entities,
}

/// Where a save named `name` goes: a bare name is a file in the app's own
/// writable folder (Documents on iOS, Caches on tvOS, the working directory
/// on a desktop); anything with a directory in it is taken as given.
pub fn save_path(name: &str) -> PathBuf {
    if name.contains('/') || name.contains('\\') {
        return PathBuf::from(name);
    }
    let home = std::env::var("HOME").unwrap_or_default();
    if cfg!(target_os = "ios") && !home.is_empty() {
        PathBuf::from(home).join("Documents").join(name)
    } else if cfg!(target_os = "tvos") && !home.is_empty() {
        PathBuf::from(home).join("Library/Caches").join(name)
    } else {
        PathBuf::from(name)
    }
}

/// Distance in the XZ plane from a point to a box (0 inside it).
pub(crate) fn distance_xz(point: [f32; 3], lo: [f32; 3], hi: [f32; 3]) -> f32 {
    let dx = (lo[0] - point[0]).max(point[0] - hi[0]).max(0.0);
    let dz = (lo[2] - point[2]).max(point[2] - hi[2]).max(0.0);
    (dx * dx + dz * dz).sqrt()
}

/// Whether a level is wanted, given whether it was: load inside `load`, keep
/// until beyond `drop`.
pub(crate) fn wanted(was: bool, distance: f32, lead_distance: f32, load: f32, drop: f32) -> bool {
    if was {
        distance <= drop
    } else {
        distance.min(lead_distance) <= load
    }
}

/// Which level a tile shows: the near one when it is ready and wanted, else
/// the far one when that is ready, else the near one if only it is ready
/// (never nothing while something is ready). -1 for nothing.
pub(crate) fn level_to_show(near_ready: bool, near_wanted: bool, far_ready: bool) -> i8 {
    if near_ready && near_wanted {
        LEVEL_NEAR as i8
    } else if far_ready {
        LEVEL_FAR as i8
    } else if near_ready {
        LEVEL_NEAR as i8
    } else {
        -1
    }
}

#[cfg(feature = "models3d")]
mod tiles;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_level_loads_inside_its_radius_and_stays_until_the_larger_one() {
        assert!(wanted(false, 90.0, 90.0, 96.0, 128.0));
        assert!(!wanted(false, 100.0, 100.0, 96.0, 128.0));
        // the lead point is nearer: load ahead of the walker
        assert!(wanted(false, 100.0, 80.0, 96.0, 128.0));
        assert!(wanted(true, 120.0, 200.0, 96.0, 128.0));
        assert!(!wanted(true, 130.0, 10.0, 96.0, 128.0));
    }

    #[test]
    fn something_is_shown_whenever_something_is_ready() {
        assert_eq!(level_to_show(true, true, true), 0);
        assert_eq!(level_to_show(false, true, true), 1);
        assert_eq!(level_to_show(true, false, true), 1);
        assert_eq!(level_to_show(true, false, false), 0);
        assert_eq!(level_to_show(false, true, false), -1);
    }

    #[test]
    fn distance_to_a_box_is_zero_inside_it() {
        let (lo, hi) = ([0.0, 0.0, 0.0], [10.0, 5.0, 10.0]);
        assert_eq!(distance_xz([5.0, 99.0, 5.0], lo, hi), 0.0);
        assert_eq!(distance_xz([13.0, 0.0, 14.0], lo, hi), 5.0);
    }

    #[test]
    fn a_bare_save_name_stays_a_name_on_a_desktop() {
        assert_eq!(save_path("a/b.sav"), PathBuf::from("a/b.sav"));
        if cfg!(not(any(target_os = "ios", target_os = "tvos"))) {
            assert_eq!(save_path("world.sav"), PathBuf::from("world.sav"));
        }
    }
}
