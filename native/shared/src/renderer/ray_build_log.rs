//! Why the ray scene builds a BLAS (rather than refits one), opt-in with `BLOOM_RAY_BUILD_LOG=1`.
//!
//! Each build of a skinned mesh's BLAS (`pt_dynamic_skin.rs`) and of a scene node's
//! (`rebuild_acceleration_structures`) is counted under its reason. With the variable set, the
//! first `LINES_PER_WINDOW` builds of every `WINDOW` frames are printed one a line, and every
//! `WINDOW` frames a summary of the counts by reason:
//!
//! ```text
//! bloom: ray build: rebuild model 12 (0x4028000000000000) mesh 3 'robe' 4012 tris window 7
//! bloom: ray builds, 120 frames: 41 (rebuild 36, moved 5)
//! ```
//!
//! `model` is the model handle as the game holds it (the cache handle's bits as an f64).

use std::sync::OnceLock;

/// Why a BLAS was built rather than refitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildWhy {
    /// A skinned mesh's first BLAS in its window or slot.
    New,
    /// Its pool window was not drawn for the idle frames (`set_ray_scene_skin_pool_idle_frames`)
    /// and let its BLAS go; drawn again, built anew.
    Idle,
    /// Its pool window's occupant is taken to be someone else: drawn more than a metre from
    /// where the window was last drawn.
    Moved,
    /// Without the pool: the slot (draw order) now holds another mesh.
    Order,
    /// The same mesh with another vertex or index count.
    Size,
    /// The periodic full rebuild of a refitted BLAS, against tree drift.
    Rebuild,
    /// A scene node's (static) BLAS: new geometry.
    Static,
}

impl BuildWhy {
    pub const ALL: [BuildWhy; 7] = [
        BuildWhy::New,
        BuildWhy::Idle,
        BuildWhy::Moved,
        BuildWhy::Order,
        BuildWhy::Size,
        BuildWhy::Rebuild,
        BuildWhy::Static,
    ];

    pub fn name(self) -> &'static str {
        match self {
            BuildWhy::New => "new",
            BuildWhy::Idle => "idle",
            BuildWhy::Moved => "moved",
            BuildWhy::Order => "order",
            BuildWhy::Size => "size",
            BuildWhy::Rebuild => "rebuild",
            BuildWhy::Static => "static",
        }
    }
}

/// Frames a summary covers.
const WINDOW: u32 = 120;
/// Builds printed one a line in a window; the rest only counted.
const LINES_PER_WINDOW: u32 = 16;

fn on_by_env() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("BLOOM_RAY_BUILD_LOG").is_ok_and(|v| !v.is_empty() && v != "0")
    })
}

/// What one build was of.
pub(super) struct Built<'a> {
    pub(super) why: BuildWhy,
    /// The model cache handle, or a scene node's handle (`Static`), as bits of the f64.
    pub(super) handle: u64,
    pub(super) mesh: usize,
    pub(super) material: Option<&'a str>,
    pub(super) tris: u32,
    /// The pool window, the dynamic slot or the scene node.
    pub(super) at: usize,
}

/// A build's line.
pub(super) fn line(b: &Built<'_>) -> String {
    if b.why == BuildWhy::Static {
        return format!(
            "bloom: ray build: static node {} {} tris",
            f64::from_bits(b.handle),
            b.tris
        );
    }
    format!(
        "bloom: ray build: {} model {} ({:#x}) mesh {} '{}' {} tris window {}",
        b.why.name(),
        f64::from_bits(b.handle),
        b.handle,
        b.mesh,
        b.material.unwrap_or(""),
        b.tris,
        b.at
    )
}

#[derive(Default)]
pub(super) struct Log {
    /// Builds by reason (`BuildWhy::ALL`'s order) in this window.
    counts: [u64; 7],
    /// And since the start (`Renderer::ray_build_counts`).
    totals: [u64; 7],
    lines: u32,
    frames: u32,
    /// Print as with the variable set (tests).
    pub(super) forced: bool,
}

impl Log {
    pub(super) fn on(&self) -> bool {
        self.forced || on_by_env()
    }

    pub(super) fn note(&mut self, b: Built<'_>) {
        let k = BuildWhy::ALL.iter().position(|w| *w == b.why).unwrap_or(0);
        self.counts[k] += 1;
        self.totals[k] += 1;
        if self.on() && self.lines < LINES_PER_WINDOW {
            self.lines += 1;
            eprintln!("{}", line(&b));
        }
    }

    /// The end of a frame with a ray scene: every `WINDOW` frames the summary.
    pub(super) fn frame(&mut self) {
        self.frames += 1;
        if self.frames < WINDOW {
            return;
        }
        let all: u64 = self.counts.iter().sum();
        if self.on() && all > 0 {
            let parts: Vec<String> = BuildWhy::ALL
                .iter()
                .zip(self.counts)
                .filter(|(_, n)| *n > 0)
                .map(|(w, n)| format!("{} {n}", w.name()))
                .collect();
            eprintln!(
                "bloom: ray builds, {WINDOW} frames: {all} ({})",
                parts.join(", ")
            );
        }
        self.counts = [0; 7];
        self.lines = 0;
        self.frames = 0;
    }

    /// Builds by reason since the start.
    pub(super) fn totals(&self) -> Vec<(BuildWhy, u64)> {
        BuildWhy::ALL.iter().copied().zip(self.totals).collect()
    }
}

impl super::Renderer {
    /// BLAS builds by reason since the start (`ray_build_log.rs`).
    pub fn ray_build_counts(&self) -> Vec<(BuildWhy, u64)> {
        self.ray_build_log.totals()
    }

    /// Print the builds as with `BLOOM_RAY_BUILD_LOG=1` (on), or as the variable says (off).
    pub fn set_ray_build_log(&mut self, on: bool) {
        self.ray_build_log.forced = on;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_names_the_reason_and_the_model() {
        let l = line(&Built {
            why: BuildWhy::Idle,
            handle: 12f64.to_bits(),
            mesh: 3,
            material: Some("robe"),
            tris: 4012,
            at: 7,
        });
        assert_eq!(
            l,
            "bloom: ray build: idle model 12 (0x4028000000000000) mesh 3 'robe' 4012 tris window 7"
        );
        let l = line(&Built {
            why: BuildWhy::Static,
            handle: 40f64.to_bits(),
            mesh: 0,
            material: None,
            tris: 12,
            at: 40,
        });
        assert_eq!(l, "bloom: ray build: static node 40 12 tris");
    }

    #[test]
    fn the_counts_go_by_reason() {
        let mut log = Log::default();
        for why in [BuildWhy::Rebuild, BuildWhy::Rebuild, BuildWhy::Moved] {
            log.note(Built {
                why,
                handle: 1,
                mesh: 0,
                material: None,
                tris: 1,
                at: 0,
            });
        }
        let t = log.totals();
        assert!(t.contains(&(BuildWhy::Rebuild, 2)));
        assert!(t.contains(&(BuildWhy::Moved, 1)));
        assert!(t.contains(&(BuildWhy::New, 0)));
    }
}
