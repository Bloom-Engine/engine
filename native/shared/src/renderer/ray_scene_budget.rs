//! How fast new meshes join the ray scene: the game's BLAS triangle budget, and the builds still
//! waiting (issue 375).
//!
//! `blas_build_triangle_budget` is what the BLAS loop reads each frame: 0 admits one new BLAS a
//! frame whatever its size, n admits BLASes until n triangles (and at least one). A streamed world
//! sets it to its own `blas_triangles` while open (`world_stream/tiles.rs`, `open_world`); the
//! game's value (`set_blas_build_triangle_budget`) is kept apart and is in force whenever no
//! stream is open: before one opens, and again once it closes (`close_world`).

use super::Renderer;
use std::sync::atomic::{AtomicU64, Ordering};

/// BLAS builds still waiting after the last frame that built some: the renderer's own count, for
/// `BLOOM_PASS_STATS`' rays line (`app_services::device_info`), not in `gpu::`.
static PENDING: AtomicU64 = AtomicU64::new(0);

pub(super) fn note_pending(waiting: usize) {
    PENDING.store(waiting as u64, Ordering::Relaxed);
}

/// BLAS builds waiting to join the ray scene, as of the last frame that built some.
pub fn blas_pending() -> u64 {
    PENDING.load(Ordering::Relaxed)
}

/// The budget in force: an open stream's own, else the game's.
pub fn in_force(game: u32, stream: Option<u32>) -> u32 {
    stream.unwrap_or(game)
}

impl Renderer {
    /// The game's BLAS triangle budget: triangles of new BLAS admitted to the ray scene a frame
    /// (0, the default: one BLAS a frame whatever its size). In force at once unless a streamed
    /// world is open (`stream`, its budget), which holds until it closes; then this one again.
    ///
    /// The one way the game's budget goes in force (`close_world` uses it too). Under a cover of
    /// the scene (`scene_cover.rs`) the value is saved instead, after the stream check, and is the
    /// one put back on uncover.
    pub fn set_blas_build_triangle_budget(&mut self, triangles: u32, stream: Option<u32>) {
        self.blas_budget_game = triangles;
        let v = in_force(triangles, stream);
        if !self.scene_cover_takes_blas_budget(v) {
            self.blas_build_triangle_budget = v;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::in_force;

    #[test]
    fn the_games_budget_holds_outside_a_stream_and_the_streams_inside() {
        assert_eq!(in_force(40_000, None), 40_000);
        assert_eq!(in_force(0, None), 0);
        assert_eq!(in_force(60_000, Some(25_000)), 25_000);
        // After close_world: no stream, the game's again.
        assert_eq!(in_force(60_000, None), 60_000);
    }
}
