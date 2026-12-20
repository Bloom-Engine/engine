//! The ray scene's build is skipped when it would build what is already there.
//!
//! A frame that draws a skinned mesh used to build the TLAS (and every dynamic BLAS due) whatever
//! happened: the scene's version was not consulted while a skinned draw stood in the ray scene.
//! With every skinned window kept as it was (`pt_dyn_still.rs`: its pose, mesh and BLAS unchanged)
//! and no static change (`SceneGraph::tlas_version`), that build gives the scene it already has:
//! on an M1 Max about 1 ms with 300 static instances and 1.6 ms with 3000, every frame.
//!
//! The key is what the TLAS is built from that the scene's version does not cover: the dynamic
//! instances' BLASes (by id, so a new BLAS in a slot counts) and their transforms (a body held past
//! the cut moves with its body), and the transparent-transport masks.

/// What the last ray scene build was made from.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Key {
    pub(super) tlas_version: u64,
    pub(super) nodes: usize,
    pub(super) masks: bool,
    pub(super) dynamic: Vec<(u64, [f32; 12])>,
}

/// Whether this frame's build can be skipped: nothing to build or refit, and the TLAS made from
/// the same as last time.
pub(super) fn skip(last: Option<&Key>, now: &Key, nothing_to_build: bool) -> bool {
    nothing_to_build && last == Some(now)
}

/// The ray scene's builds and skipped builds since the renderer was made.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RaySceneBuilds {
    pub built: u64,
    pub skipped: u64,
}

impl super::Renderer {
    /// The ray scene's builds and skipped builds so far (a frame with nothing changed skips).
    pub fn ray_scene_builds(&self) -> RaySceneBuilds {
        self.accel_builds
    }

    /// Skip the ray scene's build when nothing changed (on by default). Off: built every frame a
    /// skinned mesh is drawn, as before; for comparing.
    pub fn set_ray_scene_build_skip(&mut self, on: bool) {
        self.accel_skip_on = on;
        self.accel_skip_key = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(version: u64, dynamic: Vec<(u64, [f32; 12])>) -> Key {
        Key {
            tlas_version: version,
            nodes: 3,
            masks: false,
            dynamic,
        }
    }

    #[test]
    fn only_the_same_scene_with_nothing_to_build_is_skipped() {
        let t = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let a = key(7, vec![(1, t)]);
        assert!(skip(Some(&a), &a.clone(), true));
        // The first build, or a refit due.
        assert!(!skip(None, &a, true));
        assert!(!skip(Some(&a), &a, false));
        // A static change, a new BLAS, a body moved past the cut.
        assert!(!skip(Some(&a), &key(8, vec![(1, t)]), true));
        assert!(!skip(Some(&a), &key(7, vec![(2, t)]), true));
        let mut moved = t;
        moved[3] = 0.5;
        assert!(!skip(Some(&a), &key(7, vec![(1, moved)]), true));
        // A body more or fewer.
        assert!(!skip(Some(&a), &key(7, vec![]), true));
    }
}
