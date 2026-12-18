//! "The scene is covered" (issue 375): while a game shows an opaque full-screen card (a pause or
//! loading card, a chapter title), the 3D frame under it is never seen, yet it costs a whole frame
//! of GPU. With `set_scene_covered(true)` a frame runs only what must go on under the card and draws
//! the 2D layer; with `set_scene_covered(false)` the 3D frame comes back behind the card, and
//! `scene_ready()` says when it is fit to show.
//!
//! While covered, each frame (`EngineState::end_frame`):
//! - runs scene preparation (node geometry uploads, BLAS requests), texture streaming (its tick and
//!   its look at the scene) and the BLAS/TLAS builds, with the covered budgets
//!   (`set_cover_budgets`);
//! - skips the whole frame graph: shadows, depth prepass and HDR scene (with the sky and its IBL
//!   bake, which waits dirty for the first full frame), translucency, Hi-Z, AO, SSR, SSGI, fog, the
//!   GI bakes (cards, SDF, WSRC), bloom, compose, TAA, auto-exposure and the final composite;
//! - drops the frame's 3D draws and draws the 2D layer over the clear colour.
//!
//! Render-to-texture frames ignore it. Off unless the game calls the setter.
//!
//! On uncover, the first full frame compares the camera and the global lighting (sun, directional
//! light, ambient, environment intensity) with the last full frame before the cover:
//! - unchanged (a pause card): the temporal histories are kept and carry on where they stopped;
//!   only auto-exposure seeds again (it measures the same scene, so it lands where it was);
//! - changed, or the game reset the history while covered: `reset_temporal_history` and the
//!   volumetric fog's history, as for a camera cut, and the longer warm-up applies.
//!
//! In both cases the shadow cascades are redrawn on that first full frame, and `scene_ready()`
//! turns true after the warm-up's full frames (8 unchanged, 24 changed by default).

use super::*;
use crate::gpu;

/// Full frames behind the card before `scene_ready()`, when nothing changed under the cover.
pub(crate) const WARMUP_UNCHANGED: u32 = 8;
/// Full frames behind the card before `scene_ready()`, after a camera or lighting change: SSGI's
/// 16-phase probe ring is whole after 16 and its output average (weight 1/8) has 4% of its seed
/// left after 24 more; TAA has had 20 frames of accumulation.
pub(crate) const WARMUP_CHANGED: u32 = 24;

/// The camera and global lighting of a full frame, compared on uncover.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct CoverView {
    view: [[f32; 4]; 4],
    projection: [[f32; 4]; 4],
    /// Sun direction and intensity, directional light (direction + intensity, colour), ambient,
    /// environment intensity.
    lighting: [f32; 16],
}

/// What a covered frame keeps of the budgets, to restore them on uncover.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Budgets {
    blas_triangles: u32,
    texture_chains: usize,
    texture_upload_bytes: usize,
}

#[derive(Debug)]
pub(crate) struct SceneCover {
    covered: bool,
    /// Uncovered, and the first full frame has not yet compared its view with `last_view`.
    check_pending: bool,
    warmup_left: u32,
    warmup_unchanged: u32,
    warmup_changed: u32,
    last_view: Option<CoverView>,
    /// The covered budgets; 0 leaves that budget as it is.
    cover_budgets: Budgets,
    saved_budgets: Option<Budgets>,
    /// The game reset the temporal history while covered (`reset_temporal_history`).
    reset_while_covered: bool,
}

impl Default for SceneCover {
    fn default() -> Self {
        Self {
            covered: false,
            check_pending: false,
            warmup_left: 0,
            warmup_unchanged: WARMUP_UNCHANGED,
            warmup_changed: WARMUP_CHANGED,
            last_view: None,
            cover_budgets: Budgets::default(),
            saved_budgets: None,
            reset_while_covered: false,
        }
    }
}

impl SceneCover {
    pub(crate) fn covered(&self) -> bool {
        self.covered
    }

    pub(crate) fn ready(&self) -> bool {
        !self.covered && !self.check_pending && self.warmup_left == 0
    }

    /// `reset_temporal_history` was called: while covered it makes the uncover a change.
    pub(crate) fn note_history_reset(&mut self) {
        if self.covered {
            self.reset_while_covered = true;
        }
    }

    /// Cover: true when it was uncovered. A warm-up under way is dropped.
    fn cover(&mut self) -> bool {
        let was = self.covered;
        if !was {
            self.reset_while_covered = false;
        }
        self.covered = true;
        self.check_pending = false;
        self.warmup_left = 0;
        !was
    }

    /// Uncover: true when it was covered. The warm-up starts at the unchanged length; the first
    /// full frame may lengthen it.
    fn uncover(&mut self) -> bool {
        if !self.covered {
            return false;
        }
        self.covered = false;
        self.check_pending = true;
        self.warmup_left = self.warmup_unchanged;
        true
    }

    /// The first full frame after uncover: whether its view differs from the last one before the
    /// cover (no view before the cover counts as a change).
    fn check(&mut self, now: CoverView, history_reset_requested: bool) -> bool {
        self.check_pending = false;
        let changed = history_reset_requested || self.last_view != Some(now);
        if changed {
            self.warmup_left = self.warmup_left.max(self.warmup_changed);
        }
        changed
    }

    /// After every full frame.
    fn full_frame_done(&mut self, view: CoverView) {
        self.last_view = Some(view);
        if !self.covered && !self.check_pending {
            self.warmup_left = self.warmup_left.saturating_sub(1);
        }
    }
}

impl Renderer {
    /// Cover or uncover the 3D scene (see the module header). Off by default.
    pub fn set_scene_covered(&mut self, covered: bool) {
        if covered {
            if self.scene_cover.cover() {
                self.scene_cover.saved_budgets = Some(self.cover_budgets_now());
                self.apply_covered_budgets();
            }
        } else if self.scene_cover.uncover() {
            if let Some(saved) = self.scene_cover.saved_budgets.take() {
                self.apply_cover_budgets(saved);
            }
            // Auto-exposure seeds on the first full frame: no brightness pump from an adaptation
            // that stopped under the card. Over an unchanged scene it measures what it measured.
            self.exposure_current_idx = 0;
            self.exposure_history_valid = false;
            self.exposure_history_written = false;
            // Every cascade is drawn on the first full frame, whatever moved under the card.
            self.shadow_map.invalidate();
        }
    }

    /// The covered budgets over the saved ones: 0 keeps the saved value.
    fn apply_covered_budgets(&mut self) {
        let Some(saved) = self.scene_cover.saved_budgets else {
            return;
        };
        let wanted = self.scene_cover.cover_budgets;
        let pick = |wanted: usize, saved: usize| if wanted > 0 { wanted } else { saved };
        self.apply_cover_budgets(Budgets {
            blas_triangles: pick(
                wanted.blas_triangles as usize,
                saved.blas_triangles as usize,
            ) as u32,
            texture_chains: pick(wanted.texture_chains, saved.texture_chains),
            texture_upload_bytes: pick(wanted.texture_upload_bytes, saved.texture_upload_bytes),
        });
    }

    /// Under a cover, a new BLAS triangle budget (`set_blas_build_triangle_budget`, after its
    /// stream check) is the saved one, put back on uncover; the covered one is applied over it.
    /// False when uncovered: the caller sets it. The restore on uncover writes the field itself.
    pub(super) fn scene_cover_takes_blas_budget(&mut self, triangles: u32) -> bool {
        let Some(saved) = self.scene_cover.saved_budgets.as_mut() else {
            return false;
        };
        saved.blas_triangles = triangles;
        self.apply_covered_budgets();
        true
    }

    pub fn scene_covered(&self) -> bool {
        self.scene_cover.covered()
    }

    /// Whether the 3D frame is fit to show: uncovered, and the warm-up's full frames are done.
    /// Always true for a game that never covers.
    pub fn scene_ready(&self) -> bool {
        self.scene_cover.ready()
    }

    /// Full frames of warm-up after uncover: `unchanged` when the camera and global lighting are
    /// as they were, `changed` otherwise. Defaults 8 and 24.
    pub fn set_cover_warmup_frames(&mut self, unchanged: u32, changed: u32) {
        self.scene_cover.warmup_unchanged = unchanged;
        self.scene_cover.warmup_changed = changed.max(unchanged);
    }

    /// The budgets of covered frames: triangles of new BLAS admitted a frame, streamed texture
    /// chains put in their slots a frame, and bytes of streamed texture data written a frame. 0
    /// leaves that one as it is. Applied from the next cover (or at once while covered).
    pub fn set_cover_budgets(
        &mut self,
        blas_triangles: u32,
        texture_chains: usize,
        texture_upload_bytes: usize,
    ) {
        self.scene_cover.cover_budgets = Budgets {
            blas_triangles,
            texture_chains,
            texture_upload_bytes,
        };
        if self.scene_cover.covered() {
            self.apply_covered_budgets();
        }
    }

    fn cover_budgets_now(&self) -> Budgets {
        Budgets {
            blas_triangles: self.blas_build_triangle_budget,
            texture_chains: self.texture_streaming_uploads_per_frame(),
            texture_upload_bytes: self.texture_streaming_upload_bytes(),
        }
    }

    fn apply_cover_budgets(&mut self, budgets: Budgets) {
        self.blas_build_triangle_budget = budgets.blas_triangles;
        self.set_texture_streaming_uploads_per_frame(budgets.texture_chains);
        self.set_texture_streaming_upload_bytes(budgets.texture_upload_bytes);
    }

    fn cover_view_now(&self) -> CoverView {
        let ld = self.lighting_uniforms.light_dir;
        let lc = self.lighting_uniforms.light_color;
        let am = self.lighting_uniforms.ambient;
        let sun = self.sun_direction;
        CoverView {
            view: self.current_view_matrix,
            projection: self.current_proj_matrix_unjittered,
            lighting: [
                sun[0],
                sun[1],
                sun[2],
                self.sun_intensity,
                ld[0],
                ld[1],
                ld[2],
                ld[3],
                lc[0],
                lc[1],
                lc[2],
                am[0],
                am[1],
                am[2],
                am[3],
                self.lighting_uniforms.camera_pos[3],
            ],
        }
    }

    /// Before a full frame: on the first one after uncover, keep the histories or reset them.
    pub(crate) fn scene_cover_before_full_frame(&mut self) {
        if !self.scene_cover.check_pending {
            return;
        }
        let now = self.cover_view_now();
        let reset_requested = std::mem::take(&mut self.scene_cover.reset_while_covered);
        if self.scene_cover.check(now, reset_requested) {
            self.reset_temporal_history();
            self.volumetric_fog.invalidate_history();
        }
    }

    /// After a full frame.
    pub(crate) fn scene_cover_after_full_frame(&mut self) {
        let view = self.cover_view_now();
        self.scene_cover.full_frame_done(view);
    }

    /// A covered frame: the BLAS/TLAS builds and streaming go on, the 3D frame is skipped, the 2D
    /// layer is drawn. Scene preparation has run (`EngineState::end_frame`).
    pub(crate) fn covered_frame(&mut self, scene: &mut crate::scene::SceneGraph) {
        // Ray builds read the same morph and pose buffers as visible frames.
        self.flush_joint_matrices();
        self.texture_streaming_observe_scene(scene);
        if self.ray_scene_wanted() {
            let mut encoder = self
                .device
                .create_command_encoder(&gpu::CommandEncoderDescriptor {
                    label: Some("scene_cover_accel"),
                });
            self.rebuild_acceleration_structures(scene, &mut encoder, None);
            self.queue.submit(std::iter::once(encoder.finish()));
        }
        // Nothing of the 3D frame is drawn under the card.
        self.vertices_3d.clear();
        self.indices_3d.clear();
        self.draw_calls_3d.clear();
        self.model_draw_commands.clear();
        self.end_frame_after_skin();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(x: f32) -> CoverView {
        let mut view = [[0.0; 4]; 4];
        view[3][0] = x;
        CoverView {
            view,
            projection: [[1.0; 4]; 4],
            lighting: [0.5; 16],
        }
    }

    #[test]
    fn a_game_that_never_covers_is_always_ready() {
        let mut cover = SceneCover::default();
        assert!(cover.ready());
        cover.full_frame_done(view(0.0));
        assert!(cover.ready());
        assert!(
            !cover.uncover(),
            "uncovering what is not covered changes nothing"
        );
        assert!(cover.ready());
    }

    #[test]
    fn unchanged_uncover_is_ready_after_the_short_warmup() {
        let mut cover = SceneCover::default();
        cover.full_frame_done(view(0.0));
        assert!(cover.cover());
        assert!(!cover.ready());
        assert!(cover.uncover());
        assert!(!cover.ready());
        assert!(!cover.check(view(0.0), false), "same camera and lighting");
        for frame in 1..=WARMUP_UNCHANGED {
            assert!(!cover.ready(), "ready before full frame {frame}");
            cover.full_frame_done(view(0.0));
        }
        assert!(cover.ready());
    }

    #[test]
    fn a_change_under_the_cover_takes_the_long_warmup() {
        for (now, reset) in [(view(1.0), false), (view(0.0), true)] {
            let mut cover = SceneCover::default();
            cover.full_frame_done(view(0.0));
            cover.cover();
            cover.uncover();
            assert!(cover.check(now, reset));
            for _ in 0..WARMUP_CHANGED - 1 {
                cover.full_frame_done(now);
            }
            assert!(!cover.ready());
            cover.full_frame_done(now);
            assert!(cover.ready());
        }
    }

    #[test]
    fn covering_again_drops_the_warmup() {
        let mut cover = SceneCover::default();
        cover.full_frame_done(view(0.0));
        cover.cover();
        cover.uncover();
        cover.check(view(0.0), false);
        cover.full_frame_done(view(0.0));
        cover.cover();
        assert!(!cover.ready());
        assert_eq!(cover.warmup_left, 0);
        cover.uncover();
        assert_eq!(cover.warmup_left, WARMUP_UNCHANGED);
    }

    fn engine() -> Option<crate::engine::EngineState> {
        let instance = gpu::Instance::new(gpu::InstanceDescriptor {
            backends: gpu::Backends::all(),
            ..crate::gpu_env::descriptor()
        });
        let adapter = crate::test_device::found(
            "scene_cover.rs: no adapter",
            pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
                .ok(),
        )?;
        if adapter.get_info().device_type == gpu::DeviceType::Cpu && !crate::test_device::required()
        {
            crate::test_device::proved_nothing("scene_cover.rs: only a software adapter");
            return None;
        }
        let (device, queue) = crate::test_device::found(
            "scene_cover.rs: no device",
            pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
                label: Some("scene_cover_test"),
                required_limits: adapter.limits(),
                ..Default::default()
            }))
            .ok(),
        )?;
        let mut eng =
            crate::engine::EngineState::new(Renderer::new_headless(device, queue, 64, 64));
        eng.renderer.set_shadows_enabled(true);
        Some(eng)
    }

    fn frame(eng: &mut crate::engine::EngineState) {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.begin_mode_3d(4.0, 3.0, 6.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
        r.set_directional_light(-0.5, -1.0, -0.3, 255.0, 250.0, 240.0, 1.0);
        r.draw_cube(0.0, 0.5, 0.0, 1.0, 1.0, 1.0, 200.0, 60.0, 60.0, 255.0);
        r.end_mode_3d();
        r.draw_rect(0.0, 0.0, 64.0, 64.0, 20.0, 20.0, 24.0, 255.0);
        eng.end_frame();
    }

    /// Covered frames run nothing of the 3D frame: the shadow cascades, TAA and the SSGI probes
    /// do not move; the budgets are swapped in and back.
    #[test]
    fn covered_frames_skip_the_3d_frame() {
        let Some(mut eng) = engine() else {
            return;
        };
        for _ in 0..4 {
            frame(&mut eng);
        }
        let chains = eng.renderer.texture_streaming_uploads_per_frame();
        assert_eq!(chains, 2, "the default stays 2");
        eng.renderer.set_cover_budgets(50_000, 8, 0);
        eng.renderer.set_scene_covered(true);
        assert_eq!(eng.renderer.blas_build_triangle_budget, 50_000);
        assert_eq!(eng.renderer.texture_streaming_uploads_per_frame(), 8);
        let shadows = eng.renderer.shadow_map.live_cascade_generation;
        let taa = eng.renderer.taa_frame_index;
        let probes = eng.renderer.probe_frame_index;
        for _ in 0..5 {
            frame(&mut eng);
        }
        assert_eq!(eng.renderer.shadow_map.live_cascade_generation, shadows);
        assert_eq!(eng.renderer.taa_frame_index, taa);
        assert_eq!(eng.renderer.probe_frame_index, probes);
        eng.renderer.set_scene_covered(false);
        assert_eq!(eng.renderer.blas_build_triangle_budget, 0);
        assert_eq!(eng.renderer.texture_streaming_uploads_per_frame(), 2);
        frame(&mut eng);
        assert_ne!(
            eng.renderer.shadow_map.live_cascade_generation, shadows,
            "the cascades are drawn on the first full frame"
        );
        assert!(!eng.renderer.scene_ready());
        for _ in 1..WARMUP_UNCHANGED {
            frame(&mut eng);
        }
        assert!(eng.renderer.scene_ready());
    }

    /// The game's BLAS budget set under a cover is the one put back on uncover; the covered one
    /// stays in force meanwhile, or the new one when the cover keeps the saved value (0).
    #[test]
    fn a_blas_budget_set_under_a_cover_is_put_back_on_uncover() {
        let Some(mut eng) = engine() else {
            return;
        };
        eng.renderer.set_cover_budgets(50_000, 8, 0);
        eng.renderer.set_scene_covered(true);
        eng.renderer.set_blas_build_triangle_budget(40_000, None);
        assert_eq!(eng.renderer.blas_build_triangle_budget, 50_000);
        eng.renderer.set_scene_covered(false);
        assert_eq!(eng.renderer.blas_build_triangle_budget, 40_000);
        eng.renderer.set_cover_budgets(0, 8, 0);
        eng.renderer.set_scene_covered(true);
        eng.renderer.set_blas_build_triangle_budget(30_000, None);
        assert_eq!(eng.renderer.blas_build_triangle_budget, 30_000);
        eng.renderer.set_scene_covered(false);
        assert_eq!(eng.renderer.blas_build_triangle_budget, 30_000);
        eng.renderer.set_blas_build_triangle_budget(20_000, None);
        assert_eq!(eng.renderer.blas_build_triangle_budget, 20_000);
    }

    #[test]
    fn no_full_frame_before_the_cover_counts_as_a_change() {
        let mut cover = SceneCover::default();
        cover.cover();
        cover.uncover();
        assert!(cover.check(view(0.0), false));
    }
}
