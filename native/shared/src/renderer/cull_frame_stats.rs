//! What a frame culled, and a warning for a second camera (issue 375).
//!
//! `BLOOM_CULL_STATS=1` prints one line per frame: the frame number, the
//! game's beginMode3D calls in it, the world-layer nodes in the frustum and
//! occluded, the CPU draws of the depth prepass and whether the GPU-driven
//! indirect call was issued. Off, it costs a flag test per hook.
//!
//! The renderer draws the whole 3D frame from one camera: the last
//! beginMode3D of the frame. The scene graph is culled against it, and
//! every immediate 3D draw shares one camera uniform, so a draw queued under
//! an earlier, different camera is drawn from the last one. Calling
//! beginMode3D again with a different camera after 3D draws were queued is
//! therefore never what the game meant, and the engine accepted it silently:
//! it is warned about once, whatever the switch. Setting the camera again
//! with nothing drawn under the earlier one is harmless and not warned
//! about. Split views set their cameras through the same function; those
//! calls are the engine's own and are not counted.

use super::Renderer;
use crate::scene::cull_stats::SceneCullCounts;
use std::sync::OnceLock;

/// The camera as beginMode3D received it.
pub(super) type CameraArgs = [f32; 11];

#[derive(Default)]
pub(super) struct CullFrameStats {
    frame: u64,
    camera_calls: u32,
    /// The latest camera of this frame, and the 3D draws queued when it was set.
    last_camera: Option<(CameraArgs, usize)>,
    /// This frame's calls that changed the camera after draws under the previous one.
    misuses: u32,
    warned: bool,
    prepass: Option<Prepass>,
}

#[derive(Clone, Copy)]
struct Prepass {
    scene: SceneCullCounts,
    model_draws: u32,
    gpu_indirect: bool,
    gpu_records: u32,
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("BLOOM_CULL_STATS").is_ok_and(|v| v != "0"))
}

impl CullFrameStats {
    pub(super) fn begin_frame(&mut self) {
        self.frame += 1;
        self.camera_calls = 0;
        self.last_camera = None;
        self.misuses = 0;
        self.prepass = None;
    }

    /// A game's beginMode3D, with the 3D draws queued so far this frame.
    /// True the first time a call changes the camera under queued draws.
    fn note_camera(&mut self, camera: CameraArgs, queued_draws: usize) -> bool {
        self.camera_calls += 1;
        let misuse = matches!(self.last_camera, Some((previous, drawn))
            if previous != camera && queued_draws > drawn);
        self.last_camera = Some((camera, queued_draws));
        if !misuse {
            return false;
        }
        self.misuses += 1;
        !std::mem::replace(&mut self.warned, true)
    }

    fn line(&self) -> String {
        let mut line = format!(
            "bloom cull: frame {} cameras {} changed_under_draws {}",
            self.frame, self.camera_calls, self.misuses
        );
        match self.prepass {
            Some(p) => line.push_str(&format!(
                " nodes {} in_frustum {} occluded {} cpu_draws {} (scene {}, models {}) \
                 gpu_indirect {} gpu_records {}",
                p.scene.candidates,
                p.scene.in_frustum,
                p.scene.occluded,
                p.scene.cpu_draws + p.model_draws,
                p.scene.cpu_draws,
                p.model_draws,
                if p.gpu_indirect { "yes" } else { "no" },
                p.gpu_records,
            )),
            None => line.push_str(" no_depth_prepass"),
        }
        line
    }
}

impl Renderer {
    /// From beginMode3D, for the game's own calls only (not split views').
    pub(super) fn note_user_camera(&mut self, camera: &super::split_views::SplitCamera) {
        let args = [
            camera.pos[0],
            camera.pos[1],
            camera.pos[2],
            camera.target[0],
            camera.target[1],
            camera.target[2],
            camera.up[0],
            camera.up[1],
            camera.up[2],
            camera.fovy,
            camera.projection,
        ];
        // immediate vertices not yet flushed into a draw call count as queued
        let queued =
            self.vertices_3d.len() + self.draw_calls_3d.len() + self.model_draw_commands.len();
        if self.cull_frame_stats.note_camera(args, queued) {
            eprintln!(
                "bloom: beginMode3D was called again in one frame with a different camera, \
                 after 3D draws were queued under the earlier one. The whole 3D frame (the \
                 scene, its culling and every 3D draw) is drawn from the LAST camera of the \
                 frame, so those draws and the scene are drawn from the wrong camera. Draw \
                 extra views with split views; set the camera once per frame. \
                 BLOOM_CULL_STATS=1 prints a line per frame. (Logged once.)"
            );
        }
    }

    /// From the depth prepass, when it ran this frame: what it drew.
    pub(super) fn note_depth_prepass(
        &mut self,
        scene: &crate::scene::SceneGraph,
        model_draws: u32,
    ) {
        if !enabled() {
            return;
        }
        let gpu_indirect = self.gpu_driven.submitting();
        self.cull_frame_stats.prepass = Some(Prepass {
            scene: scene.cull_counts(gpu_indirect, self.imported_refraction_enabled),
            model_draws,
            gpu_indirect,
            gpu_records: if gpu_indirect {
                self.gpu_driven.stats.submitted
            } else {
                0
            },
        });
    }

    /// From `EngineState::end_frame`, after any frame path: the frame's line.
    pub(crate) fn cull_frame_stats_end_frame(&mut self) {
        if enabled() {
            println!("{}", self.cull_frame_stats.line());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: CameraArgs = [0.0, 1.0, 5.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0];
    const B: CameraArgs = [0.0, 50.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 40.0, 1.0];

    #[test]
    fn a_different_camera_after_draws_warns_once() {
        let mut s = CullFrameStats::default();
        s.begin_frame();
        assert!(!s.note_camera(A, 0));
        assert!(
            s.note_camera(B, 3),
            "the minimap camera after the world's draws"
        );
        assert_eq!(s.misuses, 1);
        s.begin_frame();
        assert!(!s.note_camera(A, 0));
        assert!(!s.note_camera(B, 3), "logged once per process");
        assert_eq!((s.camera_calls, s.misuses), (2, 1));
    }

    #[test]
    fn setting_the_camera_again_is_not_a_misuse() {
        let mut s = CullFrameStats::default();
        s.begin_frame();
        assert!(!s.note_camera(A, 0));
        assert!(!s.note_camera(A, 4), "the same camera, in two 3D blocks");
        assert!(
            !s.note_camera(B, 4),
            "changed with nothing drawn under the last call"
        );
        assert_eq!((s.camera_calls, s.misuses), (3, 0));
    }

    #[test]
    fn the_line_names_every_count() {
        let mut s = CullFrameStats::default();
        s.begin_frame();
        s.note_camera(A, 0);
        assert_eq!(
            s.line(),
            "bloom cull: frame 1 cameras 1 changed_under_draws 0 no_depth_prepass"
        );
        s.prepass = Some(Prepass {
            scene: SceneCullCounts {
                candidates: 40,
                in_frustum: 12,
                occluded: 2,
                cpu_draws: 3,
            },
            model_draws: 5,
            gpu_indirect: true,
            gpu_records: 9,
        });
        assert_eq!(
            s.line(),
            "bloom cull: frame 1 cameras 1 changed_under_draws 0 nodes 40 in_frustum 12 \
             occluded 2 cpu_draws 8 (scene 3, models 5) gpu_indirect yes gpu_records 9"
        );
    }

    fn engine() -> Option<crate::engine::EngineState> {
        use crate::gpu;
        let instance = gpu::Instance::new(gpu::InstanceDescriptor {
            backends: gpu::Backends::all(),
            ..gpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = crate::test_device::found(
            "cull_frame_stats.rs: no adapter",
            pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
                .ok(),
        )?;
        if adapter.get_info().device_type == gpu::DeviceType::Cpu && !crate::test_device::required()
        {
            crate::test_device::proved_nothing("cull_frame_stats.rs: only a software adapter");
            return None;
        }
        let (device, queue) = crate::test_device::found(
            "cull_frame_stats.rs: no device",
            pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
                label: Some("cull_frame_stats_test"),
                required_limits: adapter.limits(),
                ..Default::default()
            }))
            .ok(),
        )?;
        Some(crate::engine::EngineState::new(Renderer::new_headless(
            device, queue, 64, 64,
        )))
    }

    /// Through the renderer: a world camera, a cube, then a top-down minimap camera is a misuse;
    /// the counts reset each frame, and a frame with one camera is not one.
    #[test]
    fn the_renderer_counts_cameras_and_a_camera_changed_under_draws() {
        let Some(mut eng) = engine() else {
            return;
        };
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.begin_mode_3d(4.0, 3.0, 6.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
        r.draw_cube(0.0, 0.5, 0.0, 1.0, 1.0, 1.0, 200.0, 60.0, 60.0, 255.0);
        r.end_mode_3d();
        r.begin_mode_3d(0.0, 50.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 40.0, 1.0);
        r.end_mode_3d();
        let s = &r.cull_frame_stats;
        assert_eq!((s.camera_calls, s.misuses, s.warned), (2, 1, true));
        eng.end_frame();
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.begin_mode_3d(4.0, 3.0, 6.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
        r.draw_cube(0.0, 0.5, 0.0, 1.0, 1.0, 1.0, 200.0, 60.0, 60.0, 255.0);
        r.end_mode_3d();
        let s = &r.cull_frame_stats;
        assert_eq!((s.camera_calls, s.misuses), (1, 0));
        eng.end_frame();
    }
}
