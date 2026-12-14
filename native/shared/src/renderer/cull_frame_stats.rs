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
//!
//! A camera that cannot be drawn (eye equal to target, up along the view
//! direction, fovy 0, a value not finite) makes a view-projection with NaN
//! in it, and a NaN plane fails every frustum test: the whole scene is culled
//! and the frame draws no scene. That is warned about once too, naming the
//! fault, and the line carries whether the view-projection is finite, the
//! near and far planes and the fault, if any.

use super::split_views::SplitCamera;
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
    /// Why the latest camera of this frame cannot be drawn, if it cannot.
    camera_fault: Option<&'static str>,
    fault_warned: bool,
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
        self.camera_fault = None;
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

    /// The frame's line, with the view-projection in effect at its end and its planes.
    fn line(&self, vp_finite: bool, near: f32, far: f32) -> String {
        let mut line = format!(
            "bloom cull: frame {} cameras {} changed_under_draws {} vp_finite {} near {} far {}",
            self.frame,
            self.camera_calls,
            self.misuses,
            if vp_finite { "yes" } else { "no" },
            near,
            far
        );
        if let Some(fault) = self.camera_fault {
            line.push_str(&format!(" camera_fault {fault}"));
        }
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

fn camera_args(c: &SplitCamera) -> CameraArgs {
    let [px, py, pz] = c.pos;
    let [tx, ty, tz] = c.target;
    let [ux, uy, uz] = c.up;
    [px, py, pz, tx, ty, tz, ux, uy, uz, c.fovy, c.projection]
}

fn length(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// Why a camera cannot be drawn, if it cannot, checked in the order beginMode3D's math would
/// fail: a value not finite, eye at target (look_at normalises a zero vector), up along the
/// view direction (the side vector is zero), a field of view or ortho height that projects
/// nothing, near not below far; last, any view-projection that still came out not finite
/// (a zero-sized surface, an overflow).
pub(super) fn camera_fault(
    c: &SplitCamera,
    near: f32,
    far: f32,
    vp: &[[f32; 4]; 4],
) -> Option<&'static str> {
    if camera_args(c).iter().any(|v| !v.is_finite()) {
        return Some("value_not_finite");
    }
    let view = [
        c.target[0] - c.pos[0],
        c.target[1] - c.pos[1],
        c.target[2] - c.pos[2],
    ];
    let scale = length(c.pos).max(length(c.target)).max(1.0);
    if length(view) <= scale * 1e-6 {
        return Some("eye_equals_target");
    }
    let u = c.up;
    let side = [
        view[1] * u[2] - view[2] * u[1],
        view[2] * u[0] - view[0] * u[2],
        view[0] * u[1] - view[1] * u[0],
    ];
    if length(side) <= length(view) * length(u) * 1e-6 || length(u) == 0.0 {
        return Some("up_parallel_to_view");
    }
    let perspective = c.projection < 0.5;
    if perspective && !(c.fovy > 0.0 && c.fovy < 180.0) {
        return Some("fovy_outside_0_180");
    }
    if !perspective && !(c.fovy > 0.0) {
        return Some("ortho_height_not_positive");
    }
    if !(near > 0.0 && far > near) {
        return Some("near_not_below_far");
    }
    if vp.iter().flatten().any(|v| !v.is_finite()) {
        return Some("view_projection_not_finite");
    }
    None
}

impl Renderer {
    /// From beginMode3D, for the game's own calls only (not split views').
    pub(super) fn note_user_camera(&mut self, camera: &super::split_views::SplitCamera) {
        let args = camera_args(camera);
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

    /// From beginMode3D, for every camera (split views' too), with the view-projection it made.
    pub(super) fn note_camera_validity(&mut self, camera: &SplitCamera, vp: &[[f32; 4]; 4]) {
        let fault = camera_fault(camera, self.camera_near, self.camera_far, vp);
        self.cull_frame_stats.camera_fault = fault;
        let Some(fault) = fault else {
            return;
        };
        if !std::mem::replace(&mut self.cull_frame_stats.fault_warned, true) {
            eprintln!(
                "bloom: beginMode3D received a camera that cannot be drawn ({fault}): eye {:?} \
                 target {:?} up {:?} fovy {} projection {} near {} far {}. Its view-projection \
                 is not finite or not meaningful; with a NaN in it every scene node fails the \
                 frustum test and the frame draws no scene while the camera lasts. Common \
                 causes: a follow camera whose eye reached its target, an up vector along the \
                 view direction, a field of view of 0. BLOOM_CULL_STATS=1 prints the camera's \
                 state on every frame. (Logged once.)",
                camera.pos,
                camera.target,
                camera.up,
                camera.fovy,
                camera.projection,
                self.camera_near,
                self.camera_far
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
            let vp_finite = self
                .current_vp_matrix
                .iter()
                .flatten()
                .all(|v| v.is_finite());
            let line = self
                .cull_frame_stats
                .line(vp_finite, self.camera_near, self.camera_far);
            println!("{line}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: CameraArgs = [0.0, 1.0, 5.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0];
    const IDENTITY: [[f32; 4]; 4] = crate::renderer::IDENTITY_MAT4;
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
            s.line(true, 0.1, 500.0),
            "bloom cull: frame 1 cameras 1 changed_under_draws 0 vp_finite yes near 0.1 far 500 \
             no_depth_prepass"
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
        s.camera_fault = Some("eye_equals_target");
        assert_eq!(
            s.line(false, 0.1, 500.0),
            "bloom cull: frame 1 cameras 1 changed_under_draws 0 vp_finite no near 0.1 far 500 \
             camera_fault eye_equals_target nodes 40 in_frustum 12 occluded 2 cpu_draws 8 \
             (scene 3, models 5) gpu_indirect yes gpu_records 9"
        );
    }

    fn camera(pos: [f32; 3], target: [f32; 3], up: [f32; 3], fovy: f32) -> SplitCamera {
        SplitCamera {
            pos,
            target,
            up,
            fovy,
            projection: 0.0,
            set: true,
        }
    }

    /// The fault beginMode3D's own math gives each camera: the view-projection it builds.
    fn fault(c: SplitCamera) -> Option<&'static str> {
        use crate::renderer::{mat4_look_at, mat4_multiply, mat4_ortho, mat4_perspective};
        let (near, far) = (0.1, 500.0);
        let proj = if c.projection < 0.5 {
            mat4_perspective(c.fovy.to_radians(), 16.0 / 9.0, near, far)
        } else {
            let top = c.fovy / 2.0;
            mat4_ortho(-top * 16.0 / 9.0, top * 16.0 / 9.0, -top, top, near, far)
        };
        let vp = mat4_multiply(proj, mat4_look_at(c.pos, c.target, c.up));
        camera_fault(&c, near, far, &vp)
    }

    #[test]
    fn a_camera_that_cannot_be_drawn_is_named() {
        let up = [0.0, 1.0, 0.0];
        assert_eq!(fault(camera([4.0, 3.0, 6.0], [0.0; 3], up, 45.0)), None);
        let eye = [12.0, 2.0, -3.0];
        assert_eq!(fault(camera(eye, eye, up, 45.0)), Some("eye_equals_target"));
        assert_eq!(
            fault(camera([0.0, 10.0, 0.0], [0.0; 3], up, 45.0)),
            Some("up_parallel_to_view"),
            "looking straight down with up +Y"
        );
        assert_eq!(
            fault(camera([4.0, 3.0, 6.0], [0.0; 3], [0.0; 3], 45.0)),
            Some("up_parallel_to_view"),
            "a zero up"
        );
        assert_eq!(
            fault(camera([4.0, 3.0, 6.0], [0.0; 3], up, 0.0)),
            Some("fovy_outside_0_180")
        );
        assert_eq!(
            fault(camera([f32::NAN, 3.0, 6.0], [0.0; 3], up, 45.0)),
            Some("value_not_finite")
        );
        let mut ortho = camera([4.0, 3.0, 6.0], [0.0; 3], up, 0.0);
        ortho.projection = 1.0;
        assert_eq!(fault(ortho), Some("ortho_height_not_positive"));
        ortho.fovy = 20.0;
        assert_eq!(fault(ortho), None);
        let valid = camera([4.0, 3.0, 6.0], [0.0; 3], up, 45.0);
        let vp = [[0.0, 0.0, 0.0, f32::INFINITY]; 4];
        assert_eq!(
            camera_fault(&valid, 0.1, 500.0, &vp),
            Some("view_projection_not_finite")
        );
        assert_eq!(
            camera_fault(&valid, 5.0, 5.0, &IDENTITY),
            Some("near_not_below_far")
        );
    }

    /// The faults the check names really do make a view-projection that culls every node: the
    /// reason they are warned about.
    #[test]
    fn eye_at_target_culls_every_node() {
        use crate::renderer::{mat4_look_at, mat4_multiply, mat4_perspective};
        use crate::scene::{aabb_outside_frustum, extract_frustum_planes};
        let proj = mat4_perspective(45f32.to_radians(), 16.0 / 9.0, 0.1, 500.0);
        let eye = [12.0, 2.0, -3.0];
        let vp = mat4_multiply(proj, mat4_look_at(eye, eye, [0.0, 1.0, 0.0]));
        assert!(vp.iter().flatten().any(|v| v.is_nan()));
        let planes = extract_frustum_planes(&vp);
        assert!(aabb_outside_frustum(
            &planes,
            [11.0, 1.0, -4.0],
            [13.0, 3.0, -2.0]
        ));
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
