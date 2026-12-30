//! Common temporal-history invalidation and camera-cut ownership.

use super::*;

/// Native rendering already shades every display pixel, so a full-pixel
/// Halton aperture behaves like an unnecessarily broad box filter after
/// convergence. A half-pixel aperture retains sub-pixel edge coverage while
/// tracking the 2x supersampled reference more closely than either the former
/// 0.75-pixel aperture or a narrower 0.25-pixel candidate. Fractional
/// reconstruction still needs the full footprint to cover display samples
/// that were not shaded in the current frame.
pub(super) fn taa_jitter_spread(render_scale: f32) -> f32 {
    if render_scale >= 0.999 {
        0.5
    } else {
        1.0
    }
}

/// Reapply the current frame's projection jitter to the previous unjittered
/// projection. Both current and previous clip positions then contain the same
/// sampling offset, so the velocity target represents scene/camera motion
/// only rather than the Halton phase delta.
pub(super) fn velocity_reference_projection(
    mut previous_projection_unjittered: [[f32; 4]; 4],
    current_jitter_ndc: [f32; 2],
) -> [[f32; 4]; 4] {
    previous_projection_unjittered[2][0] += current_jitter_ndc[0];
    previous_projection_unjittered[2][1] += current_jitter_ndc[1];
    previous_projection_unjittered
}

#[cfg(test)]
#[path = "taa_scale_tests.rs"]
mod taa_scale_tests;

impl Renderer {
    /// Invalidate every temporal consumer before a deliberate camera cut,
    /// teleport, FOV discontinuity, or world load. Call before the next
    /// `begin_mode_3d`; existing GPU allocations are retained.
    pub fn reset_temporal_history(&mut self) {
        self.taa_current_idx = 0;
        self.taa_frame_index = 0;
        self.taa_history_valid = false;
        self.taa_history_written = false;
        self.ssao_history_idx = 0;
        self.ssao_history_frame = 0;
        self.ssr_history_idx = 0;
        self.ssr_history_valid = false;
        self.probe_history_idx = 0;
        self.probe_frame_index = 0;
        self.probe_history_valid = false;
        self.exposure_current_idx = 0;
        self.exposure_history_valid = false;
        self.exposure_history_written = false;
        self.reset_path_tracing_history(0);
        // The volumetric clouds and fog keep their own history (most cloud pixels are carried
        // over from the frame before; the fog blends 0.9 of it): after a cut they would blend the
        // old place's sky and fog into the new one for several frames.
        self.volumetric_clouds.invalidate_history();
        self.volumetric_fog.invalidate_history();
        self.immediate_motion.reset();
        #[cfg(feature = "models3d")]
        self.invalidate_registered_virtual_hiz(false);
        self.temporal_camera_cut_pending = true;
        self.scene_cover.note_history_reset();
    }

    /// Treat a camera jump as a cut by itself: a camera that moves further than `metres`, or
    /// turns further than `degrees`, from one frame to the next resets the temporal history as
    /// `reset_temporal_history` does (a teleport the game did not announce no longer leaves a
    /// frame of full-screen velocity, motion-blur streaks and ghosting). Off by default, and with
    /// both at 0 or below: a fast camera is not a cut, and only the game knows its own. Ignored
    /// with split views, whose cameras each have their own predecessor.
    pub fn set_auto_camera_cut(&mut self, metres: f32, degrees: f32) {
        let metres = if metres.is_finite() && metres > 0.0 {
            metres
        } else {
            f32::INFINITY
        };
        let degrees = if degrees.is_finite() && degrees > 0.0 {
            degrees.min(180.0)
        } else {
            360.0
        };
        self.auto_camera_cut = (metres.is_finite() || degrees < 360.0).then(|| {
            (
                metres,
                if degrees < 360.0 {
                    degrees.to_radians().cos()
                } else {
                    -2.0
                },
            )
        });
    }

    /// Whether `view` jumped from last frame's view past the `set_auto_camera_cut` limits.
    pub(super) fn camera_jumped(&self, view: &[[f32; 4]; 4]) -> bool {
        let Some((metres, cos_limit)) = self.auto_camera_cut else {
            return false;
        };
        if self.split_view_count() > 1 {
            return false;
        }
        let prev = &self.prev_view_matrix;
        // (a view's rotation rows are the camera's axes; its position is -Rᵀt)
        let position = |m: &[[f32; 4]; 4]| {
            let mut p = [0.0f32; 3];
            for (i, value) in p.iter_mut().enumerate() {
                *value = -(0..3).map(|r| m[i][r] * m[3][r]).sum::<f32>();
            }
            p
        };
        let forward = |m: &[[f32; 4]; 4]| [-m[0][2], -m[1][2], -m[2][2]];
        let (a, b) = (position(prev), position(view));
        let moved = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
        let (fa, fb) = (forward(prev), forward(view));
        let turned_cos = fa[0] * fb[0] + fa[1] * fb[1] + fa[2] * fb[2];
        moved > metres || turned_cos < cos_limit
    }
}

#[cfg(test)]
mod tests {
    use super::{taa_jitter_spread, velocity_reference_projection};
    use crate::renderer::{mat4_mul_vec4, mat4_perspective};

    fn assert_vec2_close(actual: [f32; 2], expected: [f32; 2]) {
        for axis in 0..2 {
            assert!(
                (actual[axis] - expected[axis]).abs() <= 1.0e-6,
                "axis {axis}: {} != {}",
                actual[axis],
                expected[axis]
            );
        }
    }

    fn ndc_to_uv(ndc: [f32; 2]) -> [f32; 2] {
        [ndc[0] * 0.5 + 0.5, 0.5 - ndc[1] * 0.5]
    }

    fn velocity_from_clip(current: [f32; 4], previous: [f32; 4]) -> [f32; 2] {
        [
            (current[0] / current[3] - previous[0] / previous[3]) * 0.5,
            (current[1] / current[3] - previous[1] / previous[3]) * 0.5,
        ]
    }

    fn previous_uv_from_velocity(current_uv: [f32; 2], velocity: [f32; 2]) -> [f32; 2] {
        [current_uv[0] - velocity[0], current_uv[1] + velocity[1]]
    }

    #[test]
    fn native_jitter_uses_a_narrower_aperture_without_reducing_upscale_coverage() {
        assert_eq!(taa_jitter_spread(1.0), 0.5);
        assert_eq!(taa_jitter_spread(0.999), 0.5);
        assert_eq!(taa_jitter_spread(0.998), 1.0);
        assert_eq!(taa_jitter_spread(0.75), 1.0);
        assert_eq!(taa_jitter_spread(0.15), 1.0);
    }

    #[test]
    fn current_minus_previous_velocity_reprojects_with_texture_y_orientation() {
        let current_ndc = [0.6, -0.2];
        let previous_ndc = [-0.2, 0.4];
        let current_clip = [current_ndc[0], current_ndc[1], 0.5, 1.0];
        let previous_clip = [previous_ndc[0], previous_ndc[1], 0.5, 1.0];
        let velocity = velocity_from_clip(current_clip, previous_clip);

        assert_vec2_close(velocity, [0.4, -0.3]);
        assert_vec2_close(
            previous_uv_from_velocity(ndc_to_uv(current_ndc), velocity),
            ndc_to_uv(previous_ndc),
        );
        assert_vec2_close(ndc_to_uv(previous_ndc), [0.4, 0.3]);
    }

    #[test]
    fn current_jitter_on_previous_projection_makes_static_velocity_zero() {
        let projection = mat4_perspective(60.0_f32.to_radians(), 16.0 / 9.0, 0.1, 100.0);
        let jitter = [0.00325, -0.0045];
        // Match the independent current-projection construction in
        // begin_mode_3d; the helper owns only the previous-frame reference.
        let mut current_projection = projection;
        current_projection[2][0] += jitter[0];
        current_projection[2][1] += jitter[1];
        let previous_projection = velocity_reference_projection(projection, jitter);
        let point = [1.25, -0.75, -5.0, 1.0];

        let current_clip = mat4_mul_vec4(&current_projection, &point);
        let previous_clip = mat4_mul_vec4(&previous_projection, &point);
        assert_vec2_close(velocity_from_clip(current_clip, previous_clip), [0.0, 0.0]);

        let uncorrected_previous_clip = mat4_mul_vec4(&projection, &point);
        let jitter_leak = velocity_from_clip(current_clip, uncorrected_previous_clip);
        assert!(
            jitter_leak[0].abs() > 1.0e-4 && jitter_leak[1].abs() > 1.0e-4,
            "negative control did not expose the jitter delta: {jitter_leak:?}"
        );
    }

    /// `set_auto_camera_cut`: a small step is not a cut; a teleport and a sharp turn are; a second
    /// camera in the same frame (a minimap) is not compared; switched off, nothing is.
    #[test]
    fn a_camera_jump_is_a_cut_when_asked_for() {
        use crate::gpu;
        let instance = gpu::Instance::new(gpu::InstanceDescriptor {
            backends: gpu::Backends::all(),
            ..crate::gpu_env::descriptor()
        });
        let Some(adapter) = crate::test_device::found(
            "auto cut: no adapter",
            pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
                .ok(),
        ) else {
            return;
        };
        let Some((device, queue)) = crate::test_device::found(
            "auto cut: no device",
            pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
                required_limits: adapter.limits(),
                ..Default::default()
            }))
            .ok(),
        ) else {
            return;
        };
        let renderer = crate::renderer::Renderer::new_headless(device, queue, 96, 54);
        let mut eng = crate::engine::EngineState::new(renderer);
        eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
        // (eye, target) of the frame's camera, a second camera if any; whether it was a cut
        let frame = |eng: &mut crate::engine::EngineState,
                     eye: [f32; 3],
                     target: [f32; 3],
                     second: Option<[f32; 3]>| {
            eng.begin_frame();
            let r = &mut eng.renderer;
            r.begin_mode_3d(
                eye[0], eye[1], eye[2], target[0], target[1], target[2], 0.0, 1.0, 0.0, 50.0, 0.0,
            );
            if let Some(at) = second {
                r.begin_mode_3d(
                    at[0],
                    at[1],
                    at[2],
                    at[0],
                    0.0,
                    at[2] - 1.0,
                    0.0,
                    1.0,
                    0.0,
                    50.0,
                    0.0,
                );
            }
            r.draw_cube(0.0, 0.5, 0.0, 1.0, 1.0, 1.0, 200.0, 200.0, 200.0, 255.0);
            let cut = r.temporal_camera_cut_active;
            eng.end_frame();
            cut
        };
        eng.renderer.set_auto_camera_cut(5.0, 45.0);
        frame(&mut eng, [0.0, 2.0, 6.0], [0.0, 0.5, 0.0], None);
        assert!(
            !frame(&mut eng, [0.1, 2.0, 6.0], [0.1, 0.5, 0.0], None),
            "a 10 cm step was a cut"
        );
        assert!(
            frame(&mut eng, [20.0, 2.0, 6.0], [20.0, 0.5, 0.0], None),
            "a 20 m teleport was not"
        );
        assert!(
            !frame(&mut eng, [20.1, 2.0, 6.0], [20.1, 0.5, 0.0], None),
            "the frame after it was a cut"
        );
        assert!(
            frame(&mut eng, [20.1, 2.0, 6.0], [26.1, 2.0, 6.0], None),
            "a 90 degree turn was not"
        );
        assert!(
            !frame(
                &mut eng,
                [20.1, 2.0, 6.0],
                [26.1, 2.0, 6.2],
                Some([200.0, 50.0, 0.0])
            ),
            "a second camera in the frame was taken for a jump"
        );
        eng.renderer.set_auto_camera_cut(0.0, 0.0);
        assert!(
            !frame(&mut eng, [90.0, 2.0, 6.0], [90.0, 0.5, 0.0], None),
            "a jump was a cut with it off"
        );
    }
}
