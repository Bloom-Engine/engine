//! When a sun change re-bakes the sky (issue 375). `set_sun_direction` used to mark the sky view dirty
//! on any change of direction or intensity, and a dirty sky re-bakes the sky-view LUT, the procedural
//! IBL (its prefilter mips and diffuse) and the sun-shaft and fog tints. A game that eases the sun's
//! intensity every frame (an exposure-scaled sky) or turns the hour a little each frame paid all of
//! that every frame.
//!
//! The bake now waits until the sun has moved from the value last baked by more than an angle or a
//! relative intensity: 0.02 degrees and 0.5% by default, settable (`light_config` keys 10 and 11). The
//! difference is taken from the last BAKED value, not from the last call, so many small steps add up
//! and bake once they pass the threshold; a pending change is never lost. What it costs: the sky LUT,
//! the IBL and the derived tints are up to that much behind the sun. The sun disk itself is drawn from
//! the current direction every frame.

/// Default angle the sun may turn from its baked direction before the sky re-bakes, in degrees.
pub(crate) const DEFAULT_DEGREES: f32 = 0.02;
/// Default relative change of the sun's intensity from its baked value before the sky re-bakes.
pub(crate) const DEFAULT_RELATIVE: f32 = 0.005;

#[derive(Clone, Copy, Debug)]
pub(crate) struct SunRebake {
    /// Direction (unit) and intensity of the last bake; `None` before the first.
    baked: Option<([f32; 3], f32)>,
    max_degrees: f32,
    max_relative: f32,
}

impl Default for SunRebake {
    fn default() -> Self {
        Self {
            baked: None,
            max_degrees: DEFAULT_DEGREES,
            max_relative: DEFAULT_RELATIVE,
        }
    }
}

impl SunRebake {
    /// Whether the sun at `direction` (unit) and `intensity` is far enough from the last bake to
    /// bake again. With both thresholds 0, any change does, as before.
    pub(crate) fn due(&self, direction: [f32; 3], intensity: f32) -> bool {
        let Some((baked_direction, baked_intensity)) = self.baked else {
            return true;
        };
        if self.max_degrees <= 0.0 && self.max_relative <= 0.0 {
            return direction != baked_direction || intensity != baked_intensity;
        }
        // The angle from the cross and dot products: at a few hundredths of a degree, 1 - cos is
        // the size of f32 rounding, the cross product's length is not.
        let a = direction.map(f64::from);
        let b = baked_direction.map(f64::from);
        let cross = [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ];
        let sin = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
        let cos = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let angle = sin.atan2(cos).to_degrees();
        // A NaN direction compares unequal to everything: bake (as an exact compare would).
        if angle.is_nan() || angle > f64::from(self.max_degrees) {
            return true;
        }
        let change = (f64::from(intensity) - f64::from(baked_intensity)).abs();
        change > f64::from(self.max_relative) * f64::from(baked_intensity).abs().max(1e-6)
            || change.is_nan()
    }

    /// The sky was baked from this sun.
    pub(crate) fn baked(&mut self, direction: [f32; 3], intensity: f32) {
        self.baked = Some((direction, intensity));
    }

    pub(crate) fn set_degrees(&mut self, degrees: f32) {
        self.max_degrees = if degrees.is_finite() {
            degrees.clamp(0.0, 10.0)
        } else {
            DEFAULT_DEGREES
        };
    }

    pub(crate) fn set_relative(&mut self, relative: f32) {
        self.max_relative = if relative.is_finite() {
            relative.clamp(0.0, 0.5)
        } else {
            DEFAULT_RELATIVE
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn direction(degrees: f32) -> [f32; 3] {
        let r = degrees.to_radians();
        [r.sin(), r.cos(), 0.0]
    }

    #[test]
    fn the_first_sun_bakes_and_the_same_sun_does_not() {
        let mut rebake = SunRebake::default();
        assert!(rebake.due(direction(30.0), 1.0));
        rebake.baked(direction(30.0), 1.0);
        assert!(!rebake.due(direction(30.0), 1.0));
    }

    #[test]
    fn small_steps_add_up_from_the_baked_value() {
        let mut rebake = SunRebake::default();
        rebake.baked(direction(30.0), 1.0);
        // 0.006 degrees a frame: under the threshold each frame, past it (0.024) on the fourth.
        let mut baked_at = None;
        for frame in 1..=10 {
            let now = direction(30.0 + 0.006 * frame as f32);
            if rebake.due(now, 1.0) {
                baked_at = Some(frame);
                break;
            }
        }
        assert_eq!(baked_at, Some(4));
    }

    #[test]
    fn intensity_bakes_past_its_relative_threshold() {
        let mut rebake = SunRebake::default();
        rebake.baked(direction(30.0), 2.0);
        assert!(!rebake.due(direction(30.0), 2.009));
        assert!(rebake.due(direction(30.0), 2.011));
        assert!(rebake.due(direction(30.0), 1.989));
        // Accumulated: each step 0.2%, the third passes 0.5% of the baked 2.0.
        assert!(!rebake.due(direction(30.0), 2.004));
        assert!(!rebake.due(direction(30.0), 2.008));
        assert!(rebake.due(direction(30.0), 2.012));
    }

    #[test]
    fn zero_thresholds_bake_on_any_change() {
        let mut rebake = SunRebake::default();
        rebake.set_degrees(0.0);
        rebake.set_relative(0.0);
        rebake.baked(direction(30.0), 1.0);
        assert!(!rebake.due(direction(30.0), 1.0));
        assert!(rebake.due(direction(30.0), 1.0 + f32::EPSILON));
        assert!(rebake.due(direction(30.0001), 1.0));
    }

    fn engine() -> Option<crate::engine::EngineState> {
        use crate::gpu;
        let instance = gpu::Instance::new(gpu::InstanceDescriptor {
            backends: gpu::Backends::all(),
            ..gpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = crate::test_device::found(
            "sun_rebake.rs: no adapter",
            pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
                .ok(),
        )?;
        if adapter.get_info().device_type == gpu::DeviceType::Cpu && !crate::test_device::required()
        {
            crate::test_device::proved_nothing("sun_rebake.rs: only a software adapter");
            return None;
        }
        let (device, queue) = crate::test_device::found(
            "sun_rebake.rs: no device",
            pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
                label: Some("sun_rebake_test"),
                required_limits: adapter.limits(),
                ..Default::default()
            }))
            .ok(),
        )?;
        Some(crate::engine::EngineState::new(
            crate::renderer::Renderer::new_headless(device, queue, 64, 64),
        ))
    }

    /// The renderer's own path: an eased intensity and a creeping sun leave the sky clean
    /// until they pass the threshold from the last bake.
    #[test]
    fn the_renderer_bakes_the_sky_only_past_the_threshold() {
        let Some(mut eng) = engine() else {
            return;
        };
        let r = &mut eng.renderer;
        r.set_procedural_sky(true, 1.0, 1.0, 0.3);
        r.set_sun_direction(0.5, 0.8, 0.2, 1.0);
        assert!(r.sky_view_dirty);
        r.maybe_update_sky_view_lut();
        assert!(!r.sky_view_dirty);
        // The same sun, and an intensity eased by 0.12% a call: clean until past 0.5% from the
        // bake (0.48% at step 4, 0.6% at step 5).
        let mut dirty_at = None;
        for step in 1..=10 {
            r.set_sun_direction(0.5, 0.8, 0.2, 1.0 + 0.0012 * step as f32);
            if r.sky_view_dirty {
                dirty_at = Some(step);
                break;
            }
        }
        assert_eq!(dirty_at, Some(5));
        r.maybe_update_sky_view_lut();
        r.set_sun_direction(0.5, 0.8, 0.2, 1.006);
        assert!(!r.sky_view_dirty, "the same sun as the bake");
    }

    /// The shadow cascades keep the direction they were drawn from while the light creeps, and
    /// take the new one once it has turned past the hold from there.
    #[test]
    fn the_shadow_light_hold_adds_up_from_the_drawn_direction() {
        let Some(mut eng) = engine() else {
            return;
        };
        eng.renderer.set_shadows_enabled(true);
        let mut drawn = Vec::new();
        for step in 0..8 {
            let angle = (30.0f64 + 0.006 * step as f64).to_radians();
            eng.begin_frame();
            let r = &mut eng.renderer;
            r.begin_mode_3d(4.0, 3.0, 6.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
            r.set_directional_light(angle.sin(), -angle.cos(), 0.0, 255.0, 250.0, 240.0, 1.0);
            r.draw_cube(0.0, 0.5, 0.0, 1.0, 1.0, 1.0, 200.0, 60.0, 60.0, 255.0);
            r.end_mode_3d();
            eng.end_frame();
            drawn.push(eng.renderer.shadow_map.rendered_light_dir);
        }
        // Steps of 0.006 degrees: drawn at step 0, held through step 3 (0.018), redrawn at step 4
        // (0.024 from step 0), held again through step 7 (0.018 from step 4).
        assert!(drawn[0].is_some());
        for step in 1..4 {
            assert_eq!(drawn[step], drawn[0], "step {step}");
        }
        assert_ne!(drawn[4], drawn[0]);
        for step in 5..8 {
            assert_eq!(drawn[step], drawn[4], "step {step}");
        }
    }

    #[test]
    fn a_nan_sun_bakes() {
        let mut rebake = SunRebake::default();
        rebake.baked(direction(30.0), 1.0);
        assert!(rebake.due([f32::NAN, 1.0, 0.0], 1.0));
    }
}
