//! Fog start: the height fog of the scene compose (shaders/post.rs) with no
//! density before a distance `d0` from the camera, rising smoothly over `ramp`
//! metres to its full density.
//!
//! Along a view ray at distance `t` the density is `k(p) * w(t)`, `k` the
//! fog's density with its height falloff, and
//!
//! ```text
//! w(t) = 0                 t <= d0
//!        smoothstep(s)     s = (t - d0) / ramp in (0, 1)
//!        1                 t >= d0 + ramp
//! ```
//!
//! The optical depth is the integral of that density along the ray. Shifting
//! the distance (`exp(-k * (d - d0))`) would be right for a hard start only;
//! the ramp needs `W(t) = ∫0^t w`, which has the closed form
//!
//! ```text
//! W(t) = 0                          t <= d0
//!        ramp * (s^3 - s^4 / 2)     in the ramp (∫ 3s^2 - 2s^3)
//!        t - d0 - ramp / 2          after it
//! ```
//!
//! so uniform fog seen at distance `d` keeps `T = exp(-k * W(d))`: half the
//! ramp's length is lost to it, the rest of the ray counts in full. The shader
//! marches only the part of the ray past `d0`, and each step's optical depth
//! is the height density at its middle times `W(b) - W(a)` over the step, so a
//! ramp shorter than a step is integrated exactly. With `d0 = 0` and
//! `ramp = 0`, `W(t) = t` and every step takes its plain length: the march is
//! the one before this setting, bit for bit. [`march`] mirrors the shader.

use super::Renderer;

impl Renderer {
    /// Start the fog at `d0` metres from the camera: no fog before it, full
    /// density `ramp` metres after it, a smoothstep in between, integrated
    /// along each view ray. 0 and 0 (the default) is fog from the camera.
    pub fn set_fog_start(&mut self, d0: f32, ramp: f32) {
        let finite = |value: f32| {
            if value.is_finite() {
                value.max(0.0)
            } else {
                0.0
            }
        };
        self.fog_start = finite(d0);
        self.fog_start_ramp = finite(ramp);
    }
}

/// `W(t)`: the integral of the start ramp's weight from the camera to `t`
/// (mirrors `fog_start_integral` in the scene-compose shader).
#[cfg(test)]
pub(crate) fn fog_start_integral(t: f32, d0: f32, ramp: f32) -> f32 {
    let x = t - d0;
    if x <= 0.0 {
        return 0.0;
    }
    if x >= ramp {
        return x - 0.5 * ramp;
    }
    let s = x / ramp;
    ramp * s * s * s * (1.0 - 0.5 * s)
}

/// The fog part of the scene-compose shader for one pixel, on the CPU:
/// transmittance and in-scattered light (per unit of fog colour) for a ray of
/// length `dist` from a camera at height `cam_y` along a direction with
/// vertical component `dir_y`.
#[cfg(test)]
pub(crate) struct Fog {
    pub density: f32,
    pub height_ref: f32,
    pub height_falloff: f32,
    pub d0: f32,
    pub ramp: f32,
}

#[cfg(test)]
pub(crate) fn march(fog: &Fog, cam_y: f32, dir_y: f32, dist: f32) -> (f32, f32) {
    let d0 = fog.d0.max(0.0);
    let ramp = fog.ramp.max(0.0);
    if dist <= d0 {
        return (1.0, 0.0);
    }
    let n_steps = 16u32;
    let step_size = (dist - d0) / n_steps as f32;
    let (mut transmittance, mut in_scatter) = (1.0f32, 0.0f32);
    for i in 0..n_steps {
        let t = d0 + (i as f32 + 0.5) * step_size;
        let a = d0 + i as f32 * step_size;
        let path = if a >= d0 + ramp {
            step_size
        } else {
            fog_start_integral(a + step_size, d0, ramp) - fog_start_integral(a, d0, ramp)
        };
        let y = cam_y + dir_y * t;
        let height_fade = (-fog.height_falloff * (y - fog.height_ref).max(0.0)).exp();
        let local_density = fog.density * height_fade;
        let step_extinction = (-local_density * path).exp();
        in_scatter += local_density * path * transmittance;
        transmittance *= step_extinction;
    }
    (transmittance, in_scatter)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shader's march before the fog start existed, as it was.
    fn march_before(fog: &Fog, cam_y: f32, dir_y: f32, dist: f32) -> (f32, f32) {
        let n_steps = 16u32;
        let step_size = dist / n_steps as f32;
        let (mut transmittance, mut in_scatter) = (1.0f32, 0.0f32);
        for i in 0..n_steps {
            let t = (i as f32 + 0.5) * step_size;
            let y = cam_y + dir_y * t;
            let height_fade = (-fog.height_falloff * (y - fog.height_ref).max(0.0)).exp();
            let local_density = fog.density * height_fade;
            let step_extinction = (-local_density * step_size).exp();
            in_scatter += local_density * step_size * transmittance;
            transmittance *= step_extinction;
        }
        (transmittance, in_scatter)
    }

    fn weight(t: f64, d0: f64, ramp: f64) -> f64 {
        if t <= d0 {
            0.0
        } else if t >= d0 + ramp {
            1.0
        } else {
            let s = (t - d0) / ramp;
            s * s * (3.0 - 2.0 * s)
        }
    }

    /// The reference, in f64: Simpson's rule on the weight itself over the
    /// ramp (where it is smooth), and the length of the ray past it, where it is 1.
    fn integral_numeric(t: f64, d0: f64, ramp: f64) -> f64 {
        let end = t.min(d0 + ramp);
        let ramp_part = if end > d0 {
            let n = 2_000;
            let h = (end - d0) / n as f64;
            let mut sum = weight(d0, d0, ramp) + weight(end, d0, ramp);
            for i in 1..n {
                sum += weight(d0 + i as f64 * h, d0, ramp) * if i % 2 == 1 { 4.0 } else { 2.0 };
            }
            sum * h / 3.0
        } else {
            0.0
        };
        ramp_part + (t - d0 - ramp).max(0.0)
    }

    fn fog(density: f32, height_falloff: f32, d0: f32, ramp: f32) -> Fog {
        Fog {
            density,
            height_ref: 0.0,
            height_falloff,
            d0,
            ramp,
        }
    }

    #[test]
    fn the_closed_form_is_the_integral_of_the_ramp() {
        for (d0, ramp) in [
            (0.0, 0.0),
            (0.0, 30.0),
            (100.0, 0.0),
            (120.0, 40.0),
            (5.0, 0.5),
        ] {
            for t in [
                0.0, 3.0, 5.2, 99.0, 100.0, 110.0, 130.0, 159.9, 160.0, 400.0, 5000.0,
            ] {
                let closed = fog_start_integral(t as f32, d0 as f32, ramp as f32) as f64;
                let numeric = integral_numeric(t, d0, ramp);
                assert!(
                    (closed - numeric).abs() <= 1e-3 + 1e-6 * t,
                    "d0 {d0} ramp {ramp} t {t}: closed {closed} numeric {numeric}"
                );
            }
        }
    }

    #[test]
    fn the_shader_has_the_same_integral_and_march() {
        let shader = crate::renderer::SCENE_COMPOSE_SHADER_WGSL;
        for line in [
            "    let x = t - d0;",
            "    if (x <= 0.0) {",
            "    if (x >= ramp) {",
            "        return x - 0.5 * ramp;",
            "    let s = x / ramp;",
            "    return ramp * s * s * s * (1.0 - 0.5 * s);",
            "        let fog_d0 = max(u.fog_start.x, 0.0);",
            "        let fog_ramp = max(u.fog_start.y, 0.0);",
            "        } else if (dist > fog_d0) {",
            "        let step_size = (dist - fog_d0) / f32(n_steps);",
            "            let t = fog_d0 + (f32(i) + 0.5) * step_size;",
            "            let a = fog_d0 + f32(i) * step_size;",
            "                a >= fog_d0 + fog_ramp,",
            "            let step_extinction = exp(-local_density * path);",
            "            in_scatter += u.fog_color_density.rgb * local_density * path * transmittance;",
        ] {
            assert!(shader.contains(line), "the shader lost {line:?}");
        }
    }

    #[test]
    fn no_start_is_the_march_as_it_was() {
        for (density, falloff) in [(0.0003, 0.0), (0.02, 0.25), (0.055, 0.0), (1.5, 0.8)] {
            let fog = fog(density, falloff, 0.0, 0.0);
            for (cam_y, dir_y) in [(1.6, 0.0), (1.6, -0.2), (30.0, 0.4), (-2.0, 0.05)] {
                for dist in [0.0, 0.3, 7.0, 140.0, 2500.0, 30_000.0] {
                    let now = march(&fog, cam_y, dir_y, dist);
                    let before = march_before(&fog, cam_y, dir_y, dist);
                    assert_eq!(now.0.to_bits(), before.0.to_bits(), "{dist}");
                    assert_eq!(now.1.to_bits(), before.1.to_bits(), "{dist}");
                }
            }
        }
    }

    #[test]
    fn nothing_before_the_start() {
        let fog = fog(0.5, 0.0, 120.0, 30.0);
        for dist in [0.0, 1.0, 60.0, 119.99, 120.0] {
            assert_eq!(march(&fog, 1.6, 0.0, dist), (1.0, 0.0), "{dist}");
        }
        // A metre past it the ramp has barely begun: W = 30 (s^3 - s^4 / 2), s = 1 / 30.
        let (t, _) = march(&fog, 1.6, 0.0, 121.0);
        let s = 1.0f32 / 30.0;
        let exact = (-0.5 * 30.0 * (s * s * s - 0.5 * s * s * s * s)).exp();
        assert!(t < 1.0 && (t - exact).abs() < 1e-6, "{t} vs {exact}");
    }

    #[test]
    fn uniform_fog_keeps_the_exact_optical_depth() {
        // Without height falloff each step's path is exact, so the whole ray's
        // transmittance is exp(-k W(d)), however short the ramp against a step.
        let k = 0.0003;
        for (d0, ramp) in [
            (0.0, 0.0),
            (120.0, 0.0),
            (120.0, 30.0),
            (100.0, 400.0),
            (5.0, 0.01),
        ] {
            let fog = fog(k, 0.0, d0, ramp);
            for dist in [130.0, 150.0, 500.0, 2000.0, 12_000.0] {
                let (t, scatter) = march(&fog, 1.6, 0.1, dist);
                let exact =
                    (-(k as f64) * integral_numeric(dist as f64, d0 as f64, ramp as f64)).exp();
                assert!(
                    (t as f64 - exact).abs() < 2e-5,
                    "d0 {d0} ramp {ramp} dist {dist}: {t} vs {exact}"
                );
                // The in-scatter of the march is the first-order (Riemann)
                // sum of the same extinction: it never passes 1 - T by much.
                assert!(scatter >= 1.0 - t - 1e-5 && scatter <= (1.0 - t) * 1.2 + 1e-5);
            }
        }
    }

    #[test]
    fn a_later_start_never_adds_fog() {
        let base = fog(0.01, 0.1, 0.0, 0.0);
        let late = fog(0.01, 0.1, 100.0, 50.0);
        for dist in [50.0, 120.0, 200.0, 1000.0] {
            assert!(march(&late, 1.6, 0.02, dist).0 >= march(&base, 1.6, 0.02, dist).0);
        }
    }

    #[test]
    fn bad_values_mean_from_the_camera() {
        assert_eq!(fog_start_integral(10.0, 0.0, 0.0), 10.0);
        assert_eq!(fog_start_integral(10.0, 0.0, 4.0), 8.0);
        assert_eq!(fog_start_integral(10.0, 12.0, 4.0), 0.0);
    }
}

#[cfg(test)]
#[path = "fog_start_picture.rs"]
mod picture;
