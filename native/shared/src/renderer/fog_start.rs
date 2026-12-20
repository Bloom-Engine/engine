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
//! ramp's length is lost to it, the rest of the ray counts in full.
//!
//! With a start set the shader does not march. Pixels nearer than `d0` take
//! no fog at all. Uniform fog is `exp(-k * W(d))`. Height fog's density
//! `k * exp(-f * max(y - y_ref, 0))` is exponential along a straight ray
//! where it is above the reference, so past the ramp (`w = 1`) its integral
//! is closed form, split where the ray crosses the reference height. Over the
//! ramp itself, each of 1 to 8 steps takes `W(b) - W(a)` times the density at
//! its centroid of weight, as many as the density's change over the ramp needs. The fog's
//! colour is the same everywhere, so the light scattered in is that colour
//! times `1 - T`, exactly.
//!
//! With `d0 = 0` and `ramp = 0` (no start) the shader keeps the 16-step march
//! it always had, bit for bit. [`march`] mirrors the shader.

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
    if d0 == 0.0 && ramp == 0.0 {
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
        return (transmittance, in_scatter);
    }
    if dist <= d0 {
        return (1.0, 0.0);
    }
    let depth = fog.density
        * fog_start_depth(
            dist,
            d0,
            ramp,
            cam_y - fog.height_ref,
            dir_y,
            fog.height_falloff,
        );
    let transmittance = (-depth).exp();
    (transmittance, 1.0 - transmittance)
}

/// The height fade's integral from `a` to `b` along the ray (mirrors `fog_height_span`).
#[cfg(test)]
fn fog_height_span(a: f32, b: f32, h0: f32, dy: f32, f: f32) -> f32 {
    if b <= a {
        return 0.0;
    }
    let (mut lo, mut hi, mut below) = (a, b, 0.0);
    if dy.abs() > 1e-6 {
        let m = (-h0 / dy).clamp(a, b);
        if dy > 0.0 {
            below = m - a;
            lo = m;
        } else {
            below = b - m;
            hi = m;
        }
    } else if h0 <= 0.0 {
        return b - a;
    }
    if hi <= lo {
        return below;
    }
    let len = hi - lo;
    let x = f * dy * len;
    if x.abs() < 1e-3 {
        return below + len * (-f * (h0 + dy * (lo + 0.5 * len)).max(0.0)).exp();
    }
    let top = (-f * (h0 + dy * lo).max(0.0)).exp();
    let bottom = (-f * (h0 + dy * hi).max(0.0)).exp();
    below + (top - bottom) / x * len
}

/// The optical depth per unit of density past the start (mirrors `fog_start_depth`).
#[cfg(test)]
fn fog_start_depth(dist: f32, d0: f32, ramp: f32, h0: f32, dy: f32, f: f32) -> f32 {
    if f <= 0.0 {
        return fog_start_integral(dist, d0, ramp);
    }
    let ramp_end = dist.min(d0 + ramp);
    let mut depth = 0.0;
    if ramp_end > d0 {
        let span = ramp_end - d0;
        let n = ((f * dy).abs() * span * 4.0).ceil().clamp(1.0, 8.0) as u32;
        let h = span / n as f32;
        for i in 0..n {
            let sa = i as f32 * h / ramp;
            let sb = ((i + 1) as f32 * h / ramp).min(1.0);
            let qa = sa * sa * sa * (1.0 - 0.5 * sa);
            let qb = sb * sb * sb * (1.0 - 0.5 * sb);
            let pa = sa * sa * sa * sa * (0.75 - 0.4 * sa);
            let pb = sb * sb * sb * sb * (0.75 - 0.4 * sb);
            let w = qb - qa;
            let centre = d0
                + ramp
                    * if w > 0.0 {
                        (pb - pa) / w
                    } else {
                        0.5 * (sa + sb)
                    };
            depth += ramp * w * (-f * (h0 + dy * centre).max(0.0)).exp();
        }
    }
    depth + fog_height_span(d0 + ramp, dist, h0, dy, f)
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
            "        if (fog_d0 == 0.0 && fog_ramp == 0.0) {",
            "        let step_size = dist / f32(n_steps);",
            "            let t = (f32(i) + 0.5) * step_size;",
            "            let step_extinction = exp(-local_density * step_size);",
            "        } else if (dist > fog_d0) {",
            "        let transmittance = exp(-depth);",
            "        color = color * transmittance + u.fog_color_density.rgb * (1.0 - transmittance);",
            "        return fog_start_integral(dist, d0, ramp);",
            "        let n = u32(clamp(ceil(abs(f * dy) * span * 4.0), 1.0, 8.0));",
            "            let centre = d0 + ramp * select(0.5 * (sa + sb), (pb - pa) / w, w > 0.0);",
            "            depth += ramp * w * exp(-f * max(h0 + dy * centre, 0.0));",
            "    return depth + fog_height_span(d0 + ramp, dist, h0, dy, f);",
            "        let m = clamp(-h0 / dy, a, b);",
            "        return below + len * exp(-f * max(h0 + dy * (lo + 0.5 * len), 0.0));",
            "    return below + (top - bottom) / x * len;",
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
                // The in-scatter is 1 - T (from the camera, the march's
                // first-order sum of the same extinction, never far past it).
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

    /// The reference optical depth in f64: Simpson's rule on the density times the ramp's
    /// weight, fine enough for the ramp's smoothstep and the height fade's exponential, with
    /// the ray's crossing of the reference height as a break.
    fn depth_numeric(fog: &Fog, cam_y: f64, dir_y: f64, dist: f64) -> f64 {
        let (d0, ramp) = (fog.d0 as f64, fog.ramp as f64);
        let density = |t: f64| {
            let y = cam_y + dir_y * t - fog.height_ref as f64;
            fog.density as f64
                * (-(fog.height_falloff as f64) * y.max(0.0)).exp()
                * weight(t, d0, ramp)
        };
        let mut breaks = vec![d0.min(dist), (d0 + ramp).min(dist), dist];
        if dir_y != 0.0 {
            let cross = (fog.height_ref as f64 - cam_y) / dir_y;
            if cross > d0 && cross < dist {
                breaks.push(cross);
            }
        }
        breaks.sort_by(f64::total_cmp);
        breaks
            .windows(2)
            .map(|w| {
                let n = 4_000;
                let h = (w[1] - w[0]) / n as f64;
                let mut sum = density(w[0]) + density(w[1]);
                for i in 1..n {
                    sum += density(w[0] + i as f64 * h) * if i % 2 == 1 { 4.0 } else { 2.0 };
                }
                sum * h / 3.0
            })
            .sum()
    }

    /// The step-weighted march of #860 (16 steps over the part past d0), the bar the closed
    /// form has to meet.
    fn march_860(fog: &Fog, cam_y: f32, dir_y: f32, dist: f32) -> f32 {
        let (d0, ramp) = (fog.d0, fog.ramp);
        let step_size = (dist - d0) / 16.0;
        let mut transmittance = 1.0f32;
        for i in 0..16 {
            let t = d0 + (i as f32 + 0.5) * step_size;
            let a = d0 + i as f32 * step_size;
            let path = if a >= d0 + ramp {
                step_size
            } else {
                fog_start_integral(a + step_size, d0, ramp) - fog_start_integral(a, d0, ramp)
            };
            let y = cam_y + dir_y * t;
            let fade = (-fog.height_falloff * (y - fog.height_ref).max(0.0)).exp();
            transmittance *= (-fog.density * fade * path).exp();
        }
        transmittance
    }

    #[test]
    fn height_fog_past_a_start_is_the_integral_and_never_worse_than_the_march() {
        let mut worst = 0.0f64;
        for (density, falloff, d0, ramp) in [
            (0.002, 0.05, 120.0, 40.0),
            (0.01, 0.25, 120.0, 40.0),
            (0.02, 0.8, 20.0, 5.0),
            (0.0005, 0.01, 300.0, 200.0),
            (0.05, 0.1, 10.0, 0.0),
        ] {
            let fog = Fog {
                density,
                height_ref: 2.0,
                height_falloff: falloff,
                d0,
                ramp,
            };
            for (cam_y, dir_y) in [
                (1.6, 0.0),
                (1.6, 0.05),
                (1.6, -0.01),
                (30.0, -0.2),
                (30.0, 0.4),
                (-5.0, 0.1),
                (2.0, 1e-7),
            ] {
                for dist in [
                    d0 + 0.5,
                    d0 + 0.5 * ramp + 1.0,
                    d0 + ramp + 3.0,
                    600.0,
                    4000.0,
                ] {
                    if dist <= d0 {
                        continue;
                    }
                    let (t, scatter) = march(&fog, cam_y, dir_y, dist);
                    assert_eq!(scatter, 1.0 - t);
                    let exact =
                        (-depth_numeric(&fog, cam_y as f64, dir_y as f64, dist as f64)).exp();
                    let error = (t as f64 - exact).abs();
                    let before = (march_860(&fog, cam_y, dir_y, dist) as f64 - exact).abs();
                    worst = worst.max(error);
                    assert!(
                        error <= before.max(2e-4),
                        "{density} {falloff} {d0} {ramp} y {cam_y} dy {dir_y} d {dist}: \
                         T {t} vs {exact} (the march was {before} off)"
                    );
                }
            }
        }
        println!("height fog past a start: worst |T - exact| {worst:.2e}");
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
