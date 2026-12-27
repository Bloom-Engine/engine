//! Further settings of the sky's air and clouds, all off by default, and the uniform values they
//! turn into (kept apart from the passes that read them, so they can be tested without a GPU).

use super::atmosphere_lut::{AERIAL_FAR_KM, AERIAL_MAX_DIST_KM};
use super::volumetric_clouds::VolumetricClouds;
use super::Renderer;

/// The depth key TAA gives the sky, in metres along the view (`TAA_SKY_KEY` in
/// `shaders/post_taa.rs`). With `set_taa_far_match`, every surface's key ends here too
/// where two are compared.
const TAA_SKY_KEY: f32 = 10_000.0;
/// No surface's key reaches this (the shader's largest is 1e6): the limit does nothing.
const TAA_NO_FAR_LIMIT: f32 = 1.0e30;

/// The farthest depth key TAA tells apart (`TaaParams::options.y`).
pub(super) fn taa_far_key(far_match: bool) -> f32 {
    if far_match {
        TAA_SKY_KEY
    } else {
        TAA_NO_FAR_LIMIT
    }
}

/// The largest number the depth history's half floats hold.
const TAA_LAST_STORED_KEY: f32 = 65_504.0;

/// The farthest depth key TAA stores (`TaaParams::options.z`). The bokeh takes the stored key for
/// the distance, so the far match leaves it true as far as the texture can hold it; without the
/// match nothing is limited, as ever, and a key beyond that is stored as infinity.
pub(super) fn taa_far_stored(far_match: bool) -> f32 {
    if far_match {
        TAA_LAST_STORED_KEY
    } else {
        TAA_NO_FAR_LIMIT
    }
}

/// The aerial volume's range as its shaders read it, in km: above 0, that far in even slices;
/// below 0 (`set_aerial_far`), as far as its size in slices spread quadratically.
pub(super) fn aerial_range(far: bool) -> f32 {
    if far {
        -AERIAL_FAR_KM
    } else {
        AERIAL_MAX_DIST_KM
    }
}

/// `CloudParams::air`: whether the clouds are seen through the aerial volume, and its range.
pub(super) fn cloud_air(on: bool, far: bool) -> [f32; 4] {
    [f32::from(u8::from(on)), aerial_range(far), 0.0, 0.0]
}

/// `CloudParams::amb_tint`; (1, 1, 1, 0) leaves the clouds as they are.
pub(super) fn ambient_tint(tint: [f32; 3], depth_history: bool) -> [f32; 4] {
    // (NaN passes through clamp, and infinity is no tint either)
    let [r, g, b] = tint.map(|c| {
        if c.is_finite() {
            c.clamp(0.0, 4.0)
        } else {
            1.0
        }
    });
    [r, g, b, f32::from(u8::from(depth_history))]
}

/// The clouds' `sun_dir` (unit, toward the light; w = 1 while it lights them) and `sun_color`.
type SunUniforms = ([f32; 4], [f32; 4]);

/// `dir` at length 1; zero stays zero.
fn unit(dir: [f32; 3]) -> [f32; 3] {
    let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    let inv_len = if len > 1e-6 { 1.0 / len } else { 0.0 };
    dir.map(|c| c * inv_len)
}

/// The largest component of a direction `unit` takes as it is: its square neither vanishes nor
/// overflows, and the length is above `unit`'s limit.
const PLAIN_LENGTHS: std::ops::Range<f32> = 1.0e-3..1.0e15;

/// `dir` at length 1, however short or long; None for zero and for values that are not finite.
/// The usual lengths go through `unit` alone and give the numbers it gives the key light.
fn unit_of_any_length(dir: [f32; 3]) -> Option<[f32; 3]> {
    let largest = dir.iter().fold(0.0f32, |most, c| most.max(c.abs()));
    if largest == 0.0 || !dir.iter().all(|c| c.is_finite()) {
        return None;
    }
    Some(if PLAIN_LENGTHS.contains(&largest) {
        unit(dir)
    } else {
        unit(dir.map(|c| c / largest))
    })
}

/// The scene's key light on the clouds, `strength` the clouds' sun multiplier: out at the horizon.
pub(super) fn key_sun(light_dir: [f32; 4], light_color: [f32; 4], strength: f32) -> SunUniforms {
    let [x, y, z] = unit([light_dir[0], light_dir[1], light_dir[2]]);
    let k = (light_dir[3] * strength).max(0.0);
    let on = y > 0.0 && k > 0.0;
    let [r, g, b, _] = light_color;
    (
        [x, y, z, f32::from(u8::from(on))],
        [r * k, g * k, b * k, 0.0],
    )
}

/// Degrees below the horizon at which the clouds' own sun begins to fade, and is gone. Clouds are
/// lit after the ground has lost the sun: the horizon seen from 1.2 km up dips 1.1 degrees, from
/// 8 km 2.9, and the air bends the light by about another half.
const SUN_FADES: f32 = 1.0;
const SUN_GONE: f32 = 4.0;

/// A sun for the volumetric clouds alone (`set_volumetric_cloud_sun`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub(super) struct CloudSun {
    /// Toward it, unit length.
    dir: [f32; 3],
    /// Linear.
    color: [f32; 3],
    intensity: f32,
}

impl CloudSun {
    /// None for a direction of zero and for values that are not finite.
    fn new(dir: [f32; 3], color: [f32; 3], intensity: f32) -> Option<Self> {
        let dir = unit_of_any_length(dir)?;
        let numbers = color.iter().all(|c| c.is_finite()) && intensity.is_finite();
        numbers.then(|| Self {
            dir,
            color: color.map(|c| c.max(0.0)),
            intensity: intensity.clamp(0.0, 10_000.0),
        })
    }

    /// The share of its light the clouds get: all to `SUN_FADES` below the horizon, none from
    /// `SUN_GONE` on.
    fn share(&self) -> f32 {
        let (from, to) = (SUN_FADES.to_radians().sin(), SUN_GONE.to_radians().sin());
        let t = ((-self.dir[1] - from) / (to - from)).clamp(0.0, 1.0);
        1.0 - t * t * (3.0 - 2.0 * t)
    }

    /// What `key_sun` gives for the key light. Above the horizon the same light gives the same
    /// numbers. The direction never sinks below `SUN_GONE`: the march's steps toward the sun also
    /// stand in for the sky's way into a cloud, which must not turn upside down.
    pub(super) fn light(&self, strength: f32) -> SunUniforms {
        let k = (self.intensity * strength).max(0.0) * self.share();
        let lowest = -SUN_GONE.to_radians().sin();
        let [x, y, z] = if self.dir[1] >= lowest {
            self.dir
        } else {
            let (flat, wide) = (
                self.dir[0].hypot(self.dir[2]),
                (1.0 - lowest * lowest).sqrt(),
            );
            if flat > 1e-6 {
                [self.dir[0] / flat * wide, lowest, self.dir[2] / flat * wide]
            } else {
                [wide, lowest, 0.0]
            }
        };
        (
            [x, y, z, f32::from(u8::from(k > 0.0))],
            [self.color[0] * k, self.color[1] * k, self.color[2] * k, 0.0],
        )
    }
}

impl VolumetricClouds {
    /// Whether the sun was taken; one that is refused leaves the last.
    fn take_sun(&mut self, dir: [f32; 3], color: [f32; 3], intensity: f32) -> bool {
        let sun = CloudSun::new(dir, color, intensity);
        if sun.is_some() {
            self.own_sun = sun;
        }
        sun.is_some()
    }
}

impl Renderer {
    /// Beyond 10 km (10,000 units along the view) every depth counts as equally far in TAA's depth
    /// test, as the sky does: a sea or a plain that reaches further keeps its history along the
    /// horizon. Off by default. Perspective cameras only.
    pub fn set_taa_far_match(&mut self, on: bool) {
        self.taa_far_match = on;
    }

    /// The aerial perspective out to 160 km instead of 32 km, its 32 slices spread quadratically
    /// (finer near, coarser far). Past the range everything wears the last slice's haze, while the
    /// sky at the horizon has the whole path's: from 1.5 km up, sea 50 to 140 km out met it in a
    /// hard line. Off by default; the cost is the same.
    pub fn set_aerial_far(&mut self, on: bool) {
        self.aerial_far = on;
    }

    /// The aerial perspective (`set_aerial_perspective_strength`) before the volumetric clouds
    /// too, read from the same volume at each cloud's mean distance. Needs the procedural sky.
    /// Not on the clouds in the environment. Off by default.
    pub fn set_cloud_aerial_perspective(&mut self, on: bool) {
        self.volumetric_clouds.aerial = on;
    }

    /// A factor on the volumetric clouds' ambient light (the sky's and the scene's ambient, not the
    /// sun's or the point lights'), linear rgb, each 0 to 4: at a low sun the orange sunlight and
    /// the blue sky add up to mauve in a cloud's shade, which a tint takes out without touching
    /// the ground. (1, 1, 1), the default, is no tint.
    pub fn set_volumetric_cloud_ambient_tint(&mut self, r: f32, g: f32, b: f32) {
        self.volumetric_clouds.ambient_tint = [r, g, b];
    }

    /// Where this frame's march missed the cloud a pixel's history still holds, keep the history's
    /// distance as well: thin clouds before the ground or the sea no longer come apart in
    /// squares. Off by default.
    pub fn set_volumetric_cloud_depth_history(&mut self, on: bool) {
        self.volumetric_clouds.depth_history = on;
    }

    /// Light the volumetric clouds, on screen and in the environment, by a sun of their own in
    /// place of the key light (`set_directional_light`), until `clear_volumetric_cloud_sun`. `dir`
    /// points toward it (any length), `color` is linear, `intensity` in the key light's units;
    /// `set_volumetric_cloud_light`'s sun multiplier applies to it too. Down to 1 degree below the
    /// horizon it lights the clouds in full, from 4 degrees on not at all. Nothing else takes it:
    /// not the ground, nor the cloud shadows on it, the sky, its haze or the sun shafts. A
    /// direction of zero, or a value that is not finite, leaves everything as it was and returns
    /// false.
    ///
    /// As with the key light, a change comes in as the clouds are marched again (a turn is 16
    /// frames, 64 at low quality, and brings a quarter of it); `reset_temporal_history` takes it
    /// at once.
    pub fn set_volumetric_cloud_sun(
        &mut self,
        dir: [f32; 3],
        color: [f32; 3],
        intensity: f32,
    ) -> bool {
        self.volumetric_clouds.take_sun(dir, color, intensity)
    }

    /// Light the volumetric clouds by the scene's key light again.
    pub fn clear_volumetric_cloud_sun(&mut self) {
        self.volumetric_clouds.own_sun = None;
    }
}

#[cfg(test)]
#[path = "sky_air_tests.rs"]
mod tests;
