//! Further settings of the sky's air and clouds, all off by default, and the uniform values they
//! turn into (kept apart from the passes that read them, so they can be tested without a GPU).

use super::atmosphere_lut::{AERIAL_FAR_KM, AERIAL_MAX_DIST_KM};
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
}

#[cfg(test)]
#[path = "sky_air_tests.rs"]
mod tests;
