//! Further settings of the sky's air and clouds, all off by default, and the uniform values they
//! turn into (kept apart from the passes that read them, so they can be tested without a GPU).

use super::Renderer;

/// The depth key TAA gives the sky, in metres along the view (`TAA_SKY_KEY` in
/// `shaders/post_taa.rs`). With `set_taa_far_match`, every surface's key ends here too.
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

impl Renderer {
    /// Beyond 10 km (10,000 units along the view) every depth counts as equally far in TAA's depth
    /// test, as the sky does: a sea or a plain that reaches further keeps its history along the
    /// horizon. Off by default. Perspective cameras only.
    pub fn set_taa_far_match(&mut self, on: bool) {
        self.taa_far_match = on;
    }
}

#[cfg(test)]
#[path = "sky_air_tests.rs"]
mod tests;
