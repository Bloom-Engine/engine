//! The TAA's near match (`shaders/post_taa.rs`): a surface that travels with the camera keeps its
//! history.

use super::Renderer;

/// The farthest distance taken: the depth key of the sky, which nothing travels in front of.
const FARTHEST: f64 = 10_000.0;

/// `distance` within the range the shader takes; one that is not a number is 0, off.
fn accepted(distance: f64) -> f32 {
    if distance.is_nan() {
        0.0
    } else {
        distance.clamp(0.0, FARTHEST) as f32
    }
}

impl Renderer {
    /// Up to `distance` from the camera, along the view and in world units, a surface that travels
    /// with a moving camera (a vehicle seen from behind) keeps its history in TAA: history at the
    /// present distance counts as its own, the background rushing past its outline drops it less,
    /// and the detail lock lets go of old light on it. 0, the default, is off. Perspective cameras,
    /// the full TAA and the mobile temporal upscale; not a platform upscaler.
    pub fn set_taa_near_match(&mut self, distance: f64) {
        self.taa_near_match = accepted(distance);
    }
}

#[cfg(test)]
mod tests {
    use super::accepted;

    #[test]
    fn the_distance_stays_in_its_range() {
        for (given, kept) in [
            (0.0, 0.0),
            (12.5, 12.5),
            (10_000.0, 10_000.0),
            (1.0e12, 10_000.0),
            (-3.0, 0.0),
            (f64::INFINITY, 10_000.0),
            (f64::NEG_INFINITY, 0.0),
            (f64::NAN, 0.0),
        ] {
            assert_eq!(accepted(given), kept, "{given}");
        }
    }
}
