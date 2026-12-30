//! The full TAA's soft read of the newest frame (`shaders/post_taa.rs`), for the pixels that frame
//! alone carries.

use super::Renderer;

/// The widest radius, in input texels: past it the four reads leave the texels the sharp filter reads.
const WIDEST: f64 = 1.0;

/// `radius` within the range the shader takes; one that is not a number is 0, off.
fn accepted(radius: f64) -> f32 {
    if radius.is_nan() {
        0.0
    } else {
        radius.clamp(0.0, WIDEST) as f32
    }
}

impl Renderer {
    /// Reads the newest frame with a soft filter where it carries a pixel nearly alone (fast motion,
    /// freshly uncovered places, reactive surfaces): there the sharp filter's lobes show as
    /// single-pixel dots. `radius` is in input texels, kept within 0 to 1; 0, the default, is off.
    /// 0.25 is the measured value. Full TAA at a render scale from 0.65 to below 0.95 only.
    pub fn set_taa_soft_current(&mut self, radius: f64) {
        self.taa_soft_current = accepted(radius);
    }
}

#[cfg(test)]
mod tests {
    use super::accepted;

    #[test]
    fn the_radius_stays_in_its_range() {
        for (given, kept) in [
            (0.0, 0.0),
            (0.25, 0.25),
            (1.0, 1.0),
            (7.0, 1.0),
            (-0.25, 0.0),
            (f64::INFINITY, 1.0),
            (f64::NEG_INFINITY, 0.0),
            (f64::NAN, 0.0),
        ] {
            assert_eq!(accepted(given), kept, "{given}");
        }
    }
}
