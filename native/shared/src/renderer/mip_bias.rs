//! The mip bias: how many levels finer (negative) or coarser than a render pixel's own footprint
//! the scene's textures are read. One value for the whole view. The scene shader has it in
//! `lighting.shadow_cascade_splits.w` (base colour, normal maps, cut-out alpha, in the depth prepass
//! as in the colour pass), a custom material in `bloom_mip_bias()` of material_abi.wgsl. Shadow maps
//! and planar probes take none.

use super::Renderer;

/// The offsets `set_temporal_mip_bias` keeps, in mip levels.
const FINEST: f32 = -2.0;
const COARSEST: f32 = 1.0;

/// log2 of the render scale below native, which gives the output's texture detail back, and the
/// game's `offset`, 0 without a temporal resolve.
fn mip_bias(render_scale: f32, offset: f32) -> f32 {
    let scale = if render_scale < 0.999 {
        render_scale.log2()
    } else {
        0.0
    };
    scale + offset
}

/// `offset` within the range the engine takes; `None` for one that is no finite number.
fn accepted(offset: f64) -> Option<f32> {
    offset
        .is_finite()
        .then(|| offset.clamp(f64::from(FINEST), f64::from(COARSEST)) as f32)
}

impl Renderer {
    /// Mip levels added to the engine's mip bias while a temporal resolve runs (TAA or the platform
    /// upscaler): negative = finer textures, 0 the default, clamped to -2..1. Without one it does
    /// nothing. A value that is not finite changes nothing and returns false.
    pub fn set_temporal_mip_bias(&mut self, offset: f64) -> bool {
        let Some(offset) = accepted(offset) else {
            return false;
        };
        self.temporal_mip_bias = offset;
        true
    }

    /// `set_temporal_mip_bias` as it acts now. (The platform upscaler runs in TAA's place and only
    /// while TAA is on.)
    pub(super) fn temporal_mip_offset(&self) -> f32 {
        if self.taa_enabled {
            self.temporal_mip_bias
        } else {
            0.0
        }
    }

    /// The whole bias of this frame's view.
    pub(super) fn mip_bias(&self) -> f32 {
        mip_bias(self.render_scale, self.temporal_mip_offset())
    }
}

#[cfg(test)]
mod tests {
    use super::{accepted, mip_bias};

    #[test]
    fn the_offset_adds_to_the_render_scales_bias() {
        assert_eq!(mip_bias(1.0, 0.0), 0.0);
        assert_eq!(mip_bias(0.5, 0.0), -1.0);
        assert_eq!(mip_bias(0.5, -1.0), -2.0);
        assert_eq!(mip_bias(1.0, -1.0), -1.0);
        assert_eq!(mip_bias(0.5, 1.0), 0.0);
        // With 0 to the bit what it was without an offset.
        for scale in [0.15f32, 0.5, 0.67, 0.75, 0.998] {
            assert_eq!(mip_bias(scale, 0.0).to_bits(), scale.log2().to_bits());
        }
    }

    #[test]
    fn offsets_are_clamped_and_what_is_no_number_is_refused() {
        for (given, kept) in [
            (0.0, 0.0),
            (-1.0, -1.0),
            (-2.0, -2.0),
            (-7.0, -2.0),
            (0.5, 0.5),
            (1e300, 1.0),
        ] {
            assert_eq!(accepted(given), Some(kept), "{given}");
        }
        for none in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(accepted(none), None, "{none}");
        }
    }

    /// The depth prepass and the colour pass decide a cut-out's pixels by the same bias, in every
    /// shading of the scene: with two, leaves would get holes.
    #[test]
    fn the_prepass_and_the_colour_pass_read_one_bias() {
        const READ: &str = "let lod_bias = lighting.shadow_cascade_splits.w;";
        let core = crate::renderer::shaders::SCENE_SHADER;
        let (_, prepass) = core
            .split_once("fn fs_depth_prepass(")
            .expect("the depth prepass");
        let (prepass, colour) = prepass
            .split_once("fn shade_main_scene(")
            .expect("the colour pass after it");
        for (name, source) in [
            ("depth prepass", prepass),
            ("colour", colour),
            ("mobile colour", include_str!("shaders/scene_mobile.wgsl")),
            (
                "low tier colour",
                include_str!("shaders/scene_lowtier.wgsl"),
            ),
        ] {
            assert_eq!(source.matches(READ).count(), 1, "{name}");
            assert_eq!(source.matches("let lod_bias").count(), 1, "{name}");
            assert!(source.contains("base_uv, lod_bias)"), "{name}");
        }
    }
}
