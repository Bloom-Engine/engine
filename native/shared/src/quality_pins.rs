//! The quality settings a game has set itself (issue #769). The device class
//! (`device_class`) and the run-time governor set only what the game has not: a knob the
//! game set through its FFI setter is pinned, exactly that knob and no other, for the rest of
//! the process.

use std::sync::atomic::{AtomicU32, Ordering};

/// A setting the device class or the governor may set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Knob {
    OutputScale = 0,
    RenderScale = 1,
    QualityPreset = 2,
    ShadowMapSize = 3,
    ShadowDistance = 4,
    ShadowStagger = 5,
    Shadows = 6,
    MaxTextureSize = 7,
    SkinLodBias = 8,
    ChromaticAberration = 9,
    MotionBlur = 10,
    FilmGrain = 11,
    Bloom = 12,
    Taa = 13,
    ShadowFilter = 14,
    AutoResolution = 15,
    FramePacing = 16,
    /// The virtual geometry page pool's size (`enableVirtualGeometry` with a size).
    VirtualGeometryPool = 17,
    /// The virtual geometry projected-error threshold (`setVirtualGeometryErrorPixels`).
    VirtualGeometryError = 18,
    /// Which shadow views request pages (`set_virtual_geometry_shadow_requests`).
    VirtualGeometryShadowRequests = 19,
    /// The shadow views' error thresholds (`set_virtual_geometry_shadow_error`).
    VirtualGeometryShadowError = 20,
    /// What texture arrays drop at load (`setTextureArrayDetail`, `texture_array_detail.rs`).
    TextureArrayDetail = 21,
    /// The volumetric clouds in the environment (`setVolumetricCloudReflections`).
    CloudReflections = 22,
}

impl Knob {
    pub const ALL: [Knob; 23] = [
        Knob::OutputScale,
        Knob::RenderScale,
        Knob::QualityPreset,
        Knob::ShadowMapSize,
        Knob::ShadowDistance,
        Knob::ShadowStagger,
        Knob::Shadows,
        Knob::MaxTextureSize,
        Knob::SkinLodBias,
        Knob::ChromaticAberration,
        Knob::MotionBlur,
        Knob::FilmGrain,
        Knob::Bloom,
        Knob::Taa,
        Knob::ShadowFilter,
        Knob::AutoResolution,
        Knob::FramePacing,
        Knob::VirtualGeometryPool,
        Knob::VirtualGeometryError,
        Knob::VirtualGeometryShadowRequests,
        Knob::VirtualGeometryShadowError,
        Knob::TextureArrayDetail,
        Knob::CloudReflections,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Knob::OutputScale => "output-scale",
            Knob::RenderScale => "render-scale",
            Knob::QualityPreset => "preset",
            Knob::ShadowMapSize => "shadow-map-size",
            Knob::ShadowDistance => "shadow-distance",
            Knob::ShadowStagger => "shadow-stagger",
            Knob::Shadows => "shadows",
            Knob::MaxTextureSize => "max-texture-size",
            Knob::SkinLodBias => "skin-lod-bias",
            Knob::ChromaticAberration => "chromatic-aberration",
            Knob::MotionBlur => "motion-blur",
            Knob::FilmGrain => "film-grain",
            Knob::Bloom => "bloom",
            Knob::Taa => "taa",
            Knob::ShadowFilter => "shadow-filter",
            Knob::AutoResolution => "auto-resolution",
            Knob::FramePacing => "frame-pacing",
            Knob::VirtualGeometryPool => "virtual-geometry-pool",
            Knob::VirtualGeometryError => "virtual-geometry-error",
            Knob::VirtualGeometryShadowRequests => "virtual-geometry-shadow-requests",
            Knob::VirtualGeometryShadowError => "virtual-geometry-shadow-error",
            Knob::TextureArrayDetail => "texture-array-detail",
            Knob::CloudReflections => "cloud-reflections",
        }
    }

    const fn bit(self) -> u32 {
        1 << self as u32
    }
}

/// The pins of this process: a bit per knob.
pub struct Pins(AtomicU32);

impl Pins {
    pub const fn new() -> Self {
        Self(AtomicU32::new(0))
    }
    pub fn pin(&self, knob: Knob) {
        self.0.fetch_or(knob.bit(), Ordering::Relaxed);
    }
    pub fn is_pinned(&self, knob: Knob) -> bool {
        self.0.load(Ordering::Relaxed) & knob.bit() != 0
    }
    /// The pinned knobs' labels, comma-separated ("" for none), for the quality log line.
    pub fn labels(&self) -> String {
        Knob::ALL
            .iter()
            .filter(|k| self.is_pinned(**k))
            .map(|k| k.label())
            .collect::<Vec<_>>()
            .join(",")
    }
}

impl Default for Pins {
    fn default() -> Self {
        Self::new()
    }
}

static PINS: Pins = Pins::new();

/// The game set `knob` itself (called by its FFI setter).
pub fn pin(knob: Knob) {
    PINS.pin(knob);
}

pub fn is_pinned(knob: Knob) -> bool {
    PINS.is_pinned(knob)
}

pub fn pins() -> &'static Pins {
    &PINS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pin_is_that_knob_alone() {
        let pins = Pins::new();
        assert_eq!(pins.labels(), "");
        pins.pin(Knob::ShadowMapSize);
        pins.pin(Knob::MaxTextureSize);
        for knob in Knob::ALL {
            assert_eq!(
                pins.is_pinned(knob),
                matches!(knob, Knob::ShadowMapSize | Knob::MaxTextureSize),
                "{knob:?}"
            );
        }
        assert_eq!(pins.labels(), "shadow-map-size,max-texture-size");
    }

    #[test]
    fn every_knob_has_its_own_bit() {
        let mut seen = 0u32;
        for knob in Knob::ALL {
            assert_eq!(seen & knob.bit(), 0, "{knob:?}");
            seen |= knob.bit();
        }
    }
}
