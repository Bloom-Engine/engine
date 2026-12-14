//! The path tracer's layered material features fitted to the storage buffers a shader stage may
//! bind on the device it was opened with.
//!
//! The base kernel binds `PT_BASE_STORAGE_BUFFERS` in group 0 (`pt_layout`, mod.rs). The layered
//! kernel adds group 2 (`layered_pbr_pt.rs`, `ensure_pt_layered_resources`): its records always,
//! one buffer for each texture feature on, and the second UV set when any is. All on, that is 17;
//! negotiation asks for that much, bounded by the adapter (device_negotiation.rs). A device that
//! grants less loses texture features, least visible first, and with fewer than 10 the layered
//! kernel altogether: the base path tracer stays, and one line says what was turned off, instead
//! of making a pipeline the device refuses (a panic on wgpu).

/// Storage buffers the base path-tracing kernel binds (group 0, `pt_layout` in mod.rs).
pub(in crate::renderer) const PT_BASE_STORAGE_BUFFERS: u32 = 9;
/// The most the layered group adds: the records, six texture features and the second UV set.
pub(in crate::renderer) const PT_LAYERED_STORAGE_BUFFERS_MAX: u32 = 8;
/// Every path-tracing variant fits in this many.
pub(in crate::renderer) const PT_STORAGE_BUFFERS_MAX: u32 =
    PT_BASE_STORAGE_BUFFERS + PT_LAYERED_STORAGE_BUFFERS_MAX;

pub(in crate::renderer) const SPECULAR: u8 = 1;
pub(in crate::renderer) const CLEARCOAT: u8 = 1 << 1;
pub(in crate::renderer) const CLEARCOAT_NORMAL: u8 = 1 << 2;
pub(in crate::renderer) const SHEEN: u8 = 1 << 3;
pub(in crate::renderer) const IRIDESCENCE: u8 = 1 << 4;
pub(in crate::renderer) const ANISOTROPY: u8 = 1 << 5;

/// The texture features in the order they are turned off, least visible first.
const DROP_ORDER: [(u8, &str); 6] = [
    (ANISOTROPY, "anisotropy textures"),
    (IRIDESCENCE, "iridescence textures"),
    (CLEARCOAT_NORMAL, "clearcoat normal maps"),
    (CLEARCOAT, "clearcoat textures"),
    (SHEEN, "sheen textures"),
    (SPECULAR, "specular and IOR textures"),
];

/// What the device leaves on.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(in crate::renderer) struct Fit {
    /// The layered kernel at all.
    pub layered: bool,
    /// Texture features turned off (the flags above).
    pub off: u8,
    /// The device's storage buffers a stage.
    pub limit: u32,
}

impl Fit {
    pub fn keeps(self, feature: u8) -> bool {
        self.layered && self.off & feature == 0
    }

    /// The line naming what was turned off, or none when nothing wanted was.
    pub fn told(self, wanted: u8, layered_wanted: bool) -> Option<String> {
        if layered_wanted && !self.layered {
            return Some(format!(
                "path tracing: layered materials need {} storage buffers a shader stage, the \
                 device has {}; layered materials off in the path tracer",
                PT_BASE_STORAGE_BUFFERS + 1,
                self.limit
            ));
        }
        let names: Vec<&str> = DROP_ORDER
            .iter()
            .filter(|(f, _)| wanted & self.off & f != 0)
            .map(|(_, name)| *name)
            .collect();
        if names.is_empty() {
            return None;
        }
        Some(format!(
            "path tracing: the scene's layered materials need {} storage buffers a shader stage, \
             the device has {}; {} off in the path tracer",
            needed(wanted),
            self.limit,
            names.join(", ")
        ))
    }
}

/// Storage buffers the path tracer binds with these texture features on.
pub(in crate::renderer) fn needed(textures: u8) -> u32 {
    let on = (textures & 0x3f).count_ones();
    PT_BASE_STORAGE_BUFFERS + 1 + if on > 0 { on + 1 } else { 0 }
}

/// The wanted texture features that fit `limit` storage buffers a stage.
pub(in crate::renderer) fn fit(limit: u32, wanted: u8) -> Fit {
    if limit < PT_BASE_STORAGE_BUFFERS + 1 {
        return Fit {
            layered: false,
            off: 0x3f,
            limit,
        };
    }
    let mut on = wanted & 0x3f;
    for (feature, _) in DROP_ORDER {
        if needed(on) <= limit {
            break;
        }
        on &= !feature;
    }
    Fit {
        layered: true,
        off: 0x3f & !on,
        limit,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_variant_fits_the_most_negotiation_asks_for() {
        assert_eq!(needed(0x3f), PT_STORAGE_BUFFERS_MAX);
        assert_eq!(fit(PT_STORAGE_BUFFERS_MAX, 0x3f).off, 0);
    }

    #[test]
    fn a_device_with_nine_keeps_the_base_path_tracer_and_says_layered_is_off() {
        // The case that panicked on wgpu: a sheen material, a device opened with 9.
        let f = fit(9, 0);
        assert!(!f.layered && !f.keeps(SHEEN));
        let line = f.told(0, true).unwrap();
        assert!(
            line.contains("need 10") && line.contains("device has 9"),
            "{line}"
        );
        assert_eq!(
            fit(9, 0).told(0, false),
            None,
            "nothing wanted, nothing said"
        );
    }

    #[test]
    fn texture_features_go_least_visible_first_until_the_rest_fit() {
        let f = fit(12, SHEEN | ANISOTROPY | SPECULAR);
        // Three on need 9 + 1 + 3 + 1 = 14; anisotropy off leaves 13, sheen off 12.
        let kept = (SHEEN | ANISOTROPY | SPECULAR) & !f.off;
        assert!(f.layered && needed(kept) <= 12, "{f:?}");
        assert!(!f.keeps(ANISOTROPY));
        assert!(f.keeps(SPECULAR), "{f:?}");
        let line = f.told(SHEEN | ANISOTROPY | SPECULAR, true).unwrap();
        assert!(
            line.ends_with("; anisotropy textures, sheen textures off in the path tracer"),
            "{line}"
        );
        assert!(
            line.contains("need 14") && line.contains("device has 12"),
            "{line}"
        );
        // Unwanted features are not named even though they are off.
        assert!(!line.contains("iridescence"), "{line}");
    }

    #[test]
    fn a_device_with_room_keeps_everything_wanted_and_says_nothing() {
        let f = fit(31, SHEEN | CLEARCOAT);
        assert!(f.keeps(SHEEN) && f.keeps(CLEARCOAT));
        assert_eq!(f.told(SHEEN | CLEARCOAT, true), None);
    }
}
