//! Debug views that replace the finished picture (issue #874). One switch for
//! all of them: `Renderer::set_debug_view(mode, index)` (the game's
//! `setDebugView`) or `BLOOM_DEBUG_VIEW`, read when the renderer is made.
//!
//! | mode | `BLOOM_DEBUG_VIEW`           | shows                                             |
//! |------|------------------------------|---------------------------------------------------|
//! | 0    | `off`                        | the picture                                       |
//! | 1    | `local_shadows`              | the lamps' shadow terms multiplied, grey (1 lit)  |
//! | 1    | `local_shadows:<index>`      | one lamp's shadow term, grey                      |
//! | 2    | `local_shadow_faces[:index]` | the cube face of one lamp (0 if not given)        |
//! | 3    | `contact_occlusion`          | the contact occlusion's near visibility, grey     |
//!
//! A lamp's index counts the lights a frame asks a shadow for
//! (`add_point_light_with_shadow`, the game's `addPointLightWithShadow`), from
//! 0, in the order it asks. The path tracer's own views stay on
//! `BLOOM_PT_DEBUG` (`set_path_tracing_debug_view`).
//!
//! With the view off (the default) no pass runs and nothing is allocated.

use super::Renderer;

pub const DEBUG_VIEW_OFF: u32 = 0;
pub const DEBUG_VIEW_LOCAL_SHADOWS: u32 = 1;
pub const DEBUG_VIEW_LOCAL_SHADOW_FACES: u32 = 2;
pub const DEBUG_VIEW_CONTACT_OCCLUSION: u32 = 3;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum DebugViewMode {
    #[default]
    Off,
    /// The lamps' shadow terms: all of them (None) or one.
    LocalShadows { index: Option<u32> },
    /// Which face of one lamp's cube each pixel falls in.
    LocalShadowFaces { index: u32 },
    /// The short-range contact occlusion before its strength; white while it is off.
    ContactOcclusion,
}

impl DebugViewMode {
    /// `mode` and `index` as `set_debug_view` takes them; None for a mode
    /// that does not exist.
    pub fn from_mode(mode: u32, index: i32) -> Option<Self> {
        let index = u32::try_from(index).ok();
        match mode {
            DEBUG_VIEW_OFF => Some(Self::Off),
            DEBUG_VIEW_LOCAL_SHADOWS => Some(Self::LocalShadows { index }),
            DEBUG_VIEW_LOCAL_SHADOW_FACES => Some(Self::LocalShadowFaces {
                index: index.unwrap_or(0),
            }),
            DEBUG_VIEW_CONTACT_OCCLUSION => Some(Self::ContactOcclusion),
            _ => None,
        }
    }

    /// `BLOOM_DEBUG_VIEW`'s value: `name[:index]`.
    pub fn parse(value: &str) -> Option<Self> {
        let value = value.trim();
        let (name, index) = match value.split_once(':') {
            Some((name, index)) => (name.trim(), Some(index.trim().parse::<u32>().ok()?)),
            None => (value, None),
        };
        match name {
            "" | "off" | "0" => index.is_none().then_some(Self::Off),
            "local_shadows" => Some(Self::LocalShadows { index }),
            "contact_occlusion" => index.is_none().then_some(Self::ContactOcclusion),
            "local_shadow_faces" => Some(Self::LocalShadowFaces {
                index: index.unwrap_or(0),
            }),
            _ => None,
        }
    }

    /// From `BLOOM_DEBUG_VIEW`; off when unset, and off with a line on stderr
    /// when it names no view.
    pub(super) fn from_env() -> Self {
        let Ok(value) = std::env::var("BLOOM_DEBUG_VIEW") else {
            return Self::Off;
        };
        Self::parse(&value).unwrap_or_else(|| {
            eprintln!(
                "bloom: BLOOM_DEBUG_VIEW={value:?} ignored, expected \"local_shadows[:index]\", \
                 \"local_shadow_faces[:index]\" or \"contact_occlusion\""
            );
            Self::Off
        })
    }
}

#[derive(Default)]
pub(super) struct DebugView {
    pub(super) mode: DebugViewMode,
    /// Built the first time the local-light views are drawn.
    pub(super) local_shadows: Option<super::local_light_shadows::debug_view::Pass>,
    /// Built the first time the contact occlusion's view is drawn.
    pub(super) contact: Option<super::contact_occlusion_pass::DebugPass>,
}

impl DebugView {
    pub(super) fn from_env() -> Self {
        Self {
            mode: DebugViewMode::from_env(),
            local_shadows: None,
            contact: None,
        }
    }

    pub(super) fn on(&self) -> bool {
        self.mode != DebugViewMode::Off
    }
}

impl Renderer {
    /// Replace the finished picture with a debug view (see the module's
    /// table), or go back to the picture with [`DEBUG_VIEW_OFF`]. `index` < 0
    /// is "all lamps" for [`DEBUG_VIEW_LOCAL_SHADOWS`] and lamp 0 for
    /// [`DEBUG_VIEW_LOCAL_SHADOW_FACES`]. False, and nothing changes, for a
    /// mode that does not exist or one this build or device cannot draw (the
    /// local-light views need local-light shadows: desktop, high tier).
    pub fn set_debug_view(&mut self, mode: u32, index: i32) -> bool {
        let Some(mode) = DebugViewMode::from_mode(mode, index) else {
            return false;
        };
        let lamps = !matches!(mode, DebugViewMode::Off | DebugViewMode::ContactOcclusion);
        if lamps && !super::local_light_shadows::supported() {
            return false;
        }
        self.debug_view.mode = mode;
        true
    }

    /// The debug view being drawn.
    pub fn debug_view(&self) -> DebugViewMode {
        self.debug_view.mode
    }

    /// Draw the debug view, if one is on, over the finished picture.
    pub(super) fn record_debug_view(
        &mut self,
        encoder: &mut crate::gpu::CommandEncoder,
        output_view: &crate::gpu::TextureView,
    ) {
        match self.debug_view.mode {
            DebugViewMode::Off => {}
            DebugViewMode::ContactOcclusion => {
                self.record_contact_occlusion_debug_view(encoder, output_view)
            }
            mode => self.record_local_shadow_debug_view(encoder, output_view, mode),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bloom_debug_view_values() {
        use DebugViewMode::*;
        assert_eq!(
            DebugViewMode::parse("local_shadows"),
            Some(LocalShadows { index: None })
        );
        assert_eq!(
            DebugViewMode::parse(" local_shadows:1 "),
            Some(LocalShadows { index: Some(1) })
        );
        assert_eq!(
            DebugViewMode::parse("local_shadow_faces"),
            Some(LocalShadowFaces { index: 0 })
        );
        assert_eq!(
            DebugViewMode::parse("local_shadow_faces:3"),
            Some(LocalShadowFaces { index: 3 })
        );
        assert_eq!(
            DebugViewMode::parse("contact_occlusion"),
            Some(ContactOcclusion)
        );
        assert_eq!(DebugViewMode::parse("contact_occlusion:1"), None);
        assert_eq!(DebugViewMode::parse("off"), Some(Off));
        assert_eq!(DebugViewMode::parse(""), Some(Off));
        assert_eq!(DebugViewMode::parse("local_shadows:-1"), None);
        assert_eq!(DebugViewMode::parse("local_shadows:x"), None);
        assert_eq!(DebugViewMode::parse("shadows"), None);
        assert_eq!(DebugViewMode::parse("off:2"), None);
    }

    #[test]
    fn set_debug_view_modes() {
        use DebugViewMode::*;
        assert_eq!(DebugViewMode::from_mode(0, 5), Some(Off));
        assert_eq!(
            DebugViewMode::from_mode(1, -1),
            Some(LocalShadows { index: None })
        );
        assert_eq!(
            DebugViewMode::from_mode(1, 2),
            Some(LocalShadows { index: Some(2) })
        );
        assert_eq!(
            DebugViewMode::from_mode(2, -1),
            Some(LocalShadowFaces { index: 0 })
        );
        assert_eq!(DebugViewMode::from_mode(3, 0), Some(ContactOcclusion));
        assert_eq!(DebugViewMode::from_mode(4, 0), None);
    }
}
