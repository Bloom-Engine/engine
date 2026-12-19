//! Coherent resolution, reconstruction, and effect policy for quality presets.

use super::{formats, Renderer};

/// Balanced first-run default: 56% of native pixel shading instead of the
/// former 25%, while leaving a meaningful performance tier below it.
pub(super) const DEFAULT_RENDER_SCALE: f32 = 0.75;

#[derive(Clone, Copy, Debug, PartialEq)]
struct QualityPresetConfig {
    render_scale: f32,
    taa: bool,
    upscale_mode: u32,
    composite_sharpen: f32,
    cas_sharpen: f32,
    shadows: bool,
    ssao: bool,
    bloom: bool,
    ssr: bool,
    ssgi: bool,
    motion_blur: bool,
    sss: bool,
    /// Skin scattering passes (skin_scattering.rs), where the game reserved and set them.
    skin_scattering: bool,
    /// Reads of the character tile for the skin's contact term (skin_contact.wgsl).
    skin_contact_taps: u32,
    /// How much of the light on a fabric's yarns is worked out (`set_fabric_detail`).
    fabric_detail: u32,
    /// Samples along a long footprint in a material's texture arrays (`set_texture_array_anisotropy`).
    array_anisotropy: u32,
    chromatic_aberration: f32,
}

fn quality_preset_config(preset: u32) -> QualityPresetConfig {
    match preset {
        0 => QualityPresetConfig {
            render_scale: 0.50,
            taa: false,
            upscale_mode: 0,
            composite_sharpen: 0.0,
            cas_sharpen: 0.0,
            shadows: false,
            ssao: false,
            bloom: false,
            ssr: false,
            ssgi: false,
            motion_blur: false,
            sss: false,
            skin_scattering: false,
            skin_contact_taps: 24,
            fabric_detail: 0,
            array_anisotropy: 1,
            chromatic_aberration: 0.0,
        },
        1 => QualityPresetConfig {
            render_scale: 0.67,
            taa: false,
            upscale_mode: 1,
            composite_sharpen: 0.25,
            cas_sharpen: 0.0,
            shadows: false,
            ssao: false,
            bloom: true,
            ssr: false,
            ssgi: false,
            motion_blur: false,
            sss: false,
            skin_scattering: false,
            skin_contact_taps: 24,
            fabric_detail: 0,
            array_anisotropy: 1,
            chromatic_aberration: 0.0,
        },
        2 => QualityPresetConfig {
            render_scale: DEFAULT_RENDER_SCALE,
            taa: true,
            upscale_mode: 1,
            composite_sharpen: 0.40,
            cas_sharpen: 0.0,
            shadows: true,
            ssao: true,
            bloom: true,
            ssr: false,
            ssgi: false,
            motion_blur: false,
            sss: false,
            skin_scattering: false,
            skin_contact_taps: 24,
            fabric_detail: 0,
            array_anisotropy: 4,
            chromatic_aberration: 0.0,
        },
        3 => QualityPresetConfig {
            render_scale: 0.85,
            taa: true,
            upscale_mode: 1,
            composite_sharpen: 0.45,
            cas_sharpen: 0.0,
            shadows: true,
            ssao: true,
            bloom: true,
            ssr: true,
            ssgi: true,
            motion_blur: false,
            sss: false,
            skin_scattering: true,
            skin_contact_taps: 12,
            fabric_detail: 1,
            array_anisotropy: 8,
            chromatic_aberration: 0.002,
        },
        _ => QualityPresetConfig {
            render_scale: 1.0,
            taa: true,
            upscale_mode: 1,
            composite_sharpen: 0.85,
            cas_sharpen: 0.0,
            shadows: true,
            ssao: true,
            bloom: true,
            ssr: true,
            ssgi: true,
            motion_blur: true,
            // The current screen-space SSS pass has no per-pixel material
            // classification, so enabling it here diffuses every opaque
            // surface (wood, stone, metal, and glass included). Keep the
            // explicit SSS API available for authored experiments, but do not
            // turn a material-specific effect into a full-frame Ultra blur.
            sss: false,
            skin_scattering: true,
            skin_contact_taps: 24,
            fabric_detail: 2,
            array_anisotropy: 16,
            chromatic_aberration: 0.003,
        },
    }
}

/// A GPU's performance class, for the device profile the quality presets are
/// resolved against (Unreal's device profiles match GPU families the same
/// way). A preset names a tier relative to the device: on a low-class GPU it
/// leaves out the effects whose cost there is out of proportion to what they
/// add (see `device_profile`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuClass {
    /// Mobile GPUs a generation or more below current mid-range: Adreno
    /// below 640, Mali-T and Mali-G below G76, PowerVR.
    Low,
    Standard,
}

/// The class of the GPU `name` (the adapter's name); `BLOOM_GPU_CLASS=low|
/// standard` overrides it.
pub fn gpu_class(name: &str) -> GpuClass {
    match std::env::var("BLOOM_GPU_CLASS").as_deref() {
        Ok("low") => return GpuClass::Low,
        Ok("standard") => return GpuClass::Standard,
        _ => {}
    }
    let model = |prefix: &str| -> Option<u32> {
        let rest = &name[name.find(prefix)? + prefix.len()..];
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        digits.parse().ok()
    };
    let low = if let Some(n) = model("Adreno (TM) ").or_else(|| model("Adreno ")) {
        n < 640
    } else if let Some(n) = model("Mali-G") {
        n < 76
    } else {
        name.contains("Mali-T") || name.contains("Mali-4") || name.contains("PowerVR")
    };
    if low {
        GpuClass::Low
    } else {
        GpuClass::Standard
    }
}

/// `config` for a GPU of `class`. On a low-class GPU no tier pays for the
/// full-resolution composite sharpen, SSAO, SSR or SSGI: measured on a Pixel
/// 4a (Adreno 618) at render scale 0.5, the sharpen alone was 6 ms and SSAO
/// 7 ms of a ~70 ms frame, more than the rest of the post chain together.
/// TAA, shadows and bloom stay as the tier sets them.
/// On the mobile-low device class (`crate::device_class`, issue 769) also no chromatic
/// aberration or motion blur: at the full output resolution of a Pixel 4a the aberration
/// alone was 6.5 ms of the composite (16 ms with it, 9.3 ms without).
fn device_profile(mut config: QualityPresetConfig, class: GpuClass) -> QualityPresetConfig {
    if class == GpuClass::Low {
        config = low_gpu_profile(config);
    }
    if crate::device_class::device_class() == crate::device_class::DeviceClass::MobileLow {
        config = mobile_low_profile(config);
    }
    // Not measured in a browser yet: a game can ask for more there.
    if cfg!(target_arch = "wasm32") {
        config.array_anisotropy = 1;
    }
    config
}

/// What a low-class GPU takes out of every preset (see `device_profile`).
fn low_gpu_profile(mut config: QualityPresetConfig) -> QualityPresetConfig {
    config.composite_sharpen = 0.0;
    config.cas_sharpen = 0.0;
    config.ssao = false;
    config.ssr = false;
    config.ssgi = false;
    config.array_anisotropy = 1;
    config
}

/// What the mobile-low device class takes out of every preset, on top of the low GPU class.
fn mobile_low_profile(mut config: QualityPresetConfig) -> QualityPresetConfig {
    config = low_gpu_profile(config);
    config.chromatic_aberration = 0.0;
    config.motion_blur = false;
    config
}

impl Renderer {
    /// This device's GPU class (see `gpu_class`).
    pub fn gpu_class(&self) -> GpuClass {
        gpu_class(&self.device.adapter_info().name)
    }

    /// Spacing of the screen-space GI probes, in half-resolution pixels
    /// (default 8, range 4..=32). Probe count, and with it the trace,
    /// temporal and resolve cost, falls with the square of the spacing.
    /// Indirect light is low-frequency, so a high-density display can take
    /// 12 or 16 with little visible change: at 3200x1800 on an M1 Max,
    /// 16 took 3.1 ms off a 19.1 ms frame. Rebuilds the probe targets.
    pub fn set_ssgi_probe_spacing(&mut self, pixels: u32) {
        let tile = pixels.clamp(4, 32);
        if tile != formats::probe_tile_size() {
            formats::store_probe_tile_size(tile);
            self.rebuild_render_targets();
        }
    }

    /// Redraw the second and third shadow cascades on alternate frames
    /// (default off). Their moving casters then cast a shadow that is one
    /// frame old every other frame, which at those distances is hard to see,
    /// and a scene whose casters all move every frame draws a third fewer
    /// cascade passes. The nearest cascade is always current.
    pub fn set_shadow_cascade_stagger_period(&mut self, period: u32) {
        self.shadow_map.stagger_period = period.clamp(2, 8);
    }

    pub fn set_shadow_cascade_stagger(&mut self, on: bool) {
        self.shadow_map.stagger = on;
    }

    /// The angular diameter of the key directional light in degrees (the sun
    /// and the moon: 0.53), 0 = off (the default: the fixed filter, as it
    /// was). With it the sun shadow's filter searches for the caster above
    /// each receiver and widens with the distance between them, as the
    /// penumbra of a disc that size does: sharp where a foot meets the
    /// ground, soft under a tree's crown. Where cascades are held on an
    /// earlier light direction (`set_shadow_cascade_stagger`), the lookup
    /// is moved by that same caster distance times the turn since, so a
    /// shadow keeps moving with its light between redraws. The 4-tap filter
    /// (`set_shadow_filter_4tap`) is unchanged by this.
    pub fn set_sun_angular_diameter(&mut self, degrees: f32) {
        let degrees = if degrees.is_finite() {
            degrees.clamp(0.0, 10.0)
        } else {
            0.0
        };
        self.shadow_map.sun_penumbra = 2.0 * (0.5 * degrees).to_radians().tan();
    }

    /// Night vision, opt-in: the composite takes each pixel's colour toward
    /// what a dark-adapted eye sees at that pixel's luminance (rods below
    /// about 5 cd/m2: no colour, a slightly blue grey, blues and greens
    /// brighter against reds), before the tone curve. `nits_per_unit` says
    /// how many cd/m2 one unit of the scene's radiance is (a game that lights
    /// its scene with lux times k passes 1 / k); 0 turns it off. Lights bright
    /// enough for the cones (a fire's pool, a lamp-lit wall, the moon's disc)
    /// keep their colour. `blue_shift` 0..1: none to Jensen's full shift.
    pub fn set_night_vision(&mut self, nits_per_unit: f32, blue_shift: f32) {
        self.light_config(4, nits_per_unit);
        self.light_config(5, blue_shift);
    }

    /// One entry for the light settings a game changes rarely. Keys:
    /// 1 `set_sun_angular_diameter` (degrees); 2 the radius in metres of the
    /// flame or lamp of the shadowed point lights submitted from now on
    /// (0 = a point, the default: see `local_light_shadows.rs`); 3 whether
    /// the shadowed point lights submitted from now on move (1) or stand
    /// still (0, the default); 4 night vision: how many cd/m2 one unit of
    /// scene radiance stands for (0 = off, the default: see
    /// `set_night_vision`); 5 the strength of night vision's blue shift; 6 the
    /// share of its colour that the darkest thing keeps under night vision
    /// (0 = none, the default and what an eye does; a picture that must stay
    /// a colour picture by moonlight sets a half or more).
    /// 7: the widest penumbra of a local light's source, in shadow-map texels
    /// (12, the default, is the filter as it was; more is the wide filter).
    /// 10: the angle in degrees the sun may turn from its last sky bake before
    /// the sky re-bakes (0.02, the default); 11: the relative change of the
    /// sun's intensity that re-bakes it (0.005, the default); 0 for both bakes
    /// on any change (`sun_rebake.rs`). 12: the angle in degrees the light may
    /// turn from where the shadow cascades were drawn before they are redrawn
    /// (0.02, the default; 0 = any change; ignored with stagger).
    /// False for an unknown key.
    pub fn light_config(&mut self, key: u32, value: f32) -> bool {
        match key {
            4 => {
                self.night_vision[0] = if value.is_finite() {
                    value.clamp(0.0, 1.0e9)
                } else {
                    0.0
                }
            }
            5 => {
                self.night_vision[1] = if value.is_finite() {
                    value.clamp(0.0, 1.0)
                } else {
                    0.0
                }
            }
            6 => {
                self.night_vision[2] = if value.is_finite() {
                    value.clamp(0.0, 1.0)
                } else {
                    0.0
                }
            }
            1 => self.set_sun_angular_diameter(value),
            2 => {
                self.shadow_map.local_lights.source_radius = if value.is_finite() {
                    value.clamp(0.0, 2.0)
                } else {
                    0.0
                }
            }
            3 => self.shadow_map.local_lights.moving = value > 0.5,
            7 => {
                self.shadow_map.local_lights.penumbra_limit = if value.is_finite() {
                    value.clamp(12.0, 64.0) as u32
                } else {
                    12
                }
            }
            8 => {
                let from = if value.is_finite() && value >= 1.0 {
                    (value as usize).min(crate::shadows::NUM_CASCADES)
                } else {
                    crate::shadows::NUM_CASCADES
                };
                if from != self.shadow_map.lod_from {
                    self.shadow_map.lod_from = from;
                    self.shadow_map.invalidate();
                }
            }
            9 => {
                let level = if value.is_finite() && value >= 0.0 {
                    (value as usize).min(7)
                } else {
                    1
                };
                if level != self.shadow_map.lod_level {
                    self.shadow_map.lod_level = level;
                    self.shadow_map.invalidate();
                }
            }
            10 => self.sun_rebake.set_degrees(value),
            11 => self.sun_rebake.set_relative(value),
            12 => {
                self.shadow_map.light_hold_degrees = if value.is_finite() {
                    value.clamp(0.0, 1.0)
                } else {
                    crate::shadows::DEFAULT_LIGHT_HOLD_DEGREES
                }
            }
            13 => self.set_sun_shadow_floor(value),
            14 => self.set_env_diffuse_intensity(value),
            _ => return false,
        }
        true
    }

    /// How far from the camera the sun's shadow cascades reach, in metres
    /// (default 80, range 5..=20000). The three cascades split this range, so
    /// a scene that is fogged out or simply ends at 30 m gets three times
    /// the shadow texel density of the default by saying so, and casters
    /// beyond the range are no longer drawn into the maps.
    pub fn set_shadow_distance(&mut self, metres: f32) {
        let distance = if metres.is_finite() {
            metres.clamp(5.0, 20000.0)
        } else {
            80.0
        };
        if distance != self.shadow_map.distance {
            self.shadow_map.distance = distance;
            self.shadow_map.invalidate();
        }
    }

    /// Divisor from the render resolution to the ambient-occlusion targets
    /// (default 2 = half resolution, range 1..=4). The Hi-Z pyramid it
    /// samples stays at half resolution. At 3200x1800 on an M1 Max, 3 took
    /// 2.1 ms and 4 took 2.3 ms off a 19.2 ms frame. Coarser targets also
    /// weaken the occlusion: at 3 a dim interior read about 5 of 255 levels
    /// brighter. Rebuilds the ambient-occlusion targets.
    pub fn set_ssao_downscale(&mut self, divisor: u32) {
        let divisor = divisor.clamp(1, 4);
        if divisor != formats::ao_divisor() {
            formats::store_ao_divisor(divisor);
            self.rebuild_render_targets();
        }
    }

    fn rebuild_render_targets(&mut self) {
        let (w, h) = self.native_size();
        let (lw, lh) = (self.logical_width, self.logical_height);
        if w > 0 && h > 0 {
            self.resize(w, h, lw, lh);
        }
    }

    /// Whether TAA also upscales when the render scale is below 1 (a temporal
    /// upscaler: render-resolution input, history and output at the surface's
    /// size). Off, TAA resolves at the render resolution and the upscale pass
    /// scales its result, the order mobile renderers use (Unity URP): the
    /// temporal pass then costs render_scale² as much, which on a phone's 2-3x
    /// density display is most of the frame. Default off on Android, on
    /// elsewhere. Triggers a resize, since TAA's history changes size.
    pub fn set_temporal_upscale(&mut self, enabled: bool) {
        if enabled != self.temporal_upscale {
            self.temporal_upscale = enabled;
            self.taa_current_idx = 0;
            self.taa_frame_index = 0;
            self.taa_history_valid = false;
            self.taa_history_written = false;
            // native_size(): before the platform's first resize native_width is 0,
            // and resize(0, 0) would configure a 1 x 1 surface.
            let (w, h) = self.native_size();
            self.resize(w, h, self.logical_width, self.logical_height);
        }
    }

    /// The temporal path, by mode: 0 the TAA at the render resolution and then the spatial upscale
    /// (the fast TAA: the path phones ran), 1 the mobile temporal super resolution (the fast TAA
    /// reconstructing at the output resolution), 2 the full temporal super resolution, anything
    /// else the device's own (`auto_temporal_mode`). Switches TAA's flags (`set_taa_fast`,
    /// `set_temporal_upscale`); the render scale is the game's.
    pub fn set_temporal_upscale_mode(&mut self, mode: u32) {
        let (fast, upscale) = temporal_flags(if mode <= 2 {
            mode
        } else {
            auto_temporal_mode()
        });
        self.set_taa_fast(fast);
        self.set_temporal_upscale(upscale);
    }

    /// The fast TAA: the current pixel as rendered, history clamped to its
    /// 5-pixel cross, one bilinear history fetch (`fs_main_fast`), instead of
    /// the full reconstruction with its provenance and detail-lock
    /// heuristics. The low tier of temporal AA, for TAA resolving at the
    /// render resolution (`set_temporal_upscale(false)`). Default on Android
    /// (Pixel 4a: 16 -> 4 ms at 0.5 render scale).
    pub fn set_taa_fast(&mut self, on: bool) {
        if on != self.taa_fast {
            self.taa_fast = on;
            self.taa_history_valid = false;
        }
    }

    /// The sun shadow's filter: `true` takes 4 hardware-PCF taps (a
    /// 3x3-texel tent: the filter mobile renderers default to, a quarter of
    /// the cost), `false` the 16-tap Poisson disc. Default 4-tap on Android.
    /// Applies from the current frame (dir_light_count.w).
    pub fn set_shadow_filter_4tap(&mut self, on: bool) {
        self.shadow_map.filter_4tap = on;
        self.lighting_uniforms.dir_light_count[3] = if on { 1.0 } else { 0.0 };
    }

    /// Apply one coherent quality tier. Resolution, temporal reconstruction,
    /// upscale filtering, sharpening, and effects change together. Individual
    /// setters remain overrides and should be called after this method.
    pub fn apply_quality_preset(&mut self, preset: u32) {
        let config = device_profile(quality_preset_config(preset), self.gpu_class());
        self.set_render_scale(config.render_scale);
        self.set_taa_enabled(config.taa);
        self.set_upscale_mode(config.upscale_mode);
        self.set_sharpen_strength(config.composite_sharpen);
        self.set_cas_strength(config.cas_sharpen);
        self.set_shadows_enabled(config.shadows);
        self.set_ssao_enabled(config.ssao);
        self.set_bloom_enabled(config.bloom);
        self.set_ssr_enabled(config.ssr);
        self.set_ssgi_enabled(config.ssgi);
        self.set_motion_blur_enabled(config.motion_blur);
        self.set_sss_enabled(config.sss);
        self.set_skin_scattering_enabled(config.skin_scattering);
        self.set_skin_contact_taps(config.skin_contact_taps);
        self.set_fabric_detail(config.fabric_detail);
        self.set_texture_array_anisotropy(config.array_anisotropy);
        self.set_chromatic_aberration(config.chromatic_aberration);
    }
}

#[cfg(test)]
mod tests {
    use super::{device_profile, gpu_class, quality_preset_config, GpuClass, DEFAULT_RENDER_SCALE};

    #[test]
    fn gpu_class_matches_mobile_families() {
        for low in [
            "Adreno (TM) 618",
            "Adreno (TM) 630",
            "Adreno 505",
            "Mali-G52 MC2",
            "Mali-G72",
            "Mali-T880",
            "PowerVR Rogue GE8320",
        ] {
            assert_eq!(gpu_class(low), GpuClass::Low, "{low}");
        }
        for standard in [
            "Adreno (TM) 640",
            "Adreno (TM) 740",
            "Mali-G78 MP20",
            "Mali-G710",
            "Apple M1 Max",
            "NVIDIA GeForce RTX 4080",
            "Immortalis-G715",
        ] {
            assert_eq!(gpu_class(standard), GpuClass::Standard, "{standard}");
        }
    }

    #[test]
    fn low_class_presets_drop_the_costly_post_effects_only() {
        for preset in 0..=4 {
            let tier = quality_preset_config(preset);
            let low = device_profile(tier, GpuClass::Low);
            assert_eq!(low.composite_sharpen, 0.0);
            assert!(!low.ssao && !low.ssr && !low.ssgi);
            assert_eq!(low.array_anisotropy, 1);
            assert_eq!(
                (low.taa, low.shadows, low.bloom),
                (tier.taa, tier.shadows, tier.bloom)
            );
            assert_eq!(low.render_scale, tier.render_scale);
            assert_eq!(device_profile(tier, GpuClass::Standard), tier);
        }
    }

    #[test]
    fn the_mobile_low_class_also_drops_aberration_and_motion_blur() {
        for preset in 0..=4 {
            let tier = quality_preset_config(preset);
            let low = super::mobile_low_profile(tier);
            assert_eq!(low.chromatic_aberration, 0.0);
            assert!(!low.motion_blur);
            assert!(!low.ssao && !low.ssr && !low.ssgi);
            assert_eq!(
                (low.render_scale, low.taa, low.shadows, low.bloom),
                (tier.render_scale, tier.taa, tier.shadows, tier.bloom)
            );
        }
    }

    #[test]
    fn tiers_raise_resolution_monotonically_and_ultra_is_native() {
        let configs = (0..=4).map(quality_preset_config).collect::<Vec<_>>();
        assert_eq!(DEFAULT_RENDER_SCALE, 0.75);
        assert_eq!(configs[4].render_scale, 1.0);
        for pair in configs.windows(2) {
            assert!(pair[0].render_scale < pair[1].render_scale);
        }
    }

    #[test]
    fn reconstruction_and_sharpening_are_explicit_per_tier() {
        let off = quality_preset_config(0);
        let low = quality_preset_config(1);
        let medium = quality_preset_config(2);
        let high = quality_preset_config(3);
        let ultra = quality_preset_config(4);

        assert!(!off.taa && !low.taa);
        assert!(medium.taa && high.taa && ultra.taa);
        assert_eq!(off.upscale_mode, 0);
        assert_eq!(low.upscale_mode, 1);
        assert_eq!(off.composite_sharpen, 0.0);
        assert!(low.composite_sharpen < medium.composite_sharpen);
        assert!(medium.composite_sharpen < high.composite_sharpen);
        assert!(high.composite_sharpen < ultra.composite_sharpen);
        assert!([off, low, medium, high, ultra]
            .iter()
            .all(|config| config.cas_sharpen == 0.0));
        assert!([off, low, medium, high, ultra]
            .iter()
            .all(|config| !config.sss));
    }

    #[test]
    fn out_of_range_presets_clamp_to_ultra_policy() {
        assert_eq!(quality_preset_config(5), quality_preset_config(4));
        assert_eq!(quality_preset_config(u32::MAX), quality_preset_config(4));
    }
}

/// The temporal path a device runs unless the game chooses (`set_temporal_upscale_mode`), by its
/// class. PROVISIONAL until each class has its own device measurements: Android keeps the
/// render-resolution fast TAA and the spatial upscale (a temporal pass at a phone's output
/// resolution may cost several times as much: the mobile TSR waits for a phone's numbers); other
/// mobile and TV devices of the mid and low classes take the mobile TSR (a third of the full
/// TSR's cost and, at half resolution, the closer picture); desktops and the high class keep the
/// full TSR.
pub(crate) fn auto_temporal_mode_for(
    class: crate::device_class::DeviceClass,
    android: bool,
) -> u32 {
    use crate::device_class::DeviceClass;
    if android {
        return 0;
    }
    match class {
        DeviceClass::Desktop | DeviceClass::MobileHigh => 2,
        DeviceClass::MobileMid | DeviceClass::MobileLow => 1,
    }
}

/// This device's `auto_temporal_mode_for`.
pub(crate) fn auto_temporal_mode() -> u32 {
    auto_temporal_mode_for(
        crate::device_class::device_class(),
        cfg!(target_os = "android"),
    )
}

/// A mode's (fast TAA, temporal upscale) flags.
pub(crate) const fn temporal_flags(mode: u32) -> (bool, bool) {
    match mode {
        0 => (true, false),
        1 => (true, true),
        _ => (false, true),
    }
}

#[cfg(test)]
mod temporal_mode_tests {
    use super::{auto_temporal_mode_for, temporal_flags};
    use crate::device_class::DeviceClass;

    #[test]
    fn each_class_gets_its_provisional_temporal_path() {
        for class in [
            DeviceClass::Desktop,
            DeviceClass::MobileHigh,
            DeviceClass::MobileMid,
            DeviceClass::MobileLow,
        ] {
            assert_eq!(auto_temporal_mode_for(class, true), 0, "Android {class:?}");
        }
        assert_eq!(auto_temporal_mode_for(DeviceClass::Desktop, false), 2);
        assert_eq!(auto_temporal_mode_for(DeviceClass::MobileHigh, false), 2);
        assert_eq!(auto_temporal_mode_for(DeviceClass::MobileMid, false), 1);
        assert_eq!(auto_temporal_mode_for(DeviceClass::MobileLow, false), 1);
        assert_eq!(temporal_flags(0), (true, false));
        assert_eq!(temporal_flags(1), (true, true));
        assert_eq!(temporal_flags(2), (false, true));
    }
}
