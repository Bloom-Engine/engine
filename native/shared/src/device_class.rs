//! Device classes (issue #769): what a phone, tablet or TV can carry, decided once at start from
//! what the engine can read about the device, so that a game gets the best picture the device
//! can hold without a change in the game.
//!
//! This module only decides the class; it does not change a setting. The classes:
//!
//! - `MobileLow`: GPUs a generation or more below current mid-range (the rules of
//!   `renderer::low_tier`: Adreno below 640 and 710/720, Mali up to G72 and small G76/G77,
//!   PowerVR), Apple A13 and older, or a device with about 3 GB of memory or less, whatever
//!   its GPU. The reference is a Pixel 4a (Adreno 618, 6 GB) and a 3 GB Apple TV (A12).
//! - `MobileMid`: the rest of current phones and TVs, and any mobile GPU this table does not
//!   know (the run-time governor corrects an unknown one from measured frame times).
//! - `MobileHigh`: Adreno 740 and newer, Immortalis and Mali-G720 and newer, Apple A17 and
//!   newer, Apple M-series in a tablet.
//! - `Desktop`: everything on a desktop operating system or in a browser. The class never
//!   changes anything there, so desktop pictures (and the golden tests) stay as they are.
//!
//! `BLOOM_DEVICE_CLASS=low|mid|high|desktop` forces a class (on Android the property
//! `debug.bloom.class` sets the same variable), to try a class on another device.
//!
//! The decision and its reasons are one line, `bloom quality: class ...` (`log_line`), printed
//! once when the class is decided under `BLOOM_QUALITY_LOG=1` or `BLOOM_MEM_STATS=1`.

use std::sync::OnceLock;

/// A device's class (see the module comment).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeviceClass {
    Desktop,
    MobileLow,
    MobileMid,
    MobileHigh,
}

impl DeviceClass {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Desktop => "desktop",
            Self::MobileLow => "low",
            Self::MobileMid => "mid",
            Self::MobileHigh => "high",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "desktop" => Some(Self::Desktop),
            "low" | "mobile-low" => Some(Self::MobileLow),
            "mid" | "mobile-mid" => Some(Self::MobileMid),
            "high" | "mobile-high" => Some(Self::MobileHigh),
            _ => None,
        }
    }

    /// The number a game reads (`getDeviceClass`): 0 desktop, 1 low, 2 mid, 3 high.
    pub const fn code(self) -> u32 {
        match self {
            Self::Desktop => 0,
            Self::MobileLow => 1,
            Self::MobileMid => 2,
            Self::MobileHigh => 3,
        }
    }

    pub const fn is_mobile(self) -> bool {
        !matches!(self, Self::Desktop)
    }
}

/// What the class is decided from. Anything unknown is `None`/0 and does not count.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DeviceFacts {
    /// The GPU adapter's name ("Adreno (TM) 618", "Apple A12 GPU").
    pub gpu_name: String,
    /// The hardware model where the platform says ("AppleTV11,1", "Pixel 4a").
    pub model: String,
    /// Physical memory in bytes.
    pub memory_bytes: Option<u64>,
    /// The panel's size in physical pixels.
    pub panel: Option<(u32, u32)>,
    /// Whether the operating system is a phone, tablet or TV one (Android, iOS, iPadOS, tvOS,
    /// visionOS). False: desktop and browser.
    pub mobile_os: bool,
}

/// About 3 GB of memory or less. A "3 GB" device reports a little under 3 GiB, a "4 GB" one
/// a little under 4 GiB (part is kept by the system), so the line is drawn between them.
const LOW_MEMORY_BYTES: u64 = 3_584 * 1024 * 1024;

/// The class of a device with these facts, and why.
pub fn classify(facts: &DeviceFacts) -> (DeviceClass, &'static str) {
    if !facts.mobile_os {
        return (DeviceClass::Desktop, "desktop operating system");
    }
    if facts
        .memory_bytes
        .is_some_and(|bytes| bytes <= LOW_MEMORY_BYTES)
    {
        return (DeviceClass::MobileLow, "3 GB of memory or less");
    }
    match gpu_tier(&facts.gpu_name).or_else(|| apple_model_tier(&facts.model)) {
        Some(class) => (class, "GPU family"),
        None => (DeviceClass::MobileMid, "GPU not in the table"),
    }
}

/// The class a mobile GPU's name puts it in, `None` for a name the table does not know.
fn gpu_tier(name: &str) -> Option<DeviceClass> {
    let n = name.to_ascii_lowercase();
    if crate::renderer::low_tier::is_low_tier_gpu_name(name) {
        return Some(DeviceClass::MobileLow);
    }
    if let Some(model) = number_after(&n, "adreno") {
        return Some(if model >= 740 {
            DeviceClass::MobileHigh
        } else {
            DeviceClass::MobileMid
        });
    }
    if n.contains("immortalis") {
        return Some(DeviceClass::MobileHigh);
    }
    if let Some(model) = number_after(&n, "mali-g") {
        return Some(if model >= 720 {
            DeviceClass::MobileHigh
        } else {
            DeviceClass::MobileMid
        });
    }
    if n.contains("xclipse") {
        return Some(DeviceClass::MobileMid);
    }
    // Metal names an Apple GPU after its chip: "Apple A12 GPU", "Apple A15 GPU", "Apple M1".
    if let Some(rest) = n.strip_prefix("apple ") {
        if rest.starts_with('m') && rest[1..].starts_with(|c: char| c.is_ascii_digit()) {
            return Some(DeviceClass::MobileHigh);
        }
        if rest.starts_with('a') {
            return number_after(rest, "a").map(apple_chip_tier);
        }
    }
    None
}

/// Apple A-series chips: A13 and older low, A14 to A16 mid, A17 and newer high.
fn apple_chip_tier(chip: u32) -> DeviceClass {
    match chip {
        0..=13 => DeviceClass::MobileLow,
        14..=16 => DeviceClass::MobileMid,
        _ => DeviceClass::MobileHigh,
    }
}

/// The class from an Apple TV's model identifier, for a GPU name that does not say its chip.
/// "AppleTV11,1" is the A12 one, "AppleTV14,1" the A15 one; older ones are A10X and A8.
fn apple_model_tier(model: &str) -> Option<DeviceClass> {
    let generation = number_after(&model.to_ascii_lowercase(), "appletv")?;
    Some(if generation >= 14 {
        DeviceClass::MobileMid
    } else {
        DeviceClass::MobileLow
    })
}

/// The first run of digits after `key` in `s` (`"adreno (tm) 618"` -> 618).
fn number_after(s: &str, key: &str) -> Option<u32> {
    let rest = &s[s.find(key)? + key.len()..];
    let digits: String = rest
        .chars()
        .skip_while(|c| !c.is_ascii_digit())
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse().ok()
}

/// The class forced by `BLOOM_DEVICE_CLASS`, if it names one.
pub fn forced_class() -> Option<DeviceClass> {
    std::env::var("BLOOM_DEVICE_CLASS")
        .ok()
        .as_deref()
        .and_then(DeviceClass::parse)
}

/// The decision: the class, why, and the facts it was made from.
#[derive(Clone, Debug, PartialEq)]
pub struct Decision {
    pub class: DeviceClass,
    pub reason: &'static str,
    pub facts: DeviceFacts,
}

/// `facts`' class, or the forced one.
pub fn decide(facts: DeviceFacts) -> Decision {
    let (class, reason) = match forced_class() {
        Some(class) => (class, "BLOOM_DEVICE_CLASS"),
        None => classify(&facts),
    };
    Decision {
        class,
        reason,
        facts,
    }
}

/// The one line that says what was decided and from what.
pub fn log_line(decision: &Decision) -> String {
    let f = &decision.facts;
    let memory = f.memory_bytes.map_or("unknown".to_owned(), |b| {
        format!("{:.1} GiB", b as f64 / (1u64 << 30) as f64)
    });
    let panel = f
        .panel
        .map_or("unknown".to_owned(), |(w, h)| format!("{w}x{h}"));
    format!(
        "bloom quality: class {} ({}) gpu '{}' model '{}' memory {} panel {}",
        decision.class.label(),
        decision.reason,
        f.gpu_name,
        f.model,
        memory,
        panel
    )
}

/// Whether the quality decisions are printed (`BLOOM_QUALITY_LOG=1`, or `BLOOM_MEM_STATS=1`).
pub fn quality_log_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = |name: &str| std::env::var(name).is_ok_and(|v| !v.is_empty() && v != "0");
        on("BLOOM_QUALITY_LOG") || on("BLOOM_MEM_STATS")
    })
}

static DECIDED: OnceLock<Decision> = OnceLock::new();

/// Decide this process's class from `facts` (the first call wins; later calls return it).
/// Called by the platform once its adapter is chosen.
pub fn note_device(facts: DeviceFacts) -> &'static Decision {
    DECIDED.get_or_init(|| {
        let decision = decide(facts);
        if quality_log_enabled() {
            crate::ffi::log_error(&log_line(&decision));
        }
        decision
    })
}

/// This process's class: the decided one, else the forced one, else desktop.
pub fn device_class() -> DeviceClass {
    match DECIDED.get() {
        Some(decision) => decision.class,
        None => forced_class().unwrap_or(DeviceClass::Desktop),
    }
}

/// Whether the operating system this is built for is a phone, tablet or TV one.
pub const fn mobile_os() -> bool {
    cfg!(any(
        target_os = "android",
        target_os = "ios",
        target_os = "tvos",
        target_os = "visionos"
    ))
}

/// Physical memory in bytes, where the platform says.
pub fn physical_memory_bytes() -> Option<u64> {
    #[cfg(any(target_os = "android", target_os = "linux"))]
    {
        // SAFETY: sysconf only reads.
        let (pages, size) = unsafe {
            (
                libc::sysconf(libc::_SC_PHYS_PAGES),
                libc::sysconf(libc::_SC_PAGESIZE),
            )
        };
        if pages > 0 && size > 0 {
            return Some(pages as u64 * size as u64);
        }
        None
    }
    #[cfg(target_vendor = "apple")]
    {
        let gib = crate::app_services::device_info::device_metric(2);
        (gib > 0.0).then(|| (gib * (1u64 << 30) as f64) as u64)
    }
    #[cfg(not(any(target_os = "android", target_os = "linux", target_vendor = "apple")))]
    None
}

/// The texture budget `setTextureBudget(TEXTURE_BUDGET_AUTO)` gives a device: the megabytes of the
/// first row whose memory (MiB, the least that counts as that size: the system keeps a part) the
/// device has. It goes by the memory: the class says only which of the two tables.
///
/// Every number here is an ESTIMATE to start from, none is measured on a range of devices. A game that
/// knows its own needs gives a number instead.
const AUTO_TEXTURE_BUDGET_MOBILE: [(u64, u32); 3] = [
    (4_608, 512), // more than 4 GB
    (3_584, 500), // 4 GB
    (0, 370),     // 3 GB and less
];
const AUTO_TEXTURE_BUDGET_DESKTOP: [(u64, u32); 3] = [
    (14_336, 3_072), // 16 GB and more
    (7_168, 1_536),  // 8 GB
    (0, 1_024),
];
/// A desktop whose memory is unknown, and the most where the graphics card may have its own, which the
/// engine doesn't read.
const AUTO_TEXTURE_BUDGET_CARD: u32 = 2_048;

/// That table's megabytes; `shared_memory`: the GPU uses the device's memory.
fn auto_texture_budget_for(class: DeviceClass, memory: Option<u64>, shared_memory: bool) -> u32 {
    let row = |table: [(u64, u32); 3], memory: u64| {
        let mib = memory >> 20;
        let row = table.iter().find(|(least, _)| mib >= *least);
        row.map_or(table[2].1, |(_, budget)| *budget)
    };
    match (class.is_mobile(), memory) {
        (true, memory) => row(AUTO_TEXTURE_BUDGET_MOBILE, memory.unwrap_or(0)),
        (false, None) => AUTO_TEXTURE_BUDGET_CARD,
        (false, Some(memory)) => {
            let budget = row(AUTO_TEXTURE_BUDGET_DESKTOP, memory);
            if shared_memory {
                budget
            } else {
                budget.min(AUTO_TEXTURE_BUDGET_CARD)
            }
        }
    }
}

/// The megabytes for this device, `None` on a system the table is not made for: the game gives a
/// number there.
pub fn auto_texture_budget() -> Option<u32> {
    let known = cfg!(any(
        target_vendor = "apple",
        target_os = "android",
        target_os = "linux",
        target_os = "windows"
    ));
    known.then(|| {
        auto_texture_budget_for(
            device_class(),
            physical_memory_bytes(),
            cfg!(target_vendor = "apple"),
        )
    })
}

/// What a class sets. `None`: left as the engine has it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClassSettings {
    /// The most output (swapchain) pixels, in millions: the output scale is chosen so the
    /// surface has at most this many, and never below `MIN_OUTPUT_SCALE`.
    pub output_megapixels: f32,
    /// The quality preset the class starts with (0 Off .. 4 Ultra, see `quality_preset.rs`).
    pub preset: u32,
    pub shadows: Option<bool>,
    pub shadow_map_size: Option<u32>,
    pub shadow_distance: Option<f32>,
    pub shadow_stagger: Option<bool>,
    pub max_texture_size: Option<u32>,
    /// Top mip levels every texture array drops at load, besides the cap above
    /// (`texture_array_detail.rs`).
    pub texture_array_drop_levels: u32,
    pub skin_lod_bias: Option<f32>,
    /// Chromatic aberration, motion blur and film grain off (they cost a low GPU most at the
    /// full output resolution: 6.5 ms for the aberration alone on an Adreno 618).
    pub lens_effects_off: bool,
    /// The volumetric clouds drawn into the environment (reflections, probes, the sky's light):
    /// `Some(false)` keeps them out where a game turns the clouds on.
    pub cloud_reflections: Option<bool>,
    /// The frame rate the class aims at (the run-time governor's target).
    pub target_hz: f32,
    /// Virtual geometry's budgets on this class (its error threshold is set on the renderer
    /// like the other settings; the rest when the game enables virtual geometry).
    pub virtual_geometry: VirtualGeometryBudget,
}

/// What virtual geometry may take on a class (issue #821, step 3): the page pool and error
/// threshold, and the fixed allocations made when it is enabled. See
/// `docs/virtualized-geometry.md`, "Device classes", for why these values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VirtualGeometryBudget {
    /// The page pool, in MiB, when the game does not give a size (`enableVirtualGeometry()`).
    pub pool_megabytes: u32,
    /// The projected error, in render pixels, at which finer clusters are brought in.
    pub error_pixels: f32,
    /// Clusters of every attached archive together: 128 bytes each on the GPU and again on
    /// the CPU.
    pub max_cluster_records: u32,
    /// Clusters one selection may draw (32 bytes each, plus a 16-byte indirect draw).
    pub max_selected_clusters: u32,
    /// Virtual placements in one frame (224 bytes each).
    pub max_instances: u32,
    /// Page bytes uploaded in one frame; pages and evictions in one frame are this over the
    /// 64 KiB page.
    pub max_upload_bytes_per_frame: u64,
    /// CPU bytes held by page reads in flight or waiting for upload.
    pub max_io_bytes: u64,
    /// The sun's cascades request the pages they want, so they can refine
    /// past what the camera has loaded (desktop and high; off below, where
    /// the page pool is smaller and a frame's time tighter).
    pub shadow_cascade_requests: bool,
    /// The projected error, in cube-map texels, at which a local light's
    /// shadow cube takes coarser clusters (the sun's cascades stay at 1): 2
    /// on every class, which keeps a lamp redrawing its whole cube every
    /// frame near 2.5 ms on the 10M stress scene on desktop.
    pub shadow_cube_error_texels: f32,
}

const MIB: u64 = 1024 * 1024;

/// The impulse field's default resolution and the live foliage interactors a class takes
/// (docs/impulse-field.md). The game can still pick another resolution with `setImpulseField`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImpulseBudget {
    pub texels: u32,
    pub interactors: usize,
}

pub const fn impulse_budget(class: DeviceClass) -> ImpulseBudget {
    match class {
        DeviceClass::Desktop | DeviceClass::MobileHigh => ImpulseBudget {
            texels: 256,
            interactors: 64,
        },
        DeviceClass::MobileMid => ImpulseBudget {
            texels: 256,
            interactors: 32,
        },
        DeviceClass::MobileLow => ImpulseBudget {
            texels: 128,
            interactors: 16,
        },
    }
}

/// The virtual geometry budget of `class`. Desktop's is what the engine used before classes
/// had one, so desktop pictures and tests are unchanged.
pub const fn virtual_geometry_budget(class: DeviceClass) -> VirtualGeometryBudget {
    match class {
        DeviceClass::Desktop | DeviceClass::MobileHigh => VirtualGeometryBudget {
            pool_megabytes: 128,
            error_pixels: 1.0,
            max_cluster_records: 1_048_576,
            max_selected_clusters: 1_048_576,
            max_instances: 65_535,
            max_upload_bytes_per_frame: 16 * MIB,
            max_io_bytes: 32 * MIB,
            shadow_cascade_requests: true,
            shadow_cube_error_texels: 2.0,
        },
        DeviceClass::MobileMid => VirtualGeometryBudget {
            pool_megabytes: 96,
            error_pixels: 1.5,
            max_cluster_records: 524_288,
            max_selected_clusters: 262_144,
            max_instances: 32_768,
            max_upload_bytes_per_frame: 8 * MIB,
            max_io_bytes: 16 * MIB,
            shadow_cascade_requests: false,
            shadow_cube_error_texels: 2.0,
        },
        DeviceClass::MobileLow => VirtualGeometryBudget {
            pool_megabytes: 64,
            error_pixels: 2.0,
            max_cluster_records: 262_144,
            max_selected_clusters: 131_072,
            max_instances: 16_384,
            max_upload_bytes_per_frame: 4 * MIB,
            max_io_bytes: 8 * MIB,
            shadow_cascade_requests: false,
            shadow_cube_error_texels: 2.0,
        },
    }
}

/// The virtual geometry budget of this process: its decided class's, else desktop's (a
/// headless renderer, a tool, or a class not decided yet).
pub fn decided_virtual_geometry_budget() -> VirtualGeometryBudget {
    virtual_geometry_budget(DECIDED.get().map_or(DeviceClass::Desktop, |d| d.class))
}

/// The page pool's size in MiB: the game's own (`requested_megabytes` above 0, which pinned
/// the knob) wins; 0 takes the class's.
pub fn virtual_geometry_pool_megabytes(
    requested_megabytes: u32,
    budget: &VirtualGeometryBudget,
) -> u32 {
    if requested_megabytes > 0 {
        requested_megabytes
    } else {
        budget.pool_megabytes
    }
}

/// The output scale is never chosen below this: a 4K TV of the low class gets 1080p, not less.
pub const MIN_OUTPUT_SCALE: f32 = 0.5;

/// The settings of `class` on a device with `memory_bytes` of memory. `None` for desktop:
/// the class changes nothing there.
pub fn class_settings(class: DeviceClass, memory_bytes: Option<u64>) -> Option<ClassSettings> {
    let gib = memory_bytes.map(|b| b as f64 / (1u64 << 30) as f64);
    let small_memory = gib.is_some_and(|g| g < 4.5);
    match class {
        DeviceClass::Desktop => None,
        DeviceClass::MobileLow => Some(ClassSettings {
            output_megapixels: 1.2,
            preset: 1,
            shadows: Some(true),
            shadow_map_size: Some(1024),
            shadow_distance: Some(40.0),
            shadow_stagger: Some(true),
            max_texture_size: Some(if small_memory { 1024 } else { 2048 }),
            texture_array_drop_levels: crate::texture_array_detail::class_drop_levels(
                DeviceClass::MobileLow,
            ),
            skin_lod_bias: Some(0.7),
            lens_effects_off: true,
            cloud_reflections: Some(false),
            target_hz: 30.0,
            virtual_geometry: virtual_geometry_budget(DeviceClass::MobileLow),
        }),
        DeviceClass::MobileMid => Some(ClassSettings {
            output_megapixels: 2.1,
            preset: 2,
            shadows: None,
            shadow_map_size: Some(2048),
            shadow_distance: None,
            shadow_stagger: None,
            max_texture_size: Some(2048),
            texture_array_drop_levels: crate::texture_array_detail::class_drop_levels(
                DeviceClass::MobileMid,
            ),
            skin_lod_bias: None,
            lens_effects_off: false,
            cloud_reflections: None,
            target_hz: 60.0,
            virtual_geometry: virtual_geometry_budget(DeviceClass::MobileMid),
        }),
        DeviceClass::MobileHigh => Some(ClassSettings {
            output_megapixels: 3.7,
            preset: 3,
            shadows: None,
            shadow_map_size: Some(2048),
            shadow_distance: None,
            shadow_stagger: None,
            max_texture_size: Some(if small_memory { 2048 } else { 4096 }),
            texture_array_drop_levels: crate::texture_array_detail::class_drop_levels(
                DeviceClass::MobileHigh,
            ),
            skin_lod_bias: None,
            lens_effects_off: false,
            cloud_reflections: None,
            target_hz: 60.0,
            virtual_geometry: virtual_geometry_budget(DeviceClass::MobileHigh),
        }),
    }
}

/// The output scale that keeps a `width` x `height` surface within `megapixels`.
pub fn output_scale_for(width: u32, height: u32, megapixels: f32) -> f32 {
    let pixels = width as f64 * height as f64;
    if pixels <= 0.0 {
        return 1.0;
    }
    let scale = (megapixels as f64 * 1.0e6 / pixels).sqrt() as f32;
    // two decimals, so the log line says what was set
    ((scale * 100.0).floor() / 100.0).clamp(MIN_OUTPUT_SCALE, 1.0)
}

/// The renderer settings a class makes after the renderer is built. Implemented by the
/// renderer; a test implements it to see what was set.
pub trait QualitySink {
    /// The surface's size in physical pixels.
    fn surface_size(&self) -> (u32, u32);
    fn set_output_scale(&mut self, scale: f32);
    fn apply_quality_preset(&mut self, preset: u32);
    fn set_shadows_enabled(&mut self, on: bool);
    fn set_shadow_distance(&mut self, metres: f32);
    fn set_shadow_cascade_stagger(&mut self, on: bool);
    fn set_skin_lod_bias(&mut self, bias: f32);
    fn set_chromatic_aberration(&mut self, strength: f32);
    fn set_motion_blur_enabled(&mut self, on: bool);
    fn set_film_grain(&mut self, strength: f32);
    fn set_virtual_geometry_error_pixels(&mut self, pixels: f32);
    fn set_volumetric_cloud_reflections(&mut self, on: bool);
}

/// The settings needed before the renderer is built (the shadow maps' size, and the texture
/// cap for the textures loaded from the start), each unless the game set it. Returns what it
/// set, for the log line.
pub fn apply_before_renderer(settings: &ClassSettings, pins: &crate::quality_pins::Pins) -> String {
    use crate::quality_pins::Knob;
    let mut said = Vec::new();
    if let Some(size) = settings.shadow_map_size {
        if !pins.is_pinned(Knob::ShadowMapSize) && crate::shadows::store_cascade_map_size(size) {
            said.push(format!("shadow-map-size {size}"));
        }
    }
    if let Some(px) = settings.max_texture_size {
        #[cfg(feature = "models3d")]
        if !pins.is_pinned(Knob::MaxTextureSize) {
            crate::models::set_max_model_texture_size(px);
            said.push(format!("max-texture-size {px}"));
        }
        #[cfg(not(feature = "models3d"))]
        let _ = px;
    }
    if !pins.is_pinned(Knob::TextureArrayDetail) {
        let levels = settings.texture_array_drop_levels;
        crate::texture_array_detail::set_class_drop_levels(levels);
        said.push(format!("texture-array-drop {levels}"));
    }
    said.join(" ")
}

/// The settings made on the renderer, each unless the game set that knob. Returns what it set.
pub fn apply_to(
    settings: &ClassSettings,
    pins: &crate::quality_pins::Pins,
    sink: &mut impl QualitySink,
) -> String {
    use crate::quality_pins::Knob;
    let mut said = Vec::new();
    if !pins.is_pinned(Knob::QualityPreset) {
        sink.apply_quality_preset(settings.preset);
        said.push(format!("preset {}", settings.preset));
    }
    if !pins.is_pinned(Knob::OutputScale) {
        let (w, h) = sink.surface_size();
        let scale = output_scale_for(w, h, settings.output_megapixels);
        sink.set_output_scale(scale);
        said.push(format!(
            "output-scale {scale:.2} ({w}x{h}, at most {} MP)",
            settings.output_megapixels
        ));
    }
    if let Some(on) = settings.shadows {
        if !pins.is_pinned(Knob::Shadows) {
            sink.set_shadows_enabled(on);
            said.push(format!("shadows {}", if on { "on" } else { "off" }));
        }
    }
    if let Some(metres) = settings.shadow_distance {
        if !pins.is_pinned(Knob::ShadowDistance) {
            sink.set_shadow_distance(metres);
            said.push(format!("shadow-distance {metres}"));
        }
    }
    if let Some(on) = settings.shadow_stagger {
        if !pins.is_pinned(Knob::ShadowStagger) {
            sink.set_shadow_cascade_stagger(on);
            said.push(format!("shadow-stagger {}", if on { "on" } else { "off" }));
        }
    }
    if let Some(bias) = settings.skin_lod_bias {
        if !pins.is_pinned(Knob::SkinLodBias) {
            sink.set_skin_lod_bias(bias);
            said.push(format!("skin-lod-bias {bias}"));
        }
    }
    if settings.lens_effects_off {
        if !pins.is_pinned(Knob::ChromaticAberration) {
            sink.set_chromatic_aberration(0.0);
            said.push("chromatic-aberration off".to_owned());
        }
        if !pins.is_pinned(Knob::MotionBlur) {
            sink.set_motion_blur_enabled(false);
            said.push("motion-blur off".to_owned());
        }
        if !pins.is_pinned(Knob::FilmGrain) {
            sink.set_film_grain(0.0);
            said.push("film-grain off".to_owned());
        }
    }
    if let Some(on) = settings.cloud_reflections {
        if !pins.is_pinned(Knob::CloudReflections) {
            sink.set_volumetric_cloud_reflections(on);
            said.push(format!(
                "cloud-reflections {}",
                if on { "on" } else { "off" }
            ));
        }
    }
    if !pins.is_pinned(Knob::VirtualGeometryError) {
        let px = settings.virtual_geometry.error_pixels;
        sink.set_virtual_geometry_error_pixels(px);
        said.push(format!("virtual-geometry-error {px}"));
    }
    said.join(" ")
}

/// Whether this process's class sets anything (a mobile class, decided).
pub fn decided_settings() -> Option<ClassSettings> {
    let decision = DECIDED.get()?;
    class_settings(decision.class, decision.facts.memory_bytes)
}

/// Called by `Renderer::new` (a renderer with a window; headless ones never are) before it
/// builds anything.
pub fn renderer_starting() {
    if let Some(settings) = decided_settings() {
        let said = apply_before_renderer(&settings, crate::quality_pins::pins());
        if quality_log_enabled() && !said.is_empty() {
            crate::ffi::log_error(&format!(
                "bloom quality: class {} sets {said}",
                device_class().label()
            ));
        }
    }
}

/// Called by `Renderer::new` once the renderer is built.
pub fn renderer_built(sink: &mut impl QualitySink) {
    if let Some(settings) = decided_settings() {
        let pins = crate::quality_pins::pins();
        let said = apply_to(&settings, pins, sink);
        if quality_log_enabled() {
            crate::ffi::log_error(&format!(
                "bloom quality: class {} sets {said} target {} fps; pinned by the game: [{}]",
                device_class().label(),
                settings.target_hz,
                pins.labels()
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_texture_budget_goes_by_the_memory() {
        // what devices of these sizes report: a little less
        let gib = |gib: f64| Some((gib * 0.93 * (1u64 << 30) as f64) as u64);
        for (size, mobile, desktop) in [
            (3.0, 370, 1024),
            (4.0, 500, 1024),
            (6.0, 512, 1024),
            (8.0, 512, 1536),
            (16.0, 512, 3072),
            (64.0, 512, 3072),
        ] {
            for class in [DeviceClass::MobileLow, DeviceClass::MobileHigh] {
                assert_eq!(auto_texture_budget_for(class, gib(size), true), mobile);
            }
            let of = |shared| auto_texture_budget_for(DeviceClass::Desktop, gib(size), shared);
            assert_eq!((of(true), of(false)), (desktop, desktop.min(2048)));
        }
        let unknown = |class| auto_texture_budget_for(class, None, true);
        assert_eq!(unknown(DeviceClass::MobileMid), 370);
        assert_eq!(unknown(DeviceClass::Desktop), 2048);
    }

    fn phone(gpu: &str, gib: f64) -> DeviceFacts {
        DeviceFacts {
            gpu_name: gpu.into(),
            model: String::new(),
            memory_bytes: Some((gib * (1u64 << 30) as f64) as u64),
            panel: Some((1080, 2340)),
            mobile_os: true,
        }
    }

    #[test]
    fn reference_devices_are_low() {
        // Pixel 4a: 6 GB, Adreno 618; it reports about 5.5 GiB.
        assert_eq!(
            classify(&phone("Adreno (TM) 618", 5.47)).0,
            DeviceClass::MobileLow
        );
        // Apple TV 4K (2nd generation): A12, 3 GB.
        let tv = DeviceFacts {
            gpu_name: "Apple A12 GPU".into(),
            model: "AppleTV11,1".into(),
            memory_bytes: Some(2_900 * 1024 * 1024),
            panel: Some((3840, 2160)),
            mobile_os: true,
        };
        assert_eq!(classify(&tv).0, DeviceClass::MobileLow);
        // The A12 TV is low by its GPU too, with memory not known.
        let a12 = DeviceFacts {
            memory_bytes: None,
            ..tv.clone()
        };
        assert_eq!(classify(&a12).0, DeviceClass::MobileLow);
    }

    #[test]
    fn the_a15_tv_with_4_gb_is_mid() {
        // Apple TV 4K (3rd generation): A15, 4 GB (about 3.7 GiB reported).
        let tv = DeviceFacts {
            gpu_name: "Apple A15 GPU".into(),
            model: "AppleTV14,1".into(),
            memory_bytes: Some(3_800 * 1024 * 1024),
            panel: Some((3840, 2160)),
            mobile_os: true,
        };
        assert_eq!(classify(&tv), (DeviceClass::MobileMid, "GPU family"));
        // and by its model alone when the GPU's name does not give the chip
        let unnamed = DeviceFacts {
            gpu_name: "Apple GPU".into(),
            ..tv
        };
        assert_eq!(classify(&unnamed).0, DeviceClass::MobileMid);
    }

    #[test]
    fn gpu_families_map_to_classes() {
        for (gpu, class) in [
            ("Adreno (TM) 610", DeviceClass::MobileLow),
            ("Adreno (TM) 710", DeviceClass::MobileLow),
            ("Mali-G52 MC2", DeviceClass::MobileLow),
            ("Mali-G76 MC4", DeviceClass::MobileLow),
            ("PowerVR Rogue GE8320", DeviceClass::MobileLow),
            ("Apple A13 GPU", DeviceClass::MobileLow),
            ("Adreno (TM) 640", DeviceClass::MobileMid),
            ("Adreno (TM) 660", DeviceClass::MobileMid),
            ("Adreno (TM) 730", DeviceClass::MobileMid),
            ("Mali-G76 MP12", DeviceClass::MobileMid),
            ("Mali-G78 MP20", DeviceClass::MobileMid),
            ("Mali-G710 MC10", DeviceClass::MobileMid),
            ("Samsung Xclipse 920", DeviceClass::MobileMid),
            ("Apple A15 GPU", DeviceClass::MobileMid),
            ("Adreno (TM) 740", DeviceClass::MobileHigh),
            ("Adreno (TM) 830", DeviceClass::MobileHigh),
            ("Mali-G720 MC7", DeviceClass::MobileHigh),
            ("Mali-G715-Immortalis MC11", DeviceClass::MobileHigh),
            ("Apple A17 Pro GPU", DeviceClass::MobileHigh),
            ("Apple M2", DeviceClass::MobileHigh),
        ] {
            assert_eq!(classify(&phone(gpu, 8.0)).0, class, "{gpu}");
        }
    }

    #[test]
    fn little_memory_is_low_whatever_the_gpu() {
        assert_eq!(
            classify(&phone("Adreno (TM) 740", 2.8)).0,
            DeviceClass::MobileLow
        );
        // A "4 GB" device (3.7 GiB reported) is not low on memory alone.
        assert_eq!(
            classify(&phone("Adreno (TM) 740", 3.7)).0,
            DeviceClass::MobileHigh
        );
        // Unknown memory does not count.
        let mut facts = phone("Adreno (TM) 740", 8.0);
        facts.memory_bytes = None;
        assert_eq!(classify(&facts).0, DeviceClass::MobileHigh);
    }

    #[test]
    fn an_unknown_mobile_gpu_is_mid_and_an_apple_tv_model_decides_an_unnamed_chip() {
        assert_eq!(
            classify(&phone("Some New GPU 9000", 8.0)),
            (DeviceClass::MobileMid, "GPU not in the table")
        );
        let mut tv = phone("Apple GPU", 4.0);
        tv.model = "AppleTV14,1".into();
        assert_eq!(classify(&tv).0, DeviceClass::MobileMid);
        tv.model = "AppleTV11,1".into();
        assert_eq!(classify(&tv).0, DeviceClass::MobileLow);
    }

    #[test]
    fn a_desktop_is_desktop_whatever_its_gpu() {
        let mut facts = phone("Adreno (TM) 618", 2.0);
        facts.mobile_os = false;
        assert_eq!(classify(&facts).0, DeviceClass::Desktop);
        let mut mac = phone("Apple M1 Max", 64.0);
        mac.mobile_os = false;
        assert_eq!(classify(&mac).0, DeviceClass::Desktop);
    }

    #[test]
    fn class_names_round_trip_and_the_log_line_says_everything() {
        for class in [
            DeviceClass::Desktop,
            DeviceClass::MobileLow,
            DeviceClass::MobileMid,
            DeviceClass::MobileHigh,
        ] {
            assert_eq!(DeviceClass::parse(class.label()), Some(class));
        }
        assert_eq!(DeviceClass::parse("nonsense"), None);
        let decision = Decision {
            class: DeviceClass::MobileLow,
            reason: "GPU family",
            facts: phone("Adreno (TM) 618", 5.5),
        };
        assert_eq!(
            log_line(&decision),
            "bloom quality: class low (GPU family) gpu 'Adreno (TM) 618' model '' memory 5.5 GiB panel 1080x2340"
        );
    }

    #[test]
    fn this_build_reports_its_memory_where_the_platform_says() {
        if cfg!(any(
            target_os = "android",
            target_os = "linux",
            target_vendor = "apple"
        )) {
            assert!(physical_memory_bytes().is_some_and(|b| b > (256 << 20)));
        }
    }

    #[derive(Default, Debug)]
    struct Seen {
        size: (u32, u32),
        calls: Vec<String>,
    }

    impl QualitySink for Seen {
        fn surface_size(&self) -> (u32, u32) {
            self.size
        }
        fn set_output_scale(&mut self, scale: f32) {
            self.calls.push(format!("output {scale}"));
        }
        fn apply_quality_preset(&mut self, preset: u32) {
            self.calls.push(format!("preset {preset}"));
        }
        fn set_shadows_enabled(&mut self, on: bool) {
            self.calls.push(format!("shadows {on}"));
        }
        fn set_shadow_distance(&mut self, metres: f32) {
            self.calls.push(format!("distance {metres}"));
        }
        fn set_shadow_cascade_stagger(&mut self, on: bool) {
            self.calls.push(format!("stagger {on}"));
        }
        fn set_skin_lod_bias(&mut self, bias: f32) {
            self.calls.push(format!("skin {bias}"));
        }
        fn set_chromatic_aberration(&mut self, strength: f32) {
            self.calls.push(format!("ca {strength}"));
        }
        fn set_motion_blur_enabled(&mut self, on: bool) {
            self.calls.push(format!("motion {on}"));
        }
        fn set_film_grain(&mut self, strength: f32) {
            self.calls.push(format!("grain {strength}"));
        }
        fn set_virtual_geometry_error_pixels(&mut self, pixels: f32) {
            self.calls.push(format!("vg-error {pixels}"));
        }
        fn set_volumetric_cloud_reflections(&mut self, on: bool) {
            self.calls.push(format!("cloud-reflections {on}"));
        }
    }

    #[test]
    fn desktop_gets_no_settings() {
        assert_eq!(class_settings(DeviceClass::Desktop, Some(64 << 30)), None);
    }

    #[test]
    fn the_output_budget_keeps_pixels_and_never_goes_below_half() {
        // Pixel 4a: 2.53 MP, low budget 1.2 MP -> 0.68 (734 x 1591).
        assert_eq!(output_scale_for(1080, 2340, 1.2), 0.68);
        // A 4K TV of the low class stops at 1080p.
        assert_eq!(output_scale_for(3840, 2160, 1.2), MIN_OUTPUT_SCALE);
        // A surface already within the budget is left at 1.
        assert_eq!(output_scale_for(1280, 720, 2.1), 1.0);
        assert_eq!(output_scale_for(0, 0, 1.2), 1.0);
    }

    #[test]
    fn the_low_class_sets_everything_it_has_when_nothing_is_pinned() {
        let low = class_settings(DeviceClass::MobileLow, Some(6 << 30)).unwrap();
        let mut seen = Seen {
            size: (1080, 2340),
            ..Default::default()
        };
        let said = apply_to(&low, &crate::quality_pins::Pins::new(), &mut seen);
        assert_eq!(
            seen.calls,
            [
                "preset 1",
                "output 0.68",
                "shadows true",
                "distance 40",
                "stagger true",
                "skin 0.7",
                "ca 0",
                "motion false",
                "grain 0",
                "cloud-reflections false",
                "vg-error 2"
            ]
        );
        assert!(said.starts_with("preset 1 output-scale 0.68 (1080x2340, at most 1.2 MP)"));
        assert_eq!(low.max_texture_size, Some(2048));
        assert_eq!(
            class_settings(DeviceClass::MobileLow, Some(3 << 30))
                .unwrap()
                .max_texture_size,
            Some(1024)
        );
    }

    #[test]
    fn a_game_that_set_shadow_size_and_texture_cap_keeps_them_and_the_class_sets_the_rest() {
        use crate::quality_pins::{Knob, Pins};
        let low = class_settings(DeviceClass::MobileLow, Some(3 << 30)).unwrap();
        let pins = Pins::new();
        pins.pin(Knob::ShadowMapSize);
        pins.pin(Knob::MaxTextureSize);
        pins.pin(Knob::TextureArrayDetail);
        // What the game set itself before the window is not touched: with all three pinned the
        // class sets nothing before the renderer (and so leaves the process's globals alone).
        assert_eq!(apply_before_renderer(&low, &pins), "");
        // and the class still makes all its other settings
        let mut seen = Seen {
            size: (1080, 2340),
            ..Default::default()
        };
        apply_to(&low, &pins, &mut seen);
        assert_eq!(seen.calls.len(), 11);
    }

    #[test]
    fn a_pinned_renderer_knob_is_skipped_and_only_that_one() {
        use crate::quality_pins::{Knob, Pins};
        let low = class_settings(DeviceClass::MobileLow, Some(6 << 30)).unwrap();
        let pins = Pins::new();
        pins.pin(Knob::OutputScale);
        pins.pin(Knob::ChromaticAberration);
        let mut seen = Seen {
            size: (1080, 2340),
            ..Default::default()
        };
        apply_to(&low, &pins, &mut seen);
        assert!(!seen
            .calls
            .iter()
            .any(|c| c.starts_with("output") || c.starts_with("ca")));
        assert_eq!(seen.calls.len(), 9);
    }

    #[test]
    fn each_class_has_its_virtual_geometry_budget() {
        let budget = |class| virtual_geometry_budget(class);
        let low = budget(DeviceClass::MobileLow);
        let mid = budget(DeviceClass::MobileMid);
        let high = budget(DeviceClass::MobileHigh);
        let desktop = budget(DeviceClass::Desktop);
        assert_eq!(
            (
                low.pool_megabytes,
                low.error_pixels,
                low.max_cluster_records
            ),
            (64, 2.0, 262_144)
        );
        assert_eq!(
            (
                mid.pool_megabytes,
                mid.error_pixels,
                mid.max_cluster_records
            ),
            (96, 1.5, 524_288)
        );
        assert_eq!(
            (
                high.pool_megabytes,
                high.error_pixels,
                high.max_cluster_records
            ),
            (128, 1.0, 1_048_576)
        );
        // desktop keeps what the engine used before classes had a budget
        assert_eq!(desktop, high);
        assert_eq!(desktop.max_selected_clusters, 1_048_576);
        assert_eq!(desktop.max_instances, 65_535);
        assert_eq!(desktop.max_upload_bytes_per_frame, 16 * MIB);
        assert_eq!(desktop.max_io_bytes, 32 * MIB);
        // a lower class never gets more of anything
        for (lower, upper) in [(low, mid), (mid, high)] {
            assert!(lower.pool_megabytes < upper.pool_megabytes);
            assert!(lower.error_pixels > upper.error_pixels);
            assert!(lower.max_cluster_records < upper.max_cluster_records);
            assert!(lower.max_selected_clusters < upper.max_selected_clusters);
            assert!(lower.max_instances < upper.max_instances);
            assert!(lower.max_upload_bytes_per_frame < upper.max_upload_bytes_per_frame);
            assert!(lower.max_io_bytes < upper.max_io_bytes);
        }
        // and each mobile class's settings carry its budget
        for class in [
            DeviceClass::MobileLow,
            DeviceClass::MobileMid,
            DeviceClass::MobileHigh,
        ] {
            assert_eq!(
                class_settings(class, Some(6 << 30))
                    .unwrap()
                    .virtual_geometry,
                budget(class)
            );
        }
    }

    #[test]
    fn the_low_class_fixed_virtual_geometry_memory_fits_a_3_gb_tv() {
        // What enabling virtual geometry allocates up front at the low budget, GPU and CPU:
        // pool, cluster table (GPU and its CPU copy), selected clusters and their indirect
        // draws, instances, one frame's uploads and the page reads' reservation.
        let fixed = |b: VirtualGeometryBudget| {
            u64::from(b.pool_megabytes) * MIB
                + 2 * 128 * u64::from(b.max_cluster_records)
                + (32 + 16) * u64::from(b.max_selected_clusters)
                + 224 * u64::from(b.max_instances)
                + b.max_upload_bytes_per_frame
                + b.max_io_bytes
        };
        let low = fixed(virtual_geometry_budget(DeviceClass::MobileLow));
        let desktop = fixed(virtual_geometry_budget(DeviceClass::Desktop));
        // under 10% of the 1.9 GB a 3 GB TV gives the whole app
        assert!(low < 190 * MIB, "{}", low / MIB);
        assert!(desktop > 3 * low, "{} {}", desktop / MIB, low / MIB);
    }

    #[test]
    fn the_game_sized_pool_wins_and_zero_takes_the_class() {
        let low = virtual_geometry_budget(DeviceClass::MobileLow);
        assert_eq!(virtual_geometry_pool_megabytes(0, &low), 64);
        assert_eq!(virtual_geometry_pool_megabytes(256, &low), 256);
        // a process with no class decided is desktop
        assert_eq!(
            decided_virtual_geometry_budget().pool_megabytes,
            DECIDED
                .get()
                .map_or(128, |d| virtual_geometry_budget(d.class).pool_megabytes)
        );
    }

    #[test]
    fn a_game_set_virtual_geometry_error_survives_the_class() {
        use crate::quality_pins::{Knob, Pins};
        let low = class_settings(DeviceClass::MobileLow, Some(3 << 30)).unwrap();
        let pins = Pins::new();
        pins.pin(Knob::VirtualGeometryError);
        let mut seen = Seen {
            size: (3840, 2160),
            ..Default::default()
        };
        let said = apply_to(&low, &pins, &mut seen);
        assert!(!seen.calls.iter().any(|c| c.starts_with("vg-error")));
        assert!(!said.contains("virtual-geometry-error"));
        // the rest of the class is still set
        assert_eq!(seen.calls.len(), 10);
        // unpinned, the mid class sets its own
        let mid = class_settings(DeviceClass::MobileMid, Some(4 << 30)).unwrap();
        let mut seen = Seen {
            size: (3840, 2160),
            ..Default::default()
        };
        let said = apply_to(&mid, &Pins::new(), &mut seen);
        assert_eq!(seen.calls.last().unwrap(), "vg-error 1.5");
        assert!(said.ends_with("virtual-geometry-error 1.5"));
    }

    /// The low class keeps the volumetric clouds out of the environment unless the game chose.
    #[test]
    fn the_low_class_keeps_the_clouds_out_of_reflections_unless_the_game_chose() {
        use crate::quality_pins::{Knob, Pins};
        let low = class_settings(DeviceClass::MobileLow, Some(6 << 30)).unwrap();
        let mut seen = Seen::default();
        let said = apply_to(&low, &Pins::new(), &mut seen);
        assert!(seen.calls.iter().any(|c| c == "cloud-reflections false"));
        assert!(said.contains("cloud-reflections off"));
        let pins = Pins::new();
        pins.pin(Knob::CloudReflections);
        let mut seen = Seen::default();
        apply_to(&low, &pins, &mut seen);
        assert!(!seen
            .calls
            .iter()
            .any(|c| c.starts_with("cloud-reflections")));
        for class in [DeviceClass::MobileMid, DeviceClass::MobileHigh] {
            let mut seen = Seen::default();
            apply_to(
                &class_settings(class, Some(6 << 30)).unwrap(),
                &Pins::new(),
                &mut seen,
            );
            assert!(!seen
                .calls
                .iter()
                .any(|c| c.starts_with("cloud-reflections")));
        }
    }
}
