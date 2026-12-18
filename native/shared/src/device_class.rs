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

#[cfg(test)]
mod tests {
    use super::*;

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
}
