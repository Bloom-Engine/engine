//! Whether this device can run Bloom, asked once at start, before any game code runs.
//!
//! An Android shell asks first (`BloomGameBridge.nativeDeviceUnsupported`, `native/android`). On
//! a device below the minimum it shows a screen that says so and never starts the game. Without
//! the check, the device gets as far as `bloom_init_window` and stops there with a panic. The
//! guards, in order:
//!
//! 1. a Vulkan loader;
//! 2. the loader's own version, from `vkEnumerateInstanceVersion` (a loader without it is 1.0);
//! 3. a 1.1 instance the driver accepts;
//! 4. a device that offers 1.1 and a swapchain;
//! 5. one such device that is not on the deny list (`deny`).
//!
//! The probe itself can crash inside a driver. A marker file holds the build and a count around
//! it (`check`). After two starts in a row that left it there, the device is refused without
//! probing again. A successful probe clears the marker, and a new build tries again.
//!
//! Everything here except the probe is pure, so it is tested on any host. The probe
//! (`vulkan_probe`) is Android's only.

use std::path::Path;

pub mod deny;
#[cfg(all(
    target_os = "android",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub mod vulkan_probe;

/// The marker's file name in the app's files directory.
pub const MARKER: &str = "bloom_device_probe";

/// Starts in a row that left the marker before the device is refused without a probe.
pub const REFUSE_AFTER: u32 = 2;

/// One device, as the probe saw it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProbedDevice {
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_version: u32,
    /// The Vulkan version the device offers, packed as Vulkan packs it.
    pub api_version: u32,
    /// Whether it offers `VK_KHR_swapchain`.
    pub swapchain: bool,
}

/// What the probe found, in the order of the guards.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Probe {
    /// No Vulkan loader (`libvulkan.so`) could be opened.
    NoLoader,
    /// The loader's version, below 1.1: no instance was asked for.
    LoaderVersion(u32),
    /// The driver refused a 1.1 instance, with its error.
    InstanceRefused(String),
    /// The instance's devices.
    Devices(Vec<ProbedDevice>),
}

/// Why a device is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    /// No loader, or the driver refused the instance.
    NoVulkan,
    /// Vulkan below 1.1, from the loader or from every device.
    Below11,
    /// 1.1, but no device with a swapchain.
    NoSwapchain,
    /// The probe crashed in the last `REFUSE_AFTER` starts of this build.
    ProbeCrashed,
    /// Every usable device is on the deny list (`deny`).
    Denied,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    Supported,
    /// `found` completes "This device has: …" on the screen and the logcat sentence.
    Unsupported {
        reason: Reason,
        found: String,
    },
}

impl Verdict {
    fn refuse(reason: Reason, found: impl Into<String>) -> Self {
        Verdict::Unsupported {
            reason,
            found: found.into(),
        }
    }

    /// What the device was found to have, or `None` when it is supported.
    pub fn found(&self) -> Option<&str> {
        match self {
            Verdict::Supported => None,
            Verdict::Unsupported { found, .. } => Some(found),
        }
    }

    /// The one sentence for the log, as the panic in `bloom_init_window` says it.
    pub fn sentence(&self) -> Option<String> {
        self.found()
            .map(|found| crate::minimum::below(crate::minimum::VULKAN, found))
    }
}

/// "1.0" from a packed Vulkan version.
fn version(packed: u32) -> String {
    format!("{}.{}", (packed >> 22) & 0x7f, (packed >> 12) & 0x3ff)
}

const V1_1: u32 = (1 << 22) | (1 << 12);

/// The verdict on what the probe found, with Bloom's deny list.
pub fn verdict(probe: &Probe) -> Verdict {
    verdict_with(probe, deny::DENY_LIST)
}

/// The verdict with a given deny list: a device on it counts as not there.
pub fn verdict_with(probe: &Probe, deny: &[deny::DenyEntry]) -> Verdict {
    match probe {
        Probe::NoLoader => Verdict::refuse(Reason::NoVulkan, "no Vulkan graphics driver"),
        Probe::LoaderVersion(v) => {
            Verdict::refuse(Reason::Below11, format!("Vulkan {} only", version(*v)))
        }
        Probe::InstanceRefused(error) => Verdict::refuse(
            Reason::NoVulkan,
            format!("a Vulkan driver that refuses version 1.1 ({error})"),
        ),
        Probe::Devices(devices) => {
            let Some(best) = devices.iter().max_by_key(|d| d.api_version) else {
                return Verdict::refuse(Reason::NoVulkan, "no Vulkan graphics device");
            };
            if best.api_version < V1_1 {
                return Verdict::refuse(
                    Reason::Below11,
                    format!("Vulkan {} only ({})", version(best.api_version), best.name),
                );
            }
            let mut usable = devices
                .iter()
                .filter(|d| d.api_version >= V1_1 && d.swapchain);
            let Some(first) = usable.clone().next() else {
                return Verdict::refuse(
                    Reason::NoSwapchain,
                    format!("a Vulkan 1.1 device without a swapchain ({})", best.name),
                );
            };
            if usable.all(|d| deny::denied(deny, d).is_some()) {
                return Verdict::refuse(
                    Reason::Denied,
                    format!(
                        "a graphics driver known not to work with Bloom ({}, driver {:#x})",
                        first.name, first.driver_version
                    ),
                );
            }
            Verdict::Supported
        }
    }
}

/// What a start does about the marker it found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Launch {
    /// The probe crashed in the last `REFUSE_AFTER` starts of this build: refuse, keep the marker.
    Refuse,
    /// Write this marker, probe, then remove it.
    Probe { marker: String },
}

/// The marker's text: "<count> <build>".
fn marker(count: u32, build: &str) -> String {
    format!("{count} {build}\n")
}

/// The decision at start, from the marker an earlier start left (if any) and this build.
pub fn on_launch(left: Option<&str>, build: &str) -> Launch {
    let count = left
        .and_then(|text| text.trim_end_matches('\n').split_once(' '))
        .filter(|(_, its_build)| *its_build == build)
        .and_then(|(count, _)| count.parse::<u32>().ok())
        .unwrap_or(0);
    if count >= REFUSE_AFTER {
        return Launch::Refuse;
    }
    Launch::Probe {
        marker: marker(count + 1, build),
    }
}

fn probe_crashed() -> Verdict {
    Verdict::refuse(
        Reason::ProbeCrashed,
        format!(
            "a graphics driver that stopped the app during its device check at the last {REFUSE_AFTER} starts"
        ),
    )
}

/// The whole check: the marker in `dir`, around `probe`. A marker that cannot be written does not
/// stop the probe; it only means a crash in it is not counted.
pub fn check(dir: &Path, build: &str, probe: impl FnOnce() -> Probe) -> Verdict {
    let path = dir.join(MARKER);
    let left = std::fs::read_to_string(&path).ok();
    match on_launch(left.as_deref(), build) {
        Launch::Refuse => probe_crashed(),
        Launch::Probe { marker } => {
            let written = write_synced(&path, &marker);
            let found = probe();
            if written {
                let _ = std::fs::remove_file(&path);
            }
            verdict(&found)
        }
    }
}

/// Written and on disk before the probe runs, so a crash in it still leaves the marker.
fn write_synced(path: &Path, text: &str) -> bool {
    use std::io::Write;
    std::fs::File::create(path)
        .and_then(|mut file| {
            file.write_all(text.as_bytes())?;
            file.sync_all()
        })
        .is_ok()
}

#[cfg(test)]
mod tests;
