//! Devices and drivers Bloom refuses although they pass the checks: the deny list.
//!
//! Empty. An entry comes only from a real crash report: a device that passes the probe and still
//! cannot run Bloom. Each entry names that report in `source`. A device that matches is treated as
//! if it were not there, so a phone with a second, unlisted device still starts. The refusal reads
//! like the others ("This device has: a graphics driver known not to work with Bloom (…)").

use super::ProbedDevice;

/// One entry. Every field that is set must match; a field that is `None` matches anything.
#[derive(Clone, Copy, Debug)]
pub struct DenyEntry {
    /// `VkPhysicalDeviceProperties::vendorID` (0x5143 Qualcomm, 0x13b5 ARM, ...).
    pub vendor_id: Option<u32>,
    pub device_id: Option<u32>,
    /// A part of the device's name, e.g. "Adreno (TM) 618".
    pub name_contains: Option<&'static str>,
    /// `driverVersion`, inclusive, as the driver packs it (each vendor packs it its own way).
    pub driver_versions: Option<(u32, u32)>,
    /// The crash report the entry comes from: an issue or a report id.
    pub source: &'static str,
}

/// Bloom's deny list.
pub const DENY_LIST: &[DenyEntry] = &[];

/// The first entry `device` matches, if any.
pub fn denied<'a>(list: &'a [DenyEntry], device: &ProbedDevice) -> Option<&'a DenyEntry> {
    list.iter().find(|entry| {
        entry.vendor_id.is_none_or(|v| v == device.vendor_id)
            && entry.device_id.is_none_or(|v| v == device.device_id)
            && entry
                .name_contains
                .is_none_or(|part| device.name.contains(part))
            && entry
                .driver_versions
                .is_none_or(|(low, high)| (low..=high).contains(&device.driver_version))
    })
}
