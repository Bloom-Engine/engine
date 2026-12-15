//! The probe behind `check` on Android: the loader, its version, a 1.1 instance with no
//! extensions, and each device's version and swapchain. No surface and no device are created, so
//! it can run before the Activity has a window. Its instance is gone when it returns.

use super::{Probe, ProbedDevice};
use ash::vk;

pub fn probe() -> Probe {
    unsafe {
        let Ok(entry) = ash::Entry::load() else {
            return Probe::NoLoader;
        };
        // `None`: the loader has no vkEnumerateInstanceVersion, which makes it 1.0.
        let loader = entry
            .try_enumerate_instance_version()
            .ok()
            .flatten()
            .unwrap_or(vk::API_VERSION_1_0);
        if loader < vk::API_VERSION_1_1 {
            return Probe::LoaderVersion(loader);
        }
        let app = vk::ApplicationInfo::default()
            .application_name(c"bloom device check")
            .api_version(vk::API_VERSION_1_1);
        let info = vk::InstanceCreateInfo::default().application_info(&app);
        let instance = match entry.create_instance(&info, None) {
            Ok(instance) => instance,
            Err(error) => return Probe::InstanceRefused(format!("{error:?}")),
        };
        let devices = instance
            .enumerate_physical_devices()
            .unwrap_or_default()
            .into_iter()
            .map(|physical| {
                let properties = instance.get_physical_device_properties(physical);
                let swapchain = instance
                    .enumerate_device_extension_properties(physical)
                    .unwrap_or_default()
                    .iter()
                    .any(|e| e.extension_name_as_c_str() == Ok(ash::khr::swapchain::NAME));
                ProbedDevice {
                    name: properties
                        .device_name_as_c_str()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .into_owned(),
                    vendor_id: properties.vendor_id,
                    device_id: properties.device_id,
                    driver_version: properties.driver_version,
                    api_version: properties.api_version,
                    swapchain,
                }
            })
            .collect();
        instance.destroy_instance(None);
        Probe::Devices(devices)
    }
}
