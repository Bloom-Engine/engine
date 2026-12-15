//! The engine's `BLOOM_*` variables for the GPU layer, as bgpu's options (RFC 0004, step 3c). bgpu
//! reads no `BLOOM_*` variable itself; every instance the engine makes takes its descriptor from
//! here, so the kits and CI that set them keep working.
//!
//! | Variable | Option |
//! |---|---|
//! | `BLOOM_VULKAN_ADAPTER`, `BLOOM_D3D12_ADAPTER` (part of a name) | `adapter` |
//! | `BLOOM_VULKAN_NO_ARRAYS`, `BLOOM_D3D12_NO_ARRAYS` (set) | `lacking.arrays` |
//! | `BLOOM_VULKAN_RAYS` (`1` on, `0` off), `BLOOM_D3D12_RAYS` (`0` off) | `lacking.rays` |
//! | `BLOOM_D3D12_SHADER_MODEL=6.0` | `lacking.shader_model_6` |
//! | `BLOOM_METAL_RESIDENCY_SET=0` | `lacking.residency_sets` |
//! | `BLOOM_PLATFORM_UPSCALER=off` | `lacking.platform_upscaler` |
//! | `BLOOM_GPU_CHECK` (`1` on, `0` off) | `debug.checks` |
//! | `BLOOM_D3D12_DEBUG=1`, `BLOOM_D3D12_GPU_VALIDATION=1` | `debug.layer`, `debug.gpu_validation` |
//! | `BLOOM_D3D12_CHECK_BARRIERS=1` | `debug.barrier_checks` |
//! | `BLOOM_VULKAN_INFO`, `BLOOM_D3D12_INFO` (set) | `debug.info` |
//! | `BLOOM_VULKAN_SURFACE_LOG` (set) | `debug.surface_log` |
//! | `BLOOM_PASS_STATS` (set, not `0`) | `debug.pass_stats` |
//! | `BLOOM_D3D12_HLSL_ON_ERROR` (set) | `debug.hlsl_on_error` |
//! | `BLOOM_D3D12_AGILITY` (a folder), `BLOOM_D3D12_AGILITY_VERSION` | `agility` |
//! | `BLOOM_COOK_CHECKS=checked` | `debug.shader_checks` |
//! | `BLOOM_COOK_ARRAY_CHECKS=checked` | `debug.array_checks` |
//! | `BLOOM_DXC_DIR` (a folder) | `dxc_folder` |
//! | `BLOOM_COOK_RECORD` (a folder) | `shaders.record` |
//! | `BLOOM_COOKED_SHADERS` (a file) | `shaders.pack` |
//! | `BLOOM_COOK_STRICT` (set) | `shaders.strict` |
//!
//! Where the Vulkan and Direct3D 12 names differ, the build's backend picks: Direct3D 12's in a
//! `bloom_d3d12` build, Vulkan's in any other. A variable that is not set says nothing, and bgpu
//! decides as it does without options.

use crate::gpu;

/// What the `BLOOM_*` variables of this process say.
pub fn options() -> gpu::Options {
    // `var_os`: a variable that is set says so, as bgpu read the switches that only need setting.
    options_from(cfg!(bloom_d3d12), |name| {
        std::env::var_os(name).map(|value| value.to_string_lossy().into_owned())
    })
}

/// A descriptor of no display, with `options()`.
pub fn descriptor() -> gpu::InstanceDescriptor {
    gpu::InstanceDescriptor {
        options: options(),
        ..gpu::InstanceDescriptor::new_without_display_handle()
    }
}

/// `descriptor()`, then the variables bgpu reads itself (`InstanceDescriptor::with_env`).
pub fn descriptor_from_env() -> gpu::InstanceDescriptor {
    descriptor().with_env()
}

/// The mapping, from `var` (a variable's value, if it is set), for Direct3D 12's names or
/// Vulkan's.
pub fn options_from(d3d12: bool, var: impl Fn(&str) -> Option<String>) -> gpu::Options {
    let named = |vulkan: &str, direct: &str| var(if d3d12 { direct } else { vulkan });
    let set = |value: Option<String>| value.is_some().then_some(true);
    // As bgpu read them: some exactly, some trimmed.
    let is =
        |value: Option<String>, wanted: &str| value.is_some_and(|v| v == wanted).then_some(true);
    let trimmed = |value: Option<String>, wanted: &str| {
        value.is_some_and(|v| v.trim() == wanted).then_some(true)
    };
    let mut options = gpu::Options::default();
    options.adapter =
        named("BLOOM_VULKAN_ADAPTER", "BLOOM_D3D12_ADAPTER").filter(|name| !name.is_empty());
    options.lacking.arrays = set(named("BLOOM_VULKAN_NO_ARRAYS", "BLOOM_D3D12_NO_ARRAYS"));
    options.lacking.rays = match (
        d3d12,
        var(if d3d12 {
            "BLOOM_D3D12_RAYS"
        } else {
            "BLOOM_VULKAN_RAYS"
        })
        .as_deref(),
    ) {
        (false, Some("1")) => Some(false),
        (_, Some("0")) => Some(true),
        _ => None,
    };
    options.lacking.shader_model_6 = is(var("BLOOM_D3D12_SHADER_MODEL"), "6.0");
    options.lacking.residency_sets = trimmed(var("BLOOM_METAL_RESIDENCY_SET"), "0");
    options.lacking.platform_upscaler = trimmed(var("BLOOM_PLATFORM_UPSCALER"), "off");
    options.debug.checks = match var("BLOOM_GPU_CHECK").as_deref() {
        Some("1") => Some(true),
        Some("0") => Some(false),
        _ => None,
    };
    options.debug.layer = is(var("BLOOM_D3D12_DEBUG"), "1");
    options.debug.gpu_validation = is(var("BLOOM_D3D12_GPU_VALIDATION"), "1");
    options.debug.barrier_checks = is(var("BLOOM_D3D12_CHECK_BARRIERS"), "1");
    options.debug.info = set(named("BLOOM_VULKAN_INFO", "BLOOM_D3D12_INFO"));
    options.debug.surface_log = set(var("BLOOM_VULKAN_SURFACE_LOG"));
    options.debug.pass_stats = var("BLOOM_PASS_STATS")
        .is_some_and(|v| !v.is_empty() && v != "0")
        .then_some(true);
    options.debug.hlsl_on_error = set(var("BLOOM_D3D12_HLSL_ON_ERROR"));
    options.agility = var("BLOOM_D3D12_AGILITY")
        .filter(|folder| !folder.is_empty())
        .map(|folder| {
            let mut agility = gpu::Agility::new(folder);
            let version = var("BLOOM_D3D12_AGILITY_VERSION").and_then(|v| v.parse().ok());
            if let Some(version) = version {
                agility.version = version;
            }
            agility
        });
    options.debug.shader_checks = is(var("BLOOM_COOK_CHECKS"), "checked");
    options.debug.array_checks = is(var("BLOOM_COOK_ARRAY_CHECKS"), "checked");
    options.dxc_folder = var("BLOOM_DXC_DIR").map(std::path::PathBuf::from);
    options.shaders.record = var("BLOOM_COOK_RECORD").map(std::path::PathBuf::from);
    options.shaders.pack = var("BLOOM_COOKED_SHADERS").map(std::path::PathBuf::from);
    options.shaders.strict = set(var("BLOOM_COOK_STRICT"));
    options
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The options of these variables, and no others, for Vulkan's names or Direct3D 12's.
    fn with(d3d12: bool, vars: &[(&str, &str)]) -> gpu::Options {
        let vars: Vec<(String, String)> = vars
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        options_from(d3d12, move |name| {
            vars.iter().find(|(k, _)| k == name).map(|(_, v)| v.clone())
        })
    }

    #[test]
    fn nothing_set_says_nothing() {
        assert_eq!(with(false, &[]), gpu::Options::default());
        assert_eq!(with(true, &[]), gpu::Options::default());
    }

    #[test]
    fn each_variable_is_its_option() {
        let adapter = |d3d12, name| with(d3d12, &[(name, "Radeon")]).adapter;
        assert_eq!(
            adapter(false, "BLOOM_VULKAN_ADAPTER").as_deref(),
            Some("Radeon")
        );
        assert_eq!(
            adapter(true, "BLOOM_D3D12_ADAPTER").as_deref(),
            Some("Radeon")
        );
        assert_eq!(adapter(true, "BLOOM_VULKAN_ADAPTER"), None);
        assert_eq!(with(false, &[("BLOOM_VULKAN_ADAPTER", "")]).adapter, None);

        let lacking = |d3d12, name, value| with(d3d12, &[(name, value)]).lacking;
        assert_eq!(
            lacking(false, "BLOOM_VULKAN_NO_ARRAYS", "1").arrays,
            Some(true)
        );
        assert_eq!(
            lacking(true, "BLOOM_D3D12_NO_ARRAYS", "1").arrays,
            Some(true)
        );
        assert_eq!(lacking(false, "BLOOM_VULKAN_RAYS", "1").rays, Some(false));
        assert_eq!(lacking(false, "BLOOM_VULKAN_RAYS", "0").rays, Some(true));
        assert_eq!(lacking(true, "BLOOM_D3D12_RAYS", "0").rays, Some(true));
        assert_eq!(lacking(true, "BLOOM_D3D12_RAYS", "1").rays, None);
        assert_eq!(
            lacking(true, "BLOOM_D3D12_SHADER_MODEL", "6.0").shader_model_6,
            Some(true)
        );
        assert_eq!(
            lacking(true, "BLOOM_D3D12_SHADER_MODEL", "6.6").shader_model_6,
            None
        );
        assert_eq!(
            lacking(false, "BLOOM_METAL_RESIDENCY_SET", "0").residency_sets,
            Some(true)
        );
        assert_eq!(
            lacking(false, "BLOOM_PLATFORM_UPSCALER", "off").platform_upscaler,
            Some(true)
        );
        assert_eq!(
            lacking(false, "BLOOM_PLATFORM_UPSCALER", "on").platform_upscaler,
            None
        );

        let debug = |d3d12, name, value| with(d3d12, &[(name, value)]).debug;
        assert_eq!(debug(false, "BLOOM_GPU_CHECK", "1").checks, Some(true));
        assert_eq!(debug(false, "BLOOM_GPU_CHECK", "0").checks, Some(false));
        assert_eq!(debug(true, "BLOOM_D3D12_DEBUG", "1").layer, Some(true));
        assert_eq!(
            debug(true, "BLOOM_D3D12_GPU_VALIDATION", "1").gpu_validation,
            Some(true)
        );
        assert_eq!(
            debug(true, "BLOOM_D3D12_CHECK_BARRIERS", "1").barrier_checks,
            Some(true)
        );
        assert_eq!(debug(false, "BLOOM_VULKAN_INFO", "1").info, Some(true));
        assert_eq!(debug(true, "BLOOM_D3D12_INFO", "1").info, Some(true));
        assert_eq!(
            debug(false, "BLOOM_VULKAN_SURFACE_LOG", "1").surface_log,
            Some(true)
        );
        assert_eq!(debug(false, "BLOOM_PASS_STATS", "1").pass_stats, Some(true));
        assert_eq!(debug(false, "BLOOM_PASS_STATS", "0").pass_stats, None);
        assert_eq!(
            debug(true, "BLOOM_D3D12_HLSL_ON_ERROR", "1").hlsl_on_error,
            Some(true)
        );

        // The edges: empty, trimmed, unknown values.
        assert_eq!(with(true, &[("BLOOM_D3D12_AGILITY", "")]).agility, None);
        let unparsed = [
            ("BLOOM_D3D12_AGILITY", "sdk"),
            ("BLOOM_D3D12_AGILITY_VERSION", "new"),
        ];
        assert_eq!(with(true, &unparsed).agility.map(|a| a.version), Some(616));
        assert_eq!(debug(false, "BLOOM_GPU_CHECK", "yes").checks, None);
        assert_eq!(
            lacking(false, "BLOOM_METAL_RESIDENCY_SET", " 0 ").residency_sets,
            Some(true)
        );
        assert_eq!(
            lacking(false, "BLOOM_PLATFORM_UPSCALER", " off ").platform_upscaler,
            Some(true)
        );
        assert_eq!(
            lacking(true, "BLOOM_D3D12_SHADER_MODEL", " 6.0").shader_model_6,
            None
        );
        assert_eq!(lacking(false, "BLOOM_VULKAN_RAYS", "yes").rays, None);
        assert_eq!(debug(true, "BLOOM_D3D12_DEBUG", "true").layer, None);

        let agility = with(
            true,
            &[
                ("BLOOM_D3D12_AGILITY", "sdk"),
                ("BLOOM_D3D12_AGILITY_VERSION", "717"),
            ],
        )
        .agility
        .expect("an Agility SDK");
        assert_eq!(
            (agility.folder.to_str(), agility.version),
            (Some("sdk"), 717)
        );
    }

    /// The cooked shaders' variables, for either backend's names.
    #[test]
    fn the_cooked_shaders_variables_are_their_options() {
        use std::path::PathBuf;
        for d3d12 in [false, true] {
            let checks = |value| with(d3d12, &[("BLOOM_COOK_CHECKS", value)]).debug;
            assert_eq!(checks("checked").shader_checks, Some(true));
            assert_eq!(checks("1").shader_checks, None);
            let arrays = |value| with(d3d12, &[("BLOOM_COOK_ARRAY_CHECKS", value)]).debug;
            assert_eq!(arrays("checked").array_checks, Some(true));
            assert_eq!(arrays("on").array_checks, None);
            assert_eq!(
                with(d3d12, &[("BLOOM_DXC_DIR", "dxc")]).dxc_folder,
                Some(PathBuf::from("dxc"))
            );
            let shaders = |name, value| with(d3d12, &[(name, value)]).shaders;
            assert_eq!(
                shaders("BLOOM_COOK_RECORD", "requests").record,
                Some(PathBuf::from("requests"))
            );
            assert_eq!(
                shaders("BLOOM_COOKED_SHADERS", "vulkan.pack").pack,
                Some(PathBuf::from("vulkan.pack"))
            );
            assert_eq!(shaders("BLOOM_COOK_STRICT", "1").strict, Some(true));
            // Set is enough, as bgpu read it.
            assert_eq!(shaders("BLOOM_COOK_STRICT", "").strict, Some(true));
        }
    }
}
