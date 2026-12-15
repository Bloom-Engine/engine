//! What a program says to bgpu when it makes an instance (`InstanceDescriptor::options`), in place
//! of environment variables: which adapter, what to do without, and what to check or print.
//!
//! Each value is an `Option`: `None` leaves it to bgpu, which for now still reads the old
//! `BLOOM_*` variable of that name (RFC 0004, step 3: those go). `Options::from_env` is the one
//! reader of the environment that stays, with `BGPU_*` names, for a program that wants it.
//!
//! **Process-wide.** Some values hold for the whole process, not for one instance: they are read
//! where no device is at hand. `Instance::new` (`gpu/instance.rs`, before any backend's) sets
//! them; a second instance that says otherwise is a logged warning, and the later word holds.
//! They are marked so below. Until an instance says one, the old variable decides it; a change,
//! from that to the instance's word or from one instance's to the next, holds for what is made or
//! checked afterwards, not for what already was.

use std::path::PathBuf;

/// What a program says to bgpu at `Instance::new`. Made with `Default` and set field by field.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Options {
    /// The adapters whose name holds this come before all others (Vulkan, Direct3D 12): a
    /// comparison of backends on a computer with two GPUs must be on one of them.
    pub adapter: Option<String>,
    /// What to do without, though the device has it.
    pub lacking: Lacking,
    /// What to check and print.
    pub debug: Diagnostics,
    /// Direct3D 12: make devices with this Agility SDK.
    pub agility: Option<Agility>,
}

/// What to do without, though the device has it: `Some(true)` does without, `Some(false)` uses it
/// where bgpu would not by default, `None` is bgpu's choice.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Lacking {
    /// Binding arrays (`TEXTURE_BINDING_ARRAY` and non-uniform indexing): a device without them,
    /// as a phone is, on a desktop. Vulkan, Direct3D 12.
    pub arrays: Option<bool>,
    /// Ray queries. Vulkan (off by default on Android), Direct3D 12.
    pub rays: Option<bool>,
    /// Shader model 6.x: shaders cooked for 6.0, to test that variant. Direct3D 12.
    pub shader_model_6: Option<bool>,
    /// Residency sets. Metal. Process-wide.
    pub residency_sets: Option<bool>,
    /// The platform's upscaler (MetalFX), for an A/B in one binary. Metal. Process-wide.
    pub platform_upscaler: Option<bool>,
}

/// What to check and print: `Some(true)` on, `Some(false)` off, `None` bgpu's choice.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Diagnostics {
    /// Bind group layouts and groups checked against the limits, a refusal a panic; on by
    /// default in debug builds. Process-wide.
    pub checks: Option<bool>,
    /// Direct3D 12's debug layer, also without `InstanceFlags::VALIDATION`.
    pub layer: Option<bool>,
    /// Direct3D 12's GPU-based validation, with the debug layer.
    pub gpu_validation: Option<bool>,
    /// Direct3D 12: each texture barrier also recorded alone and checked, where the debug layer
    /// cannot be had. Process-wide.
    pub barrier_checks: Option<bool>,
    /// What the backend chose for the device, printed when it is made. Vulkan, Direct3D 12.
    pub info: Option<bool>,
    /// Each swapchain made, printed. Vulkan.
    pub surface_log: Option<bool>,
    /// Each render pass's counts by its label (`pass_totals`). Process-wide.
    pub pass_stats: Option<bool>,
    /// The HLSL of a shader the compiler refused, printed. Direct3D 12. Process-wide.
    pub hlsl_on_error: Option<bool>,
}

/// An Agility SDK: the folder of `D3D12Core.dll` (`build/native/bin/x64` of the package
/// Microsoft.Direct3D.D3D12) and its SDK version.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Agility {
    pub folder: PathBuf,
    pub version: u32,
}

impl Agility {
    /// The SDK in `folder`, of version 616.
    pub fn new(folder: impl Into<PathBuf>) -> Self {
        Self {
            folder: folder.into(),
            version: 616,
        }
    }
}

impl Options {
    /// The `BGPU_*` variables: `BGPU_ADAPTER=<part of a name>`; `BGPU_NO_ARRAYS`, `BGPU_NO_RAYS`,
    /// `BGPU_SHADER_MODEL_6_0`, `BGPU_NO_RESIDENCY_SETS`, `BGPU_NO_PLATFORM_UPSCALER`;
    /// `BGPU_CHECK`, `BGPU_DEBUG_LAYER`, `BGPU_GPU_VALIDATION`, `BGPU_CHECK_BARRIERS`, `BGPU_INFO`,
    /// `BGPU_SURFACE_LOG`, `BGPU_PASS_STATS`, `BGPU_HLSL_ON_ERROR`; `BGPU_AGILITY=<folder>` and
    /// `BGPU_AGILITY_VERSION`. A switch is `1` (on) or `0` (off); unset or anything else says
    /// nothing. So `BGPU_NO_ARRAYS=0` uses arrays, where the old `BLOOM_*_NO_ARRAYS` meant
    /// without them whatever its value.
    pub fn from_env() -> Self {
        let var = |name: &str| std::env::var(name).ok().filter(|value| !value.is_empty());
        let switch = |name: &str| match var(name).as_deref().map(str::trim) {
            Some("1") => Some(true),
            Some("0") => Some(false),
            _ => None,
        };
        let agility = var("BGPU_AGILITY").map(|folder| {
            let mut agility = Agility::new(folder);
            if let Some(version) = var("BGPU_AGILITY_VERSION").and_then(|v| v.parse().ok()) {
                agility.version = version;
            }
            agility
        });
        Self {
            adapter: var("BGPU_ADAPTER"),
            lacking: Lacking {
                arrays: switch("BGPU_NO_ARRAYS"),
                rays: switch("BGPU_NO_RAYS"),
                shader_model_6: switch("BGPU_SHADER_MODEL_6_0"),
                residency_sets: switch("BGPU_NO_RESIDENCY_SETS"),
                platform_upscaler: switch("BGPU_NO_PLATFORM_UPSCALER"),
            },
            debug: Diagnostics {
                checks: switch("BGPU_CHECK"),
                layer: switch("BGPU_DEBUG_LAYER"),
                gpu_validation: switch("BGPU_GPU_VALIDATION"),
                barrier_checks: switch("BGPU_CHECK_BARRIERS"),
                info: switch("BGPU_INFO"),
                surface_log: switch("BGPU_SURFACE_LOG"),
                pass_stats: switch("BGPU_PASS_STATS"),
                hlsl_on_error: switch("BGPU_HLSL_ON_ERROR"),
            },
            agility,
        }
    }

    /// These, with what `other` says where these say nothing.
    pub fn or(self, other: Self) -> Self {
        let (l, d) = (self.lacking, self.debug);
        let (ol, od) = (other.lacking, other.debug);
        Self {
            adapter: self.adapter.or(other.adapter),
            lacking: Lacking {
                arrays: l.arrays.or(ol.arrays),
                rays: l.rays.or(ol.rays),
                shader_model_6: l.shader_model_6.or(ol.shader_model_6),
                residency_sets: l.residency_sets.or(ol.residency_sets),
                platform_upscaler: l.platform_upscaler.or(ol.platform_upscaler),
            },
            debug: Diagnostics {
                checks: d.checks.or(od.checks),
                layer: d.layer.or(od.layer),
                gpu_validation: d.gpu_validation.or(od.gpu_validation),
                barrier_checks: d.barrier_checks.or(od.barrier_checks),
                info: d.info.or(od.info),
                surface_log: d.surface_log.or(od.surface_log),
                pass_stats: d.pass_stats.or(od.pass_stats),
                hlsl_on_error: d.hlsl_on_error.or(od.hlsl_on_error),
            },
            agility: self.agility.or(other.agility),
        }
    }
}

/// A process-wide value an instance sets (`Options`): unset until one says it.
#[derive(Debug)]
pub(crate) struct Switch {
    name: &'static str,
    /// 0 unset, 1 off, 2 on.
    state: std::sync::atomic::AtomicU8,
}

impl Switch {
    pub(crate) const fn new(name: &'static str) -> Self {
        Self {
            name,
            state: std::sync::atomic::AtomicU8::new(0),
        }
    }

    /// What an instance said; `None` if none has.
    #[inline]
    pub(crate) fn get(&self) -> Option<bool> {
        match self.state.load(std::sync::atomic::Ordering::Relaxed) {
            0 => None,
            1 => Some(false),
            _ => Some(true),
        }
    }

    /// An instance says `value`. A second that says otherwise is warned of; its word holds.
    fn set(&self, value: Option<bool>) {
        let Some(on) = value else {
            return;
        };
        let new = 1 + u8::from(on);
        let old = self.state.swap(new, std::sync::atomic::Ordering::Relaxed);
        if old != 0 && old != new {
            log::warn!(
                "gpu: a second instance turns the process-wide option `{}` {}",
                self.name,
                if on { "on" } else { "off" }
            );
        }
    }
}

#[allow(dead_code)] // Read by some backends only.
pub(crate) static CHECKS: Switch = Switch::new("debug.checks");
#[allow(dead_code)] // Read by some backends only.
pub(crate) static PASS_STATS: Switch = Switch::new("debug.pass_stats");
#[allow(dead_code)] // Read by some backends only.
pub(crate) static BARRIER_CHECKS: Switch = Switch::new("debug.barrier_checks");
#[allow(dead_code)] // Read by some backends only.
pub(crate) static HLSL_ON_ERROR: Switch = Switch::new("debug.hlsl_on_error");
#[allow(dead_code)] // Read by some backends only.
pub(crate) static NO_RESIDENCY_SETS: Switch = Switch::new("lacking.residency_sets");
#[allow(dead_code)] // Read by some backends only.
pub(crate) static NO_PLATFORM_UPSCALER: Switch = Switch::new("lacking.platform_upscaler");

/// Sets the process-wide values `options` says: `gpu::Instance::new` calls it, before the
/// backend's, whichever backend that is.
pub(crate) fn apply(options: &Options) {
    CHECKS.set(options.debug.checks);
    PASS_STATS.set(options.debug.pass_stats);
    BARRIER_CHECKS.set(options.debug.barrier_checks);
    HLSL_ON_ERROR.set(options.debug.hlsl_on_error);
    NO_RESIDENCY_SETS.set(options.lacking.residency_sets);
    NO_PLATFORM_UPSCALER.set(options.lacking.platform_upscaler);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_a_program_says_comes_before_what_the_environment_says() {
        let mut said = Options::default();
        said.adapter = Some("first".into());
        said.lacking.arrays = Some(false);
        let mut env = Options::default();
        env.adapter = Some("second".into());
        env.lacking.arrays = Some(true);
        env.debug.info = Some(true);
        env.agility = Some(Agility::new("sdk"));
        let both = said.or(env);
        assert_eq!(both.adapter.as_deref(), Some("first"));
        assert_eq!(both.lacking.arrays, Some(false));
        assert_eq!(both.debug.info, Some(true));
        assert_eq!(both.agility.map(|a| a.version), Some(616));
        assert_eq!(both.lacking.rays, None);
    }

    #[test]
    fn a_switch_is_unset_until_an_instance_says_it_and_the_later_word_holds() {
        let switch = Switch::new("test");
        assert_eq!(switch.get(), None);
        switch.set(None);
        assert_eq!(switch.get(), None);
        switch.set(Some(true));
        assert_eq!(switch.get(), Some(true));
        switch.set(Some(false));
        assert_eq!(switch.get(), Some(false));
    }
}
