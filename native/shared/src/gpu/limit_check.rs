//! Bind group layouts and pipeline layouts checked against the limits the device was opened with,
//! by Bloom's own backends (issue 402).
//!
//! wgpu refuses a layout that binds more of a kind in a shader stage than the device allows, and
//! that has caught engine bugs: a renderer asks the device for one set of limits and then builds a
//! pipeline beyond them. Metal, Vulkan and D3D12 often accept such a layout anyway (their own
//! limits are higher than what was asked for), so the bug ships and shows on the first device
//! whose limits are the asked-for ones. The browser's WebGPU validates layouts itself.
//!
//! On in debug builds, and in release with `BLOOM_GPU_LIMIT_CHECK=1` (CI's test runs set it);
//! `BLOOM_GPU_LIMIT_CHECK=0` turns it off in debug. A layout beyond a limit panics, naming the
//! layout, the limit and both numbers, as wgpu's validation does. Counted as wgpu counts: per
//! shader stage, an array's elements against the binding-array limits instead of the kind's.

use super::{BindGroupLayoutEntry, BindingType, BufferBindingType, Limits, ShaderStages};

/// Whether layouts are checked in this process.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("BLOOM_GPU_LIMIT_CHECK").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => cfg!(debug_assertions),
    })
}

/// What one shader stage binds.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct Stage {
    storage_buffers: u32,
    uniform_buffers: u32,
    sampled_textures: u32,
    storage_textures: u32,
    samplers: u32,
    array_elements: u32,
    array_samplers: u32,
}

/// What a pipeline layout binds, by stage, and its dynamic buffers.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct Counts {
    stages: [Stage; 3],
    dynamic_uniform: u32,
    dynamic_storage: u32,
}

const STAGES: [(ShaderStages, &str); 3] = [
    (ShaderStages::VERTEX, "vertex"),
    (ShaderStages::FRAGMENT, "fragment"),
    (ShaderStages::COMPUTE, "compute"),
];

impl Counts {
    fn add(&mut self, entries: &[BindGroupLayoutEntry]) {
        for entry in entries {
            let n = entry.count.map_or(1, |n| n.get());
            let array = entry.count.is_some();
            for (i, (stage, _)) in STAGES.iter().enumerate() {
                if !entry.visibility.contains(*stage) {
                    continue;
                }
                let s = &mut self.stages[i];
                match entry.ty {
                    BindingType::Sampler(_) if array => s.array_samplers += n,
                    BindingType::Sampler(_) => s.samplers += n,
                    _ if array => s.array_elements += n,
                    BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        ..
                    } => s.uniform_buffers += n,
                    BindingType::Buffer {
                        ty: BufferBindingType::Storage { .. },
                        ..
                    } => s.storage_buffers += n,
                    BindingType::Texture { .. } | BindingType::ExternalTexture => {
                        s.sampled_textures += n
                    }
                    BindingType::StorageTexture { .. } => s.storage_textures += n,
                    BindingType::AccelerationStructure { .. } => {}
                }
            }
            if let BindingType::Buffer {
                ty,
                has_dynamic_offset: true,
                ..
            } = entry.ty
            {
                match ty {
                    BufferBindingType::Uniform => self.dynamic_uniform += n,
                    BufferBindingType::Storage { .. } => self.dynamic_storage += n,
                }
            }
        }
    }

    /// The first limit these counts pass: (what, how many, the limit).
    fn over(&self, limits: &Limits) -> Option<(String, u32, u32)> {
        for (i, (_, stage)) in STAGES.iter().enumerate() {
            let s = &self.stages[i];
            let checks = [
                (
                    s.storage_buffers,
                    limits.max_storage_buffers_per_shader_stage,
                    "storage buffers",
                ),
                (
                    s.uniform_buffers,
                    limits.max_uniform_buffers_per_shader_stage,
                    "uniform buffers",
                ),
                (
                    s.sampled_textures,
                    limits.max_sampled_textures_per_shader_stage,
                    "sampled textures",
                ),
                (
                    s.storage_textures,
                    limits.max_storage_textures_per_shader_stage,
                    "storage textures",
                ),
                (s.samplers, limits.max_samplers_per_shader_stage, "samplers"),
                (
                    s.array_elements,
                    limits.max_binding_array_elements_per_shader_stage,
                    "binding array elements",
                ),
                (
                    s.array_samplers,
                    limits.max_binding_array_sampler_elements_per_shader_stage,
                    "binding array samplers",
                ),
            ];
            for (have, limit, what) in checks {
                if have > limit {
                    return Some((format!("{what} in the {stage} stage"), have, limit));
                }
            }
        }
        let dynamic = [
            (
                self.dynamic_uniform,
                limits.max_dynamic_uniform_buffers_per_pipeline_layout,
                "dynamic uniform buffers",
            ),
            (
                self.dynamic_storage,
                limits.max_dynamic_storage_buffers_per_pipeline_layout,
                "dynamic storage buffers",
            ),
        ];
        dynamic
            .into_iter()
            .find(|(have, limit, _)| have > limit)
            .map(|(have, limit, what)| (what.to_owned(), have, limit))
    }
}

fn refuse(kind: &str, label: Option<&str>, over: (String, u32, u32)) -> String {
    let (what, have, limit) = over;
    format!(
        "gpu: {kind} `{}` binds {have} {what}; the device was opened with {limit} \
         (BLOOM_GPU_LIMIT_CHECK, gpu/limit_check.rs)",
        label.unwrap_or("(unlabeled)")
    )
}

/// A bind group layout beyond the device's limits on its own, or its binding numbers past them.
pub(crate) fn group(
    label: Option<&str>,
    entries: &[BindGroupLayoutEntry],
    limits: &Limits,
) -> Result<(), String> {
    if let Some(entry) = entries
        .iter()
        .find(|e| e.binding >= limits.max_bindings_per_bind_group)
    {
        return Err(refuse(
            "bind group layout",
            label,
            (
                "as its highest binding number +1".into(),
                entry.binding + 1,
                limits.max_bindings_per_bind_group,
            ),
        ));
    }
    let mut counts = Counts::default();
    counts.add(entries);
    counts
        .over(limits)
        .map_or(Ok(()), |over| Err(refuse("bind group layout", label, over)))
}

/// A pipeline layout's groups together beyond the device's limits, or more groups than it has.
pub(crate) fn pipeline<'a>(
    label: Option<&str>,
    groups: impl ExactSizeIterator<Item = Option<&'a [BindGroupLayoutEntry]>>,
    limits: &Limits,
) -> Result<(), String> {
    let n = groups.len() as u32;
    if n > limits.max_bind_groups {
        return Err(refuse(
            "pipeline layout",
            label,
            ("bind groups".into(), n, limits.max_bind_groups),
        ));
    }
    let mut counts = Counts::default();
    for entries in groups.flatten() {
        counts.add(entries);
    }
    counts
        .over(limits)
        .map_or(Ok(()), |over| Err(refuse("pipeline layout", label, over)))
}

/// Panics with the message when checks are on and the result is a refusal.
pub(crate) fn enforce(result: impl FnOnce() -> Result<(), String>) {
    if on() {
        if let Err(message) = result() {
            panic!("{message}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroU32;

    fn storage(binding: u32, visibility: ShaderStages) -> BindGroupLayoutEntry {
        BindGroupLayoutEntry {
            binding,
            visibility,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }

    fn limits(storage: u32) -> Limits {
        Limits {
            max_storage_buffers_per_shader_stage: storage,
            ..Limits::default()
        }
    }

    #[test]
    fn a_pipeline_one_storage_buffer_past_the_device_is_refused_by_name_with_both_numbers() {
        // The path tracer's case: nine in group 0, one more in group 2, a device with nine.
        let base: Vec<_> = (0..9).map(|b| storage(b, ShaderStages::COMPUTE)).collect();
        let layered = [storage(0, ShaderStages::COMPUTE)];
        let groups = [Some(&base[..]), None, Some(&layered[..])];
        let err = pipeline(
            Some("pt_layered_sheen_pipeline_layout"),
            groups.into_iter(),
            &limits(9),
        )
        .unwrap_err();
        assert!(err.contains("`pt_layered_sheen_pipeline_layout`"), "{err}");
        assert!(
            err.contains("binds 10 storage buffers in the compute stage"),
            "{err}"
        );
        assert!(err.contains("opened with 9"), "{err}");
        assert!(pipeline(None, groups.into_iter(), &limits(10)).is_ok());
    }

    #[test]
    fn stages_are_counted_apart_and_arrays_against_the_array_limits() {
        let entries = [
            storage(0, ShaderStages::VERTEX),
            storage(1, ShaderStages::FRAGMENT),
            BindGroupLayoutEntry {
                count: NonZeroU32::new(500),
                ..storage(2, ShaderStages::FRAGMENT)
            },
        ];
        let mut l = limits(1);
        l.max_binding_array_elements_per_shader_stage = 500;
        assert!(group(None, &entries, &l).is_ok());
        l.max_binding_array_elements_per_shader_stage = 499;
        let err = group(Some("arrays"), &entries, &l).unwrap_err();
        assert!(
            err.contains("500 binding array elements in the fragment stage"),
            "{err}"
        );
    }

    #[test]
    fn too_many_groups_and_a_binding_number_past_the_limit_are_refused() {
        let l = Limits {
            max_bind_groups: 2,
            max_bindings_per_bind_group: 4,
            ..Limits::default()
        };
        let err = pipeline(Some("p"), [None, None, None].into_iter(), &l).unwrap_err();
        assert!(
            err.contains("binds 3 bind groups") && err.contains("opened with 2"),
            "{err}"
        );
        let err = group(Some("g"), &[storage(4, ShaderStages::COMPUTE)], &l).unwrap_err();
        assert!(err.contains("opened with 4"), "{err}");
    }
}
