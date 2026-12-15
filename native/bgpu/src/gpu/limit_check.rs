//! Bind group layouts and pipeline layouts checked against the limits the device was opened with,
//! by Bloom's own backends (issue 402).
//!
//! wgpu refuses a layout that binds more of a kind in a shader stage than the device allows, and
//! that has caught engine bugs: a renderer asks the device for one set of limits and then builds a
//! pipeline beyond them. Metal, Vulkan and D3D12 often accept such a layout anyway (their own
//! limits are higher than what was asked for), so the bug ships and shows on the first device
//! whose limits are the asked-for ones. The browser's WebGPU validates layouts itself.
//!
//! A bind group's buffer ranges are checked too: inside their buffer, past the layout's minimum
//! size, under the device's largest binding of their kind, at an offset its alignment allows.
//!
//! On in debug builds, and in release with `BLOOM_GPU_CHECK=1` (CI's test runs set it);
//! `BLOOM_GPU_CHECK=0` turns it off in debug. A layout beyond a limit panics, naming the
//! layout, the limit and both numbers, as wgpu's validation does. Counted as wgpu counts: per
//! shader stage, an array's elements against the binding-array limits instead of the kind's.

use super::{
    BindGroupEntry, BindGroupLayoutEntry, BindingResource, BindingType, BufferBindingType, Limits,
    ShaderStages,
};

/// Whether layouts are checked in this process.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // `Diagnostics::checks`, process-wide; unsaid, the variable, then the build.
    let legacy = || match std::env::var("BLOOM_GPU_CHECK").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => cfg!(debug_assertions),
    };
    super::vocab::CHECKS
        .get()
        .unwrap_or_else(|| *ON.get_or_init(legacy))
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
         (BLOOM_GPU_CHECK, gpu/limit_check.rs)",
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

/// A buffer range of a bind group: (binding, offset, the range's size or none for the rest, the
/// buffer's size).
type Range = (u32, u64, Option<u64>, u64);

/// A bind group's buffer ranges against their layout and the device's limits.
pub(crate) fn bind_group(
    label: Option<&str>,
    layout: &[BindGroupLayoutEntry],
    entries: &[BindGroupEntry<'_>],
    limits: &Limits,
) -> Result<(), String> {
    let ranges = entries.iter().filter_map(|entry| match &entry.resource {
        BindingResource::Buffer(b) => Some((
            entry.binding,
            b.offset,
            b.size.map(|s| s.get()),
            b.buffer.size(),
        )),
        _ => None,
    });
    buffer_ranges(label, layout, ranges, limits)
}

fn buffer_ranges(
    label: Option<&str>,
    layout: &[BindGroupLayoutEntry],
    ranges: impl Iterator<Item = Range>,
    limits: &Limits,
) -> Result<(), String> {
    let name = label.unwrap_or("(unlabeled)");
    for (binding, offset, size, buffer) in ranges {
        let Some(BindingType::Buffer {
            ty,
            min_binding_size,
            ..
        }) = layout.iter().find(|e| e.binding == binding).map(|e| e.ty)
        else {
            continue;
        };
        let (kind, largest, align) = match ty {
            BufferBindingType::Uniform => (
                "uniform",
                limits.max_uniform_buffer_binding_size,
                limits.min_uniform_buffer_offset_alignment,
            ),
            BufferBindingType::Storage { .. } => (
                "storage",
                limits.max_storage_buffer_binding_size,
                limits.min_storage_buffer_offset_alignment,
            ),
        };
        let at = format!("gpu: bind group `{name}` binding {binding}");
        if offset > buffer || size.is_some_and(|size| offset + size > buffer) {
            return Err(format!(
                "{at} binds bytes {offset}..{} of a buffer of {buffer}",
                size.map_or(buffer, |size| offset + size)
            ));
        }
        let size = size.unwrap_or(buffer - offset);
        if size > largest {
            return Err(format!(
                "{at} binds {size} bytes of a {kind} buffer; the device was opened with {largest} \
                 (BLOOM_GPU_CHECK, gpu/limit_check.rs)"
            ));
        }
        if align > 0 && offset % align as u64 != 0 {
            return Err(format!(
                "{at} binds a {kind} buffer at offset {offset}; the device's alignment is {align}"
            ));
        }
        if let Some(least) = min_binding_size.filter(|least| size < least.get()) {
            return Err(format!(
                "{at} binds {size} bytes; its layout asks for at least {least}"
            ));
        }
    }
    Ok(())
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

    #[test]
    fn a_buffer_range_past_the_largest_binding_of_its_kind_is_refused_with_both_numbers() {
        // EN-070: 256 MiB of joint matrices bound as storage on a device with the default 128 MiB.
        let layout = [storage(0, ShaderStages::VERTEX)];
        let l = Limits::default();
        let big = 256 << 20;
        let err = buffer_ranges(
            Some("joint_bg"),
            &layout,
            [(0, 0, None, big)].into_iter(),
            &l,
        )
        .unwrap_err();
        assert!(
            err.contains("`joint_bg` binding 0 binds 268435456 bytes"),
            "{err}"
        );
        assert!(err.contains(&format!(
            "opened with {}",
            l.max_storage_buffer_binding_size
        )));
        let fits = [(0, 0, Some(1024), big)];
        assert!(buffer_ranges(None, &layout, fits.into_iter(), &l).is_ok());
    }

    #[test]
    fn a_range_outside_its_buffer_misaligned_or_under_the_layout_minimum_is_refused() {
        let mut entry = storage(0, ShaderStages::COMPUTE);
        entry.ty = BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: std::num::NonZeroU64::new(64),
        };
        let l = Limits::default();
        let check = |range: Range| buffer_ranges(None, &[entry], [range].into_iter(), &l);
        assert!(check((0, 0, Some(64), 256)).is_ok());
        assert!(check((0, 256, Some(64), 256))
            .unwrap_err()
            .contains("bytes 256..320"));
        assert!(check((0, 4, Some(64), 256))
            .unwrap_err()
            .contains("alignment"));
        assert!(check((0, 0, Some(32), 256))
            .unwrap_err()
            .contains("at least 64"));
    }
}
