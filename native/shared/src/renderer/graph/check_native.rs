//! Feature `vulkan-hybrid`, tests only: do the native passes of a frame put images in the layouts
//! their steps declare?
//!
//! The hybrid takes a native pass's barriers from what the pass binds and draws into
//! (`gpu/vulkan/hybrid.rs`). A backend that owns the frame has no such knowledge at the time it
//! must write a barrier: it takes them from the steps' declarations (`steps.rs`). So for every
//! native pass the two are compared here, both ways: a layout the pass needed that its step does
//! not declare, and a declared access the pass did not need.
//!
//! `check.rs` asks the same of wgpu's passes, with wgpu's usage tracking as the witness. This
//! one has the Vulkan backend's own recording as the witness, and compares layouts, which is
//! what a barrier is made of.
//!
//! Not compared: shader stages and buffers (the hybrid's passes take no buffer barriers; wgpu
//! leaves buffers usable as they are bound).

use super::{CompiledGraph, CompiledStep, ResourceDesc, ResourceId, TextureUsage, Usage};
use crate::gpu::native_check::Recorded;
use ash::vk::ImageLayout;
use std::collections::{BTreeSet, HashMap};

/// The layout a declared texture usage means on Vulkan, as the hybrid chooses them
/// (`halves.rs`, `BindGroup::made`, and the targets in `hybrid.rs`).
pub fn layout(usage: Usage, depth_format: bool) -> Option<ImageLayout> {
    let Usage::Texture(usage) = usage else {
        return None;
    };
    let is = |one: TextureUsage| usage == one;
    let storage = TextureUsage::STORAGE_READ.union(TextureUsage::STORAGE_WRITE);
    Some(if is(TextureUsage::COLOR_ATTACHMENT) {
        ImageLayout::COLOR_ATTACHMENT_OPTIMAL
    } else if is(TextureUsage::DEPTH_ATTACHMENT_WRITE) {
        ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
    } else if is(TextureUsage::DEPTH_ATTACHMENT_READ) {
        ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
    } else if is(TextureUsage::SAMPLED) && depth_format {
        ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
    } else if is(TextureUsage::SAMPLED) {
        ImageLayout::SHADER_READ_ONLY_OPTIMAL
    } else if is(TextureUsage::COPY_SRC) {
        ImageLayout::TRANSFER_SRC_OPTIMAL
    } else if is(TextureUsage::COPY_DST) {
        ImageLayout::TRANSFER_DST_OPTIMAL
    } else if !usage.is_empty() && storage.contains(usage) {
        ImageLayout::GENERAL
    } else {
        // several usages at once: no single layout is declared
        return None;
    })
}

/// What one frame's check found.
#[derive(Default, Debug)]
pub struct Report {
    /// One line per difference, without duplicates.
    pub differences: BTreeSet<String>,
    /// Names of the steps a native pass was recorded in.
    pub entered: BTreeSet<&'static str>,
}

/// `bound`: the image behind each resource this frame, by `hybrid::declared::texture_id`.
pub fn compare(plan: &CompiledGraph, bound: &[(ResourceId, usize)], passes: &[Recorded]) -> Report {
    let resource = |id: ResourceId| {
        let resource = &plan.resources[id.0 as usize];
        (resource.name.as_str(), &resource.desc)
    };
    compare_steps(&plan.steps, &resource, bound, passes)
}

/// `compare`, on the steps and a way to look a resource's name and description up.
pub(crate) fn compare_steps<'a>(
    steps: &[CompiledStep],
    resource: &dyn Fn(ResourceId) -> (&'a str, &'a ResourceDesc),
    bound: &[(ResourceId, usize)],
    passes: &[Recorded],
) -> Report {
    let resource_of: HashMap<usize, ResourceId> = bound.iter().map(|(r, id)| (*id, *r)).collect();
    let mut report = Report::default();
    for pass in passes {
        let Some(name) = pass.step.as_deref() else {
            report
                .differences
                .insert(format!("native pass '{}' is in no step", pass.label));
            continue;
        };
        let Some(step) = steps.iter().find(|step| step.name == name) else {
            report.differences.insert(format!(
                "native pass '{}' is in step '{name}', which is not in the plan",
                pass.label
            ));
            continue;
        };
        report.entered.insert(step.name);
        let covers = |access: &super::StepAccess,
                      mips: &std::ops::Range<u32>,
                      layers: &std::ops::Range<u32>| {
            let (all_mips, all_layers) = super::steps::shape(resource(access.resource).1);
            let last_mip = access
                .mips
                .first
                .saturating_add(access.mips.count)
                .min(all_mips);
            let (first, count) = match access.layers {
                super::Layers::All => (0, all_layers),
                super::Layers::Range { first, count } => (first, count),
            };
            access.mips.first <= mips.start
                && mips.end <= last_mip
                && first <= layers.start
                && layers.end <= first + count
        };
        for used in &pass.uses {
            let Some(id) = resource_of.get(&used.image).copied() else {
                report.differences.insert(format!(
                    "step '{name}': the native pass needs an image in {:?} that no resource of the plan is",
                    used.layout
                ));
                continue;
            };
            let declared = step
                .accesses
                .iter()
                .find(|access| access.resource == id && covers(access, &used.mips, &used.layers));
            let Some(access) = declared else {
                report.differences.insert(format!(
                    "step '{name}': the native pass needs '{}' mips {:?} layers {:?} in {:?}, which the step does not declare",
                    resource(id).0, used.mips, used.layers, used.layout
                ));
                continue;
            };
            let depth = match resource(id).1 {
                ResourceDesc::Texture(desc) => desc.format.is_depth_stencil_format(),
                ResourceDesc::Buffer(_) => false,
            };
            let want = layout(access.state.usage, depth);
            if want != Some(used.layout) {
                report.differences.insert(format!(
                    "step '{name}' declares '{}' as {} ({want:?}); the native pass needs it in {:?}",
                    resource(id).0,
                    access.state.usage.name(),
                    used.layout
                ));
            }
        }
        for access in &step.accesses {
            if !matches!(access.state.usage, Usage::Texture(_)) {
                continue;
            }
            let used = pass.uses.iter().any(|used| {
                resource_of.get(&used.image) == Some(&access.resource)
                    && covers(access, &used.mips, &used.layers)
            });
            if !used {
                let why = match bound.iter().any(|(id, _)| *id == access.resource) {
                    true => "the native pass does not use it",
                    false => "no texture was given for it",
                };
                report.differences.insert(format!(
                    "step '{name}' declares '{}' as {}, but {why}",
                    resource(access.resource).0,
                    access.state.usage.name()
                ));
            }
        }
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu;
    use crate::gpu::native_check::Used;
    use crate::renderer::graph::{
        steps::plan_steps, AliasClass, Extent, GraphBuilder, Ownership, ResourceOrigin, Stages,
        StepKind, TextureDesc,
    };

    const SAMPLED: Usage = Usage::Texture(TextureUsage::SAMPLED);
    const COLOR: Usage = Usage::Texture(TextureUsage::COLOR_ATTACHMENT);

    fn texture(graph: &mut GraphBuilder, name: &str) -> ResourceId {
        let extent = Extent::Fixed {
            width: 64,
            height: 64,
            layers: 1,
        };
        let mut desc = TextureDesc::color(
            gpu::TextureFormat::Rgba16Float,
            extent,
            TextureUsage(u32::MAX),
        );
        desc.alias_class = AliasClass::Never;
        let origin = ResourceOrigin::Persistent {
            initial_usage: SAMPLED,
            final_usage: SAMPLED,
            ownership: Ownership::Graph,
        };
        graph.import_texture(name, desc, origin).resource()
    }

    fn used(image: usize, layout: ImageLayout) -> Used {
        Used {
            image,
            mips: 0..1,
            layers: 0..1,
            layout,
        }
    }

    /// One step: reads `from` (image 1), draws into `to` (image 2).
    fn differences(passes: &[Recorded]) -> Vec<String> {
        let mut graph = GraphBuilder::new("test");
        let pass = graph.add_pass("blur");
        let (from, to) = (texture(&mut graph, "from"), texture(&mut graph, "to"));
        let step = graph.add_step(pass, "blur_step", StepKind::Render);
        graph.step_reads(step, from, SAMPLED, Stages::FRAGMENT);
        graph.step_writes(step, to, COLOR, Stages::NONE);
        let steps = plan_steps(&graph, &[0]).unwrap();
        let resource = |id: ResourceId| {
            let resource = &graph.resources[id.0 as usize];
            (resource.name.as_str(), &resource.desc)
        };
        let report = compare_steps(&steps, &resource, &[(from, 1), (to, 2)], passes);
        report.differences.into_iter().collect()
    }

    fn pass(step: Option<&str>, uses: Vec<Used>) -> Recorded {
        Recorded {
            label: "blur_pass".into(),
            step: step.map(str::to_owned),
            uses,
        }
    }

    #[test]
    fn a_pass_that_needs_what_its_step_declares_agrees() {
        let uses = vec![
            used(1, ImageLayout::SHADER_READ_ONLY_OPTIMAL),
            used(2, ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
        ];
        assert_eq!(
            differences(&[pass(Some("blur_step"), uses)]),
            Vec::<String>::new()
        );
    }

    #[test]
    fn a_native_pass_in_no_step_is_a_difference() {
        let found = differences(&[pass(
            None,
            vec![used(2, ImageLayout::COLOR_ATTACHMENT_OPTIMAL)],
        )]);
        assert_eq!(found, ["native pass 'blur_pass' is in no step"]);
        let found = differences(&[pass(Some("other"), Vec::new())]);
        assert!(found[0].contains("which is not in the plan"), "{found:?}");
    }

    #[test]
    fn every_kind_of_disagreement_is_found() {
        // the wrong layout for a declared access
        let uses = vec![
            used(1, ImageLayout::GENERAL),
            used(2, ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
        ];
        let found = differences(&[pass(Some("blur_step"), uses)]);
        assert!(
            found.len() == 1 && found[0].contains("declares 'from' as"),
            "{found:?}"
        );
        // an image of the plan the step does not declare for that part, and one of no resource
        let mut other_mip = used(1, ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        other_mip.mips = 3..4;
        let uses = vec![
            other_mip,
            used(1, ImageLayout::SHADER_READ_ONLY_OPTIMAL),
            used(2, ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
            used(9, ImageLayout::SHADER_READ_ONLY_OPTIMAL),
        ];
        let found = differences(&[pass(Some("blur_step"), uses)]);
        assert!(
            found
                .iter()
                .any(|line| line.contains("which the step does not declare")),
            "{found:?}"
        );
        assert!(
            found
                .iter()
                .any(|line| line.contains("no resource of the plan")),
            "{found:?}"
        );
        // a declared access the pass does not need
        let found = differences(&[pass(
            Some("blur_step"),
            vec![used(2, ImageLayout::COLOR_ATTACHMENT_OPTIMAL)],
        )]);
        assert!(
            found.len() == 1 && found[0].contains("does not use it"),
            "{found:?}"
        );
    }
}
