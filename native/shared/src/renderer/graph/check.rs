//! Feature `graph-check`, tests only: does a frame do what its steps declare?
//!
//! The recording code marks where each step begins (`graph_step!`). After the
//! frame, what wgpu's usage tracking saw between two marks is compared with the
//! step's declaration, both ways: a use nobody declared, and a declaration
//! nothing used. A backend without tracking takes its barriers from the
//! declarations, so a difference here is a missing or wrong barrier there.
//!
//! Not compared: shader stages, which wgpu does not track.
//! Not reported: a resource no step names that is only ever read. It needs no
//! barrier as long as it rests in a readable state.

use super::{BufferUsage, CompiledGraph, ResourceId, TextureUsage, Usage};
use crate::gpu::graph_check::{buffer_uses as B, texture_uses as T, Event, Seen};
use std::collections::{BTreeSet, HashMap};

pub const STEP: &str = "bloom-step:";
pub const LEAVE: &str = "bloom-leave:";
pub const NODE: &str = "bloom-node:";

/// wgpu's bits for a declared usage.
fn expected(usage: Usage) -> u32 {
    let mut bits = 0;
    match usage {
        Usage::Texture(usage) => {
            let both = TextureUsage::STORAGE_READ.union(TextureUsage::STORAGE_WRITE);
            for (ours, theirs) in [
                (TextureUsage::COPY_SRC, T::COPY_SRC),
                (TextureUsage::COPY_DST, T::COPY_DST),
                (TextureUsage::SAMPLED, T::RESOURCE),
                (TextureUsage::COLOR_ATTACHMENT, T::COLOR_TARGET),
                (TextureUsage::DEPTH_ATTACHMENT_READ, T::DEPTH_STENCIL_READ),
                (TextureUsage::DEPTH_ATTACHMENT_WRITE, T::DEPTH_STENCIL_WRITE),
            ] {
                if usage.contains(ours) {
                    bits |= theirs;
                }
            }
            if usage.contains(both) {
                bits |= T::STORAGE_READ_WRITE;
            } else if usage.contains(TextureUsage::STORAGE_READ) {
                bits |= T::STORAGE_READ_ONLY;
            } else if usage.contains(TextureUsage::STORAGE_WRITE) {
                bits |= T::STORAGE_WRITE_ONLY;
            }
        }
        Usage::Buffer(usage) => {
            for (ours, theirs) in [
                (BufferUsage::COPY_SRC, B::COPY_SRC),
                (BufferUsage::COPY_DST, B::COPY_DST),
                (BufferUsage::UNIFORM, B::UNIFORM),
                (BufferUsage::VERTEX, B::VERTEX),
                (BufferUsage::INDEX, B::INDEX),
                (BufferUsage::INDIRECT, B::INDIRECT),
            ] {
                if usage.contains(ours) {
                    bits |= theirs;
                }
            }
            if usage.contains(BufferUsage::STORAGE_WRITE) {
                bits |= B::STORAGE_READ_WRITE;
            } else if usage.contains(BufferUsage::STORAGE_READ) {
                bits |= B::STORAGE_READ_ONLY;
            }
        }
    }
    bits
}

fn writes(seen: &Seen) -> bool {
    seen.uses & if seen.texture { T::WRITES } else { B::WRITES } != 0
}

/// What one frame's check found.
#[derive(Default, Debug)]
pub struct Report {
    /// One line per difference, without duplicates.
    pub differences: BTreeSet<String>,
    /// Names of the steps the frame entered.
    pub entered: BTreeSet<&'static str>,
}

/// `bound`: the texture or buffer behind each resource this frame, by
/// `gpu::graph_check::texture_id` / `buffer_id`. A resource may be missing from
/// it when the renderer has not created it.
pub fn compare(plan: &CompiledGraph, bound: &[(ResourceId, usize)], events: &[Event]) -> Report {
    let resource_of: HashMap<usize, ResourceId> = bound.iter().map(|(r, id)| (*id, *r)).collect();
    let name = |resource: ResourceId| plan.resources[resource.0 as usize].name.as_str();
    let mut report = Report::default();
    let mut seen_by_step: Vec<Vec<&Seen>> = vec![Vec::new(); plan.steps.len()];
    let mut open: Vec<bool> = vec![false; plan.steps.len()];
    let mut current: Option<usize> = None;
    for event in events {
        match event {
            Event::Marker(text) => {
                if let Some(step) = text.strip_prefix(STEP) {
                    current = plan.steps.iter().position(|s| s.name == step);
                    match current {
                        None => {
                            report
                                .differences
                                .insert(format!("step '{step}' is recorded but not in the plan"));
                        }
                        Some(index) => {
                            report.entered.insert(plan.steps[index].name);
                            open[index] = plan.steps[index].returning;
                        }
                    }
                } else if let Some(step) = text.strip_prefix(LEAVE) {
                    match plan.steps.iter().position(|s| s.name == step) {
                        Some(index) if open[index] => open[index] = false,
                        _ => {
                            report
                                .differences
                                .insert(format!("step '{step}' is left without being entered"));
                        }
                    }
                    current = None;
                } else if text.starts_with(NODE) {
                    current = None;
                }
            }
            Event::RenderPass(uses) | Event::Dispatch(uses) | Event::Transfer(uses) => {
                if let Some(step) = current {
                    seen_by_step[step].extend(uses.iter());
                }
            }
        }
    }
    for (step, open) in plan.steps.iter().zip(&open) {
        if *open {
            let line = format!("returning step '{}' is entered but never left", step.name);
            report.differences.insert(line);
        }
    }

    for (step, seen) in plan.steps.iter().zip(&seen_by_step) {
        if !report.entered.contains(step.name) {
            continue;
        }
        let shape =
            |resource: ResourceId| super::steps::shape(&plan.resources[resource.0 as usize].desc);
        let covers = |access: &super::StepAccess, mip: u32, layers: &std::ops::Range<u32>| {
            let (mips, all_layers) = shape(access.resource);
            let last_mip = access
                .mips
                .first
                .saturating_add(access.mips.count)
                .min(mips);
            let (first, count) = match access.layers {
                super::Layers::All => (0, all_layers),
                super::Layers::Range { first, count } => (first, count),
            };
            (access.mips.first..last_mip).contains(&mip)
                && first <= layers.start
                && layers.end <= first + count
        };
        for seen in seen {
            let Some(resource) = resource_of.get(&seen.id).copied() else {
                if writes(seen) {
                    report.differences.insert(format!(
                        "step '{}' writes '{}' ({:#x}), which no resource of the plan is",
                        step.name, seen.label, seen.uses
                    ));
                }
                continue;
            };
            let declared = step.accesses.iter().find(|access| {
                access.resource == resource && covers(access, seen.mip, &seen.layers)
            });
            match declared {
                None => {
                    report.differences.insert(format!(
                        "step '{}' uses '{}' mip {} layers {:?} ({:#x}) without declaring it",
                        step.name,
                        name(resource),
                        seen.mip,
                        seen.layers,
                        seen.uses
                    ));
                }
                Some(access) => {
                    let want = expected(access.state.usage);
                    if want != seen.uses || access.state.write != writes(seen) {
                        report.differences.insert(format!(
                            "step '{}' declares '{}' as {} ({:#x}, write {}), wgpu saw {:#x}",
                            step.name,
                            name(resource),
                            access.state.usage.name(),
                            want,
                            access.state.write,
                            seen.uses
                        ));
                    }
                }
            }
        }
        for access in &step.accesses {
            let bound = bound
                .iter()
                .any(|(resource, _)| *resource == access.resource);
            let used = seen.iter().any(|seen| {
                resource_of.get(&seen.id) == Some(&access.resource)
                    && covers(access, seen.mip, &seen.layers)
            });
            if !used {
                let why = if bound {
                    "nothing used it"
                } else {
                    "no texture or buffer was given for it"
                };
                report.differences.insert(format!(
                    "step '{}' declares '{}' as {}, but {why}",
                    step.name,
                    name(access.resource),
                    access.state.usage.name()
                ));
            }
        }
    }
    report
}
