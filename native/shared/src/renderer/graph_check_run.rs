//! Feature `graph-check`, tests only: runs `graph::check` on every frame.
//! Feature `vulkan-hybrid`, tests only: runs `graph::check_native` on every frame instead, for
//! the passes the Vulkan backend recorded.
//!
//! `BLOOM_GRAPH_CHECK_REPORT=<file>`: write the differences and the steps that
//! were entered to the file and go on; without it a difference is a panic.

use super::graph::{self, ResourceId};
use super::Renderer;
#[cfg(feature = "graph-check")]
use crate::gpu::graph_check::texture_id;
#[cfg(feature = "vulkan-hybrid")]
use crate::gpu::native_check::texture_id;
use std::collections::BTreeSet;
use std::sync::Mutex;

static DIFFERENCES: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());
static ENTERED: Mutex<BTreeSet<&'static str>> = Mutex::new(BTreeSet::new());
static DECLARED: Mutex<BTreeSet<&'static str>> = Mutex::new(BTreeSet::new());

impl Renderer {
    /// The texture behind each resource the steps name, this frame.
    fn graph_check_bound(&self, plan: &graph::CompiledGraph) -> Vec<(ResourceId, usize)> {
        let mut bound = Vec::new();
        let mut bind = |name: &str, view: &crate::gpu::TextureView| {
            if let Some(resource) = plan.resource(name) {
                bound.push((resource.id, texture_id(view.texture())));
            }
        };
        bind("hdr-scene", &self.hdr_rt_view);
        bind("scene-depth", &self.depth_view);
        bind("albedo", &self.albedo_rt_view);
        bind("composed-hdr", &self.composed_rt_view);
        bind("aerial-perspective", &self.aerial_perspective_view);
        for (i, view) in self.bloom_mip_views.iter().enumerate() {
            bind(&format!("bloom-mip-{i}"), view);
        }
        for (i, view) in self.hiz_views.iter().enumerate() {
            bind(&format!("hiz-mip-{i}"), view);
        }
        if let Some([lit, history, integrated]) = self.graph_check_fog() {
            bind("vfog-scatter-lit", lit);
            bind("vfog-scatter-history", history);
            bind("vfog-integrated", integrated);
        }
        bind("shadow-cascade-array", &self.shadow_map.depth_array_view);
        bind("ssr-resolved", self.graph_check_ssr_resolved());
        bind("ssgi-resolved", &self.ssgi_rt_views[self.probe_history_idx]);
        bound
    }

    /// After the frame's commands are finished: compare, then report or panic.
    pub(super) fn graph_check_frame(&mut self) {
        #[cfg(feature = "graph-check")]
        let events = crate::gpu::graph_check::take();
        #[cfg(feature = "vulkan-hybrid")]
        let passes = crate::gpu::native_check::take();
        let Some(plan) = self.last_frame_plan.clone() else {
            return;
        };
        #[cfg(feature = "graph-check")]
        let report = graph::check::compare(&plan, &self.graph_check_bound(&plan), &events);
        #[cfg(feature = "vulkan-hybrid")]
        let report = {
            if passes.is_empty() {
                return;
            }
            graph::check_native::compare(&plan, &self.graph_check_bound(&plan), &passes)
        };
        let mut entered = ENTERED.lock().unwrap();
        let mut declared = DECLARED.lock().unwrap();
        let mut all = DIFFERENCES.lock().unwrap();
        let before = (entered.len(), declared.len(), all.len());
        entered.extend(report.entered.iter().copied());
        declared.extend(plan.steps.iter().map(|step| step.name));
        match std::env::var("BLOOM_GRAPH_CHECK_REPORT") {
            Ok(file) => {
                all.extend(report.differences);
                if (entered.len(), declared.len(), all.len()) != before {
                    let never: Vec<_> = declared.difference(&entered).copied().collect();
                    let ran: Vec<_> = entered.iter().copied().collect();
                    let lines: Vec<_> = all.iter().map(String::as_str).collect();
                    let text = format!(
                        "differences: {}\n{}\n\nsteps entered: {}\n{}\n\nsteps never entered: {}\n{}\n",
                        lines.len(),
                        lines.join("\n"),
                        ran.len(),
                        ran.join(", "),
                        never.len(),
                        never.join(", ")
                    );
                    let _ = std::fs::write(file, text);
                }
            }
            Err(_) if report.differences.is_empty() => {}
            Err(_) => {
                let lines: Vec<_> = report.differences.into_iter().collect();
                drop((entered, declared, all));
                panic!(
                    "the frame does not do what its graph steps declare:\n{}",
                    lines.join("\n")
                );
            }
        }
    }
}

/// The steps entered and declared in this process, for a test to print.
pub fn coverage() -> (Vec<&'static str>, Vec<&'static str>) {
    let entered = ENTERED.lock().unwrap();
    let declared = DECLARED.lock().unwrap();
    (
        entered.iter().copied().collect(),
        declared.difference(&entered).copied().collect(),
    )
}
