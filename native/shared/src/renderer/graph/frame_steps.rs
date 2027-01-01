//! What each node of the frame records, step by step (`steps.rs`).
//!
//! The resources here are the textures and buffers that exist, one each. The
//! node-level plan in `frame_plan.rs` still names some of them together
//! ("bloom-chain" is four textures, "hiz-pyramid" five); it keeps ordering the
//! nodes until every node is described here.
//!
//! A step's name is the text the recording code marks it with (`graph_step!`).
//! Nodes not listed are not described yet.

// A default build plans no steps (`compiler.rs`), so most of this is unused there.
#![cfg_attr(not(any(test, bloom_vulkan)), allow(dead_code, unused_imports))]

use super::{
    AliasClass, Extent, FramePlanKey, GraphBuilder, Ownership, ResourceId, ResourceOrigin, Stages,
    StepKind, TextureDesc, TextureUsage, Usage, FRAME_FEATURE_SSGI,
};
use crate::gpu;

pub const BLOOM_MIPS: usize = 4;
pub const HIZ_MIPS: usize = 5;
pub const BLOOM_DOWN: [&str; BLOOM_MIPS] = [
    "bloom_down_0",
    "bloom_down_1",
    "bloom_down_2",
    "bloom_down_3",
];
pub const BLOOM_UP: [&str; BLOOM_MIPS - 1] = ["bloom_up_0", "bloom_up_1", "bloom_up_2"];
/// The Hi-Z steps are named as the profiler names them.
pub const HIZ_STEPS: [&str; HIZ_MIPS] = [
    "hiz_linearize_pass",
    "hiz_downsample_pass_1",
    "hiz_downsample_pass_2",
    "hiz_downsample_pass_3",
    "hiz_downsample_pass_4",
];

const SAMPLED: Usage = Usage::Texture(TextureUsage::SAMPLED);
const COLOR: Usage = Usage::Texture(TextureUsage::COLOR_ATTACHMENT);
const STORAGE_WRITE: Usage = Usage::Texture(TextureUsage::STORAGE_WRITE);

/// A texture the renderer keeps, sampled between the steps that write it.
fn kept(
    graph: &mut GraphBuilder,
    name: String,
    format: gpu::TextureFormat,
    layers: u32,
) -> ResourceId {
    let mut desc = TextureDesc::color(
        format,
        // the plan allocates nothing for it: only the layer count is read
        Extent::Fixed {
            width: 1,
            height: 1,
            layers,
        },
        TextureUsage::SAMPLED
            .union(TextureUsage::COLOR_ATTACHMENT)
            .union(TextureUsage::STORAGE_WRITE)
            .union(TextureUsage::STORAGE_READ)
            .union(TextureUsage::COPY_SRC)
            .union(TextureUsage::COPY_DST),
    );
    desc.alias_class = AliasClass::Never;
    let origin = ResourceOrigin::Persistent {
        initial_usage: SAMPLED,
        final_usage: SAMPLED,
        ownership: Ownership::Graph,
    };
    graph.import_texture(name, desc, origin).resource()
}

pub(super) fn declare(graph: &mut GraphBuilder, key: FramePlanKey) {
    let resource = |graph: &GraphBuilder, name: &str| {
        let found = graph
            .resources
            .iter()
            .find(|resource| resource.name == name);
        found.unwrap_or_else(|| panic!("no resource '{name}'")).id
    };
    let hdr = resource(graph, "hdr-scene");
    let depth = resource(graph, "scene-depth");
    let albedo = resource(graph, "albedo");
    let composed = resource(graph, "composed-hdr");
    let half = gpu::TextureFormat::Rgba16Float;
    let bloom: Vec<_> = (0..BLOOM_MIPS)
        .map(|i| kept(graph, format!("bloom-mip-{i}"), half, 1))
        .collect();
    let hiz: Vec<_> = (0..HIZ_MIPS)
        .map(|i| {
            kept(
                graph,
                format!("hiz-mip-{i}"),
                gpu::TextureFormat::R32Float,
                1,
            )
        })
        .collect();
    // What compose reads of other nodes' results. Which texture each is this
    // frame (a history side, or a target nobody wrote while its effect is off)
    // is the renderer's to say.
    let ssr = kept(graph, "ssr-resolved".into(), half, 1);
    let ssgi = kept(graph, "ssgi-resolved".into(), half, 1);
    let aerial = kept(graph, "aerial-perspective".into(), half, 1);

    if let Some(pass) = graph.pass_id("hiz_build") {
        let chain = key.feature_mask & FRAME_FEATURE_SSGI != 0;
        let step = graph.add_step(pass, HIZ_STEPS[0], StepKind::Compute);
        graph.step_reads(step, depth, SAMPLED, Stages::COMPUTE);
        graph.step_writes(step, hiz[0], STORAGE_WRITE, Stages::COMPUTE);
        for i in 1..if chain { HIZ_MIPS } else { 1 } {
            let step = graph.add_step(pass, HIZ_STEPS[i], StepKind::Compute);
            graph.step_reads(step, hiz[i - 1], SAMPLED, Stages::COMPUTE);
            graph.step_writes(step, hiz[i], STORAGE_WRITE, Stages::COMPUTE);
        }
    }

    if let Some(pass) = graph.pass_id("bloom") {
        for i in 0..BLOOM_MIPS {
            let step = graph.add_step(pass, BLOOM_DOWN[i], StepKind::Render);
            let from = if i == 0 { hdr } else { bloom[i - 1] };
            graph.step_reads(step, from, SAMPLED, Stages::FRAGMENT);
            graph.step_writes(step, bloom[i], COLOR, Stages::NONE);
        }
        for i in (0..BLOOM_MIPS - 1).rev() {
            let step = graph.add_step(pass, BLOOM_UP[i], StepKind::Render);
            graph.step_reads(step, bloom[i + 1], SAMPLED, Stages::FRAGMENT);
            graph.step_writes(step, bloom[i], COLOR, Stages::NONE);
        }
    }

    if let Some(pass) = graph.pass_id("compose") {
        let step = graph.add_step(pass, "scene_compose_pass", StepKind::Render);
        for read in [hdr, ssr, ssgi, bloom[0], albedo, depth, aerial] {
            graph.step_reads(step, read, SAMPLED, Stages::FRAGMENT);
        }
        if graph.pass_id("contact_occlusion").is_some() {
            let contact = resource(graph, "contact-visibility");
            graph.step_reads(step, contact, SAMPLED, Stages::FRAGMENT);
        }
        graph.step_writes(step, composed, COLOR, Stages::NONE);

        // The lit fog (volumetric_fog.rs), recorded by the same node when it is switched on:
        // steps that may not run, so each is left again. The two scatter volumes swap every
        // frame; the renderer says which is which.
        let volume = |graph: &mut GraphBuilder, name: &str| kept(graph, name.into(), half, 1);
        let lit = volume(graph, "vfog-scatter-lit");
        let history = volume(graph, "vfog-scatter-history");
        let integrated = volume(graph, "vfog-integrated");
        let cascades = kept(
            graph,
            "shadow-cascade-array".into(),
            gpu::TextureFormat::R32Float,
            4,
        );
        let step = graph.add_returning_step(pass, "vfog_scatter", StepKind::Compute);
        graph.step_reads(step, cascades, SAMPLED, Stages::COMPUTE);
        graph.step_reads(step, history, SAMPLED, Stages::COMPUTE);
        graph.step_writes(step, lit, STORAGE_WRITE, Stages::COMPUTE);
        let step = graph.add_returning_step(pass, "vfog_integrate", StepKind::Compute);
        graph.step_reads(step, lit, SAMPLED, Stages::COMPUTE);
        graph.step_writes(step, integrated, STORAGE_WRITE, Stages::COMPUTE);
        let step = graph.add_returning_step(pass, "vfog_apply", StepKind::Render);
        graph.step_reads(step, depth, SAMPLED, Stages::FRAGMENT);
        graph.step_reads(step, integrated, SAMPLED, Stages::FRAGMENT);
        graph.step_writes(step, composed, COLOR, Stages::NONE);
    }
}
