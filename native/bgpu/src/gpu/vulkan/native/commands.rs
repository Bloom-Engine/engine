//! Recording: the encoder and its passes.

use super::device::{Open, Shared};
use super::objects::Group;
use super::recorder::{Recorded, Recorder};
use super::{BindGroup, Buffer, BufferSlice, ComputePipeline, Device, RenderPipeline};
use crate::gpu::life::Life;
use crate::gpu::targets::{LoadOp, RenderTargets, StoreOp};
use crate::gpu::vulkan::{convert, record};
use crate::gpu::ComputePassDescriptor;
use crate::gpu::Extent3d;
use crate::gpu::TexelCopyBufferInfo;
use crate::gpu::TexelCopyTextureInfo;
use crate::gpu::{CommandEncoderDescriptor, IndexFormat, QuerySetDescriptor};
use ash::vk;
use std::mem::ManuallyDrop;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;

/// Commands to submit.
#[derive(Debug)]
pub struct CommandBuffer {
    recorded: Option<Recorded>,
    shared: Arc<Shared>,
    open: Open,
}

pub struct CommandEncoder {
    recorder: Option<Recorder>,
    shared: Arc<Shared>,
    open: Open,
}

impl std::fmt::Debug for CommandEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CommandEncoder({:?})", self.shared)
    }
}

impl std::fmt::Debug for Recorded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Recorded({:?})", self.pool.raw)
    }
}

/// Never submitted: its pool is for another.
impl Drop for CommandEncoder {
    fn drop(&mut self) {
        if let Some(recorder) = self.recorder.take() {
            self.shared.unused(recorder.finish());
        }
    }
}

impl Drop for CommandBuffer {
    fn drop(&mut self) {
        if let Some(recorded) = self.recorded.take() {
            self.shared.unused(recorded);
        }
    }
}

impl CommandBuffer {
    pub(super) fn into_parts(mut self) -> (Recorded, Open) {
        let recorded = self
            .recorded
            .take()
            .expect("gpu: commands not yet submitted");
        let open = Open::new(&self.shared.core);
        (recorded, std::mem::replace(&mut self.open, open))
    }
}

/// One number per pass, so a bind group is asked for its images once in a pass.
static PASSES: AtomicU64 = AtomicU64::new(1);

pub struct RenderPass<'encoder> {
    pass: ManuallyDrop<record::RenderPass<'encoder>>,
    recorder: &'encoder mut Recorder,
    number: u64,
    /// The timestamp to write when the pass has ended.
    stamp: Option<(vk::QueryPool, u32)>,
    /// The parts of images this pass draws to.
    #[cfg(feature = "vulkan-check")]
    attached: Vec<(vk::Image, std::ops::Range<u32>, std::ops::Range<u32>)>,
    /// What it draws to, while the checks are on (gpu/usage_check.rs).
    check: Option<crate::gpu::usage_check::Pass>,
    /// Multisampled targets to resolve when the pass has ended.
    resolves: Vec<Resolve>,
    /// Its occlusion queries: the set, the queries begun, and the one running.
    occlusion: Option<(QuerySet, Vec<u32>, Option<u32>)>,
    /// The aspects of its depth target it holds read-only, and where to report a pipeline that
    /// writes one (`set_pipeline`).
    read_only: Option<[bool; 2]>,
    /// Where its validation errors go (`DeviceErrors::recording`).
    shared: Arc<Shared>,
}

/// A multisampled target and where it is resolved to.
struct Resolve {
    from: Part,
    to: Part,
    size: (u32, u32),
}

/// An image, a mip of it and its layers.
type Part = (Arc<super::recorder::ImageState>, u32, Range<u32>);

impl Resolve {
    fn new(from: &super::TextureView, to: &super::TextureView) -> Self {
        let part = |view: &super::TextureView| {
            let raw = view.raw();
            (view.state().clone(), raw.mips.start, raw.layers.clone())
        };
        let raw = to.raw();
        Self {
            from: part(from),
            to: part(to),
            size: (raw.width, raw.height),
        }
    }

    /// After the pass: the samples averaged into the target, by `vkCmdResolveImage`.
    fn record(&self, recorder: &mut Recorder) {
        let from_layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
        let to_layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        for ((image, mip, layers), layout) in [(&self.from, from_layout), (&self.to, to_layout)] {
            recorder.require(image, *mip..*mip + 1, layers.clone(), layout);
        }
        let commands = recorder.flush();
        let layers = |(image, mip, layers): &Part| {
            vk::ImageSubresourceLayers::default()
                .aspect_mask(image.aspect)
                .mip_level(*mip)
                .base_array_layer(layers.start)
                .layer_count(layers.end - layers.start)
        };
        let (width, height) = self.size;
        let regions = [vk::ImageResolve::default()
            .src_subresource(layers(&self.from))
            .dst_subresource(layers(&self.to))
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })];
        let (from, to) = (self.from.0.raw, self.to.0.raw);
        let device = &recorder.core.raw;
        unsafe { device.cmd_resolve_image(commands, from, from_layout, to, to_layout, &regions) };
    }
}

/// How often a pass had a texture bound to a shader that it also draws to (feature `vulkan-check`).
#[cfg(feature = "vulkan-check")]
pub static FEEDBACK: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

pub struct ComputePass<'encoder> {
    pass: record::ComputePass<'encoder>,
    recorder: &'encoder mut Recorder,
    /// What is set, for the layouts each dispatch needs.
    groups: [Option<super::core::Kept<super::counts::Counted<Group>>>; record::MAX_GROUPS],
    /// The timestamp to write when the pass ends.
    stamp: Option<(vk::QueryPool, u32)>,
    /// Where its validation errors go (`DeviceErrors::uses`).
    shared: Arc<Shared>,
}

#[derive(Debug)]
pub struct RawQuerySet(
    Arc<super::core::Core>,
    vk::QueryPool,
    /// Of occlusion queries: which have been written by a pass recorded so far. A query that never
    /// was is unavailable, and a copy that waits for it would wait for ever: its result is 0.
    Option<crate::gpu::queries::Written>,
);

impl Drop for RawQuerySet {
    fn drop(&mut self) {
        unsafe { self.0.raw.destroy_query_pool(self.1, None) };
    }
}

/// Timestamps or occlusion queries, one query each.
#[derive(Clone, Debug)]
pub struct QuerySet(super::core::Kept<RawQuerySet>);

impl QuerySet {
    /// WebGPU's `destroy`. Marks nothing and frees nothing early, with or without
    /// `Validation::Full`: the queries go with the last handle, after the work that writes them.
    /// A layer keeps the handle and refuses later use itself.
    pub fn destroy(&self) {}
}

/// The timestamps of a pass. A query is reset where it is written: the first before the pass
/// begins, in the pass's command buffer, and the second is returned to be written after it ends.
fn stamps(
    core: &super::core::Core,
    commands: vk::CommandBuffer,
    set: &QuerySet,
    first: Option<u32>,
    last: Option<u32>,
) -> Option<(vk::QueryPool, u32)> {
    let pool = set.0 .1;
    for index in [first, last].into_iter().flatten() {
        unsafe { core.raw.cmd_reset_query_pool(commands, pool, index, 1) };
    }
    if let Some(index) = first {
        stamp(core, commands, pool, index);
    }
    last.map(|index| (pool, index))
}

fn stamp(core: &super::core::Core, commands: vk::CommandBuffer, pool: vk::QueryPool, index: u32) {
    // When all before it has run: the stage wgpu asks for too.
    let stage = vk::PipelineStageFlags::BOTTOM_OF_PIPE;
    unsafe { core.raw.cmd_write_timestamp(commands, stage, pool, index) };
}

impl Device {
    pub fn create_command_encoder(&self, _: &CommandEncoderDescriptor<'_>) -> CommandEncoder {
        CommandEncoder {
            recorder: Some(self.0.recorder()),
            shared: self.0.clone(),
            open: Open::new(&self.0.core),
        }
    }

    pub fn create_query_set(&self, desc: &QuerySetDescriptor<'_>) -> QuerySet {
        // Timestamps the device was not asked for (`Validation::Full`): an error, the set made all
        // the same.
        if self.0.errors.full() {
            if let Some(why) = crate::gpu::feature_check::query_set(self.0.features, desc) {
                self.0.errors.invalid(why);
            }
        }
        let occlusion = matches!(desc.ty, crate::gpu::QueryType::Occlusion);
        // Made as timestamps all the same, so what uses it records harmlessly.
        if !matches!(desc.ty, crate::gpu::QueryType::Timestamp) && !occlusion {
            let ty = desc.ty;
            let message = format!(
                "query set {:?}: {ty:?} queries are not supported",
                desc.label
            );
            self.0.errors.invalid(message);
        }
        let core = &self.0.core;
        let ty = match occlusion {
            true => vk::QueryType::OCCLUSION,
            false => vk::QueryType::TIMESTAMP,
        };
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(ty)
            .query_count(desc.count);
        let raw = unsafe { core.raw.create_query_pool(&info, None) }.expect("gpu: a query pool");
        let written = occlusion.then(|| crate::gpu::queries::Written::new(desc.count));
        QuerySet(super::core::Kept::new(
            core,
            RawQuerySet(core.clone(), raw, written),
        ))
    }
}

impl CommandEncoder {
    /// A command names `life` (`DeviceErrors::uses`): whether it may be recorded.
    #[inline(always)]
    fn named(&mut self, life: &Life, what: impl FnOnce() -> String) -> bool {
        let recorder = self
            .recorder
            .as_mut()
            .expect("gpu: an encoder not finished");
        recorder.named(&self.shared.errors, life, what)
    }

    pub(super) fn recorder(&mut self) -> &mut Recorder {
        self.recorder
            .as_mut()
            .expect("gpu: an encoder not finished")
    }

    pub fn finish(mut self) -> CommandBuffer {
        let recorder = self.recorder.take().expect("gpu: an encoder not finished");
        let open = Open::new(&self.shared.core);
        CommandBuffer {
            recorded: Some(recorder.finish()),
            shared: self.shared.clone(),
            open: std::mem::replace(&mut self.open, open),
        }
    }

    #[inline]
    pub fn begin_render(&mut self, targets: &RenderTargets<'_>) -> RenderPass<'_> {
        // A destroyed target makes the commands invalid; the pass still begins, never submitted.
        let colors = targets.color.iter().flatten();
        let views = colors.flat_map(|color| [Some(color.view), color.resolve_target]);
        let views = views
            .flatten()
            .chain(targets.depth.as_ref().map(|depth| depth.view));
        for view in views {
            self.named(view.texture().life(), || "a texture drawn to".into());
        }
        let core = &self.shared.core;
        let recorder = self
            .recorder
            .as_mut()
            .expect("gpu: an encoder not finished");
        let commands = recorder.begin_pass();
        let stamp = targets.timestamps.as_ref().and_then(|t| {
            let (first, last) = (t.beginning_of_pass_write_index, t.end_of_pass_write_index);
            stamps(core, commands, t.query_set, first, last)
        });
        let mut colors = [None; record::MAX_GROUPS];
        let mut extent = (0, 0, 0);
        let mut samples = 1;
        #[cfg(feature = "vulkan-check")]
        let mut attached = Vec::new();
        let full = self.shared.errors.full();
        let checking = full || crate::gpu::limit_check::on();
        let mut parts = Vec::new();
        let mut target = |view: &super::TextureView, clear, store, layout| {
            let raw = view.raw();
            if checking {
                parts.push(crate::gpu::usage_check::Part {
                    texture: std::sync::Arc::as_ptr(view.state()) as usize,
                    mips: raw.mips.start..raw.mips.start + 1,
                    layers: raw.layers.clone(),
                });
            }
            #[cfg(feature = "vulkan-check")]
            attached.push((
                view.state().raw,
                raw.mips.start..raw.mips.start + 1,
                raw.layers.clone(),
            ));
            recorder.require(
                view.state(),
                raw.mips.start..raw.mips.start + 1,
                raw.layers.clone(),
                layout,
            );
            extent = (raw.width, raw.height, raw.layers.end - raw.layers.start);
            samples = view.texture().sample_count();
            record::Target {
                view: raw.raw,
                format: core.depth.format(raw.format),
                clear,
                store: store == StoreOp::Store,
            }
        };
        let mut resolves = Vec::new();
        for (slot, color) in colors.iter_mut().zip(targets.color) {
            *slot = color.as_ref().map(|color| {
                let clear = match color.load {
                    LoadOp::Clear(c) => Some(convert::clear_color(color.view.raw().format, c)),
                    LoadOp::Load => None,
                };
                let layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
                // Resolved after the pass, so its samples are kept until then.
                let store = match color.resolve_target {
                    Some(to) => {
                        resolves.push(Resolve::new(color.view, to));
                        StoreOp::Store
                    }
                    None => color.store,
                };
                target(color.view, clear, store, layout)
            });
        }
        let mut read_only = false;
        let depth = targets.depth.as_ref().map(|depth| {
            let format = depth.view.raw().format;
            let (load, store) = depth.depth_ops();
            let (clear, value) = match load {
                LoadOp::Clear(value) => (Some(vk::ClearColorValue::default()), value),
                LoadOp::Load => (None, 0.0),
            };
            let stencil = format.has_stencil_aspect().then(|| {
                let (load, store) = depth.stencil_ops();
                record::Stencil {
                    clear: match load {
                        LoadOp::Clear(value) => Some(value),
                        LoadOp::Load => None,
                    },
                    store: store == StoreOp::Store,
                }
            });
            // Read and not written: the layout a bind group samples it in, so the pass may.
            use vk::ImageLayout as L;
            let depth_read = depth.depth_read_only && format.has_depth_aspect();
            let stencil_read = depth.stencil_read_only && format.has_stencil_aspect();
            read_only = depth.read_only();
            let (layout, read_layout) = match (read_only, depth_read, stencil_read) {
                (true, ..) => (L::DEPTH_STENCIL_READ_ONLY_OPTIMAL, true),
                (false, true, _) => (L::DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL, true),
                (false, _, true) => (L::DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL, true),
                _ => (L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, false),
            };
            (
                target(depth.view, clear, store, layout),
                value,
                stencil,
                read_layout.then_some(layout),
            )
        });
        // Only read: not what the pass draws to, for the checks (the depth target is last).
        if read_only && checking {
            parts.pop();
        }
        let colors = &colors[..targets.color.len()];
        let mut passes = super::core::lock(&core.passes);
        let pass = record::RenderPass::begin(
            &core.raw,
            commands,
            &mut passes,
            colors,
            depth,
            extent,
            samples,
        );
        RenderPass {
            pass: ManuallyDrop::new(pass),
            recorder,
            number: PASSES.fetch_add(1, Relaxed),
            stamp,
            #[cfg(feature = "vulkan-check")]
            attached,
            check: crate::gpu::usage_check::Pass::new(targets.label, parts, full),
            resolves,
            occlusion: None,
            read_only: targets
                .depth
                .as_ref()
                .map(|depth| depth.read_only_aspects())
                .filter(|aspects| aspects.contains(&true)),
            shared: self.shared.clone(),
        }
    }

    /// A pass with occlusion queries in `queries` (WebGPU's `occlusionQuerySet`).
    pub fn begin_render_occluded(
        &mut self,
        targets: &RenderTargets<'_>,
        queries: &QuerySet,
    ) -> RenderPass<'_> {
        let mut pass = self.begin_render(targets);
        pass.occlusion = Some((queries.clone(), Vec::new(), None));
        pass
    }

    #[inline]
    pub fn begin_compute_pass(&mut self, desc: &ComputePassDescriptor<'_>) -> ComputePass<'_> {
        let core = &self.shared.core;
        let recorder = self
            .recorder
            .as_mut()
            .expect("gpu: an encoder not finished");
        let commands = recorder.commands_for_dispatches();
        let stamp = desc.timestamp_writes.as_ref().and_then(|t| {
            let (first, last) = (t.beginning_of_pass_write_index, t.end_of_pass_write_index);
            stamps(core, commands, t.query_set, first, last)
        });
        ComputePass {
            pass: record::ComputePass::begin(&core.raw, commands),
            recorder,
            groups: [const { None }; record::MAX_GROUPS],
            stamp,
            shared: self.shared.clone(),
        }
    }

    pub fn copy_buffer_to_buffer(
        &mut self,
        from: &Buffer,
        from_at: u64,
        to: &Buffer,
        to_at: u64,
        size: impl Into<Option<u64>>,
    ) {
        let size = size.into().unwrap_or(from.size() - from_at);
        if size == 0
            || !self.named(from.life(), || from.name())
            || !self.named(to.life(), || to.name())
        {
            return;
        }
        let recorder = self.recorder();
        let commands = recorder.flush();
        let regions = [vk::BufferCopy::default()
            .src_offset(from_at)
            .dst_offset(to_at)
            .size(size)];
        let (from, to) = (from.raw().raw, to.raw().raw);
        unsafe {
            recorder
                .core
                .raw
                .cmd_copy_buffer(commands, from, to, &regions)
        };
    }

    pub fn copy_buffer_to_texture(
        &mut self,
        from: TexelCopyBufferInfo<'_>,
        to: TexelCopyTextureInfo<'_>,
        size: Extent3d,
    ) {
        let buffer = from.buffer;
        if !self.named(buffer.life(), || buffer.name())
            || !self.named(to.texture.life(), || "a texture copied to".into())
        {
            return;
        }
        if let Some(why) = crate::gpu::copy_check::refused(to.texture.format(), to.aspect) {
            let invalid = &mut self.recorder.as_mut().expect("gpu: an encoder").invalid;
            return self
                .shared
                .errors
                .recording(invalid, format!("copy_buffer_to_texture: {why}"));
        }
        self.recorder()
            .buffer_to_texture(from.buffer.raw().raw, from.layout, &to, size);
    }

    pub fn copy_texture_to_buffer(
        &mut self,
        from: TexelCopyTextureInfo<'_>,
        to: TexelCopyBufferInfo<'_>,
        size: Extent3d,
    ) {
        let buffer = to.buffer;
        if !self.named(from.texture.life(), || "a texture copied from".into())
            || !self.named(buffer.life(), || buffer.name())
        {
            return;
        }
        if let Some(why) = crate::gpu::copy_check::refused(from.texture.format(), from.aspect) {
            let invalid = &mut self.recorder.as_mut().expect("gpu: an encoder").invalid;
            return self
                .shared
                .errors
                .recording(invalid, format!("copy_texture_to_buffer: {why}"));
        }
        self.recorder()
            .texture_to_buffer(&from, to.buffer.raw().raw, to.layout, size);
    }

    pub fn copy_texture_to_texture(
        &mut self,
        from: TexelCopyTextureInfo<'_>,
        to: TexelCopyTextureInfo<'_>,
        size: Extent3d,
    ) {
        if !self.named(from.texture.life(), || "a texture copied from".into())
            || !self.named(to.texture.life(), || "a texture copied to".into())
        {
            return;
        }
        self.recorder().texture_to_texture(&from, &to, size);
    }

    /// Fill with zeros, to the end if there is no size.
    pub fn clear_buffer(&mut self, buffer: &Buffer, at: u64, size: Option<u64>) {
        let size = size.unwrap_or(buffer.size() - at);
        if !self.named(buffer.life(), || buffer.name()) {
            return;
        }
        let recorder = self.recorder();
        let commands = recorder.flush();
        unsafe {
            recorder
                .core
                .raw
                .cmd_fill_buffer(commands, buffer.raw().raw, at, size, 0)
        };
    }

    pub fn push_debug_group(&mut self, _label: &str) {}

    pub fn pop_debug_group(&mut self) {}

    /// The queries of `range`, 8 bytes each, into `to` from `at`. Timestamps must have been
    /// written in commands that run before these: the copy waits for them. Occlusion queries that
    /// no pass recorded so far has written are 0.
    pub fn resolve_query_set(&mut self, set: &QuerySet, range: Range<u32>, to: &Buffer, at: u64) {
        if range.is_empty() || !self.named(to.life(), || to.name()) {
            return;
        }
        let recorder = self.recorder();
        let commands = recorder.flush();
        let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT;
        let pool = set.0 .1;
        let device = &recorder.core.raw;
        // Occlusion queries no pass has written are 0, without waiting for them.
        let runs = match &set.0 .2 {
            Some(written) => written.runs(range.clone()),
            None => vec![(true, range.clone())],
        };
        for (written, run) in runs {
            let to_at = at + 8 * (run.start - range.start) as u64;
            let count = run.end - run.start;
            unsafe {
                match written {
                    true => device.cmd_copy_query_pool_results(
                        commands,
                        pool,
                        run.start,
                        count,
                        to.raw().raw,
                        to_at,
                        8,
                        flags,
                    ),
                    false => {
                        device.cmd_fill_buffer(commands, to.raw().raw, to_at, 8 * count as u64, 0)
                    }
                }
            };
        }
    }
}

impl Drop for RenderPass<'_> {
    fn drop(&mut self) {
        if let Some((set, _, Some(index))) = &mut self.occlusion {
            let index = *index;
            self.pass.end_query(set.0 .1, index);
        }
        // The pass ends first: the barriers go to the commands before it.
        unsafe { ManuallyDrop::drop(&mut self.pass) };
        // Its queries are reset before it, where no pass is.
        if let Some((set, begun, _)) = &self.occlusion {
            let before = self.recorder.before_pass();
            let device = &self.recorder.core.raw;
            for &index in begun {
                unsafe { device.cmd_reset_query_pool(before, set.0 .1, index, 1) };
            }
            if let Some(written) = &set.0 .2 {
                written.mark(begun);
            }
        }
        if let Some((pool, index)) = self.stamp {
            let commands = self.recorder.commands();
            stamp(&self.recorder.core, commands, pool, index);
        }
        self.recorder.end_pass();
        for resolve in std::mem::take(&mut self.resolves) {
            resolve.record(self.recorder);
        }
    }
}

impl Drop for ComputePass<'_> {
    fn drop(&mut self) {
        if let Some((pool, index)) = self.stamp {
            let commands = self.recorder.commands();
            stamp(&self.recorder.core, commands, pool, index);
        }
    }
}

impl RenderPass<'_> {
    /// Counts what passes the depth and stencil tests until `end_occlusion_query`, into query
    /// `index` of the set the pass began with. Without a set, nothing.
    pub fn begin_occlusion_query(&mut self, index: u32) {
        let Some((set, begun, running)) = &mut self.occlusion else {
            return;
        };
        // A query running, one begun before in the pass, one past the set or a set of timestamps:
        // WebGPU's validation errors, which are not recorded.
        let count = set.0 .2.as_ref().map_or(0, |written| written.len());
        if running.is_some() || index >= count || begun.contains(&index) {
            return;
        }
        begun.push(index);
        *running = Some(index);
        let pool = set.0 .1;
        self.pass.begin_query(pool, index);
    }

    pub fn end_occlusion_query(&mut self) {
        let Some((set, _, running)) = &mut self.occlusion else {
            return;
        };
        if let Some(index) = running.take() {
            let pool = set.0 .1;
            self.pass.end_query(pool, index);
        }
    }

    #[inline(always)]
    pub fn set_bind_group<'a>(
        &mut self,
        index: u32,
        group: impl Into<Option<&'a BindGroup>>,
        offsets: &[u32],
    ) {
        if let Some(group) = group.into() {
            let group: &Group = &group.0;
            for life in &group.lives {
                let errors = &self.shared.errors;
                if !self.recorder.named(errors, life, || group.name()) {
                    return;
                }
            }
            if !group.shown.is_empty() && group.pass.load(Relaxed) != self.number {
                if let Some(check) = &self.check {
                    let parts: Vec<_> = group.shown.iter().map(|shown| shown.part()).collect();
                    let label = group.label.as_deref();
                    if let Err(why) = check.bind(index, label, &parts) {
                        if !check.full() {
                            crate::gpu::limit_check::enforce(|| Err(why));
                        } else {
                            // Not bound, and not marked as asked: set again, it is refused again.
                            let invalid = &mut self.recorder.invalid;
                            return self.shared.errors.recording(invalid, why);
                        }
                    }
                }
                group.pass.store(self.number, Relaxed);
                for shown in &group.shown {
                    // wgpu refuses this (conflicting usages); here the layout asked for last
                    // wins and the driver may draw anything.
                    #[cfg(feature = "vulkan-check")]
                    for (image, mips, layers) in &self.attached {
                        let meet = |a: &std::ops::Range<u32>, b: &std::ops::Range<u32>| {
                            a.start < b.end && b.start < a.end
                        };
                        if *image == shown.image.raw
                            && meet(mips, &shown.mips)
                            && meet(layers, &shown.layers)
                        {
                            FEEDBACK.fetch_add(1, Relaxed);
                            eprintln!(
                                "gpu check: a texture is bound to a shader ({:?}, mips {:?}, layers {:?}) \
                                 and attached (mip {}, layers {:?}) in one render pass, group {index}",
                                shown.layout, shown.mips, shown.layers, mips.start, layers,
                            );
                        }
                    }
                    if shown.whole {
                        self.recorder.require_whole(&shown.image, shown.layout);
                    } else {
                        let (mips, layers) = (shown.mips.clone(), shown.layers.clone());
                        self.recorder
                            .require(&shown.image, mips, layers, shown.layout);
                    }
                }
            }
            self.pass.set_bind_group(index, &group.raw, offsets);
        }
    }

    #[inline(always)]
    pub fn set_pipeline(&mut self, pipeline: &RenderPipeline) {
        let Some(pipeline) = pipeline.0.as_ref() else {
            return self.shared.errors.unbuilt(&mut self.recorder.invalid);
        };
        if let Some(aspects) = self.read_only {
            if let Some(message) = crate::gpu::targets::writes_read_only(aspects, pipeline.writes) {
                return self
                    .shared
                    .errors
                    .recording(&mut self.recorder.invalid, message);
            }
        }
        self.pass.set_pipeline(pipeline);
    }

    #[inline(always)]
    pub fn set_vertex_buffer(&mut self, slot: u32, part: BufferSlice<'_>) {
        if !self.named(part.buffer) {
            return;
        }
        self.pass
            .set_vertex_buffer(slot, part.buffer.raw().raw, part.offset);
    }

    /// A command names `buffer` (`DeviceErrors::uses`): whether it may be recorded.
    #[inline(always)]
    fn named(&mut self, buffer: &Buffer) -> bool {
        let errors = &self.shared.errors;
        self.recorder.named(errors, buffer.life(), || buffer.name())
    }

    #[inline(always)]
    pub fn set_index_buffer(&mut self, part: BufferSlice<'_>, format: IndexFormat) {
        if !self.named(part.buffer) {
            return;
        }
        let wide = format == IndexFormat::Uint32;
        self.pass
            .set_index_buffer(part.buffer.raw().raw, part.offset, wide);
    }

    #[inline(always)]
    pub fn set_viewport(&mut self, x: f32, y: f32, w: f32, h: f32, near: f32, far: f32) {
        self.pass.set_viewport(x, y, w, h, near, far);
    }

    /// 0 at first, as WebGPU's. Without a stencil target it is not used.
    #[inline(always)]
    pub fn set_stencil_reference(&mut self, reference: u32) {
        self.pass.set_stencil_reference(reference);
    }

    /// For the `Constant` blend factors; 0 at first, as WebGPU's.
    #[inline(always)]
    pub fn set_blend_constant(&mut self, color: crate::gpu::Color) {
        let constant = [color.r, color.g, color.b, color.a].map(|v| v as f32);
        self.pass.set_blend_constant(constant);
    }

    #[inline(always)]
    pub fn set_scissor_rect(&mut self, x: u32, y: u32, w: u32, h: u32) {
        self.pass.set_scissor_rect(x, y, w, h);
    }

    #[inline(always)]
    pub fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        // Invalid (`DeviceErrors::unbuilt`): there may be no pipeline to draw with.
        if self.recorder.invalid.is_set() {
            return;
        }
        self.pass.draw(vertices, instances);
    }

    #[inline(always)]
    pub fn draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>) {
        // Invalid (`DeviceErrors::unbuilt`): there may be no pipeline to draw with.
        if self.recorder.invalid.is_set() {
            return;
        }
        self.pass.draw_indexed(indices, base_vertex, instances);
    }

    #[inline(always)]
    pub fn draw_indirect(&mut self, arguments: &Buffer, at: u64) {
        // Invalid (`DeviceErrors::unbuilt`): there may be no pipeline to draw with.
        if self.recorder.invalid.is_set() {
            return;
        }
        if !self.named(arguments) {
            return;
        }
        self.pass.draw_indirect(arguments.raw().raw, at, 1, 16);
    }

    #[inline(always)]
    pub fn draw_indexed_indirect(&mut self, arguments: &Buffer, at: u64) {
        // Invalid (`DeviceErrors::unbuilt`): there may be no pipeline to draw with.
        if self.recorder.invalid.is_set() {
            return;
        }
        if !self.named(arguments) {
            return;
        }
        self.pass
            .draw_indexed_indirect(arguments.raw().raw, at, 1, 20);
    }

    #[inline(always)]
    pub fn multi_draw_indirect(&mut self, arguments: &Buffer, at: u64, count: u32) {
        // Invalid (`DeviceErrors::unbuilt`): there may be no pipeline to draw with.
        if self.recorder.invalid.is_set() {
            return;
        }
        if !self.named(arguments) {
            return;
        }
        self.pass.draw_indirect(arguments.raw().raw, at, count, 16);
    }

    #[inline(always)]
    pub fn multi_draw_indexed_indirect(&mut self, arguments: &Buffer, at: u64, count: u32) {
        // Invalid (`DeviceErrors::unbuilt`): there may be no pipeline to draw with.
        if self.recorder.invalid.is_set() {
            return;
        }
        if !self.named(arguments) {
            return;
        }
        self.pass
            .draw_indexed_indirect(arguments.raw().raw, at, count, 20);
    }

    /// `max` draws at most from `arguments`; how many is the number at `counter_at` in
    /// `counter`. The device must have been made with `MULTI_DRAW_INDIRECT_COUNT`.
    #[inline(always)]
    pub fn multi_draw_indirect_count(
        &mut self,
        arguments: &Buffer,
        at: u64,
        counter: &Buffer,
        counter_at: u64,
        max: u32,
    ) {
        self.counted(false, arguments, at, counter, counter_at, max);
    }

    #[inline(always)]
    pub fn multi_draw_indexed_indirect_count(
        &mut self,
        arguments: &Buffer,
        at: u64,
        counter: &Buffer,
        counter_at: u64,
        max: u32,
    ) {
        self.counted(true, arguments, at, counter, counter_at, max);
    }

    #[inline(always)]
    fn counted(
        &mut self,
        indexed: bool,
        arguments: &Buffer,
        at: u64,
        counter: &Buffer,
        counter_at: u64,
        max: u32,
    ) {
        // Invalid (`DeviceErrors::unbuilt`): there may be no pipeline to draw with.
        if self.recorder.invalid.is_set() {
            return;
        }
        if !self.named(arguments) || !self.named(counter) {
            return;
        }
        // Without the feature (`DeviceErrors::lacks`): a recording error with `Validation::Full`.
        let Some(calls) = arguments.raw().core().draw_count.as_ref() else {
            let why = "multi_draw_indirect_count needs MULTI_DRAW_INDIRECT_COUNT, which the device was not asked for";
            return self.shared.errors.lacks(&mut self.recorder.invalid, why);
        };
        self.pass.draw_indirect_count(
            calls,
            indexed,
            arguments.raw().raw,
            at,
            counter.raw().raw,
            counter_at,
            max,
        );
    }
}

impl ComputePass<'_> {
    #[inline(always)]
    pub fn set_bind_group<'a>(
        &mut self,
        index: u32,
        group: impl Into<Option<&'a BindGroup>>,
        offsets: &[u32],
    ) {
        if let Some(group) = group.into() {
            for life in &group.0.lives {
                let errors = &self.shared.errors;
                if !self.recorder.named(errors, life, || group.0.name()) {
                    return;
                }
            }
            self.pass.set_bind_group(index, &group.0.raw, offsets);
            self.groups[index as usize] = Some(group.0.clone());
        }
    }

    #[inline(always)]
    pub fn set_pipeline(&mut self, pipeline: &ComputePipeline) {
        let Some(pipeline) = pipeline.0.as_ref() else {
            return self.shared.errors.unbuilt(&mut self.recorder.invalid);
        };
        self.pass.set_pipeline(pipeline);
    }

    /// The layouts and the barrier this dispatch needs: one dispatch may read what the one
    /// before wrote.
    fn before_dispatch(&mut self) {
        for group in self.groups.iter().flatten() {
            for shown in &group.shown {
                let (mips, layers) = (shown.mips.clone(), shown.layers.clone());
                self.recorder
                    .require(&shown.image, mips, layers, shown.layout);
            }
        }
        self.recorder.flush_for_dispatch();
    }

    #[inline(always)]
    pub fn dispatch_workgroups(&mut self, x: u32, y: u32, z: u32) {
        // Invalid (`DeviceErrors::unbuilt`): there may be no pipeline to draw with.
        if self.recorder.invalid.is_set() {
            return;
        }
        self.before_dispatch();
        self.pass.dispatch_workgroups(x, y, z);
    }

    #[inline(always)]
    pub fn dispatch_workgroups_indirect(&mut self, arguments: &Buffer, at: u64) {
        // Invalid (`DeviceErrors::unbuilt`): there may be no pipeline to draw with.
        if self.recorder.invalid.is_set() {
            return;
        }
        let errors = &self.shared.errors;
        if !self
            .recorder
            .named(errors, arguments.life(), || arguments.name())
        {
            return;
        }
        self.before_dispatch();
        self.pass
            .dispatch_workgroups_indirect(arguments.raw().raw, at);
    }
}
