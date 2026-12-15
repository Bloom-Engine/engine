//! Recording: the encoder and its passes, straight into Metal's commands.

use super::copies::{copy_extent, Image};
use super::fresh::{First, FirstUses};
use super::queue::{Open, Shared};
use super::{BindGroup, Buffer, BufferSlice, ComputePipeline, Device, RenderPipeline, Texture};
use crate::gpu::device_errors::Invalid;
use crate::gpu::life::{Life, Uses};
use crate::gpu::metal::{self, Blit, Dropped, Kept, Target};
use crate::gpu::targets::{DepthTarget, LoadOp, StoreOp, MAX_COLOR_TARGETS};
use crate::gpu::totals::Drawn;
use crate::gpu::ComputePassDescriptor;
use crate::gpu::Extent3d;
use crate::gpu::RenderTargets;
use crate::gpu::TexelCopyBufferInfo;
use crate::gpu::TexelCopyTextureInfo;
use crate::gpu::{CommandEncoderDescriptor, IndexFormat, QuerySetDescriptor};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{ns_string, NSRange, NSString};
use objc2_metal::*;
use std::ops::Range;
use std::sync::Arc;

#[derive(Debug)]
pub struct CommandBuffer {
    pub(super) raw: metal::CommandBuffer,
    pub(super) kept: Dropped,
    pub(super) fresh: FirstUses,
    pub(super) open: Open,
    /// Why it may not be submitted (`Validation::Full`).
    pub(super) invalid: Invalid,
    /// What it names (`life.rs`): one destroyed since makes it refused.
    pub(super) uses: Uses,
}

pub struct CommandEncoder {
    // Copies in a row share one of Metal's encoders. Ended before anything else begins.
    blit: Option<Blit>,
    raw: metal::CommandBuffer,
    /// Made for these commands alone.
    kept: Dropped,
    fresh: FirstUses,
    open: Open,
    /// Why its commands may not be submitted (`Validation::Full`).
    invalid: Invalid,
    /// What its commands name, with `Validation::Full` (`life.rs`).
    uses: Uses,
}

impl std::fmt::Debug for CommandEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CommandEncoder({:?})", self.raw)
    }
}

/// Draws into targets until it is dropped.
#[derive(Debug)]
pub struct RenderPass<'encoder>(
    metal::RenderPass,
    &'encoder mut FirstUses,
    Drawn,
    /// What it draws to, while the checks are on (gpu/usage_check.rs).
    Option<crate::gpu::usage_check::Pass>,
    /// Its occlusion queries: how many the set has, the queries begun, and the one running.
    Option<(u32, Vec<u32>, Option<u32>)>,
    /// The aspects of its depth target it holds read-only (`set_pipeline`).
    Option<[bool; 2]>,
    /// Where its validation errors go, and its encoder's record of them
    /// (`DeviceErrors::recording`).
    Arc<Shared>,
    &'encoder mut Invalid,
    /// Its encoder's buffers and textures named (`DeviceErrors::uses`).
    &'encoder mut Uses,
);

/// Dispatches until it is dropped.
#[derive(Debug)]
pub struct ComputePass<'encoder>(
    metal::ComputePass,
    &'encoder mut FirstUses,
    /// As a render pass's (`DeviceErrors::uses`).
    Arc<Shared>,
    &'encoder mut Invalid,
    &'encoder mut Uses,
);

const _: () = {
    const fn movable<T: Send>() {}
    movable::<CommandEncoder>();
    movable::<RenderPass<'static>>();
    movable::<ComputePass<'static>>();
};

#[derive(Clone, Debug)]
pub struct QuerySet(Kept<Samples>);

impl QuerySet {
    /// WebGPU's `destroy`. Marks nothing and frees nothing early, with or without
    /// `Validation::Full`: the queries go with the last handle, after the work that writes them.
    /// A layer keeps the handle and refuses later use itself.
    pub fn destroy(&self) {}
}

/// Timestamps in a counter sample buffer, or occlusion queries in a visibility result buffer of 8
/// bytes a query, zeros at first.
#[derive(Debug)]
enum Samples {
    Counters(Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>),
    Visibility(Retained<ProtocolObject<dyn MTLBuffer>>, u32),
    /// What stands for timestamps the device has none of: zeros, resolved as they are, and not
    /// an occlusion set.
    Zeros(Retained<ProtocolObject<dyn MTLBuffer>>),
}

impl QuerySet {
    /// Its timestamps; of an occlusion set, none.
    fn counters(&self) -> Option<&ProtocolObject<dyn MTLCounterSampleBuffer>> {
        match &*self.0 {
            Samples::Counters(samples) => Some(&**samples),
            Samples::Visibility(..) | Samples::Zeros(_) => None,
        }
    }
}
// As Metal's other objects.
unsafe impl Send for Samples {}
unsafe impl Sync for Samples {}

impl Device {
    pub fn create_command_encoder(&self, desc: &CommandEncoderDescriptor<'_>) -> CommandEncoder {
        CommandEncoder {
            blit: None,
            raw: self.0.new_commands(desc.label),
            kept: Vec::new(),
            fresh: FirstUses::default(),
            open: Open::new(&self.0),
            invalid: Invalid::default(),
            uses: Uses::default(),
        }
    }

    pub fn create_query_set(&self, desc: &QuerySetDescriptor<'_>) -> QuerySet {
        // Timestamps the device was not asked for (`Validation::Full`): an error, the set made all
        // the same.
        let mut said = false;
        if self.0.errors.full() {
            if let Some(why) = crate::gpu::feature_check::query_set(self.0.features, desc) {
                self.0.errors.invalid(why);
                said = true;
            }
        }
        let with = self.0.count(|c| &c.query_sets, None);
        // Zeros in shared memory: what an occlusion set is, and what stands for timestamps the
        // device has none of, so that what uses it records harmlessly and resolves to 0.
        let zeros = || {
            let size = 8 * desc.count.max(1) as usize;
            let options = MTLResourceOptions::StorageModeShared;
            let buffer = self.0.raw.newBufferWithLength_options(size, options);
            let buffer = buffer.unwrap_or_else(|| panic!("gpu: no memory for {size} bytes"));
            unsafe { std::ptr::write_bytes(buffer.contents().as_ptr().cast::<u8>(), 0, size) };
            if let Some(label) = desc.label {
                buffer.setLabel(Some(&NSString::from_str(label)));
            }
            buffer
        };
        if let crate::gpu::QueryType::Occlusion = desc.ty {
            let samples = Samples::Visibility(zeros(), desc.count);
            return QuerySet(Kept::with(&self.0.list, samples, with));
        }
        // Made as timestamps all the same, so what uses it records harmlessly.
        if !matches!(desc.ty, crate::gpu::QueryType::Timestamp) {
            let ty = desc.ty;
            let message = format!(
                "query set {:?}: {ty:?} queries are not supported",
                desc.label
            );
            self.0.errors.invalid(message);
            said = true;
        }
        let out = MTLCounterSampleBufferDescriptor::new();
        out.setStorageMode(MTLStorageMode::Shared);
        unsafe { out.setSampleCount(desc.count as usize) };
        if let Some(label) = desc.label {
            out.setLabel(&NSString::from_str(label));
        }
        // A device without a timestamp counter set, or one that makes no sample buffer of this
        // count: an error unless one was said above, and zeros in its place.
        let timestamps = self.0.raw.counterSets().and_then(|sets| {
            sets.iter()
                .find(|set| &*set.name() == ns_string!("timestamp"))
        });
        let made = timestamps.ok_or_else(|| "the device has no timestamp counters".to_string());
        let made = made.and_then(|set| {
            out.setCounterSet(Some(&set));
            let samples = self.0.raw.newCounterSampleBufferWithDescriptor_error(&out);
            samples.map_err(|e| e.localizedDescription().to_string())
        });
        let samples = match made {
            Ok(samples) => Samples::Counters(samples),
            Err(why) => {
                if !said {
                    let label = desc.label;
                    self.0.errors.invalid(format!("query set {label:?}: {why}"));
                }
                Samples::Zeros(zeros())
            }
        };
        QuerySet(Kept::with(&self.0.list, samples, with))
    }
}

pub(super) fn first_of_copy(to: &TexelCopyTextureInfo<'_>, size: Extent3d) -> First {
    let all = to.texture.is_one_image()
        && to.origin == crate::gpu::Origin3d::ZERO
        && size == to.texture.size();
    if all {
        First::WriteAll
    } else {
        First::Use
    }
}

impl CommandEncoder {
    pub(super) fn shared(&self) -> &Arc<Shared> {
        &self.open.0
    }

    pub(super) fn raw(&mut self) -> &metal::CommandBuffer {
        self.blit = None;
        &self.raw
    }

    /// Keeps it until these commands are done.
    pub(super) fn keep<T: Send + Sync + 'static>(&mut self, object: T) {
        self.kept.push(Box::new(object));
    }

    /// A texture's first use in these commands, for work encoded outside Bloom's own encoders
    /// (the platform upscaler).
    pub(super) fn first_use(&mut self, texture: &Texture, first: First) {
        self.fresh.add(texture, first);
    }

    fn blit(&mut self) -> &Blit {
        self.blit.get_or_insert_with(|| Blit::new(&self.raw))
    }

    pub fn finish(mut self) -> CommandBuffer {
        self.blit = None;
        CommandBuffer {
            raw: self.raw,
            kept: self.kept,
            fresh: self.fresh,
            open: self.open,
            invalid: self.invalid,
            uses: self.uses,
        }
    }

    /// A command names `life` (`DeviceErrors::uses`): whether it may be recorded.
    #[inline(always)]
    pub(super) fn named(&mut self, life: &Life, what: impl FnOnce() -> String) -> bool {
        let errors = &self.open.0.errors;
        errors.uses(&mut self.invalid, &mut self.uses, life, what)
    }

    #[inline]
    pub fn begin_render(&mut self, targets: &RenderTargets<'_>) -> RenderPass<'_> {
        self.begin_render_with(targets, None)
    }

    /// A pass with occlusion queries in `queries` (WebGPU's `occlusionQuerySet`).
    pub fn begin_render_occluded(
        &mut self,
        targets: &RenderTargets<'_>,
        queries: &QuerySet,
    ) -> RenderPass<'_> {
        self.begin_render_with(targets, Some(queries))
    }

    fn begin_render_with(
        &mut self,
        targets: &RenderTargets<'_>,
        queries: Option<&QuerySet>,
    ) -> RenderPass<'_> {
        #[cfg(feature = "unwritten-check")]
        {
            super::unwritten::pass(targets.label);
            let color = targets.color.iter().flatten();
            let color =
                color.map(|target| (target.view, matches!(target.load, crate::gpu::LoadOp::Load)));
            let depth = targets.depth.as_ref().map(|t| {
                let (load, _) = depth_and_stencil(t);
                (t.view, matches!(load, crate::gpu::LoadOp::Load))
            });
            for (view, loads) in color.chain(depth) {
                if loads {
                    super::unwritten::read(view.raw(), "loaded by");
                }
                super::unwritten::written(view.raw());
            }
            for resolve in targets
                .color
                .iter()
                .flatten()
                .filter_map(|t| t.resolve_target)
            {
                super::unwritten::written(resolve.raw());
            }
        }
        self.blit = None;
        let mut color = [const { None }; MAX_COLOR_TARGETS];
        for target in targets.color.iter().flatten() {
            self.fresh
                .add_target(target.view, target.load, target.store);
            // Written all over when the pass ends.
            if let Some(resolve) = target.resolve_target {
                let all = crate::gpu::LoadOp::Clear(());
                self.fresh
                    .add_target(resolve, all, crate::gpu::StoreOp::Store);
            }
        }
        if let Some(target) = &targets.depth {
            let (load, store) = depth_and_stencil(target);
            self.fresh.add_target(target.view, load, store);
        }
        for (slot, target) in color.iter_mut().zip(targets.color) {
            *slot = target.as_ref().map(|target| Target {
                texture: target.view.raw(),
                load: target.load,
                store: target.store,
                resolve: target.resolve_target.map(|view| view.raw()),
            });
        }
        let format = targets
            .depth
            .as_ref()
            .map(|target| target.view.texture().format());
        let depth = targets
            .depth
            .as_ref()
            .filter(|_| format.is_some_and(|f| f.has_depth_aspect()));
        let depth = depth.map(|target| Target {
            texture: target.view.raw(),
            load: target.depth_ops().0,
            store: target.depth_ops().1,
            resolve: None,
        });
        let stencil = targets
            .depth
            .as_ref()
            .filter(|_| format.is_some_and(|f| f.has_stencil_aspect()));
        let stencil = stencil.map(|target| {
            let (load, store) = target.stencil_ops();
            Target {
                texture: target.view.raw(),
                load,
                store,
                resolve: None,
            }
        });
        let times = targets.timestamps.as_ref().and_then(|times| {
            Some(metal::Timestamps {
                samples: times.query_set.counters()?,
                begin: times.beginning_of_pass_write_index,
                end: times.end_of_pass_write_index,
            })
        });
        let visibility = queries.and_then(|set| match &*set.0 {
            Samples::Visibility(buffer, count) => Some((&**buffer, *count)),
            Samples::Counters(_) | Samples::Zeros(_) => None,
        });
        let color = &color[..targets.color.len()];
        let pass = metal::RenderPass::begin(
            &self.raw,
            targets.label,
            color,
            depth,
            stencil,
            visibility.map(|(buffer, _)| buffer),
            times,
        );
        let drawn = targets.color.iter().flatten().map(|target| target.view);
        // A depth target only read is not drawn to: the pass may sample it.
        let depth = targets.depth.as_ref().filter(|target| !target.read_only());
        let drawn = drawn.chain(depth.map(|target| target.view));
        let full = self.shared().errors.full();
        let parts = drawn.map(|view| view.part(true));
        let check = crate::gpu::usage_check::Pass::new(targets.label, parts, full);
        let occlusion = visibility.map(|(_, count)| (count, Vec::new(), None));
        let read_only = targets
            .depth
            .as_ref()
            .map(|depth| depth.read_only_aspects())
            .filter(|aspects| aspects.contains(&true));
        // A destroyed target makes the commands invalid; the pass still begins, never submitted.
        let colors = targets.color.iter().flatten();
        let views = colors.flat_map(|color| [Some(color.view), color.resolve_target]);
        let views = views
            .flatten()
            .chain(targets.depth.as_ref().map(|depth| depth.view));
        for view in views {
            self.named(view.texture().life(), || "a texture drawn to".into());
        }
        let shared = self.shared().clone();
        RenderPass(
            pass,
            &mut self.fresh,
            Drawn::labelled(targets.label),
            check,
            occlusion,
            read_only,
            shared,
            &mut self.invalid,
            &mut self.uses,
        )
    }

    #[inline]
    pub fn begin_compute_pass(&mut self, desc: &ComputePassDescriptor<'_>) -> ComputePass<'_> {
        let times = desc.timestamp_writes.as_ref().and_then(|times| {
            Some(metal::Timestamps {
                samples: times.query_set.counters()?,
                begin: times.beginning_of_pass_write_index,
                end: times.end_of_pass_write_index,
            })
        });
        #[cfg(feature = "unwritten-check")]
        super::unwritten::pass(desc.label);
        self.blit = None;
        let pass = metal::ComputePass::begin(&self.raw, desc.label, times);
        crate::gpu::totals::compute_pass();
        let shared = self.shared().clone();
        ComputePass(
            pass,
            &mut self.fresh,
            shared,
            &mut self.invalid,
            &mut self.uses,
        )
    }

    pub fn copy_buffer_to_buffer(
        &mut self,
        from: &Buffer,
        from_at: u64,
        to: &Buffer,
        to_at: u64,
        size: impl Into<Option<u64>>,
    ) {
        let size = size.into().unwrap_or(from.size() - from_at) as usize;
        if size == 0
            || !self.named(from.life(), || from.name())
            || !self.named(to.life(), || to.name())
        {
            return;
        }
        unsafe {
            self.blit()
                .copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    from.raw(),
                    from_at as usize,
                    to.raw(),
                    to_at as usize,
                    size,
                )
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
            let why = format!("copy_buffer_to_texture: {why}");
            return self.open.0.errors.recording(&mut self.invalid, why);
        }
        #[cfg(feature = "unwritten-check")]
        super::unwritten::written(to.texture.raw());
        self.fresh.add(to.texture, first_of_copy(&to, size));
        let image = Image::new(to.texture, to.aspect, from.layout, size);
        let blit = self.blit();
        copy_extent(&to, size, &image, |to| {
            blit.buffer_to_texture(from.buffer.raw(), from.layout.offset as usize, &to)
        });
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
            let why = format!("copy_texture_to_buffer: {why}");
            return self.open.0.errors.recording(&mut self.invalid, why);
        }
        self.fresh.add(from.texture, First::Use);
        let image = Image::new(from.texture, from.aspect, to.layout, size);
        let blit = self.blit();
        copy_extent(&from, size, &image, |from| {
            blit.texture_to_buffer(&from, to.buffer.raw(), to.layout.offset as usize)
        });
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
        #[cfg(feature = "unwritten-check")]
        {
            super::unwritten::pass(Some("a copy"));
            super::unwritten::read(from.texture.raw(), "read by");
            super::unwritten::written(to.texture.raw());
        }
        self.fresh.add(from.texture, First::Use);
        self.fresh.add(to.texture, first_of_copy(&to, size));
        self.blit().texture_to_texture(&from, &to, size);
    }

    /// Fill with zeros, to the end if there is no size.
    pub fn clear_buffer(&mut self, buffer: &Buffer, at: u64, size: Option<u64>) {
        let size = size.unwrap_or(buffer.size() - at) as usize;
        if !self.named(buffer.life(), || buffer.name()) {
            return;
        }
        let range = NSRange::new(at as usize, size);
        self.blit().fillBuffer_range_value(buffer.raw(), range, 0);
    }

    pub fn push_debug_group(&mut self, label: &str) {
        self.raw().pushDebugGroup(&NSString::from_str(label));
    }

    pub fn pop_debug_group(&mut self) {
        self.raw().popDebugGroup();
    }

    pub fn resolve_query_set(
        &mut self,
        set: &QuerySet,
        queries: Range<u32>,
        to: &Buffer,
        to_at: u64,
    ) {
        if !self.named(to.life(), || to.name()) {
            return;
        }
        #[allow(unused_unsafe)]
        let count = match &*set.0 {
            Samples::Counters(samples) => (unsafe { samples.sampleCount() }) as u64,
            Samples::Visibility(_, count) => *count as u64,
            Samples::Zeros(buffer) => buffer.length() as u64 / 8,
        };
        // WebGPU's rules, past which Metal reads or writes outside the buffers.
        let (start, end) = (queries.start as u64, queries.end as u64);
        if start > end
            || end > count
            || !crate::gpu::device_errors::fits(to_at, 8 * (end - start), to.size())
        {
            let why = format!(
                "resolve_query_set: queries {start}..{end} of {count}, to {} at {to_at}",
                to.name()
            );
            return self.open.0.errors.recording(&mut self.invalid, why);
        }
        match &*set.0 {
            Samples::Counters(samples) => unsafe {
                self.blit()
                    .resolveCounters_inRange_destinationBuffer_destinationOffset(
                        samples,
                        NSRange::new(queries.start as usize, queries.len()),
                        to.raw(),
                        to_at as usize,
                    )
            },
            Samples::Visibility(buffer, _) | Samples::Zeros(buffer) => unsafe {
                self.blit()
                    .copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        buffer,
                        8 * queries.start as usize,
                        to.raw(),
                        to_at as usize,
                        8 * queries.len(),
                    )
            },
        }
    }
}

impl RenderPass<'_> {
    #[inline(always)]
    pub fn set_bind_group<'a>(
        &mut self,
        index: u32,
        group: impl Into<Option<&'a BindGroup>>,
        offsets: &[u32],
    ) {
        if let Some(group) = group.into() {
            for life in group.3.iter() {
                let errors = &self.6.errors;
                if !errors.uses(&mut *self.7, &mut *self.8, life, || group.name()) {
                    return;
                }
            }
            #[cfg(feature = "unwritten-check")]
            super::unwritten::group(group);
            if let (Some(check), Some(shown)) = (&self.3, &group.2) {
                let (label, parts) = &**shown;
                if let Err(why) = check.bind(index, label.as_deref(), parts) {
                    if !check.full() {
                        crate::gpu::limit_check::enforce(|| Err(why));
                    } else {
                        return self.6.errors.recording(&mut *self.7, why);
                    }
                }
            }
            self.1.add_group(&group.1);
            self.0.set_bind_group(index, &group.0, offsets);
        }
    }

    #[inline(always)]
    pub fn set_pipeline(&mut self, pipeline: &RenderPipeline) {
        if !pipeline.0.is_built() {
            return self.6.errors.unbuilt(&mut *self.7);
        }
        if let Some(aspects) = self.5 {
            let writes = pipeline.0.built().writes;
            if let Some(message) = crate::gpu::targets::writes_read_only(aspects, writes) {
                return self.6.errors.recording(&mut *self.7, message);
            }
        }
        self.0.set_pipeline(&pipeline.0);
    }

    /// A command names `buffer` (`DeviceErrors::uses`): whether it may be recorded.
    #[inline(always)]
    fn named(&mut self, buffer: &Buffer) -> bool {
        let errors = &self.6.errors;
        errors.uses(&mut *self.7, &mut *self.8, buffer.life(), || buffer.name())
    }

    #[inline(always)]
    pub fn set_vertex_buffer(&mut self, slot: u32, part: BufferSlice<'_>) {
        if !self.named(part.buffer) {
            return;
        }
        self.0
            .set_vertex_buffer(slot, part.buffer.raw(), part.offset);
    }

    #[inline(always)]
    pub fn set_index_buffer(&mut self, part: BufferSlice<'_>, format: IndexFormat) {
        if !self.named(part.buffer) {
            return;
        }
        self.0
            .set_index_buffer(part.buffer.raw(), part.offset, format);
    }

    #[inline(always)]
    pub fn set_viewport(&mut self, x: f32, y: f32, w: f32, h: f32, near: f32, far: f32) {
        self.0.set_viewport(x, y, w, h, near, far);
    }

    #[inline(always)]
    pub fn set_stencil_reference(&mut self, reference: u32) {
        self.0.set_stencil_reference(reference);
    }

    /// Whether anything passes the depth and stencil tests until `end_occlusion_query`, into
    /// query `index` of the set the pass began with: 0 or not. A query running, one begun before
    /// in the pass, one past the set or a set of timestamps are WebGPU's validation errors, and
    /// are not recorded.
    pub fn begin_occlusion_query(&mut self, index: u32) {
        let Some((count, begun, running)) = &mut self.4 else {
            return;
        };
        if running.is_some() || index >= *count || begun.contains(&index) {
            return;
        }
        begun.push(index);
        *running = Some(index);
        self.0.visibility(Some(index));
    }

    pub fn end_occlusion_query(&mut self) {
        if let Some((_, _, running)) = &mut self.4 {
            if running.take().is_some() {
                self.0.visibility(None);
            }
        }
    }

    #[inline(always)]
    pub fn set_blend_constant(&mut self, color: crate::gpu::Color) {
        self.0.set_blend_constant(color);
    }

    #[inline(always)]
    pub fn set_scissor_rect(&mut self, x: u32, y: u32, w: u32, h: u32) {
        self.0.set_scissor_rect(x, y, w, h);
    }

    #[inline(always)]
    pub fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        // Invalid (`DeviceErrors::unbuilt`): there may be no pipeline to draw with.
        if self.7.is_set() {
            return;
        }
        self.2.draw(&vertices, &instances);
        self.0.draw(vertices, instances);
    }

    #[inline(always)]
    pub fn draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>) {
        // Invalid (`DeviceErrors::unbuilt`): there may be no pipeline to draw with.
        if self.7.is_set() {
            return;
        }
        self.2.draw(&indices, &instances);
        self.0.draw_indexed(indices, base_vertex, instances);
    }

    #[inline(always)]
    pub fn draw_indirect(&mut self, arguments: &Buffer, at: u64) {
        // Invalid (`DeviceErrors::unbuilt`): there may be no pipeline to draw with.
        if self.7.is_set() {
            return;
        }
        if !self.named(arguments) {
            return;
        }
        self.2.indirect();
        self.0.draw_indirect(arguments.raw(), at);
    }

    #[inline(always)]
    pub fn draw_indexed_indirect(&mut self, arguments: &Buffer, at: u64) {
        // Invalid (`DeviceErrors::unbuilt`): there may be no pipeline to draw with.
        if self.7.is_set() {
            return;
        }
        if !self.named(arguments) {
            return;
        }
        self.2.indirect();
        self.0.draw_indexed_indirect(arguments.raw(), at);
    }

    pub fn multi_draw_indirect(&mut self, arguments: &Buffer, at: u64, count: u32) {
        // Invalid (`DeviceErrors::unbuilt`): there may be no pipeline to draw with.
        if self.7.is_set() {
            return;
        }
        if !self.named(arguments) {
            return;
        }
        self.2.indirect();
        for draw in 0..u64::from(count) {
            self.0.draw_indirect(arguments.raw(), at + draw * 16);
        }
    }

    pub fn multi_draw_indexed_indirect(&mut self, arguments: &Buffer, at: u64, count: u32) {
        // Invalid (`DeviceErrors::unbuilt`): there may be no pipeline to draw with.
        if self.7.is_set() {
            return;
        }
        if !self.named(arguments) {
            return;
        }
        self.2.indirect();
        for draw in 0..u64::from(count) {
            self.0
                .draw_indexed_indirect(arguments.raw(), at + draw * 20);
        }
    }

    /// Needs `Features::MULTI_DRAW_INDIRECT_COUNT`, which this backend does not have.
    pub fn multi_draw_indirect_count(&mut self, _: &Buffer, _: u64, _: &Buffer, _: u64, _: u32) {
        // Without the feature (`DeviceErrors::lacks`): a recording error with `Validation::Full`.
        let why = "multi_draw_indirect_count: this backend has no counted draws";
        self.6.errors.lacks(&mut *self.7, why);
    }

    /// As above.
    pub fn multi_draw_indexed_indirect_count(
        &mut self,
        _: &Buffer,
        _: u64,
        _: &Buffer,
        _: u64,
        _: u32,
    ) {
        // Without the feature (`DeviceErrors::lacks`): a recording error with `Validation::Full`.
        let why = "multi_draw_indirect_count: this backend has no counted draws";
        self.6.errors.lacks(&mut *self.7, why);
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
            for life in group.3.iter() {
                let errors = &self.2.errors;
                if !errors.uses(&mut *self.3, &mut *self.4, life, || group.name()) {
                    return;
                }
            }
            #[cfg(feature = "unwritten-check")]
            super::unwritten::group(group);
            self.1.add_group(&group.1);
            self.0.set_bind_group(index, &group.0, offsets);
        }
    }

    #[inline(always)]
    pub fn set_pipeline(&mut self, pipeline: &ComputePipeline) {
        if !pipeline.0.is_built() {
            return self.2.errors.unbuilt(&mut *self.3);
        }
        self.0.set_pipeline(&pipeline.0);
    }

    #[inline(always)]
    pub fn dispatch_workgroups(&mut self, x: u32, y: u32, z: u32) {
        // Invalid (`DeviceErrors::unbuilt`): there may be no pipeline to draw with.
        if self.3.is_set() {
            return;
        }
        self.0.dispatch_workgroups(x, y, z);
    }

    #[inline(always)]
    pub fn dispatch_workgroups_indirect(&mut self, arguments: &Buffer, at: u64) {
        // Invalid (`DeviceErrors::unbuilt`): there may be no pipeline to draw with.
        if self.3.is_set() {
            return;
        }
        let errors = &self.2.errors;
        let name = || arguments.name();
        if !errors.uses(&mut *self.3, &mut *self.4, arguments.life(), name) {
            return;
        }
        self.0.dispatch_workgroups_indirect(arguments.raw(), at);
    }
}

/// What a pass does to a depth target as a whole: it loads it if its depth or its stencil loads,
/// clears it if all of what it has clears, and keeps it if either is stored.
fn depth_and_stencil(target: &DepthTarget<'_>) -> (LoadOp<f32>, StoreOp) {
    let format = target.view.texture().format();
    let (depth_load, depth_store) = target.depth_ops();
    let (stencil_load, stencil_store) = target.stencil_ops();
    let stencil_load = match stencil_load {
        LoadOp::Clear(_) => LoadOp::Clear(0.0),
        LoadOp::Load => LoadOp::Load,
    };
    match (format.has_depth_aspect(), format.has_stencil_aspect()) {
        (_, false) => (depth_load, depth_store),
        (false, true) => (stencil_load, stencil_store),
        (true, true) => (
            match (depth_load, stencil_load) {
                (LoadOp::Clear(value), LoadOp::Clear(_)) => LoadOp::Clear(value),
                _ => LoadOp::Load,
            },
            match (depth_store, stencil_store) {
                (StoreOp::Discard, StoreOp::Discard) => StoreOp::Discard,
                _ => StoreOp::Store,
            },
        ),
    }
}
