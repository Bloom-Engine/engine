//! Recording: the encoder and its passes.
//!
//! What a pass binds is set on the command list when a draw or a dispatch needs it: a bind
//! group set before its pipeline waits for the pipeline's root signature, and a new root
//! signature binds every group again.
//!
//! naga's constants (first vertex, first instance) are the root signature's first parameter,
//! set before a draw whose values differ from the last. For an indirect draw they come from
//! the arguments (`indirect.rs`).

use super::core::{Com, Core, Kept};
use super::counts::Counted;
use super::device::{Open, Shared};
use super::indirect;
use super::objects::{Group, Root, Signature, SPECIAL};
use super::recorder::{self, write_barriers, List, Recorded, Recorder};
use super::texture;
use super::{BindGroup, Buffer, BufferSlice, ComputePipeline, Device, RenderPipeline};
use crate::gpu::targets::{LoadOp, RenderTargets};
use crate::gpu::{CommandEncoderDescriptor, Extent3d, IndexFormat, QuerySetDescriptor};
use crate::gpu::{ComputePassDescriptor, TexelCopyBufferInfo, TexelCopyTextureInfo};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;
use windows::core::Interface;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R32_UINT};

const MAX_GROUPS: usize = 8;
/// Root descriptors one group may have: every dynamic buffer a layout may have, 8 uniform and
/// 4 storage (`max_dynamic_*_buffers_per_pipeline_layout`, `adapter.rs`), in one group.
const MAX_ROOTS: usize = 12;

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
        write!(f, "Recorded")
    }
}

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

static PASSES: AtomicU64 = AtomicU64::new(1);

#[derive(Debug)]
pub struct RawQuerySet(
    pub Com<ID3D12QueryHeap>,
    /// Of occlusion queries: which a recorded pass has written.
    Option<crate::gpu::queries::Written>,
);

/// Timestamps or occlusion queries, one query each.
#[derive(Clone, Debug)]
pub struct QuerySet(Kept<RawQuerySet>);

impl QuerySet {
    /// WebGPU's `destroy`. Marks nothing and frees nothing early, with or without
    /// `Validation::Full`: the queries go with the last handle, after the work that writes them.
    /// A layer keeps the handle and refuses later use itself.
    pub fn destroy(&self) {}
}

fn stamp(list: &List, set: &QuerySet, index: u32) {
    unsafe { list.EndQuery(&set.0 .0 .0, D3D12_QUERY_TYPE_TIMESTAMP, index) };
}

/// A bind group as a pass sets it: what the list is given for it.
#[derive(Clone, Copy)]
struct Bound {
    table: D3D12_GPU_DESCRIPTOR_HANDLE,
    roots: [(u64, Root); MAX_ROOTS],
    count: u8,
}

/// What both kinds of pass bind.
struct Bindings {
    /// The address of the root signature the list was last given, only compared: an address
    /// and not a pointer, so a pass is `Send` (the pass keeps that signature in `pipeline`, so
    /// the address is not another's while it is compared).
    signature: usize,
    groups: [Option<Bound>; MAX_GROUPS],
    /// Groups to give the list before the next draw or dispatch.
    dirty: u8,
}

impl Bindings {
    fn new() -> Self {
        Self {
            signature: 0,
            groups: [None; MAX_GROUPS],
            dirty: 0,
        }
    }

    fn set(&mut self, index: u32, group: &Group, offsets: &[u32]) {
        let mut bound = Bound {
            table: group.table,
            roots: [(0, Root::Cbv); MAX_ROOTS],
            count: group.roots.len() as u8,
        };
        for (at, ((address, (_, kind)), offset)) in group
            .roots
            .iter()
            .zip(&group.layout.roots)
            .zip(offsets.iter().chain(std::iter::repeat(&0)))
            .enumerate()
        {
            bound.roots[at] = (address + *offset as u64, *kind);
        }
        self.groups[index as usize] = Some(bound);
        self.dirty |= 1 << index;
    }

    /// A pipeline of `signature`: true if it is another root signature, which the list is
    /// to be given; every group is given again.
    fn signature(&mut self, signature: &Arc<Signature>) -> bool {
        let new = Arc::as_ptr(signature) as usize;
        if new == self.signature {
            return false;
        }
        self.signature = new;
        self.dirty = u8::MAX;
        true
    }

    /// Gives the list the dirty groups: `table` and `root` set one parameter.
    fn flush(
        &mut self,
        signature: &Signature,
        mut table: impl FnMut(u32, D3D12_GPU_DESCRIPTOR_HANDLE),
        mut root: impl FnMut(u32, u64, Root),
    ) {
        if self.dirty == 0 {
            return;
        }
        for (index, params) in signature.groups.iter().enumerate() {
            if self.dirty & (1 << index) == 0 {
                continue;
            }
            let Some(bound) = &self.groups[index] else {
                continue;
            };
            if let Some(param) = params.table {
                table(param, bound.table);
            }
            for (param, (address, kind)) in params
                .roots
                .iter()
                .zip(&bound.roots[..bound.count as usize])
            {
                root(*param, *address, *kind);
            }
        }
        self.dirty = 0;
    }
}

pub struct RenderPass<'encoder> {
    recorder: &'encoder mut Recorder,
    number: u64,
    stamp: Option<(QuerySet, u32)>,
    bindings: Bindings,
    pipeline: Option<Arc<Signature>>,
    /// naga's first vertex and first instance as the list has them.
    constants: Option<[u32; 2]>,
    strides: [u32; 16],
    vertex: [D3D12_VERTEX_BUFFER_VIEW; 16],
    /// Slots whose view the list is to be given.
    vertex_dirty: u16,
    signatures: Arc<Core>,
    /// The buffer last counted as read by the pass (`recorder::hazard`).
    read: usize,
    /// What it draws to, while the checks are on (gpu/usage_check.rs).
    check: Option<crate::gpu::usage_check::Pass>,
    /// Multisampled targets to resolve when the pass has ended.
    resolves: Vec<Resolve>,
    /// It has a stencil target.
    stencil: bool,
    /// Its occlusion queries: the set, the queries begun, and the one running.
    occlusion: Option<(QuerySet, Vec<u32>, Option<u32>)>,
    /// The blend constant has been set in the pass: the list may carry another pass's.
    blend_constant: bool,
    /// A depth target it only reads: a bind group that shows it moves both to GENERIC_READ
    /// (`set_bind_group`).
    read_only: Option<crate::gpu::usage_check::Part>,
    /// The aspects of its depth target it holds read-only, and where to report a pipeline that
    /// writes one (`set_pipeline`).
    read_only_aspects: Option<[bool; 2]>,
    /// Where its validation errors go (`DeviceErrors::recording`).
    shared: Arc<Shared>,
}

/// A multisampled target and where it is resolved to.
struct Resolve {
    from: Part,
    to: Part,
    format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
}

/// A texture, a mip of it and its layers.
type Part = (super::Texture, Arc<recorder::ImageState>, u32, Range<u32>);

impl Resolve {
    fn new(from: &super::TextureView, to: &super::TextureView) -> Self {
        let part = |view: &super::TextureView| {
            let raw = view.raw();
            let texture = view.texture().clone();
            (
                texture,
                view.state().clone(),
                raw.mips.start,
                raw.layers.clone(),
            )
        };
        Self {
            from: part(from),
            to: part(to),
            format: super::convert::format(to.raw().format),
        }
    }

    /// After the pass: the samples averaged into the target, by `ResolveSubresource`, a layer at a
    /// time.
    fn record(&self, recorder: &mut Recorder) {
        let ((from, from_state, from_mip, from_layers), (to, to_state, to_mip, to_layers)) =
            (&self.from, &self.to);
        let from_mips = *from_mip..*from_mip + 1;
        recorder.require(
            from_state,
            from_mips,
            from_layers.clone(),
            recorder::RESOLVE_FROM,
        );
        let to_mips = *to_mip..*to_mip + 1;
        recorder.require(to_state, to_mips, to_layers.clone(), recorder::RESOLVE_TO);
        let (from_resource, to_resource) = (from.resource(), to.resource());
        let list = recorder.flush_for(&[(id(from_resource), false), (id(to_resource), true)]);
        for (from_layer, to_layer) in from_layers.clone().zip(to_layers.clone()) {
            let source = super::copies::subresource(from, *from_mip, from_layer, false);
            let target = super::copies::subresource(to, *to_mip, to_layer, false);
            unsafe {
                list.ResolveSubresource(to_resource, target, from_resource, source, self.format)
            };
        }
    }
}

pub struct ComputePass<'encoder> {
    list: List,
    recorder: &'encoder mut Recorder,
    groups: [Option<Kept<Counted<Group>>>; MAX_GROUPS],
    bindings: Bindings,
    pipeline: Option<Arc<Signature>>,
    /// naga's constants as the list has them: `num_workgroups` of an indirect dispatch reads
    /// 0, as on wgpu without its indirect validation.
    constants: Option<[u32; 3]>,
    stamp: Option<(QuerySet, u32)>,
    /// What the next dispatch uses (`recorder::hazard`).
    uses: Vec<recorder::Use>,
    /// Where its validation errors go (`DeviceErrors::unbuilt`).
    shared: Arc<Shared>,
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
        let heap = D3D12_QUERY_HEAP_DESC {
            Type: match occlusion {
                true => D3D12_QUERY_HEAP_TYPE_OCCLUSION,
                false => D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
            },
            Count: desc.count,
            NodeMask: 0,
        };
        let mut raw: Option<ID3D12QueryHeap> = None;
        super::core::must(
            unsafe { core.raw.CreateQueryHeap(&heap, &mut raw) },
            "a query heap",
        );
        let written = occlusion.then(|| crate::gpu::queries::Written::new(desc.count));
        QuerySet(Kept::new(
            core,
            RawQuerySet(Com(raw.expect("made")), written),
        ))
    }
}

impl CommandEncoder {
    /// A command names `life` (`DeviceErrors::uses`): whether it may be recorded.
    fn named(&mut self, life: &crate::gpu::life::Life, what: impl FnOnce() -> String) -> bool {
        let errors = &self.shared.errors;
        let recorder = self
            .recorder
            .as_mut()
            .expect("gpu: an encoder not finished");
        errors.uses(&mut recorder.invalid, &mut recorder.lives, life, what)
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
        // A destroyed or invalid target: an error, and the commands are not submitted (under
        // `Full`); the pass is recorded all the same, as on Metal.
        for color in targets.color.iter().flatten() {
            self.named(color.view.texture().life(), || "a texture drawn to".into());
            if let Some(to) = color.resolve_target {
                self.named(to.texture().life(), || "a texture resolved to".into());
            }
        }
        if let Some(depth) = &targets.depth {
            self.named(depth.view.texture().life(), || "a depth texture".into());
        }
        let core = self.shared.core.clone();
        let recorder = self
            .recorder
            .as_mut()
            .expect("gpu: an encoder not finished");
        let mut extent = (0, 0);
        let full = self.shared.errors.full();
        let checking = full || crate::gpu::limit_check::on();
        let mut parts = Vec::new();
        let mut colors = Vec::with_capacity(targets.color.len());
        let mut clears = Vec::new();
        let mut resolves = Vec::new();
        for color in targets.color.iter().flatten() {
            if let Some(to) = color.resolve_target {
                resolves.push(Resolve::new(color.view, to));
            }
            let raw = color.view.raw();
            // A clear a float cannot carry: the integers themselves, through the view for
            // unordered access, before the target becomes one to draw to.
            let exact = match color.load {
                LoadOp::Clear(c) => texture::exact_clear(raw, c),
                LoadOp::Load => None,
            };
            if let (Some(words), Some((slot, range))) = (exact, raw.clear.as_ref()) {
                recorder.require(
                    color.view.state(),
                    raw.mips.start..raw.mips.start + 1,
                    raw.layers.clone(),
                    recorder::STORAGE,
                );
                let resource = color.view.texture().resource();
                let list = recorder.flush_for(&[(id(resource), true)]);
                unsafe {
                    list.ClearUnorderedAccessViewUint(
                        core.gpu_heap.gpu(range.start),
                        slot.handle,
                        resource,
                        &words,
                        &[],
                    )
                };
            }
            recorder.require(
                color.view.state(),
                raw.mips.start..raw.mips.start + 1,
                raw.layers.clone(),
                recorder::COLOR,
            );
            if checking {
                parts.push(crate::gpu::usage_check::Part {
                    texture: std::sync::Arc::as_ptr(color.view.state()) as usize,
                    mips: raw.mips.start..raw.mips.start + 1,
                    layers: raw.layers.clone(),
                });
            }
            extent = (raw.width, raw.height);
            let handle = raw
                .rtv
                .expect("gpu: a view to draw to of a texture without the usage");
            colors.push(handle.handle);
            if let (LoadOp::Clear(c), None) = (color.load, exact) {
                clears.push((
                    handle.handle,
                    [c.r as f32, c.g as f32, c.b as f32, c.a as f32],
                ));
            }
        }
        let mut read_only = None;
        let depth = targets.depth.as_ref().map(|depth| {
            let raw = depth.view.raw();
            // Tested against, not written: DEPTH_STENCIL_READ, or GENERIC_READ if a bind group of
            // the pass samples it (`set_bind_group`).
            let all_read = depth.read_only();
            let layout = match all_read {
                true => recorder::DEPTH_READ,
                false => recorder::DEPTH,
            };
            recorder.require(
                depth.view.state(),
                raw.mips.start..raw.mips.start + 1,
                raw.layers.clone(),
                layout,
            );
            let part = crate::gpu::usage_check::Part {
                texture: std::sync::Arc::as_ptr(depth.view.state()) as usize,
                mips: raw.mips.start..raw.mips.start + 1,
                layers: raw.layers.clone(),
            };
            if all_read {
                read_only = Some(part);
            } else if checking {
                parts.push(part);
            }
            extent = (raw.width, raw.height);
            let depth_read = depth.depth_read_only && raw.format.has_depth_aspect();
            let stencil_read = depth.stencil_read_only && raw.format.has_stencil_aspect();
            let handle = match depth.view.read_only_dsv(depth_read, stencil_read) {
                Some(handle) => handle,
                None => {
                    raw.dsv
                        .expect("gpu: a depth view of a texture without the usage")
                        .handle
                }
            };
            // A clear of the depth, of the stencil, or both, in one call; the stencil's follows
            // the depth's unless said (`DepthTarget::stencil_ops`).
            let mut flags = D3D12_CLEAR_FLAGS(0);
            let (mut value, mut stencil_value) = (0.0, 0);
            if let (true, (LoadOp::Clear(depth), _)) =
                (raw.format.has_depth_aspect(), depth.depth_ops())
            {
                flags |= D3D12_CLEAR_FLAG_DEPTH;
                value = depth;
            }
            let stencil = raw.format.has_stencil_aspect();
            if let (true, (LoadOp::Clear(clear), _)) = (stencil, depth.stencil_ops()) {
                flags |= D3D12_CLEAR_FLAG_STENCIL;
                stencil_value = clear as u8;
            }
            (handle, flags, value, stencil_value, stencil)
        });
        recorder.begin_pass();
        let tape = &mut recorder.tape;
        let stamp = targets.timestamps.as_ref().and_then(|t| {
            if let Some(index) = t.beginning_of_pass_write_index {
                tape.stamp(&t.query_set.0 .0 .0, index);
            }
            t.end_of_pass_write_index
                .map(|index| (t.query_set.clone(), index))
        });
        tape.targets(&colors, depth.as_ref().map(|(handle, ..)| *handle));
        let stencil = depth.as_ref().is_some_and(|(.., stencil)| *stencil);
        if stencil {
            // The list may carry another pass's: 0 at first, as WebGPU's.
            tape.stencil_reference(0);
        }
        for (handle, value) in &clears {
            tape.clear_color(*handle, *value);
        }
        if let Some((handle, flags, value, stencil_value, _)) = depth {
            if flags.0 != 0 {
                tape.clear_depth(handle, flags, value, stencil_value);
            }
        }
        let (width, height) = extent;
        tape.viewport(D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: width as f32,
            Height: height as f32,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        });
        tape.scissor(RECT {
            left: 0,
            top: 0,
            right: width as i32,
            bottom: height as i32,
        });
        RenderPass {
            check: crate::gpu::usage_check::Pass::new(targets.label, parts, full),
            resolves,
            stencil,
            recorder,
            number: PASSES.fetch_add(1, Relaxed),
            stamp,
            bindings: Bindings::new(),
            pipeline: None,
            constants: None,
            strides: [0; 16],
            vertex: [D3D12_VERTEX_BUFFER_VIEW::default(); 16],
            vertex_dirty: 0,
            signatures: core,
            read: 0,
            occlusion: None,
            blend_constant: false,
            read_only,
            read_only_aspects: targets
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
        let recorder = self
            .recorder
            .as_mut()
            .expect("gpu: an encoder not finished");
        let list = recorder.commands().clone();
        let stamp = desc.timestamp_writes.as_ref().and_then(|t| {
            if let Some(index) = t.beginning_of_pass_write_index {
                stamp(&list, t.query_set, index);
            }
            t.end_of_pass_write_index
                .map(|index| (t.query_set.clone(), index))
        });
        ComputePass {
            list,
            recorder,
            groups: [const { None }; MAX_GROUPS],
            bindings: Bindings::new(),
            pipeline: None,
            constants: None,
            stamp,
            uses: Vec::new(),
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
        if size == 0 {
            return;
        }
        if !self.named(from.life(), || from.name()) || !self.named(to.life(), || to.name()) {
            return;
        }
        let uses = [(id(&from.raw().raw.0), false), (id(&to.raw().raw.0), true)];
        let list = self.recorder().flush_for(&uses);
        unsafe { list.CopyBufferRegion(&to.raw().raw.0, to_at, &from.raw().raw.0, from_at, size) };
    }

    pub fn copy_buffer_to_texture(
        &mut self,
        from: TexelCopyBufferInfo<'_>,
        to: TexelCopyTextureInfo<'_>,
        size: Extent3d,
    ) {
        if !self.named(from.buffer.life(), || from.buffer.name())
            || !self.named(to.texture.life(), || "a texture copied to".into())
        {
            return;
        }
        if let Some(why) = crate::gpu::copy_check::refused(to.texture.format(), to.aspect) {
            let invalid = &mut self.recorder.as_mut().expect("gpu: an encoder").invalid;
            let why = format!("copy_buffer_to_texture: {why}");
            return self.shared.errors.recording(invalid, why);
        }
        let buffer = from.buffer.raw().raw.0.clone();
        self.recorder()
            .buffer_to_texture(&buffer, from.layout, &to, size);
    }

    pub fn copy_texture_to_buffer(
        &mut self,
        from: TexelCopyTextureInfo<'_>,
        to: TexelCopyBufferInfo<'_>,
        size: Extent3d,
    ) {
        if !self.named(from.texture.life(), || "a texture copied from".into())
            || !self.named(to.buffer.life(), || to.buffer.name())
        {
            return;
        }
        if let Some(why) = crate::gpu::copy_check::refused(from.texture.format(), from.aspect) {
            let invalid = &mut self.recorder.as_mut().expect("gpu: an encoder").invalid;
            let why = format!("copy_texture_to_buffer: {why}");
            return self.shared.errors.recording(invalid, why);
        }
        let buffer = to.buffer.raw().raw.0.clone();
        self.recorder()
            .texture_to_buffer(&from, &buffer, to.layout, size);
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
        if size == 0 || !self.named(buffer.life(), || buffer.name()) {
            return;
        }
        let shared = self.shared.clone();
        let zeros = shared.state().zeros_buffer(&shared.core);
        let list = self
            .recorder()
            .flush_for(&[(id(&buffer.raw().raw.0), true)]);
        let mut done = 0;
        while done < size {
            let part = (size - done).min(super::uploads::ZEROS);
            unsafe { list.CopyBufferRegion(&buffer.raw().raw.0, at + done, &zeros, 0, part) };
            done += part;
        }
    }

    pub fn push_debug_group(&mut self, _label: &str) {}

    pub fn pop_debug_group(&mut self) {}

    /// The queries of `range`, 8 bytes each, into `to` from `at`.
    pub fn resolve_query_set(&mut self, set: &QuerySet, range: Range<u32>, to: &Buffer, at: u64) {
        if range.is_empty() || !self.named(to.life(), || to.name()) {
            return;
        }
        // Occlusion queries no pass has written are 0: resolving them is undefined.
        let (ty, runs) = match &set.0 .1 {
            Some(written) => (
                D3D12_QUERY_TYPE_BINARY_OCCLUSION,
                written.runs(range.clone()),
            ),
            None => (D3D12_QUERY_TYPE_TIMESTAMP, vec![(true, range.clone())]),
        };
        for (written, run) in runs {
            let to_at = at + 8 * (run.start - range.start) as u64;
            let count = run.end - run.start;
            if !written {
                self.clear_buffer(to, to_at, Some(8 * count as u64));
                continue;
            }
            let list = self.recorder().flush_for(&[(id(&to.raw().raw.0), true)]);
            unsafe {
                list.ResolveQueryData(&set.0 .0 .0, ty, run.start, count, &to.raw().raw.0, to_at)
            };
        }
    }
}

impl Drop for RenderPass<'_> {
    fn drop(&mut self) {
        if let Some((set, begun, running)) = &self.occlusion {
            if let Some(index) = running {
                self.recorder.tape.occlusion(&set.0 .0 .0, *index, false);
            }
            if let Some(written) = &set.0 .1 {
                written.mark(begun);
            }
        }
        if let Some((set, index)) = &self.stamp {
            self.recorder.tape.stamp(&set.0 .0 .0, *index);
        }
        self.recorder.end_pass();
        for resolve in std::mem::take(&mut self.resolves) {
            resolve.record(self.recorder);
        }
    }
}

impl Drop for ComputePass<'_> {
    fn drop(&mut self) {
        if let Some((set, index)) = &self.stamp {
            stamp(&self.list, set, *index);
        }
    }
}

/// A resource as `recorder::hazard` names it.
#[inline(always)]
fn id(resource: &ID3D12Resource) -> usize {
    resource.as_raw() as usize
}

impl RenderPass<'_> {
    /// The pass reads `buffer` (vertices, indices, arguments).
    #[inline(always)]
    fn reads(&mut self, buffer: usize) {
        if self.read != buffer {
            self.read = buffer;
            self.recorder.pass_uses(&[(buffer, false)]);
        }
    }

    #[inline(always)]
    pub fn set_bind_group<'a>(
        &mut self,
        index: u32,
        group: impl Into<Option<&'a BindGroup>>,
        offsets: &[u32],
    ) {
        let Some(group) = group.into() else {
            return;
        };
        let group: &Group = &group.0;
        if group.pass.load(Relaxed) != self.number {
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
            self.recorder.pass_uses(&group.uses);
            for shown in &group.shown {
                // The depth target the pass only reads, sampled: it and what is shown of it in
                // GENERIC_READ, since a shader may not read in DEPTH_STENCIL_READ. The pass's
                // barriers are written when it ends, so the target goes there before it begins.
                let layout = match &self.read_only {
                    Some(part) if shown.part().meets(part) => recorder::GENERIC_READ,
                    _ => shown.layout,
                };
                if shown.whole {
                    self.recorder.require_whole(&shown.image, layout);
                } else {
                    let (mips, layers) = (shown.mips.clone(), shown.layers.clone());
                    self.recorder.require(&shown.image, mips, layers, layout);
                }
            }
        }
        self.bindings.set(index, group, offsets);
    }

    #[inline(always)]
    pub fn set_pipeline(&mut self, pipeline: &RenderPipeline) {
        let Some(pipeline) = pipeline.0.as_ref() else {
            return self.shared.errors.unbuilt(&mut self.recorder.invalid);
        };
        if let Some(aspects) = self.read_only_aspects {
            if let Some(message) = crate::gpu::targets::writes_read_only(aspects, pipeline.writes) {
                return self
                    .shared
                    .errors
                    .recording(&mut self.recorder.invalid, message);
            }
        }
        let tape = &mut self.recorder.tape;
        tape.pipeline(&pipeline.raw.0, pipeline.topology);
        // Unset until now: WebGPU's 0 at the start of a pass.
        if pipeline.blend_constant && !self.blend_constant {
            self.blend_constant = true;
            tape.blend_factor([0.0; 4]);
        }
        if self.bindings.signature(&pipeline.signature) {
            let signature = &pipeline.signature;
            tape.signature(&signature.raw.0);
            if let Some(param) = signature.samplers {
                tape.table(param, self.signatures.samplers.gpu_start);
            }
            self.constants = None;
            self.pipeline = Some(signature.clone());
        }
        for (slot, stride) in pipeline.strides.iter().enumerate() {
            if self.strides[slot] != *stride {
                self.strides[slot] = *stride;
                self.vertex[slot].StrideInBytes = *stride;
                self.vertex_dirty |= 1 << slot;
            }
        }
    }

    #[inline(always)]
    pub fn set_vertex_buffer(&mut self, slot: u32, part: BufferSlice<'_>) {
        let buffer = part.buffer.raw();
        self.reads(id(&buffer.raw.0));
        let view = &mut self.vertex[slot as usize];
        view.BufferLocation = buffer.address + part.offset;
        view.SizeInBytes = part.size as u32;
        self.vertex_dirty |= 1 << slot;
    }

    #[inline(always)]
    pub fn set_index_buffer(&mut self, part: BufferSlice<'_>, format: IndexFormat) {
        self.reads(id(&part.buffer.raw().raw.0));
        let view = D3D12_INDEX_BUFFER_VIEW {
            BufferLocation: part.buffer.raw().address + part.offset,
            SizeInBytes: part.size as u32,
            Format: match format {
                IndexFormat::Uint16 => DXGI_FORMAT_R16_UINT,
                IndexFormat::Uint32 => DXGI_FORMAT_R32_UINT,
            },
        };
        self.recorder.tape.index(view);
    }

    #[inline(always)]
    pub fn set_viewport(&mut self, x: f32, y: f32, w: f32, h: f32, near: f32, far: f32) {
        let viewport = D3D12_VIEWPORT {
            TopLeftX: x,
            TopLeftY: y,
            Width: w,
            Height: h,
            MinDepth: near,
            MaxDepth: far,
        };
        self.recorder.tape.viewport(viewport);
    }

    /// Counts what passes the depth and stencil tests until `end_occlusion_query`, into query
    /// `index` of the set the pass began with: on Direct3D 12 0 or 1. A query running, one begun
    /// before in the pass, one past the set or a set of timestamps are WebGPU's validation errors,
    /// and are not recorded.
    pub fn begin_occlusion_query(&mut self, index: u32) {
        let Some((set, begun, running)) = &mut self.occlusion else {
            return;
        };
        let count = set.0 .1.as_ref().map_or(0, |written| written.len());
        if running.is_some() || index >= count || begun.contains(&index) {
            return;
        }
        begun.push(index);
        *running = Some(index);
        self.recorder.tape.occlusion(&set.0 .0 .0, index, true);
    }

    pub fn end_occlusion_query(&mut self) {
        let Some((set, _, running)) = &mut self.occlusion else {
            return;
        };
        if let Some(index) = running.take() {
            self.recorder.tape.occlusion(&set.0 .0 .0, index, false);
        }
    }

    /// For the `Constant` blend factors; 0 at first, as WebGPU's.
    #[inline(always)]
    pub fn set_blend_constant(&mut self, color: crate::gpu::Color) {
        self.blend_constant = true;
        let factor = [color.r, color.g, color.b, color.a].map(|v| v as f32);
        self.recorder.tape.blend_factor(factor);
    }

    /// 0 at first, as WebGPU's. Without a stencil target it is not used.
    #[inline(always)]
    pub fn set_stencil_reference(&mut self, reference: u32) {
        if self.stencil {
            self.recorder.tape.stencil_reference(reference);
        }
    }

    #[inline(always)]
    pub fn set_scissor_rect(&mut self, x: u32, y: u32, w: u32, h: u32) {
        let rect = RECT {
            left: x as i32,
            top: y as i32,
            right: (x + w) as i32,
            bottom: (y + h) as i32,
        };
        self.recorder.tape.scissor(rect);
    }

    /// What a draw needs set first: groups, vertex buffers, naga's constants.
    #[inline(always)]
    fn prepare(&mut self, first_vertex: i32, first_instance: u32) {
        let tape = std::cell::RefCell::new(&mut self.recorder.tape);
        if let Some(signature) = &self.pipeline {
            self.bindings.flush(
                signature,
                |param, table| tape.borrow_mut().table(param, table),
                |param, address, kind| tape.borrow_mut().root(param, address, kind),
            );
        }
        let tape = tape.into_inner();
        if self.vertex_dirty != 0 {
            let used = 16 - self.vertex_dirty.leading_zeros() as usize;
            tape.vertex(&self.vertex[..used]);
            self.vertex_dirty = 0;
        }
        let constants = [first_vertex as u32, first_instance];
        if self.constants != Some(constants) {
            self.constants = Some(constants);
            tape.constants([constants[0], constants[1], 0]);
        }
    }

    #[inline(always)]
    pub fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        // Invalid (`DeviceErrors::unbuilt`): there may be no pipeline to draw with.
        if self.recorder.invalid.is_set() {
            return;
        }
        self.prepare(vertices.start as i32, instances.start);
        self.recorder.tape.draw(
            vertices.end - vertices.start,
            instances.end - instances.start,
            vertices.start,
            instances.start,
        );
    }

    #[inline(always)]
    pub fn draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>) {
        // Invalid (`DeviceErrors::unbuilt`): there may be no pipeline to draw with.
        if self.recorder.invalid.is_set() {
            return;
        }
        self.prepare(base_vertex, instances.start);
        self.recorder.tape.draw_indexed(
            indices.end - indices.start,
            instances.end - instances.start,
            indices.start,
            base_vertex,
            instances.start,
        );
    }

    /// `count` draws whose arguments are at `at` in `arguments`, with naga's first vertex
    /// and first instance set per draw: their arguments are rewritten as records first, in
    /// the list before the pass (`indirect.rs`).
    ///
    /// With `counted`, the GPU draws as many as the `u32` there says, `count` at most.
    fn indirect(
        &mut self,
        indexed: bool,
        arguments: &Buffer,
        at: u64,
        count: u32,
        counted: Option<(&Buffer, u64)>,
    ) {
        if count == 0 {
            return;
        }
        self.reads(id(&arguments.raw().raw.0));
        if let Some((buffer, _)) = counted {
            self.reads(id(&buffer.raw().raw.0));
        }
        let counter = counted.map(|(buffer, at)| (&buffer.raw().raw.0 as &ID3D12Resource, at));
        self.prepare(0, 0);
        let core = self.recorder.core.clone();
        // Shaders of 6.8 read where a draw starts from the system: the arguments as they are.
        if core.shader_model.has_start_locations() {
            let signatures = &core.signatures;
            let signature = match indexed {
                true => &signatures.draw_indexed,
                false => &signatures.draw,
            };
            let resource = &arguments.raw().raw.0;
            self.recorder
                .tape
                .indirect(&signature.0, count, resource, at, counter);
            return;
        }
        let Some(pipeline) = self.pipeline.clone() else {
            panic!("gpu: a draw without a pipeline")
        };
        let fixup = core
            .indirect
            .get()
            .expect("gpu: the pipeline that rewrites indirect draws");
        let bytes = u64::from(count) * u64::from(indirect::stride(indexed));
        let (scratch, offset, address) = self.recorder.scratch(bytes);
        let before = self.recorder.before();
        // What wrote the arguments, before the shader reads them. Between the shader and
        // the draws: the pass's barriers, at the end of that list.
        write_barriers(&before, true, &[]);
        let written = arguments.raw().address + at;
        fixup.record(&before, written, address, count, indirect::words(indexed));
        // The pass reads what the shader wrote: not counted, so the pass has a barrier.
        self.recorder.unknown();
        let signature = pipeline.draws(&core.raw, indexed);
        self.recorder
            .tape
            .indirect(&signature.0, count, &scratch.0, offset, counter);
        // The draws set naga's constants.
        self.constants = None;
    }

    #[inline(always)]
    pub fn draw_indirect(&mut self, arguments: &Buffer, at: u64) {
        // Invalid (`DeviceErrors::unbuilt`): there may be no pipeline to draw with.
        if self.recorder.invalid.is_set() {
            return;
        }
        self.indirect(false, arguments, at, 1, None);
    }

    #[inline(always)]
    pub fn draw_indexed_indirect(&mut self, arguments: &Buffer, at: u64) {
        // Invalid (`DeviceErrors::unbuilt`): there may be no pipeline to draw with.
        if self.recorder.invalid.is_set() {
            return;
        }
        self.indirect(true, arguments, at, 1, None);
    }

    #[inline(always)]
    pub fn multi_draw_indirect(&mut self, arguments: &Buffer, at: u64, count: u32) {
        // Invalid (`DeviceErrors::unbuilt`): there may be no pipeline to draw with.
        if self.recorder.invalid.is_set() {
            return;
        }
        self.indirect(false, arguments, at, count, None);
    }

    #[inline(always)]
    pub fn multi_draw_indexed_indirect(&mut self, arguments: &Buffer, at: u64, count: u32) {
        // Invalid (`DeviceErrors::unbuilt`): there may be no pipeline to draw with.
        if self.recorder.invalid.is_set() {
            return;
        }
        self.indirect(true, arguments, at, count, None);
    }

    pub fn multi_draw_indirect_count(
        &mut self,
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
        // Without the feature (`DeviceErrors::lacks`), checked with `Validation::Full` only: Direct3D
        // 12 has counted draws on every device.
        let counted = crate::gpu::Features::MULTI_DRAW_INDIRECT_COUNT;
        if self.shared.errors.full() && !self.shared.features.contains(counted) {
            let why = "multi_draw_indirect_count needs MULTI_DRAW_INDIRECT_COUNT, which the device was not asked for";
            return self.shared.errors.lacks(&mut self.recorder.invalid, why);
        }
        self.indirect(false, arguments, at, max, Some((counter, counter_at)));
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
        // Invalid (`DeviceErrors::unbuilt`): there may be no pipeline to draw with.
        if self.recorder.invalid.is_set() {
            return;
        }
        // Without the feature (`DeviceErrors::lacks`), checked with `Validation::Full` only: Direct3D
        // 12 has counted draws on every device.
        let counted = crate::gpu::Features::MULTI_DRAW_INDIRECT_COUNT;
        if self.shared.errors.full() && !self.shared.features.contains(counted) {
            let why = "multi_draw_indirect_count needs MULTI_DRAW_INDIRECT_COUNT, which the device was not asked for";
            return self.shared.errors.lacks(&mut self.recorder.invalid, why);
        }
        self.indirect(true, arguments, at, max, Some((counter, counter_at)));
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
            self.bindings.set(index, &group.0, offsets);
            self.groups[index as usize] = Some(group.0.clone());
        }
    }

    #[inline(always)]
    pub fn set_pipeline(&mut self, pipeline: &ComputePipeline) {
        let Some(pipeline) = pipeline.0.as_ref() else {
            return self.shared.errors.unbuilt(&mut self.recorder.invalid);
        };
        let list = &self.list;
        unsafe { list.SetPipelineState(&pipeline.raw.0) };
        if self.bindings.signature(&pipeline.signature) {
            let signature = &pipeline.signature;
            unsafe { list.SetComputeRootSignature(&signature.raw.0) };
            if let Some(param) = signature.samplers {
                let heap = self.recorder.core.samplers.gpu_start;
                unsafe { list.SetComputeRootDescriptorTable(param, heap) };
            }
            self.constants = None;
            self.pipeline = Some(signature.clone());
        }
    }

    /// The layouts and the barrier this dispatch needs, and the groups.
    fn before_dispatch(&mut self, workgroups: [u32; 3], arguments: Option<usize>) {
        self.uses.clear();
        for group in self.groups.iter().flatten() {
            for shown in &group.shown {
                let (mips, layers) = (shown.mips.clone(), shown.layers.clone());
                self.recorder
                    .require(&shown.image, mips, layers, shown.layout);
            }
            self.uses.extend_from_slice(&group.uses);
        }
        self.uses.extend(arguments.map(|a| (a, false)));
        self.recorder.flush_for(&self.uses);
        let list = &self.list;
        if let Some(signature) = &self.pipeline {
            self.bindings.flush(
                signature,
                |param, table| unsafe { list.SetComputeRootDescriptorTable(param, table) },
                |param, address, kind| unsafe {
                    match kind {
                        Root::Cbv => list.SetComputeRootConstantBufferView(param, address),
                        Root::Srv => list.SetComputeRootShaderResourceView(param, address),
                        Root::Uav => list.SetComputeRootUnorderedAccessView(param, address),
                    }
                },
            );
        }
        // naga reads `num_workgroups` from its three constants.
        if self.constants != Some(workgroups) {
            self.constants = Some(workgroups);
            unsafe { list.SetComputeRoot32BitConstants(SPECIAL, 3, workgroups.as_ptr().cast(), 0) };
        }
    }

    #[inline(always)]
    pub fn dispatch_workgroups(&mut self, x: u32, y: u32, z: u32) {
        // Invalid (`DeviceErrors::unbuilt`): there may be no pipeline to draw with.
        if self.recorder.invalid.is_set() {
            return;
        }
        self.before_dispatch([x, y, z], None);
        unsafe { self.list.Dispatch(x, y, z) };
    }

    #[inline(always)]
    pub fn dispatch_workgroups_indirect(&mut self, arguments: &Buffer, at: u64) {
        // Invalid (`DeviceErrors::unbuilt`): there may be no pipeline to draw with.
        if self.recorder.invalid.is_set() {
            return;
        }
        self.before_dispatch([0; 3], Some(id(&arguments.raw().raw.0)));
        let signature = &self.recorder.core.signatures.dispatch;
        unsafe {
            self.list
                .ExecuteIndirect(&signature.0, 1, &arguments.raw().raw.0, at, None, 0)
        };
    }
}
