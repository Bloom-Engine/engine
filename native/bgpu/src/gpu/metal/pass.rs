//! Recording a render pass, straight into Metal's encoder.

use super::group::BindGroup;
use super::pipeline::{Built, RenderPipeline};
use super::shader::{direct_buffer, direct_sampler, direct_texture};
use super::shader::{ARRAYS, DYNAMIC, GROUPS, TEXTURES, VERTEX};
use super::{Buffer, CommandBuffer, Kept, Texture};
use crate::gpu::{LoadOp, ShaderStages, StoreOp};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::*;
use std::ops::Range;
use std::ptr::NonNull;

pub struct Target<'a, V> {
    pub texture: &'a Texture,
    pub load: LoadOp<V>,
    pub store: StoreOp,
    /// Where the samples are resolved to when the pass ends.
    pub resolve: Option<&'a Texture>,
}

/// Where a pass writes when it began and when it ended.
pub struct Timestamps<'a> {
    pub samples: &'a ProtocolObject<dyn MTLCounterSampleBuffer>,
    pub begin: Option<u32>,
    pub end: Option<u32>,
}

/// The index Metal wants.
pub fn sample(index: Option<u32>) -> usize {
    // MTLCounterDontSample
    index.map_or(usize::MAX, |index| index as usize)
}

/// Draws into targets until it is dropped. Only what differs from what is set
/// is recorded.
#[derive(Debug)]
pub struct RenderPass {
    encoder: Retained<ProtocolObject<dyn MTLRenderCommandEncoder>>,
    id: u64,
    // Objects of this frame. `Kept` frees none of them before the frame is
    // done on the GPU, so they outlive the pass without being counted.
    pipeline: Option<NonNull<Built>>,
    groups: [Option<NonNull<BindGroup>>; GROUPS],
    index: Option<Index>,
    sizes_changed: bool,
    cull: MTLCullMode,
    winding: MTLWinding,
    fill: MTLTriangleFillMode,
    clip: MTLDepthClipMode,
    depth: *const Built,
    /// It has a stencil target: `set_stencil_reference` has something to set.
    stencil: bool,
}

#[derive(Debug)]
struct Index {
    buffer: NonNull<Buffer>,
    offset: usize,
    ty: MTLIndexType,
    stride: usize,
}

// One thread at a time records a pass, and Metal lets that thread change.
unsafe impl Send for RenderPass {}

impl RenderPass {
    pub fn begin(
        commands: &CommandBuffer,
        label: Option<&str>,
        color: &[Option<Target<'_, crate::gpu::Color>>],
        depth: Option<Target<'_, f32>>,
        stencil: Option<Target<'_, u32>>,
        visibility: Option<&ProtocolObject<dyn MTLBuffer>>,
        timestamps: Option<Timestamps<'_>>,
    ) -> Self {
        let has_stencil = stencil.is_some();
        fn load<V>(load: &LoadOp<V>) -> MTLLoadAction {
            match load {
                LoadOp::Clear(_) => MTLLoadAction::Clear,
                LoadOp::Load => MTLLoadAction::Load,
            }
        }
        fn store(store: StoreOp) -> MTLStoreAction {
            match store {
                StoreOp::Store => MTLStoreAction::Store,
                StoreOp::Discard => MTLStoreAction::DontCare,
            }
        }
        let encoder = objc2::rc::autoreleasepool(|_| {
            let out = MTLRenderPassDescriptor::new();
            for (index, target) in color.iter().enumerate() {
                let Some(target) = target else { continue };
                let to = unsafe { out.colorAttachments().objectAtIndexedSubscript(index) };
                to.setTexture(Some(target.texture));
                to.setLoadAction(load(&target.load));
                match target.resolve {
                    None => to.setStoreAction(store(target.store)),
                    Some(resolve) => {
                        to.setResolveTexture(Some(resolve));
                        to.setStoreAction(match target.store {
                            StoreOp::Store => MTLStoreAction::StoreAndMultisampleResolve,
                            StoreOp::Discard => MTLStoreAction::MultisampleResolve,
                        });
                    }
                }
                if let LoadOp::Clear(color) = target.load {
                    to.setClearColor(MTLClearColor {
                        red: color.r,
                        green: color.g,
                        blue: color.b,
                        alpha: color.a,
                    });
                }
            }
            if let Some(target) = depth {
                let to = out.depthAttachment();
                to.setTexture(Some(target.texture));
                to.setLoadAction(load(&target.load));
                to.setStoreAction(store(target.store));
                if let LoadOp::Clear(depth) = target.load {
                    to.setClearDepth(depth.into());
                }
            }
            if let Some(target) = stencil {
                let to = out.stencilAttachment();
                to.setTexture(Some(target.texture));
                to.setLoadAction(load(&target.load));
                to.setStoreAction(store(target.store));
                if let LoadOp::Clear(value) = target.load {
                    to.setClearStencil(value);
                }
            }
            if let Some(buffer) = visibility {
                out.setVisibilityResultBuffer(Some(buffer));
            }
            if let Some(times) = timestamps {
                let to = out.sampleBufferAttachments();
                unsafe {
                    let to = to.objectAtIndexedSubscript(0);
                    to.setSampleBuffer(Some(times.samples));
                    to.setStartOfVertexSampleIndex(sample(times.begin));
                    to.setEndOfVertexSampleIndex(sample(None));
                    to.setStartOfFragmentSampleIndex(sample(None));
                    to.setEndOfFragmentSampleIndex(sample(times.end));
                }
            }
            let encoder = commands
                .renderCommandEncoderWithDescriptor(&out)
                .expect("gpu: a render encoder");
            if let Some(label) = label {
                encoder.setLabel(Some(&NSString::from_str(label)));
            }
            encoder
        });
        Self {
            encoder,
            id: super::next_pass(),
            pipeline: None,
            groups: [None; GROUPS],
            index: None,
            sizes_changed: false,
            // A new encoder's state.
            cull: MTLCullMode::None,
            winding: MTLWinding::Clockwise,
            fill: MTLTriangleFillMode::Fill,
            clip: MTLDepthClipMode::Clip,
            depth: std::ptr::null(),
            stencil: has_stencil,
        }
    }

    /// Occlusion query `index` of the pass's visibility result buffer from here on, or none.
    #[inline]
    pub fn visibility(&mut self, index: Option<u32>) {
        let (mode, offset) = match index {
            Some(index) => (MTLVisibilityResultMode::Boolean, 8 * index as usize),
            None => (MTLVisibilityResultMode::Disabled, 0),
        };
        self.encoder.setVisibilityResultMode_offset(mode, offset);
    }

    /// For the `Constant` blend factors. A new encoder's is 0, as WebGPU's at the start of a pass.
    #[inline]
    pub fn set_blend_constant(&mut self, color: crate::gpu::Color) {
        let [r, g, b, a] = [color.r, color.g, color.b, color.a].map(|v| v as f32);
        self.encoder.setBlendColorRed_green_blue_alpha(r, g, b, a);
    }

    /// Kept by the encoder across pipelines, 0 at first, as WebGPU's. Without a stencil target
    /// there is nothing it would be compared with.
    #[inline]
    pub fn set_stencil_reference(&mut self, reference: u32) {
        if self.stencil {
            self.encoder.setStencilReferenceValue(reference);
        }
    }

    #[inline]
    pub fn set_pipeline(&mut self, pipeline: &Kept<RenderPipeline>) {
        let built = pipeline.built();
        if self.pipeline == Some(NonNull::from(built)) {
            return;
        }
        self.pipeline = Some(NonNull::from(built));
        self.sizes_changed = true;
        let encoder = &self.encoder;
        encoder.setRenderPipelineState(&built.state);
        if self.cull != built.cull {
            self.cull = built.cull;
            encoder.setCullMode(built.cull);
        }
        if self.winding != built.winding {
            self.winding = built.winding;
            encoder.setFrontFacingWinding(built.winding);
        }
        if self.fill != built.fill {
            self.fill = built.fill;
            encoder.setTriangleFillMode(built.fill);
        }
        if self.clip != built.clip {
            self.clip = built.clip;
            encoder.setDepthClipMode(built.clip);
        }
        if let Some((state, bias)) = &built.depth {
            encoder.setDepthStencilState(Some(state));
            let before = unsafe { self.depth.as_ref() }
                .and_then(|before| before.depth.as_ref())
                .map(|(_, bias)| *bias);
            if before.unwrap_or_default() != *bias {
                encoder.setDepthBias_slopeScale_clamp(
                    bias.constant as f32,
                    bias.slope_scale,
                    bias.clamp,
                );
            }
            self.depth = built;
        }
    }

    #[inline]
    pub fn set_bind_group(&mut self, index: u32, group: &Kept<BindGroup>, offsets: &[u32]) {
        let at = index as usize;
        let pointer = NonNull::<BindGroup>::from(&**group);
        let encoded = group.encoded(at);
        let same = self.groups[at] == Some(pointer);
        if !same {
            self.groups[at] = Some(pointer);
            self.sizes_changed = true;
            group.reside(encoded, self.id, &self.encoder);
            if let Some(arguments) = &encoded.arguments {
                self.set_buffer(encoded.vertex, encoded.fragment, arguments, 0, at);
            }
            let (vertex, fragment) = (ShaderStages::VERTEX, ShaderStages::FRAGMENT);
            for (n, (buffer, offset, stages)) in encoded.buffers.iter().enumerate() {
                let (vertex, fragment) = (stages.contains(vertex), stages.contains(fragment));
                self.set_buffer(vertex, fragment, buffer, *offset, direct_buffer(at, n));
            }
            for (n, (texture, stages)) in encoded.sampled.iter().enumerate() {
                let slot = direct_texture(at, n);
                unsafe {
                    if stages.contains(vertex) {
                        self.encoder.setVertexTexture_atIndex(Some(texture), slot);
                    }
                    if stages.contains(fragment) {
                        self.encoder.setFragmentTexture_atIndex(Some(texture), slot);
                    }
                }
            }
            for (n, (sampler, stages)) in encoded.samplers.iter().enumerate() {
                let slot = direct_sampler(at, n);
                unsafe {
                    if stages.contains(vertex) {
                        self.encoder
                            .setVertexSamplerState_atIndex(Some(sampler), slot);
                    }
                    if stages.contains(fragment) {
                        self.encoder
                            .setFragmentSamplerState_atIndex(Some(sampler), slot);
                    }
                }
            }
            for (n, handles) in encoded.arrays.iter().enumerate() {
                self.set_buffer(
                    encoded.vertex,
                    encoded.fragment,
                    handles,
                    0,
                    ARRAYS + 2 * at + n,
                );
            }
            for (n, texture) in encoded.textures.iter().enumerate() {
                let slot = at * TEXTURES + n;
                unsafe {
                    if encoded.vertex {
                        self.encoder.setVertexTexture_atIndex(Some(texture), slot);
                    }
                    if encoded.fragment {
                        self.encoder.setFragmentTexture_atIndex(Some(texture), slot);
                    }
                }
            }
        }
        if let Some((buffer, offset)) = &encoded.dynamic {
            let offset = offset + offsets[0] as usize;
            if same {
                unsafe {
                    if encoded.vertex {
                        self.encoder
                            .setVertexBufferOffset_atIndex(offset, DYNAMIC + at);
                    }
                    if encoded.fragment {
                        self.encoder
                            .setFragmentBufferOffset_atIndex(offset, DYNAMIC + at);
                    }
                }
            } else {
                self.set_buffer(
                    encoded.vertex,
                    encoded.fragment,
                    buffer,
                    offset,
                    DYNAMIC + at,
                );
            }
        }
    }

    #[inline(always)]
    fn set_buffer(&self, vertex: bool, fragment: bool, buffer: &Buffer, offset: usize, at: usize) {
        unsafe {
            if vertex {
                self.encoder
                    .setVertexBuffer_offset_atIndex(Some(buffer), offset, at);
            }
            if fragment {
                self.encoder
                    .setFragmentBuffer_offset_atIndex(Some(buffer), offset, at);
            }
        }
    }

    #[inline(always)]
    pub fn set_vertex_buffer(&mut self, slot: u32, buffer: &Kept<Buffer>, offset: u64) {
        unsafe {
            self.encoder.setVertexBuffer_offset_atIndex(
                Some(buffer),
                offset as usize,
                VERTEX - slot as usize,
            )
        };
    }

    #[inline(always)]
    pub fn set_index_buffer(
        &mut self,
        buffer: &Kept<Buffer>,
        offset: u64,
        format: crate::gpu::IndexFormat,
    ) {
        let (ty, stride) = match format {
            crate::gpu::IndexFormat::Uint16 => (MTLIndexType::UInt16, 2),
            crate::gpu::IndexFormat::Uint32 => (MTLIndexType::UInt32, 4),
        };
        self.index = Some(Index {
            buffer: NonNull::from(&**buffer),
            offset: offset as usize,
            ty,
            stride,
        });
    }

    pub fn set_viewport(&mut self, x: f32, y: f32, w: f32, h: f32, near: f32, far: f32) {
        self.encoder.setViewport(MTLViewport {
            originX: x.into(),
            originY: y.into(),
            width: w.into(),
            height: h.into(),
            znear: near.into(),
            zfar: far.into(),
        });
    }

    pub fn set_scissor_rect(&mut self, x: u32, y: u32, w: u32, h: u32) {
        self.encoder.setScissorRect(MTLScissorRect {
            x: x as usize,
            y: y as usize,
            width: w as usize,
            height: h as usize,
        });
    }

    /// The pipeline, with everything a draw needs set.
    #[inline(always)]
    fn ready(&mut self) -> &Built {
        let built = unsafe {
            self.pipeline
                .expect("gpu: a draw without a pipeline")
                .as_ref()
        };
        if self.sizes_changed {
            self.sizes_changed = false;
            if !built.vertex_sizes.is_empty() || !built.fragment_sizes.is_empty() {
                self.set_sizes(built);
            }
        }
        built
    }

    fn set_sizes(&self, built: &Built) {
        for (vertex, wanted) in [(true, &built.vertex_sizes), (false, &built.fragment_sizes)] {
            if wanted.is_empty() {
                continue;
            }
            let mut sizes = [0u32; 32];
            for (size, (group, binding)) in sizes.iter_mut().zip(wanted) {
                *size = self.groups[*group as usize]
                    .map_or(0, |group| unsafe { group.as_ref() }.size(*binding));
            }
            let (bytes, length) = (NonNull::from(&sizes).cast(), wanted.len().min(32) * 4);
            let at = super::shader::SIZES;
            unsafe {
                if vertex {
                    self.encoder
                        .setVertexBytes_length_atIndex(bytes, length, at);
                } else {
                    self.encoder
                        .setFragmentBytes_length_atIndex(bytes, length, at);
                }
            }
        }
    }

    #[inline]
    pub fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        if vertices.is_empty() || instances.is_empty() {
            return;
        }
        let primitive = self.ready().primitive;
        unsafe {
            self.encoder
                .drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                    primitive,
                    vertices.start as usize,
                    vertices.len(),
                    instances.len(),
                    instances.start as usize,
                )
        };
    }

    #[inline]
    pub fn draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>) {
        if indices.is_empty() || instances.is_empty() {
            return;
        }
        let primitive = self.ready().primitive;
        let index = self.index.as_ref().expect("gpu: no index buffer");
        unsafe {
            self.encoder.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount_baseVertex_baseInstance(
                primitive,
                indices.len(),
                index.ty,
                index.buffer.as_ref(),
                index.offset + indices.start as usize * index.stride,
                instances.len(),
                base_vertex as isize,
                instances.start as usize,
            )
        };
    }

    #[inline]
    pub fn draw_indirect(&mut self, arguments: &Kept<Buffer>, at: u64) {
        let primitive = self.ready().primitive;
        unsafe {
            self.encoder
                .drawPrimitives_indirectBuffer_indirectBufferOffset(
                    primitive,
                    arguments,
                    at as usize,
                )
        };
    }

    #[inline]
    pub fn draw_indexed_indirect(&mut self, arguments: &Kept<Buffer>, at: u64) {
        let primitive = self.ready().primitive;
        let index = self.index.as_ref().expect("gpu: no index buffer");
        unsafe {
            self.encoder.drawIndexedPrimitives_indexType_indexBuffer_indexBufferOffset_indirectBuffer_indirectBufferOffset(
                primitive,
                index.ty,
                index.buffer.as_ref(),
                index.offset,
                arguments,
                at as usize,
            )
        };
    }
}

impl Drop for RenderPass {
    fn drop(&mut self) {
        self.encoder.endEncoding();
    }
}
