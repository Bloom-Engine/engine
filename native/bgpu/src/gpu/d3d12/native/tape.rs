//! A render pass's commands, kept until the pass ends and played then into the list.
//!
//! A pass's barriers are known only at its end: the layouts of what its bind groups show and
//! the memory they use (`recorder.rs`). They must come before the pass. With the commands kept
//! here, the recorder writes the barriers and then the pass into the list it has open, so a
//! pass needs no command list of its own (a list's end costs the GPU about 1 % of a frame
//! on material-draws and visibility-layered-overdraw, with one list per pass).
//!
//! Objects are kept as their pointers, not counted: nothing is freed while an encoder is
//! open (`Core::open`), and a tape is played before its encoder finishes.

use super::objects::Root;
use std::ffi::c_void;
use windows::core::Interface;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;

/// An object's pointer, borrowed back when played.
#[derive(Clone, Copy)]
struct Raw(*mut c_void);

impl Raw {
    #[inline(always)]
    fn of<T: Interface>(object: &T) -> Self {
        Self(object.as_raw())
    }

    #[inline(always)]
    fn get<T: Interface>(&self) -> &T {
        // SAFETY: made from a live object of type `T` that outlives the tape (above).
        unsafe { T::from_raw_borrowed(&self.0) }.expect("gpu: an object on the tape")
    }
}

enum Op {
    Targets {
        colors: [D3D12_CPU_DESCRIPTOR_HANDLE; 8],
        count: u8,
        depth: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    },
    ClearColor(D3D12_CPU_DESCRIPTOR_HANDLE, [f32; 4]),
    ClearDepth(D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CLEAR_FLAGS, f32, u8),
    StencilReference(u32),
    BlendFactor([f32; 4]),
    Viewport(D3D12_VIEWPORT),
    Scissor(RECT),
    Stamp(Raw, u32),
    /// An occlusion query begun (true) or ended.
    Occlusion(Raw, u32, bool),
    Pipeline(Raw, D3D_PRIMITIVE_TOPOLOGY),
    Signature(Raw),
    Table(u32, D3D12_GPU_DESCRIPTOR_HANDLE),
    Root(u32, u64, Root),
    Index(D3D12_INDEX_BUFFER_VIEW),
    /// The first `count` slots, from `at` in `views`.
    Vertex {
        at: u32,
        count: u8,
    },
    Constants([u32; 3]),
    Draw([u32; 4]),
    DrawIndexed(u32, u32, u32, i32, u32),
    Indirect {
        signature: Raw,
        count: u32,
        arguments: Raw,
        at: u64,
        counter: Option<Raw>,
        counter_at: u64,
    },
}

/// The commands of the render pass being recorded. Kept by the recorder, so its memory is
/// used again by the next pass.
#[derive(Default)]
pub struct Tape {
    ops: Vec<Op>,
    views: Vec<D3D12_VERTEX_BUFFER_VIEW>,
}

// SAFETY: pointers to free-threaded objects, used on the thread that owns the tape.
unsafe impl Send for Tape {}
unsafe impl Sync for Tape {}

impl Tape {
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    pub fn targets(
        &mut self,
        colors: &[D3D12_CPU_DESCRIPTOR_HANDLE],
        depth: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    ) {
        let mut all = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); 8];
        all[..colors.len()].copy_from_slice(colors);
        self.ops.push(Op::Targets {
            colors: all,
            count: colors.len() as u8,
            depth,
        });
    }

    pub fn clear_color(&mut self, handle: D3D12_CPU_DESCRIPTOR_HANDLE, value: [f32; 4]) {
        self.ops.push(Op::ClearColor(handle, value));
    }

    pub fn clear_depth(
        &mut self,
        handle: D3D12_CPU_DESCRIPTOR_HANDLE,
        flags: D3D12_CLEAR_FLAGS,
        value: f32,
        stencil: u8,
    ) {
        self.ops.push(Op::ClearDepth(handle, flags, value, stencil));
    }

    #[inline(always)]
    pub fn stencil_reference(&mut self, reference: u32) {
        self.ops.push(Op::StencilReference(reference));
    }

    #[inline(always)]
    pub fn blend_factor(&mut self, factor: [f32; 4]) {
        self.ops.push(Op::BlendFactor(factor));
    }

    #[inline(always)]
    pub fn viewport(&mut self, viewport: D3D12_VIEWPORT) {
        self.ops.push(Op::Viewport(viewport));
    }

    #[inline(always)]
    pub fn scissor(&mut self, rect: RECT) {
        self.ops.push(Op::Scissor(rect));
    }

    pub fn stamp(&mut self, heap: &ID3D12QueryHeap, index: u32) {
        self.ops.push(Op::Stamp(Raw::of(heap), index));
    }

    pub fn occlusion(&mut self, heap: &ID3D12QueryHeap, index: u32, begin: bool) {
        self.ops.push(Op::Occlusion(Raw::of(heap), index, begin));
    }

    #[inline(always)]
    pub fn pipeline(&mut self, state: &ID3D12PipelineState, topology: D3D_PRIMITIVE_TOPOLOGY) {
        self.ops.push(Op::Pipeline(Raw::of(state), topology));
    }

    #[inline(always)]
    pub fn signature(&mut self, signature: &ID3D12RootSignature) {
        self.ops.push(Op::Signature(Raw::of(signature)));
    }

    #[inline(always)]
    pub fn table(&mut self, param: u32, table: D3D12_GPU_DESCRIPTOR_HANDLE) {
        self.ops.push(Op::Table(param, table));
    }

    #[inline(always)]
    pub fn root(&mut self, param: u32, address: u64, kind: Root) {
        self.ops.push(Op::Root(param, address, kind));
    }

    #[inline(always)]
    pub fn index(&mut self, view: D3D12_INDEX_BUFFER_VIEW) {
        self.ops.push(Op::Index(view));
    }

    #[inline(always)]
    pub fn vertex(&mut self, views: &[D3D12_VERTEX_BUFFER_VIEW]) {
        let at = self.views.len() as u32;
        self.views.extend_from_slice(views);
        self.ops.push(Op::Vertex {
            at,
            count: views.len() as u8,
        });
    }

    #[inline(always)]
    pub fn constants(&mut self, values: [u32; 3]) {
        self.ops.push(Op::Constants(values));
    }

    #[inline(always)]
    pub fn draw(&mut self, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32) {
        self.ops.push(Op::Draw([
            vertices,
            instances,
            first_vertex,
            first_instance,
        ]));
    }

    #[inline(always)]
    pub fn draw_indexed(
        &mut self,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        self.ops.push(Op::DrawIndexed(
            indices,
            instances,
            first,
            base,
            first_instance,
        ));
    }

    #[inline(always)]
    pub fn indirect(
        &mut self,
        signature: &ID3D12CommandSignature,
        count: u32,
        arguments: &ID3D12Resource,
        at: u64,
        counter: Option<(&ID3D12Resource, u64)>,
    ) {
        self.ops.push(Op::Indirect {
            signature: Raw::of(signature),
            count,
            arguments: Raw::of(arguments),
            at,
            counter: counter.map(|(c, _)| Raw::of(c)),
            counter_at: counter.map_or(0, |(_, at)| at),
        });
    }

    /// Writes the commands into `list`, and empties the tape.
    pub fn play(&mut self, list: &ID3D12GraphicsCommandList7) {
        for op in &self.ops {
            unsafe {
                match op {
                    Op::Targets {
                        colors,
                        count,
                        depth,
                    } => {
                        let depth = depth.as_ref().map(|d| d as *const _);
                        list.OMSetRenderTargets(
                            u32::from(*count),
                            Some(colors.as_ptr()),
                            false,
                            depth,
                        )
                    }
                    Op::ClearColor(handle, value) => {
                        list.ClearRenderTargetView(*handle, value, None)
                    }
                    Op::ClearDepth(handle, flags, value, stencil) => {
                        list.ClearDepthStencilView(*handle, *flags, *value, *stencil, None)
                    }
                    Op::StencilReference(reference) => list.OMSetStencilRef(*reference),
                    Op::BlendFactor(factor) => list.OMSetBlendFactor(Some(factor)),
                    Op::Viewport(viewport) => list.RSSetViewports(std::slice::from_ref(viewport)),
                    Op::Scissor(rect) => list.RSSetScissorRects(std::slice::from_ref(rect)),
                    Op::Stamp(heap, index) => list.EndQuery(
                        heap.get::<ID3D12QueryHeap>(),
                        D3D12_QUERY_TYPE_TIMESTAMP,
                        *index,
                    ),
                    Op::Occlusion(heap, index, true) => list.BeginQuery(
                        heap.get::<ID3D12QueryHeap>(),
                        D3D12_QUERY_TYPE_BINARY_OCCLUSION,
                        *index,
                    ),
                    Op::Occlusion(heap, index, false) => list.EndQuery(
                        heap.get::<ID3D12QueryHeap>(),
                        D3D12_QUERY_TYPE_BINARY_OCCLUSION,
                        *index,
                    ),
                    Op::Pipeline(state, topology) => {
                        list.SetPipelineState(state.get::<ID3D12PipelineState>());
                        list.IASetPrimitiveTopology(*topology);
                    }
                    Op::Signature(signature) => {
                        list.SetGraphicsRootSignature(signature.get::<ID3D12RootSignature>())
                    }
                    Op::Table(param, table) => list.SetGraphicsRootDescriptorTable(*param, *table),
                    Op::Root(param, address, kind) => match kind {
                        Root::Cbv => list.SetGraphicsRootConstantBufferView(*param, *address),
                        Root::Srv => list.SetGraphicsRootShaderResourceView(*param, *address),
                        Root::Uav => list.SetGraphicsRootUnorderedAccessView(*param, *address),
                    },
                    Op::Index(view) => list.IASetIndexBuffer(Some(view)),
                    Op::Vertex { at, count } => {
                        let at = *at as usize;
                        list.IASetVertexBuffers(0, Some(&self.views[at..at + *count as usize]))
                    }
                    Op::Constants(values) => list.SetGraphicsRoot32BitConstants(
                        super::objects::SPECIAL,
                        3,
                        values.as_ptr().cast(),
                        0,
                    ),
                    Op::Draw([vertices, instances, first, first_instance]) => {
                        list.DrawInstanced(*vertices, *instances, *first, *first_instance)
                    }
                    Op::DrawIndexed(indices, instances, first, base, first_instance) => list
                        .DrawIndexedInstanced(*indices, *instances, *first, *base, *first_instance),
                    Op::Indirect {
                        signature,
                        count,
                        arguments,
                        at,
                        counter,
                        counter_at,
                    } => list.ExecuteIndirect(
                        signature.get::<ID3D12CommandSignature>(),
                        *count,
                        arguments.get::<ID3D12Resource>(),
                        *at,
                        counter.as_ref().map(|c| c.get::<ID3D12Resource>()),
                        *counter_at,
                    ),
                }
            }
        }
        self.ops.clear();
        self.views.clear();
    }
}
