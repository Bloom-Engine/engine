//! The objects draws are made with, and the descriptors that name them. Each
//! is wgpu's object and nothing else. Descriptors have wgpu's field names and
//! are converted here, when the object is created.

use super::{Device, Label};
use std::ops::{Bound, Deref, RangeBounds};

macro_rules! objects {
    ($($(#[$doc:meta])* $name:ident;)*) => {
        $($(#[$doc])*
        #[derive(Clone, Debug, PartialEq, Eq, Hash)]
        #[repr(transparent)]
        pub struct $name(pub(super) ::wgpu::$name);)*
    };
}

objects! {
    ShaderModule;
    BindGroupLayout;
    BindGroup;
    PipelineLayout;
    RenderPipeline;
    ComputePipeline;
    /// Derefs for what is not drawing: bindings, sizes and reading back.
    Buffer;
}

impl Deref for Buffer {
    type Target = ::wgpu::Buffer;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Buffer {
    #[inline(always)]
    pub fn size(&self) -> u64 {
        self.0.size()
    }

    #[inline(always)]
    pub fn slice(&self, range: impl RangeBounds<u64>) -> BufferSlice<'_> {
        let from = match range.start_bound() {
            Bound::Included(at) => *at,
            Bound::Excluded(at) => at + 1,
            Bound::Unbounded => 0,
        };
        BufferSlice(match range.end_bound() {
            Bound::Included(to) => self.0.slice(from..to + 1),
            Bound::Excluded(to) => self.0.slice(from..*to),
            Bound::Unbounded => self.0.slice(from..),
        })
    }
}

/// Part of a buffer, to draw from or to map.
#[derive(Clone, Copy, Debug)]
#[repr(transparent)]
pub struct BufferSlice<'a>(pub(super) ::wgpu::BufferSlice<'a>);

impl<'a> Deref for BufferSlice<'a> {
    type Target = ::wgpu::BufferSlice<'a>;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

#[derive(Clone, Debug)]
pub struct BindGroupDescriptor<'a> {
    pub label: Label<'a>,
    pub layout: &'a BindGroupLayout,
    pub entries: &'a [::wgpu::BindGroupEntry<'a>],
}

#[derive(Clone, Debug, Default)]
pub struct PipelineLayoutDescriptor<'a> {
    pub label: Label<'a>,
    /// By group, at most `MAX_BIND_GROUPS`.
    pub bind_group_layouts: &'a [Option<&'a BindGroupLayout>],
    pub immediate_size: u32,
}

const MAX_BIND_GROUPS: usize = 8;

#[derive(Clone, Debug)]
pub struct VertexState<'a> {
    pub module: &'a ShaderModule,
    pub entry_point: Option<&'a str>,
    pub compilation_options: ::wgpu::PipelineCompilationOptions<'a>,
    pub buffers: &'a [::wgpu::VertexBufferLayout<'a>],
}

#[derive(Clone, Debug)]
pub struct FragmentState<'a> {
    pub module: &'a ShaderModule,
    pub entry_point: Option<&'a str>,
    pub compilation_options: ::wgpu::PipelineCompilationOptions<'a>,
    pub targets: &'a [Option<::wgpu::ColorTargetState>],
}

#[derive(Clone, Debug)]
pub struct RenderPipelineDescriptor<'a> {
    pub label: Label<'a>,
    pub layout: Option<&'a PipelineLayout>,
    pub vertex: VertexState<'a>,
    pub primitive: ::wgpu::PrimitiveState,
    pub depth_stencil: Option<::wgpu::DepthStencilState>,
    pub multisample: ::wgpu::MultisampleState,
    pub fragment: Option<FragmentState<'a>>,
    pub multiview_mask: Option<std::num::NonZeroU32>,
    pub cache: Option<&'a ::wgpu::PipelineCache>,
}

#[derive(Clone, Debug)]
pub struct ComputePipelineDescriptor<'a> {
    pub label: Label<'a>,
    pub layout: Option<&'a PipelineLayout>,
    pub module: &'a ShaderModule,
    pub entry_point: Option<&'a str>,
    pub compilation_options: ::wgpu::PipelineCompilationOptions<'a>,
    pub cache: Option<&'a ::wgpu::PipelineCache>,
}

impl Device {
    pub fn create_shader_module(&self, desc: ::wgpu::ShaderModuleDescriptor<'_>) -> ShaderModule {
        ShaderModule(self.wgpu().create_shader_module(desc))
    }

    pub fn create_bind_group_layout(
        &self,
        desc: &::wgpu::BindGroupLayoutDescriptor<'_>,
    ) -> BindGroupLayout {
        BindGroupLayout(self.wgpu().create_bind_group_layout(desc))
    }

    pub fn create_bind_group(&self, desc: &BindGroupDescriptor<'_>) -> BindGroup {
        BindGroup(self.wgpu().create_bind_group(&::wgpu::BindGroupDescriptor {
            label: desc.label,
            layout: &desc.layout.0,
            entries: desc.entries,
        }))
    }

    pub fn create_pipeline_layout(&self, desc: &PipelineLayoutDescriptor<'_>) -> PipelineLayout {
        let mut layouts = [None; MAX_BIND_GROUPS];
        for (slot, layout) in layouts.iter_mut().zip(desc.bind_group_layouts) {
            *slot = layout.map(|layout| &layout.0);
        }
        PipelineLayout(
            self.wgpu()
                .create_pipeline_layout(&::wgpu::PipelineLayoutDescriptor {
                    label: desc.label,
                    bind_group_layouts: &layouts[..desc.bind_group_layouts.len()],
                    immediate_size: desc.immediate_size,
                }),
        )
    }

    pub fn create_render_pipeline(&self, desc: &RenderPipelineDescriptor<'_>) -> RenderPipeline {
        RenderPipeline(
            self.wgpu()
                .create_render_pipeline(&::wgpu::RenderPipelineDescriptor {
                    label: desc.label,
                    layout: desc.layout.map(|layout| &layout.0),
                    vertex: ::wgpu::VertexState {
                        module: &desc.vertex.module.0,
                        entry_point: desc.vertex.entry_point,
                        compilation_options: desc.vertex.compilation_options.clone(),
                        buffers: desc.vertex.buffers,
                    },
                    primitive: desc.primitive,
                    depth_stencil: desc.depth_stencil.clone(),
                    multisample: desc.multisample,
                    fragment: desc
                        .fragment
                        .as_ref()
                        .map(|fragment| ::wgpu::FragmentState {
                            module: &fragment.module.0,
                            entry_point: fragment.entry_point,
                            compilation_options: fragment.compilation_options.clone(),
                            targets: fragment.targets,
                        }),
                    multiview_mask: desc.multiview_mask,
                    cache: desc.cache,
                }),
        )
    }

    pub fn create_compute_pipeline(&self, desc: &ComputePipelineDescriptor<'_>) -> ComputePipeline {
        ComputePipeline(
            self.wgpu()
                .create_compute_pipeline(&::wgpu::ComputePipelineDescriptor {
                    label: desc.label,
                    layout: desc.layout.map(|layout| &layout.0),
                    module: &desc.module.0,
                    entry_point: desc.entry_point,
                    compilation_options: desc.compilation_options.clone(),
                    cache: desc.cache,
                }),
        )
    }
}

impl RenderPipeline {
    pub fn get_bind_group_layout(&self, index: u32) -> BindGroupLayout {
        BindGroupLayout(self.0.get_bind_group_layout(index))
    }
}

impl ComputePipeline {
    pub fn get_bind_group_layout(&self, index: u32) -> BindGroupLayout {
        BindGroupLayout(self.0.get_bind_group_layout(index))
    }
}
