//! The objects draws are made with, and the descriptors that name them. Each
//! is wgpu's object and nothing else. Descriptors have wgpu's field names and
//! are converted here, when the object is created.

#[cfg(feature = "metal-hybrid")]
use super::{
    hybrid,
    metal::{self, Kept},
};
use super::{Device, Label, Tlas};
use std::ops::{Bound, Deref, RangeBounds};

/// With `metal-hybrid`, each has a Metal half beside wgpu's object.
macro_rules! objects {
    ($($(#[$doc:meta])* $name:ident $(+ $metal:ty)?;)*) => {
        $($(#[$doc])*
        #[derive(Clone, Debug)]
        #[cfg_attr(not(feature = "metal-hybrid"), repr(transparent))]
        pub struct $name(
            pub(super) ::wgpu::$name,
            $(#[cfg(feature = "metal-hybrid")] pub(super) $metal,)?
        );)*
    };
}

objects! {
    ShaderModule + hybrid::ShaderModule;
    BindGroupLayout + hybrid::BindGroupLayout;
    BindGroup + Kept<metal::BindGroup>;
    PipelineLayout + hybrid::PipelineLayout;
    RenderPipeline + Kept<metal::RenderPipeline>;
    ComputePipeline + hybrid::ComputePipeline;
    Sampler + metal::Sampler;
    /// Derefs for what is not drawing: sizes and reading back.
    Buffer + Kept<metal::Buffer>;
}

/// The same buffer, not the same contents.
impl PartialEq for Buffer {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}
impl Eq for Buffer {}

impl Deref for Buffer {
    type Target = ::wgpu::Buffer;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Buffer {
    pub(super) fn new(buffer: ::wgpu::Buffer) -> Self {
        Self(
            #[cfg(not(feature = "metal-hybrid"))]
            buffer,
            #[cfg(feature = "metal-hybrid")]
            buffer.clone(),
            #[cfg(feature = "metal-hybrid")]
            hybrid::buffer(&buffer),
        )
    }

    #[inline(always)]
    pub fn as_entire_binding(&self) -> BindingResource<'_> {
        BindingResource::Buffer(BufferBinding {
            buffer: self,
            offset: 0,
            size: None,
        })
    }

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
        let slice = match range.end_bound() {
            Bound::Included(to) => self.0.slice(from..to + 1),
            Bound::Excluded(to) => self.0.slice(from..*to),
            Bound::Unbounded => self.0.slice(from..),
        };
        BufferSlice(
            slice,
            #[cfg(feature = "metal-hybrid")]
            self,
        )
    }
}

/// Part of a buffer, to draw from or to map.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(feature = "metal-hybrid"), repr(transparent))]
pub struct BufferSlice<'a>(
    pub(super) ::wgpu::BufferSlice<'a>,
    #[cfg(feature = "metal-hybrid")] pub(super) &'a Buffer,
);

impl<'a> Deref for BufferSlice<'a> {
    type Target = ::wgpu::BufferSlice<'a>;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

#[derive(Clone, Debug)]
pub struct BufferBinding<'a> {
    pub buffer: &'a Buffer,
    pub offset: u64,
    /// To the end if there is none.
    pub size: Option<std::num::NonZeroU64>,
}

#[derive(Clone, Debug)]
pub enum BindingResource<'a> {
    Buffer(BufferBinding<'a>),
    Sampler(&'a Sampler),
    SamplerArray(&'a [&'a Sampler]),
    TextureView(&'a ::wgpu::TextureView),
    TextureViewArray(&'a [&'a ::wgpu::TextureView]),
    AccelerationStructure(&'a Tlas),
}

#[derive(Clone, Debug)]
pub struct BindGroupEntry<'a> {
    pub binding: u32,
    pub resource: BindingResource<'a>,
}

#[derive(Clone, Debug)]
pub struct BindGroupDescriptor<'a> {
    pub label: Label<'a>,
    pub layout: &'a BindGroupLayout,
    pub entries: &'a [BindGroupEntry<'a>],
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
        #[cfg(feature = "metal-hybrid")]
        let metal = hybrid::shader(&desc);
        ShaderModule(
            self.wgpu().create_shader_module(desc),
            #[cfg(feature = "metal-hybrid")]
            metal,
        )
    }

    pub fn create_sampler(&self, desc: &::wgpu::SamplerDescriptor<'_>) -> Sampler {
        Sampler(
            self.wgpu().create_sampler(desc),
            #[cfg(feature = "metal-hybrid")]
            metal::create_sampler(&hybrid::device(self.wgpu()), desc),
        )
    }

    pub fn create_bind_group_layout(
        &self,
        desc: &::wgpu::BindGroupLayoutDescriptor<'_>,
    ) -> BindGroupLayout {
        BindGroupLayout(
            self.wgpu().create_bind_group_layout(desc),
            #[cfg(feature = "metal-hybrid")]
            metal::GroupLayout::new(hybrid::device(self.wgpu()), desc.entries).into(),
        )
    }

    pub fn create_bind_group(&self, desc: &BindGroupDescriptor<'_>) -> BindGroup {
        use ::wgpu::BindingResource as W;
        let arrays: Vec<Vec<&::wgpu::Sampler>> = desc
            .entries
            .iter()
            .filter_map(|entry| match &entry.resource {
                BindingResource::SamplerArray(list) => Some(list.iter().map(|s| &s.0).collect()),
                _ => None,
            })
            .collect();
        let mut next_array = arrays.iter();
        let entries: Vec<_> = desc
            .entries
            .iter()
            .map(|entry| ::wgpu::BindGroupEntry {
                binding: entry.binding,
                resource: match &entry.resource {
                    BindingResource::Buffer(b) => W::Buffer(::wgpu::BufferBinding {
                        buffer: &b.buffer.0,
                        offset: b.offset,
                        size: b.size,
                    }),
                    BindingResource::Sampler(sampler) => W::Sampler(&sampler.0),
                    BindingResource::SamplerArray(_) => {
                        W::SamplerArray(next_array.next().expect("collected above"))
                    }
                    BindingResource::TextureView(view) => W::TextureView(view),
                    BindingResource::TextureViewArray(views) => W::TextureViewArray(views),
                    BindingResource::AccelerationStructure(tlas) => {
                        W::AccelerationStructure(&tlas.0)
                    }
                },
            })
            .collect();
        BindGroup(
            self.wgpu().create_bind_group(&::wgpu::BindGroupDescriptor {
                label: desc.label,
                layout: &desc.layout.0,
                entries: &entries,
            }),
            #[cfg(feature = "metal-hybrid")]
            hybrid::bind_group(&desc.layout.1, desc.entries),
        )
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
            #[cfg(feature = "metal-hybrid")]
            desc.bind_group_layouts
                .iter()
                .map(|layout| layout.map(|layout| layout.1.clone()))
                .collect(),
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
            #[cfg(feature = "metal-hybrid")]
            hybrid::render_pipeline(self.wgpu(), desc),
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
            #[cfg(feature = "metal-hybrid")]
            hybrid::compute_pipeline(self.wgpu(), desc),
        )
    }
}

impl ComputePipeline {
    pub fn get_bind_group_layout(&self, index: u32) -> BindGroupLayout {
        BindGroupLayout(
            self.0.get_bind_group_layout(index),
            #[cfg(feature = "metal-hybrid")]
            match &self.1.layouts {
                Some(layouts) => layouts[index as usize]
                    .clone()
                    .expect("a group of the layout"),
                // wgpu made the layout from the shader. Nothing native can use it.
                None => hybrid::unknown_layout(),
            },
        )
    }
}
