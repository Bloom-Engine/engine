//! The objects draws are made with, and the descriptors that name them. Each
//! is wgpu's object and nothing else. Descriptors have wgpu's field names and
//! are converted here, when the object is created.

use super::{
    descriptors::MAX_BIND_GROUPS, wgpu_vocab, BindGroupDescriptor, BindGroupLayoutDescriptor,
    BindingResource, BufferAsyncError, BufferBinding, ComputePipelineDescriptor, Device, MapMode,
    PipelineLayoutDescriptor, RenderPipelineDescriptor, ShaderModuleDescriptor,
};
#[cfg(bloom_hybrid)]
use super::{
    hybrid,
    metal::{self, Kept},
};
use std::ops::{Bound, Deref, RangeBounds};

/// With `vulkan-hybrid`, each has a Vulkan half beside wgpu's object.
macro_rules! objects {
    ($($(#[$doc:meta])* $name:ident $(+ $metal:ty)?;)*) => {
        $($(#[$doc])*
        #[derive(Clone, Debug)]
        #[cfg_attr(not(bloom_hybrid), repr(transparent))]
        pub struct $name(
            pub(super) ::wgpu::$name,
            $(#[cfg(bloom_hybrid)] pub(super) $metal,)?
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
            #[cfg(not(bloom_hybrid))]
            buffer,
            #[cfg(bloom_hybrid)]
            buffer.clone(),
            #[cfg(bloom_hybrid)]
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

    /// Bloom's usages, as every backend answers (not wgpu's, which the `Deref` would give).
    #[inline(always)]
    pub fn usage(&self) -> super::BufferUsages {
        super::wgpu_device::buffer_usages_of(self.0.usage())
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
            #[cfg(bloom_hybrid)]
            self,
        )
    }
}

/// Part of a buffer, to draw from or to map.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(bloom_hybrid), repr(transparent))]
pub struct BufferSlice<'a>(
    pub(super) ::wgpu::BufferSlice<'a>,
    #[cfg(bloom_hybrid)] pub(super) &'a Buffer,
);

impl<'a> Deref for BufferSlice<'a> {
    type Target = ::wgpu::BufferSlice<'a>;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl BufferSlice<'_> {
    /// Maps the slice for `mode`; `callback` runs when it is mapped or could not be.
    pub fn map_async(
        &self,
        mode: MapMode,
        callback: impl FnOnce(Result<(), BufferAsyncError>) + ::wgpu::WasmNotSend + 'static,
    ) {
        self.0.map_async(wgpu_vocab::map_mode(mode), move |result| {
            callback(wgpu_vocab::map_result(result))
        });
    }
}

/// A pipeline cache: wgpu's, which only wgpu makes. Bloom makes none yet; a descriptor's
/// `cache` is `None`.
#[derive(Clone, Debug)]
pub struct PipelineCache(pub(super) ::wgpu::PipelineCache);

impl Device {
    pub fn create_shader_module(&self, desc: ShaderModuleDescriptor<'_>) -> ShaderModule {
        #[cfg(bloom_hybrid)]
        let metal = hybrid::shader(&desc);
        let desc = wgpu_vocab::shader_module(desc);
        // In a browser the WGSL goes to the browser's own compiler as it is, and
        // that one refuses a derivative or an implicit-level texture sample after
        // a branch it cannot prove equal for every pixel ("derivative
        // uniformity"). naga has no such rule, so no native build ever applied
        // it, and the scene shader has many such places. The directive turns the
        // rule off for the module: the browser then compiles what every other
        // platform compiles. It goes on the source's first line, so the line
        // numbers of the browser's other messages stay the source's.
        #[cfg(target_arch = "wasm32")]
        let desc = match desc.source {
            ::wgpu::ShaderSource::Wgsl(source) if !source.contains("derivative_uniformity") => {
                ::wgpu::ShaderModuleDescriptor {
                    label: desc.label,
                    source: ::wgpu::ShaderSource::Wgsl(
                        format!("diagnostic(off,derivative_uniformity);{source}").into(),
                    ),
                }
            }
            _ => desc,
        };
        ShaderModule(
            self.wgpu().create_shader_module(desc),
            #[cfg(bloom_hybrid)]
            metal,
        )
    }

    pub fn create_sampler(&self, desc: &super::SamplerDescriptor<'_>) -> Sampler {
        Sampler(
            self.wgpu().create_sampler(&wgpu_vocab::sampler(desc)),
            #[cfg(bloom_hybrid)]
            metal::create_sampler(&hybrid::device(self.wgpu()), desc),
        )
    }

    pub fn create_bind_group_layout(
        &self,
        desc: &BindGroupLayoutDescriptor<'_>,
    ) -> BindGroupLayout {
        let entries = wgpu_vocab::layout_entries(desc.entries);
        BindGroupLayout(
            self.wgpu()
                .create_bind_group_layout(&wgpu_vocab::bind_group_layout(desc, &entries)),
            #[cfg(bloom_hybrid)]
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
                    BindingResource::TextureView(view) => W::TextureView(&view.0),
                    BindingResource::TextureViewArray(views) => {
                        W::TextureViewArray(super::wgpu_textures::views(views))
                    }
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
            #[cfg(bloom_hybrid)]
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
            #[cfg(bloom_hybrid)]
            desc.bind_group_layouts
                .iter()
                .map(|layout| layout.map(|layout| layout.1.clone()))
                .collect(),
        )
    }

    pub fn create_render_pipeline(&self, desc: &RenderPipelineDescriptor<'_>) -> RenderPipeline {
        let attributes = wgpu_vocab::vertex_attributes(desc.vertex.buffers);
        let buffers = wgpu_vocab::vertex_buffers(desc.vertex.buffers, &attributes);
        let targets = desc
            .fragment
            .as_ref()
            .map(|fragment| wgpu_vocab::color_targets(fragment.targets))
            .unwrap_or_default();
        RenderPipeline(
            self.wgpu()
                .create_render_pipeline(&::wgpu::RenderPipelineDescriptor {
                    label: desc.label,
                    layout: desc.layout.map(|layout| &layout.0),
                    vertex: ::wgpu::VertexState {
                        module: &desc.vertex.module.0,
                        entry_point: desc.vertex.entry_point,
                        compilation_options: wgpu_vocab::compilation_options(
                            &desc.vertex.compilation_options,
                        ),
                        buffers: &buffers,
                    },
                    primitive: wgpu_vocab::primitive(desc.primitive),
                    depth_stencil: desc.depth_stencil.as_ref().map(wgpu_vocab::depth_stencil),
                    multisample: wgpu_vocab::multisample(desc.multisample),
                    fragment: desc
                        .fragment
                        .as_ref()
                        .map(|fragment| ::wgpu::FragmentState {
                            module: &fragment.module.0,
                            entry_point: fragment.entry_point,
                            compilation_options: wgpu_vocab::compilation_options(
                                &fragment.compilation_options,
                            ),
                            targets: &targets,
                        }),
                    multiview_mask: desc.multiview_mask,
                    cache: desc.cache.map(|cache| &cache.0),
                }),
            #[cfg(bloom_hybrid)]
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
                    compilation_options: wgpu_vocab::compilation_options(&desc.compilation_options),
                    cache: desc.cache.map(|cache| &cache.0),
                }),
            #[cfg(bloom_hybrid)]
            hybrid::compute_pipeline(self.wgpu(), desc),
        )
    }
}

impl ComputePipeline {
    pub fn get_bind_group_layout(&self, index: u32) -> BindGroupLayout {
        BindGroupLayout(
            self.0.get_bind_group_layout(index),
            #[cfg(bloom_hybrid)]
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
