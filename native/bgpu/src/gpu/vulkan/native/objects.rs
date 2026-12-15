//! What is drawn with: shaders, samplers, bind groups, pipelines.
//!
//! Shaders are cooked from WGSL when a pipeline is made, by naga in the program. That is for
//! bringing the backend up: a game loads what `bloom-cook` made
//! (`docs/vulkan-backend-known-issues.md`).

use super::buffer::Buffer;
use super::core::{Core, Kept};
use super::counts::Counted;
use super::device::Shared;
use super::recorder::ImageState;
use super::Device;
use crate::gpu::descriptors::{
    BindGroupDescriptor, BindingResource, ComputePipelineDescriptor, PipelineLayoutDescriptor,
    RenderPipelineDescriptor,
};
use crate::gpu::vulkan::group::{self, GroupLayout, Resource};
use crate::gpu::vulkan::{convert, cooked, pipeline};
use crate::gpu::BindGroupLayoutDescriptor;
use crate::gpu::{BindGroupLayoutEntry, SamplerDescriptor};
use ash::vk;
use std::any::Any;
use std::ops::Range;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Weak};

#[derive(Clone, Debug)]
pub struct ShaderModule(Arc<Source>);

/// WGSL, and what naga made of it if it is right.
pub struct Source {
    text: String,
    /// `cooked::hash` of the text.
    hash: crate::gpu::cooked::Key,
    parsed: Result<(naga::Module, naga::valid::ModuleInfo), String>,
}

impl std::fmt::Debug for Source {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Source({} bytes)", self.text.len())
    }
}

#[derive(Clone, Debug)]
pub struct BindGroupLayout(Kept<Arc<GroupLayout>>);

#[derive(Clone, Debug)]
pub struct BindGroup(pub(super) Kept<Counted<Group>>);

/// An image a bind group shows to shaders, and the layout it must be in for that.
#[derive(Debug)]
pub struct Shown {
    pub image: Arc<ImageState>,
    pub mips: Range<u32>,
    pub layers: Range<u32>,
    pub layout: vk::ImageLayout,
    /// The view is of all its image.
    pub whole: bool,
}

impl Shown {
    /// The part of its texture it shows (gpu/usage_check.rs).
    pub fn part(&self) -> crate::gpu::usage_check::Part {
        let (mips, layers) = match self.whole {
            true => (0..self.image.mips, 0..self.image.layers),
            false => (self.mips.clone(), self.layers.clone()),
        };
        let texture = Arc::as_ptr(&self.image) as usize;
        crate::gpu::usage_check::Part {
            texture,
            mips,
            layers,
        }
    }
}

pub struct Group {
    pub raw: group::BindGroup,
    pub shown: Box<[Shown]>,
    /// The pass that last asked for the layouts of `shown`: it asks once.
    pub pass: AtomicU64,
    /// Its label while the checks are on (gpu/usage_check.rs).
    pub label: Option<Box<str>>,
    /// Of the buffers and textures it names, with `Validation::Full` (`life.rs`).
    pub lives: Box<[crate::gpu::life::Life]>,
    /// The buffers, views and samplers the set names: a set must not outlive them.
    _named: Vec<Box<dyn Any + Send + Sync>>,
}

impl Group {
    /// What it names, for the message when one is destroyed (`life.rs`).
    pub fn name(&self) -> String {
        let label = self.label.as_deref().unwrap_or("(unlabeled)");
        format!("a buffer or texture of bind group `{label}`")
    }
}

impl std::fmt::Debug for Group {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Group({:?})", self.raw.raw)
    }
}

type Layouts = Arc<[Option<Kept<Arc<GroupLayout>>>]>;

#[derive(Clone)]
pub struct PipelineLayout(Kept<Arc<pipeline::PipelineLayout>>, Layouts);

impl std::fmt::Debug for PipelineLayout {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PipelineLayout({:?})", self.0.raw)
    }
}

/// None inside: it could not be made, and the error scope was told.
#[derive(Clone)]
pub struct RenderPipeline(
    pub(super) Kept<Counted<Option<pipeline::RenderPipeline>>>,
    Layouts,
    /// For `get_bind_group_layout`'s empty layouts. Not counted: an object must not keep its
    /// device's owner alive from the list of dropped objects.
    std::sync::Weak<Shared>,
);

#[derive(Clone)]
pub struct ComputePipeline(
    pub(super) Kept<Counted<Option<pipeline::ComputePipeline>>>,
    Layouts,
    /// For `get_bind_group_layout`'s empty layouts. Not counted: an object must not keep its
    /// device's owner alive from the list of dropped objects.
    std::sync::Weak<Shared>,
);

impl std::fmt::Debug for RenderPipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RenderPipeline({})", self.0.is_some())
    }
}

impl std::fmt::Debug for ComputePipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ComputePipeline({})", self.0.is_some())
    }
}

#[derive(Debug)]
pub struct RawSampler(Arc<super::core::Core>, pub vk::Sampler);

impl Drop for RawSampler {
    fn drop(&mut self) {
        unsafe { self.0.raw.destroy_sampler(self.1, None) };
    }
}

#[derive(Clone, Debug)]
pub struct Sampler(Kept<RawSampler>);

/// What a sampler is made from, without its label.
pub type SamplerKey = SamplerDescriptor<'static>;

/// `get_bind_group_layout` of either kind of pipeline, as WebGPU's: the layout of group `index`,
/// and an empty one for a group its layout leaves out. At the device's `max_bind_groups` or past
/// it, a validation error, and an empty layout.
fn group_layout(layouts: &Layouts, device: &Weak<Shared>, index: u32) -> BindGroupLayout {
    if let Some(Some(layout)) = layouts.get(index as usize) {
        return BindGroupLayout(layout.clone());
    }
    let device = Device(device.upgrade().expect("gpu: the pipeline's device"));
    let groups = device.0.limits.max_bind_groups;
    if index >= groups {
        let message = format!("get_bind_group_layout({index}): the device has {groups} groups");
        device.0.errors.invalid(message);
    }
    device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: None,
        entries: &[],
    })
}

impl RenderPipeline {
    /// As `ComputePipeline`'s: the groups of its layout, given or made from its shaders.
    pub fn get_bind_group_layout(&self, index: u32) -> BindGroupLayout {
        group_layout(&self.1, &self.2, index)
    }
}

impl ComputePipeline {
    pub fn get_bind_group_layout(&self, index: u32) -> BindGroupLayout {
        group_layout(&self.1, &self.2, index)
    }
}

fn stage_of(stage: naga::ShaderStage) -> crate::gpu::ShaderStages {
    match stage {
        naga::ShaderStage::Vertex => crate::gpu::ShaderStages::VERTEX,
        naga::ShaderStage::Fragment => crate::gpu::ShaderStages::FRAGMENT,
        _ => crate::gpu::ShaderStages::COMPUTE,
    }
}

/// One entry point as SPIR-V, and its name there. `layout` gives arrays without a length
/// theirs.
fn cooked(
    core: &Core,
    module: &ShaderModule,
    stage: naga::ShaderStage,
    entry: Option<&str>,
    options: &crate::gpu::PipelineCompilationOptions<'_>,
    layout: &pipeline::PipelineLayout,
) -> Result<(String, Vec<u32>), String> {
    let mut arrays = Vec::new();
    for (group, layout) in layout.groups.iter().enumerate() {
        for entry in &layout.entries {
            if let Some(count) = entry.count {
                arrays.push((group as u32, entry.binding, count.get()));
            }
        }
    }
    arrays.sort_unstable();
    let constants = options.constants.iter();
    let mut constants: Vec<_> = constants
        .map(|(name, value)| (name.to_string(), *value))
        .collect();
    constants.sort_by(|a, b| a.0.cmp(&b.0));
    // By the device's features, as wgpu decides (`adapter.rs`: `robust`, `zero_by_device`).
    let (checks, zeroing) = (core.checks, core.zeroing);
    let request = crate::gpu::cooked::Request {
        tag: cooked::TAG,
        wgsl: &module.0.text,
        stage: match stage {
            naga::ShaderStage::Vertex => crate::gpu::cooked::Stage::Vertex,
            naga::ShaderStage::Fragment => crate::gpu::cooked::Stage::Fragment,
            _ => crate::gpu::cooked::Stage::Compute,
        },
        entry,
        constants,
        arrays,
        own: Vec::new(),
    };
    // From the pack of cooked shaders if there is one (`cooked.rs`), else cooked now.
    cooked::module(&request, module.0.hash, checks, zeroing)
}

impl Device {
    pub fn create_shader_module(
        &self,
        desc: crate::gpu::ShaderModuleDescriptor<'_>,
    ) -> ShaderModule {
        let text = match &desc.source {
            crate::gpu::ShaderSource::Wgsl(text) => text.to_string(),
        };
        let parsed = naga::front::wgsl::parse_str(&text)
            .map_err(|error| error.emit_to_string(&text))
            .and_then(|module| {
                let flags = naga::valid::ValidationFlags::all();
                let capabilities = naga::valid::Capabilities::all();
                let info = naga::valid::Validator::new(flags, capabilities).validate(&module);
                let info = info.map_err(|error| error.emit_to_string(&text))?;
                Ok((module, info))
            });
        if let Err(error) = &parsed {
            self.0
                .errors
                .invalid(format!("shader {:?}: {error}", desc.label));
        }
        let hash = crate::gpu::cooked::hash(text.as_bytes());
        ShaderModule(Arc::new(Source { text, hash, parsed }))
    }

    /// The same one for the same description: a device has a limit on samplers.
    pub fn create_sampler(&self, desc: &SamplerDescriptor<'_>) -> Sampler {
        let key = SamplerDescriptor {
            label: None,
            ..desc.clone()
        };
        let mut samplers = super::core::lock(&self.0.samplers);
        if let Some((_, sampler)) = samplers.iter().find(|(before, _)| *before == key) {
            return sampler.clone();
        }
        let core = &self.0.core;
        let raw = unsafe { core.raw.create_sampler(&sampler_info(desc), None) };
        let raw = RawSampler(core.clone(), raw.expect("gpu: a sampler"));
        let sampler = Sampler(Kept::new(core, raw));
        samplers.push((key, sampler.clone()));
        sampler
    }

    fn group_layout(&self, entries: &[BindGroupLayoutEntry]) -> Kept<Arc<GroupLayout>> {
        let core = &self.0.core;
        Kept::new(core, GroupLayout::new(core.raw.clone(), entries))
    }

    pub fn create_bind_group_layout(
        &self,
        desc: &BindGroupLayoutDescriptor<'_>,
    ) -> BindGroupLayout {
        crate::gpu::limit_check::enforce(|| {
            crate::gpu::limit_check::group(desc.label, desc.entries, &self.limits())
        });
        BindGroupLayout(self.group_layout(desc.entries))
    }

    pub fn create_bind_group(&self, desc: &BindGroupDescriptor<'_>) -> BindGroup {
        crate::gpu::limit_check::enforce(|| {
            let layout = &desc.layout.0.entries;
            crate::gpu::limit_check::bind_group(desc.label, layout, desc.entries, &self.limits())
        });
        use BindingResource as R;
        let layout: &Arc<GroupLayout> = &desc.layout.0;
        let mut named: Vec<Box<dyn Any + Send + Sync>> = Vec::with_capacity(desc.entries.len());
        let mut shown = Vec::new();
        let mut entries = Vec::with_capacity(desc.entries.len());
        let mut texture = |binding: u32, view: &super::TextureView| {
            let raw = view.raw();
            let storage = matches!(
                layout.entry(binding).ty,
                crate::gpu::BindingType::StorageTexture { .. }
            );
            let image_layout = match (storage, raw.format.is_depth_stencil_format()) {
                (true, _) => vk::ImageLayout::GENERAL,
                (false, true) => vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                (false, false) => vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            };
            let image = view.state();
            shown.push(Shown {
                whole: raw.mips == (0..image.mips) && raw.layers == (0..image.layers),
                image: image.clone(),
                mips: raw.mips.clone(),
                layers: raw.layers.clone(),
                layout: image_layout,
            });
            Resource::Texture(raw.raw, image_layout)
        };
        for entry in desc.entries {
            let resource = match &entry.resource {
                R::Buffer(binding) => {
                    named.push(Box::new(binding.buffer.raw().clone()));
                    Resource::Buffer {
                        buffer: binding.buffer.raw().raw,
                        offset: binding.offset,
                        size: binding.size.map_or(vk::WHOLE_SIZE, |size| size.get()),
                    }
                }
                R::Sampler(sampler) => {
                    named.push(Box::new(sampler.0.clone()));
                    Resource::Sampler(sampler.0 .1)
                }
                R::TextureView(view) => {
                    named.push(Box::new((*view).clone()));
                    texture(entry.binding, view)
                }
                // The elements of an array follow each other under one binding.
                R::TextureViewArray(views) => {
                    for view in views.iter() {
                        named.push(Box::new((*view).clone()));
                        entries.push((entry.binding, texture(entry.binding, view)));
                    }
                    continue;
                }
                R::SamplerArray(samplers) => {
                    for sampler in samplers.iter() {
                        named.push(Box::new(sampler.0.clone()));
                        entries.push((entry.binding, Resource::Sampler(sampler.0 .1)));
                    }
                    continue;
                }
                R::AccelerationStructure(tlas) => {
                    named.push(Box::new(super::Tlas::clone(tlas)));
                    Resource::AccelerationStructure(tlas.raw())
                }
            };
            entries.push((entry.binding, resource));
        }
        let lives = match self.0.errors.full() {
            true => crate::gpu::life::lives(desc),
            false => Box::default(),
        };
        let group = Group {
            raw: group::BindGroup::new(layout.clone(), &entries),
            shown: shown.into(),
            pass: AtomicU64::new(0),
            label: crate::gpu::usage_check::label(desc.label, self.0.errors.full()),
            lives,
            _named: named,
        };
        let core = &self.0.core;
        BindGroup(Kept::new(
            core,
            Counted::new(core, |c| &c.bind_groups, group),
        ))
    }

    fn layout_of(&self, layouts: &Layouts) -> Kept<Arc<pipeline::PipelineLayout>> {
        let core = &self.0.core;
        let groups: Vec<Arc<GroupLayout>> = layouts
            .iter()
            .map(|layout| match layout {
                Some(layout) => Arc::clone(layout),
                None => Arc::clone(&self.0.empty(|| self.group_layout(&[]))),
            })
            .collect();
        Kept::new(
            core,
            pipeline::PipelineLayout::new(core.raw.clone(), &groups),
        )
    }

    pub fn create_pipeline_layout(&self, desc: &PipelineLayoutDescriptor<'_>) -> PipelineLayout {
        assert_eq!(desc.immediate_size, 0, "gpu: nothing has immediates");
        crate::gpu::limit_check::enforce(|| {
            let groups = desc.bind_group_layouts.iter();
            let groups = groups.map(|layout| layout.map(|layout| &layout.0.entries[..]));
            crate::gpu::limit_check::pipeline(desc.label, groups, &self.limits())
        });
        let layouts = desc.bind_group_layouts.iter();
        let layouts: Layouts = layouts.map(|layout| layout.map(|l| l.0.clone())).collect();
        PipelineLayout(self.layout_of(&layouts), layouts)
    }

    pub fn create_render_pipeline(&self, desc: &RenderPipelineDescriptor<'_>) -> RenderPipeline {
        let label = desc.label.unwrap_or("(unlabeled)");
        let vertex = &desc.vertex;
        let (layout, layouts) = match desc.layout {
            Some(layout) => (layout.0.clone(), layout.1.clone()),
            None => {
                let mut used =
                    used_by(vertex.module, naga::ShaderStage::Vertex, vertex.entry_point);
                if let Some(fragment) = &desc.fragment {
                    let stage = naga::ShaderStage::Fragment;
                    merge(
                        &mut used,
                        used_by(fragment.module, stage, fragment.entry_point),
                    );
                }
                let layouts = self.layouts_of(used);
                (self.layout_of(&layouts), layouts)
            }
        };
        let core = &*self.0.core;
        // A state of a feature the device was not asked for (`Validation::Full`): not built.
        let refused = match self.0.errors.full() {
            true => crate::gpu::feature_check::render_pipeline(self.0.features, desc),
            false => None,
        };
        let cook = || -> Result<_, String> {
            if let Some(why) = &refused {
                return Err(why.clone());
            }
            let stage = naga::ShaderStage::Vertex;
            let options = &vertex.compilation_options;
            let vertex = cooked(
                core,
                vertex.module,
                stage,
                vertex.entry_point,
                options,
                &layout,
            )?;
            let fragment = match &desc.fragment {
                Some(fragment) => {
                    let stage = naga::ShaderStage::Fragment;
                    let options = &fragment.compilation_options;
                    let entry = fragment.entry_point;
                    Some(cooked(
                        core,
                        fragment.module,
                        stage,
                        entry,
                        options,
                        &layout,
                    )?)
                }
                None => None,
            };
            Ok((vertex, fragment))
        };
        let core = &self.0.core;
        let made = match cook() {
            Err(error) => {
                self.0.errors.invalid(format!("{label}: {error}"));
                None
            }
            Ok((vertex, fragment)) => {
                let source = pipeline::RenderPipelineSource {
                    label: desc.label,
                    layout: &layout,
                    vertex: pipeline::Stage {
                        words: &vertex.1,
                        entry_point: &vertex.0,
                    },
                    fragment: fragment.as_ref().map(|fragment| pipeline::Stage {
                        words: &fragment.1,
                        entry_point: &fragment.0,
                    }),
                    buffers: desc.vertex.buffers,
                    primitive: desc.primitive,
                    depth_stencil: desc.depth_stencil.clone(),
                    multisample: desc.multisample,
                    targets: desc
                        .fragment
                        .as_ref()
                        .map_or(&[], |fragment| fragment.targets),
                };
                Some(pipeline::RenderPipeline::new(
                    core.raw.clone(),
                    |shape| super::core::lock(&core.passes).render_pass(shape),
                    &source,
                    core.depth,
                ))
            }
        };
        let made = Kept::new(core, Counted::new(core, |c| &c.render_pipelines, made));
        RenderPipeline(made, layouts, Arc::downgrade(&self.0))
    }

    pub fn create_compute_pipeline(&self, desc: &ComputePipelineDescriptor<'_>) -> ComputePipeline {
        let label = desc.label.unwrap_or("(unlabeled)");
        let stage = naga::ShaderStage::Compute;
        let (layout, layouts) = match desc.layout {
            Some(layout) => (layout.0.clone(), layout.1.clone()),
            None => {
                let layouts = self.layouts_of(used_by(desc.module, stage, desc.entry_point));
                (self.layout_of(&layouts), layouts)
            }
        };
        let core = &self.0.core;
        let options = &desc.compilation_options;
        let made = match cooked(core, desc.module, stage, desc.entry_point, options, &layout) {
            Err(error) => {
                self.0.errors.invalid(format!("{label}: {error}"));
                None
            }
            Ok((entry_point, words)) => {
                let stage = pipeline::Stage {
                    words: &words,
                    entry_point: &entry_point,
                };
                let device = core.raw.clone();
                Some(pipeline::ComputePipeline::new(
                    device, desc.label, &layout, &stage,
                ))
            }
        };
        let made = Counted::new(core, |c| &c.compute_pipelines, made);
        ComputePipeline(Kept::new(core, made), layouts, Arc::downgrade(&self.0))
    }

    fn layouts_of(&self, used: Vec<(u32, BindGroupLayoutEntry)>) -> Layouts {
        let groups = used.iter().map(|(group, _)| group + 1).max().unwrap_or(0);
        let of = |group| {
            let entries = used.iter().filter(|(of, _)| *of == group);
            let entries: Vec<_> = entries.map(|(_, entry)| *entry).collect();
            Some(self.group_layout(&entries))
        };
        (0..groups).map(of).collect()
    }
}

fn sampler_info(desc: &SamplerDescriptor<'_>) -> vk::SamplerCreateInfo<'static> {
    use crate::gpu::{
        AddressMode as A, FilterMode as F, MipmapFilterMode as M, SamplerBorderColor as B,
    };
    let address = |mode| match mode {
        A::ClampToEdge => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        A::Repeat => vk::SamplerAddressMode::REPEAT,
        A::MirrorRepeat => vk::SamplerAddressMode::MIRRORED_REPEAT,
        A::ClampToBorder => vk::SamplerAddressMode::CLAMP_TO_BORDER,
    };
    let filter = |mode| match mode {
        F::Nearest => vk::Filter::NEAREST,
        F::Linear => vk::Filter::LINEAR,
    };
    // As wgpu-hal's `create_sampler`.
    let mut info = vk::SamplerCreateInfo::default()
        .mag_filter(filter(desc.mag_filter))
        .min_filter(filter(desc.min_filter))
        .mipmap_mode(match desc.mipmap_filter {
            M::Nearest => vk::SamplerMipmapMode::NEAREST,
            M::Linear => vk::SamplerMipmapMode::LINEAR,
        })
        .address_mode_u(address(desc.address_mode_u))
        .address_mode_v(address(desc.address_mode_v))
        .address_mode_w(address(desc.address_mode_w))
        .min_lod(desc.lod_min_clamp)
        .max_lod(desc.lod_max_clamp);
    if let Some(function) = desc.compare {
        info = info
            .compare_enable(true)
            .compare_op(convert::compare(function));
    }
    if desc.anisotropy_clamp != 1 {
        info = info
            .anisotropy_enable(true)
            .max_anisotropy(desc.anisotropy_clamp as f32);
    }
    if let Some(color) = desc.border_color {
        info = info.border_color(match color {
            B::TransparentBlack => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
            B::OpaqueBlack => vk::BorderColor::FLOAT_OPAQUE_BLACK,
            B::OpaqueWhite => vk::BorderColor::FLOAT_OPAQUE_WHITE,
            B::Zero => panic!("gpu: no custom border colour"),
        });
    }
    info
}

// ------------------------------------------------------------ layouts from shaders

/// The bindings an entry point uses, for a pipeline without a layout.
fn used_by(
    module: &ShaderModule,
    kind: naga::ShaderStage,
    entry: Option<&str>,
) -> Vec<(u32, BindGroupLayoutEntry)> {
    let Ok((module, info)) = &module.0.parsed else {
        return Vec::new();
    };
    let mut points = module.entry_points.iter();
    let Some(index) = points.position(|p| p.stage == kind && entry.is_none_or(|e| e == p.name))
    else {
        return Vec::new();
    };
    let used = info.get_entry_point(index);
    let variables = module.global_variables.iter();
    let variables = variables.filter(|(handle, _)| !used[*handle].is_empty());
    let entries = variables.filter_map(|(_, variable)| {
        let binding = variable.binding.as_ref()?;
        let entry = BindGroupLayoutEntry {
            binding: binding.binding,
            visibility: stage_of(kind),
            ty: binding_type(&module.types[variable.ty].inner, variable.space),
            count: None,
        };
        Some((binding.group, entry))
    });
    entries.collect()
}

fn merge(all: &mut Vec<(u32, BindGroupLayoutEntry)>, more: Vec<(u32, BindGroupLayoutEntry)>) {
    for (group, entry) in more {
        match all
            .iter_mut()
            .find(|(g, e)| *g == group && e.binding == entry.binding)
        {
            Some((_, before)) => before.visibility |= entry.visibility,
            None => all.push((group, entry)),
        }
    }
}

fn binding_type(ty: &naga::TypeInner, space: naga::AddressSpace) -> crate::gpu::BindingType {
    use crate::gpu::{BindingType as B, TextureSampleType as S, TextureViewDimension as D};
    match ty {
        naga::TypeInner::Sampler { comparison } => B::Sampler(if *comparison {
            crate::gpu::SamplerBindingType::Comparison
        } else {
            crate::gpu::SamplerBindingType::Filtering
        }),
        naga::TypeInner::AccelerationStructure { .. } => B::AccelerationStructure {
            vertex_return: false,
        },
        naga::TypeInner::Image {
            dim,
            arrayed,
            class,
        } => {
            let view_dimension = match (dim, arrayed) {
                (naga::ImageDimension::D1, _) => D::D1,
                (naga::ImageDimension::D2, false) => D::D2,
                (naga::ImageDimension::D2, true) => D::D2Array,
                (naga::ImageDimension::D3, _) => D::D3,
                (naga::ImageDimension::Cube, false) => D::Cube,
                (naga::ImageDimension::Cube, true) => D::CubeArray,
            };
            let texture = |sample_type, multisampled| B::Texture {
                sample_type,
                view_dimension,
                multisampled,
            };
            match *class {
                naga::ImageClass::Depth { multi } => texture(S::Depth, multi),
                naga::ImageClass::Sampled { kind, multi } => {
                    let sample_type = match kind {
                        naga::ScalarKind::Uint => S::Uint,
                        naga::ScalarKind::Sint => S::Sint,
                        _ => S::Float { filterable: true },
                    };
                    texture(sample_type, multi)
                }
                naga::ImageClass::Storage { access, .. } => B::StorageTexture {
                    access: if access.contains(naga::StorageAccess::STORE) {
                        crate::gpu::StorageTextureAccess::ReadWrite
                    } else {
                        crate::gpu::StorageTextureAccess::ReadOnly
                    },
                    // A Vulkan binding does not know the format, and nothing here reads it.
                    format: crate::gpu::TextureFormat::Rgba8Unorm,
                    view_dimension,
                },
                naga::ImageClass::External => panic!("gpu: no external textures"),
            }
        }
        _ => B::Buffer {
            ty: match space {
                naga::AddressSpace::Storage { access } => crate::gpu::BufferBindingType::Storage {
                    read_only: !access.contains(naga::StorageAccess::STORE),
                },
                _ => crate::gpu::BufferBindingType::Uniform,
            },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
    }
}

/// For `Buffer`'s users in this folder.
pub(super) fn raw_buffer(buffer: &Buffer) -> vk::Buffer {
    buffer.raw().raw
}

/// A pipeline cache. This backend keeps none yet: a descriptor's `cache` is `None`.
#[derive(Clone, Debug)]
pub struct PipelineCache(());
