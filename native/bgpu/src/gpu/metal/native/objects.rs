//! What draws and dispatches are made with.

use super::fresh::FreshGroup;
use super::queue::Queue;
use super::queue::Shared;
use super::Device;
use crate::gpu::descriptors::*;
use crate::gpu::life::Life;
use crate::gpu::mapping::{MappedMut, Mapping};
use crate::gpu::metal::{self, GroupLayout, Kept, Resource, ShaderSource};
use crate::gpu::types::{BufferDescriptor, BufferUsages};
use crate::gpu::HalCounters;
use crate::gpu::{BindGroupLayoutDescriptor, BufferMapState, MapMode};
use crate::gpu::{BindGroupLayoutEntry, SamplerDescriptor};
use objc2_metal::*;
use std::borrow::Cow;
use std::ops::{Bound, Deref, RangeBounds};
use std::sync::{Arc, Weak};

#[derive(Clone, Debug)]
pub struct Buffer(Kept<metal::Buffer>, Arc<Info>);

#[derive(Debug)]
struct Info {
    shared: Arc<Shared>,
    size: u64,
    usage: BufferUsages,
    /// For messages (`Buffer::name`).
    label: Option<Box<str>>,
    map: Arc<Mapping>,
    /// Destroyed (`destroy`).
    life: Life,
}

/// The same buffer, not the same contents.
impl PartialEq for Buffer {
    fn eq(&self, other: &Self) -> bool {
        self.0.same(&other.0)
    }
}
impl Eq for Buffer {}

impl Buffer {
    /// Not zeroed: that is the caller's.
    pub(super) fn new(shared: &Arc<Shared>, desc: &BufferDescriptor<'_>) -> Self {
        let raw = metal::new_buffer(&shared.raw, desc);
        // `MAP_READ` and `MAP_WRITE` buffers are shared with the CPU (`metal::new_buffer`).
        let seen = raw.storageMode() != MTLStorageMode::Private;
        let memory = (|c: &HalCounters| &c.buffer_memory) as fn(&HalCounters) -> &_;
        let mut with = shared.count(|c| &c.buffers, Some((memory, raw.length())));
        let kind = crate::gpu::memory::buffer_kind(desc.usage);
        with.push(Box::new(crate::gpu::memory::Held::new(kind, raw.length())));
        // Made by a destroyed device: invalid, and no error says so (`Device::destroy`).
        let life = Life::default();
        if shared.errors.is_lost() {
            life.invalidate();
        }
        Self(
            Kept::with(&shared.list, raw, with),
            Arc::new(Info {
                shared: shared.clone(),
                size: desc.size,
                usage: desc.usage,
                label: desc.label.map(Into::into),
                map: Arc::new(Mapping::new(desc.mapped_at_creation, seen, desc.size)),
                life,
            }),
        )
    }

    #[inline(always)]
    pub(super) fn raw(&self) -> &Kept<metal::Buffer> {
        &self.0
    }

    pub(crate) fn life(&self) -> &Life {
        &self.1.life
    }

    /// WebGPU's `destroy`. With `Validation::Full`, its memory is emptied once the work submitted
    /// so far is done, and a command buffer that names it is refused (`life.rs`); unless it is
    /// mapped now, as a range of it may still be held. Without it nothing is freed early: the
    /// memory goes with the last handle. Either way, mapping it is an error from now on.
    pub fn destroy(&self) {
        let shared = &self.1.shared;
        let unmapped = self.1.map.state() == BufferMapState::Unmapped;
        if self.1.life.destroy() && unmapped && shared.errors.full() {
            let buffer = (*self.0).clone();
            shared.list.push(Box::new(metal::Purge::Buffer(buffer)));
        }
    }

    #[inline(always)]
    pub fn size(&self) -> u64 {
        self.1.size
    }

    pub fn usage(&self) -> BufferUsages {
        self.1.usage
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
    pub fn slice(&self, range: impl RangeBounds<u64>) -> BufferSlice<'_> {
        let from = match range.start_bound() {
            Bound::Included(at) => *at,
            Bound::Excluded(at) => at + 1,
            Bound::Unbounded => 0,
        };
        let to = match range.end_bound() {
            Bound::Included(to) => to + 1,
            Bound::Excluded(to) => *to,
            Bound::Unbounded => self.1.size,
        };
        // Past the buffer: a validation error, and the part that is in it.
        let (from, to) = if from <= to && to <= self.1.size {
            (from, to)
        } else {
            self.invalid(format!("slice: {from}..{to} of {}", self.name()));
            let from = from.min(self.1.size);
            (from, to.clamp(from, self.1.size))
        };
        BufferSlice {
            buffer: self,
            offset: from,
            size: to - from,
        }
    }

    /// Unmapped. A buffer mapped when made in private storage gets the CPU's copy, through the
    /// queue's `write_buffer` (`mapping.rs`); a shared one is the memory the GPU sees, so there is
    /// nothing else to do.
    pub fn unmap(&self) {
        if let Some(bytes) = self.1.map.unmap() {
            Queue(self.1.shared.clone()).write_buffer(self, 0, &bytes);
        }
    }

    /// Its label, or its size, for messages: not its handles.
    pub(super) fn name(&self) -> String {
        match &self.1.label {
            Some(label) => format!("buffer {label:?}"),
            None => format!("an unlabeled buffer of {} bytes", self.1.size),
        }
    }

    /// A validation error of this buffer's device.
    fn invalid(&self, message: String) {
        self.1.shared.errors.invalid(message);
    }

    /// Where the buffer's mapping is (WebGPU's `mapState`).
    pub fn map_state(&self) -> BufferMapState {
        self.1.map.state()
    }
}

/// Part of a buffer, to draw from or to map.
#[derive(Clone, Copy, Debug)]
pub struct BufferSlice<'a> {
    pub(super) buffer: &'a Buffer,
    pub(super) offset: u64,
    size: u64,
}

impl<'a> BufferSlice<'a> {
    /// Calls back in the first poll after all that is submitted now is done (`mapping.rs`). The
    /// buffer's state is `Pending` until then, and `Mapped` after.
    pub fn map_async(
        &self,
        _mode: MapMode,
        callback: impl FnOnce(Result<(), crate::gpu::BufferAsyncError>) + Send + 'static,
    ) {
        if self.buffer.1.life.destroyed() {
            let name = self.buffer.name();
            self.buffer
                .invalid(format!("map_async: {name} is destroyed"));
            return callback(Err(crate::gpu::BufferAsyncError));
        }
        // A destroyed or lost device maps nothing.
        if self.buffer.1.shared.errors.is_lost() {
            return callback(Err(crate::gpu::BufferAsyncError));
        }
        let map = self.buffer.1.map.clone();
        map.pending();
        self.buffer.1.shared.when_done(Box::new(move || {
            map.mapped();
            callback(Ok(()))
        }));
    }

    /// After `map_async` has called back, or on a buffer mapped when made. Otherwise a validation
    /// error, and zeros.
    pub fn get_mapped_range(&self) -> Mapped<'a> {
        Mapped(match self.start("read") {
            Some(start) => {
                Cow::Borrowed(unsafe { std::slice::from_raw_parts(start, self.size as usize) })
            }
            None => Cow::Owned(vec![0; self.size as usize]),
        })
    }

    /// To write: a buffer with `MAP_WRITE` after `map_async` has called back, or one mapped when
    /// made. Otherwise a validation error, and bytes that go nowhere.
    pub fn get_mapped_range_mut(&self) -> MappedMut<'a> {
        match self.start("write") {
            Some(start) => unsafe { MappedMut::new(start, self.size) },
            None => MappedMut::nowhere(self.size),
        }
    }

    /// The first byte of the slice in shared storage, or in the CPU's copy of a buffer mapped when
    /// made.
    fn start(&self, to: &str) -> Option<*mut u8> {
        if self.buffer.1.life.destroyed() {
            let name = self.buffer.name();
            self.buffer
                .invalid(format!("{name} is destroyed: it cannot be mapped to {to}"));
            return None;
        }
        if let Some(start) = self.buffer.1.map.made_bytes(self.offset, self.size) {
            return Some(start);
        }
        let state = self.buffer.1.map.state();
        if state != BufferMapState::Mapped {
            let buffer = self.buffer;
            buffer.invalid(format!(
                "{} is {state:?}, not mapped: it cannot be mapped to {to}",
                buffer.name()
            ));
            return None;
        }
        let start = self.buffer.0.contents().as_ptr().cast::<u8>();
        Some(unsafe { start.add(self.offset as usize) })
    }
}

/// Bytes of a buffer the GPU is done with.
#[derive(Debug)]
pub struct Mapped<'a>(Cow<'a, [u8]>);

impl Deref for Mapped<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.0
    }
}

#[derive(Clone, Debug)]
pub struct ShaderModule(Arc<ShaderSource>);

#[derive(Clone, Debug)]
pub struct BindGroupLayout(Arc<GroupLayout>);

#[derive(Clone, Debug)]
pub struct BindGroup(
    pub(super) Kept<metal::BindGroup>,
    pub(super) Option<Arc<FreshGroup>>,
    /// Its label and the parts of textures it shows, while the checks are on
    /// (gpu/usage_check.rs).
    pub(super) Option<Arc<(Option<Box<str>>, Vec<crate::gpu::usage_check::Part>)>>,
    /// Of the buffers and textures it names, with `Validation::Full` (`life.rs`).
    pub(super) Arc<[Life]>,
);

impl BindGroup {
    /// What it names, for the message when one is destroyed (`life.rs`).
    pub(super) fn name(&self) -> String {
        let label = self.2.as_ref().and_then(|shown| shown.0.as_deref());
        let label = label.unwrap_or("(unlabeled)");
        format!("a buffer or texture of bind group `{label}`")
    }
}

#[derive(Clone, Debug)]
pub struct PipelineLayout(Arc<[Option<Arc<GroupLayout>>]>);

#[derive(Clone, Debug)]
pub struct RenderPipeline(
    pub(super) Kept<metal::RenderPipeline>,
    Arc<[Option<Arc<GroupLayout>>]>,
    /// For `get_bind_group_layout`'s empty layouts. Not counted: an object must not keep its
    /// device's owner alive from the list of dropped objects.
    std::sync::Weak<Shared>,
);

#[derive(Clone, Debug)]
pub struct ComputePipeline(
    pub(super) Kept<metal::ComputePipeline>,
    Arc<[Option<Arc<GroupLayout>>]>,
    /// For `get_bind_group_layout`'s empty layouts. Not counted: an object must not keep its
    /// device's owner alive from the list of dropped objects.
    std::sync::Weak<Shared>,
);

#[derive(Clone, Debug)]
pub struct Sampler(metal::Sampler);

/// What a sampler is made from, without its label.
pub type SamplerKey = SamplerDescriptor<'static>;

/// `get_bind_group_layout` of either kind of pipeline, as WebGPU's: the layout of group `index`,
/// and an empty one for a group its layout leaves out. At the device's `max_bind_groups` or past
/// it, a validation error, and an empty layout.
fn group_layout(
    layouts: &[Option<Arc<GroupLayout>>],
    device: &Weak<Shared>,
    index: u32,
) -> BindGroupLayout {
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

fn stage(
    module: &ShaderModule,
    entry: Option<&str>,
    options: &crate::gpu::PipelineCompilationOptions<'_>,
) -> metal::Stage {
    let constants = options.constants.iter();
    metal::Stage {
        shader: module.0.clone(),
        entry: entry.map(str::to_owned),
        constants: constants
            .map(|(name, value)| (name.to_string(), *value))
            .collect(),
    }
}

fn check(shared: &Shared, label: crate::gpu::Label<'_>, built: Result<(), metal::BuildError>) {
    let label = label.unwrap_or("(unlabeled)");
    match built {
        Ok(()) => {}
        Err(metal::BuildError::Shader(error)) => shared.errors.invalid(format!("{label}: {error}")),
        Err(metal::BuildError::Metal(error)) => shared.errors.failed(format!("{label}: {error}")),
    }
}

impl Device {
    pub fn create_shader_module(
        &self,
        desc: crate::gpu::ShaderModuleDescriptor<'_>,
    ) -> ShaderModule {
        let source = match &desc.source {
            crate::gpu::ShaderSource::Wgsl(text) => ShaderSource::new(text),
        };
        if let Err(error) = source.parsed() {
            self.0
                .errors
                .invalid(format!("shader {:?}: {error}", desc.label));
        }
        ShaderModule(source.into())
    }

    /// The same one for the same description: Metal has a limit on samplers.
    pub fn create_sampler(&self, desc: &SamplerDescriptor<'_>) -> Sampler {
        let key = SamplerDescriptor {
            label: None,
            ..desc.clone()
        };
        let mut samplers = self.0.samplers.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, sampler)) = samplers.iter().find(|(before, _)| *before == key) {
            return Sampler(sampler.clone());
        }
        let sampler = metal::create_sampler(&self.0.raw, desc);
        samplers.push((key, sampler.clone()));
        Sampler(sampler)
    }

    pub fn create_bind_group_layout(
        &self,
        desc: &BindGroupLayoutDescriptor<'_>,
    ) -> BindGroupLayout {
        crate::gpu::limit_check::enforce(|| {
            crate::gpu::limit_check::group(desc.label, desc.entries, &self.limits())
        });
        BindGroupLayout(GroupLayout::new(self.0.raw.clone(), desc.entries).into())
    }

    pub fn create_bind_group(&self, desc: &BindGroupDescriptor<'_>) -> BindGroup {
        crate::gpu::limit_check::enforce(|| {
            let layout = &desc.layout.0.entries;
            crate::gpu::limit_check::bind_group(desc.label, layout, desc.entries, &self.limits())
        });
        use BindingResource as R;
        let mut fresh = Vec::new();
        for entry in desc.entries {
            let views = match &entry.resource {
                R::TextureView(view) => std::slice::from_ref(view),
                R::TextureViewArray(views) => *views,
                _ => continue,
            };
            let textures = views.iter().map(|view| view.texture());
            fresh.extend(textures.filter(|texture| texture.is_fresh()).cloned());
        }
        let full = self.0.errors.full();
        let shown = (full || crate::gpu::limit_check::on()).then(|| {
            let views = desc.entries.iter().flat_map(|entry| match &entry.resource {
                R::TextureView(view) => std::slice::from_ref(view),
                R::TextureViewArray(views) => *views,
                _ => &[],
            });
            let parts = views.map(|view| view.part(false)).collect();
            Arc::new((crate::gpu::usage_check::label(desc.label, full), parts))
        });
        let entries = desc.entries.iter().map(|entry| {
            let resource = match &entry.resource {
                R::Buffer(binding) => Resource::Buffer {
                    buffer: (**binding.buffer.raw()).clone(),
                    offset: binding.offset,
                    size: binding
                        .size
                        .map_or(binding.buffer.size() - binding.offset, |size| size.get()),
                },
                R::Sampler(sampler) => Resource::Sampler(sampler.0.clone()),
                R::TextureView(view) => Resource::Texture(view.raw().clone()),
                R::TextureViewArray(views) => {
                    Resource::TextureArray(views.iter().map(|view| view.raw().clone()).collect())
                }
                R::SamplerArray(samplers) => {
                    Resource::SamplerArray(samplers.iter().map(|s| s.0.clone()).collect())
                }
                R::AccelerationStructure(scene) => Resource::Scene(scene.scene().clone()),
            };
            (entry.binding, resource)
        });
        let group = metal::BindGroup::new(desc.layout.0.clone(), entries.collect());
        // For another index with fewer slots it may be made again, when first set there.
        objc2::rc::autoreleasepool(|_| group.encoded(0));
        let with = self.0.count(|c| &c.bind_groups, None);
        BindGroup(
            Kept::with(&self.0.list, group, with),
            FreshGroup::new(fresh),
            shown,
            match self.0.errors.full() {
                true => crate::gpu::life::lives(desc).into(),
                false => Arc::from([]),
            },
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
        PipelineLayout(
            layouts
                .map(|layout| layout.map(|layout| layout.0.clone()))
                .collect(),
        )
    }

    pub fn create_render_pipeline(&self, desc: &RenderPipelineDescriptor<'_>) -> RenderPipeline {
        let vertex = &desc.vertex;
        let source = metal::RenderPipelineSource {
            label: desc.label.unwrap_or("(unlabeled)").to_owned(),
            layouts: match desc.layout {
                Some(layout) => layout.0.to_vec(),
                None => {
                    let mut used = used_by(
                        vertex.module,
                        crate::gpu::ShaderStages::VERTEX,
                        vertex.entry_point,
                    );
                    if let Some(fragment) = &desc.fragment {
                        let stage = crate::gpu::ShaderStages::FRAGMENT;
                        merge(
                            &mut used,
                            used_by(fragment.module, stage, fragment.entry_point),
                        );
                    }
                    self.layouts_of(used)
                }
            },
            vertex: stage(
                vertex.module,
                vertex.entry_point,
                &vertex.compilation_options,
            ),
            buffers: vertex
                .buffers
                .iter()
                .map(|b| (b.array_stride, b.step_mode, b.attributes.to_vec()))
                .collect(),
            primitive: desc.primitive,
            depth: desc.depth_stencil.clone(),
            samples: desc.multisample.count,
            fragment: desc.fragment.as_ref().map(|fragment| {
                let options = &fragment.compilation_options;
                (
                    stage(fragment.module, fragment.entry_point, options),
                    fragment.targets.to_vec(),
                )
            }),
        };
        // A state of a feature the device was not asked for (`Validation::Full`): not built.
        let refused = match self.0.errors.full() {
            true => crate::gpu::feature_check::render_pipeline(self.0.features, desc),
            false => None,
        };
        let (pipeline, built) = match refused {
            Some(why) => {
                let label = desc.label.unwrap_or("(unlabeled)");
                self.0.errors.invalid(format!("{label}: {why}"));
                (metal::RenderPipeline::unbuilt(), Ok(()))
            }
            None => metal::RenderPipeline::new(&self.0.raw, &source),
        };
        check(&self.0, desc.label, built);
        let with = self.0.count(|c| &c.render_pipelines, None);
        RenderPipeline(
            Kept::with(&self.0.list, pipeline, with),
            source.layouts.into(),
            Arc::downgrade(&self.0),
        )
    }

    pub fn create_compute_pipeline(&self, desc: &ComputePipelineDescriptor<'_>) -> ComputePipeline {
        let layouts = match desc.layout {
            Some(layout) => layout.0.clone(),
            None => {
                let stage = crate::gpu::ShaderStages::COMPUTE;
                self.layouts_of(used_by(desc.module, stage, desc.entry_point))
                    .into()
            }
        };
        let (pipeline, built) = metal::ComputePipeline::new(
            &self.0.raw,
            desc.label.unwrap_or("(unlabeled)"),
            &layouts,
            &stage(desc.module, desc.entry_point, &desc.compilation_options),
        );
        check(&self.0, desc.label, built);
        let with = self.0.count(|c| &c.compute_pipelines, None);
        ComputePipeline(
            Kept::with(&self.0.list, pipeline, with),
            layouts,
            Arc::downgrade(&self.0),
        )
    }

    fn layouts_of(&self, used: Vec<(u32, BindGroupLayoutEntry)>) -> Vec<Option<Arc<GroupLayout>>> {
        let groups = used.iter().map(|(group, _)| group + 1).max().unwrap_or(0);
        let of = |group| {
            let entries = used.iter().filter(|(of, _)| *of == group);
            let entries: Vec<_> = entries.map(|(_, entry)| *entry).collect();
            Some(GroupLayout::new(self.0.raw.clone(), &entries).into())
        };
        (0..groups).map(of).collect()
    }
}

// ------------------------------------------------------------ layouts from shaders

/// The bindings an entry point uses, for a pipeline without a layout.
fn used_by(
    module: &ShaderModule,
    stage: crate::gpu::ShaderStages,
    entry: Option<&str>,
) -> Vec<(u32, BindGroupLayoutEntry)> {
    let Ok((module, info)) = module.0.parsed() else {
        return Vec::new();
    };
    let kind = match stage {
        crate::gpu::ShaderStages::VERTEX => naga::ShaderStage::Vertex,
        crate::gpu::ShaderStages::FRAGMENT => naga::ShaderStage::Fragment,
        _ => naga::ShaderStage::Compute,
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
            visibility: stage,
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
                    // Metal's bindings do not know the format, and nothing here reads it.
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

/// A pipeline cache. This backend keeps none yet: a descriptor's `cache` is `None`.
#[derive(Clone, Debug)]
pub struct PipelineCache(());
