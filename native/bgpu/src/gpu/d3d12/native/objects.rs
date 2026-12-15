//! What is drawn with: shaders, samplers, bind groups, root signatures, pipelines.
//!
//! A bind group layout is a descriptor table of views (and, if it has samplers, the view of
//! its buffer of sampler indices last), plus a root descriptor for each buffer with a dynamic
//! offset. A bind group is a range of the shader-visible heap, filled when it is made. A
//! pipeline layout is a root signature: first the three constants naga adds (first vertex,
//! first instance, other), then the device's sampler heap if a group has samplers, then each
//! group's table and root descriptors. Registers are those `cook::register` gives, in the
//! space of the group, as the shaders were cooked.
//!
//! Shaders are cooked from WGSL when a pipeline is made, by naga and DXC in the program, or
//! taken from the pack `bloom-cook` made (`cooked.rs`).

use super::buffer::Buffer;
use super::core::{must, Com, Core, Kept};
use super::counts::Counted;
use super::descriptors::{Indices, Range as HeapRange};
use super::device::Shared;
use super::recorder::{self, ImageState, Layout};
use super::{convert, Device};
use crate::gpu::d3d12::cook::{self, Own, SAMPLER_HEAP, SAMPLER_INDEX_REGISTER, SPECIAL_SPACE};
use crate::gpu::d3d12::cooked;
use crate::gpu::descriptors::{
    BindGroupDescriptor, BindingResource, ComputePipelineDescriptor, PipelineLayoutDescriptor,
    RenderPipelineDescriptor,
};
use crate::gpu::{
    BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingType, BufferBindingType,
    SamplerDescriptor,
};
use std::any::Any;
use std::ops::Range;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Weak};
use windows::core::{Interface, PCSTR};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

#[derive(Clone, Debug)]
pub struct ShaderModule(Arc<Source>);

/// A pipeline cache. This backend keeps none yet: a descriptor's `cache` is `None`.
#[derive(Clone, Debug)]
pub struct PipelineCache(());

/// WGSL, and what naga made of it if it is right.
pub struct Source {
    text: String,
    hash: crate::gpu::cooked::Key,
    parsed: Result<(naga::Module, naga::valid::ModuleInfo), String>,
}

impl std::fmt::Debug for Source {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Source({} bytes)", self.text.len())
    }
}

// ------------------------------------------------------------------ layouts of groups

/// A buffer bound by its address, with a dynamic offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Root {
    Cbv,
    Srv,
    Uav,
}

/// Where a binding goes.
#[derive(Clone, Copy, Debug)]
pub enum Place {
    /// In the table, from `at`, `count` views.
    Table { at: u32, count: u32 },
    /// In the buffer of sampler indices, from `at`.
    Sampler { at: u32 },
    /// The `index`th root descriptor of the group.
    Root { index: usize },
}

#[derive(Debug)]
pub struct GroupLayout {
    /// By binding.
    pub entries: Vec<BindGroupLayoutEntry>,
    /// The same order.
    pub places: Vec<Place>,
    /// Views in the table, the buffer of sampler indices among them.
    pub table: u32,
    /// Where the view of the buffer of sampler indices is in the table, and how many indices.
    pub indices: Option<(u32, u32)>,
    pub roots: Vec<(u32, Root)>,
    /// (binding, length) of the arrays, for `cook::register`.
    pub arrays: Vec<(u32, u32)>,
}

fn range_type(ty: &BindingType) -> D3D12_DESCRIPTOR_RANGE_TYPE {
    match ty {
        BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            ..
        } => D3D12_DESCRIPTOR_RANGE_TYPE_CBV,
        BindingType::Buffer {
            ty: BufferBindingType::Storage { read_only: true },
            ..
        }
        | BindingType::Texture { .. }
        | BindingType::AccelerationStructure { .. } => D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        BindingType::Buffer {
            ty: BufferBindingType::Storage { read_only: false },
            ..
        }
        | BindingType::StorageTexture { .. } => D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
        BindingType::Sampler(_) => D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER,
        BindingType::ExternalTexture => panic!("gpu: no external textures"),
    }
}

impl GroupLayout {
    pub fn new(entries: &[BindGroupLayoutEntry]) -> Arc<Self> {
        let mut entries = entries.to_vec();
        entries.sort_by_key(|entry| entry.binding);
        let arrays: Vec<(u32, u32)> = entries
            .iter()
            .filter_map(|e| e.count.map(|count| (e.binding, count.get())))
            .collect();
        let mut table = 0;
        let mut samplers = 0;
        let mut roots = Vec::new();
        let places = entries
            .iter()
            .map(|entry| {
                let count = entry.count.map_or(1, |c| c.get());
                match entry.ty {
                    BindingType::Buffer {
                        ty,
                        has_dynamic_offset: true,
                        ..
                    } => {
                        let kind = match ty {
                            BufferBindingType::Uniform => Root::Cbv,
                            BufferBindingType::Storage { read_only: true } => Root::Srv,
                            BufferBindingType::Storage { read_only: false } => Root::Uav,
                        };
                        roots.push((entry.binding, kind));
                        Place::Root {
                            index: roots.len() - 1,
                        }
                    }
                    BindingType::Sampler(_) => {
                        let at = register(&arrays, entry.binding);
                        samplers = samplers.max(at + count);
                        Place::Sampler { at }
                    }
                    _ => {
                        table += count;
                        Place::Table {
                            at: table - count,
                            count,
                        }
                    }
                }
            })
            .collect();
        let indices = (samplers > 0).then(|| {
            table += 1;
            (table - 1, samplers)
        });
        Arc::new(Self {
            entries,
            places,
            table,
            indices,
            roots,
            arrays,
        })
    }

    pub fn entry(&self, binding: u32) -> (&BindGroupLayoutEntry, Place) {
        let at = self
            .entries
            .binary_search_by_key(&binding, |entry| entry.binding);
        let at = at.unwrap_or_else(|_| panic!("gpu: the layout has no binding {binding}"));
        (&self.entries[at], self.places[at])
    }

    /// This group's ranges of the table, in `space`.
    fn ranges(&self, space: u32) -> Vec<D3D12_DESCRIPTOR_RANGE> {
        let mut out = Vec::new();
        for (entry, place) in self.entries.iter().zip(&self.places) {
            if let Place::Table { at, count } = place {
                out.push(D3D12_DESCRIPTOR_RANGE {
                    RangeType: range_type(&entry.ty),
                    NumDescriptors: *count,
                    BaseShaderRegister: register(&self.arrays, entry.binding),
                    RegisterSpace: space,
                    OffsetInDescriptorsFromTableStart: *at,
                });
            }
        }
        if let Some((at, _)) = self.indices {
            out.push(D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: 1,
                BaseShaderRegister: SAMPLER_INDEX_REGISTER,
                RegisterSpace: space,
                OffsetInDescriptorsFromTableStart: at,
            });
        }
        out
    }
}

/// `cook::register` for one group's arrays.
fn register(arrays: &[(u32, u32)], binding: u32) -> u32 {
    let before = arrays.iter().filter(|(b, _)| *b < binding);
    binding + before.map(|(_, length)| length - 1).sum::<u32>()
}

#[derive(Clone, Debug)]
pub struct BindGroupLayout(Kept<Arc<GroupLayout>>);

// ------------------------------------------------------------------ bind groups

/// A texture a bind group shows to shaders, and the layout it must be in for that.
#[derive(Debug)]
pub struct Shown {
    pub image: Arc<ImageState>,
    pub mips: Range<u32>,
    pub layers: Range<u32>,
    pub layout: Layout,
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
    pub layout: Arc<GroupLayout>,
    /// The table's first descriptor for shaders.
    pub table: D3D12_GPU_DESCRIPTOR_HANDLE,
    range: HeapRange,
    indices: Option<Indices>,
    /// Addresses of the buffers bound with a dynamic offset, in the layout's order.
    pub roots: Vec<u64>,
    pub shown: Box<[Shown]>,
    /// The buffers and storage textures it binds, and whether shaders may write them
    /// (`recorder::hazard`).
    pub uses: Box<[recorder::Use]>,
    /// The pass that last asked for the layouts of `shown`.
    pub pass: AtomicU64,
    /// Its label while the checks are on (gpu/usage_check.rs).
    pub label: Option<Box<str>>,
    core: Arc<Core>,
    _named: Vec<Box<dyn Any + Send + Sync>>,
}

// SAFETY: plain numbers and objects that are shared.
unsafe impl Send for Group {}
unsafe impl Sync for Group {}

impl Drop for Group {
    fn drop(&mut self) {
        self.core.gpu_heap.give_back(self.range);
        if let Some(indices) = self.indices.take() {
            self.core.indices.give_back(indices);
        }
    }
}

impl std::fmt::Debug for Group {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Group({:?})", self.range)
    }
}

#[derive(Clone, Debug)]
pub struct BindGroup(pub(super) Kept<Counted<Group>>);

// ------------------------------------------------------------------ root signatures

/// Where a group goes in a root signature.
#[derive(Clone, Debug, Default)]
pub struct GroupParams {
    pub table: Option<u32>,
    pub roots: Vec<u32>,
}

pub struct Signature {
    pub raw: Com<ID3D12RootSignature>,
    /// The parameter of the sampler heap's tables.
    pub samplers: Option<u32>,
    pub groups: Vec<GroupParams>,
    /// (group, binding, length) of the arrays, for the cooker.
    pub arrays: Vec<(u32, u32, u32)>,
    /// (group, binding) of the uniform buffers with a dynamic offset.
    pub dynamic_uniforms: Vec<(u32, u32)>,
    /// The command signatures of indirect draws, not indexed and indexed (`indirect.rs`).
    draws: std::sync::OnceLock<[Com<ID3D12CommandSignature>; 2]>,
}

impl std::fmt::Debug for Signature {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Signature({} groups)", self.groups.len())
    }
}

/// The root parameter of naga's three constants.
pub const SPECIAL: u32 = 0;

impl Signature {
    fn new(core: &Core, layouts: Vec<Arc<GroupLayout>>) -> Self {
        let mut ranges: Vec<Vec<D3D12_DESCRIPTOR_RANGE>> = Vec::new();
        for (group, layout) in layouts.iter().enumerate() {
            ranges.push(layout.ranges(group as u32));
        }
        let sampler_ranges = [
            D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER,
                NumDescriptors: SAMPLER_HEAP,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 0,
            },
            D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER,
                NumDescriptors: SAMPLER_HEAP,
                BaseShaderRegister: SAMPLER_HEAP,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 0,
            },
        ];
        let all = D3D12_SHADER_VISIBILITY_ALL;
        let mut parameters = vec![D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: SPECIAL_SPACE as u32,
                    Num32BitValues: 3,
                },
            },
            ShaderVisibility: all,
        }];
        let samplers = layouts.iter().any(|l| l.indices.is_some()).then(|| {
            parameters.push(D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: 2,
                        pDescriptorRanges: sampler_ranges.as_ptr(),
                    },
                },
                ShaderVisibility: all,
            });
            parameters.len() as u32 - 1
        });
        let mut groups = Vec::new();
        let mut arrays = Vec::new();
        let mut dynamic_uniforms = Vec::new();
        for (group, layout) in layouts.iter().enumerate() {
            let space = group as u32;
            let mut params = GroupParams::default();
            let ranges = &ranges[group];
            if !ranges.is_empty() {
                parameters.push(D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                    Anonymous: D3D12_ROOT_PARAMETER_0 {
                        DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                            NumDescriptorRanges: ranges.len() as u32,
                            pDescriptorRanges: ranges.as_ptr(),
                        },
                    },
                    ShaderVisibility: all,
                });
                params.table = Some(parameters.len() as u32 - 1);
            }
            for (binding, kind) in &layout.roots {
                let kind_of = match kind {
                    Root::Cbv => D3D12_ROOT_PARAMETER_TYPE_CBV,
                    Root::Srv => D3D12_ROOT_PARAMETER_TYPE_SRV,
                    Root::Uav => D3D12_ROOT_PARAMETER_TYPE_UAV,
                };
                if *kind == Root::Cbv {
                    dynamic_uniforms.push((space, *binding));
                }
                parameters.push(D3D12_ROOT_PARAMETER {
                    ParameterType: kind_of,
                    Anonymous: D3D12_ROOT_PARAMETER_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR {
                            ShaderRegister: register(&layout.arrays, *binding),
                            RegisterSpace: space,
                        },
                    },
                    ShaderVisibility: all,
                });
                params.roots.push(parameters.len() as u32 - 1);
            }
            for (binding, length) in &layout.arrays {
                arrays.push((space, *binding, *length));
            }
            groups.push(params);
        }
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: parameters.len() as u32,
            pParameters: parameters.as_ptr(),
            NumStaticSamplers: 0,
            pStaticSamplers: std::ptr::null(),
            Flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
        };
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        let serialized = unsafe {
            D3D12SerializeRootSignature(
                &desc,
                D3D_ROOT_SIGNATURE_VERSION_1_0,
                &mut blob,
                Some(&mut error),
            )
        };
        if let Err(e) = serialized {
            let said = error.map(|e| blob_text(&e)).unwrap_or_default();
            panic!("gpu: a root signature: {e}: {said}");
        }
        let blob = blob.expect("serialized");
        let bytes = unsafe {
            std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize())
        };
        let raw: ID3D12RootSignature = must(
            unsafe { core.raw.CreateRootSignature(0, bytes) },
            "a root signature",
        );
        Self {
            raw: Com(raw),
            samplers,
            groups,
            arrays,
            dynamic_uniforms,
            draws: std::sync::OnceLock::new(),
        }
    }

    /// The command signature of indirect draws with this root signature.
    pub fn draws(&self, device: &ID3D12Device10, indexed: bool) -> &Com<ID3D12CommandSignature> {
        let draws = self.draws.get_or_init(|| {
            let made = |indexed| super::indirect::signature(device, &self.raw, indexed);
            [made(false), made(true)]
        });
        &draws[indexed as usize]
    }
}

fn blob_text(blob: &ID3DBlob) -> String {
    let bytes = unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize())
    };
    String::from_utf8_lossy(bytes).into_owned()
}

type Layouts = Arc<[Option<Kept<Arc<GroupLayout>>>]>;

#[derive(Clone)]
pub struct PipelineLayout(Kept<Arc<Signature>>, Layouts);

impl std::fmt::Debug for PipelineLayout {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PipelineLayout({:?})", self.0)
    }
}

// ------------------------------------------------------------------ pipelines

pub struct RawRender {
    pub raw: Com<ID3D12PipelineState>,
    pub signature: Arc<Signature>,
    pub topology: windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY,
    /// Bytes from one vertex to the next, by slot.
    pub strides: Vec<u32>,
    /// It blends with the blend constant (`targets::uses_blend_constant`).
    pub blend_constant: bool,
    /// The aspects it writes (`targets::writes`).
    pub writes: [bool; 2],
}

pub struct RawCompute {
    pub raw: Com<ID3D12PipelineState>,
    pub signature: Arc<Signature>,
}

/// None inside: it could not be made, and the error scope was told.
#[derive(Clone)]
pub struct RenderPipeline(
    pub(super) Kept<Counted<Option<RawRender>>>,
    Layouts,
    /// For `get_bind_group_layout`'s empty layouts. Not counted: an object must not keep its
    /// device's owner alive from the list of dropped objects.
    std::sync::Weak<Shared>,
);

#[derive(Clone)]
pub struct ComputePipeline(
    pub(super) Kept<Counted<Option<RawCompute>>>,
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

// ------------------------------------------------------------------ samplers

#[derive(Debug)]
pub struct RawSampler(Arc<Core>, pub u32);

impl Drop for RawSampler {
    fn drop(&mut self) {
        self.0.samplers.give_back(self.1);
    }
}

#[derive(Clone, Debug)]
pub struct Sampler(Kept<RawSampler>);

pub type SamplerKey = SamplerDescriptor<'static>;

fn stage_of(stage: naga::ShaderStage) -> crate::gpu::ShaderStages {
    match stage {
        naga::ShaderStage::Vertex => crate::gpu::ShaderStages::VERTEX,
        naga::ShaderStage::Fragment => crate::gpu::ShaderStages::FRAGMENT,
        _ => crate::gpu::ShaderStages::COMPUTE,
    }
}

/// One entry point as DXIL, and its name there.
fn cooked(
    core: &Core,
    module: &ShaderModule,
    stage: naga::ShaderStage,
    entry: Option<&str>,
    options: &crate::gpu::PipelineCompilationOptions<'_>,
    signature: &Signature,
    fragment_inputs: Option<Vec<u32>>,
) -> Result<(String, Vec<u8>), String> {
    let mut arrays = signature.arrays.clone();
    arrays.sort_unstable();
    let constants = options.constants.iter();
    let mut constants: Vec<_> = constants
        .map(|(name, value)| (name.to_string(), *value))
        .collect();
    constants.sort_by(|a, b| a.0.cmp(&b.0));
    let own = Own {
        fragment_inputs,
        dynamic_uniforms: signature.dynamic_uniforms.clone(),
        shader_model: core.shader_model,
    };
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
        own: own.bytes(),
    };
    let parsed = module.0.parsed.as_ref().ok().map(|(m, i)| (m, i));
    cooked::module(&request, module.0.hash, parsed)
}

fn bytecode(dxil: &[u8]) -> D3D12_SHADER_BYTECODE {
    D3D12_SHADER_BYTECODE {
        pShaderBytecode: dxil.as_ptr().cast(),
        BytecodeLength: dxil.len(),
    }
}

/// Names a root signature without counting it, for a description.
fn unowned(signature: &ID3D12RootSignature) -> std::mem::ManuallyDrop<Option<ID3D12RootSignature>> {
    unsafe { std::mem::transmute_copy(signature) }
}

impl Device {
    pub fn create_shader_module(
        &self,
        desc: crate::gpu::ShaderModuleDescriptor<'_>,
    ) -> ShaderModule {
        let crate::gpu::ShaderSource::Wgsl(text) = &desc.source;
        let text = text.to_string();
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

    /// The same one for the same description: the heap holds 2048.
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
        let (index, handle) = core.samplers.take();
        unsafe { core.raw.CreateSampler(&convert::sampler(desc), handle) };
        let sampler = Sampler(Kept::new(core, RawSampler(core.clone(), index)));
        samplers.push((key, sampler.clone()));
        sampler
    }

    fn group_layout(&self, entries: &[BindGroupLayoutEntry]) -> Kept<Arc<GroupLayout>> {
        Kept::new(&self.0.core, GroupLayout::new(entries))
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
        self.0.sweep();
        use BindingResource as R;
        let core = &self.0.core;
        let device = &core.raw;
        let layout: &Arc<GroupLayout> = &desc.layout.0;
        let range = core.gpu_heap.take(layout.table);
        let mut named: Vec<Box<dyn Any + Send + Sync>> = Vec::with_capacity(desc.entries.len());
        let mut shown = Vec::new();
        let mut uses: Vec<recorder::Use> = Vec::new();
        let mut roots = vec![0; layout.roots.len()];
        let mut indices = vec![0; layout.indices.map_or(0, |(_, n)| n as usize)];
        let mut filled = vec![false; layout.table as usize];
        let copy = |at: u32, from: D3D12_CPU_DESCRIPTOR_HANDLE| unsafe {
            let to = core.gpu_heap.cpu(range.start + at);
            device.CopyDescriptorsSimple(1, to, from, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        };
        let mut texture = |at: u32, storage: Option<bool>, view: &super::TextureView| {
            let raw = view.raw();
            let storage = storage.is_some();
            // A sampled depth texture too is in SHADER_RESOURCE, not DEPTH_STENCIL_READ: the
            // runtime refuses shader reads in that layout (`Close` fails, E_INVALIDARG), and a
            // depth target is never bound read-only here, so nothing needs both at once.
            let (from, layout) = match storage {
                true => (raw.uav, recorder::STORAGE),
                false => (raw.srv, recorder::SHADER_RESOURCE),
            };
            let from = from.unwrap_or_else(|| {
                panic!("gpu: a view bound as {layout:?} of a texture without that usage")
            });
            copy(at, from.handle);
            let image = view.state();
            shown.push(Shown {
                whole: raw.mips == (0..image.mips) && raw.layers == (0..image.layers),
                image: image.clone(),
                mips: raw.mips.clone(),
                layers: raw.layers.clone(),
                layout,
            });
        };
        for entry in desc.entries {
            let (layout_entry, place) = layout.entry(entry.binding);
            // Some(whether shaders may write it) for a storage texture.
            let storage = match layout_entry.ty {
                BindingType::StorageTexture { access, .. } => {
                    Some(access != crate::gpu::StorageTextureAccess::ReadOnly)
                }
                _ => None,
            };
            if let R::Buffer(binding) = &entry.resource {
                let writes = matches!(
                    layout_entry.ty,
                    BindingType::Buffer {
                        ty: crate::gpu::BufferBindingType::Storage { read_only: false },
                        ..
                    }
                );
                uses.push((binding.buffer.raw().raw.0.as_raw() as usize, writes));
            }
            match (&entry.resource, place) {
                (R::Buffer(binding), Place::Root { index, .. }) => {
                    named.push(Box::new(binding.buffer.raw().clone()));
                    roots[index] = binding.buffer.raw().address + binding.offset;
                }
                (R::Buffer(binding), Place::Table { at, .. }) => {
                    let buffer = binding.buffer.raw();
                    named.push(Box::new(buffer.clone()));
                    let size = binding
                        .size
                        .map_or(binding.buffer.size() - binding.offset, |s| s.get());
                    let to = core.gpu_heap.cpu(range.start + at);
                    filled[at as usize] = true;
                    write_buffer_view(core, &layout_entry.ty, buffer, binding.offset, size, to);
                }
                (R::Sampler(sampler), Place::Sampler { at }) => {
                    named.push(Box::new(sampler.0.clone()));
                    indices[at as usize] = sampler.0 .1;
                }
                (R::SamplerArray(samplers), Place::Sampler { at }) => {
                    for (n, sampler) in samplers.iter().enumerate() {
                        named.push(Box::new(sampler.0.clone()));
                        indices[at as usize + n] = sampler.0 .1;
                    }
                }
                (R::TextureView(view), Place::Table { at, .. }) => {
                    if let Some(writes) = storage {
                        uses.push((Arc::as_ptr(view.state()) as usize, writes));
                    }
                    named.push(Box::new((*view).clone()));
                    filled[at as usize] = true;
                    texture(at, storage, view);
                }
                (R::TextureViewArray(views), Place::Table { at, .. }) => {
                    for (n, view) in views.iter().enumerate() {
                        if let Some(writes) = storage {
                            uses.push((Arc::as_ptr(view.state()) as usize, writes));
                        }
                        named.push(Box::new((*view).clone()));
                        filled[at as usize + n] = true;
                        texture(at + n as u32, storage, view);
                    }
                }
                (R::AccelerationStructure(tlas), Place::Table { at, .. }) => {
                    // A view of the scene by its address, of no resource (`rays.rs`).
                    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: DXGI_FORMAT_UNKNOWN,
                        ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            RaytracingAccelerationStructure:
                                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV {
                                    Location: tlas.address(),
                                },
                        },
                    };
                    named.push(Box::new((*tlas).clone()));
                    filled[at as usize] = true;
                    let to = core.gpu_heap.cpu(range.start + at);
                    unsafe { device.CreateShaderResourceView(None, Some(&desc), to) };
                }
                (resource, place) => panic!(
                    "gpu: binding {} is {place:?} in its layout, and was given {resource:?}",
                    entry.binding
                ),
            }
        }
        let indices = layout.indices.map(|(at, count)| {
            let made = core.indices.take(device, &indices);
            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_UNKNOWN,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: made.first,
                        NumElements: count,
                        StructureByteStride: 4,
                        Flags: D3D12_BUFFER_SRV_FLAG_NONE,
                    },
                },
            };
            let resource: &ID3D12Resource =
                unsafe { ID3D12Resource::from_raw_borrowed(&made.resource) }
                    .expect("a buffer of indices");
            filled[at as usize] = true;
            let to = core.gpu_heap.cpu(range.start + at);
            unsafe { device.CreateShaderResourceView(resource, Some(&desc), to) };
            made
        });
        // The elements of arrays no view was given for: views of nothing.
        for (at, filled) in filled.iter().enumerate() {
            if !filled {
                copy(at as u32, core.null_view.handle);
            }
        }
        let group = Group {
            layout: layout.clone(),
            table: core.gpu_heap.gpu(range.start),
            range,
            indices,
            roots,
            shown: shown.into(),
            uses: uses.into(),
            pass: AtomicU64::new(0),
            label: crate::gpu::usage_check::label(desc.label, self.0.errors.full()),
            core: core.clone(),
            _named: named,
        };
        BindGroup(Kept::new(
            core,
            Counted::new(core, |c| &c.bind_groups, group),
        ))
    }

    fn layout_of(&self, layouts: &Layouts) -> Kept<Arc<Signature>> {
        let core = &self.0.core;
        let groups: Vec<Arc<GroupLayout>> = layouts
            .iter()
            .map(|layout| match layout {
                Some(layout) => Arc::clone(layout),
                None => GroupLayout::new(&[]),
            })
            .collect();
        Kept::new(core, Arc::new(Signature::new(core, groups)))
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
        self.0.sweep();
        let label = desc.label.unwrap_or("(unlabeled)");
        let vertex = &desc.vertex;
        let (signature, layouts): (Arc<Signature>, _) = match desc.layout {
            Some(layout) => (layout.0.shared().as_ref().clone(), layout.1.clone()),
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
                (self.layout_of(&layouts).shared().as_ref().clone(), layouts)
            }
        };
        let core = &*self.0.core;
        // The vertex stage writes what the fragment stage reads, and only that.
        let fragment_inputs = desc.fragment.as_ref().map(|fragment| {
            let Ok((module, _)) = &fragment.module.0.parsed else {
                return Vec::new();
            };
            let name = fragment.entry_point.map(str::to_owned).or_else(|| {
                let points = module.entry_points.iter();
                let mut of_stage = points.filter(|p| p.stage == naga::ShaderStage::Fragment);
                of_stage.next().map(|p| p.name.clone())
            });
            name.and_then(|name| cook::fragment_inputs(module, &name))
                .unwrap_or_default()
        });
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
            let vs = cooked(
                core,
                vertex.module,
                stage,
                vertex.entry_point,
                options,
                &signature,
                Some(fragment_inputs.clone().unwrap_or_default()),
            )?;
            let fs = match &desc.fragment {
                Some(fragment) => Some(cooked(
                    core,
                    fragment.module,
                    naga::ShaderStage::Fragment,
                    fragment.entry_point,
                    &fragment.compilation_options,
                    &signature,
                    None,
                )?),
                None => None,
            };
            Ok((vs, fs))
        };
        let made = match cook() {
            Err(error) => {
                self.0.errors.invalid(format!("{label}: {error}"));
                None
            }
            Ok((vs, fs)) => {
                match render_state(core, desc, &signature, &vs.1, fs.as_ref().map(|f| &f.1[..])) {
                    Ok(made) => Some(made),
                    Err(error) => {
                        self.0.errors.invalid(format!("{label}: {error}"));
                        None
                    }
                }
            }
        };
        let core = &self.0.core;
        let made = Kept::new(core, Counted::new(core, |c| &c.render_pipelines, made));
        RenderPipeline(made, layouts, Arc::downgrade(&self.0))
    }

    pub fn create_compute_pipeline(&self, desc: &ComputePipelineDescriptor<'_>) -> ComputePipeline {
        self.0.sweep();
        let label = desc.label.unwrap_or("(unlabeled)");
        let stage = naga::ShaderStage::Compute;
        let (signature, layouts) = match desc.layout {
            Some(layout) => (layout.0.shared().as_ref().clone(), layout.1.clone()),
            None => {
                let layouts = self.layouts_of(used_by(desc.module, stage, desc.entry_point));
                (self.layout_of(&layouts).shared().as_ref().clone(), layouts)
            }
        };
        let core = &self.0.core;
        let options = &desc.compilation_options;
        let made = match cooked(
            core,
            desc.module,
            stage,
            desc.entry_point,
            options,
            &signature,
            None,
        ) {
            Err(error) => {
                self.0.errors.invalid(format!("{label}: {error}"));
                None
            }
            Ok((_, dxil)) => {
                let state = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: unowned(&signature.raw),
                    CS: bytecode(&dxil),
                    ..Default::default()
                };
                match unsafe {
                    core.raw
                        .CreateComputePipelineState::<ID3D12PipelineState>(&state)
                } {
                    Ok(raw) => Some(RawCompute {
                        raw: Com(raw),
                        signature,
                    }),
                    Err(error) => {
                        self.0.errors.invalid(format!("{label}: {error}"));
                        None
                    }
                }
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

/// The view of a buffer a table holds.
fn write_buffer_view(
    core: &Core,
    ty: &BindingType,
    buffer: &super::buffer::RawBuffer,
    offset: u64,
    size: u64,
    to: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let device = &core.raw;
    match ty {
        BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            ..
        } => {
            // A constant buffer's view is a multiple of 256 bytes; the buffer has them.
            let size = size.next_multiple_of(256).min(buffer.size - offset);
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: buffer.address + offset,
                SizeInBytes: size as u32,
            };
            unsafe { device.CreateConstantBufferView(Some(&desc), to) };
        }
        BindingType::Buffer {
            ty: BufferBindingType::Storage { read_only: true },
            ..
        } => {
            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: offset / 4,
                        NumElements: (size / 4) as u32,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    },
                },
            };
            unsafe { device.CreateShaderResourceView(&buffer.raw.0, Some(&desc), to) };
        }
        _ => {
            let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: offset / 4,
                        NumElements: (size / 4) as u32,
                        StructureByteStride: 0,
                        CounterOffsetInBytes: 0,
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    },
                },
            };
            unsafe { device.CreateUnorderedAccessView(&buffer.raw.0, None, Some(&desc), to) };
        }
    }
}

/// The pipeline state of a render pipeline.
fn render_state(
    core: &Core,
    desc: &RenderPipelineDescriptor<'_>,
    signature: &Arc<Signature>,
    vs: &[u8],
    fs: Option<&[u8]>,
) -> Result<RawRender, String> {
    use crate::gpu::{Face, FrontFace, PrimitiveTopology as T, VertexStepMode};
    use windows::Win32::Graphics::Direct3D::*;
    let semantic = PCSTR(c"LOC".as_ptr().cast());
    let mut inputs = Vec::new();
    let mut strides = Vec::new();
    for (slot, buffer) in desc.vertex.buffers.iter().enumerate() {
        strides.push(buffer.array_stride as u32);
        let (class, rate) = match buffer.step_mode {
            VertexStepMode::Vertex => (D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0),
            VertexStepMode::Instance => (D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA, 1),
        };
        for attribute in buffer.attributes {
            inputs.push(D3D12_INPUT_ELEMENT_DESC {
                SemanticName: semantic,
                SemanticIndex: attribute.shader_location,
                Format: convert::vertex_format(attribute.format),
                InputSlot: slot as u32,
                AlignedByteOffset: attribute.offset as u32,
                InputSlotClass: class,
                InstanceDataStepRate: rate,
            });
        }
    }
    let primitive = &desc.primitive;
    let (kind, topology) = match primitive.topology {
        T::PointList => (
            D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT,
            D3D_PRIMITIVE_TOPOLOGY_POINTLIST,
        ),
        T::LineList => (
            D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE,
            D3D_PRIMITIVE_TOPOLOGY_LINELIST,
        ),
        T::LineStrip => (
            D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE,
            D3D_PRIMITIVE_TOPOLOGY_LINESTRIP,
        ),
        T::TriangleList => (
            D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
        ),
        T::TriangleStrip => (
            D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
        ),
    };
    let bias = desc
        .depth_stencil
        .as_ref()
        .map(|d| d.bias)
        .unwrap_or_default();
    let targets: &[Option<crate::gpu::ColorTargetState>] =
        desc.fragment.as_ref().map_or(&[], |f| f.targets);
    let mut formats = [DXGI_FORMAT_UNKNOWN; 8];
    for (format, target) in formats.iter_mut().zip(targets) {
        if let Some(target) = target {
            *format = convert::format(target.format);
        }
    }
    let state = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        pRootSignature: unowned(&signature.raw),
        VS: bytecode(vs),
        PS: fs.map(bytecode).unwrap_or_default(),
        BlendState: D3D12_BLEND_DESC {
            AlphaToCoverageEnable: desc.multisample.alpha_to_coverage_enabled.into(),
            IndependentBlendEnable: true.into(),
            RenderTarget: convert::targets(targets),
        },
        SampleMask: desc.multisample.mask as u32,
        RasterizerState: D3D12_RASTERIZER_DESC {
            FillMode: match primitive.polygon_mode {
                crate::gpu::PolygonMode::Line => D3D12_FILL_MODE_WIREFRAME,
                _ => D3D12_FILL_MODE_SOLID,
            },
            CullMode: match primitive.cull_mode {
                None => D3D12_CULL_MODE_NONE,
                Some(Face::Front) => D3D12_CULL_MODE_FRONT,
                Some(Face::Back) => D3D12_CULL_MODE_BACK,
            },
            FrontCounterClockwise: (primitive.front_face == FrontFace::Ccw).into(),
            DepthBias: bias.constant,
            DepthBiasClamp: bias.clamp,
            SlopeScaledDepthBias: bias.slope_scale,
            DepthClipEnable: (!primitive.unclipped_depth).into(),
            MultisampleEnable: (desc.multisample.count > 1).into(),
            ForcedSampleCount: 0,
            AntialiasedLineEnable: false.into(),
            ConservativeRaster: match primitive.conservative {
                true => D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON,
                false => D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF,
            },
        },
        DepthStencilState: desc
            .depth_stencil
            .as_ref()
            .map(convert::depth_stencil)
            .unwrap_or_default(),
        InputLayout: D3D12_INPUT_LAYOUT_DESC {
            pInputElementDescs: match inputs.is_empty() {
                true => std::ptr::null(),
                false => inputs.as_ptr(),
            },
            NumElements: inputs.len() as u32,
        },
        IBStripCutValue: match primitive.strip_index_format {
            Some(crate::gpu::IndexFormat::Uint16) => D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFF,
            Some(crate::gpu::IndexFormat::Uint32) => D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFFFFFF,
            None => D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
        },
        PrimitiveTopologyType: kind,
        // Up to the last target that is there: a pipeline whose targets are all `None` writes
        // none, and D3D12 refuses a count over formats that are all UNKNOWN (debug layer, 925).
        NumRenderTargets: targets
            .iter()
            .rposition(Option::is_some)
            .map_or(0, |last| last + 1) as u32,
        RTVFormats: formats,
        DSVFormat: desc
            .depth_stencil
            .as_ref()
            .map_or(DXGI_FORMAT_UNKNOWN, |d| convert::format(d.format)),
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: desc.multisample.count,
            Quality: 0,
        },
        ..Default::default()
    };
    let raw = unsafe {
        core.raw
            .CreateGraphicsPipelineState::<ID3D12PipelineState>(&state)
    }
    .map_err(|error| error.to_string())?;
    Ok(RawRender {
        raw: Com(raw),
        signature: signature.clone(),
        topology,
        strides,
        blend_constant: crate::gpu::targets::uses_blend_constant(
            desc.fragment
                .as_ref()
                .map_or(&[], |fragment| fragment.targets),
        ),
        writes: crate::gpu::targets::writes(desc.depth_stencil.as_ref(), primitive.cull_mode),
    })
}

// ------------------------------------------------------------ layouts from shaders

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

fn binding_type(ty: &naga::TypeInner, space: naga::AddressSpace) -> BindingType {
    use crate::gpu::{TextureSampleType as S, TextureViewDimension as D};
    match ty {
        naga::TypeInner::Sampler { comparison } => BindingType::Sampler(if *comparison {
            crate::gpu::SamplerBindingType::Comparison
        } else {
            crate::gpu::SamplerBindingType::Filtering
        }),
        naga::TypeInner::AccelerationStructure { .. } => BindingType::AccelerationStructure {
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
            let texture = |sample_type, multisampled| BindingType::Texture {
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
                naga::ImageClass::Storage { access, .. } => BindingType::StorageTexture {
                    access: if access.contains(naga::StorageAccess::STORE) {
                        crate::gpu::StorageTextureAccess::ReadWrite
                    } else {
                        crate::gpu::StorageTextureAccess::ReadOnly
                    },
                    format: crate::gpu::TextureFormat::Rgba8Unorm,
                    view_dimension,
                },
                naga::ImageClass::External => panic!("gpu: no external textures"),
            }
        }
        _ => BindingType::Buffer {
            ty: match space {
                naga::AddressSpace::Storage { access } => BufferBindingType::Storage {
                    read_only: !access.contains(naga::StorageAccess::STORE),
                },
                _ => BufferBindingType::Uniform,
            },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
    }
}

/// For `Buffer`'s users in this folder.
#[allow(dead_code)]
pub(super) fn raw_buffer(buffer: &Buffer) -> &ID3D12Resource {
    &buffer.raw().raw
}
