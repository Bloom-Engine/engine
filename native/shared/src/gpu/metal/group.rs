//! Bind groups as argument buffers.

use super::{convert, Buffer, Device, Sampler, Scene, Texture};
use objc2::{rc::Retained, runtime::ProtocolObject, AnyThread};
use objc2_foundation::NSArray;
use objc2_metal::*;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use wgpu::{BindGroupLayoutEntry, BindingType, BufferBindingType, ShaderStages};

#[derive(Debug)]
pub struct GroupLayout {
    device: Device,
    /// By binding.
    pub entries: Vec<BindGroupLayoutEntry>,
    /// Writes argument buffers of this layout, one at a time.
    encoder: Mutex<Option<ArgumentEncoder>>,
}

#[derive(Debug)]
struct ArgumentEncoder(Retained<ProtocolObject<dyn MTLArgumentEncoder>>);
// Used by one thread at a time, under the layout's mutex.
unsafe impl Send for ArgumentEncoder {}

/// How a binding reaches the shader.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Place {
    /// Member of the group's argument buffer.
    Member,
    /// Its own buffer slot, for the offset.
    Dynamic,
    /// Its own texture slot: tier 1 argument buffers hold no writable textures.
    Texture,
    /// A buffer slot for its array of handles. Needs argument buffers tier 2, as
    /// the capability tiers that use arrays do.
    Array,
    /// Its own buffer slot: the scene for ray queries, in compute passes.
    Scene,
    /// Nothing in the engine has it.
    Missing,
}

pub fn place(entry: &BindGroupLayoutEntry) -> Place {
    match entry.ty {
        BindingType::Texture { .. } | BindingType::Sampler(_) if entry.count.is_some() => {
            Place::Array
        }
        _ if entry.count.is_some() => Place::Missing,
        BindingType::Buffer {
            has_dynamic_offset: true,
            ..
        } => Place::Dynamic,
        BindingType::Buffer { .. } | BindingType::Sampler(_) | BindingType::Texture { .. } => {
            Place::Member
        }
        BindingType::AccelerationStructure { .. } => Place::Scene,
        BindingType::StorageTexture { .. } => Place::Texture,
        BindingType::ExternalTexture => Place::Missing,
    }
}

fn writes(entry: &BindGroupLayoutEntry) -> bool {
    match entry.ty {
        BindingType::Buffer {
            ty: BufferBindingType::Storage { read_only },
            ..
        } => !read_only,
        BindingType::StorageTexture { access, .. } => {
            access != wgpu::StorageTextureAccess::ReadOnly
        }
        _ => false,
    }
}

impl GroupLayout {
    pub fn new(device: Device, entries: &[BindGroupLayoutEntry]) -> Self {
        let mut entries = entries.to_vec();
        entries.sort_by_key(|entry| entry.binding);
        Self {
            device,
            entries,
            encoder: Mutex::new(None),
        }
    }

    pub fn visible(&self, stage: ShaderStages) -> bool {
        self.entries
            .iter()
            .any(|entry| entry.visibility.intersects(stage))
    }

    /// An encoder for the members, without a shader: every stage's struct has
    /// the binding as `[[id]]`, so one argument buffer serves them all.
    fn make_encoder(&self) -> Option<ArgumentEncoder> {
        let members: Vec<_> = self
            .entries
            .iter()
            .filter(|entry| place(entry) == Place::Member)
            .map(|entry| {
                let member = MTLArgumentDescriptor::argumentDescriptor();
                member.setIndex(entry.binding as usize);
                member.setAccess(if writes(entry) {
                    MTLBindingAccess::ReadWrite
                } else {
                    MTLBindingAccess::ReadOnly
                });
                match entry.ty {
                    BindingType::Buffer { .. } => member.setDataType(MTLDataType::Pointer),
                    BindingType::Sampler(_) => member.setDataType(MTLDataType::Sampler),
                    BindingType::Texture {
                        view_dimension,
                        multisampled,
                        ..
                    } => {
                        member.setDataType(MTLDataType::Texture);
                        member.setTextureType(convert::texture_type(view_dimension, multisampled));
                    }
                    _ => unreachable!("not a member"),
                }
                member
            })
            .collect();
        if members.is_empty() {
            return None;
        }
        let members =
            NSArray::initWithArray(NSArray::alloc(), &NSArray::from_retained_slice(&members));
        Some(ArgumentEncoder(
            self.device
                .newArgumentEncoderWithArguments(&members)
                .expect("gpu: an argument encoder"),
        ))
    }
}

#[derive(Clone, Debug)]
pub enum Resource {
    Buffer {
        buffer: Buffer,
        offset: u64,
        size: u64,
    },
    Texture(Texture),
    Sampler(Sampler),
    TextureArray(Vec<Texture>),
    SamplerArray(Vec<Sampler>),
    Scene(Arc<Scene>),
}

#[derive(Debug)]
pub struct BindGroup {
    pub layout: Arc<GroupLayout>,
    entries: Vec<(u32, Resource)>,
    /// Made when a native pass first uses the group. A build without wgpu
    /// would make it at creation.
    encoded: OnceLock<Encoded>,
    /// The last pass that was told of the group's resources.
    pass: AtomicU64,
}

#[derive(Debug)]
pub struct Encoded {
    pub arguments: Option<Buffer>,
    pub dynamic: Option<(Buffer, usize)>,
    pub textures: Vec<Texture>,
    pub arrays: Vec<Buffer>,
    pub scene: Option<Arc<Scene>>,
    pub vertex: bool,
    pub fragment: bool,
    pub compute: bool,
    resident: Vec<Resident>,
    /// The same for a compute pass; `stages` means nothing there.
    resident_compute: Vec<Resident>,
}

/// Resources of one use, as the call that names them wants them.
#[derive(Debug)]
struct Resident {
    usage: MTLResourceUsage,
    stages: MTLRenderStages,
    list: Vec<NonNull<ProtocolObject<dyn MTLResource>>>,
}
// The pointers are to objects the group's entries keep.
unsafe impl Send for Resident {}
unsafe impl Sync for Resident {}

impl BindGroup {
    pub fn new(layout: Arc<GroupLayout>, entries: Vec<(u32, Resource)>) -> Self {
        Self {
            layout,
            entries,
            encoded: OnceLock::new(),
            pass: AtomicU64::new(0),
        }
    }

    #[inline(always)]
    pub fn encoded(&self) -> &Encoded {
        self.encoded.get_or_init(|| self.encode())
    }

    /// The size of a buffer binding, for `arrayLength` and bounds checks.
    pub fn size(&self, binding: u32) -> u32 {
        self.entries
            .iter()
            .find_map(|(at, resource)| match resource {
                Resource::Buffer { size, .. } if *at == binding => Some(*size),
                _ => None,
            })
            .map_or(0, |size| size.try_into().unwrap_or(u32::MAX))
    }

    fn encode(&self) -> Encoded {
        let mut kept = self
            .layout
            .encoder
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if kept.is_none() {
            *kept = self.layout.make_encoder();
        }
        let encoder = kept.as_ref().map(|encoder| &encoder.0);
        let arguments = encoder.map(|encoder| {
            let buffer = self
                .layout
                .device
                .newBufferWithLength_options(
                    encoder.encodedLength(),
                    MTLResourceOptions::StorageModeShared,
                )
                .expect("gpu: memory for an argument buffer");
            unsafe { encoder.setArgumentBuffer_offset(Some(&buffer), 0) };
            Buffer::from(buffer)
        });
        let mut out = Encoded {
            arguments,
            dynamic: None,
            textures: Vec::new(),
            arrays: Vec::new(),
            scene: None,
            vertex: self.layout.visible(ShaderStages::VERTEX),
            fragment: self.layout.visible(ShaderStages::FRAGMENT),
            compute: self.layout.visible(ShaderStages::COMPUTE),
            resident: Vec::new(),
            resident_compute: Vec::new(),
        };
        for entry in &self.layout.entries {
            let Some((_, resource)) = self.entries.iter().find(|(at, _)| *at == entry.binding)
            else {
                continue;
            };
            let at = entry.binding as usize;
            match (place(entry), resource) {
                (Place::Member, Resource::Buffer { buffer, offset, .. }) => {
                    let encoder = encoder.expect("a layout with members");
                    unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), *offset as usize, at) };
                    out.resides(entry, ProtocolObject::from_ref(&**buffer));
                }
                (Place::Member, Resource::Texture(texture)) => {
                    let encoder = encoder.expect("a layout with members");
                    unsafe { encoder.setTexture_atIndex(Some(texture), at) };
                    out.resides(entry, ProtocolObject::from_ref(&**texture));
                }
                (Place::Member, Resource::Sampler(sampler)) => {
                    let encoder = encoder.expect("a layout with members");
                    unsafe { encoder.setSamplerState_atIndex(Some(sampler), at) };
                }
                (Place::Dynamic, Resource::Buffer { buffer, offset, .. }) => {
                    assert!(out.dynamic.is_none(), "gpu: one dynamic offset per group");
                    out.dynamic = Some((buffer.clone(), *offset as usize));
                }
                (Place::Texture, Resource::Texture(texture)) => out.textures.push(texture.clone()),
                (Place::Scene, Resource::Scene(scene)) => out.scene = Some(scene.clone()),
                (Place::Array, Resource::TextureArray(textures)) => {
                    let ids = textures.iter().map(|texture| texture.gpuResourceID());
                    out.arrays.push(self.handles(ids.collect()));
                    for texture in textures {
                        out.resides(entry, ProtocolObject::from_ref(&**texture));
                    }
                }
                (Place::Array, Resource::SamplerArray(samplers)) => {
                    let ids = samplers.iter().map(|sampler| sampler.gpuResourceID());
                    out.arrays.push(self.handles(ids.collect()));
                }
                _ => panic!("gpu: binding {at} cannot be used by a native pass yet: {entry:?}"),
            }
        }
        out
    }

    fn handles(&self, ids: Vec<MTLResourceID>) -> Buffer {
        let bytes = NonNull::from(ids.as_slice()).cast();
        let options = MTLResourceOptions::StorageModeShared;
        unsafe {
            self.layout.device.newBufferWithBytes_length_options(
                bytes,
                std::mem::size_of_val(ids.as_slice()),
                options,
            )
        }
        .expect("gpu: memory for an array of handles")
        .into()
    }

    /// Two passes recorded at once may each hear yes more than once, never not at all.
    #[inline(always)]
    fn first_in(&self, pass: u64) -> bool {
        let first = self.pass.load(Relaxed) != pass;
        if first {
            self.pass.store(pass, Relaxed);
        }
        first
    }

    #[inline(always)]
    pub fn reside_compute(
        &self,
        pass: u64,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    ) {
        if !self.first_in(pass) {
            return;
        }
        for resident in &self.encoded().resident_compute {
            unsafe {
                encoder.useResources_count_usage(
                    NonNull::new_unchecked(resident.list.as_ptr().cast_mut()),
                    resident.list.len(),
                    resident.usage,
                )
            };
        }
    }

    /// Names the group's resources to the pass, once per pass.
    #[inline(always)]
    pub fn reside(&self, pass: u64, encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>) {
        if !self.first_in(pass) {
            return;
        }
        for resident in &self.encoded().resident {
            unsafe {
                encoder.useResources_count_usage_stages(
                    NonNull::new_unchecked(resident.list.as_ptr().cast_mut()),
                    resident.list.len(),
                    resident.usage,
                    resident.stages,
                )
            };
        }
    }
}

impl Encoded {
    fn resides(
        &mut self,
        entry: &BindGroupLayoutEntry,
        resource: &ProtocolObject<dyn MTLResource>,
    ) {
        let mut usage = MTLResourceUsage::Read;
        if writes(entry) {
            usage |= MTLResourceUsage::Write;
        }
        let mut stages = MTLRenderStages::empty();
        if entry.visibility.contains(ShaderStages::VERTEX) {
            stages |= MTLRenderStages::Vertex;
        }
        if entry.visibility.contains(ShaderStages::FRAGMENT) {
            stages |= MTLRenderStages::Fragment;
        }
        let resource = NonNull::from(resource);
        if entry.visibility.contains(ShaderStages::COMPUTE) {
            add(
                &mut self.resident_compute,
                usage,
                MTLRenderStages::empty(),
                resource,
            );
        }
        if !stages.is_empty() {
            add(&mut self.resident, usage, stages, resource);
        }
    }
}

fn add(
    to: &mut Vec<Resident>,
    usage: MTLResourceUsage,
    stages: MTLRenderStages,
    resource: NonNull<ProtocolObject<dyn MTLResource>>,
) {
    match to
        .iter_mut()
        .find(|resident| resident.usage == usage && resident.stages == stages)
    {
        Some(resident) => resident.list.push(resource),
        None => to.push(Resident {
            usage,
            stages,
            list: vec![resource],
        }),
    }
}
