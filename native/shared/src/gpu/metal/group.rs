//! Bind groups as argument buffers.

use super::shader::{DIRECT_BUFFERS, DIRECT_SAMPLERS, DIRECT_TEXTURES, GROUPS};
use super::{convert, Buffer, Device, Sampler, Scene, Texture};
use crate::gpu::{BindGroupLayoutEntry, BindingType, BufferBindingType, ShaderStages};
use objc2::{rc::Retained, runtime::ProtocolObject, AnyThread};
use objc2_foundation::NSArray;
use objc2_metal::*;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

#[derive(Debug)]
pub struct GroupLayout {
    device: Device,
    /// By binding.
    pub entries: Vec<BindGroupLayoutEntry>,
    /// By the group's index: no argument buffer, each member has a slot.
    direct: [bool; GROUPS],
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
    /// Its own slot, in a direct group.
    Buffer,
    Sampled,
    Sampler,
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

fn place(entry: &BindGroupLayoutEntry) -> Place {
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
            access != crate::gpu::StorageTextureAccess::ReadOnly
        }
        _ => false,
    }
}

/// Whether a group with this index has few enough members to set each one. A
/// shader then starts without fetching an argument buffer, about a microsecond of
/// the GPU's for each dispatch and each pass over the screen, and samples a material's
/// textures faster.
///
/// Many buffers are better in an argument buffer: on an M1 Max the scene's main pass
/// took 303 us with the lighting group (5 buffers) in one, and 361 without. But on the
/// A12Z Metal then compiles the scene's shaders to code that rounds differently from
/// wgpu's. `tier1` are the GPUs of its kind, and there such a group is direct too.
fn direct(entries: &[BindGroupLayoutEntry], index: usize, tier1: bool) -> bool {
    // A simulator has no slots for a direct group's textures (`shader::FEW_SLOTS`).
    if super::shader::FEW_SLOTS {
        return false;
    }
    let count = |is: fn(&BindingType) -> bool| {
        let members = entries.iter().filter(|e| place(e) == Place::Member);
        members.filter(|e| is(&e.ty)).count()
    };
    let compute = entries
        .iter()
        .all(|e| e.visibility == ShaderStages::COMPUTE);
    let no = |kind| !entries.iter().any(|entry| place(entry) == kind);
    let more = match (compute, tier1) {
        _ if !no(Place::Dynamic) => 0,
        (_, true) if no(Place::Scene) => 2,
        (false, false) => 0,
        _ => 1,
    };
    !entries.iter().any(|entry| place(entry) == Place::Array)
        && count(|ty| matches!(ty, BindingType::Buffer { .. })) <= DIRECT_BUFFERS + more
        && count(|ty| matches!(ty, BindingType::Texture { .. }))
            <= DIRECT_TEXTURES[index + 1] - DIRECT_TEXTURES[index]
        && count(|ty| matches!(ty, BindingType::Sampler(_))) <= DIRECT_SAMPLERS[index].0
}

impl GroupLayout {
    pub fn new(device: Device, entries: &[BindGroupLayoutEntry]) -> Self {
        let mut entries = entries.to_vec();
        entries.sort_by_key(|entry| entry.binding);
        let tier1 = device.argumentBuffersSupport() == MTLArgumentBuffersTier::Tier1;
        Self {
            device,
            direct: std::array::from_fn(|index| direct(&entries, index, tier1)),
            entries,
            encoder: Mutex::new(None),
        }
    }

    /// How a binding reaches the shader when the group has this index.
    pub fn place(&self, entry: &BindGroupLayoutEntry, index: usize) -> Place {
        match (place(entry), entry.ty) {
            (Place::Member, _) if !self.direct[index] => Place::Member,
            (Place::Member, BindingType::Buffer { .. }) => Place::Buffer,
            (Place::Member, BindingType::Sampler(_)) => Place::Sampler,
            (Place::Member, _) => Place::Sampled,
            (place, _) => place,
        }
    }

    /// How many of its bindings reach the shader like this.
    pub fn count(&self, index: usize, kind: Place) -> usize {
        let entries = self.entries.iter();
        entries.filter(|e| self.place(e, index) == kind).count()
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
    /// Made when the group is created, and for an index that has too few slots to be
    /// direct (the second) when the group is first set there.
    encoded: [OnceLock<Encoded>; 2],
    /// The last pass that was told of the group's resources.
    pass: AtomicU64,
}

#[derive(Debug)]
pub struct Encoded {
    pub arguments: Option<Buffer>,
    pub dynamic: Option<(Buffer, usize)>,
    pub textures: Vec<Texture>,
    pub arrays: Vec<Buffer>,
    /// In the order of their slots, with the stages that see each.
    pub buffers: Vec<(Buffer, usize, ShaderStages)>,
    pub sampled: Vec<(Texture, ShaderStages)>,
    pub samplers: Vec<(Sampler, ShaderStages)>,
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
            encoded: Default::default(),
            pass: AtomicU64::new(0),
        }
    }

    #[inline(always)]
    pub fn encoded(&self, index: usize) -> &Encoded {
        self.encoded[usize::from(!self.layout.direct[index])].get_or_init(|| self.encode(index))
    }

    /// Every texture, and whether shaders write it.
    #[cfg(feature = "unwritten-check")]
    pub fn each_texture(&self, mut each: impl FnMut(&Texture, bool)) {
        for entry in &self.layout.entries {
            let writes = writes(entry);
            match self.entries.iter().find(|(at, _)| *at == entry.binding) {
                Some((_, Resource::Texture(texture))) => each(texture, writes),
                Some((_, Resource::TextureArray(all))) => all.iter().for_each(|t| each(t, writes)),
                _ => {}
            }
        }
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

    fn encode(&self, index: usize) -> Encoded {
        let mut kept = self
            .layout
            .encoder
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if kept.is_none() {
            *kept = self.layout.make_encoder();
        }
        let encoder = kept
            .as_ref()
            .filter(|_| !self.layout.direct[index])
            .map(|encoder| &encoder.0);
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
            buffers: Vec::new(),
            sampled: Vec::new(),
            samplers: Vec::new(),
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
            match (self.layout.place(entry, index), resource) {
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
                (Place::Buffer, Resource::Buffer { buffer, offset, .. }) => {
                    let to = &mut out.buffers;
                    to.push((buffer.clone(), *offset as usize, entry.visibility));
                }
                (Place::Sampled, Resource::Texture(texture)) => {
                    out.sampled.push((texture.clone(), entry.visibility));
                }
                (Place::Sampler, Resource::Sampler(sampler)) => {
                    out.samplers.push((sampler.clone(), entry.visibility));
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
        encoded: &Encoded,
        pass: u64,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    ) {
        if encoded.resident_compute.is_empty() || !self.first_in(pass) {
            return;
        }
        for resident in &encoded.resident_compute {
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
    pub fn reside(
        &self,
        encoded: &Encoded,
        pass: u64,
        encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if encoded.resident.is_empty() || !self.first_in(pass) {
            return;
        }
        for resident in &encoded.resident {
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
