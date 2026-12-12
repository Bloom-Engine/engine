//! The Vulkan half of each object in the `vulkan-hybrid` test build: what a
//! pass recorded by this backend needs of an object wgpu made.
//!
//! A half is made when a native pass first uses it, from a copy of the
//! description kept until then: most pipelines and bind groups of a run are
//! never used by a native pass, and some need what this backend does not have
//! yet. Pipelines are cooked from the WGSL at that moment, by the cooker that
//! cooks for a game (`cook.rs`).
//!
//! The names are the ones `wgpu_objects.rs` asks its hybrid for.

use super::group::{self, Resource};
use super::pass::Passes;
use super::pipeline;
use super::{convert, cook};
use ash::vk;
use std::any::Any;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::{Deref, Range};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

// ------------------------------------------------------------ the device

/// What native passes of one wgpu device share. It keeps that device alive.
pub struct Shared {
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub pool: Mutex<vk::CommandPool>,
    pub passes: Mutex<Passes>,
    /// The number of the view each cached framebuffer's view had when it was cached.
    pub seen_views: Mutex<HashMap<vk::ImageView, u64>>,
    /// The views wgpu has seen drawn to, by their numbers.
    pub touched: Mutex<std::collections::HashSet<u64>>,
    /// Command buffers submitted since the last `frame_ended`.
    pub spent: Mutex<Vec<vk::CommandBuffer>>,
    pub pending: AtomicBool,
    empty: OnceLock<Arc<group::GroupLayout>>,
    /// Last, so that everything above goes before the device may.
    _wgpu: ::wgpu::Device,
}

/// None on a device that is not Vulkan's: there every pass is wgpu's.
pub type Device = Option<Arc<Shared>>;

impl std::fmt::Debug for Shared {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Shared")
    }
}

impl Shared {
    pub fn of(device: &::wgpu::Device) -> Device {
        Self::found(device)
    }

    fn found(device: &::wgpu::Device) -> Option<Arc<Shared>> {
        use ash::vk::Handle;
        static ALL: Mutex<Option<HashMap<u64, Weak<Shared>>>> = Mutex::new(None);
        let hal = unsafe { device.as_hal::<::wgpu::hal::api::Vulkan>() }?;
        let raw = hal.raw_device().clone();
        let mut all = ALL.lock().unwrap_or_else(|e| e.into_inner());
        let all = all.get_or_insert_with(HashMap::new);
        if let Some(shared) = all.get(&raw.handle().as_raw()).and_then(Weak::upgrade) {
            return Some(shared);
        }
        let info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(hal.queue_family_index())
            .flags(vk::CommandPoolCreateFlags::TRANSIENT);
        let pool = unsafe { raw.create_command_pool(&info, None) }.expect("a command pool");
        let shared = Arc::new(Shared {
            queue: hal.raw_queue(),
            pool: Mutex::new(pool),
            passes: Mutex::new(Passes::new(raw.clone())),
            seen_views: Mutex::new(HashMap::new()),
            touched: Mutex::new(Default::default()),
            spent: Mutex::new(Vec::new()),
            pending: AtomicBool::new(false),
            empty: OnceLock::new(),
            device: raw.clone(),
            _wgpu: device.clone(),
        });
        all.insert(raw.handle().as_raw(), Arc::downgrade(&shared));
        Some(shared)
    }

    /// Waits for what was submitted natively and frees its command buffers.
    pub fn settle(&self) {
        if self.pending.swap(false, Ordering::Relaxed) {
            unsafe { self.device.queue_wait_idle(self.queue) }.expect("the queue, idle");
        }
        let spent = std::mem::take(&mut *self.spent.lock().unwrap());
        if !spent.is_empty() {
            let pool = self.pool.lock().unwrap();
            unsafe { self.device.free_command_buffers(*pool, &spent) };
        }
    }

    /// The layout of a group a pipeline layout leaves out.
    fn empty(&self) -> &Arc<group::GroupLayout> {
        self.empty
            .get_or_init(|| group::GroupLayout::new(self.device.clone(), &[]))
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        self.settle();
        self.empty.take();
        self.passes.get_mut().unwrap().destroy();
        unsafe {
            self.device
                .destroy_command_pool(*self.pool.get_mut().unwrap(), None)
        };
    }
}

fn native(shared: &Device) -> &Arc<Shared> {
    shared
        .as_ref()
        .expect("vulkan-hybrid: a Vulkan device (WGPU_BACKEND=vulkan)")
}

// ------------------------------------------------------------ dropped after the frame

thread_local! {
    /// What was dropped and may still be named by a command buffer not yet run.
    static DROPPED: RefCell<Dropped> = const { RefCell::new(Dropped(Vec::new())) };
}

struct Dropped(Vec<(Arc<Shared>, Box<dyn Any>)>);

impl Dropped {
    fn free(&mut self) {
        for (shared, value) in self.0.drain(..) {
            shared.settle();
            drop(value);
        }
    }
}

impl Drop for Dropped {
    fn drop(&mut self) {
        self.free();
    }
}

/// After the last submit of a frame, on the thread that renders.
pub fn frame_ended() {
    // A value's drop may drop more: taken out first.
    loop {
        let mut dropped =
            DROPPED.with(|dropped| Dropped(std::mem::take(&mut dropped.borrow_mut().0)));
        if dropped.0.is_empty() {
            break;
        }
        dropped.free();
    }
    ACTIVE.with(|active| {
        for shared in active.borrow_mut().drain(..) {
            shared.settle();
        }
    });
}

thread_local! {
    /// The devices this thread submitted natively to in this frame.
    static ACTIVE: RefCell<Vec<Arc<Shared>>> = const { RefCell::new(Vec::new()) };
}

pub fn submitted(shared: &Arc<Shared>) {
    shared.pending.store(true, Ordering::Relaxed);
    ACTIVE.with(|active| {
        let mut active = active.borrow_mut();
        if !active.iter().any(|other| Arc::ptr_eq(other, shared)) {
            active.push(shared.clone());
        }
    });
}

/// A shared half. When the last clone goes, the value waits for `frame_ended` (or the
/// thread's end) before it is dropped.
#[derive(Debug)]
pub struct Kept<T: 'static>(Arc<Held<T>>);

#[derive(Debug)]
struct Held<T: 'static>(Option<(Arc<Shared>, Box<T>)>, Option<Box<T>>);

impl<T> Kept<T> {
    pub fn new(shared: &Device, value: T) -> Self {
        let Some(shared) = shared else {
            return Self::plain(value);
        };
        Self(Arc::new(Held(
            Some((shared.clone(), Box::new(value))),
            None,
        )))
    }

    /// For a value with nothing of Vulkan's to free.
    pub fn plain(value: T) -> Self {
        Self(Arc::new(Held(None, Some(Box::new(value)))))
    }
}

impl<T> Clone for Kept<T> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<T> Deref for Kept<T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        match &self.0 .0 {
            Some((_, value)) => value,
            None => self.0 .1.as_deref().expect("one of the two"),
        }
    }
}

impl<T> Drop for Held<T> {
    fn drop(&mut self) {
        if let Some((shared, value)) = self.0.take() {
            let value: Box<dyn Any> = value;
            // At the thread's end the list is gone, and so is what could still run.
            if let Err(error) =
                DROPPED.try_with(|dropped| dropped.borrow_mut().0.push((shared, value)))
            {
                drop(error);
            }
        }
    }
}

// ------------------------------------------------------------ views

/// A texture view, as much as a pass needs to know of it.
#[derive(Clone, Debug)]
pub struct Viewed {
    pub view: vk::ImageView,
    pub image: vk::Image,
    /// The texture as wgpu's tracker names it.
    pub id: usize,
    pub serial: u64,
    pub mips: Range<u32>,
    pub layers: Range<u32>,
    pub format: crate::gpu::TextureFormat,
    /// Of the view's first mip.
    pub width: u32,
    pub height: u32,
    pub samples: u32,
}

impl Viewed {
    pub fn of(view: &::wgpu::TextureView) -> Self {
        type Vulkan = ::wgpu::hal::api::Vulkan;
        let texture = view.texture();
        let (raw, at) = {
            let hal = unsafe { view.as_hal::<Vulkan>() }.expect("vulkan-hybrid: a Vulkan view");
            (
                unsafe { hal.raw_handle() },
                &*hal as *const _ as *const () as usize,
            )
        };
        let image = {
            let hal =
                unsafe { texture.as_hal::<Vulkan>() }.expect("vulkan-hybrid: a Vulkan texture");
            unsafe { hal.raw_handle() }
        };
        let (id, mips, layers, serial) =
            wgpu_core::bloom_dump::viewed(at).expect("vulkan-hybrid: a view wgpu-core made");
        let size = texture.size();
        Self {
            view: raw,
            image,
            id,
            serial,
            width: (size.width >> mips.start).max(1),
            height: (size.height >> mips.start).max(1),
            mips,
            layers,
            format: crate::gpu::wgpu_vocab::format_of(texture.format()),
            samples: texture.sample_count(),
        }
    }

    pub fn aspect(&self) -> vk::ImageAspectFlags {
        match (
            self.format.has_depth_aspect(),
            self.format.has_stencil_aspect(),
        ) {
            (true, true) => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
            (true, false) => vk::ImageAspectFlags::DEPTH,
            (false, true) => vk::ImageAspectFlags::STENCIL,
            (false, false) => vk::ImageAspectFlags::COLOR,
        }
    }

    pub fn used(&self, layout: vk::ImageLayout) -> ImageUse {
        ImageUse {
            image: self.image,
            id: self.id,
            aspect: self.aspect(),
            mips: self.mips.clone(),
            layers: self.layers.clone(),
            depth: self.format.is_depth_stencil_format(),
            layout,
        }
    }
}

/// A layout a native pass needs part of an image in.
#[derive(Clone, Debug)]
pub struct ImageUse {
    pub image: vk::Image,
    pub id: usize,
    pub aspect: vk::ImageAspectFlags,
    pub mips: Range<u32>,
    pub layers: Range<u32>,
    pub depth: bool,
    pub layout: vk::ImageLayout,
}

// ------------------------------------------------------------ objects

#[derive(Debug)]
pub struct ShaderSource(pub String);

#[derive(Debug)]
pub struct Buffer(pub vk::Buffer);

#[derive(Debug)]
pub struct SamplerHalf {
    shared: Device,
    info: vk::SamplerCreateInfo<'static>,
    made: OnceLock<vk::Sampler>,
}

// The info holds no pointer.
unsafe impl Send for SamplerHalf {}
unsafe impl Sync for SamplerHalf {}

pub type Sampler = Kept<SamplerHalf>;

pub fn create_sampler(shared: &Device, desc: &crate::gpu::SamplerDescriptor<'_>) -> Sampler {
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
            B::Zero => panic!("vulkan-hybrid: no custom border colour yet"),
        });
    }
    Kept::new(
        shared,
        SamplerHalf {
            shared: shared.clone(),
            info,
            made: OnceLock::new(),
        },
    )
}

impl SamplerHalf {
    fn raw(&self) -> vk::Sampler {
        *self.made.get_or_init(|| {
            unsafe { native(&self.shared).device.create_sampler(&self.info, None) }
                .expect("a sampler")
        })
    }
}

impl Drop for SamplerHalf {
    fn drop(&mut self) {
        if let Some(raw) = self.made.take() {
            unsafe { native(&self.shared).device.destroy_sampler(raw, None) };
        }
    }
}

#[derive(Debug)]
pub struct GroupLayout {
    /// None for a layout only wgpu knows.
    shared: Device,
    entries: Vec<crate::gpu::BindGroupLayoutEntry>,
    made: OnceLock<Arc<group::GroupLayout>>,
}

impl GroupLayout {
    #[allow(clippy::new_ret_no_self)]
    pub fn new(shared: Device, entries: &[crate::gpu::BindGroupLayoutEntry]) -> Kept<GroupLayout> {
        let layout = GroupLayout {
            entries: entries.to_vec(),
            made: OnceLock::new(),
            shared: shared.clone(),
        };
        Kept::new(&shared, layout)
    }

    /// Whether a native pass can use groups of it.
    pub fn is_native(&self) -> bool {
        self.shared.is_some()
    }

    pub fn unknown() -> Kept<GroupLayout> {
        Kept::plain(GroupLayout {
            shared: None,
            entries: Vec::new(),
            made: OnceLock::new(),
        })
    }

    fn made(&self) -> &Arc<group::GroupLayout> {
        let shared = self
            .shared
            .as_ref()
            .expect("vulkan-hybrid: a layout wgpu made from a shader");
        self.made
            .get_or_init(|| group::GroupLayout::new(shared.device.clone(), &self.entries))
    }
}

/// What a bind group's entry was made with.
#[derive(Debug)]
pub enum Entry {
    Buffer {
        buffer: vk::Buffer,
        offset: u64,
        size: u64,
    },
    Sampler(Sampler),
    Texture(Viewed),
    /// Named when a native pass wants the group.
    Missing(&'static str),
}

#[derive(Debug)]
pub struct BindGroup {
    layout: Kept<GroupLayout>,
    entries: Vec<(u32, Entry)>,
    made: OnceLock<MadeGroup>,
}

pub struct MadeGroup {
    pub group: group::BindGroup,
    /// The layouts its textures must be in.
    pub uses: Vec<ImageUse>,
    /// The last native pass that took `uses`.
    pub taken_by: AtomicU64,
}

impl std::fmt::Debug for MadeGroup {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MadeGroup({:?})", self.group.raw)
    }
}

impl BindGroup {
    pub fn new(layout: &Kept<GroupLayout>, entries: Vec<(u32, Entry)>) -> Kept<BindGroup> {
        let group = BindGroup {
            layout: layout.clone(),
            entries,
            made: OnceLock::new(),
        };
        Kept::new(&layout.shared, group)
    }

    pub fn made(&self) -> &MadeGroup {
        self.made.get_or_init(|| {
            let layout = self.layout.made();
            let mut uses = Vec::new();
            let resources: Vec<_> = self
                .entries
                .iter()
                .map(|(binding, entry)| {
                    let resource = match entry {
                        Entry::Buffer {
                            buffer,
                            offset,
                            size,
                        } => Resource::Buffer {
                            buffer: *buffer,
                            offset: *offset,
                            size: *size,
                        },
                        Entry::Sampler(sampler) => Resource::Sampler(sampler.raw()),
                        Entry::Texture(viewed) => {
                            let ty = layout.entries.iter().find(|e| e.binding == *binding);
                            let storage = matches!(
                                ty.map(|entry| entry.ty),
                                Some(crate::gpu::BindingType::StorageTexture { .. })
                            );
                            // The layouts wgpu has such textures in.
                            let layout = if storage {
                                vk::ImageLayout::GENERAL
                            } else if viewed.format.is_depth_stencil_format() {
                                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                            } else {
                                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                            };
                            uses.push(viewed.used(layout));
                            Resource::Texture(viewed.view, layout)
                        }
                        Entry::Missing(what) => {
                            panic!("vulkan-hybrid: no {what} in a bind group yet")
                        }
                    };
                    (*binding, resource)
                })
                .collect();
            MadeGroup {
                group: group::BindGroup::new(layout.clone(), &resources),
                uses,
                taken_by: AtomicU64::new(u64::MAX),
            }
        })
    }
}

#[derive(Clone, Debug)]
pub struct Stage {
    pub shader: Arc<ShaderSource>,
    pub entry: Option<String>,
    pub constants: Vec<(String, f64)>,
}

impl Stage {
    fn cook(&self, stage: naga::ShaderStage, label: &str) -> (std::ffi::CString, Vec<u32>) {
        // wgpu decides by the device's features; the pictures are the same either way.
        let checks = match std::env::var("BLOOM_COOK_CHECKS").as_deref() {
            Ok("robust") => cook::Checks::ByDevice,
            _ => cook::Checks::InShader,
        };
        // MoltenVK cannot translate the zeroing (docs/vulkan-backend-known-issues.md).
        let zero = match cfg!(target_vendor = "apple") {
            true => cook::Zeroing::None,
            false => cook::Zeroing::Polyfill,
        };
        let entry = self.entry.as_deref();
        let (name, words) = cook::cook_entry(
            &self.shader.0,
            stage,
            entry,
            &self.constants,
            checks,
            zero,
            &|_, _| None,
        )
        .unwrap_or_else(|error| panic!("vulkan-hybrid: cooking {label}: {error}"));
        // To look at what a native pass ran: BLOOM_COOKED_DUMP_DIR gets every module.
        if let Some(dir) = std::env::var_os("BLOOM_COOKED_DUMP_DIR") {
            let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
            let label = label.replace(|c: char| !c.is_alphanumeric(), "_");
            let _ = std::fs::write(
                std::path::Path::new(&dir).join(format!("{label}.{name}.spv")),
                bytes,
            );
        }
        (
            std::ffi::CString::new(name).expect("an entry point's name"),
            words,
        )
    }
}

fn pipeline_layout(
    shared: &Arc<Shared>,
    layouts: &[Option<Kept<GroupLayout>>],
) -> Arc<pipeline::PipelineLayout> {
    let groups: Vec<_> = layouts
        .iter()
        .map(|layout| match layout {
            Some(layout) => layout.made().clone(),
            None => shared.empty().clone(),
        })
        .collect();
    pipeline::PipelineLayout::new(shared.device.clone(), &groups)
}

pub struct RenderPipelineSource {
    pub label: String,
    /// None if wgpu made the layout from the shader.
    pub layouts: Option<Vec<Option<Kept<GroupLayout>>>>,
    pub vertex: Stage,
    pub buffers: Vec<(
        u64,
        crate::gpu::VertexStepMode,
        Vec<crate::gpu::VertexAttribute>,
    )>,
    pub primitive: crate::gpu::PrimitiveState,
    pub depth: Option<crate::gpu::DepthStencilState>,
    pub multisample: crate::gpu::MultisampleState,
    pub fragment: Option<(Stage, Vec<Option<crate::gpu::ColorTargetState>>)>,
}

pub struct RenderPipeline {
    shared: Device,
    source: RenderPipelineSource,
    made: OnceLock<pipeline::RenderPipeline>,
}

impl std::fmt::Debug for RenderPipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RenderPipeline({})", self.source.label)
    }
}

impl RenderPipeline {
    pub fn new(shared: Device, source: RenderPipelineSource) -> Kept<Self> {
        let pipeline = Self {
            shared: shared.clone(),
            source,
            made: OnceLock::new(),
        };
        Kept::new(&shared, pipeline)
    }

    pub fn made(&self) -> &pipeline::RenderPipeline {
        self.made.get_or_init(|| {
            let source = &self.source;
            let label = &source.label;
            let layouts = source.layouts.as_ref();
            let layouts =
                layouts.unwrap_or_else(|| panic!("vulkan-hybrid: {label} has wgpu's own layout"));
            let layout = pipeline_layout(native(&self.shared), layouts);
            let (vertex_name, vertex_words) = source.vertex.cook(naga::ShaderStage::Vertex, label);
            let fragment = source.fragment.as_ref();
            let cooked = fragment.map(|(stage, _)| stage.cook(naga::ShaderStage::Fragment, label));
            let buffers: Vec<_> = source
                .buffers
                .iter()
                .map(
                    |(array_stride, step_mode, attributes)| crate::gpu::VertexBufferLayout {
                        array_stride: *array_stride,
                        step_mode: *step_mode,
                        attributes,
                    },
                )
                .collect();
            let made = pipeline::RenderPipeline::new(
                native(&self.shared).device.clone(),
                |shape| {
                    native(&self.shared)
                        .passes
                        .lock()
                        .unwrap()
                        .render_pass(shape)
                },
                &pipeline::RenderPipelineSource {
                    label: Some(label),
                    layout: &layout,
                    vertex: pipeline::Stage {
                        words: &vertex_words,
                        entry_point: vertex_name.to_str().unwrap(),
                    },
                    fragment: cooked.as_ref().map(|(name, words)| pipeline::Stage {
                        words,
                        entry_point: name.to_str().unwrap(),
                    }),
                    buffers: &buffers,
                    primitive: source.primitive,
                    depth_stencil: source.depth.clone(),
                    multisample: source.multisample,
                    targets: fragment.map_or(&[], |(_, targets)| targets),
                },
            );
            made
        })
    }
}

pub struct ComputePipeline {
    shared: Device,
    label: String,
    layouts: Option<Vec<Option<Kept<GroupLayout>>>>,
    stage: Stage,
    made: OnceLock<pipeline::ComputePipeline>,
}

impl std::fmt::Debug for ComputePipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ComputePipeline({})", self.label)
    }
}

impl ComputePipeline {
    pub fn new(
        shared: Device,
        label: &str,
        layouts: Option<Vec<Option<Kept<GroupLayout>>>>,
        stage: Stage,
    ) -> Kept<Self> {
        let pipeline = Self {
            shared: shared.clone(),
            label: label.to_owned(),
            layouts,
            stage,
            made: OnceLock::new(),
        };
        Kept::new(&shared, pipeline)
    }

    pub fn made(&self) -> &pipeline::ComputePipeline {
        self.made.get_or_init(|| {
            let label = &self.label;
            let layouts = self.layouts.as_ref();
            let layouts =
                layouts.unwrap_or_else(|| panic!("vulkan-hybrid: {label} has wgpu's own layout"));
            let layout = pipeline_layout(native(&self.shared), layouts);
            let (name, words) = self.stage.cook(naga::ShaderStage::Compute, label);
            let stage = pipeline::Stage {
                words: &words,
                entry_point: name.to_str().unwrap(),
            };
            pipeline::ComputePipeline::new(
                native(&self.shared).device.clone(),
                Some(label),
                &layout,
                &stage,
            )
        })
    }
}

// ------------------------------------------------------------ rays: wgpu's only

#[derive(Debug)]
pub struct AccelerationStructure;

#[derive(Debug)]
pub struct Scene;

impl Scene {
    pub fn set(&self, _index: usize, _instance: Option<Kept<AccelerationStructure>>) {}
}
