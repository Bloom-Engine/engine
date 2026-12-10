//! The `metal-hybrid` feature: wgpu with chosen passes recorded by `metal`, to
//! bring that backend up one pass at a time. A test build, never a shipping one.
//!
//! wgpu owns the device, memory, submission and the rest of the frame. Every
//! object a draw needs exists twice, and the Metal half of a pipeline or bind
//! group is built when a native pass first uses it.
//!
//! - `BLOOM_NATIVE_PASSES`: labels of the passes to record natively, separated by commas; a
//!   label may end in `*`, and with `-` before it is left out.
//! - `BLOOM_SPLIT_PASSES`: the same, but recorded by wgpu, with everything else the hybrid does
//!   around a native pass. The two compared give the cost of the recording alone.
//! - `BLOOM_PASS_STATS`: a file that gets passes, draws and GPU time per label when the process ends. Only
//!   native and split passes have a GPU time, that of their command buffer: the 10th percentile
//!   and the median. Compare them only with `BLOOM_PASS_ALONE=1`, which runs one at a time.
//!
//! Two habits of wgpu cost something here that no real backend pays:
//!
//! - One encoder cannot record both ways. So a native pass gets an encoder of its own, and
//!   `CommandBuffer` is a list.
//! - wgpu clears what it has not seen written, over what a native pass wrote. So it is handed
//!   resources it takes as written (`create_texture`, `create_buffer`), and its passes store
//!   their targets where the renderer asks for a discard. Draws to a window are not covered.
//!
//! Not recorded natively: timestamps. A native pass has none.

use super::metal::{self, Kept};
use super::{wgpu_commands, BindGroup, Buffer, BufferSlice, Device, RenderPipeline};
use super::{BlasBuildEntry, Tlas};
use super::{ColorTarget, DepthTarget, RenderTargets, StoreOp, MAX_COLOR_TARGETS};
use ::wgpu::hal::api::Metal;
use ::wgpu::{
    CommandEncoderDescriptor, ComputePassDescriptor, Extent3d, IndexFormat, QuerySet,
    TexelCopyBufferInfo, TexelCopyTextureInfo,
};
use objc2_metal::{MTLCommandBuffer as _, MTLCommandQueue as _, MTLDevice as _};
use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;
use std::sync::{Arc, Mutex, OnceLock};

// ------------------------------------------------------------ the Metal half of objects

// The objects of every device: the tests that use the hybrid wait for theirs.
type Frame = (Option<metal::CommandBuffer>, metal::Dropped);
static LAST: Mutex<Option<metal::CommandBuffer>> = Mutex::new(None);
static FRAMES: Mutex<VecDeque<Frame>> = Mutex::new(VecDeque::new());

fn list() -> &'static Arc<metal::List> {
    static LIST: OnceLock<Arc<metal::List>> = OnceLock::new();
    LIST.get_or_init(Default::default)
}

/// The frame being recorded ends with `commands`, unless a later call says otherwise.
fn frame_uses(commands: metal::CommandBuffer) {
    *LAST.lock().unwrap_or_else(|e| e.into_inner()) = Some(commands);
}

pub fn frame_ended() {
    let mut done = Vec::new();
    {
        let mut frames = FRAMES.lock().unwrap_or_else(|e| e.into_inner());
        let last = LAST.lock().unwrap_or_else(|e| e.into_inner()).take();
        frames.push_back((last, list().take()));
        while frames.front().is_some_and(|(commands, _)| {
            commands
                .as_ref()
                .is_none_or(|c| c.status().0 >= objc2_metal::MTLCommandBufferStatus::Completed.0)
        }) {
            done.push(frames.pop_front());
        }
    }
    // Freed without the lock: an object may hold others of the list.
    drop(done);
}

pub type ShaderModule = Arc<metal::ShaderSource>;
pub type BindGroupLayout = Arc<metal::GroupLayout>;
pub type PipelineLayout = Arc<[Option<BindGroupLayout>]>;

pub fn device(device: &::wgpu::Device) -> metal::Device {
    let hal = unsafe { device.as_hal::<Metal>() }.expect("metal-hybrid: a Metal device");
    hal.raw_device().clone().into()
}

pub fn buffer(buffer: &::wgpu::Buffer) -> Kept<metal::Buffer> {
    let hal = unsafe { buffer.as_hal::<Metal>() }.expect("metal-hybrid: a Metal buffer");
    Kept::new(list(), hal.raw_handle().clone().into())
}

pub fn texture(view: &::wgpu::TextureView) -> metal::Texture {
    let hal = unsafe { view.as_hal::<Metal>() }.expect("metal-hybrid: a Metal texture");
    hal.raw_handle().clone().into()
}

/// What clears resources. Every device of a process here is the system's one.
/// Runs `record` on the GPU and waits.
fn at_once(
    device: &metal::Device,
    record: impl FnOnce(&metal::CommandBuffer, &mut Option<metal::Blit>, &metal::Buffer),
) {
    static ZEROS: OnceLock<metal::Buffer> = OnceLock::new();
    let zeros = ZEROS.get_or_init(|| {
        let options = objc2_metal::MTLResourceOptions::StorageModeShared;
        let zeros = device.newBufferWithLength_options(metal::ZEROS, options);
        zeros.expect("gpu: memory for zeros").into()
    });
    let commands = zeroing(device).commandBuffer();
    let commands = metal::CommandBuffer::from(commands.expect("gpu: a command buffer"));
    let mut blit = None;
    record(&commands, &mut blit, zeros);
    drop(blit);
    commands.commit();
    commands.waitUntilCompleted();
}

fn zeroing(device: &metal::Device) -> &'static metal::Queue {
    static QUEUE: OnceLock<metal::Queue> = OnceLock::new();
    QUEUE.get_or_init(|| device.newCommandQueue().expect("a queue").into())
}

// Created by `metal`, so that they read as zero, and handed to wgpu, which takes what it is
// handed as written. Its own it would clear when it first sees them used, after a native pass
// has written them or read them.
impl Device {
    pub fn create_texture(&self, desc: &::wgpu::TextureDescriptor<'_>) -> ::wgpu::Texture {
        let on = device(self.wgpu());
        let raw = metal::new_texture(&on, desc);
        at_once(&on, |commands, blit, zeros| {
            metal::zero_texture(commands, blit, zeros, &raw, desc)
        });
        let volume = desc.dimension == ::wgpu::TextureDimension::D3;
        let size = desc.size;
        unsafe {
            let texture = ::wgpu::hal::metal::Device::texture_from_raw(
                raw.retained(),
                desc.format,
                metal::texture_type(desc),
                if volume {
                    1
                } else {
                    size.depth_or_array_layers
                },
                desc.mip_level_count,
                ::wgpu::hal::CopyExtent {
                    width: size.width,
                    height: size.height,
                    depth: if volume {
                        size.depth_or_array_layers
                    } else {
                        1
                    },
                },
            );
            self.wgpu().create_texture_from_hal::<Metal>(texture, desc)
        }
    }

    pub fn create_buffer(&self, desc: &super::BufferDescriptor<'_>) -> Buffer {
        let theirs = ::wgpu::BufferDescriptor {
            label: desc.label,
            size: desc.size,
            usage: super::wgpu_device::buffer_usages(desc.usage),
            mapped_at_creation: desc.mapped_at_creation,
        };
        if desc.mapped_at_creation || desc.size == 0 {
            return Buffer::new(self.wgpu().create_buffer(&theirs));
        }
        let on = device(self.wgpu());
        let raw = metal::new_buffer(&on, desc);
        at_once(&on, |commands, blit, _| {
            metal::zero_buffer(commands, blit, &raw)
        });
        Buffer::new(unsafe {
            let buffer = ::wgpu::hal::metal::Device::buffer_from_raw(raw.retained(), desc.size);
            self.wgpu().create_buffer_from_hal::<Metal>(buffer, &theirs)
        })
    }
}

pub fn shader(desc: &::wgpu::ShaderModuleDescriptor<'_>) -> ShaderModule {
    match &desc.source {
        ::wgpu::ShaderSource::Wgsl(text) => Arc::new(metal::ShaderSource::new(text)),
        _ => panic!("metal-hybrid: only WGSL"),
    }
}

/// For a layout only wgpu knows.
pub fn unknown_layout() -> BindGroupLayout {
    let device = objc2_metal::MTLCreateSystemDefaultDevice().expect("a Metal device");
    Arc::new(metal::GroupLayout::new(device.into(), &[]))
}

pub fn blas(blas: &::wgpu::Blas) -> Kept<metal::AccelerationStructure> {
    let mut blas = blas.clone();
    let hal = unsafe { blas.as_hal::<Metal>() }.expect("metal-hybrid: a Metal structure");
    Kept::new(list(), hal.raw_handle().clone().into())
}

pub fn tlas(tlas: &::wgpu::Tlas) -> Arc<metal::Scene> {
    let mut tlas = tlas.clone();
    let hal = unsafe { tlas.as_hal::<Metal>() }.expect("metal-hybrid: a Metal structure");
    Arc::new(metal::Scene::new(hal.raw_handle().clone().into()))
}

pub fn bind_group(
    layout: &BindGroupLayout,
    entries: &[super::BindGroupEntry<'_>],
) -> Kept<metal::BindGroup> {
    use super::BindingResource as R;
    let entries = entries.iter().map(|entry| {
        let resource = match &entry.resource {
            R::Buffer(binding) => metal::Resource::Buffer {
                buffer: (*binding.buffer.1).clone(),
                offset: binding.offset,
                size: binding
                    .size
                    .map_or(binding.buffer.size() - binding.offset, |size| size.get()),
            },
            R::Sampler(sampler) => metal::Resource::Sampler(sampler.1.clone()),
            R::TextureView(view) => metal::Resource::Texture(texture(view)),
            R::TextureViewArray(views) => {
                metal::Resource::TextureArray(views.iter().map(|view| texture(view)).collect())
            }
            R::SamplerArray(samplers) => {
                metal::Resource::SamplerArray(samplers.iter().map(|s| s.1.clone()).collect())
            }
            R::AccelerationStructure(scene) => metal::Resource::Scene(scene.1.clone()),
        };
        (entry.binding, resource)
    });
    Kept::new(
        list(),
        metal::BindGroup::new(layout.clone(), entries.collect()),
    )
}

fn stage(
    module: &super::ShaderModule,
    entry: Option<&str>,
    options: &::wgpu::PipelineCompilationOptions<'_>,
) -> metal::Stage {
    metal::Stage {
        shader: module.1.clone(),
        entry: entry.map(str::to_owned),
        constants: options
            .constants
            .iter()
            .map(|(name, value)| (name.to_string(), *value))
            .collect(),
    }
}

#[derive(Clone, Debug)]
pub struct ComputePipeline {
    /// None if wgpu made them from the shader. Such a pipeline has no native half that works.
    pub layouts: Option<PipelineLayout>,
    metal: Kept<metal::ComputePipeline>,
}

pub fn compute_pipeline(
    on: &::wgpu::Device,
    desc: &super::ComputePipelineDescriptor<'_>,
) -> ComputePipeline {
    let layouts = desc.layout.map(|layout| layout.1.clone());
    ComputePipeline {
        metal: Kept::new(
            list(),
            metal::ComputePipeline::new(
                device(on),
                desc.label.unwrap_or("(unlabeled)"),
                layouts
                    .as_ref()
                    .map_or(Vec::new(), |layouts| layouts.to_vec()),
                stage(desc.module, desc.entry_point, &desc.compilation_options),
            ),
        ),
        layouts,
    }
}

pub fn render_pipeline(
    on: &::wgpu::Device,
    desc: &super::RenderPipelineDescriptor<'_>,
) -> Kept<metal::RenderPipeline> {
    let source = metal::RenderPipelineSource {
        label: desc.label.unwrap_or("(unlabeled)").to_owned(),
        layouts: desc.layout.map_or(Vec::new(), |layout| layout.1.to_vec()),
        vertex: stage(
            desc.vertex.module,
            desc.vertex.entry_point,
            &desc.vertex.compilation_options,
        ),
        buffers: desc
            .vertex
            .buffers
            .iter()
            .map(|b| (b.array_stride, b.step_mode, b.attributes.to_vec()))
            .collect(),
        primitive: desc.primitive,
        depth: desc.depth_stencil.clone(),
        samples: desc.multisample.count,
        fragment: desc.fragment.as_ref().map(|fragment| {
            (
                stage(
                    fragment.module,
                    fragment.entry_point,
                    &fragment.compilation_options,
                ),
                fragment.targets.to_vec(),
            )
        }),
    };
    Kept::new(list(), metal::RenderPipeline::new(device(on), source))
}

// ------------------------------------------------------------ which passes

#[derive(Clone, Copy, PartialEq, Eq)]
enum Way {
    Wgpu,
    Split,
    Native,
}

fn way(label: &str) -> Way {
    // Only tests' own passes have none, and their pipelines may take wgpu's layouts.
    if label.is_empty() {
        return Way::Wgpu;
    }
    static CHOSEN: OnceLock<[Vec<String>; 2]> = OnceLock::new();
    let [native, split] = CHOSEN.get_or_init(|| {
        ["BLOOM_NATIVE_PASSES", "BLOOM_SPLIT_PASSES"].map(|name| {
            let list = std::env::var(name).unwrap_or_default();
            let labels = list.split(',').map(str::trim).filter(|l| !l.is_empty());
            labels.map(str::to_owned).collect()
        })
    });
    let fits = |pattern: &str| match pattern.strip_suffix('*') {
        Some(start) => label.starts_with(start),
        None => label == pattern,
    };
    let names = |list: &[String]| {
        list.iter().any(|pattern| fits(pattern))
            && !list
                .iter()
                .any(|pattern| pattern.strip_prefix('-').is_some_and(fits))
    };
    if names(native) {
        Way::Native
    } else if names(split) {
        Way::Split
    } else {
        Way::Wgpu
    }
}

#[derive(Default)]
struct Count {
    native: u64,
    passes: u64,
    draws: u64,
    compute: bool,
    /// The time on the GPU of each command buffer that held one such pass.
    seconds: Vec<f64>,
}

/// Before the label of a command buffer that holds one pass.
const APART: &str = "pass ";

static COUNTS: Mutex<BTreeMap<String, Count>> = Mutex::new(BTreeMap::new());

fn stats_file() -> Option<&'static str> {
    static FILE: OnceLock<Option<String>> = OnceLock::new();
    FILE.get_or_init(|| {
        extern "C" fn write() {
            let counts = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
            let lines = counts.iter().map(|(label, count)| {
                let (kind, each) = match count.compute {
                    true => ("compute", "dispatches"),
                    false => ("render", "draws"),
                };
                let mut gpu = count.seconds.clone();
                gpu.sort_by(f64::total_cmp);
                let gpu = |part: usize| 1e6 * gpu.get(gpu.len() * part / 10).unwrap_or(&0.0);
                let (low, middle) = (gpu(1), gpu(5));
                format!(
                    "{label}\tpasses {}\tnative {}\t{each} {}\t{kind}\tgpu us {low:.1} {middle:.1}\n",
                    count.passes, count.native, count.draws
                )
            });
            if let Some(file) = stats_file() {
                let _ = std::fs::write(file, lines.collect::<String>());
            }
        }
        let file = std::env::var("BLOOM_PASS_STATS").ok();
        if file.is_some() {
            unsafe { libc::atexit(write) };
            let _ = ::wgpu::hal::metal::ON_SUBMIT.set(time);
            if std::env::var_os("BLOOM_PASS_ALONE").is_some() {
                ::wgpu::hal::metal::ONE_AT_A_TIME.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
        file
    })
    .as_deref()
}

/// Adds the GPU's time for a pass that has a command buffer of its own, native or not.
fn time(commands: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLCommandBuffer>) {
    let Some(label) = commands.label().map(|label| label.to_string()) else {
        return;
    };
    let Some(label) = label.strip_prefix(APART).map(str::to_owned) else {
        return;
    };
    let done = block2::RcBlock::new(
        move |commands: std::ptr::NonNull<
            objc2::runtime::ProtocolObject<dyn objc2_metal::MTLCommandBuffer>,
        >| {
            let commands = unsafe { commands.as_ref() };
            let seconds = commands.GPUEndTime() - commands.GPUStartTime();
            let mut counts = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
            let count = counts.entry(label.clone()).or_default();
            count.seconds.push(seconds);
        },
    );
    unsafe { commands.addCompletedHandler(block2::RcBlock::as_ptr(&done)) };
}

// ------------------------------------------------------------ recording

/// What was recorded, in order.
#[derive(Debug)]
pub struct CommandBuffer(pub(super) Vec<wgpu_commands::CommandBuffer>);

#[derive(Debug)]
pub struct CommandEncoder {
    device: Device,
    label: Option<String>,
    done: Vec<wgpu_commands::CommandBuffer>,
    open: Option<wgpu_commands::CommandEncoder>,
    /// `open` holds a native pass, or one that stands for it.
    apart: bool,
}

impl Device {
    pub fn create_command_encoder(&self, desc: &CommandEncoderDescriptor<'_>) -> CommandEncoder {
        CommandEncoder {
            device: self.clone(),
            label: desc.label.map(str::to_owned),
            done: Vec::new(),
            open: None,
            apart: false,
        }
    }
}

macro_rules! forward {
    ($(fn $name:ident($($arg:ident: $ty:ty),* $(,)?);)*) => {
        $(pub fn $name(&mut self, $($arg: $ty),*) {
            self.wgpu().$name($($arg),*);
        })*
    };
}

/// Begins wgpu's pass with every target stored. A discard makes wgpu forget that the target was
/// written, and it would clear it at the next load, over what a native pass wrote.
fn begin_stored<'a>(
    encoder: &'a mut wgpu_commands::CommandEncoder,
    targets: &RenderTargets<'_>,
) -> wgpu_commands::RenderPass<'a> {
    let mut color = [const { None }; MAX_COLOR_TARGETS];
    for (slot, target) in color.iter_mut().zip(targets.color) {
        *slot = target
            .as_ref()
            .map(|t| ColorTarget::new(t.view, t.load, StoreOp::Store));
    }
    encoder.begin_render(&RenderTargets {
        label: targets.label,
        color: &color[..targets.color.len()],
        depth: targets
            .depth
            .as_ref()
            .map(|t| DepthTarget::new(t.view, t.load, StoreOp::Store)),
        timestamps: targets.timestamps.clone(),
    })
}

impl CommandEncoder {
    /// The encoder for what wgpu records.
    fn wgpu(&mut self) -> &mut wgpu_commands::CommandEncoder {
        if self.apart {
            self.close();
        }
        self.opened()
    }

    fn opened(&mut self) -> &mut wgpu_commands::CommandEncoder {
        self.open.get_or_insert_with(|| {
            let label = self.label.as_deref();
            let desc = CommandEncoderDescriptor { label };
            wgpu_commands::CommandEncoder::new(&self.device, &desc)
        })
    }

    fn close(&mut self) {
        self.done.extend(self.open.take().map(|open| open.finish()));
        self.apart = false;
    }

    pub fn finish(mut self) -> CommandBuffer {
        self.close();
        CommandBuffer(std::mem::take(&mut self.done))
    }

    pub fn begin_render(&mut self, targets: &RenderTargets<'_>) -> RenderPass<'_> {
        let label = targets.label.unwrap_or("");
        let way = way(label);
        let counted = Counted::new(label, way, false);
        if way != Way::Wgpu {
            self.begin_apart(label);
        }
        let kind = match way {
            Way::Wgpu => Kind::Wgpu(begin_stored(self.wgpu(), targets)),
            Way::Split => {
                // wgpu names the command buffer after the pass.
                let label = format!("{APART}{label}");
                let targets = RenderTargets {
                    label: Some(&label),
                    color: targets.color,
                    depth: targets
                        .depth
                        .as_ref()
                        .map(|t| DepthTarget::new(t.view, t.load, t.store)),
                    timestamps: targets.timestamps.clone(),
                };
                Kind::Wgpu(begin_stored(self.opened(), &targets))
            }
            Way::Native => Kind::Native(Box::new(self.begin_native(targets))),
        };
        RenderPass { kind, counted }
    }

    fn begin_native(&mut self, targets: &RenderTargets<'_>) -> metal::RenderPass {
        let commands: metal::CommandBuffer = {
            let commands = self.opened().raw_metal();
            commands.into()
        };
        frame_uses(commands.clone());
        let views: Vec<_> = targets
            .color
            .iter()
            .map(|target| target.as_ref().map(|target| texture(target.view)))
            .collect();
        let color: Vec<_> = targets
            .color
            .iter()
            .zip(&views)
            .map(|(target, view)| {
                target.as_ref().map(|target| metal::Target {
                    texture: view.as_ref().expect("a view for each target"),
                    load: target.load,
                    store: target.store,
                })
            })
            .collect();
        let view = targets.depth.as_ref().map(|target| texture(target.view));
        let depth = targets.depth.as_ref().map(|target| metal::Target {
            texture: view.as_ref().expect("made above"),
            load: target.load,
            store: target.store,
        });
        metal::RenderPass::begin(&commands, targets.label, &color, depth, None)
    }

    pub fn begin_compute_pass(&mut self, desc: &ComputePassDescriptor<'_>) -> ComputePass<'_> {
        let label = desc.label.unwrap_or("");
        let way = way(label);
        let counted = Counted::new(label, way, true);
        if way != Way::Wgpu {
            self.begin_apart(label);
        }
        let kind = match way {
            Way::Wgpu => ComputeKind::Wgpu(self.wgpu().begin_compute_pass(desc)),
            Way::Split => {
                let label = format!("{APART}{label}");
                ComputeKind::Wgpu(self.opened().begin_compute_pass(&ComputePassDescriptor {
                    label: Some(&label),
                    timestamp_writes: desc.timestamp_writes.clone(),
                }))
            }
            Way::Native => {
                let commands: metal::CommandBuffer = self.opened().raw_metal().into();
                frame_uses(commands.clone());
                ComputeKind::Native(metal::ComputePass::begin(&commands, desc.label, None))
            }
        };
        ComputePass { kind, counted }
    }

    /// The next pass gets an encoder of its own, with the pass's label.
    fn begin_apart(&mut self, label: &str) {
        self.close();
        let label = Some(format!("{APART}{label}"));
        let before = std::mem::replace(&mut self.label, label);
        self.opened();
        self.label = before;
        self.apart = true;
    }

    pub fn build_acceleration_structures<'a>(
        &mut self,
        meshes: impl IntoIterator<Item = BlasBuildEntry<'a>>,
        scene: &Tlas,
    ) {
        self.wgpu().build_acceleration_structures(meshes, scene);
    }

    forward! {
        fn copy_buffer_to_buffer(from: &Buffer, from_at: u64, to: &Buffer, to_at: u64, size: u64);
        fn copy_buffer_to_texture(
            from: TexelCopyBufferInfo<'_>,
            to: TexelCopyTextureInfo<'_>,
            size: Extent3d,
        );
        fn copy_texture_to_buffer(
            from: TexelCopyTextureInfo<'_>,
            to: TexelCopyBufferInfo<'_>,
            size: Extent3d,
        );
        fn copy_texture_to_texture(
            from: TexelCopyTextureInfo<'_>,
            to: TexelCopyTextureInfo<'_>,
            size: Extent3d,
        );
        fn clear_buffer(buffer: &Buffer, at: u64, size: Option<u64>);
        fn resolve_query_set(set: &QuerySet, queries: Range<u32>, to: &Buffer, to_at: u64);
    }

    // A group may not span command buffers, and these only name things in captures.
    pub fn push_debug_group(&mut self, _label: &str) {}
    pub fn pop_debug_group(&mut self) {}
}

#[derive(Debug)]
pub struct RenderPass<'encoder> {
    kind: Kind<'encoder>,
    counted: Option<Counted>,
}

#[derive(Debug)]
enum Kind<'encoder> {
    Wgpu(wgpu_commands::RenderPass<'encoder>),
    Native(Box<metal::RenderPass>),
}

/// `draws` are dispatches in a compute pass.
#[derive(Debug)]
struct Counted {
    label: String,
    native: bool,
    compute: bool,
    draws: u64,
}

impl Counted {
    fn new(label: &str, way: Way, compute: bool) -> Option<Self> {
        stats_file().map(|_| Self {
            label: label.to_owned(),
            native: way == Way::Native,
            compute,
            draws: 0,
        })
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        let mut counts = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
        let count = counts.entry(std::mem::take(&mut self.label)).or_default();
        count.passes += 1;
        count.native += u64::from(self.native);
        count.draws += self.draws;
        count.compute |= self.compute;
    }
}

macro_rules! both {
    ($self:ident, $pass:ident => $wgpu:expr, $native:expr) => {
        match &mut $self.kind {
            Kind::Wgpu($pass) => $wgpu,
            Kind::Native($pass) => $native,
        }
    };
}

impl<'encoder> RenderPass<'encoder> {
    #[inline(always)]
    fn count(&mut self, draws: u32) {
        if let Some(counted) = &mut self.counted {
            counted.draws += u64::from(draws);
        }
    }

    pub fn set_bind_group<'a>(
        &mut self,
        index: u32,
        group: impl Into<Option<&'a BindGroup>>,
        offsets: &[u32],
    ) {
        let group = group.into();
        both!(self, pass => pass.set_bind_group(index, group, offsets), {
            if let Some(group) = group {
                pass.set_bind_group(index, &group.1, offsets);
            }
        });
    }

    pub fn set_pipeline(&mut self, pipeline: &RenderPipeline) {
        both!(self, pass => pass.set_pipeline(pipeline), pass.set_pipeline(&pipeline.1));
    }

    pub fn set_vertex_buffer(&mut self, slot: u32, buffer: BufferSlice<'_>) {
        both!(self, pass => pass.set_vertex_buffer(slot, buffer),
            pass.set_vertex_buffer(slot, &buffer.1.1, buffer.0.offset()));
    }

    pub fn set_index_buffer(&mut self, buffer: BufferSlice<'_>, format: IndexFormat) {
        both!(self, pass => pass.set_index_buffer(buffer, format),
            pass.set_index_buffer(&buffer.1.1, buffer.0.offset(), format));
    }

    pub fn set_viewport(&mut self, x: f32, y: f32, w: f32, h: f32, near: f32, far: f32) {
        both!(self, pass => pass.set_viewport(x, y, w, h, near, far),
            pass.set_viewport(x, y, w, h, near, far));
    }

    pub fn set_scissor_rect(&mut self, x: u32, y: u32, w: u32, h: u32) {
        both!(self, pass => pass.set_scissor_rect(x, y, w, h), pass.set_scissor_rect(x, y, w, h));
    }

    pub fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        self.count(1);
        both!(self, pass => pass.draw(vertices, instances), pass.draw(vertices, instances));
    }

    pub fn draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>) {
        self.count(1);
        both!(self, pass => pass.draw_indexed(indices, base_vertex, instances),
            pass.draw_indexed(indices, base_vertex, instances));
    }

    pub fn draw_indirect(&mut self, arguments: &Buffer, at: u64) {
        self.count(1);
        both!(self, pass => pass.draw_indirect(arguments, at), pass.draw_indirect(&arguments.1, at));
    }

    pub fn draw_indexed_indirect(&mut self, arguments: &Buffer, at: u64) {
        self.count(1);
        both!(self, pass => pass.draw_indexed_indirect(arguments, at),
            pass.draw_indexed_indirect(&arguments.1, at));
    }

    pub fn multi_draw_indirect(&mut self, arguments: &Buffer, at: u64, count: u32) {
        self.count(count);
        both!(self, pass => pass.multi_draw_indirect(arguments, at, count), {
            for n in 0..u64::from(count) {
                pass.draw_indirect(&arguments.1, at + n * 16);
            }
        });
    }

    pub fn multi_draw_indexed_indirect(&mut self, arguments: &Buffer, at: u64, count: u32) {
        self.count(count);
        both!(self, pass => pass.multi_draw_indexed_indirect(arguments, at, count), {
            for n in 0..u64::from(count) {
                pass.draw_indexed_indirect(&arguments.1, at + n * 20);
            }
        });
    }

    pub fn multi_draw_indirect_count(
        &mut self,
        arguments: &Buffer,
        at: u64,
        counter: &Buffer,
        counter_at: u64,
        max: u32,
    ) {
        both!(self, pass => pass.multi_draw_indirect_count(arguments, at, counter, counter_at, max), {
            let _ = pass;
            unimplemented!("Metal has no draw count from a buffer; wgpu does not offer it there")
        });
    }

    pub fn multi_draw_indexed_indirect_count(
        &mut self,
        arguments: &Buffer,
        at: u64,
        counter: &Buffer,
        counter_at: u64,
        max: u32,
    ) {
        both!(self,
            pass => pass.multi_draw_indexed_indirect_count(arguments, at, counter, counter_at, max),
            {
                let _ = pass;
                unimplemented!("Metal has no draw count from a buffer; wgpu does not offer it there")
            }
        );
    }
}

#[derive(Debug)]
pub struct ComputePass<'encoder> {
    kind: ComputeKind<'encoder>,
    counted: Option<Counted>,
}

#[derive(Debug)]
enum ComputeKind<'encoder> {
    Wgpu(wgpu_commands::ComputePass<'encoder>),
    Native(metal::ComputePass),
}

impl<'encoder> ComputePass<'encoder> {
    fn count(&mut self) {
        if let Some(counted) = &mut self.counted {
            counted.draws += 1;
        }
    }

    pub fn set_bind_group<'a>(
        &mut self,
        index: u32,
        group: impl Into<Option<&'a BindGroup>>,
        offsets: &[u32],
    ) {
        let group = group.into();
        match &mut self.kind {
            ComputeKind::Wgpu(pass) => pass.set_bind_group(index, group, offsets),
            ComputeKind::Native(pass) => {
                if let Some(group) = group {
                    pass.set_bind_group(index, &group.1, offsets);
                }
            }
        }
    }

    pub fn set_pipeline(&mut self, pipeline: &super::ComputePipeline) {
        match &mut self.kind {
            ComputeKind::Wgpu(pass) => pass.set_pipeline(pipeline),
            ComputeKind::Native(pass) => pass.set_pipeline(&pipeline.1.metal),
        }
    }

    pub fn dispatch_workgroups(&mut self, x: u32, y: u32, z: u32) {
        self.count();
        match &mut self.kind {
            ComputeKind::Wgpu(pass) => pass.dispatch_workgroups(x, y, z),
            ComputeKind::Native(pass) => pass.dispatch_workgroups(x, y, z),
        }
    }

    pub fn dispatch_workgroups_indirect(&mut self, arguments: &Buffer, at: u64) {
        self.count();
        match &mut self.kind {
            ComputeKind::Wgpu(pass) => pass.dispatch_workgroups_indirect(arguments, at),
            ComputeKind::Native(pass) => pass.dispatch_workgroups_indirect(&arguments.1, at),
        }
    }
}
