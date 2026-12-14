//! The `vulkan-hybrid` feature: wgpu's Vulkan backend with chosen passes
//! recorded by this backend, to bring it up one pass at a time against the
//! frames wgpu draws. A test build, never a shipping one.
//!
//! wgpu owns the device, memory, the rest of the frame and every resource.
//! Objects a draw needs have a second half (`halves.rs`).
//!
//! - `BLOOM_NATIVE_PASSES`: labels of the passes to record natively, separated by commas; a
//!   label may end in `*`, and with `-` before it is left out.
//! - `BLOOM_SPLIT_PASSES`: the same, but recorded by wgpu, with everything else the hybrid does
//!   around a native pass. The two compared give the cost of the recording alone.
//! - `BLOOM_PASS_STATS`: a file that gets passes and draws per label when the process ends, and on
//!   macOS the instructions the recording thread spent from the pass's begin to its end: the
//!   10th percentile and the median. That is the recording alone, without the submit.
//!
//! How a native pass fits between wgpu's:
//!
//! - It is recorded into a command buffer of its own and submitted on wgpu's queue, after
//!   wgpu has submitted what was recorded before it. So `CommandBuffer` is a list, and one
//!   submit of the renderer's becomes several.
//! - Image layouts: wgpu's tracker says what each image is in after wgpu's last submit
//!   (`wgpu_core::bloom_dump`, a tap of the patched wgpu-core). The images the pass uses are
//!   brought to the layouts the pass needs before it and back after it, so wgpu finds them as
//!   it left them.
//! - wgpu clears a texture it has not seen written when it is first used, which would be
//!   over what a native pass drew. So before a native pass first draws to a view, wgpu
//!   records an empty pass on the same targets, and wgpu's passes store their targets where
//!   the renderer asks for a discard.
//!
//! Not recorded natively: timestamps, and anything with rays.

use super::super::{wgpu_commands, BindGroup, Buffer, BufferSlice, Device, RenderPipeline};
use super::super::{BlasBuildEntry, Tlas};
use super::super::{ColorTarget, DepthTarget, LoadOp, RenderTargets, StoreOp, MAX_COLOR_TARGETS};
use super::halves::{self, ImageUse, Kept, Shared, Viewed};
use super::record;
use crate::gpu::Extent3d;
use crate::gpu::{
    CommandEncoderDescriptor, ComputePassDescriptor, IndexFormat, QuerySet, TexelCopyBufferInfo,
    TexelCopyTextureInfo,
};
use ash::vk;
use std::collections::{BTreeMap, HashSet};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

// ------------------------------------------------------------ the Vulkan half of objects

pub type ShaderModule = Arc<halves::ShaderSource>;
pub type BindGroupLayout = Kept<halves::GroupLayout>;
pub type PipelineLayout = Arc<[Option<BindGroupLayout>]>;

pub fn device(device: &::wgpu::Device) -> halves::Device {
    Shared::of(device)
}

pub fn buffer(buffer: &::wgpu::Buffer) -> Kept<halves::Buffer> {
    // Null on a device that is not Vulkan's, where no pass is native.
    let hal = unsafe { buffer.as_hal::<::wgpu::hal::api::Vulkan>() };
    let raw = hal.map_or(vk::Buffer::null(), |hal| unsafe { hal.raw_handle() });
    Kept::plain(halves::Buffer(raw))
}

pub fn shader(desc: &crate::gpu::ShaderModuleDescriptor<'_>) -> ShaderModule {
    match &desc.source {
        crate::gpu::ShaderSource::Wgsl(text) => Arc::new(halves::ShaderSource(text.to_string())),
    }
}

/// For a layout only wgpu knows.
pub fn unknown_layout() -> BindGroupLayout {
    halves::GroupLayout::unknown()
}

pub fn blas(_blas: &::wgpu::Blas) -> Kept<halves::AccelerationStructure> {
    Kept::plain(halves::AccelerationStructure)
}

pub fn tlas(_tlas: &::wgpu::Tlas) -> Arc<halves::Scene> {
    Arc::new(halves::Scene)
}

pub fn bind_group(
    layout: &BindGroupLayout,
    entries: &[super::super::BindGroupEntry<'_>],
) -> Kept<halves::BindGroup> {
    use super::super::BindingResource as R;
    if !layout.is_native() {
        return halves::BindGroup::new(layout, Vec::new());
    }
    let entries = entries.iter().map(|entry| {
        let resource = match &entry.resource {
            R::Buffer(binding) => halves::Entry::Buffer {
                buffer: binding.buffer.1 .0,
                offset: binding.offset,
                size: binding.size.map_or(vk::WHOLE_SIZE, |size| size.get()),
            },
            R::Sampler(sampler) => halves::Entry::Sampler(sampler.1.clone()),
            R::TextureView(view) => halves::Entry::Texture(Viewed::of(&view.0)),
            R::TextureViewArray(_) => halves::Entry::Missing("array of textures"),
            R::SamplerArray(_) => halves::Entry::Missing("array of samplers"),
            R::AccelerationStructure(_) => halves::Entry::Missing("acceleration structure"),
        };
        (entry.binding, resource)
    });
    halves::BindGroup::new(layout, entries.collect())
}

fn stage(
    module: &super::super::ShaderModule,
    entry: Option<&str>,
    options: &crate::gpu::PipelineCompilationOptions<'_>,
) -> halves::Stage {
    halves::Stage {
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
    native: Kept<halves::ComputePipeline>,
}

pub fn compute_pipeline(
    on: &::wgpu::Device,
    desc: &super::super::ComputePipelineDescriptor<'_>,
) -> ComputePipeline {
    let layouts = desc.layout.map(|layout| layout.1.clone());
    ComputePipeline {
        native: halves::ComputePipeline::new(
            device(on),
            desc.label.unwrap_or("(unlabeled)"),
            layouts.as_ref().map(|layouts| layouts.to_vec()),
            stage(desc.module, desc.entry_point, &desc.compilation_options),
        ),
        layouts,
    }
}

pub fn render_pipeline(
    on: &::wgpu::Device,
    desc: &super::super::RenderPipelineDescriptor<'_>,
) -> Kept<halves::RenderPipeline> {
    let source = halves::RenderPipelineSource {
        label: desc.label.unwrap_or("(unlabeled)").to_owned(),
        layouts: desc.layout.map(|layout| layout.1.to_vec()),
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
        multisample: desc.multisample,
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
    halves::RenderPipeline::new(device(on), source)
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
    /// Of each pass, from before its begin to after its end, and of that the part from the
    /// backend's own begin on: without what only the hybrid does before a pass.
    instructions: Vec<u64>,
    recording: Vec<u64>,
}

/// Instructions this thread has retired, where the system tells (macOS).
fn thread_instructions() -> u64 {
    #[cfg(target_os = "macos")]
    {
        extern "C" {
            fn thread_selfcounts(kind: u32, buffer: *mut [u64; 2], size: usize) -> i32;
        }
        const THSC_CPI: u32 = 1; // instructions, cycles
        let mut counts = [0u64; 2];
        if unsafe { thread_selfcounts(THSC_CPI, &mut counts, 16) } == 0 {
            return counts[0];
        }
    }
    0
}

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
                let parts = |all: &[u64]| {
                    let mut all = all.to_vec();
                    all.sort_unstable();
                    let part = |tenths: usize| *all.get(all.len() * tenths / 10).unwrap_or(&0);
                    (part(1), part(5))
                };
                let (whole, recording) = (parts(&count.instructions), parts(&count.recording));
                format!(
                    "{label}\tpasses {}\tnative {}\t{each} {}\t{kind}\tinstructions {} {}\trecording {} {}\n",
                    count.passes, count.native, count.draws, whole.0, whole.1, recording.0, recording.1
                )
            });
            if let Some(file) = stats_file() {
                let _ = std::fs::write(file, lines.collect::<String>());
            }
        }
        let file = std::env::var("BLOOM_PASS_STATS").ok();
        if file.is_some() {
            unsafe { libc::atexit(write) };
        }
        file
    })
    .as_deref()
}

/// `draws` are dispatches in a compute pass.
#[derive(Debug)]
struct Counted {
    label: String,
    native: bool,
    compute: bool,
    draws: u64,
    began: u64,
    recording_from: u64,
}

impl Counted {
    fn new(label: &str, way: Way, compute: bool) -> Option<Self> {
        stats_file().map(|_| Self {
            label: label.to_owned(),
            native: way == Way::Native,
            compute,
            draws: 0,
            began: thread_instructions(),
            recording_from: 0,
        })
    }
}

/// Called where the backend's own begin of the pass starts.
fn recording(counted: &mut Option<Counted>) {
    if let Some(counted) = counted {
        counted.recording_from = thread_instructions();
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        let now = thread_instructions();
        let spent = now - self.began;
        let recording = now - self.recording_from;
        let mut counts = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
        let count = counts.entry(std::mem::take(&mut self.label)).or_default();
        count.instructions.push(spent);
        count.recording.push(recording);
        count.passes += 1;
        count.native += u64::from(self.native);
        count.draws += self.draws;
        count.compute |= self.compute;
    }
}

// ------------------------------------------------------------ submitting

/// A native pass, recorded and not yet submitted.
#[derive(Debug)]
pub struct Native {
    shared: Arc<Shared>,
    commands: vk::CommandBuffer,
    uses: Vec<ImageUse>,
    /// For the check against the graph's declarations: the pass's label and the step it is in.
    label: String,
    step: Option<String>,
    /// Told apart from every other native pass.
    serial: u64,
}

#[derive(Debug)]
pub enum Item {
    Wgpu(wgpu_commands::CommandBuffer),
    /// A pass of wgpu's that stands for a native one: submitted alone, as that would be.
    Apart(wgpu_commands::CommandBuffer),
    Native(Native),
}

/// What was recorded, in order.
#[derive(Debug)]
pub struct CommandBuffer(Vec<Item>);

const UNINITIALIZED: u32 = 1 << 0;
const COPY_SRC: u32 = 1 << 2;
const COPY_DST: u32 = 1 << 3;
const RESOURCE: u32 = 1 << 4;
const COLOR_TARGET: u32 = 1 << 5;
const DEPTH_STENCIL_WRITE: u32 = 1 << 7;

/// wgpu-hal's `derive_image_layout`: the layout wgpu has an image in, by the use its tracker holds.
pub fn layout_of(uses: u32, depth: bool) -> vk::ImageLayout {
    match uses {
        UNINITIALIZED => vk::ImageLayout::UNDEFINED,
        COPY_SRC => vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        COPY_DST => vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        RESOURCE if !depth => vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        COLOR_TARGET => vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        DEPTH_STENCIL_WRITE => vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        _ if depth => vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        _ => vk::ImageLayout::GENERAL,
    }
}

impl Native {
    /// Submits the pass between two command buffers that bring its images to the layouts it
    /// needs and back to the ones wgpu left them in.
    fn submit(self) {
        let Native {
            shared,
            commands,
            mut uses,
            label,
            step,
            ..
        } = self;
        declared::record(label, step, &uses);
        let device = &shared.device;
        let states = wgpu_core::bloom_dump::last_states();
        // One barrier per image, mip and run of layers that wgpu holds in one state.
        let mut seen = HashSet::new();
        let mut there = Vec::new();
        let mut back = Vec::new();
        uses.sort_by_key(|u| (u.id, u.mips.start, u.layers.start));
        for used in &uses {
            for mip in used.mips.clone() {
                let held = states.iter().filter(|state| {
                    state.texture
                        && state.id == used.id
                        && state.mip == mip
                        && state.layers.start < used.layers.end
                        && used.layers.start < state.layers.end
                });
                let mut found = false;
                for state in held {
                    found = true;
                    let layers = state.layers.start.max(used.layers.start)
                        ..state.layers.end.min(used.layers.end);
                    if !seen.insert((used.id, mip, layers.start, layers.end)) {
                        let same = uses.iter().all(|other| {
                            other.id != used.id
                                || !other.mips.contains(&mip)
                                || other.layers.start >= layers.end
                                || layers.start >= other.layers.end
                                || other.layout == used.layout
                        });
                        assert!(
                            same,
                            "vulkan-hybrid: a pass needs {} in two layouts",
                            state.label
                        );
                        continue;
                    }
                    let old = layout_of(state.uses, used.depth);
                    assert!(
                        old != vk::ImageLayout::UNDEFINED,
                        "vulkan-hybrid: {} was never written by wgpu",
                        state.label
                    );
                    if old == used.layout {
                        continue;
                    }
                    let range = vk::ImageSubresourceRange::default()
                        .aspect_mask(used.aspect)
                        .base_mip_level(mip)
                        .level_count(1)
                        .base_array_layer(layers.start)
                        .layer_count(layers.end - layers.start);
                    let all = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
                    let barrier = |from, to| {
                        vk::ImageMemoryBarrier::default()
                            .src_access_mask(all)
                            .dst_access_mask(all)
                            .old_layout(from)
                            .new_layout(to)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .image(used.image)
                            .subresource_range(range)
                    };
                    there.push(barrier(old, used.layout));
                    back.push(barrier(used.layout, old));
                }
                assert!(
                    found,
                    "vulkan-hybrid: wgpu's tracker does not know an image of a native pass"
                );
            }
        }
        unsafe {
            device
                .end_command_buffer(commands)
                .expect("the pass, recorded");
            let around = {
                let pool = shared.pool.lock().unwrap();
                let info = vk::CommandBufferAllocateInfo::default()
                    .command_pool(*pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(2);
                device
                    .allocate_command_buffers(&info)
                    .expect("two command buffers")
            };
            for (commands, barriers) in [(around[0], &there), (around[1], &back)] {
                let begin = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                device
                    .begin_command_buffer(commands, &begin)
                    .expect("begun");
                if !barriers.is_empty() {
                    device.cmd_pipeline_barrier(
                        commands,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        barriers,
                    );
                }
                device.end_command_buffer(commands).expect("ended");
            }
            let all = [around[0], commands, around[1]];
            let submit = [vk::SubmitInfo::default().command_buffers(&all)];
            device
                .queue_submit(shared.queue, &submit, vk::Fence::null())
                .expect("submitted");
            shared.spent.lock().unwrap().extend(all);
        }
        halves::submitted(&shared);
    }
}

/// What the native passes of a frame did to images, for the check against what the graph's steps
/// declare (`renderer/graph/check_native.rs`). The hybrid takes its barriers from what a pass
/// binds; a backend that owns the frame takes them from the declarations, so the two must agree.
pub mod declared {
    use super::ImageUse;
    use ash::vk::Handle;
    use std::cell::RefCell;
    use std::ops::Range;

    pub const STEP: &str = "bloom-step:";
    pub const LEAVE: &str = "bloom-leave:";

    /// Part of an image and the layout a native pass needed it in.
    #[derive(Debug, Clone)]
    pub struct Used {
        /// The `VkImage`, as `texture_id` gives it.
        pub image: usize,
        pub mips: Range<u32>,
        pub layers: Range<u32>,
        pub layout: ash::vk::ImageLayout,
    }

    /// One native pass.
    #[derive(Debug, Clone)]
    pub struct Recorded {
        pub label: String,
        /// The step marked last before the pass began (or inside it), if any.
        pub step: Option<String>,
        pub uses: Vec<Used>,
    }

    thread_local! {
        static CURRENT: RefCell<Option<String>> = const { RefCell::new(None) };
        static PASSES: RefCell<Vec<Recorded>> = const { RefCell::new(Vec::new()) };
    }

    /// `BLOOM_BARRIER_CHECK=0` switches the recording off (for measurements).
    fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("BLOOM_BARRIER_CHECK").as_deref() != Ok("0"))
    }

    /// The name in a step mark.
    pub(super) fn step_of(text: &str) -> Option<&str> {
        text.strip_prefix(STEP)
    }

    pub(super) fn mark(text: &str) {
        if let Some(step) = step_of(text) {
            CURRENT.with(|current| *current.borrow_mut() = Some(step.to_owned()));
        } else if text.starts_with(LEAVE) {
            CURRENT.with(|current| *current.borrow_mut() = None);
        }
    }

    /// A step is one pass: the pass that begins takes the mark with it.
    pub(super) fn take_step() -> Option<String> {
        CURRENT.with(|current| current.borrow_mut().take())
    }

    pub(super) fn record(label: String, step: Option<String>, uses: &[ImageUse]) {
        if !on() {
            return;
        }
        let uses = uses.iter().map(|used| Used {
            image: used.image.as_raw() as usize,
            mips: used.mips.clone(),
            layers: used.layers.clone(),
            layout: used.layout,
        });
        let pass = Recorded {
            label,
            step,
            uses: uses.collect(),
        };
        PASSES.with(|passes| passes.borrow_mut().push(pass));
    }

    /// The native passes submitted on this thread since the last call.
    pub fn take() -> Vec<Recorded> {
        PASSES.with(|passes| std::mem::take(&mut *passes.borrow_mut()))
    }

    /// What `Used::image` is for this texture; 0 on a device that is not Vulkan's.
    pub fn texture_id(texture: &crate::gpu::Texture) -> usize {
        let hal = unsafe { texture.0.as_hal::<::wgpu::hal::api::Vulkan>() };
        hal.map_or(0, |texture| {
            unsafe { texture.raw_handle() }.as_raw() as usize
        })
    }
}

/// The frame is over: what was dropped during it can go. The frame buffer calls this.
pub fn frame_ended() {
    super::halves::frame_ended();
}

/// The renderer's submit: wgpu's command buffers in runs, native passes between them.
pub fn submit(
    queue: &::wgpu::Queue,
    commands: impl IntoIterator<Item = CommandBuffer>,
) -> ::wgpu::SubmissionIndex {
    thread_local! {
        static WATCHING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    let mut run = Vec::new();
    let mut last = None;
    for item in commands.into_iter().flat_map(|commands| commands.0) {
        match item {
            Item::Wgpu(commands) => run.push(commands.0),
            Item::Apart(commands) => {
                // As for a native pass, the tracker's states read and all, so that the two
                // differ by the recording alone.
                if !WATCHING.replace(true) {
                    wgpu_core::bloom_dump::watch_states();
                }
                queue.submit(run.drain(..));
                std::hint::black_box(wgpu_core::bloom_dump::last_states());
                last = Some(queue.submit([commands.0]));
            }
            Item::Native(native) => {
                if !WATCHING.replace(true) {
                    wgpu_core::bloom_dump::watch_states();
                }
                // Also when the run is empty: what the queue was given to write goes with it,
                // and the tracker's states are read after it.
                last = Some(queue.submit(run.drain(..)));
                native.submit();
            }
        }
    }
    if !run.is_empty() || last.is_none() {
        last = Some(queue.submit(run));
    }
    last.expect("set above")
}

// ------------------------------------------------------------ recording

#[derive(Debug)]
pub struct CommandEncoder {
    device: Device,
    label: Option<String>,
    done: Vec<Item>,
    open: Option<wgpu_commands::CommandEncoder>,
    /// `open` holds a pass that stands for a native one.
    apart: bool,
}

impl Device {
    pub fn create_buffer(&self, desc: &super::super::BufferDescriptor<'_>) -> Buffer {
        Buffer::new(self.wgpu().create_buffer(&::wgpu::BufferDescriptor {
            label: desc.label,
            size: desc.size,
            usage: super::super::wgpu_device::buffer_usages(desc.usage),
            mapped_at_creation: desc.mapped_at_creation,
        }))
    }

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

static NATIVE_PASSES: AtomicU64 = AtomicU64::new(0);

impl CommandEncoder {
    /// wgpu's on a device that is not Vulkan's.
    fn way(&self, label: &str) -> Way {
        match way(label) {
            Way::Wgpu => Way::Wgpu,
            chosen if Shared::of(self.device.wgpu()).is_some() => chosen,
            _ => Way::Wgpu,
        }
    }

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
        let apart = std::mem::take(&mut self.apart);
        self.done.extend(self.open.take().map(|open| match apart {
            true => Item::Apart(open.finish()),
            false => Item::Wgpu(open.finish()),
        }));
    }

    pub fn finish(mut self) -> CommandBuffer {
        self.close();
        CommandBuffer(std::mem::take(&mut self.done))
    }

    /// Where a graph step begins or ends (`graph_step!`, `graph_leave!`): the next native pass
    /// is checked against that step's declaration (`declared`).
    pub fn mark(&mut self, text: &str) {
        declared::mark(text);
    }

    /// The next pass of wgpu's gets an encoder of its own.
    fn begin_apart(&mut self) {
        self.close();
        self.opened();
        self.apart = true;
    }

    /// A command buffer of this backend's for one pass, after everything recorded so far.
    fn begin_native(&mut self, label: &str) -> &mut Native {
        self.close();
        let shared = Shared::of(self.device.wgpu()).expect("asked in `way`");
        let commands = unsafe {
            let pool = shared.pool.lock().unwrap();
            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(*pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let commands = shared
                .device
                .allocate_command_buffers(&info)
                .expect("a command buffer")[0];
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            shared
                .device
                .begin_command_buffer(commands, &begin)
                .expect("begun");
            commands
        };
        self.done.push(Item::Native(Native {
            shared,
            commands,
            uses: Vec::new(),
            label: label.to_owned(),
            step: declared::take_step(),
            serial: NATIVE_PASSES.fetch_add(1, Ordering::Relaxed),
        }));
        match self.done.last_mut() {
            Some(Item::Native(native)) => native,
            _ => unreachable!(),
        }
    }

    /// What every pass that is not wgpu's own way has before it: wgpu sees the targets
    /// written, once per view, so it will not clear them later.
    fn touch(&mut self, targets: &RenderTargets<'_>, viewed: &[Viewed]) {
        let shared = Shared::of(self.device.wgpu()).expect("asked in `way`");
        let new = {
            let mut touched = shared.touched.lock().unwrap();
            viewed
                .iter()
                .fold(false, |new, view| touched.insert(view.serial) | new)
        };
        if new {
            let mut color = [const { None }; MAX_COLOR_TARGETS];
            for (slot, target) in color.iter_mut().zip(targets.color) {
                *slot = target
                    .as_ref()
                    .map(|t| ColorTarget::new(t.view, LoadOp::Load, StoreOp::Store));
            }
            let depth = targets.depth.as_ref();
            drop(self.wgpu().begin_render(&RenderTargets {
                label: Some("vulkan-hybrid touch"),
                color: &color[..targets.color.len()],
                depth: depth.map(|t| DepthTarget::new(t.view, LoadOp::Load, StoreOp::Store)),
                timestamps: None,
            }));
        }
    }

    pub fn begin_render(&mut self, targets: &RenderTargets<'_>) -> RenderPass<'_> {
        let label = targets.label.unwrap_or("");
        let way = self.way(label);
        let mut counted = Counted::new(label, way, false);
        if way == Way::Wgpu {
            self.wgpu();
            recording(&mut counted);
            let kind = Kind::Wgpu(begin_stored(self.wgpu(), targets));
            return RenderPass { kind, counted };
        }
        let colors: Vec<Option<Viewed>> = targets
            .color
            .iter()
            .map(|t| t.as_ref().map(|t| Viewed::of(&t.view.0)))
            .collect();
        let depth = targets.depth.as_ref().map(|t| Viewed::of(&t.view.0));
        let all: Vec<Viewed> = colors.iter().flatten().chain(&depth).cloned().collect();
        self.touch(targets, &all);
        if way == Way::Split {
            self.begin_apart();
            recording(&mut counted);
            let kind = Kind::Wgpu(begin_stored(self.opened(), targets));
            return RenderPass { kind, counted };
        }

        let first = all.first().expect("vulkan-hybrid: a pass with a target");
        let (extent, samples) = ((first.width, first.height, 1), first.samples);
        let Native {
            shared,
            commands,
            uses,
            serial,
            ..
        } = self.begin_native(label);
        let target = |viewed: &Viewed, clear, store| record::Target {
            view: viewed.view,
            format: super::convert::format(viewed.format),
            clear,
            store: store == StoreOp::Store,
        };
        let color_targets: Vec<_> = (targets.color.iter().zip(&colors))
            .map(|(given, viewed)| {
                let (given, viewed) = (given.as_ref()?, viewed.as_ref()?);
                let clear = match given.load {
                    LoadOp::Clear(c) => Some(super::convert::clear_color(viewed.format, c)),
                    LoadOp::Load => None,
                };
                uses.push(viewed.used(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL));
                Some(target(viewed, clear, given.store))
            })
            .collect();
        let depth_target = targets
            .depth
            .as_ref()
            .zip(depth.as_ref())
            .map(|(given, viewed)| {
                let (clear, value) = match given.load {
                    LoadOp::Clear(value) => (Some(vk::ClearColorValue::default()), value),
                    LoadOp::Load => (None, 0.0),
                };
                uses.push(viewed.used(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL));
                (target(viewed, clear, given.store), value)
            });
        let mut passes = shared.passes.lock().unwrap();
        {
            // A framebuffer cached for a view that is gone must not serve the view that
            // has its handle now.
            let mut seen = shared.seen_views.lock().unwrap();
            for viewed in &all {
                if seen
                    .insert(viewed.view, viewed.serial)
                    .is_some_and(|was| was != viewed.serial)
                {
                    passes.forget_view(viewed.view);
                }
            }
        }
        recording(&mut counted);
        let pass = record::RenderPass::begin(
            &shared.device,
            *commands,
            &mut passes,
            &color_targets,
            depth_target,
            extent,
            samples,
        );
        let kind = Kind::Native(NativeRender {
            pass,
            uses,
            serial: *serial,
        });
        RenderPass { kind, counted }
    }

    pub fn begin_compute_pass(&mut self, desc: &ComputePassDescriptor<'_>) -> ComputePass<'_> {
        let label = desc.label.unwrap_or("");
        let way = self.way(label);
        let mut counted = Counted::new(label, way, true);
        let kind = match way {
            Way::Wgpu => {
                self.wgpu();
                recording(&mut counted);
                ComputeKind::Wgpu(self.wgpu().begin_compute_pass(desc))
            }
            Way::Split => {
                self.begin_apart();
                recording(&mut counted);
                ComputeKind::Wgpu(self.opened().begin_compute_pass(desc))
            }
            Way::Native => {
                let Native {
                    shared,
                    commands,
                    uses,
                    serial,
                    step,
                    ..
                } = self.begin_native(label);
                recording(&mut counted);
                let pass = record::ComputePass::begin(&shared.device, *commands);
                ComputeKind::Native(NativeCompute {
                    pass,
                    uses,
                    step,
                    serial: *serial,
                })
            }
        };
        ComputePass { kind, counted }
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
    Native(NativeRender<'encoder>),
}

struct NativeRender<'encoder> {
    pass: record::RenderPass<'encoder>,
    uses: &'encoder mut Vec<ImageUse>,
    serial: u64,
}

impl std::fmt::Debug for NativeRender<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "NativeRender({})", self.serial)
    }
}

/// The group's set, and its images' layouts into the pass's list the first time it is set there.
#[inline(always)]
fn taken<'a>(
    group: &'a BindGroup,
    uses: &mut Vec<ImageUse>,
    serial: u64,
) -> &'a super::group::BindGroup {
    let made = group.1.made();
    if !made.uses.is_empty() && made.taken_by.swap(serial, Ordering::Relaxed) != serial {
        uses.extend_from_slice(&made.uses);
    }
    &made.group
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
                let set = taken(group, pass.uses, pass.serial);
                pass.pass.set_bind_group(index, set, offsets);
            }
        });
    }

    pub fn set_pipeline(&mut self, pipeline: &RenderPipeline) {
        both!(self, pass => pass.set_pipeline(pipeline), pass.pass.set_pipeline(pipeline.1.made()));
    }

    pub fn set_vertex_buffer(&mut self, slot: u32, buffer: BufferSlice<'_>) {
        both!(self, pass => pass.set_vertex_buffer(slot, buffer),
            pass.pass.set_vertex_buffer(slot, buffer.1.1.0, buffer.0.offset()));
    }

    pub fn set_index_buffer(&mut self, buffer: BufferSlice<'_>, format: IndexFormat) {
        both!(self, pass => pass.set_index_buffer(buffer, format),
            pass.pass.set_index_buffer(buffer.1.1.0, buffer.0.offset(), format == IndexFormat::Uint32));
    }

    pub fn set_viewport(&mut self, x: f32, y: f32, w: f32, h: f32, near: f32, far: f32) {
        both!(self, pass => pass.set_viewport(x, y, w, h, near, far),
            pass.pass.set_viewport(x, y, w, h, near, far));
    }

    pub fn set_scissor_rect(&mut self, x: u32, y: u32, w: u32, h: u32) {
        both!(self, pass => pass.set_scissor_rect(x, y, w, h), pass.pass.set_scissor_rect(x, y, w, h));
    }

    pub fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        self.count(1);
        // To prove a comparison of frames sees a native pass that draws wrongly.
        static BROKEN: OnceLock<bool> = OnceLock::new();
        let broken = *BROKEN.get_or_init(|| std::env::var_os("BLOOM_NATIVE_BROKEN").is_some());
        if broken && matches!(self.kind, Kind::Native(_)) {
            return;
        }
        both!(self, pass => pass.draw(vertices, instances), pass.pass.draw(vertices, instances));
    }

    pub fn draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>) {
        self.count(1);
        both!(self, pass => pass.draw_indexed(indices, base_vertex, instances),
            pass.pass.draw_indexed(indices, base_vertex, instances));
    }

    pub fn draw_indirect(&mut self, arguments: &Buffer, at: u64) {
        self.count(1);
        both!(self, pass => pass.draw_indirect(arguments, at),
            pass.pass.draw_indirect(arguments.1.0, at, 1, 0));
    }

    pub fn draw_indexed_indirect(&mut self, arguments: &Buffer, at: u64) {
        self.count(1);
        both!(self, pass => pass.draw_indexed_indirect(arguments, at),
            pass.pass.draw_indexed_indirect(arguments.1.0, at, 1, 0));
    }

    pub fn multi_draw_indirect(&mut self, arguments: &Buffer, at: u64, count: u32) {
        self.count(count);
        both!(self, pass => pass.multi_draw_indirect(arguments, at, count),
            pass.pass.draw_indirect(arguments.1.0, at, count, 16));
    }

    pub fn multi_draw_indexed_indirect(&mut self, arguments: &Buffer, at: u64, count: u32) {
        self.count(count);
        both!(self, pass => pass.multi_draw_indexed_indirect(arguments, at, count),
            pass.pass.draw_indexed_indirect(arguments.1.0, at, count, 20));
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
            unimplemented!("vulkan-hybrid: a draw count from a buffer")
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
                unimplemented!("vulkan-hybrid: a draw count from a buffer")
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
    Native(NativeCompute<'encoder>),
}

struct NativeCompute<'encoder> {
    pass: record::ComputePass<'encoder>,
    uses: &'encoder mut Vec<ImageUse>,
    /// The step a mark inside the pass names (`graph_step!` on a pass).
    step: &'encoder mut Option<String>,
    serial: u64,
}

impl std::fmt::Debug for NativeCompute<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "NativeCompute({})", self.serial)
    }
}

impl<'encoder> ComputePass<'encoder> {
    /// A step marked inside the pass (`graph_step!` on a pass): a native pass is checked
    /// against it. Of several steps in one pass the last one stays.
    pub fn mark(&mut self, text: &str) {
        if let (ComputeKind::Native(native), Some(step)) = (&mut self.kind, declared::step_of(text))
        {
            *native.step = Some(step.to_owned());
        }
    }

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
                    let set = taken(group, pass.uses, pass.serial);
                    pass.pass.set_bind_group(index, set, offsets);
                }
            }
        }
    }

    pub fn set_pipeline(&mut self, pipeline: &super::super::ComputePipeline) {
        match &mut self.kind {
            ComputeKind::Wgpu(pass) => pass.set_pipeline(pipeline),
            ComputeKind::Native(pass) => pass.pass.set_pipeline(pipeline.1.native.made()),
        }
    }

    pub fn dispatch_workgroups(&mut self, x: u32, y: u32, z: u32) {
        self.count();
        match &mut self.kind {
            ComputeKind::Wgpu(pass) => pass.dispatch_workgroups(x, y, z),
            ComputeKind::Native(pass) => pass.pass.dispatch_workgroups(x, y, z),
        }
    }

    pub fn dispatch_workgroups_indirect(&mut self, arguments: &Buffer, at: u64) {
        self.count();
        match &mut self.kind {
            ComputeKind::Wgpu(pass) => pass.dispatch_workgroups_indirect(arguments, at),
            ComputeKind::Native(pass) => pass.pass.dispatch_workgroups_indirect(arguments.1 .0, at),
        }
    }
}
