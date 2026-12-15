//! Command buffers being recorded, and the layouts their images must be in.
//!
//! Layouts are followed as wgpu follows them, per recorder: the first layout each part of an
//! image is needed in, and the one it is left in. What comes between is a barrier written here;
//! the barrier from where the image was left by earlier submissions to the first need is
//! written when the recorder is submitted (`prelude`), since only then is the order known.
//!
//! A render pass does not know what it samples until its bind groups are set, and no barrier can
//! be written inside it. So a pass has a command buffer of its own, and its barriers go to the
//! end of the one before, which is closed only when the pass ends. Compute passes and copies
//! write their barriers where they are.
//!
//! This tracker is the stand-in for the render graph's declared steps: where a node declares
//! its steps, the barriers are known before the frame and nothing here needs to run.

use super::core::Core;
use ash::vk;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

/// "Not needed yet" in a tracker.
const NONE: vk::ImageLayout = vk::ImageLayout::from_raw(i32::MAX);

/// An image as the tracker knows it. `known` is the layout of each mip's layers (mip-major)
/// after everything submitted so far.
#[derive(Debug)]
pub struct ImageState {
    pub raw: vk::Image,
    pub aspect: vk::ImageAspectFlags,
    pub mips: u32,
    pub layers: u32,
    pub known: Mutex<Box<[vk::ImageLayout]>>,
    /// Which recorder asked last, and where it keeps this image: its number above, the place
    /// below. A recorder that finds another's number looks the image up.
    slot: AtomicU64,
}

/// To measure what the tracker costs, and only where the driver ignores layouts (MoltenVK):
/// a build with the `measure` feature and `BGPU_MEASURE_NO_TRACKER` set asks for no layout, one
/// with `BGPU_MEASURE_NO_BARRIERS` also records no barrier at all. Never a build to keep
/// (`gpu/measure.rs`).
const MEASURE: bool = cfg!(feature = "measure");
const MEASURE_NO_BARRIERS: bool = MEASURE && option_env!("BGPU_MEASURE_NO_BARRIERS").is_some();
const FULL_BARRIERS: bool = MEASURE && option_env!("BGPU_MEASURE_FULL_BARRIERS").is_some();
const MEASURE_NO_TRACKER: bool =
    MEASURE_NO_BARRIERS || MEASURE && option_env!("BGPU_MEASURE_NO_TRACKER").is_some();
// A real driver needs every one of them.
#[cfg(not(target_vendor = "apple"))]
const _: () = assert!(
    !MEASURE_NO_TRACKER,
    "BGPU_MEASURE_NO_TRACKER is for a Mac only"
);

impl ImageState {
    pub fn new(raw: vk::Image, aspect: vk::ImageAspectFlags, mips: u32, layers: u32) -> Arc<Self> {
        let known = vec![vk::ImageLayout::UNDEFINED; (mips * layers) as usize];
        Arc::new(Self {
            raw,
            aspect,
            mips,
            layers,
            known: Mutex::new(known.into()),
            slot: AtomicU64::new(0),
        })
    }

    fn barrier(
        &self,
        mips: Range<u32>,
        layers: Range<u32>,
        from: vk::ImageLayout,
        to: vk::ImageLayout,
    ) -> vk::ImageMemoryBarrier<'static> {
        let all = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
        vk::ImageMemoryBarrier::default()
            .src_access_mask(all)
            .dst_access_mask(all)
            .old_layout(from)
            .new_layout(to)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(self.raw)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(self.aspect)
                    .base_mip_level(mips.start)
                    .level_count(mips.end - mips.start)
                    .base_array_layer(layers.start)
                    .layer_count(layers.end - layers.start),
            )
    }
}

/// An image in one recorder. Most are used whole and in one layout, a texture a material
/// samples: for those `first` and `now` say it all, and nothing is allocated.
struct Tracked {
    image: Arc<ImageState>,
    /// The layout all of it was first needed in, and is in now. Not read once `parts` is set.
    first: vk::ImageLayout,
    now: vk::ImageLayout,
    /// The same per mip and layer, from the first time a part was needed by itself.
    parts: Option<Parts>,
}

struct Parts {
    first: Box<[vk::ImageLayout]>,
    now: Box<[vk::ImageLayout]>,
}

/// One number per recorder, for `ImageState::slot`. 0 is no recorder.
static RECORDERS: AtomicU32 = AtomicU32::new(1);

/// A command pool and the command buffers made from it, used again after a reset.
pub struct Pool {
    pub raw: vk::CommandPool,
    buffers: Vec<vk::CommandBuffer>,
    used: usize,
}

impl Pool {
    pub fn new(core: &Core) -> Self {
        let info = vk::CommandPoolCreateInfo::default().queue_family_index(core.family);
        let raw = unsafe { core.raw.create_command_pool(&info, None) };
        Self {
            raw: raw.expect("gpu: a command pool"),
            buffers: Vec::new(),
            used: 0,
        }
    }

    /// A command buffer, begun.
    fn begin(&mut self, device: &ash::Device) -> vk::CommandBuffer {
        if self.used == self.buffers.len() {
            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.raw)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let made = unsafe { device.allocate_command_buffers(&info) };
            self.buffers.push(made.expect("gpu: a command buffer")[0]);
        }
        let commands = self.buffers[self.used];
        self.used += 1;
        let info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe { device.begin_command_buffer(commands, &info) }.expect("gpu: commands begun");
        commands
    }

    /// When the GPU is done with everything recorded from it.
    pub fn reset(&mut self, device: &ash::Device) {
        let flags = vk::CommandPoolResetFlags::empty();
        unsafe { device.reset_command_pool(self.raw, flags) }.expect("gpu: a pool reset");
        self.used = 0;
    }

    pub fn destroy(self, device: &ash::Device) {
        unsafe { device.destroy_command_pool(self.raw, None) };
    }
}

pub struct Recorder {
    pub core: Arc<Core>,
    number: u32,
    pool: Pool,
    /// Ended, in the order they run.
    done: Vec<vk::CommandBuffer>,
    /// Open, and waiting for the barriers of the render pass that is being recorded after it.
    before: Option<vk::CommandBuffer>,
    /// Open: where commands go.
    open: Option<vk::CommandBuffer>,
    /// `open` has held a render pass.
    held_pass: bool,
    tracked: Vec<Tracked>,
    index: HashMap<vk::Image, usize>,
    pending: Vec<vk::ImageMemoryBarrier<'static>>,
    /// What copies have written into each buffer since the last barrier: sorted, disjoint.
    copied: HashMap<vk::Buffer, Vec<Range<u64>>>,
    /// Whether these commands have had a barrier yet: until then nothing orders them after
    /// the submissions before.
    synced: bool,
    /// Whether everything recorded since the last barrier is dispatches: what the next
    /// dispatch must wait for is then the compute stage alone (`flush_for_dispatch`).
    dispatches: bool,
    /// Why these commands may not be submitted (`Validation::Full`).
    pub invalid: crate::gpu::device_errors::Invalid,
    /// The buffers and textures they name, with `Validation::Full` (`life.rs`).
    pub uses: crate::gpu::life::Uses,
}

/// What a recorder leaves to be submitted.
pub struct Recorded {
    pub pool: Pool,
    done: Vec<vk::CommandBuffer>,
    tracked: Vec<Tracked>,
    /// Why they may not be submitted (`Validation::Full`).
    pub invalid: crate::gpu::device_errors::Invalid,
    /// What they name (`life.rs`): one destroyed since makes them refused.
    pub uses: crate::gpu::life::Uses,
}

impl Recorder {
    pub fn new(core: &Arc<Core>, pool: Pool) -> Self {
        Self {
            core: core.clone(),
            number: RECORDERS.fetch_add(1, Relaxed),
            pool,
            done: Vec::new(),
            before: None,
            open: None,
            held_pass: false,
            tracked: Vec::new(),
            index: HashMap::new(),
            pending: Vec::new(),
            copied: HashMap::new(),
            synced: false,
            dispatches: false,
            invalid: Default::default(),
            uses: Default::default(),
        }
    }

    /// A command names `life` (`DeviceErrors::uses`): whether it may be recorded.
    #[inline(always)]
    pub fn named(
        &mut self,
        errors: &crate::gpu::device_errors::DeviceErrors,
        life: &crate::gpu::life::Life,
        what: impl FnOnce() -> String,
    ) -> bool {
        errors.uses(&mut self.invalid, &mut self.uses, life, what)
    }

    /// Where commands go now.
    pub fn commands(&mut self) -> vk::CommandBuffer {
        match self.open {
            Some(commands) => commands,
            None => *self.open.insert(self.pool.begin(&self.core.raw)),
        }
    }

    /// Where the dispatches of a compute pass go: not after a render pass in one command buffer
    /// on the drivers that cannot have it (`Core::dispatch_apart`).
    pub fn commands_for_dispatches(&mut self) -> vk::CommandBuffer {
        if self.held_pass && self.core.dispatch_apart {
            debug_assert!(self.before.is_none());
            if let Some(open) = self.open.take() {
                unsafe { self.core.raw.end_command_buffer(open) }.expect("gpu: commands ended");
                self.done.push(open);
            }
            self.held_pass = false;
        }
        self.commands()
    }

    /// Where this recorder keeps `image`.
    #[inline(always)]
    fn place(&mut self, image: &Arc<ImageState>) -> usize {
        let slot = image.slot.load(Relaxed);
        if (slot >> 32) as u32 == self.number {
            return slot as u32 as usize;
        }
        self.find(image)
    }

    #[cold]
    fn find(&mut self, image: &Arc<ImageState>) -> usize {
        let at = *self.index.entry(image.raw).or_insert_with(|| {
            self.tracked.push(Tracked {
                image: image.clone(),
                first: NONE,
                now: NONE,
                parts: None,
            });
            self.tracked.len() - 1
        });
        image
            .slot
            .store((self.number as u64) << 32 | at as u64, Relaxed);
        at
    }

    /// All of `image` is needed in `layout`: the barrier for that waits in `pending` until
    /// `flush` or the end of the render pass.
    #[inline(always)]
    pub fn require_whole(&mut self, image: &Arc<ImageState>, layout: vk::ImageLayout) {
        if MEASURE_NO_TRACKER {
            return;
        }
        let at = self.place(image);
        let tracked = &mut self.tracked[at];
        if tracked.parts.is_none() {
            if tracked.now == layout {
                return;
            }
            if tracked.now == NONE {
                tracked.first = layout;
            } else {
                let (mips, layers) = (0..image.mips, 0..image.layers);
                self.pending
                    .push(image.barrier(mips, layers, tracked.now, layout));
            }
            tracked.now = layout;
            return;
        }
        self.require_parts(at, 0..image.mips, 0..image.layers, layout);
    }

    /// `image`'s `mips` and `layers` are needed in `layout`.
    pub fn require(
        &mut self,
        image: &Arc<ImageState>,
        mips: Range<u32>,
        layers: Range<u32>,
        layout: vk::ImageLayout,
    ) {
        if MEASURE_NO_TRACKER {
            return;
        }
        if mips == (0..image.mips) && layers == (0..image.layers) {
            return self.require_whole(image, layout);
        }
        let at = self.place(image);
        self.require_parts(at, mips, layers, layout);
    }

    fn require_parts(
        &mut self,
        at: usize,
        mips: Range<u32>,
        layers: Range<u32>,
        layout: vk::ImageLayout,
    ) {
        let tracked = &mut self.tracked[at];
        let image = &tracked.image;
        let (first, now) = (tracked.first, tracked.now);
        let count = (image.mips * image.layers) as usize;
        let parts = tracked.parts.get_or_insert_with(|| Parts {
            first: vec![first; count].into(),
            now: vec![now; count].into(),
        });
        for mip in mips {
            let row = (mip * image.layers) as usize;
            let mut layer = layers.start;
            while layer < layers.end {
                // a run of layers in one layout is one barrier
                let was = parts.now[row + layer as usize];
                let mut end = layer + 1;
                while end < layers.end && parts.now[row + end as usize] == was {
                    end += 1;
                }
                if was != layout {
                    for l in layer..end {
                        if was == NONE {
                            parts.first[row + l as usize] = layout;
                        }
                        parts.now[row + l as usize] = layout;
                    }
                    if was != NONE {
                        self.pending
                            .push(image.barrier(mip..mip + 1, layer..end, was, layout));
                    }
                }
                layer = end;
            }
        }
    }

    /// Writes the pending barriers, and one for all memory: what was written before is seen by
    /// what follows.
    fn barriers(&mut self, commands: vk::CommandBuffer) {
        if MEASURE_NO_BARRIERS {
            return;
        }
        let all = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
        let memory = [vk::MemoryBarrier::default()
            .src_access_mask(all)
            .dst_access_mask(all)];
        unsafe {
            self.core.raw.cmd_pipeline_barrier(
                commands,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &memory,
                &[],
                &self.pending,
            );
        }
        self.pending.clear();
        self.copied.clear();
        self.synced = true;
        self.dispatches = false;
    }

    /// Where a copy into `range` of `buffer` goes. Copies are not ordered among themselves
    /// without a barrier: one that overlaps a write since the last barrier gets one, from
    /// copies to copies only (a later queue write must win, as in wgpu). Copies to ranges
    /// apart need none and may run together.
    pub fn commands_for_copy_into(
        &mut self,
        buffer: vk::Buffer,
        range: Range<u64>,
    ) -> vk::CommandBuffer {
        let commands = self.commands();
        // The first copy of a submission may write what a draw or a dispatch of the submission
        // before still reads: submissions are not ordered among themselves without a barrier.
        if !self.synced {
            self.barriers(commands);
        }
        self.dispatches = false;
        let ranges = self.copied.entry(buffer).or_default();
        // Disjoint and sorted by start, so sorted by end too.
        let at = ranges.partition_point(|r| r.end <= range.start);
        if ranges.get(at).is_some_and(|r| r.start < range.end) {
            if !MEASURE_NO_BARRIERS {
                let write = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)];
                let transfer = vk::PipelineStageFlags::TRANSFER;
                let flags = vk::DependencyFlags::empty();
                unsafe {
                    self.core.raw.cmd_pipeline_barrier(
                        commands,
                        transfer,
                        transfer,
                        flags,
                        &write,
                        &[],
                        &[],
                    )
                };
            }
            self.copied.clear();
            self.copied.insert(buffer, vec![range]);
        } else {
            ranges.insert(at, range);
        }
        commands
    }

    /// Before a dispatch. After a barrier and nothing but dispatches, with no image to move
    /// to another layout, the dispatch waits for the compute stage's writes only: the barrier
    /// for all memory and all stages makes a driver wait for more (measured on RADV, 1 to
    /// 5 us of GPU time on a small pass). Everything recorded before those dispatches is
    /// behind the full barrier that came before them. `BGPU_MEASURE_FULL_BARRIERS` at build
    /// time keeps the full one, to compare.
    pub fn flush_for_dispatch(&mut self) {
        let commands = self.commands();
        if !self.dispatches || !self.pending.is_empty() || FULL_BARRIERS {
            self.barriers(commands);
        } else if !MEASURE_NO_BARRIERS {
            let reads = vk::AccessFlags::SHADER_READ
                | vk::AccessFlags::SHADER_WRITE
                | vk::AccessFlags::UNIFORM_READ
                | vk::AccessFlags::INDIRECT_COMMAND_READ;
            let memory = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(reads)];
            let compute = vk::PipelineStageFlags::COMPUTE_SHADER;
            unsafe {
                self.core.raw.cmd_pipeline_barrier(
                    commands,
                    compute,
                    compute | vk::PipelineStageFlags::DRAW_INDIRECT,
                    vk::DependencyFlags::empty(),
                    &memory,
                    &[],
                    &[],
                );
            }
        }
        self.dispatches = true;
    }

    /// Before a copy: its barriers, here.
    pub fn flush(&mut self) -> vk::CommandBuffer {
        let commands = self.commands();
        self.barriers(commands);
        commands
    }

    /// A render pass begins: it gets command buffer of its own, and the one before stays open
    /// for its barriers.
    pub fn begin_pass(&mut self) -> vk::CommandBuffer {
        debug_assert!(self.before.is_none() && self.pending.is_empty());
        self.before = Some(self.commands());
        self.held_pass = true;
        *self.open.insert(self.pool.begin(&self.core.raw))
    }

    /// The commands that run before the render pass being recorded: still open, for what must
    /// happen outside it, such as resetting its queries.
    pub fn before_pass(&self) -> vk::CommandBuffer {
        self.before.expect("gpu: a pass that began")
    }

    /// The render pass has ended and `require` was called for all it used.
    pub fn end_pass(&mut self) {
        let before = self.before.take().expect("gpu: a pass that began");
        self.barriers(before);
        unsafe { self.core.raw.end_command_buffer(before) }.expect("gpu: commands ended");
        self.done.push(before);
    }

    pub fn finish(mut self) -> Recorded {
        debug_assert!(self.before.is_none());
        if let Some(open) = self.open.take() {
            unsafe { self.core.raw.end_command_buffer(open) }.expect("gpu: commands ended");
            self.done.push(open);
        }
        Recorded {
            pool: self.pool,
            done: self.done,
            tracked: self.tracked,
            invalid: self.invalid,
            uses: self.uses,
        }
    }
}

impl Recorded {
    /// Its command buffers in order, after one that brings every image from where the
    /// submissions before left it to where this recording first needs it. To be called in the
    /// order of submission, under the device's lock.
    pub fn prelude(&mut self, core: &Core, out: &mut Vec<vk::CommandBuffer>) {
        let mut barriers = Vec::new();
        for tracked in &self.tracked {
            let image = &tracked.image;
            let mut known = super::core::lock(&image.known);
            let Some(parts) = &tracked.parts else {
                // Used whole: one barrier if what came before left it in one layout.
                let before = known[0];
                if known.iter().all(|layout| *layout == before) {
                    if before != tracked.first {
                        let (mips, layers) = (0..image.mips, 0..image.layers);
                        barriers.push(image.barrier(mips, layers, before, tracked.first));
                    }
                } else {
                    for (at, before) in known.iter().enumerate() {
                        if *before != tracked.first {
                            let (mip, layer) = (at as u32 / image.layers, at as u32 % image.layers);
                            let (mips, layers) = (mip..mip + 1, layer..layer + 1);
                            barriers.push(image.barrier(mips, layers, *before, tracked.first));
                        }
                    }
                }
                known.fill(tracked.now);
                continue;
            };
            for (at, (first, now)) in parts.first.iter().zip(&parts.now).enumerate() {
                if *first == NONE {
                    continue;
                }
                if known[at] != *first {
                    let (mip, layer) = (at as u32 / image.layers, at as u32 % image.layers);
                    let (mips, layers) = (mip..mip + 1, layer..layer + 1);
                    barriers.push(image.barrier(mips, layers, known[at], *first));
                }
                known[at] = *now;
            }
        }
        if !barriers.is_empty() {
            let commands = self.pool.begin(&core.raw);
            unsafe {
                core.raw.cmd_pipeline_barrier(
                    commands,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &barriers,
                );
                core.raw
                    .end_command_buffer(commands)
                    .expect("gpu: commands ended");
            }
            out.push(commands);
        }
        out.append(&mut self.done);
        self.tracked.clear();
    }
}
