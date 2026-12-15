//! Command lists being recorded, and the layouts their textures must be in.
//!
//! The same tracker as the Vulkan backend's (`vulkan/native/recorder.rs`), on Direct3D 12's
//! enhanced barriers: per recorder, the first layout each part of a texture is needed in and
//! the one it is left in; between them a barrier written here; from where earlier submissions
//! left it to the first need, a barrier written when the recorder is submitted (`prelude`).
//! Buffers have no layout with enhanced barriers: a barrier for all memory covers them.
//!
//! A render pass does not know what it samples until its bind groups are set, and its barriers
//! must come before it. So a pass is recorded on a tape (`tape.rs`); when it ends, its
//! barriers are written into the open list and then the pass. Commands a pass puts before
//! itself (the fix-up of indirect draws) go straight into the open list.
//!
//! Every barrier waits for all that came before (`D3D12_BARRIER_SYNC_ALL`). A barrier for all
//! memory is written only where a command needs one: where it writes what a command since
//! the last such barrier used, or uses what one wrote (`hazard`). What a command uses comes
//! from its bind groups (made once with the group), its vertex, index and indirect buffers,
//! and a copy's two ends; a command that does not say is given one before it and one after.
//! A recorder's first command always has one: what ran before it is not known here.
//! Textures sampled are not counted: what wrote them left them in another layout, and their
//! own barrier (above) waits for it.

use super::buffer::{Heap, RawBuffer};
use super::core::{lock, must, Com, Core};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

/// A resource that a command uses, by the address of its object, and whether it writes it.
pub type Use = (usize, bool);

/// Hashes an address: they are unique, and only their low bits are alike.
#[derive(Default)]
pub struct Address(u64);

impl std::hash::Hasher for Address {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 = (self.0 << 8 | *byte as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
    }
    fn write_usize(&mut self, n: usize) {
        self.0 = (n as u64 >> 4).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

type Uses = HashMap<usize, bool, std::hash::BuildHasherDefault<Address>>;

/// A layout, as Direct3D 12 numbers them.
pub type Layout = D3D12_BARRIER_LAYOUT;

/// "Not needed yet" in a tracker.
const NONE: Layout = D3D12_BARRIER_LAYOUT(i32::MAX);
pub const UNDEFINED: Layout = D3D12_BARRIER_LAYOUT_UNDEFINED;
pub const COMMON: Layout = D3D12_BARRIER_LAYOUT_COMMON;
pub const SHADER_RESOURCE: Layout = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
pub const STORAGE: Layout = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
pub const COLOR: Layout = D3D12_BARRIER_LAYOUT_RENDER_TARGET;
pub const DEPTH: Layout = D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE;
/// A depth target tested against and not written (`DepthTarget::read_only`).
pub const DEPTH_READ: Layout = D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ;
/// A depth target only read, and sampled in the same pass: the one layout that admits both, as
/// shaders may not read in DEPTH_STENCIL_READ. Only there (`RenderPass::set_bind_group`).
pub const GENERIC_READ: Layout = D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ;
pub const COPY_FROM: Layout = D3D12_BARRIER_LAYOUT_COPY_SOURCE;
pub const COPY_TO: Layout = D3D12_BARRIER_LAYOUT_COPY_DEST;
pub const RESOLVE_FROM: Layout = D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE;
pub const RESOLVE_TO: Layout = D3D12_BARRIER_LAYOUT_RESOLVE_DEST;

/// What may touch a texture in a layout.
fn access(layout: Layout) -> D3D12_BARRIER_ACCESS {
    match layout {
        UNDEFINED => D3D12_BARRIER_ACCESS_NO_ACCESS,
        SHADER_RESOURCE => D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        STORAGE => D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        COLOR => D3D12_BARRIER_ACCESS_RENDER_TARGET,
        DEPTH => D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
        DEPTH_READ => D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ,
        GENERIC_READ => D3D12_BARRIER_ACCESS(
            D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0 | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0,
        ),
        COPY_FROM => D3D12_BARRIER_ACCESS_COPY_SOURCE,
        COPY_TO => D3D12_BARRIER_ACCESS_COPY_DEST,
        RESOLVE_FROM => D3D12_BARRIER_ACCESS_RESOLVE_SOURCE,
        RESOLVE_TO => D3D12_BARRIER_ACCESS_RESOLVE_DEST,
        // COMMON, and PRESENT which is the same.
        _ => D3D12_BARRIER_ACCESS_COMMON,
    }
}

/// Every access a barrier of all memory may name. Not those of render and depth targets: the
/// runtime refuses them beside the others (`Close` fails, E_INVALIDARG), and what a target is
/// written by is made visible by the texture barrier that moves it to another layout.
const ALL_ACCESS: D3D12_BARRIER_ACCESS = D3D12_BARRIER_ACCESS(
    D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0
        | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0
        | D3D12_BARRIER_ACCESS_INDEX_BUFFER.0
        | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
        | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
        | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0
        | D3D12_BARRIER_ACCESS_COPY_DEST.0
        | D3D12_BARRIER_ACCESS_COPY_SOURCE.0,
);

/// A texture as the tracker knows it. `known` is the layout of each mip's layers (mip-major)
/// after everything submitted so far.
#[derive(Debug)]
pub struct ImageState {
    pub raw: Com<ID3D12Resource>,
    /// Depth and stencil are two planes, moved together.
    pub planes: u32,
    pub mips: u32,
    pub layers: u32,
    pub known: Mutex<Box<[Layout]>>,
    /// Which recorder asked last, and where it keeps this texture: its number above, the place
    /// below.
    slot: AtomicU64,
}

impl ImageState {
    pub fn new(
        raw: ID3D12Resource,
        planes: u32,
        mips: u32,
        layers: u32,
        known: Layout,
    ) -> Arc<Self> {
        Arc::new(Self {
            raw: Com(raw),
            planes,
            mips,
            layers,
            known: Mutex::new(vec![known; (mips * layers) as usize].into()),
            slot: AtomicU64::new(0),
        })
    }

    fn barrier(&self, mips: Range<u32>, layers: Range<u32>, from: Layout, to: Layout) -> Barrier {
        let undefined = from == UNDEFINED;
        Barrier(D3D12_TEXTURE_BARRIER {
            SyncBefore: match undefined {
                true => D3D12_BARRIER_SYNC_NONE,
                false => D3D12_BARRIER_SYNC_ALL,
            },
            SyncAfter: D3D12_BARRIER_SYNC_ALL,
            AccessBefore: access(from),
            AccessAfter: access(to),
            LayoutBefore: from,
            LayoutAfter: to,
            // Not counted: the texture outlives its commands (`core.rs`).
            pResource: unsafe { std::mem::transmute_copy(&self.raw.0) },
            Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                IndexOrFirstMipLevel: mips.start,
                NumMipLevels: mips.end - mips.start,
                FirstArraySlice: layers.start,
                NumArraySlices: layers.end - layers.start,
                FirstPlane: 0,
                NumPlanes: self.planes,
            },
            Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
        })
    }
}

/// A barrier that names its texture without counting it.
#[repr(transparent)]
pub struct Barrier(D3D12_TEXTURE_BARRIER);
// SAFETY: a pointer to a free-threaded object, not counted.
unsafe impl Send for Barrier {}

/// Adds `barrier` to those `pending`, which are written in one call. One call must not change the
/// same subresources twice: in a pass, whose barriers wait for its end, a depth target needed in
/// DEPTH_READ and then sampled (GENERIC_READ) would be. So a barrier that goes on from where a
/// pending one on the same subresources leaves them changes that one instead: X to DEPTH_READ
/// then DEPTH_READ to GENERIC_READ is X to GENERIC_READ; one that comes back to X is dropped.
/// A pending barrier on other but overlapping subresources is not looked for: the tracker splits
/// by part only where the parts differ, and a pass needs one subresource in one layout but for
/// that depth target, which it requires whole or by the same view both times.
fn fold(pending: &mut Vec<Barrier>, barrier: Barrier) {
    let new = &barrier.0;
    let resource =
        |b: &D3D12_TEXTURE_BARRIER| unsafe { std::mem::transmute_copy::<_, usize>(&b.pResource) };
    let range = |b: &D3D12_TEXTURE_BARRIER| {
        let r = &b.Subresources;
        let planes = (r.FirstPlane, r.NumPlanes);
        let mips = (r.IndexOrFirstMipLevel, r.NumMipLevels);
        (mips, r.FirstArraySlice, r.NumArraySlices, planes)
    };
    let same = |old: &Barrier| {
        resource(&old.0) == resource(new)
            && range(&old.0) == range(new)
            && old.0.LayoutAfter == new.LayoutBefore
    };
    let Some(at) = pending.iter().rposition(same) else {
        return pending.push(barrier);
    };
    let old = &mut pending[at].0;
    if old.LayoutBefore == new.LayoutAfter {
        pending.remove(at);
    } else {
        old.LayoutAfter = new.LayoutAfter;
        old.AccessAfter = new.AccessAfter;
    }
}

/// Writes texture barriers and, if `memory`, one for all memory before them.
pub fn write_barriers(list: &ID3D12GraphicsCommandList7, memory: bool, textures: &[Barrier]) {
    if checking() {
        check(list, textures);
    }
    let global = [D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_ALL,
        SyncAfter: D3D12_BARRIER_SYNC_ALL,
        AccessBefore: ALL_ACCESS,
        AccessAfter: ALL_ACCESS,
    }];
    let mut groups = Vec::with_capacity(2);
    if memory {
        groups.push(D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pGlobalBarriers: global.as_ptr(),
            },
        });
    }
    if !textures.is_empty() {
        groups.push(D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: textures.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                // `Barrier` is the texture barrier and nothing else.
                pTextureBarriers: textures.as_ptr().cast(),
            },
        });
    }
    if !groups.is_empty() {
        unsafe { list.Barrier(&groups) };
    }
}

/// One barrier of the given kind for all memory.
fn global(
    list: &ID3D12GraphicsCommandList7,
    sync: (D3D12_BARRIER_SYNC, D3D12_BARRIER_SYNC),
    access: (D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS),
) {
    let global = [D3D12_GLOBAL_BARRIER {
        SyncBefore: sync.0,
        SyncAfter: sync.1,
        AccessBefore: access.0,
        AccessAfter: access.1,
    }];
    let group = [D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_GLOBAL,
        NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 {
            pGlobalBarriers: global.as_ptr(),
        },
    }];
    unsafe { list.Barrier(&group) };
}

/// A texture in one recorder. Most are used whole and in one layout: for those `first` and
/// `now` say it all, and nothing is allocated.
struct Tracked {
    image: Arc<ImageState>,
    first: Layout,
    now: Layout,
    parts: Option<Parts>,
}

struct Parts {
    first: Box<[Layout]>,
    now: Box<[Layout]>,
}

static RECORDERS: AtomicU32 = AtomicU32::new(1);

pub type List = Com<ID3D12GraphicsCommandList7>;

/// Two command allocators and the lists recorded with them, used again once the GPU is done.
pub struct Pool {
    allocators: [Com<ID3D12CommandAllocator>; 2],
    /// The allocator the next list takes.
    next: usize,
    lists: Vec<List>,
    used: usize,
    /// Where indirect draws' records are written (`indirect.rs`), from `written` on. Used
    /// again with the pool; one too small waits in `retired` until then.
    scratch: Option<RawBuffer>,
    written: u64,
    retired: Vec<RawBuffer>,
}

impl Pool {
    pub fn new(core: &Core) -> Self {
        let allocator = || {
            let made = unsafe {
                core.raw
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            };
            Com(must(made, "a command allocator"))
        };
        Self {
            allocators: [allocator(), allocator()],
            next: 0,
            lists: Vec::new(),
            used: 0,
            scratch: None,
            written: 0,
            retired: Vec::new(),
        }
    }

    /// A list, open, with the device's heaps set.
    fn begin(&mut self, core: &Core) -> List {
        let allocator = &self.allocators[self.next];
        self.next = 1 - self.next;
        if self.used == self.lists.len() {
            let made: ID3D12GraphicsCommandList7 = must(
                unsafe {
                    core.raw.CreateCommandList1(
                        0,
                        D3D12_COMMAND_LIST_TYPE_DIRECT,
                        D3D12_COMMAND_LIST_FLAG_NONE,
                    )
                },
                "a command list",
            );
            self.lists.push(Com(made));
        }
        let list = self.lists[self.used].clone();
        self.used += 1;
        must(
            unsafe { list.Reset(&allocator.0, None) },
            "a command list reset",
        );
        let heaps = [
            Some(core.gpu_heap.raw.0.clone()),
            Some(core.samplers.raw.0.clone()),
        ];
        unsafe { list.SetDescriptorHeaps(&heaps) };
        list
    }

    /// When the GPU is done with everything recorded from it.
    pub fn reset(&mut self) {
        for allocator in &self.allocators {
            must(unsafe { allocator.Reset() }, "a command allocator reset");
        }
        self.used = 0;
        self.written = 0;
        self.retired.clear();
    }
}

fn close(list: &List) {
    must(unsafe { list.Close() }, "a command list closed");
}

pub struct Recorder {
    pub core: Arc<Core>,
    number: u32,
    pool: Pool,
    /// Closed, in the order they run.
    done: Vec<List>,
    /// A render pass is being recorded on `tape`.
    in_pass: bool,
    /// The commands of the render pass being recorded.
    pub tape: super::tape::Tape,
    /// Open: where commands go.
    open: Option<List>,
    tracked: Vec<Tracked>,
    index: HashMap<usize, usize>,
    pending: Vec<Barrier>,
    /// What copies have written into each buffer since the last barrier: sorted, disjoint.
    copied: HashMap<usize, Vec<Range<u64>>>,
    /// Whether these commands have had a barrier yet.
    synced: bool,
    /// What the commands since the last barrier for all memory used, and whether they wrote
    /// it.
    since: Uses,
    /// A command since that barrier did not say what it used.
    unknown: bool,
    /// What the render pass being recorded uses.
    pass: Vec<Use>,
    /// Why these commands may not be submitted (`Validation::Full`).
    pub invalid: crate::gpu::device_errors::Invalid,
    /// The buffers and textures they name (`Validation::Full`, `life.rs`).
    pub lives: crate::gpu::life::Uses,
}

/// What a recorder leaves to be submitted.
pub struct Recorded {
    pub pool: Pool,
    done: Vec<List>,
    tracked: Vec<Tracked>,
    /// Why they may not be submitted (`Validation::Full`).
    pub invalid: crate::gpu::device_errors::Invalid,
    /// What they name: one destroyed by the submit makes them refused.
    pub lives: crate::gpu::life::Uses,
}

impl Recorder {
    pub fn new(core: &Arc<Core>, pool: Pool) -> Self {
        Self {
            core: core.clone(),
            number: RECORDERS.fetch_add(1, Relaxed),
            pool,
            done: Vec::new(),
            in_pass: false,
            tape: Default::default(),
            open: None,
            tracked: Vec::new(),
            index: HashMap::new(),
            pending: Vec::new(),
            copied: HashMap::new(),
            synced: false,
            since: Uses::default(),
            unknown: false,
            pass: Vec::new(),
            invalid: Default::default(),
            lives: Default::default(),
        }
    }

    /// Where commands go now.
    pub fn commands(&mut self) -> &List {
        if self.open.is_none() {
            self.open = Some(self.pool.begin(&self.core));
        }
        self.open.as_ref().expect("made above")
    }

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
        let key = image.raw.as_raw() as usize;
        let at = *self.index.entry(key).or_insert_with(|| {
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

    /// All of `image` is needed in `layout`.
    #[inline(always)]
    pub fn require_whole(&mut self, image: &Arc<ImageState>, layout: Layout) {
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
                let barrier = image.barrier(mips, layers, tracked.now, layout);
                fold(&mut self.pending, barrier);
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
        layout: Layout,
    ) {
        if mips == (0..image.mips) && layers == (0..image.layers) {
            return self.require_whole(image, layout);
        }
        let at = self.place(image);
        self.require_parts(at, mips, layers, layout);
    }

    fn require_parts(&mut self, at: usize, mips: Range<u32>, layers: Range<u32>, layout: Layout) {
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
                        let barrier = image.barrier(mip..mip + 1, layer..end, was, layout);
                        fold(&mut self.pending, barrier);
                    }
                }
                layer = end;
            }
        }
    }

    /// Writes the pending barriers, and one for all memory.
    fn barriers(&mut self, list: &List) {
        self.barriers_if(list, true);
    }

    /// Writes the pending barriers, and one for all memory if `memory`.
    fn barriers_if(&mut self, list: &List, memory: bool) {
        write_barriers(list, memory, &self.pending);
        self.pending.clear();
        if memory {
            self.copied.clear();
            self.since.clear();
            self.unknown = false;
            self.synced = true;
        }
    }

    /// Whether a command that uses `uses` needs a barrier for all memory first.
    fn hazard(&self, uses: &[Use]) -> bool {
        !self.synced
            || self.unknown
            || uses
                .iter()
                .any(|(id, writes)| self.since.get(id).is_some_and(|wrote| *wrote || *writes))
    }

    fn note(&mut self, uses: &[Use]) {
        for (id, writes) in uses {
            *self.since.entry(*id).or_insert(false) |= *writes;
        }
    }

    /// Before a command that uses `uses`: its barriers, here.
    pub fn flush_for(&mut self, uses: &[Use]) -> List {
        let list = self.commands().clone();
        let memory = self.hazard(uses);
        self.barriers_if(&list, memory);
        self.note(uses);
        list
    }

    /// The render pass being recorded uses these too.
    #[inline(always)]
    pub fn pass_uses(&mut self, uses: &[Use]) {
        self.pass.extend_from_slice(uses);
    }

    /// Something was written that is not counted: the next command has a barrier for all
    /// memory.
    pub fn unknown(&mut self) {
        self.unknown = true;
    }

    /// Where a copy into `range` of `buffer` goes. One that overlaps a copy since the last
    /// barrier gets one, from copies to copies (a later queue write must win, as in wgpu).
    pub fn commands_for_copy_into(&mut self, buffer: &ID3D12Resource, range: Range<u64>) -> List {
        let list = self.commands().clone();
        // After a command that did not say what it used (a fill of the same buffer, say),
        // copies wait as all commands do.
        if !self.synced || self.unknown {
            self.barriers(&list);
        }
        self.note(&[(buffer.as_raw() as usize, true)]);
        let ranges = self.copied.entry(buffer.as_raw() as usize).or_default();
        let at = ranges.partition_point(|r| r.end <= range.start);
        if ranges.get(at).is_some_and(|r| r.start < range.end) {
            let copy = D3D12_BARRIER_SYNC_COPY;
            let write = D3D12_BARRIER_ACCESS_COPY_DEST;
            global(&list, (copy, copy), (write, write));
            self.copied.clear();
            self.copied.insert(buffer.as_raw() as usize, vec![range]);
        } else {
            ranges.insert(at, range);
        }
        list
    }

    /// Before a command that does not say what it uses: its barriers, here, and the next
    /// command has a barrier for all memory too.
    pub fn flush(&mut self) -> List {
        let list = self.commands().clone();
        self.barriers(&list);
        self.unknown = true;
        list
    }

    /// A render pass begins: its commands go on `tape` until it ends.
    pub fn begin_pass(&mut self) {
        debug_assert!(!self.in_pass && self.tape.is_empty());
        self.in_pass = true;
    }

    /// Where the render pass being recorded puts commands that run before it: the open list,
    /// before the pass's barriers.
    pub fn before(&mut self) -> List {
        debug_assert!(self.in_pass);
        self.commands().clone()
    }

    /// `bytes` of memory the GPU may write, until the pool is used again: its resource,
    /// the offset there and its address.
    pub fn scratch(&mut self, bytes: u64) -> (Com<ID3D12Resource>, u64, u64) {
        let pool = &mut self.pool;
        let fits = |scratch: &RawBuffer| pool.written + bytes <= scratch.size;
        if !pool.scratch.as_ref().is_some_and(fits) {
            let size = pool.scratch.as_ref().map_or(0, |s| s.size * 2);
            let size = size.max(bytes).max(64 << 10);
            let made = RawBuffer::new(&self.core, size, Heap::Device, true);
            pool.retired.extend(pool.scratch.replace(made));
            pool.written = 0;
        }
        let scratch = pool.scratch.as_ref().expect("made above");
        let at = pool.written;
        pool.written = (at + bytes).next_multiple_of(256);
        (scratch.raw.clone(), at, scratch.address + at)
    }

    /// The render pass has ended and `require` was called for all it used.
    pub fn end_pass(&mut self) {
        debug_assert!(self.in_pass);
        self.in_pass = false;
        let list = self.commands().clone();
        let uses = std::mem::take(&mut self.pass);
        let memory = self.hazard(&uses);
        self.barriers_if(&list, memory);
        self.note(&uses);
        self.pass = uses;
        self.pass.clear();
        self.tape.play(&list);
    }

    pub fn finish(mut self) -> Recorded {
        debug_assert!(!self.in_pass);
        if let Some(open) = self.open.take() {
            close(&open);
            self.done.push(open);
        }
        Recorded {
            pool: self.pool,
            done: self.done,
            tracked: self.tracked,
            invalid: self.invalid,
            lives: self.lives,
        }
    }
}

impl Recorded {
    /// Its lists in order, after one that brings every texture from where the submissions
    /// before left it to where this recording first needs it. In the order of submission,
    /// under the device's lock.
    pub fn prelude(&mut self, core: &Core, out: &mut Vec<Option<ID3D12CommandList>>) {
        let mut barriers = Vec::new();
        for tracked in &self.tracked {
            let image = &tracked.image;
            let mut known = lock(&image.known);
            let Some(parts) = &tracked.parts else {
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
            let list = self.pool.begin(core);
            write_barriers(&list, false, &barriers);
            close(&list);
            out.push(Some(list.0.cast().expect("a command list")));
        }
        out.extend(
            self.done
                .drain(..)
                .map(|list| Some(list.0.cast().expect("a command list"))),
        );
        self.tracked.clear();
    }
}

/// `BLOOM_D3D12_CHECK_BARRIERS=1`: each texture barrier is also recorded alone on a list of
/// its own, and one the runtime refuses is printed. Where the debug layer cannot be had.
fn checking() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let legacy = || std::env::var("BLOOM_D3D12_CHECK_BARRIERS").as_deref() == Ok("1");
    // `Diagnostics::barrier_checks`, process-wide; unsaid, the variable.
    crate::gpu::vocab::BARRIER_CHECKS
        .get()
        .unwrap_or_else(|| *ON.get_or_init(legacy))
}

fn check(list: &ID3D12GraphicsCommandList7, textures: &[Barrier]) {
    let mut device: Option<ID3D12Device10> = None;
    if unsafe { list.GetDevice(&mut device) }.is_err() {
        return;
    }
    let Some(device) = device else { return };
    for barrier in textures {
        let allocator: ID3D12CommandAllocator =
            unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
        let alone: ID3D12GraphicsCommandList7 = unsafe {
            device.CreateCommandList1(
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                D3D12_COMMAND_LIST_FLAG_NONE,
            )
        }
        .unwrap();
        unsafe { alone.Reset(&allocator, None) }.unwrap();
        let group = [D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pTextureBarriers: &barrier.0,
            },
        }];
        unsafe { alone.Barrier(&group) };
        if let Err(error) = unsafe { alone.Close() } {
            let b = &barrier.0;
            let raw: &ID3D12Resource = unsafe { std::mem::transmute(&b.pResource) };
            let desc = unsafe { raw.GetDesc() };
            eprintln!(
                "gpu: a barrier refused ({error}): layout {} -> {}, access {:#x} -> {:#x}, \
                 sync {:#x} -> {:#x}, mips {}+{}, layers {}+{}, planes {}+{}; texture {:?} \
                 {}x{}x{} mips {} flags {:#x}",
                b.LayoutBefore.0,
                b.LayoutAfter.0,
                b.AccessBefore.0,
                b.AccessAfter.0,
                b.SyncBefore.0,
                b.SyncAfter.0,
                b.Subresources.IndexOrFirstMipLevel,
                b.Subresources.NumMipLevels,
                b.Subresources.FirstArraySlice,
                b.Subresources.NumArraySlices,
                b.Subresources.FirstPlane,
                b.Subresources.NumPlanes,
                desc.Format,
                desc.Width,
                desc.Height,
                desc.DepthOrArraySize,
                desc.MipLevels,
                desc.Flags.0,
            );
        }
    }
}

#[cfg(test)]
mod fold_tests {
    use super::*;

    fn barrier(mip: u32, from: Layout, to: Layout) -> Barrier {
        Barrier(D3D12_TEXTURE_BARRIER {
            AccessBefore: access(from),
            AccessAfter: access(to),
            LayoutBefore: from,
            LayoutAfter: to,
            Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                IndexOrFirstMipLevel: mip,
                NumMipLevels: 1,
                FirstArraySlice: 0,
                NumArraySlices: 1,
                FirstPlane: 0,
                NumPlanes: 1,
            },
            ..Default::default()
        })
    }

    fn layouts(pending: &[Barrier]) -> Vec<(u32, Layout, Layout)> {
        let at = |b: &Barrier| b.0.Subresources.IndexOrFirstMipLevel;
        pending
            .iter()
            .map(|b| (at(b), b.0.LayoutBefore, b.0.LayoutAfter))
            .collect()
    }

    /// A read-only depth target that arrives in SHADER_RESOURCE and is sampled in the pass: one
    /// barrier, SHADER_RESOURCE to GENERIC_READ, with GENERIC_READ's access.
    #[test]
    fn a_second_change_of_the_same_subresources_is_folded_into_the_first() {
        let shader = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
        let mut pending = Vec::new();
        fold(&mut pending, barrier(0, shader, DEPTH_READ));
        fold(&mut pending, barrier(0, DEPTH_READ, GENERIC_READ));
        assert_eq!(layouts(&pending), [(0, shader, GENERIC_READ)]);
        assert_eq!(pending[0].0.AccessBefore, access(shader));
        assert_eq!(pending[0].0.AccessAfter, access(GENERIC_READ));
    }

    /// Other subresources are not folded, and a change back to where it began is no change.
    #[test]
    fn other_subresources_stay_and_a_way_back_is_dropped() {
        let shader = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
        let mut pending = Vec::new();
        fold(&mut pending, barrier(0, shader, DEPTH_READ));
        fold(&mut pending, barrier(1, DEPTH_READ, GENERIC_READ));
        assert_eq!(
            layouts(&pending),
            [(0, shader, DEPTH_READ), (1, DEPTH_READ, GENERIC_READ)]
        );
        fold(&mut pending, barrier(0, DEPTH_READ, shader));
        assert_eq!(layouts(&pending), [(1, DEPTH_READ, GENERIC_READ)]);
    }
}
