//! Descriptor heaps.
//!
//! - `CpuHeap`: views as the CPU makes them (render targets, depth targets, and the views a
//!   bind group copies), in blocks of `BLOCK`, one slot each, given back when the view goes.
//! - `GpuHeap`: the one shader-visible heap of views. A bind group is a range of it, filled
//!   when the group is made and freed when it goes: nothing is written into it per frame.
//! - `SamplerHeap`: the one shader-visible heap of samplers, 2048 of them, as wgpu's Direct3D
//!   12 backend has it. Shaders index it through a buffer of indices per bind group
//!   (`cook.rs`).

use super::core::{lock, must, Com};
use std::sync::Mutex;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12DescriptorHeap, ID3D12Device10, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC,
    D3D12_DESCRIPTOR_HEAP_FLAG_NONE, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    D3D12_DESCRIPTOR_HEAP_TYPE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, D3D12_GPU_DESCRIPTOR_HANDLE,
};

const BLOCK: u32 = 1024;
/// Descriptors in the shader-visible heap of views. Every device of resource binding tier 2
/// and above has at least a million.
pub const GPU_HEAP: u32 = 1 << 19;
pub const SAMPLERS: u32 = crate::gpu::d3d12::cook::SAMPLER_HEAP;

fn heap(
    device: &ID3D12Device10,
    kind: D3D12_DESCRIPTOR_HEAP_TYPE,
    count: u32,
    visible: bool,
) -> ID3D12DescriptorHeap {
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        Type: kind,
        NumDescriptors: count,
        Flags: match visible {
            true => D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            false => D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        },
        NodeMask: 0,
    };
    must(
        unsafe { device.CreateDescriptorHeap(&desc) },
        "a descriptor heap",
    )
}

/// One descriptor of a `CpuHeap`.
#[derive(Clone, Copy, Debug)]
pub struct Slot {
    pub handle: D3D12_CPU_DESCRIPTOR_HANDLE,
    block: u32,
    index: u32,
}

struct Blocks {
    heaps: Vec<(Com<ID3D12DescriptorHeap>, Vec<u32>)>,
}

pub struct CpuHeap {
    device: Com<ID3D12Device10>,
    kind: D3D12_DESCRIPTOR_HEAP_TYPE,
    step: usize,
    blocks: Mutex<Blocks>,
}

impl CpuHeap {
    pub fn new(device: &ID3D12Device10, kind: D3D12_DESCRIPTOR_HEAP_TYPE) -> Self {
        Self {
            step: unsafe { device.GetDescriptorHandleIncrementSize(kind) } as usize,
            device: Com(device.clone()),
            kind,
            blocks: Mutex::new(Blocks { heaps: Vec::new() }),
        }
    }

    pub fn take(&self) -> Slot {
        let mut blocks = lock(&self.blocks);
        let found = blocks.heaps.iter().position(|(_, free)| !free.is_empty());
        let block = found.unwrap_or_else(|| {
            let made = heap(&self.device, self.kind, BLOCK, false);
            blocks.heaps.push((Com(made), (0..BLOCK).rev().collect()));
            blocks.heaps.len() - 1
        });
        let (heap, free) = &mut blocks.heaps[block];
        let index = free.pop().expect("a free slot");
        let start = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
        Slot {
            handle: D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + index as usize * self.step,
            },
            block: block as u32,
            index,
        }
    }

    pub fn give_back(&self, slot: Slot) {
        lock(&self.blocks).heaps[slot.block as usize]
            .1
            .push(slot.index);
    }
}

/// A range of the shader-visible heap of views.
#[derive(Clone, Copy, Debug)]
pub struct Range {
    pub start: u32,
    pub count: u32,
}

pub struct GpuHeap {
    pub raw: Com<ID3D12DescriptorHeap>,
    step: usize,
    cpu_start: usize,
    gpu_start: u64,
    /// Free ranges (start, count), by start, never touching one another.
    free: Mutex<Vec<(u32, u32)>>,
}

impl GpuHeap {
    pub fn new(device: &ID3D12Device10) -> Self {
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let raw = heap(device, kind, GPU_HEAP, true);
        Self {
            step: unsafe { device.GetDescriptorHandleIncrementSize(kind) } as usize,
            cpu_start: unsafe { raw.GetCPUDescriptorHandleForHeapStart() }.ptr,
            gpu_start: unsafe { raw.GetGPUDescriptorHandleForHeapStart() }.ptr,
            raw: Com(raw),
            free: Mutex::new(vec![(0, GPU_HEAP)]),
        }
    }

    /// `count` descriptors next to each other (first fit).
    pub fn take(&self, count: u32) -> Range {
        if count == 0 {
            return Range { start: 0, count: 0 };
        }
        let mut free = lock(&self.free);
        let at = free
            .iter()
            .position(|(_, size)| *size >= count)
            .expect("gpu: the heap of views is full");
        let (start, size) = free[at];
        if size == count {
            free.remove(at);
        } else {
            free[at] = (start + count, size - count);
        }
        Range { start, count }
    }

    pub fn give_back(&self, range: Range) {
        if range.count == 0 {
            return;
        }
        let mut free = lock(&self.free);
        let at = free.partition_point(|(start, _)| *start < range.start);
        free.insert(at, (range.start, range.count));
        if at + 1 < free.len() && free[at].0 + free[at].1 == free[at + 1].0 {
            free[at].1 += free[at + 1].1;
            free.remove(at + 1);
        }
        if at > 0 && free[at - 1].0 + free[at - 1].1 == free[at].0 {
            free[at - 1].1 += free[at].1;
            free.remove(at);
        }
    }

    pub fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu_start + index as usize * self.step,
        }
    }

    pub fn gpu(&self, index: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.gpu_start + index as u64 * self.step as u64,
        }
    }
}

pub struct SamplerHeap {
    pub raw: Com<ID3D12DescriptorHeap>,
    step: usize,
    cpu_start: usize,
    pub gpu_start: D3D12_GPU_DESCRIPTOR_HANDLE,
    free: Mutex<Vec<u32>>,
}

impl SamplerHeap {
    pub fn new(device: &ID3D12Device10) -> Self {
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
        let raw = heap(device, kind, SAMPLERS, true);
        Self {
            step: unsafe { device.GetDescriptorHandleIncrementSize(kind) } as usize,
            cpu_start: unsafe { raw.GetCPUDescriptorHandleForHeapStart() }.ptr,
            gpu_start: unsafe { raw.GetGPUDescriptorHandleForHeapStart() },
            raw: Com(raw),
            free: Mutex::new((0..SAMPLERS).rev().collect()),
        }
    }

    /// A slot and where to write the sampler into it.
    pub fn take(&self) -> (u32, D3D12_CPU_DESCRIPTOR_HANDLE) {
        let index = lock(&self.free)
            .pop()
            .expect("gpu: more than 2048 different samplers");
        let handle = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu_start + index as usize * self.step,
        };
        (index, handle)
    }

    pub fn give_back(&self, index: u32) {
        lock(&self.free).push(index);
    }
}

/// The buffers of sampler indices bind groups have (`cook.rs`): memory the CPU writes once and
/// shaders read, in pieces of `PIECE` bytes from blocks of `INDEX_BLOCK`. A group with more
/// samplers than a piece holds gets a block of its own.
pub struct IndexHeap {
    blocks: Mutex<Vec<IndexBlock>>,
}

struct IndexBlock {
    raw: Com<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    mapped: usize,
    size: u64,
    /// Free pieces; a block of one group's has one while no group has it.
    free: Vec<u32>,
    alone: bool,
}

const PIECE: u64 = 256;
const INDEX_BLOCK: u64 = 64 << 10;

/// Where a group's indices are.
#[derive(Clone, Copy, Debug)]
pub struct Indices {
    block: usize,
    piece: u32,
    /// The buffer, and the first index in it, for the view of it.
    pub resource: *mut core::ffi::c_void,
    pub first: u64,
}

// SAFETY: names a block of the heap, which lives as long as the device.
unsafe impl Send for Indices {}
unsafe impl Sync for Indices {}

impl IndexHeap {
    pub fn new() -> Self {
        Self {
            blocks: Mutex::new(Vec::new()),
        }
    }

    fn block(device: &ID3D12Device10, size: u64, alone: bool) -> IndexBlock {
        use windows::Win32::Graphics::Direct3D12::*;
        let mut raw: Option<ID3D12Resource> = None;
        must(
            unsafe {
                device.CreateCommittedResource3(
                    &super::buffer::heap_properties(D3D12_HEAP_TYPE_UPLOAD),
                    D3D12_HEAP_FLAG_NONE,
                    &super::buffer::resource_desc(size, D3D12_RESOURCE_FLAG_NONE),
                    D3D12_BARRIER_LAYOUT_UNDEFINED,
                    None,
                    None,
                    None,
                    &mut raw,
                )
            },
            "a buffer of sampler indices",
        );
        let raw = raw.expect("made");
        let mut at = std::ptr::null_mut();
        must(
            unsafe { raw.Map(0, None, Some(&mut at)) },
            "a buffer mapped",
        );
        IndexBlock {
            raw: Com(raw),
            mapped: at as usize,
            size,
            free: match alone {
                true => Vec::new(),
                false => (0..(size / PIECE) as u32).rev().collect(),
            },
            alone,
        }
    }

    /// Room for `indices`, written there.
    pub fn take(&self, device: &ID3D12Device10, indices: &[u32]) -> Indices {
        let bytes = (indices.len() as u64 * 4).max(4);
        let mut blocks = lock(&self.blocks);
        let (block, piece) = if bytes > PIECE {
            // A block of one group's is used again by the next that fits in it.
            let found = blocks
                .iter()
                .position(|b| b.alone && !b.free.is_empty() && b.size >= bytes);
            let block = found.unwrap_or_else(|| {
                blocks.push(Self::block(device, bytes.next_multiple_of(256), true));
                blocks.len() - 1
            });
            blocks[block].free.clear();
            (block, 0)
        } else {
            let found = blocks.iter().position(|b| !b.alone && !b.free.is_empty());
            let block = found.unwrap_or_else(|| {
                blocks.push(Self::block(device, INDEX_BLOCK, false));
                blocks.len() - 1
            });
            let piece = blocks[block].free.pop().expect("a free piece");
            (block, piece)
        };
        let at = &blocks[block];
        let start = piece as u64 * PIECE;
        unsafe {
            std::ptr::copy_nonoverlapping(
                indices.as_ptr(),
                (at.mapped as *mut u8).add(start as usize).cast(),
                indices.len(),
            )
        };
        Indices {
            block,
            piece,
            resource: windows::core::Interface::as_raw(&at.raw.0),
            first: start / 4,
        }
    }

    pub fn give_back(&self, indices: Indices) {
        let mut blocks = lock(&self.blocks);
        let block = &mut blocks[indices.block];
        block.free.push(indices.piece);
    }
}
