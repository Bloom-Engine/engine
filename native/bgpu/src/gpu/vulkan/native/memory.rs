//! Device memory in blocks, one list per memory type.
//!
//! A buffer or image takes a range of a block (first fit; freed ranges merge with their
//! neighbours); what is larger than `DEDICATED` gets memory of its own. Blocks of a type the
//! host can see are mapped once, for as long as they live.
//!
//! Limits: no defragmentation, and a block is given back only when nothing is in it.

use ash::vk;

/// Bytes of an ordinary block.
const BLOCK: u64 = 64 << 20;
/// From this size on, memory of its own.
const DEDICATED: u64 = 16 << 20;

struct Block {
    memory: vk::DeviceMemory,
    size: u64,
    /// Where the block is mapped, if its type can be.
    mapped: *mut u8,
    /// Free ranges (offset, size), by offset, never touching one another.
    free: Vec<(u64, u64)>,
}

// SAFETY: `mapped` is the address of device memory, valid on any thread.
unsafe impl Send for Block {}

/// A range of a block. Freed with `Allocator::free`.
#[derive(Debug)]
pub struct Allocation {
    pub memory: vk::DeviceMemory,
    pub offset: u64,
    pub size: u64,
    /// The first byte, when the memory is mapped.
    pub mapped: *mut u8,
    memory_type: u32,
}

// SAFETY: as for `Block`.
unsafe impl Send for Allocation {}
unsafe impl Sync for Allocation {}

pub struct Allocator {
    types: Vec<vk::MemoryType>,
    blocks: Vec<Vec<Block>>,
    /// Bytes in blocks, and bytes handed out.
    pub reserved: u64,
    pub used: u64,
    /// Memory that buffers in it may be known by their address (ray queries' builds).
    pub addresses: bool,
}

impl Allocator {
    pub fn new(instance: &ash::Instance, physical: vk::PhysicalDevice) -> Self {
        let properties = unsafe { instance.get_physical_device_memory_properties(physical) };
        let types = properties.memory_types[..properties.memory_type_count as usize].to_vec();
        Self {
            blocks: types.iter().map(|_| Vec::new()).collect(),
            types,
            reserved: 0,
            used: 0,
            addresses: false,
        }
    }

    /// The first type among `needs` that has all of `wanted`, then one with all of `at_least`.
    fn memory_type(
        &self,
        needs: &vk::MemoryRequirements,
        wanted: vk::MemoryPropertyFlags,
        at_least: vk::MemoryPropertyFlags,
    ) -> u32 {
        let find = |flags: vk::MemoryPropertyFlags| {
            (0..self.types.len() as u32).find(|i| {
                needs.memory_type_bits & (1 << i) != 0
                    && self.types[*i as usize].property_flags.contains(flags)
            })
        };
        find(wanted)
            .or_else(|| find(at_least))
            .expect("gpu: a memory type for the resource")
    }

    pub fn allocate(
        &mut self,
        device: &ash::Device,
        needs: vk::MemoryRequirements,
        wanted: vk::MemoryPropertyFlags,
        at_least: vk::MemoryPropertyFlags,
    ) -> Allocation {
        let memory_type = self.memory_type(&needs, wanted, at_least);
        let host = self.types[memory_type as usize]
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
        let align = needs.alignment.max(1);
        let blocks = &mut self.blocks[memory_type as usize];
        let fit = |block: &Block| {
            block.free.iter().position(|(offset, size)| {
                let start = offset.next_multiple_of(align);
                start + needs.size <= offset + size
            })
        };
        let mut found = None;
        if needs.size < DEDICATED {
            found = blocks
                .iter()
                .enumerate()
                .find_map(|(b, block)| fit(block).map(|r| (b, r)));
        }
        let (b, r) = found.unwrap_or_else(|| {
            let size = if needs.size < DEDICATED {
                BLOCK
            } else {
                needs.size
            };
            let mut flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mut info = vk::MemoryAllocateInfo::default()
                .allocation_size(size)
                .memory_type_index(memory_type);
            if self.addresses {
                info = info.push_next(&mut flags);
            }
            let memory = unsafe { device.allocate_memory(&info, None) }
                .unwrap_or_else(|e| panic!("gpu: {size} bytes of device memory: {e}"));
            let mapped = match host {
                true => unsafe {
                    device
                        .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                        .expect("gpu: mapped memory")
                        .cast()
                },
                false => std::ptr::null_mut(),
            };
            self.reserved += size;
            blocks.push(Block {
                memory,
                size,
                mapped,
                free: vec![(0, size)],
            });
            (blocks.len() - 1, 0)
        });
        let block = &mut blocks[b];
        let (offset, size) = block.free[r];
        let start = offset.next_multiple_of(align);
        let end = start + needs.size;
        // what is left before and after stays free
        block.free.remove(r);
        if end < offset + size {
            block.free.insert(r, (end, offset + size - end));
        }
        if offset < start {
            block.free.insert(r, (offset, start - offset));
        }
        self.used += needs.size;
        Allocation {
            memory: block.memory,
            offset: start,
            size: needs.size,
            mapped: match block.mapped.is_null() {
                true => block.mapped,
                false => unsafe { block.mapped.add(start as usize) },
            },
            memory_type,
        }
    }

    pub fn free(&mut self, device: &ash::Device, allocation: &Allocation) {
        let blocks = &mut self.blocks[allocation.memory_type as usize];
        let b = blocks
            .iter()
            .position(|block| block.memory == allocation.memory)
            .expect("gpu: the block of an allocation");
        let block = &mut blocks[b];
        let at = block
            .free
            .partition_point(|(offset, _)| *offset < allocation.offset);
        block.free.insert(at, (allocation.offset, allocation.size));
        // merge with the range after, then with the one before
        if at + 1 < block.free.len() && block.free[at].0 + block.free[at].1 == block.free[at + 1].0
        {
            block.free[at].1 += block.free[at + 1].1;
            block.free.remove(at + 1);
        }
        if at > 0 && block.free[at - 1].0 + block.free[at - 1].1 == block.free[at].0 {
            block.free[at - 1].1 += block.free[at].1;
            block.free.remove(at);
        }
        self.used -= allocation.size;
        if block.free.len() == 1 && block.free[0] == (0, block.size) {
            let block = blocks.remove(b);
            self.reserved -= block.size;
            unsafe { device.free_memory(block.memory, None) };
        }
    }

    /// At the end: everything is given back, used or not.
    pub fn destroy(&mut self, device: &ash::Device) {
        for block in self.blocks.iter_mut().flat_map(|blocks| blocks.drain(..)) {
            unsafe { device.free_memory(block.memory, None) };
        }
        (self.reserved, self.used) = (0, 0);
    }
}
