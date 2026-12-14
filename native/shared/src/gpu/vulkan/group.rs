//! Bind groups as descriptor sets.
//!
//! A bind group layout is one `VkDescriptorSetLayout`; its bindings keep the
//! numbers the WGSL gives them, because the cooked shaders do (`cook.rs`).
//! wgpu renumbers them, so the same bind group has other binding numbers on
//! wgpu's side of a hybrid frame; nothing here depends on that.
//!
//! Sets come from pools that belong to their layout and hold `SETS_PER_POOL`
//! sets each, so a pool's sizes are exact and a set is freed by itself.

use super::convert;
use crate::gpu::BindGroupLayoutEntry;
use ash::vk;
use std::sync::{Arc, Mutex};

const SETS_PER_POOL: u32 = 64;

pub struct GroupLayout {
    device: ash::Device,
    pub raw: vk::DescriptorSetLayout,
    /// By binding.
    pub entries: Vec<BindGroupLayoutEntry>,
    pools: Mutex<Vec<Pool>>,
}

struct Pool {
    raw: vk::DescriptorPool,
    /// How many sets it holds.
    sets: u32,
    live: u32,
    /// Sets handed out and not yet returned to the pool as free.
    free: Vec<vk::DescriptorSet>,
    made: u32,
}

impl GroupLayout {
    pub fn new(device: ash::Device, entries: &[BindGroupLayoutEntry]) -> Arc<Self> {
        let mut entries = entries.to_vec();
        entries.sort_by_key(|entry| entry.binding);
        let bindings: Vec<_> = entries
            .iter()
            .map(|entry| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(entry.binding)
                    .descriptor_type(convert::descriptor_type(&entry.ty))
                    .descriptor_count(entry.count.map_or(1, |count| count.get()))
                    .stage_flags(convert::stages(entry.visibility))
            })
            .collect();
        // An array of textures or samplers is declared as wgpu-hal declares it: its count is
        // then held to the device's larger limits for such bindings. Needs descriptor indexing,
        // which the device has if the adapter offered arrays.
        let arrays = entries.iter().any(|entry| entry.count.is_some());
        let flags: Vec<_> = entries
            .iter()
            .map(|entry| match entry.count {
                Some(_) => vk::DescriptorBindingFlags::UPDATE_AFTER_BIND,
                None => vk::DescriptorBindingFlags::empty(),
            })
            .collect();
        let mut binding_flags =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
        let mut info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        if arrays {
            info = info
                .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                .push_next(&mut binding_flags);
        }
        let raw = unsafe { device.create_descriptor_set_layout(&info, None) }
            .expect("gpu: a descriptor set layout");
        Arc::new(Self {
            device,
            raw,
            entries,
            pools: Mutex::new(Vec::new()),
        })
    }

    pub fn entry(&self, binding: u32) -> &BindGroupLayoutEntry {
        let at = self
            .entries
            .binary_search_by_key(&binding, |entry| entry.binding);
        &self.entries[at.unwrap_or_else(|_| panic!("gpu: the layout has no binding {binding}"))]
    }

    /// A set of this layout and the pool it is from.
    fn take(&self) -> (vk::DescriptorSet, usize) {
        let mut pools = self.pools.lock().unwrap();
        for (index, pool) in pools.iter_mut().enumerate() {
            if let Some(set) = pool.free.pop() {
                pool.live += 1;
                return (set, index);
            }
            if pool.made < pool.sets {
                return (self.make(pool), index);
            }
        }
        let mut sizes: Vec<vk::DescriptorPoolSize> = Vec::new();
        for entry in &self.entries {
            let ty = convert::descriptor_type(&entry.ty);
            let count = entry.count.map_or(1, |count| count.get()) * SETS_PER_POOL;
            match sizes.iter_mut().find(|size| size.ty == ty) {
                Some(size) => size.descriptor_count += count,
                None => sizes.push(
                    vk::DescriptorPoolSize::default()
                        .ty(ty)
                        .descriptor_count(count),
                ),
            }
        }
        let arrays = self.entries.iter().any(|entry| entry.count.is_some());
        // Few sets hold arrays, and each is large.
        let sets = if arrays { 1 } else { SETS_PER_POOL };
        for size in &mut sizes {
            size.descriptor_count = size.descriptor_count / SETS_PER_POOL * sets;
        }
        let info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(sets)
            .pool_sizes(&sizes)
            .flags(match arrays {
                true => vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND,
                false => vk::DescriptorPoolCreateFlags::empty(),
            });
        let raw = unsafe { self.device.create_descriptor_pool(&info, None) }
            .expect("gpu: a descriptor pool");
        pools.push(Pool {
            raw,
            sets,
            live: 0,
            free: Vec::new(),
            made: 0,
        });
        let index = pools.len() - 1;
        (self.make(&mut pools[index]), index)
    }

    fn make(&self, pool: &mut Pool) -> vk::DescriptorSet {
        let layouts = [self.raw];
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool.raw)
            .set_layouts(&layouts);
        let set = unsafe { self.device.allocate_descriptor_sets(&info) }
            .expect("gpu: a descriptor set")[0];
        pool.made += 1;
        pool.live += 1;
        set
    }

    fn give_back(&self, set: vk::DescriptorSet, pool: usize) {
        let mut pools = self.pools.lock().unwrap();
        pools[pool].live -= 1;
        pools[pool].free.push(set);
    }
}

impl std::fmt::Debug for GroupLayout {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GroupLayout({:?})", self.raw)
    }
}

impl Drop for GroupLayout {
    fn drop(&mut self) {
        for pool in self.pools.get_mut().unwrap().drain(..) {
            debug_assert_eq!(pool.live, 0, "a bind group outlived its layout");
            unsafe { self.device.destroy_descriptor_pool(pool.raw, None) };
        }
        unsafe { self.device.destroy_descriptor_set_layout(self.raw, None) };
    }
}

/// What a binding holds. The caller keeps the objects alive as long as the group.
#[derive(Clone, Copy, Debug)]
pub enum Resource {
    Buffer {
        buffer: vk::Buffer,
        offset: u64,
        /// `vk::WHOLE_SIZE` for the rest of the buffer.
        size: u64,
    },
    /// A view and the layout its image is in whenever a pass uses the group.
    Texture(vk::ImageView, vk::ImageLayout),
    Sampler(vk::Sampler),
    /// A scene for ray queries (`native/rays.rs`).
    AccelerationStructure(vk::AccelerationStructureKHR),
}

pub struct BindGroup {
    pub layout: Arc<GroupLayout>,
    pub raw: vk::DescriptorSet,
    pool: usize,
    /// How many dynamic offsets `bind` takes: the layout's dynamic buffers, by binding.
    pub dynamic_offsets: u32,
}

impl BindGroup {
    pub fn new(layout: Arc<GroupLayout>, entries: &[(u32, Resource)]) -> Self {
        let (raw, pool) = layout.take();
        // The infos must stay where they are until the update: sized first, then filled.
        let mut buffers = Vec::with_capacity(entries.len());
        let mut images = Vec::with_capacity(entries.len());
        let mut structures = Vec::with_capacity(entries.len());
        for (_, resource) in entries {
            match *resource {
                Resource::Buffer {
                    buffer,
                    offset,
                    size,
                } => buffers.push(
                    vk::DescriptorBufferInfo::default()
                        .buffer(buffer)
                        .offset(offset)
                        .range(size),
                ),
                Resource::Texture(view, layout) => images.push(
                    vk::DescriptorImageInfo::default()
                        .image_view(view)
                        .image_layout(layout),
                ),
                Resource::Sampler(sampler) => {
                    images.push(vk::DescriptorImageInfo::default().sampler(sampler))
                }
                Resource::AccelerationStructure(raw) => structures.push(raw),
            }
        }
        // One chained info for each binding's run of structures, filled before the writes
        // point at them.
        let mut structure_infos = Vec::with_capacity(entries.len());
        {
            let mut at = 0;
            let mut structure_at = 0;
            while at < entries.len() {
                let binding = entries[at].0;
                let run = entries[at..]
                    .iter()
                    .take_while(|(b, _)| *b == binding)
                    .count();
                if matches!(entries[at].1, Resource::AccelerationStructure(_)) {
                    structure_infos.push(
                        vk::WriteDescriptorSetAccelerationStructureKHR::default()
                            .acceleration_structures(&structures[structure_at..structure_at + run]),
                    );
                    structure_at += run;
                }
                at += run;
            }
        }
        let mut structure_infos = structure_infos.iter_mut();
        let (mut buffer_at, mut image_at) = (0, 0);
        let mut writes = Vec::with_capacity(entries.len());
        let mut at = 0;
        while at < entries.len() {
            // Entries of one binding that follow each other are the elements of its array.
            let (binding, resource) = &entries[at];
            let run = entries[at..]
                .iter()
                .take_while(|(b, _)| b == binding)
                .count();
            at += run;
            let ty = convert::descriptor_type(&layout.entry(*binding).ty);
            let write = vk::WriteDescriptorSet::default()
                .dst_set(raw)
                .dst_binding(*binding)
                .descriptor_type(ty);
            writes.push(match resource {
                Resource::Buffer { .. } => {
                    buffer_at += run;
                    write.buffer_info(&buffers[buffer_at - run..buffer_at])
                }
                Resource::Texture(..) | Resource::Sampler(_) => {
                    image_at += run;
                    write.image_info(&images[image_at - run..image_at])
                }
                Resource::AccelerationStructure(_) => {
                    let info = structure_infos.next().expect("gpu: an info for each run");
                    write.descriptor_count(run as u32).push_next(info)
                }
            });
        }
        unsafe { layout.device.update_descriptor_sets(&writes, &[]) };
        let dynamic = |entry: &&BindGroupLayoutEntry| {
            matches!(
                entry.ty,
                crate::gpu::BindingType::Buffer {
                    has_dynamic_offset: true,
                    ..
                }
            )
        };
        let dynamic_offsets = layout.entries.iter().filter(dynamic).count() as u32;
        Self {
            layout,
            raw,
            pool,
            dynamic_offsets,
        }
    }
}

impl Drop for BindGroup {
    fn drop(&mut self) {
        self.layout.give_back(self.raw, self.pool);
    }
}
