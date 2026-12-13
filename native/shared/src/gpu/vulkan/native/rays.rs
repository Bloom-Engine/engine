//! Acceleration structures for ray queries, with `VK_KHR_acceleration_structure`'s own calls
//! (the instance is asked for Vulkan 1.1). The device has them when it was made with
//! `EXPERIMENTAL_RAY_QUERY` (`adapter.rs`).
//!
//! A build reads its buffers by their addresses, so every allocation of such a device may have
//! one (`memory.rs`). The meshes are built first, then a barrier for all memory, then the scene,
//! then another: what follows sees the scene built.

use super::buffer::RawBuffer;
use super::core::{Core, Kept};
use super::{CommandEncoder, Device};
use crate::gpu::vulkan::convert;
use crate::gpu::{
    AccelerationStructureFlags, AccelerationStructureGeometryFlags,
    AccelerationStructureUpdateMode, BlasGeometries, BlasGeometrySizeDescriptors,
    BlasTriangleGeometrySizeDescriptor, IndexFormat,
};
use ash::vk;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

/// An acceleration structure and the buffer it lives in, destroyed together.
#[derive(Debug)]
struct Structure {
    core: Arc<Core>,
    raw: vk::AccelerationStructureKHR,
    /// What instances name a mesh by.
    address: vk::DeviceAddress,
    _buffer: RawBuffer,
}

impl Drop for Structure {
    fn drop(&mut self) {
        let rays = self.core.rays.as_ref().expect("gpu: ray queries");
        unsafe {
            rays.structures
                .destroy_acceleration_structure(self.raw, None)
        };
    }
}

impl Structure {
    fn new(
        core: &Arc<Core>,
        ty: vk::AccelerationStructureTypeKHR,
        size: u64,
        label: Option<&str>,
    ) -> Self {
        let rays = core.rays.as_ref().expect("gpu: ray queries");
        let usage = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let buffer = RawBuffer::new(core, size, usage, false);
        let info = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(buffer.raw)
            .size(size)
            .ty(ty);
        let raw = unsafe { rays.structures.create_acceleration_structure(&info, None) };
        let raw = raw.unwrap_or_else(|e| panic!("gpu: an acceleration structure {label:?}: {e}"));
        let named =
            vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(raw);
        let address = unsafe {
            rays.structures
                .get_acceleration_structure_device_address(&named)
        };
        Self {
            core: core.clone(),
            raw,
            address,
            _buffer: buffer,
        }
    }
}

/// The triangles of one mesh.
#[derive(Clone, Debug)]
pub struct Blas(Kept<Mesh>);

#[derive(Debug)]
struct Mesh {
    structure: Structure,
    flags: AccelerationStructureFlags,
    /// Built again in place when it has been built once.
    refits: bool,
    built: AtomicBool,
}

/// The scene: instances of meshes.
#[derive(Clone, Debug)]
pub struct Tlas(Kept<All>);

#[derive(Debug)]
struct All {
    structure: Structure,
    instances: Mutex<Vec<Option<TlasInstance>>>,
    flags: AccelerationStructureFlags,
}

#[derive(Clone, Debug)]
pub struct TlasInstance {
    blas: Blas,
    /// 3 rows of 4.
    transform: [f32; 12],
    custom_data: u32,
    mask: u8,
}

impl TlasInstance {
    /// `transform` is 3 rows of 4. A query sees the instance if its mask shares a bit with `mask`.
    pub fn new(blas: &Blas, transform: [f32; 12], custom_data: u32, mask: u8) -> Self {
        Self {
            blas: blas.clone(),
            transform,
            custom_data,
            mask,
        }
    }

    fn raw(&self) -> vk::AccelerationStructureInstanceKHR {
        vk::AccelerationStructureInstanceKHR {
            transform: vk::TransformMatrixKHR {
                matrix: self.transform,
            },
            // Vulkan has 24 bits for the number a shader reads, as wgpu.
            instance_custom_index_and_mask: vk::Packed24_8::new(
                self.custom_data & 0xff_ffff,
                self.mask,
            ),
            instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(0, 0),
            acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
                device_handle: self.blas.0.structure.address,
            },
        }
    }
}

impl Tlas {
    /// What the next build puts at `index`.
    pub fn set(&mut self, index: usize, instance: Option<TlasInstance>) {
        self.0.instances()[index] = instance;
    }

    pub fn is_set(&self, index: usize) -> bool {
        self.0.instances()[index].is_some()
    }

    /// For a bind group.
    pub(super) fn raw(&self) -> vk::AccelerationStructureKHR {
        self.0.structure.raw
    }
}

impl All {
    fn instances(&self) -> std::sync::MutexGuard<'_, Vec<Option<TlasInstance>>> {
        self.instances.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// What a mesh is built from.
pub struct BlasBuildEntry<'a> {
    pub blas: &'a Blas,
    pub geometry: BlasGeometries<'a>,
}

fn index_type(format: Option<IndexFormat>) -> (vk::IndexType, u64) {
    match format {
        Some(IndexFormat::Uint16) => (vk::IndexType::UINT16, 2),
        Some(IndexFormat::Uint32) => (vk::IndexType::UINT32, 4),
        None => (vk::IndexType::NONE_KHR, 0),
    }
}

fn build_flags(flags: AccelerationStructureFlags) -> vk::BuildAccelerationStructureFlagsKHR {
    use vk::BuildAccelerationStructureFlagsKHR as F;
    let mut out = F::empty();
    for (ours, theirs) in [
        (AccelerationStructureFlags::ALLOW_UPDATE, F::ALLOW_UPDATE),
        (
            AccelerationStructureFlags::ALLOW_COMPACTION,
            F::ALLOW_COMPACTION,
        ),
        (
            AccelerationStructureFlags::PREFER_FAST_TRACE,
            F::PREFER_FAST_TRACE,
        ),
        (
            AccelerationStructureFlags::PREFER_FAST_BUILD,
            F::PREFER_FAST_BUILD,
        ),
        (AccelerationStructureFlags::LOW_MEMORY, F::LOW_MEMORY),
    ] {
        if flags.contains(ours) {
            out |= theirs;
        }
    }
    out
}

/// The triangles of one geometry, as Vulkan has them; addresses 0 for the sizes alone.
fn triangles(
    size: &BlasTriangleGeometrySizeDescriptor,
    vertices: vk::DeviceAddress,
    stride: u64,
    indices: vk::DeviceAddress,
) -> (vk::AccelerationStructureGeometryKHR<'static>, u32) {
    let corners = match size.index_format {
        Some(_) => size.index_count.expect("gpu: indices and no count"),
        None => size.vertex_count,
    };
    let data = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
        .vertex_format(convert::vertex_format(size.vertex_format))
        .vertex_data(vk::DeviceOrHostAddressConstKHR {
            device_address: vertices,
        })
        .vertex_stride(stride)
        .max_vertex(size.vertex_count.saturating_sub(1))
        .index_type(index_type(size.index_format).0)
        .index_data(vk::DeviceOrHostAddressConstKHR {
            device_address: indices,
        });
    let mut flags = vk::GeometryFlagsKHR::empty();
    if size
        .flags
        .contains(AccelerationStructureGeometryFlags::OPAQUE)
    {
        flags |= vk::GeometryFlagsKHR::OPAQUE;
    }
    if size
        .flags
        .contains(AccelerationStructureGeometryFlags::NO_DUPLICATE_ANY_HIT_INVOCATION)
    {
        flags |= vk::GeometryFlagsKHR::NO_DUPLICATE_ANY_HIT_INVOCATION;
    }
    let geometry = vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
        .geometry(vk::AccelerationStructureGeometryDataKHR { triangles: data })
        .flags(flags);
    (geometry, corners / 3)
}

/// The instances of a scene, read from `at`.
fn instances(at: vk::DeviceAddress) -> vk::AccelerationStructureGeometryKHR<'static> {
    let data = vk::AccelerationStructureGeometryInstancesDataKHR::default()
        .array_of_pointers(false)
        .data(vk::DeviceOrHostAddressConstKHR { device_address: at });
    vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::INSTANCES)
        .geometry(vk::AccelerationStructureGeometryDataKHR { instances: data })
}

fn sizes(
    core: &Core,
    info: &vk::AccelerationStructureBuildGeometryInfoKHR<'_>,
    counts: &[u32],
) -> vk::AccelerationStructureBuildSizesInfoKHR<'static> {
    let rays = core.rays.as_ref().expect("gpu: ray queries");
    let mut out = vk::AccelerationStructureBuildSizesInfoKHR::default();
    unsafe {
        rays.structures.get_acceleration_structure_build_sizes(
            vk::AccelerationStructureBuildTypeKHR::DEVICE,
            info,
            counts,
            &mut out,
        )
    };
    out
}

impl Device {
    pub fn create_blas(
        &self,
        desc: &crate::gpu::CreateBlasDescriptor<'_>,
        sizes_of: BlasGeometrySizeDescriptors,
    ) -> Blas {
        let BlasGeometrySizeDescriptors::Triangles { descriptors } = &sizes_of;
        let core = &self.0.core;
        let (geometries, counts): (Vec<_>, Vec<_>) = descriptors
            .iter()
            .map(|size| triangles(size, 0, size.vertex_format.size(), 0))
            .unzip();
        let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(build_flags(desc.flags))
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&geometries);
        let size = sizes(core, &info, &counts).acceleration_structure_size;
        let ty = vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL;
        let update = AccelerationStructureUpdateMode::PreferUpdate;
        let mesh = Mesh {
            structure: Structure::new(core, ty, size, desc.label),
            flags: desc.flags,
            refits: desc.update_mode == update
                && desc
                    .flags
                    .contains(AccelerationStructureFlags::ALLOW_UPDATE),
            built: AtomicBool::new(false),
        };
        Blas(Kept::new(core, mesh))
    }

    pub fn create_tlas(&self, desc: &crate::gpu::CreateTlasDescriptor<'_>) -> Tlas {
        let core = &self.0.core;
        let geometries = [instances(0)];
        let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(build_flags(desc.flags))
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&geometries);
        let size = sizes(core, &info, &[desc.max_instances]).acceleration_structure_size;
        let ty = vk::AccelerationStructureTypeKHR::TOP_LEVEL;
        let all = All {
            structure: Structure::new(core, ty, size, desc.label),
            instances: Mutex::new(vec![None; desc.max_instances as usize]),
            flags: desc.flags,
        };
        Tlas(Kept::new(core, all))
    }
}

/// Device memory a build works in, aligned as the device wants. Dropped once recorded: the
/// core's list keeps it until the submission is done.
struct Scratch {
    _buffer: Kept<RawBuffer>,
    address: vk::DeviceAddress,
}

impl Scratch {
    fn new(core: &Arc<Core>, size: u64) -> Self {
        let alignment = core
            .rays
            .as_ref()
            .expect("gpu: ray queries")
            .scratch_alignment;
        let usage =
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let buffer = RawBuffer::new(core, size + alignment, usage, false);
        let address = core.address(buffer.raw).next_multiple_of(alignment);
        Self {
            _buffer: Kept::new(core, buffer),
            address,
        }
    }
}

impl CommandEncoder {
    /// The meshes first, then the scene.
    pub fn build_acceleration_structures<'a>(
        &mut self,
        meshes: impl IntoIterator<Item = BlasBuildEntry<'a>>,
        scene: &Tlas,
    ) {
        self.build_meshes(meshes.into_iter().collect());
        self.build_scene(scene);
        // What follows reads the scene.
        self.recorder().flush();
    }

    fn build_meshes(&mut self, meshes: Vec<BlasBuildEntry<'_>>) {
        if meshes.is_empty() {
            return;
        }
        let core = self.recorder().core.clone();
        let alignment = core
            .rays
            .as_ref()
            .expect("gpu: ray queries")
            .scratch_alignment;
        let mut geometries = Vec::with_capacity(meshes.len());
        let mut ranges = Vec::with_capacity(meshes.len());
        for BlasBuildEntry { geometry, .. } in &meshes {
            let BlasGeometries::TriangleGeometries(of_mesh) = geometry;
            let (mesh_geometries, mesh_ranges): (Vec<_>, Vec<_>) = of_mesh
                .iter()
                .map(|g| {
                    assert!(g.transform_buffer.is_none(), "gpu: no transforms of meshes");
                    let index_size = index_type(g.size.index_format).1;
                    let vertices = core.address(g.vertex_buffer.raw().raw)
                        + u64::from(g.first_vertex) * g.vertex_stride;
                    let indices = match g.index_buffer {
                        Some(buffer) => {
                            core.address(buffer.raw().raw)
                                + u64::from(g.first_index.unwrap_or(0)) * index_size
                        }
                        None => 0,
                    };
                    let (geometry, count) = triangles(g.size, vertices, g.vertex_stride, indices);
                    let range = vk::AccelerationStructureBuildRangeInfoKHR::default()
                        .primitive_count(count);
                    (geometry, range)
                })
                .unzip();
            geometries.push(mesh_geometries);
            ranges.push(mesh_ranges);
        }
        // Sizes first, then one scratch buffer with a part for each, so they build side by side.
        let mut infos = Vec::with_capacity(meshes.len());
        let mut parts = Vec::with_capacity(meshes.len());
        let mut scratch_size = 0;
        for (entry, (geometries, ranges)) in meshes.iter().zip(geometries.iter().zip(&ranges)) {
            let mesh = &*entry.blas.0;
            let refit = mesh.refits && mesh.built.swap(true, Relaxed);
            mesh.built.store(true, Relaxed);
            let mode = match refit {
                true => vk::BuildAccelerationStructureModeKHR::UPDATE,
                false => vk::BuildAccelerationStructureModeKHR::BUILD,
            };
            let mut info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                .flags(build_flags(mesh.flags))
                .mode(mode)
                .dst_acceleration_structure(mesh.structure.raw)
                .geometries(geometries);
            if refit {
                info = info.src_acceleration_structure(mesh.structure.raw);
            }
            let counts: Vec<_> = ranges.iter().map(|r| r.primitive_count).collect();
            let sizes = sizes(&core, &info, &counts);
            let size = match refit {
                true => sizes.update_scratch_size,
                false => sizes.build_scratch_size,
            };
            parts.push(scratch_size);
            scratch_size += size.next_multiple_of(alignment);
            infos.push(info);
        }
        let scratch = Scratch::new(&core, scratch_size);
        for (info, at) in infos.iter_mut().zip(parts) {
            *info = info.scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch.address + at,
            });
        }
        let ranges: Vec<&[_]> = ranges.iter().map(Vec::as_slice).collect();
        let recorder = self.recorder();
        // What wrote the vertices is done first.
        let commands = recorder.flush();
        let rays = core.rays.as_ref().expect("gpu: ray queries");
        unsafe {
            rays.structures
                .cmd_build_acceleration_structures(commands, &infos, &ranges)
        };
    }

    /// The scene from the instances set now. Those set are packed in their order: a query's
    /// instance index counts the set ones only, as on Metal (`metal/native/rays.rs`).
    fn build_scene(&mut self, tlas: &Tlas) {
        let all = &*tlas.0;
        let core = self.recorder().core.clone();
        let raw: Vec<_> = all.instances().iter().flatten().map(|i| i.raw()).collect();
        let bytes = std::mem::size_of_val(raw.as_slice()) as u64;
        let usage = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let buffer = RawBuffer::new(&core, bytes, usage, true);
        // Host-coherent: the submission makes the writes visible.
        unsafe {
            std::ptr::copy_nonoverlapping(
                raw.as_ptr().cast::<u8>(),
                buffer.allocation.mapped,
                bytes as usize,
            )
        };
        let geometries = [instances(core.address(buffer.raw))];
        let count = raw.len() as u32;
        let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(build_flags(all.flags))
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .dst_acceleration_structure(all.structure.raw)
            .geometries(&geometries);
        let scratch = Scratch::new(&core, sizes(&core, &info, &[count]).build_scratch_size);
        let info = info.scratch_data(vk::DeviceOrHostAddressKHR {
            device_address: scratch.address,
        });
        let range = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(count)];
        let recorder = self.recorder();
        // The meshes are built first.
        let commands = recorder.flush();
        let rays = core.rays.as_ref().expect("gpu: ray queries");
        unsafe {
            rays.structures
                .cmd_build_acceleration_structures(commands, &[info], &[&range])
        };
        drop(Kept::new(&core, buffer));
    }
}
