//! Acceleration structures for ray queries (DXR 1.1, inline ray tracing: `RayQuery` in any
//! shader). The device has them when it was made with `EXPERIMENTAL_RAY_QUERY` (`adapter.rs`:
//! raytracing tier 1.1 and shader model 6.5 or later; offered unless `BLOOM_D3D12_RAYS=0`).
//!
//! A structure lives in a buffer of its own, made in the state Direct3D 12 keeps such buffers
//! in for their whole life (`D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE`). Builds
//! read their inputs by address. The meshes are built first, then a barrier from building to
//! building, then the scene, then a barrier from building to every later use: what follows
//! sees the scene built. As `vulkan/native/rays.rs`.

use super::buffer::{heap_properties, resource_desc, Heap, RawBuffer};
use super::convert;
use super::core::{must, Com, Core, Kept};
use super::{CommandEncoder, Device};
use crate::gpu::{
    AccelerationStructureFlags, AccelerationStructureGeometryFlags,
    AccelerationStructureUpdateMode, BlasGeometries, BlasGeometrySizeDescriptors,
    BlasTriangleGeometrySizeDescriptor, IndexFormat,
};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// An acceleration structure: the buffer it lives in, and its address.
#[derive(Debug)]
struct Structure {
    core: Arc<Core>,
    _raw: Com<ID3D12Resource>,
    address: u64,
    size: u64,
}

impl Drop for Structure {
    fn drop(&mut self) {
        self.core.count(|c| &c.buffers, -1);
        self.core.count(|c| &c.buffer_memory, -(self.size as isize));
    }
}

impl Structure {
    fn new(core: &Arc<Core>, size: u64, label: Option<&str>) -> Self {
        let size = size
            .max(1)
            .next_multiple_of(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT as u64);
        let mut raw: Option<ID3D12Resource> = None;
        // The legacy call: with a layout (CreateCommittedResource3) such a buffer needs a flag
        // only newer runtimes know. A buffer's state is not followed by enhanced barriers, and
        // this one never leaves it.
        let desc = resource_desc(size, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let desc = D3D12_RESOURCE_DESC {
            Dimension: desc.Dimension,
            Alignment: desc.Alignment,
            Width: desc.Width,
            Height: desc.Height,
            DepthOrArraySize: desc.DepthOrArraySize,
            MipLevels: desc.MipLevels,
            Format: desc.Format,
            SampleDesc: desc.SampleDesc,
            Layout: desc.Layout,
            Flags: desc.Flags,
        };
        must(
            unsafe {
                core.raw.CreateCommittedResource(
                    &heap_properties(D3D12_HEAP_TYPE_DEFAULT),
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                    None,
                    &mut raw,
                )
            },
            "an acceleration structure",
        );
        let raw = raw.unwrap_or_else(|| panic!("gpu: an acceleration structure {label:?}"));
        core.count(|c| &c.buffers, 1);
        core.count(|c| &c.buffer_memory, size as isize);
        Self {
            core: core.clone(),
            address: unsafe { raw.GetGPUVirtualAddress() },
            _raw: Com(raw),
            size,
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

    fn raw(&self) -> D3D12_RAYTRACING_INSTANCE_DESC {
        D3D12_RAYTRACING_INSTANCE_DESC {
            // Rows of 4, as ours.
            Transform: self.transform,
            // InstanceID (24 bits, what `instance_custom_data` reads) and InstanceMask (8).
            _bitfield1: (self.custom_data & 0xff_ffff) | (u32::from(self.mask) << 24),
            // The hit group's offset and the flags: none.
            _bitfield2: 0,
            AccelerationStructure: self.blas.0.structure.address,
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

    /// For a bind group: its address, which the view names.
    pub(super) fn address(&self) -> u64 {
        self.0.structure.address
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

fn index_format(format: Option<IndexFormat>) -> (DXGI_FORMAT, u64) {
    match format {
        Some(IndexFormat::Uint16) => (DXGI_FORMAT_R16_UINT, 2),
        Some(IndexFormat::Uint32) => (DXGI_FORMAT_R32_UINT, 4),
        None => (DXGI_FORMAT_UNKNOWN, 0),
    }
}

fn build_flags(
    flags: AccelerationStructureFlags,
) -> D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS {
    use AccelerationStructureFlags as A;
    let mut out = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE;
    for (ours, theirs) in [
        (
            A::ALLOW_UPDATE,
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE,
        ),
        (
            A::ALLOW_COMPACTION,
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION,
        ),
        (
            A::PREFER_FAST_TRACE,
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
        ),
        (
            A::PREFER_FAST_BUILD,
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD,
        ),
        (
            A::LOW_MEMORY,
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_MINIMIZE_MEMORY,
        ),
    ] {
        if flags.contains(ours) {
            out |= theirs;
        }
    }
    out
}

/// The triangles of one geometry, as Direct3D 12 has them; addresses 0 for the sizes alone.
fn triangles(
    size: &BlasTriangleGeometrySizeDescriptor,
    vertices: u64,
    stride: u64,
    indices: u64,
) -> D3D12_RAYTRACING_GEOMETRY_DESC {
    let (index_format, _) = index_format(size.index_format);
    let index_count = match size.index_format {
        Some(_) => size.index_count.expect("gpu: indices and no count"),
        None => 0,
    };
    let mut flags = D3D12_RAYTRACING_GEOMETRY_FLAG_NONE;
    if size
        .flags
        .contains(AccelerationStructureGeometryFlags::OPAQUE)
    {
        flags |= D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
    }
    if size
        .flags
        .contains(AccelerationStructureGeometryFlags::NO_DUPLICATE_ANY_HIT_INVOCATION)
    {
        flags |= D3D12_RAYTRACING_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT_INVOCATION;
    }
    D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        Flags: flags,
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                Transform3x4: 0,
                IndexFormat: index_format,
                VertexFormat: convert::vertex_format(size.vertex_format),
                IndexCount: index_count,
                VertexCount: size.vertex_count,
                IndexBuffer: indices,
                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                    StartAddress: vertices,
                    StrideInBytes: stride,
                },
            },
        },
    }
}

fn mesh_inputs(
    flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS,
    geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC],
) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
        Flags: flags,
        NumDescs: geometries.len() as u32,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
            pGeometryDescs: geometries.as_ptr(),
        },
    }
}

/// `count` instances read from `at`.
fn scene_inputs(
    flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS,
    count: u32,
    at: u64,
) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
        Flags: flags,
        NumDescs: count,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: at },
    }
}

fn sizes(
    core: &Core,
    inputs: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
) -> D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO {
    let mut out = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    unsafe {
        core.raw
            .GetRaytracingAccelerationStructurePrebuildInfo(inputs, &mut out)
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
        let geometries: Vec<_> = descriptors
            .iter()
            .map(|size| triangles(size, 0, size.vertex_format.size(), 0))
            .collect();
        let inputs = mesh_inputs(build_flags(desc.flags), &geometries);
        let size = sizes(core, &inputs).ResultDataMaxSizeInBytes;
        let update = AccelerationStructureUpdateMode::PreferUpdate;
        let mesh = Mesh {
            structure: Structure::new(core, size, desc.label),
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
        let inputs = scene_inputs(build_flags(desc.flags), desc.max_instances, 0);
        let size = sizes(core, &inputs).ResultDataMaxSizeInBytes;
        let all = All {
            structure: Structure::new(core, size, desc.label),
            instances: Mutex::new(vec![None; desc.max_instances as usize]),
            flags: desc.flags,
        };
        Tlas(Kept::new(core, all))
    }
}

/// One barrier for all memory, from building structures to `after`, which reads them.
fn built(list: &ID3D12GraphicsCommandList7, after: D3D12_BARRIER_SYNC) {
    let global = [D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
        SyncAfter: after,
        AccessBefore: D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
        AccessAfter: D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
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

impl CommandEncoder {
    /// The meshes first, then the scene.
    pub fn build_acceleration_structures<'a>(
        &mut self,
        meshes: impl IntoIterator<Item = BlasBuildEntry<'a>>,
        scene: &Tlas,
    ) {
        // What wrote the vertices, and what read the structures before, is done first.
        self.recorder().flush();
        if self.build_meshes(meshes.into_iter().collect()) {
            let list = self.recorder().commands().clone();
            built(
                &list,
                D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
            );
        }
        self.build_scene(scene);
        let list = self.recorder().commands().clone();
        built(&list, D3D12_BARRIER_SYNC_ALL);
        // What follows waits for everything before it as well.
        self.recorder().unknown();
    }

    /// Whether there were any.
    fn build_meshes(&mut self, meshes: Vec<BlasBuildEntry<'_>>) -> bool {
        if meshes.is_empty() {
            return false;
        }
        let core = self.recorder().core.clone();
        for BlasBuildEntry { blas, geometry } in &meshes {
            let BlasGeometries::TriangleGeometries(of_mesh) = geometry;
            let geometries: Vec<_> = of_mesh
                .iter()
                .map(|g| {
                    assert!(g.transform_buffer.is_none(), "gpu: no transforms of meshes");
                    let index_size = index_format(g.size.index_format).1;
                    let vertices =
                        g.vertex_buffer.raw().address + u64::from(g.first_vertex) * g.vertex_stride;
                    let indices = match g.index_buffer {
                        Some(buffer) => {
                            buffer.raw().address
                                + u64::from(g.first_index.unwrap_or(0)) * index_size
                        }
                        None => 0,
                    };
                    triangles(g.size, vertices, g.vertex_stride, indices)
                })
                .collect();
            let mesh = &*blas.0;
            let refit = mesh.refits && mesh.built.swap(true, Relaxed);
            mesh.built.store(true, Relaxed);
            let mut flags = build_flags(mesh.flags);
            if refit {
                flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
            }
            let inputs = mesh_inputs(flags, &geometries);
            let needs = sizes(&core, &inputs);
            let scratch = match refit {
                true => needs.UpdateScratchDataSizeInBytes,
                false => needs.ScratchDataSizeInBytes,
            };
            let recorder = self.recorder();
            // 256 bytes apart, as a build's scratch memory must be.
            let (_, _, scratch) = recorder.scratch(scratch.max(1));
            let to = mesh.structure.address;
            let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: to,
                Inputs: inputs,
                SourceAccelerationStructureData: if refit { to } else { 0 },
                ScratchAccelerationStructureData: scratch,
            };
            let list = recorder.commands().clone();
            unsafe { list.BuildRaytracingAccelerationStructure(&desc, None) };
        }
        true
    }

    /// The scene from the instances set now. Those set are packed in their order: a query's
    /// instance index counts the set ones only, as on Metal and Vulkan.
    fn build_scene(&mut self, tlas: &Tlas) {
        let all = &*tlas.0;
        let core = self.recorder().core.clone();
        let raw: Vec<_> = all.instances().iter().flatten().map(|i| i.raw()).collect();
        let bytes = std::mem::size_of_val(raw.as_slice()) as u64;
        // CPU-written, read by the build: kept until the submission is done.
        let buffer = RawBuffer::new(&core, bytes, Heap::Upload, false);
        unsafe {
            std::ptr::copy_nonoverlapping(
                raw.as_ptr().cast::<u8>(),
                buffer.mapped.0,
                bytes as usize,
            )
        };
        let count = raw.len() as u32;
        let inputs = scene_inputs(build_flags(all.flags), count, buffer.address);
        let needs = sizes(&core, &inputs);
        let recorder = self.recorder();
        let (_, _, scratch) = recorder.scratch(needs.ScratchDataSizeInBytes.max(1));
        let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: all.structure.address,
            Inputs: inputs,
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: scratch,
        };
        let list = recorder.commands().clone();
        unsafe { list.BuildRaytracingAccelerationStructure(&desc, None) };
        drop(Kept::new(&core, buffer));
    }
}
