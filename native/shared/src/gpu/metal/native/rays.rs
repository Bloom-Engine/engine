//! Acceleration structures for ray queries.

use super::{CommandEncoder, Device};
use crate::gpu::metal::{self, convert, AccelerationStructure, Kept, Scene};
use crate::gpu::Label;
use crate::gpu::{
    AccelerationStructureFlags, AccelerationStructureGeometryFlags,
    AccelerationStructureUpdateMode, BlasGeometries, BlasGeometrySizeDescriptors,
    BlasTriangleGeometrySizeDescriptor, IndexFormat,
};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSArray;
use objc2_metal::*;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

/// The triangles of one mesh.
#[derive(Clone, Debug)]
pub struct Blas(Arc<Mesh>);

#[derive(Debug)]
struct Mesh {
    raw: Kept<AccelerationStructure>,
    flags: AccelerationStructureFlags,
    refits: bool,
    built: AtomicBool,
}

/// The scene: instances of meshes.
#[derive(Clone, Debug)]
pub struct Tlas(Kept<All>);

#[derive(Debug)]
struct All {
    scene: Arc<Scene>,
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

    fn descriptor(&self) -> MTLIndirectAccelerationStructureInstanceDescriptor {
        let t = &self.transform;
        let column = |n: usize| MTLPackedFloat3 {
            x: t[n],
            y: t[4 + n],
            z: t[8 + n],
        };
        MTLIndirectAccelerationStructureInstanceDescriptor {
            transformationMatrix: MTLPackedFloat4x3 {
                columns: [column(0), column(1), column(2), column(3)],
            },
            options: MTLAccelerationStructureInstanceOptions::None,
            mask: self.mask.into(),
            intersectionFunctionTableOffset: 0,
            userID: self.custom_data,
            accelerationStructureID: self.blas.0.raw.gpuResourceID(),
        }
    }
}

impl Tlas {
    /// What the next build puts at `index`.
    pub fn set(&mut self, index: usize, instance: Option<TlasInstance>) {
        let mesh = instance
            .as_ref()
            .map(|instance| instance.blas.0.raw.clone());
        self.0.scene.set(index, mesh);
        self.0.instances()[index] = instance;
    }

    pub fn is_set(&self, index: usize) -> bool {
        self.0.instances()[index].is_some()
    }

    pub(super) fn scene(&self) -> &Arc<Scene> {
        &self.0.scene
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

/// The buffers of one geometry, as Metal has them.
struct Triangles<'a> {
    size: &'a BlasTriangleGeometrySizeDescriptor,
    vertices: &'a metal::Buffer,
    vertices_at: u64,
    stride: u64,
    indices: &'a metal::Buffer,
    indices_at: u64,
}

fn index_type(format: IndexFormat) -> (MTLIndexType, u64) {
    match format {
        IndexFormat::Uint16 => (MTLIndexType::UInt16, 2),
        IndexFormat::Uint32 => (MTLIndexType::UInt32, 4),
    }
}

fn mesh_descriptor(
    geometries: &[Triangles<'_>],
    flags: AccelerationStructureFlags,
) -> Retained<MTLAccelerationStructureDescriptor> {
    let geometries: Vec<_> = geometries
        .iter()
        .map(|triangles| {
            let size = triangles.size;
            let out = MTLAccelerationStructureTriangleGeometryDescriptor::new();
            let corners = match size.index_format {
                Some(format) => {
                    out.setIndexBuffer(Some(triangles.indices));
                    unsafe { out.setIndexBufferOffset(triangles.indices_at as usize) };
                    out.setIndexType(index_type(format).0);
                    size.index_count.expect("gpu: indices and no count")
                }
                None => size.vertex_count,
            };
            out.setTriangleCount(corners as usize / 3);
            out.setVertexBuffer(Some(triangles.vertices));
            unsafe { out.setVertexBufferOffset(triangles.vertices_at as usize) };
            out.setVertexStride(triangles.stride as usize);
            // The two have the same numbers.
            let format = convert::vertex_format(size.vertex_format);
            out.setVertexFormat(MTLAttributeFormat(format.0));
            let flags = size.flags;
            out.setOpaque(flags.contains(AccelerationStructureGeometryFlags::OPAQUE));
            let once = AccelerationStructureGeometryFlags::NO_DUPLICATE_ANY_HIT_INVOCATION;
            out.setAllowDuplicateIntersectionFunctionInvocation(!flags.contains(once));
            out.into_super()
        })
        .collect();
    let out = MTLPrimitiveAccelerationStructureDescriptor::new();
    out.setGeometryDescriptors(Some(&NSArray::from_retained_slice(&geometries)));
    let out = out.into_super();
    out.setUsage(usage(flags));
    out
}

fn scene_descriptor(
    instances: &metal::Buffer,
    count: usize,
    flags: AccelerationStructureFlags,
) -> Retained<MTLAccelerationStructureDescriptor> {
    let out = MTLInstanceAccelerationStructureDescriptor::new();
    out.setInstanceDescriptorType(MTLAccelerationStructureInstanceDescriptorType::Indirect);
    out.setInstanceCount(count);
    out.setInstanceDescriptorBuffer(Some(instances));
    let out = out.into_super();
    out.setUsage(usage(flags));
    out
}

fn usage(flags: AccelerationStructureFlags) -> MTLAccelerationStructureUsage {
    let mut usage = MTLAccelerationStructureUsage::None;
    if flags.contains(AccelerationStructureFlags::ALLOW_UPDATE) {
        usage |= MTLAccelerationStructureUsage::Refit;
    }
    if flags.contains(AccelerationStructureFlags::PREFER_FAST_BUILD) {
        usage |= MTLAccelerationStructureUsage::PreferFastBuild;
    }
    usage
}

/// Memory to build acceleration structures in, kept between builds (issue 375): a scratch or
/// instance buffer goes back here when the command buffer that used it has finished (the
/// encoder keeps it until then), and the next build takes the smallest one that is big enough
/// instead of making a new buffer every frame.
///
/// Three kinds, each with its own list, so a small request of one kind never takes the big
/// buffer another needs: the meshes' scratch (all of a frame's BLAS builds and refits together,
/// whose size swings with how many meshes are built that frame), the scene's scratch, and the
/// scene's instances. A new buffer is made at least as big as the largest of its kind so far, a
/// quarter over what was asked: a request that swings below that high-water mark then finds a
/// buffer, and buffers are made only while the largest request still grows. Past `KEPT` of a
/// kind the smallest goes, so the largest are kept.
#[derive(Default)]
pub struct BuildMemory {
    kinds: [Mutex<Pool>; 3],
}

/// The kinds of build memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Build {
    MeshScratch = 0,
    SceneScratch = 1,
    Instances = 2,
}

impl Build {
    fn shared(self) -> bool {
        self == Build::Instances
    }
}

#[derive(Default)]
struct Pool {
    free: Vec<metal::Buffer>,
    /// The largest buffer made of this kind.
    largest: usize,
}

/// Buffers of each kind kept when none is in use (frames in flight, and one to spare); past this
/// the smallest goes.
const KEPT: usize = 4;

/// What a new buffer is made at: a quarter over the request, and no smaller than the largest so
/// far, rounded to 64 KiB.
fn new_size(asked: usize, largest: usize) -> usize {
    (asked + asked / 4).max(largest).next_multiple_of(64 << 10)
}

/// Where a request is met in `free` (buffer lengths): the smallest that is big enough.
fn fitting(free: &[usize], asked: usize) -> Option<usize> {
    free.iter()
        .enumerate()
        .filter(|(_, &length)| length >= asked)
        .min_by_key(|(_, &length)| length)
        .map(|(i, _)| i)
}

/// Which buffer goes when `free` holds more than `KEPT`: the smallest.
fn dropped(free: &[usize]) -> Option<usize> {
    if free.len() <= KEPT {
        return None;
    }
    (0..free.len()).min_by_key(|&i| free[i])
}

impl BuildMemory {
    fn pool(&self, kind: Build) -> std::sync::MutexGuard<'_, Pool> {
        self.kinds[kind as usize]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    /// A buffer of at least `size` bytes: a kept one, or a new one (`new_size`).
    fn take(&self, device: &metal::Device, size: usize, kind: Build) -> metal::Buffer {
        let size = size.max(16);
        let made = {
            let mut pool = self.pool(kind);
            let lengths: Vec<usize> = pool.free.iter().map(|b| b.length()).collect();
            if let Some(i) = fitting(&lengths, size) {
                return pool.free.swap_remove(i);
            }
            let made = new_size(size, pool.largest);
            pool.largest = pool.largest.max(made);
            made
        };
        crate::gpu::totals::count_builds(|b| {
            b.buffers_made += 1;
            b.bytes_made += made as u64;
        });
        let options = if kind.shared() {
            MTLResourceOptions::StorageModeShared
        } else {
            MTLResourceOptions::StorageModePrivate
        };
        let buffer = device.newBufferWithLength_options(made, options);
        buffer.expect("gpu: memory to build in").into()
    }

    fn give_back(&self, buffer: metal::Buffer, kind: Build) {
        let mut pool = self.pool(kind);
        pool.free.push(buffer);
        let lengths: Vec<usize> = pool.free.iter().map(|b| b.length()).collect();
        if let Some(i) = dropped(&lengths) {
            pool.free.swap_remove(i);
        }
    }
}

/// A build buffer lent to one command buffer: back to its `BuildMemory` when dropped, which is
/// when that command buffer has finished.
struct Lent {
    buffer: metal::Buffer,
    home: Arc<BuildMemory>,
    kind: Build,
}

impl Drop for Lent {
    fn drop(&mut self) {
        self.home.give_back(self.buffer.clone(), self.kind);
    }
}

#[cfg(test)]
mod build_memory_tests {
    use super::*;

    #[test]
    fn a_request_takes_the_smallest_buffer_that_fits() {
        assert_eq!(fitting(&[100, 400, 200], 150), Some(2));
        assert_eq!(fitting(&[100, 400, 200], 500), None);
        assert_eq!(fitting(&[], 1), None);
    }

    #[test]
    fn a_new_buffer_is_no_smaller_than_the_largest_so_far() {
        let k = 64 << 10;
        // The first: a quarter over, rounded.
        assert_eq!(new_size(4 * k, 0), 5 * k);
        // A smaller request after a large one: made at the high-water mark, so the next
        // swing up to it finds a buffer.
        assert_eq!(new_size(k, 8 * k), 8 * k);
        // A larger one raises it.
        assert_eq!(new_size(16 * k, 8 * k), 20 * k);
    }

    #[test]
    fn past_the_kept_number_the_smallest_goes() {
        assert_eq!(dropped(&[1, 2, 3, 4]), None);
        assert_eq!(dropped(&[5, 1, 9, 7, 3]), Some(1));
    }

    /// A frame's mesh scratch swinging between small and large, three frames in flight: after
    /// the first large request no buffer is made again.
    #[test]
    fn swinging_requests_stop_making_buffers_once_the_largest_was_made() {
        let k = 64 << 10;
        let (mut free, mut largest, mut made) = (Vec::<usize>::new(), 0, 0);
        let mut in_flight: Vec<usize> = Vec::new();
        for frame in 0..60 {
            let asked = if frame % 3 == 0 { 40 * k } else { 3 * k };
            let buffer = match fitting(&free, asked) {
                Some(i) => free.swap_remove(i),
                None => {
                    let size = new_size(asked, largest);
                    largest = largest.max(size);
                    made += 1;
                    size
                }
            };
            in_flight.push(buffer);
            if in_flight.len() > 3 {
                free.push(in_flight.remove(0));
                if let Some(i) = dropped(&free) {
                    free.swap_remove(i);
                }
            }
        }
        assert!(made <= 5, "{made} buffers made");
    }
}

impl Device {
    fn counted(&self, raw: AccelerationStructure) -> Kept<AccelerationStructure> {
        let bytes = MTLAllocation::allocatedSize(&*raw);
        let mut with = self.0.count(
            |c| &c.memory_allocations,
            Some((|c| &c.acceleration_structure_memory, bytes)),
        );
        let kind = crate::gpu::memory::Kind::Blas;
        with.push(Box::new(crate::gpu::memory::Held::new(kind, bytes)));
        Kept::with(&self.0.list, raw, with)
    }

    fn acceleration_structure(
        &self,
        desc: &MTLAccelerationStructureDescriptor,
        label: Label<'_>,
    ) -> AccelerationStructure {
        let raw = &self.0.raw;
        let size = raw.accelerationStructureSizesWithDescriptor(desc);
        let out = raw.newAccelerationStructureWithSize(size.accelerationStructureSize);
        let out = out.expect("gpu: memory for an acceleration structure");
        if let Some(label) = label {
            out.setLabel(Some(&objc2_foundation::NSString::from_str(label)));
        }
        out.into()
    }

    pub fn create_blas(
        &self,
        desc: &crate::gpu::CreateBlasDescriptor<'_>,
        sizes: BlasGeometrySizeDescriptors,
    ) -> Blas {
        let BlasGeometrySizeDescriptors::Triangles { descriptors } = &sizes else {
            panic!("gpu: meshes are triangles");
        };
        let geometries = descriptors.iter().map(|size| Triangles {
            size,
            vertices: &self.0.zeros,
            vertices_at: 0,
            stride: size.vertex_format.size(),
            indices: &self.0.zeros,
            indices_at: 0,
        });
        let update = AccelerationStructureUpdateMode::PreferUpdate;
        objc2::rc::autoreleasepool(|_| {
            let sizes = mesh_descriptor(&geometries.collect::<Vec<_>>(), desc.flags);
            let raw = self.acceleration_structure(&sizes, desc.label);
            Blas(Arc::new(Mesh {
                raw: self.counted(raw),
                flags: desc.flags,
                refits: desc.update_mode == update
                    && desc
                        .flags
                        .contains(AccelerationStructureFlags::ALLOW_UPDATE),
                built: AtomicBool::new(false),
            }))
        })
    }

    pub fn create_tlas(&self, desc: &crate::gpu::CreateTlasDescriptor<'_>) -> Tlas {
        let count = desc.max_instances as usize;
        objc2::rc::autoreleasepool(|_| {
            let sizes = scene_descriptor(&self.0.zeros, count, desc.flags);
            let all = All {
                scene: Scene::new(self.acceleration_structure(&sizes, desc.label)).into(),
                instances: Mutex::new(vec![None; count]),
                flags: desc.flags,
            };
            Tlas(Kept::new(&self.0.list, all))
        })
    }
}

impl CommandEncoder {
    /// The meshes first, then the scene.
    pub fn build_acceleration_structures<'a>(
        &mut self,
        meshes: impl IntoIterator<Item = BlasBuildEntry<'a>>,
        scene: &Tlas,
    ) {
        objc2::rc::autoreleasepool(|_| {
            self.build_meshes(meshes.into_iter().collect());
            self.build_scene(scene);
        });
    }

    /// A build buffer from the device's `BuildMemory`, kept by this encoder until its command
    /// buffer has finished and given back then.
    fn lend(&mut self, size: usize, kind: Build) -> metal::Buffer {
        let home = self.shared().builds.clone();
        let buffer = home.take(&self.shared().raw, size, kind);
        self.keep(Lent {
            buffer: buffer.clone(),
            home,
            kind,
        });
        buffer
    }

    fn build_meshes(&mut self, meshes: Vec<BlasBuildEntry<'_>>) {
        if meshes.is_empty() {
            return;
        }
        let zeros = self.shared().zeros.clone();
        let mut scratch_size = 0;
        let mut builds = Vec::with_capacity(meshes.len());
        for BlasBuildEntry { blas, geometry } in &meshes {
            let BlasGeometries::TriangleGeometries(geometries) = geometry;
            let geometries: Vec<_> = geometries
                .iter()
                .map(|g| {
                    assert!(g.transform_buffer.is_none(), "gpu: no transforms of meshes");
                    let index = g.size.index_format.map_or(0, |format| index_type(format).1);
                    Triangles {
                        size: g.size,
                        vertices: g.vertex_buffer.raw(),
                        vertices_at: u64::from(g.first_vertex) * g.vertex_stride,
                        stride: g.vertex_stride,
                        indices: g.index_buffer.map_or(&zeros, |buffer| buffer.raw()),
                        indices_at: u64::from(g.first_index.unwrap_or(0)) * index,
                    }
                })
                .collect();
            let mesh = &*blas.0;
            let descriptor = mesh_descriptor(&geometries, mesh.flags);
            let sizes = self
                .shared()
                .raw
                .accelerationStructureSizesWithDescriptor(&descriptor);
            let refit = mesh.refits && mesh.built.swap(true, Relaxed);
            let size = if refit {
                sizes.refitScratchBufferSize
            } else {
                sizes.buildScratchBufferSize
            };
            crate::gpu::totals::count_builds(|b| {
                if refit {
                    b.meshes_refitted += 1;
                } else {
                    b.meshes_built += 1;
                }
            });
            builds.push((mesh, descriptor, refit, scratch_size));
            scratch_size += size.next_multiple_of(256);
        }
        // A part for each, so they can be built side by side.
        let scratch = self.lend(scratch_size, Build::MeshScratch);
        let encoder = self.raw().accelerationStructureCommandEncoder();
        let encoder = encoder.expect("gpu: an encoder to build with");
        for (mesh, descriptor, refit, at) in builds {
            if refit {
                unsafe {
                    encoder.refitAccelerationStructure_descriptor_destination_scratchBuffer_scratchBufferOffset(
                        &mesh.raw,
                        &descriptor,
                        Some(&mesh.raw),
                        Some(&scratch),
                        at,
                    )
                };
            } else {
                encoder.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(
                    &mesh.raw,
                    &descriptor,
                    &scratch,
                    at,
                );
            }
        }
        encoder.endEncoding();
    }

    /// In an encoder of its own: the scene's dependence on the meshes goes through
    /// numbers Metal does not follow, so it is told of them here.
    fn build_scene(&mut self, tlas: &Tlas) {
        let all = &*tlas.0;
        let instances = all.instances();
        let descriptors: Vec<_> = instances.iter().flatten().map(|i| i.descriptor()).collect();
        let size = std::mem::size_of_val(descriptors.as_slice());
        crate::gpu::totals::count_builds(|b| {
            b.scenes_built += 1;
            b.instances += descriptors.len() as u64;
        });
        let buffer = self.lend(size, Build::Instances);
        unsafe {
            let to = buffer.contents().as_ptr().cast::<u8>();
            std::ptr::copy_nonoverlapping(descriptors.as_ptr().cast::<u8>(), to, size);
        }
        let descriptor = scene_descriptor(&buffer, descriptors.len(), all.flags);
        let sizes = self
            .shared()
            .raw
            .accelerationStructureSizesWithDescriptor(&descriptor);
        let scratch = self.lend(sizes.buildScratchBufferSize, Build::SceneScratch);
        let encoder = self.raw().accelerationStructureCommandEncoder();
        let encoder = encoder.expect("gpu: an encoder to build with");
        // Once for each mesh, however many instances it has and wherever they are.
        let mut told = std::collections::HashSet::new();
        for instance in instances.iter().flatten() {
            if told.insert(Arc::as_ptr(&instance.blas.0)) {
                let mesh = ProtocolObject::from_ref(&**instance.blas.0.raw);
                encoder.useResource_usage(mesh, MTLResourceUsage::Read);
                crate::gpu::totals::count_builds(|b| b.residency_calls += 1);
            }
        }
        encoder.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(
            &all.scene.all,
            &descriptor,
            &scratch,
            0,
        );
        encoder.endEncoding();
        drop(instances);
    }
}
