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
    usage_for(flags, hints())
}

/// Whether Metal takes the newer usage hints: `PreferFastIntersection` and `MinimizeMemory`
/// (`MTLAccelerationStructure.h`: macOS 26, iOS 26; not listed for tvOS or visionOS, so not
/// asked there). `BGPU_MEASURE_AS_HINTS=0` leaves them off, for comparing with and without.
fn hints() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        objc2::available!(macos = 26.0, ios = 26.0)
            && crate::gpu::measure::var("AS_HINTS").map_or(true, |v| v.trim() != "0")
    })
}

/// The flags as Metal's usage. Before the newer hints, the trace and memory preferences had no
/// usage to go to and were dropped, as wgpu-hal's Metal still drops them.
fn usage_for(flags: AccelerationStructureFlags, hints: bool) -> MTLAccelerationStructureUsage {
    let mut usage = MTLAccelerationStructureUsage::None;
    if flags.contains(AccelerationStructureFlags::ALLOW_UPDATE) {
        usage |= MTLAccelerationStructureUsage::Refit;
    }
    if flags.contains(AccelerationStructureFlags::PREFER_FAST_BUILD) {
        usage |= MTLAccelerationStructureUsage::PreferFastBuild;
    }
    if hints && flags.contains(AccelerationStructureFlags::PREFER_FAST_TRACE) {
        usage |= MTLAccelerationStructureUsage::PreferFastIntersection;
    }
    if hints && flags.contains(AccelerationStructureFlags::LOW_MEMORY) {
        usage |= MTLAccelerationStructureUsage::MinimizeMemory;
    }
    usage
}

#[cfg(test)]
mod usage_tests {
    use super::*;

    #[test]
    fn the_trace_and_memory_preferences_become_usage_hints_where_metal_has_them() {
        let trace = AccelerationStructureFlags::PREFER_FAST_TRACE;
        let low = AccelerationStructureFlags::LOW_MEMORY;
        let fast = MTLAccelerationStructureUsage::PreferFastIntersection;
        let small = MTLAccelerationStructureUsage::MinimizeMemory;
        assert!(usage_for(trace, true).contains(fast));
        assert!(usage_for(low, true).contains(small));
        assert_eq!(
            usage_for(trace | low, false),
            MTLAccelerationStructureUsage::None
        );
        // The others as before, with or without.
        let update = AccelerationStructureFlags::ALLOW_UPDATE;
        let build = AccelerationStructureFlags::PREFER_FAST_BUILD;
        for hints in [false, true] {
            assert!(usage_for(update, hints).contains(MTLAccelerationStructureUsage::Refit));
            assert!(
                usage_for(build, hints).contains(MTLAccelerationStructureUsage::PreferFastBuild)
            );
        }
    }

    /// The descriptor a mesh is built from carries the hint on a system that has it (no device
    /// needed to make a descriptor).
    #[test]
    fn a_fast_trace_mesh_descriptor_asks_metal_for_fast_intersection() {
        let out = MTLPrimitiveAccelerationStructureDescriptor::new().into_super();
        out.setUsage(usage(AccelerationStructureFlags::PREFER_FAST_TRACE));
        let asked = out
            .usage()
            .contains(MTLAccelerationStructureUsage::PreferFastIntersection);
        assert_eq!(asked, hints(), "hints {}", hints());
        if !hints() {
            println!("this system has no newer usage hints: only the off case was checked");
        }
    }
}

/// Memory to build acceleration structures in, kept between builds (issue 375): a scratch or
/// instance buffer goes back here when the command buffer that used it has finished (the
/// encoder keeps it until then), and the next build takes the smallest one that is big enough
/// instead of making a new buffer every frame.
#[derive(Default)]
pub struct BuildMemory {
    private: Mutex<Vec<metal::Buffer>>,
    shared: Mutex<Vec<metal::Buffer>>,
}

/// Buffers of each kind kept when none is in use; past this the smallest goes.
const KEPT: usize = 8;

impl BuildMemory {
    fn list(&self, shared: bool) -> std::sync::MutexGuard<'_, Vec<metal::Buffer>> {
        let list = if shared { &self.shared } else { &self.private };
        list.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A buffer of at least `size` bytes: a kept one, or a new one a quarter bigger (rounded to
    /// 64 KiB), so a scene that grows a little does not make a new one every frame.
    fn take(&self, device: &metal::Device, size: usize, shared: bool) -> metal::Buffer {
        let size = size.max(16);
        {
            let mut list = self.list(shared);
            let fits = list
                .iter()
                .enumerate()
                .filter(|(_, b)| b.length() >= size)
                .min_by_key(|(_, b)| b.length())
                .map(|(i, _)| i);
            if let Some(i) = fits {
                return list.swap_remove(i);
            }
        }
        let size = (size + size / 4).next_multiple_of(64 << 10);
        crate::gpu::totals::count_builds(|b| {
            b.buffers_made += 1;
            b.bytes_made += size as u64;
        });
        let options = if shared {
            MTLResourceOptions::StorageModeShared
        } else {
            MTLResourceOptions::StorageModePrivate
        };
        let buffer = device.newBufferWithLength_options(size, options);
        buffer.expect("gpu: memory to build in").into()
    }
}

/// A build buffer lent to one command buffer: back to its `BuildMemory` when dropped, which is
/// when that command buffer has finished.
struct Lent {
    buffer: metal::Buffer,
    home: Arc<BuildMemory>,
    shared: bool,
}

impl Drop for Lent {
    fn drop(&mut self) {
        let mut list = self.home.list(self.shared);
        list.push(self.buffer.clone());
        if list.len() > KEPT {
            if let Some(i) = (0..list.len()).min_by_key(|&i| list[i].length()) {
                list.swap_remove(i);
            }
        }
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
        // Without the feature Metal may throw an Objective-C exception here (a device that
        // does not support ray tracing, such as a virtual machine's GPU), which Rust cannot
        // catch: the program aborts. A plain panic, as on Vulkan and D3D12, names the cause.
        assert!(
            self.0
                .features
                .contains(crate::gpu::Features::EXPERIMENTAL_RAY_QUERY),
            "gpu: an acceleration structure {label:?} on a device made without EXPERIMENTAL_RAY_QUERY"
        );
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
        let BlasGeometrySizeDescriptors::Triangles { descriptors } = &sizes;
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
                scene: Scene::new(
                    self.acceleration_structure(&sizes, desc.label),
                    &self.0.raw,
                    &self.0.commands,
                    &self.0.list,
                )
                .into(),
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
        // A destroyed or invalid vertex or index buffer: the build is not recorded
        // (`DeviceErrors::uses`).
        let meshes: Vec<_> = meshes.into_iter().collect();
        for BlasBuildEntry { geometry, .. } in &meshes {
            let BlasGeometries::TriangleGeometries(geometries) = geometry;
            for g in geometries.iter() {
                for buffer in std::iter::once(g.vertex_buffer).chain(g.index_buffer) {
                    if !self.named(buffer.life(), || buffer.name()) {
                        return;
                    }
                }
            }
        }
        objc2::rc::autoreleasepool(|_| {
            self.build_meshes(meshes);
            self.build_scene(scene);
        });
    }

    /// A build buffer from the device's `BuildMemory`, kept by this encoder until its command
    /// buffer has finished and given back then.
    fn lend(&mut self, size: usize, shared: bool) -> metal::Buffer {
        let home = self.shared().builds.clone();
        let buffer = home.take(&self.shared().raw, size, shared);
        self.keep(Lent {
            buffer: buffer.clone(),
            home,
            shared,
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
        let scratch = self.lend(scratch_size, false);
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
        let buffer = self.lend(size, true);
        unsafe {
            let to = buffer.contents().as_ptr().cast::<u8>();
            std::ptr::copy_nonoverlapping(descriptors.as_ptr().cast::<u8>(), to, size);
        }
        let descriptor = scene_descriptor(&buffer, descriptors.len(), all.flags);
        let sizes = self
            .shared()
            .raw
            .accelerationStructureSizesWithDescriptor(&descriptor);
        let scratch = self.lend(sizes.buildScratchBufferSize, false);
        let encoder = self.raw().accelerationStructureCommandEncoder();
        let encoder = encoder.expect("gpu: an encoder to build with");
        // The meshes the scene is built over, named here once each, however many instances a
        // mesh has and wherever they are: also with a residency set (scene.rs), which keeps them
        // resident for the traces but does not stand in for this. Without the names, the build
        // over meshes built or refitted just before it gave one of two scenes, render by render
        // (issue 428); neither committing and requesting the set's residency nor a fence after
        // the mesh builds was enough.
        let scene = &all.scene;
        scene.commit();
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::{
        CommandEncoderDescriptor, CreateBlasDescriptor, CreateTlasDescriptor, PollType,
        VertexFormat,
    };

    /// A device with ray queries: None where there is no Metal device, Some(None) where the
    /// device cannot trace rays (a CI runner's virtual GPU), which is said and skipped.
    fn device() -> Option<Option<(Device, super::super::Queue)>> {
        let instance = crate::gpu::Instance::new(crate::gpu::InstanceDescriptor {
            backends: crate::gpu::Backends::all(),
            ..crate::gpu::InstanceDescriptor::new_without_display_handle_from_env()
        });
        let adapter = pollster::block_on(
            instance.request_adapter(&crate::gpu::RequestAdapterOptions::default()),
        )
        .ok()?;
        let rays = crate::gpu::Features::EXPERIMENTAL_RAY_QUERY;
        if !adapter.features().contains(rays) {
            eprintln!("skip: {} cannot trace rays", adapter.get_info().name);
            return Some(None);
        }
        let desc = crate::gpu::DeviceDescriptor {
            required_features: rays,
            ..Default::default()
        };
        Some(Some(
            pollster::block_on(adapter.request_device(&desc)).ok()?,
        ))
    }

    /// A macOS CI runner has a Metal device: there, finding none fails rather than passes.
    fn no_device() {
        assert!(
            std::env::var_os("CI").is_none() || !cfg!(target_os = "macos"),
            "PROVED NOTHING: no Metal device on a macOS CI runner"
        );
        eprintln!("PROVED NOTHING: no Metal device");
    }

    fn mesh(device: &Device) -> Blas {
        let size = BlasTriangleGeometrySizeDescriptor {
            vertex_format: VertexFormat::Float32x3,
            vertex_count: 3,
            index_format: None,
            index_count: None,
            flags: AccelerationStructureGeometryFlags::OPAQUE,
        };
        device.create_blas(
            &CreateBlasDescriptor {
                label: Some("one triangle"),
                flags: AccelerationStructureFlags::PREFER_FAST_TRACE,
                update_mode: AccelerationStructureUpdateMode::Build,
            },
            BlasGeometrySizeDescriptors::Triangles {
                descriptors: vec![size],
            },
        )
    }

    /// Without EXPERIMENTAL_RAY_QUERY an acceleration structure is a Rust panic that names the
    /// feature, before Metal is asked (a device that cannot trace rays throws an Objective-C
    /// exception there, which aborts the program).
    #[test]
    #[should_panic(expected = "EXPERIMENTAL_RAY_QUERY")]
    fn an_acceleration_structure_needs_the_feature() {
        let instance = crate::gpu::Instance::new(crate::gpu::InstanceDescriptor {
            backends: crate::gpu::Backends::all(),
            ..crate::gpu::InstanceDescriptor::new_without_display_handle_from_env()
        });
        let found = pollster::block_on(
            instance.request_adapter(&crate::gpu::RequestAdapterOptions::default()),
        )
        .ok()
        .and_then(|adapter| pollster::block_on(adapter.request_device(&Default::default())).ok());
        let Some((device, _queue)) = found else {
            no_device();
            panic!("EXPERIMENTAL_RAY_QUERY: no device, nothing to check");
        };
        mesh(&device);
    }

    const IDENTITY: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];

    /// Three instances of two meshes, traced in four compute passes of one command buffer. With
    /// a residency set no pass names a mesh and the set holds the two; on the old path each pass
    /// names each mesh once. A mesh that leaves the scene stays in the set until the commands
    /// submitted after it left are done.
    #[test]
    fn a_frame_names_the_scene_meshes_once() {
        let Some(found) = device() else {
            return no_device();
        };
        let Some((device, queue)) = found else {
            return;
        };
        let (a, b) = (mesh(&device), mesh(&device));
        let mut tlas = device.create_tlas(&CreateTlasDescriptor {
            label: Some("scene"),
            max_instances: 4,
            flags: AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: AccelerationStructureUpdateMode::Build,
        });
        tlas.set(0, Some(TlasInstance::new(&a, IDENTITY, 0, 0xff)));
        tlas.set(1, Some(TlasInstance::new(&a, IDENTITY, 1, 0xff)));
        tlas.set(2, Some(TlasInstance::new(&b, IDENTITY, 2, 0xff)));
        let scene = tlas.scene().clone();
        let commands = device.0.commands.commandBuffer().expect("a command buffer");
        for _ in 0..4 {
            let encoder = commands.computeCommandEncoder().expect("a compute encoder");
            scene.reside(&encoder);
            encoder.endEncoding();
        }
        commands.commit();
        commands.waitUntilCompleted();
        let named = scene.named.load(Relaxed);
        if scene.names_meshes() {
            eprintln!("no residency sets here: the old path");
            assert_eq!(named, 4 * 2, "each pass names each mesh once");
            return;
        }
        assert_eq!(named, 0, "no pass names a mesh");
        assert_eq!(scene.in_set(), 2, "the set holds each mesh once");

        // b leaves; a leaves one of its two slots and stays.
        tlas.set(2, None);
        tlas.set(1, None);
        assert_eq!(
            scene.in_set(),
            2,
            "b stays until what was submitted after is done"
        );
        let encoder = device.create_command_encoder(&CommandEncoderDescriptor { label: None });
        let index = queue.submit([encoder.finish()]);
        let wait = PollType::Wait {
            submission_index: Some(index),
            timeout: None,
        };
        device.poll(wait).expect("poll");
        assert_eq!(scene.in_set(), 1, "b left the set; a stays");

        // A mesh that leaves and comes back before the next submission stays in the set.
        tlas.set(0, None);
        tlas.set(0, Some(TlasInstance::new(&a, IDENTITY, 0, 0xff)));
        let encoder = device.create_command_encoder(&CommandEncoderDescriptor { label: None });
        let index = queue.submit([encoder.finish()]);
        device
            .poll(PollType::Wait {
                submission_index: Some(index),
                timeout: None,
            })
            .expect("poll");
        assert_eq!(scene.in_set(), 1, "a came back and stayed");
    }
}
