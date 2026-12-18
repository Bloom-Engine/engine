//! Static model geometry that lives on the GPU alone (`setModelCpuGeometry(false)`).
//!
//! A loaded model keeps its vertices and indices on the CPU beside the GPU's: some 60 bytes a vertex
//! of a static mesh, 810 MB for a level of 15 million vertices. They are there for picking, the
//! software light field, the path tracer, cutting a box out of a node, and to fill buffers that are
//! made later. A game that uses none of the first four can say so before it loads: an import then
//! gives each static mesh its buffers at once, keeps what is asked of a mesh without reading it
//! (counts, bounds, averages: `GpuOnlyGeometry`), and drops the rest, one mesh at a time. Scene nodes,
//! reduced levels and cached models (`drawModel`) all draw from that one pair of buffers.
//!
//! It stays as it was for skinned and morphed meshes (they are read on the CPU), meshes a game makes
//! itself, the tiles of a streamed world, cooked scenes, and on the web. On a device without ray
//! queries the renderer also leaves out its own bind-pose copy of each skinned mesh that is not
//! morphed, which only the ray scene and a skin profile registered later read
//! (renderer/mod.rs, `keep_cpu_copy`).

use super::{MeshData, ModelData};
use crate::gpu::{self, util::DeviceExt, BufferUsages};
use crate::renderer::{IndexBuffer, Renderer, VertexLayout};
use crate::scene::SceneGeometryKey;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::Arc;

static KEPT: AtomicBool = AtomicBool::new(true);

/// Whether models loaded from now on keep their static geometry on the CPU (the default).
pub fn set_cpu_geometry_kept(kept: bool) {
    KEPT.store(kept, Relaxed);
}

/// Whether models loaded now keep their geometry on the CPU (`set_cpu_geometry_kept`).
pub fn cpu_geometry_kept() -> bool {
    KEPT.load(Relaxed)
}

/// The buffers of a static mesh, and what is asked of its vertices without reading them.
#[derive(Debug)]
pub struct GpuOnlyGeometry {
    pub(crate) vertex: gpu::Buffer,
    pub(crate) index: IndexBuffer,
    pub(crate) layout: VertexLayout,
    pub(crate) key: SceneGeometryKey,
    pub(crate) vertex_count: usize,
    pub(crate) index_count: usize,
    pub(crate) bounds: ([f32; 3], [f32; 3]),
    pub(crate) normal_sum: [f32; 3],
    pub(crate) color_sum: ([f32; 3], f32),
    pub(crate) uv_density: f32,
}

impl MeshData {
    /// Indices the mesh draws with, wherever they are.
    pub fn index_count(&self) -> usize {
        self.gpu_only()
            .map_or(self.indices.len(), |geometry| geometry.index_count)
    }

    pub(crate) fn gpu_only(&self) -> Option<&Arc<GpuOnlyGeometry>> {
        self.vertices.gpu_only()
    }

    /// Whether `release` would take the mesh's CPU geometry.
    pub(crate) fn releasable(&self) -> bool {
        #[cfg(feature = "models3d")]
        if self.vertices.cor.is_some() {
            return false;
        }
        !KEPT.load(Relaxed)
            && self.gpu_only().is_none()
            && !self.vertices.is_empty()
            && !self.indices.is_empty()
            && self.morph.is_none()
            && !self.vertices.any_skin()
    }

    /// Make the mesh's buffers and drop its vertices and indices, if the game asked for that and
    /// the mesh is static.
    pub(crate) fn release(&mut self, renderer: &Renderer) {
        if !self.releasable() {
            return;
        }
        self.upload_rigid(renderer);
    }

    pub(crate) fn upload_rigid(&mut self, renderer: &Renderer) {
        let (device, queue) = (&renderer.device, &renderer.queue);
        crate::upload_gate::relieve(device, queue);
        // Every use a scene node's own buffers have (`SceneGraph::prepare`).
        let mut usage = BufferUsages::STORAGE;
        if renderer.hw_rt_enabled {
            usage |= BufferUsages::BLAS_INPUT;
        }
        let whole = self.vertices.to_vertices();
        let layout = VertexLayout::for_store(&self.vertices);
        let geometry = GpuOnlyGeometry {
            vertex: device.create_buffer_init(&gpu::util::BufferInitDescriptor {
                label: Some("model_gpu_only_vb"),
                contents: &layout.encode(&whole),
                usage: usage | BufferUsages::VERTEX,
            }),
            index: IndexBuffer::new(device, "model_gpu_only_ib", &self.indices, usage),
            layout,
            key: crate::scene::SceneGraph::geometry_key_of(&whole, &self.indices),
            vertex_count: whole.len(),
            index_count: self.indices.len(),
            bounds: self.vertices.bounds(),
            normal_sum: self.vertices.normal_sum(),
            color_sum: self.vertices.color_sum(),
            uv_density: crate::renderer::texture_streaming::uv_density(&whole, &self.indices),
        };
        let external = self.vertices.external_buffers.take();
        self.vertices = super::VertexStore::on_gpu(Arc::new(geometry));
        self.vertices.external_buffers = external;
        self.indices = Vec::new();
    }
}

impl ModelData {
    /// `MeshData::release` on every mesh of a model whose import is complete.
    /// (`pub`: `define_core_ffi` expands a call to it in the platform crates.)
    pub fn release_cpu_geometry(&mut self, renderer: &Renderer) {
        if !KEPT.load(Relaxed) {
            self.map_meshes(|mesh| mesh.release(renderer));
        }
    }
}

/// `what` wants to read geometry that is on the GPU alone: say so, once for each.
pub fn warn_gone(what: &'static str) {
    static SAID: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if !said.contains(&what) {
        said.push(what);
        crate::ffi::log_error(&format!(
            "bloom: {what} passes over model geometry that is on the GPU only: the game called \
             setModelCpuGeometry(false) before loading it"
        ));
    }
}
