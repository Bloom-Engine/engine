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
//! Skinned and morphed meshes have a switch of their own (`setModelSkinnedCpuGeometry(false)`,
//! models_gpu_only_skinned.rs). It stays as it was for them without that, for meshes a game makes
//! itself, the tiles of a streamed world, cooked scenes, and on the web. On a device without ray
//! queries the renderer also leaves out its own bind-pose copy of each skinned mesh that is not
//! morphed, which only the ray scene and a skin profile registered later read
//! (renderer/mod.rs, `keep_cpu_copy`).
//!
//! A skinned model's rigid parts follow this switch. The ray scene reads them as it reads the figure, so
//! on a device with ray queries their buffers have the figure's layout (`prepare_static`).

use super::{MeshData, ModelData};
use crate::gpu::{self, util::DeviceExt, BufferUsages};
#[cfg(feature = "models3d")]
use crate::renderer::PreparedFigure;
use crate::renderer::{FigureGeometry, IndexBuffer, Renderer, VertexLayout};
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

/// The buffers of a mesh, and what is asked of its vertices without reading them.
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
    /// For a mesh of a skinned model, in the 96-byte layout: what the renderer asks of it.
    pub(crate) figure: Option<Box<FigureGeometry>>,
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
    /// the mesh is static. `figure`: it is a rigid part of a skinned model.
    pub(crate) fn release(&mut self, renderer: &Renderer, figure: bool) {
        if !self.releasable() {
            return;
        }
        let prepared = self.prepare_static(figure, renderer.hw_rt_enabled);
        self.upload_prepared(renderer, prepared);
    }

    /// The CPU half of `release`: the encoded vertices, the geometry key and the sums the scene
    /// reads. Runs anywhere (a loader thread), so the frame that makes the buffers only copies bytes
    /// (`upload_prepared`). The ray scene copies a figure's parts from their buffers, in the
    /// figure's layout (96 bytes a vertex, not 40), so with ray queries a rigid part has it too.
    pub(crate) fn prepare_static(&self, figure: bool, ray_queries: bool) -> PreparedRigid {
        self.prepare(figure && ray_queries)
    }

    /// `figure`: for the renderer, as a mesh of a skinned model.
    pub(super) fn prepare(&self, figure: bool) -> PreparedRigid {
        #[cfg_attr(not(feature = "models3d"), allow(unused_mut))]
        let mut whole = self.vertices.to_vertices();
        let key = crate::scene::SceneGraph::geometry_key_of(&whole, &self.indices);
        #[cfg(feature = "models3d")]
        let prepared_figure = figure.then(|| PreparedFigure::new(self, &mut whole));
        let layout = if figure {
            VertexLayout::Full96
        } else {
            VertexLayout::for_store(&self.vertices)
        };
        PreparedRigid {
            #[cfg(feature = "models3d")]
            skinned_switch: false,
            #[cfg(feature = "models3d")]
            figure: prepared_figure,
            bytes: layout.encode(&whole).into_owned(),
            layout,
            key,
            vertex_count: whole.len(),
            bounds: self.vertices.bounds(),
            normal_sum: self.vertices.normal_sum(),
            color_sum: self.vertices.color_sum(),
            uv_density: crate::renderer::texture_streaming::uv_density(&whole, &self.indices),
        }
    }

    /// Make the buffers of `prepare_static` and drop the CPU geometry.
    pub(crate) fn upload_prepared(&mut self, renderer: &Renderer, prepared: PreparedRigid) {
        let (device, queue) = (&renderer.device, &renderer.queue);
        crate::upload_gate::relieve(device, queue);
        let mut usage = BufferUsages::STORAGE;
        if renderer.hw_rt_enabled {
            usage |= BufferUsages::BLAS_INPUT;
        }
        #[cfg(feature = "models3d")]
        let figure = prepared
            .figure
            .map(|figure| Box::new(figure.upload(renderer, self)));
        #[cfg(not(feature = "models3d"))]
        let figure: Option<Box<FigureGeometry>> = None;
        // The ray scene copies a figure's buffers into its own, where indices are 32 bits wide.
        let ray_source = figure.is_some() && renderer.hw_rt_enabled;
        if ray_source {
            usage |= BufferUsages::COPY_SRC;
        }
        let index = if ray_source {
            IndexBuffer::wide(device.create_buffer_init(&gpu::util::BufferInitDescriptor {
                label: Some("model_gpu_only_ib"),
                contents: bytemuck::cast_slice(&self.indices),
                usage: usage | BufferUsages::INDEX,
            }))
        } else {
            IndexBuffer::new(device, "model_gpu_only_ib", &self.indices, usage)
        };
        let geometry = GpuOnlyGeometry {
            vertex: device.create_buffer_init(&gpu::util::BufferInitDescriptor {
                label: Some("model_gpu_only_vb"),
                contents: &prepared.bytes,
                usage: usage | BufferUsages::VERTEX,
            }),
            index,
            layout: prepared.layout,
            key: prepared.key,
            vertex_count: prepared.vertex_count,
            index_count: self.indices.len(),
            bounds: prepared.bounds,
            normal_sum: prepared.normal_sum,
            color_sum: prepared.color_sum,
            uv_density: prepared.uv_density,
            figure,
        };
        let store = std::mem::take(&mut self.vertices);
        self.vertices = store.moved_to_gpu(Arc::new(geometry));
        self.indices = Vec::new();
        if let Some(targets) = self.morph.take() {
            self.morph = Some(Arc::new(targets.without_deltas()));
        }
    }
}

/// A mesh's GPU-only geometry, made ready off the frame (`prepare_static`, `prepare_skinned`).
pub(crate) struct PreparedRigid {
    /// `setModelSkinnedCpuGeometry(false)` asked for it, not `setModelCpuGeometry(false)`.
    #[cfg(feature = "models3d")]
    pub(crate) skinned_switch: bool,
    /// For a mesh of a skinned model.
    #[cfg(feature = "models3d")]
    pub(super) figure: Option<PreparedFigure>,
    bytes: Vec<u8>,
    layout: VertexLayout,
    pub(crate) key: SceneGeometryKey,
    vertex_count: usize,
    bounds: ([f32; 3], [f32; 3]),
    normal_sum: [f32; 3],
    color_sum: ([f32; 3], f32),
    uv_density: f32,
}

impl ModelData {
    /// `MeshData::release` on every mesh of a model whose import is complete.
    /// (`pub`: `define_core_ffi` expands a call to it in the platform crates.)
    pub fn release_cpu_geometry(&mut self, renderer: &Renderer) {
        #[cfg(feature = "models3d")]
        self.release_skinned(renderer);
        if !KEPT.load(Relaxed) {
            #[cfg(feature = "models3d")]
            let figure = self.is_figure();
            #[cfg(not(feature = "models3d"))]
            let figure = false;
            self.map_meshes(|mesh| mesh.release(renderer, figure));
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
             setModelCpuGeometry(false) or setModelSkinnedCpuGeometry(false) before loading it"
        ));
    }
}

/// Log `line`, once however often it is said.
#[cfg(feature = "models3d")]
pub(super) fn say_once(line: &'static str) {
    static SAID: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if !said.contains(&line) {
        said.push(line);
        crate::ffi::log_error(line);
    }
}
