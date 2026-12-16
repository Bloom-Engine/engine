//! A mesh's GPU buffers, made when the scene first prepares a node that shows
//! it, or before that by a loader (`models_async`): encoded on a loader thread,
//! uploaded within the loader's budget a frame, and handed to the node with its
//! attach, so the frame that shows the model uploads nothing for it.

use super::*;
use std::sync::atomic::Ordering::Relaxed;

/// A model mesh as it goes to the GPU, worked out without the renderer.
pub(crate) struct EncodedMesh {
    pub(crate) key: SceneGeometryKey,
    layout: VertexLayout,
    vertices: Vec<u8>,
}

impl EncodedMesh {
    pub(crate) fn of(mesh: &MeshData) -> Self {
        let whole = mesh.vertices.to_vertices();
        let layout = VertexLayout::for_store(&mesh.vertices);
        Self {
            key: scene_geometry_key(&whole, &mesh.indices),
            layout,
            vertices: layout.encode(&whole).into_owned(),
        }
    }

    /// The bytes its buffers upload.
    pub(crate) fn upload_bytes(&self, mesh: &MeshData) -> usize {
        self.vertices.len() + std::mem::size_of_val(&mesh.indices[..])
    }
}

/// Vertex and index buffers of one mesh.
#[derive(Clone)]
pub(crate) struct MeshBuffers {
    pub(super) vertex: gpu::Buffer,
    pub(super) index: gpu::Buffer,
    pub(super) layout: VertexLayout,
}

impl MeshBuffers {
    /// Buffers for a node's own geometry. With ray tracing the acceleration
    /// structure is built from them too; the software distance field reads them
    /// as storage on every device. `started`: when the work on this mesh began
    /// (for the hitch line).
    pub(super) fn for_node(
        started: crate::Instant,
        device: &gpu::Device,
        hw_rt: bool,
        layout: VertexLayout,
        vertices: &[u8],
        indices: &[u32],
    ) -> Self {
        let mut shared = gpu::BufferUsages::STORAGE;
        if hw_rt {
            shared |= gpu::BufferUsages::BLAS_INPUT;
        }
        let buffers = Self {
            vertex: device.create_buffer_init(&gpu::util::BufferInitDescriptor {
                label: Some("scene_shared_vb"),
                contents: vertices,
                usage: gpu::BufferUsages::VERTEX | shared,
            }),
            index: device.create_buffer_init(&gpu::util::BufferInitDescriptor {
                label: Some("scene_shared_ib"),
                contents: bytemuck::cast_slice(indices),
                usage: gpu::BufferUsages::INDEX | shared,
            }),
            layout,
        };
        let bytes = vertices.len() + std::mem::size_of_val(indices);
        PREPARE_DETAIL[0].fetch_add(1, Relaxed);
        PREPARE_DETAIL[1].fetch_add(bytes as u64, Relaxed);
        PREPARE_DETAIL[2].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        buffers
    }

    /// Buffers for a reduced-detail level, which is only drawn.
    pub(super) fn for_lod(
        device: &gpu::Device,
        layout: VertexLayout,
        vertices: &[u8],
        indices: &[u32],
    ) -> Self {
        Self {
            vertex: device.create_buffer_init(&gpu::util::BufferInitDescriptor {
                label: Some("scene_shared_lod_vb"),
                contents: vertices,
                usage: gpu::BufferUsages::VERTEX,
            }),
            index: device.create_buffer_init(&gpu::util::BufferInitDescriptor {
                label: Some("scene_shared_lod_ib"),
                contents: bytemuck::cast_slice(indices),
                usage: gpu::BufferUsages::INDEX,
            }),
            layout,
        }
    }
}

/// The geometry's slice of the GPU-driven arena, held once more; uploaded when
/// no node has it yet. `None`: the arena is full.
pub(super) fn hold_arena_slice<'v>(
    cache: &mut HashMap<SceneGeometryKey, SharedSceneGeometry>,
    gpu_driven: &mut crate::renderer::gpu_driven::GpuDrivenRenderer,
    device: &gpu::Device,
    queue: &gpu::Queue,
    key: SceneGeometryKey,
    vertices: impl FnOnce() -> std::borrow::Cow<'v, [Vertex3D]>,
    indices: &[u32],
) -> Option<GeometrySlice> {
    if let Some(cached) = cache.get_mut(&key) {
        cached.references = cached.references.saturating_add(1);
        return Some(cached.slice);
    }
    let started = crate::Instant::now();
    // whole vertices only for the upload itself
    let slice = gpu_driven.upload_static(device, queue, &vertices(), indices);
    PREPARE_DETAIL[5].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    let slice = slice?;
    let references = 1;
    cache.insert(key, SharedSceneGeometry { slice, references });
    Some(slice)
}

impl SceneGraph {
    /// Whether the next prepare gives `node` GPU geometry (it is shown or warm).
    pub(crate) fn prepares_node(&self, node: f64) -> bool {
        self.nodes.get(node).is_some_and(|n| n.visible || n.warm)
    }

    /// Whether a node holds the buffers of this geometry already.
    pub(crate) fn holds_geometry(&self, key: SceneGeometryKey) -> bool {
        self.shared_gpu_resources.contains_key(&key)
    }

    /// Make a loading mesh's buffers; `lod`: for a reduced-detail level.
    pub(crate) fn make_mesh_buffers(
        &self,
        device: &gpu::Device,
        mesh: &MeshData,
        encoded: &EncodedMesh,
        lod: bool,
    ) -> MeshBuffers {
        let (layout, vertices) = (encoded.layout, &encoded.vertices[..]);
        if lod {
            MeshBuffers::for_lod(device, layout, vertices, &mesh.indices)
        } else {
            let started = crate::Instant::now();
            MeshBuffers::for_node(
                started,
                device,
                self.hw_rt_enabled,
                layout,
                vertices,
                &mesh.indices,
            )
        }
    }

    /// `node` was just attached the mesh of `key`: it holds `buffers` (or the
    /// ones another node has for the same geometry), and its next prepare finds
    /// them instead of making its own. They go with their last holder, as any.
    pub(crate) fn give_mesh_buffers(
        &mut self,
        node: f64,
        key: SceneGeometryKey,
        buffers: &MeshBuffers,
    ) {
        // (a hidden node holds nothing until it shows)
        if !self.prepares_node(node) {
            return;
        }
        let Some(node) = self.nodes.get_mut(node) else {
            return;
        };
        if node.gpu_resource_key == Some(key) {
            return;
        }
        if let Some(old_key) = node.gpu_resource_key.take() {
            release_scene_gpu_resources(&mut self.shared_gpu_resources, old_key);
        }
        let held =
            self.shared_gpu_resources
                .entry(key)
                .or_insert_with(|| SharedSceneGpuResources {
                    vertex: buffers.vertex.clone(),
                    layout: buffers.layout,
                    index: buffers.index.clone(),
                    blas: None,
                    blas_ready: false,
                    mesh_sdf: None,
                    mesh_sdf_view: None,
                    mesh_hash: None,
                    references: 0,
                });
        held.references = held.references.saturating_add(1);
        node.gpu_resource_key = Some(key);
        // the node is marked changed by the attach: prepare takes the rest
        // (the acceleration structure among it) before anything draws it
        node.gpu_vb = Some(held.vertex.clone());
        node.gpu_vb_layout = held.layout;
        node.gpu_ib = Some(held.index.clone());
        node.gpu_vertex_count = key.vertex_count;
        node.gpu_index_count = key.index_count;
        node.blas = None;
        node.blas_ready = false;
        node.mesh_sdf = None;
        node.mesh_sdf_view = None;
        node.mesh_hash = None;
    }

    /// The buffers of `mesh` as a reduced-detail level, for every node that
    /// shows it as one.
    pub(crate) fn note_lod_buffers(&mut self, mesh: &Arc<MeshData>, buffers: MeshBuffers) {
        self.shared_mesh_cache.note_lod_buffers(mesh, buffers);
    }
}

#[cfg(test)]
impl SceneGraph {
    /// How many nodes hold the geometry `node` holds, and whether it has an
    /// acceleration structure.
    pub(crate) fn geometry_held_for_test(&self, node: f64) -> Option<(u32, bool)> {
        let key = self.nodes.get(node)?.gpu_resource_key?;
        let held = &self.shared_gpu_resources[&key];
        Some((held.references, held.blas.is_some()))
    }

    pub(crate) fn vertex_buffer_for_test(&self, node: f64) -> Option<gpu::Buffer> {
        self.nodes.get(node)?.gpu_vb.clone()
    }

    pub(crate) fn shared_geometries_for_test(&self) -> usize {
        self.shared_gpu_resources.len()
    }
}
