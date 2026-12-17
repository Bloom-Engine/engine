//! A scene node's vertices, read without copying the shared primitive's
//! compact store (models_vertex_store.rs) where a count, a position or a sum
//! is enough.

use super::{MeshData, SceneNode};
use crate::renderer::{Vertex3D, VertexLayout};

impl SceneNode {
    /// Read the node's effective local vertex payload. Imported geometry may
    /// be backed by an immutable shared model primitive.
    ///
    /// Whole vertices: borrowed for geometry the node owns, rebuilt from the
    /// compact store for a shared model primitive. Counts, positions and
    /// normals have their own accessors that never rebuild.
    pub fn vertices(&self) -> std::borrow::Cow<'_, [Vertex3D]> {
        match self.shared_model_mesh.as_ref() {
            Some(mesh) => std::borrow::Cow::Owned(mesh.vertices.to_vertices()),
            None => std::borrow::Cow::Borrowed(self.vertices.as_slice()),
        }
    }

    /// An address that stays the same while the node shows the same
    /// geometry: the shared primitive's, or the node's own vertices'.
    pub(crate) fn geometry_identity(&self) -> usize {
        match self.shared_model_mesh.as_ref() {
            Some(mesh) => std::sync::Arc::as_ptr(mesh) as usize,
            None => self.vertices.as_ptr() as usize,
        }
    }

    /// The format the node's vertices go to the GPU in (vertex_formats.rs).
    pub(crate) fn vertex_layout(&self) -> VertexLayout {
        match self.shared_model_mesh.as_ref() {
            Some(mesh) => VertexLayout::for_store(&mesh.vertices),
            None => VertexLayout::for_vertices(&self.vertices),
        }
    }

    pub fn vertex_count(&self) -> usize {
        self.shared_model_mesh
            .as_ref()
            .map_or(self.vertices.len(), |mesh| mesh.vertices.len())
    }

    /// Indices the node draws with, wherever they are.
    pub fn index_count(&self) -> usize {
        self.shared_model_mesh
            .as_ref()
            .map_or(self.indices.len(), |mesh| mesh.index_count())
    }

    /// The buffers of geometry that is on the GPU alone (models_gpu_only.rs): nothing here can
    /// read its vertices or indices.
    pub(crate) fn gpu_only(&self) -> Option<&std::sync::Arc<crate::models::GpuOnlyGeometry>> {
        self.shared_model_mesh
            .as_ref()
            .and_then(|mesh| mesh.gpu_only())
    }

    /// Whether the vertices and indices can be read. If not, says once that `what` goes without.
    pub fn readable(&self, what: &'static str) -> bool {
        let gone = self.gpu_only().is_some();
        if gone {
            crate::models::warn_gone(what);
        }
        !gone
    }

    /// The model meshes the node shows: its own and its reduced levels'.
    pub(crate) fn shared_meshes(&self) -> impl Iterator<Item = &std::sync::Arc<MeshData>> {
        let levels = self.lods.iter().filter_map(|level| level.shared.as_ref());
        self.shared_model_mesh.iter().chain(levels)
    }

    /// Whether any vertex hangs on a joint.
    pub(crate) fn any_skin(&self) -> bool {
        match self.shared_model_mesh.as_ref() {
            Some(mesh) => mesh.vertices.any_skin(),
            None => (self.vertices.iter()).any(|v| v.weights.iter().sum::<f32>() > 0.01),
        }
    }

    /// Vertex `i` whole.
    pub fn vertex(&self, i: usize) -> Vertex3D {
        match self.shared_model_mesh.as_ref() {
            Some(mesh) => mesh.vertices.get(i),
            None => self.vertices[i],
        }
    }

    /// Every vertex's position (a slice of the shared primitive's store).
    pub fn positions(&self) -> std::borrow::Cow<'_, [[f32; 3]]> {
        match self.shared_model_mesh.as_ref() {
            Some(mesh) => std::borrow::Cow::Borrowed(mesh.vertices.positions()),
            None => std::borrow::Cow::Owned(self.vertices.iter().map(|v| v.position).collect()),
        }
    }

    /// The material's colour times the mean vertex colour, taken from at most 4096 vertices.
    pub fn mean_color(&self) -> [f32; 3] {
        let (sum, read) = match self.shared_model_mesh.as_ref() {
            Some(mesh) => mesh.vertices.color_sum(),
            None => crate::models::color_sum(self.vertices.len(), |i| self.vertices[i].color),
        };
        if read == 0.0 {
            return self.material.color;
        }
        std::array::from_fn(|i| self.material.color[i] * sum[i] / read)
    }

    /// The sum of every vertex normal, in vertex order.
    pub fn normal_sum(&self) -> [f32; 3] {
        match self.shared_model_mesh.as_ref() {
            Some(mesh) => mesh.vertices.normal_sum(),
            None => {
                let mut sum = [0.0f32; 3];
                for v in &self.vertices {
                    sum[0] += v.normal[0];
                    sum[1] += v.normal[1];
                    sum[2] += v.normal[2];
                }
                sum
            }
        }
    }
}
