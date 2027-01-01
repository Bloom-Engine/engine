//! Skinned and morphed meshes whose geometry is on the GPU alone (`setModelSkinnedCpuGeometry(false)`,
//! models_gpu_only_skinned.rs): what the renderer once read from their vertices, worked out while they
//! are still there, and the ray scene's copy of them, made from the mesh's own buffers.

use super::*;
use crate::gpu;
use crate::models::GpuOnlyGeometry;
use std::sync::Arc;

type RestBounds = (
    model_cache::Box3,
    Vec<model_cache::Box3>,
    model_cache::Box3,
    Vec<bounds::CenterBox>,
);

/// What is asked of a mesh of a skinned model after its vertices went.
#[derive(Debug)]
#[cfg_attr(not(feature = "models3d"), allow(dead_code))]
pub(crate) struct FigureGeometry {
    /// Whether any of its vertices hangs on a joint (a skinned model has rigid parts too).
    pub(crate) any_skin: bool,
    /// `model_cache::rest_bounds` of it as part of a skinned model.
    pub(super) rest: RestBounds,
    /// Its ribbons, where it is hair made of them; without the tangents, which are in the vertices.
    pub(super) strands: Option<Result<strand_rows::StrandRows, strand_rows::Refusal>>,
    /// The skin profile's second vertex stream, where a profile matched when the mesh was loaded.
    pub(super) skin_mask: Option<gpu::Buffer>,
    /// The morph pass's blocks and entries.
    pub(super) morph: Option<(gpu::Buffer, gpu::Buffer)>,
    /// The ray scene can copy the buffers: they allow it, and the indices are 32 bits wide.
    pub(super) ray_source: bool,
}

impl FigureGeometry {
    /// Bytes it holds on the CPU (for reports).
    pub(crate) fn cpu_bytes(&self) -> usize {
        let rows = self.strands.as_ref().and_then(|rows| rows.as_ref().ok());
        let strands = rows.map_or(0, |rows| {
            std::mem::size_of_val(rows.coords.as_slice())
                + std::mem::size_of_val(rows.lengths.as_slice())
                + std::mem::size_of_val(rows.turns.as_slice())
                + std::mem::size_of_val(rows.steps.as_slice())
        });
        strands
            + std::mem::size_of_val(self.rest.1.as_slice())
            + std::mem::size_of_val(self.rest.3.as_slice())
    }
}

/// The CPU half of a `FigureGeometry`. Made anywhere (a loader thread).
#[cfg(feature = "models3d")]
pub(crate) struct PreparedFigure {
    any_skin: bool,
    rest: RestBounds,
    strands: Option<Result<strand_rows::StrandRows, strand_rows::Refusal>>,
    morph: Option<(Vec<[u32; 2]>, Vec<crate::morph_targets::MorphEntry>)>,
}

#[cfg(feature = "models3d")]
impl PreparedFigure {
    /// From a mesh of a skinned model that still has its vertices. `whole` is those, to be uploaded
    /// after this: ribbons without tangents are given theirs, as `upload_placements` does.
    pub(crate) fn new(mesh: &crate::models::MeshData, whole: &mut [Vertex3D]) -> Self {
        let mut strands = strand_rows::of_mesh(mesh, whole);
        if let Some(Ok(rows)) = strands.as_mut() {
            rows.fill_tangents(whole);
            rows.tangents = Vec::new();
        }
        Self {
            any_skin: mesh.vertices.any_skin(),
            rest: model_cache::rest_bounds(mesh, true),
            strands,
            morph: mesh
                .morph
                .as_ref()
                .filter(|targets| targets.vertex_count as usize == mesh.vertices.len())
                .map(|targets| morph_pass::interleave_blocks(targets)),
        }
    }

    /// The GPU half, while `mesh` still has its vertices.
    pub(crate) fn upload(
        self,
        renderer: &Renderer,
        mesh: &crate::models::MeshData,
    ) -> FigureGeometry {
        let device = &renderer.device;
        let skin_mask = skin_profile::candidate(mesh, true)
            .filter(|name| renderer.skin_profiles.matches(name))
            .map(|_| {
                skin_profile::mask_buffer(device, &mesh.vertices.to_vertices(), &mesh.indices)
            });
        FigureGeometry {
            any_skin: self.any_skin,
            rest: self.rest,
            strands: self.strands,
            skin_mask,
            morph: self
                .morph
                .map(|(blocks, entries)| morph_pass::upload_blocks(device, &blocks, &entries)),
            ray_source: renderer.hw_rt_enabled,
        }
    }
}

#[cfg(feature = "models3d")]
impl Renderer {
    /// The first skin level uploaded (`set_skin_lod_first`).
    pub(crate) fn skin_lod_first(&self) -> u32 {
        self.skin_lod.first
    }

    /// Whether morphs run on the GPU, which needs no vertices or deltas on the CPU.
    pub(crate) fn morphs_on_gpu(&self) -> bool {
        self.morph.compute
    }
}

/// Where the ray scene gets a skinned mesh's bind pose and indices from.
pub(super) enum RayGeometry<'a> {
    Kept(&'a [Vertex3D], &'a [u32]),
    OnGpu(&'a Arc<GpuOnlyGeometry>),
}

impl RayGeometry<'_> {
    pub(super) fn vertex_count(&self) -> usize {
        match self {
            Self::Kept(vertices, _) => vertices.len(),
            Self::OnGpu(geometry) => geometry.vertex_count,
        }
    }

    pub(super) fn index_count(&self) -> usize {
        match self {
            Self::Kept(_, indices) => indices.len(),
            Self::OnGpu(geometry) => geometry.index_count,
        }
    }

    /// An address that stays the same while the mesh's geometry does.
    pub(super) fn identity(&self) -> usize {
        match self {
            Self::Kept(vertices, _) => vertices.as_ptr() as usize,
            Self::OnGpu(geometry) => Arc::as_ptr(geometry) as usize,
        }
    }
}

impl GpuMesh {
    /// The mesh's geometry for the ray scene; `None` where it has none to give.
    pub(super) fn ray_geometry(&self) -> Option<RayGeometry<'_>> {
        if let Some(geometry) = &self.gpu_only_figure {
            let usable = geometry.figure.as_ref().is_some_and(|f| f.ray_source);
            return usable.then_some(RayGeometry::OnGpu(geometry));
        }
        match (&self.cpu_vertices, &self.cpu_indices) {
            (Some(v), Some(i)) if !v.is_empty() && !i.is_empty() => Some(RayGeometry::Kept(v, i)),
            _ => None,
        }
    }

    /// The skin profile's stream made when the mesh was loaded, where it was.
    pub(super) fn loaded_skin_mask(&self) -> Option<gpu::Buffer> {
        self.gpu_only_figure
            .as_ref()
            .and_then(|geometry| geometry.figure.as_ref())
            .and_then(|figure| figure.skin_mask.clone())
    }
}

/// A window of the ray scene's megabuffers to be filled from a mesh's own buffers.
pub(super) struct RayCopy {
    pub(super) geometry: Arc<GpuOnlyGeometry>,
    pub(super) v_base: u32,
    pub(super) i_base: u32,
}

impl Renderer {
    /// Fill `copies`' windows. Submitted at once, so after every `write_buffer` before it and ahead of
    /// the frame's own commands (the pre-skin and the BLAS builds): in the place of the writes a mesh
    /// with a CPU copy gets.
    pub(super) fn copy_ray_windows(&self, copies: &[RayCopy]) {
        let (Some(vertices), Some(indices)) =
            (&self.pt_geo_vertex_buffer, &self.pt_geo_index_buffer)
        else {
            return;
        };
        if copies.is_empty() {
            return;
        }
        let mut encoder = self
            .device
            .create_command_encoder(&gpu::CommandEncoderDescriptor {
                label: Some("ray_window_copies"),
            });
        for copy in copies {
            let geometry = &copy.geometry;
            encoder.copy_buffer_to_buffer(
                &geometry.vertex,
                0,
                vertices,
                u64::from(copy.v_base) * 96,
                geometry.vertex_count as u64 * 96,
            );
            encoder.copy_buffer_to_buffer(
                &geometry.index,
                0,
                indices,
                u64::from(copy.i_base) * 4,
                geometry.index_count as u64 * 4,
            );
        }
        self.queue.submit([encoder.finish()]);
    }
}
