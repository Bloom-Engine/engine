//! What memory goes to, for a game's readout and the `BLOOM_MEM_STATS` log: the highest each kind of
//! GPU memory has been, and the model geometry held on the CPU.
//!
//! The highest values are looked at once a frame, and before each mesh and picture an import uploads,
//! which is where a loading game peaks before it has drawn anything.

use crate::gpu::memory::{self, Kind};
use crate::models::{MeshData, ModelManager};
use crate::renderer::Vertex3D;
use crate::scene::SceneGraph;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;

const MIB: f64 = 1024.0 * 1024.0;
static HIGHEST: [AtomicU64; Kind::ALL.len()] = [const { AtomicU64::new(0) }; Kind::ALL.len()];

pub fn sample() {
    if memory::counted() {
        for (highest, kind) in HIGHEST.iter().zip(Kind::ALL) {
            highest.fetch_max(memory::live(kind).max(0) as u64, Relaxed);
        }
    }
}

/// The highest a kind has been since launch, in MiB: 1 textures, 2 vertex buffers, 3 index buffers,
/// 4 uniform buffers, 5 other buffers, 6 staging, 7 BLAS, 8 TLAS, 13 render targets (as
/// `getGpuMemoryMb`). -1 for another number, and where the backend doesn't count.
pub(super) fn highest(what: u32) -> f64 {
    let kind = match what {
        1 => Some(Kind::Texture),
        2 => Some(Kind::VertexBuffer),
        3 => Some(Kind::IndexBuffer),
        4 => Some(Kind::UniformBuffer),
        5 => Some(Kind::OtherBuffer),
        6 => Some(Kind::Staging),
        7 => Some(Kind::Blas),
        8 => Some(Kind::Tlas),
        13 => Some(Kind::RenderTarget),
        _ => None,
    };
    match kind {
        Some(kind) if memory::counted() => {
            sample();
            HIGHEST[kind as usize].load(Relaxed) as f64 / MIB
        }
        _ => -1.0,
    }
}

/// The GPU's kinds for the log, now and at their highest, in MB. Empty where nothing is counted.
pub fn log_line() -> String {
    if !memory::counted() {
        return String::new();
    }
    sample();
    let kind = |name: &str, kind: Kind| {
        let highest = HIGHEST[kind as usize].load(Relaxed);
        format!(
            ", {name} {} (highest {})",
            memory::live(kind).max(0) >> 20,
            highest >> 20
        )
    };
    [
        kind("textures", Kind::Texture),
        kind("targets", Kind::RenderTarget),
        kind("vertices", Kind::VertexBuffer),
        kind("indices", Kind::IndexBuffer),
        kind("staging", Kind::Staging),
    ]
    .concat()
}

/// Bytes of model and node geometry held on the CPU. A mesh that several models and nodes share counts
/// once. It looks at every model and node: for a readout, not for every frame.
pub fn cpu_geometry_bytes(models: &ModelManager, scene: &SceneGraph) -> u64 {
    let mut seen = std::collections::HashSet::new();
    let mut bytes = 0;
    let mut add = |mesh: &Arc<MeshData>| {
        if seen.insert(Arc::as_ptr(mesh) as usize) {
            let second = mesh.secondary_tex_coords.as_ref().map_or(0, Vec::len);
            bytes += mesh.vertices.bytes() + mesh.indices.len() * 4 + second * 8;
        }
    };
    for (_, model) in models.models.iter() {
        model.meshes.iter().for_each(&mut add);
    }
    for (_, node) in scene.nodes.iter() {
        node.shared_meshes().for_each(&mut add);
    }
    let own = |vertices: &[Vertex3D], indices: &[u32]| {
        std::mem::size_of_val(vertices) + std::mem::size_of_val(indices)
    };
    for (_, node) in scene.nodes.iter() {
        bytes += own(&node.vertices, &node.indices);
        for level in &node.lods {
            bytes += own(&level.vertices, &level.indices);
        }
    }
    bytes as u64
}
