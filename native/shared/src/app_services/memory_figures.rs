//! What memory goes to, for a game's readout and the `BLOOM_MEM_STATS` log: the highest each kind of
//! GPU memory has been, and the model geometry held on the CPU.
//!
//! With `BLOOM_MEM_STATS` the game thread also notes, once a second, the shares the GPU counters don't
//! split: the figures' vertices and their finest level, the CPU copies of geometry, the streamed
//! textures; and the log says how many pipelines were compiled (`note_shares`, `shares_line`).
//!
//! The highest values are looked at once a frame, and before each mesh and picture an import uploads,
//! which is where a loading game peaks before it has drawn anything.

use crate::gpu::memory::{self, Kind};
use crate::models::{MeshData, ModelManager};
use crate::renderer::{Vertex3D, VertexLayout};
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
        // the ray scene, kept while SSGI is off once it was built (renderer/ray_scene_switch.rs)
        kind("blas", Kind::Blas),
        kind("tlas", Kind::Tlas),
    ]
    .concat()
        + &shares_line()
}

/// What the game thread last found the memory goes to (`note_shares`), in bytes; read by the log's
/// own thread, which may not look at the engine.
static SHARES: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const FIGURE_VERTICES: usize = 0;
const FINEST_LEVEL: usize = 1;
const CPU_SKINNED: usize = 2;
const CPU_MODELS: usize = 3;
const STREAMED: usize = 4;
const STREAMED_FLOOR: usize = 5;

/// `BLOOM_MEM_STATS`: once a second, on the game thread (engine.rs `end_frame`), where the vertex,
/// CPU geometry and texture memory goes, for `log_line`. It looks at every model, so not every frame.
pub fn note_shares(
    renderer: &crate::renderer::Renderer,
    models: &ModelManager,
    scene: &SceneGraph,
) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("BLOOM_MEM_STATS").is_some()) {
        return;
    }
    static LAST: std::sync::Mutex<Option<crate::Instant>> = std::sync::Mutex::new(None);
    {
        let mut last = LAST.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if last.is_some_and(|at| at.elapsed().as_secs_f32() < 1.0) {
            return;
        }
        *last = Some(crate::Instant::now());
    }
    let (figures, finest) = renderer.skinned_vertex_bytes();
    let (streamed, floor) = renderer.streamed_texture_bytes();
    let values = [
        (FIGURE_VERTICES, figures),
        (FINEST_LEVEL, finest),
        (CPU_SKINNED, renderer.cached_skin_geometry_bytes()),
        (CPU_MODELS, cpu_geometry_bytes(models, scene)),
        (STREAMED, streamed),
        (STREAMED_FLOOR, floor),
    ];
    for (at, value) in values {
        SHARES[at].store(value, Relaxed);
    }
}

/// The shares `note_shares` found and the pipelines compiled, for the log. Empty before the first.
fn shares_line() -> String {
    let mb = |at: usize| SHARES[at].load(Relaxed) >> 20;
    let (compiled, first_use, worst) = crate::renderer::lazy_pipeline::counts::now();
    format!(
        "; vertices of figures {} (finest level alone {}), CPU copies: figures' {} models' {}, \
         streamed textures {} (floor {}), pipelines {compiled} ({first_use} on first use, longest \
         wait {worst:.1} ms)",
        mb(FIGURE_VERTICES),
        mb(FINEST_LEVEL),
        mb(CPU_SKINNED),
        mb(CPU_MODELS),
        mb(STREAMED),
        mb(STREAMED_FLOOR),
    )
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

/// Bytes of the vertex buffers of meshes without a skin that are in the 96-byte layout all the same, as
/// a value doesn't fit the packed one (renderer/vertex_formats.rs). Near 0 unless a game's meshes have
/// colours above 1. Looks at every model and node, like `cpu_geometry_bytes`; a model that is only
/// drawn with `drawModel` counts when its geometry is on the GPU alone.
pub fn wide_static_bytes(models: &ModelManager, scene: &SceneGraph) -> u64 {
    let mut wide = std::collections::HashMap::new();
    for (_, model) in models.models.iter() {
        for mesh in &model.meshes {
            if let Some(geometry) = mesh.gpu_only() {
                if geometry.layout == VertexLayout::Full96 {
                    wide.insert(Arc::as_ptr(mesh) as usize, geometry.vertex_count as u64);
                }
            }
        }
    }
    for (_, node) in scene.nodes.iter() {
        if node.gpu_vb.is_some() && node.gpu_vb_layout == VertexLayout::Full96 && !node.any_skin() {
            wide.insert(node.geometry_identity(), u64::from(node.gpu_vertex_count));
        }
    }
    wide.values().sum::<u64>() * VertexLayout::Full96.stride()
}
