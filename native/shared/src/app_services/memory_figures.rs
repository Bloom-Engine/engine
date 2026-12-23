//! What memory goes to, for a game's readout and the `BLOOM_MEM_STATS` log: the highest each kind of
//! GPU memory has been, and the model geometry held on the CPU.
//!
//! With `BLOOM_MEM_STATS` set, a line starting `bloom mem:` goes to stderr (logcat on Android, the
//! console in a browser) about once a second ([`note_frame`]), from the game thread at the end of a
//! frame. While no frame ends (a load before the first frame, a long stall) a thread of its own
//! prints it instead, every second and a half ([`start`]; not in a browser). The line says:
//! - on Apple's systems, the process as the kernel counts it: footprint, graphics, cpu,
//!   compressed, external;
//! - where the backend counts its GPU memory (Bloom's Metal), what the device has allocated, and
//!   each kind now and at its highest, as `getGpuMemoryMb` and `getGpuMemoryHighestMb` give them;
//! - the GPU memory of the renderer's features one by one, on every backend
//!   (`Renderer::gpu_bytes_by_feature`): the sun's cascades, the character shadow tiles, the lamps'
//!   shadow cubes, the virtual shadow pages, the virtual geometry pool, the impulse field and the
//!   clouds;
//! - the shares the GPU counters don't split: the figures' vertices and their finest level, the CPU
//!   copies of geometry, the streamed textures; and how many pipelines were compiled
//!   (`note_shares`, `shares_line`);
//! - the static meshes' BLASes: how many, how many of them are compacted and what those took before,
//!   and how many wait for it (scene/blas_compaction.rs);
//! - the textures by what they are for, as `getTextureMemory` gives them, the budget over them, and
//!   the ten largest that don't stream (`Renderer::texture_memory_line`).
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

/// The GPU's kinds for the log, now and at their highest, in MB, after what the device has
/// allocated in all. Empty where nothing is counted.
fn kinds_part() -> String {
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
    let allocated = memory::device_allocated()
        .map(|bytes| format!(", gpu allocated {}", bytes >> 20))
        .unwrap_or_default();
    [
        allocated,
        kind("textures", Kind::Texture),
        kind("targets", Kind::RenderTarget),
        kind("vertices", Kind::VertexBuffer),
        kind("indices", Kind::IndexBuffer),
        kind("uniforms", Kind::UniformBuffer),
        kind("other buffers", Kind::OtherBuffer),
        kind("staging", Kind::Staging),
        // the ray scene, kept while SSGI is off once it was built (renderer/ray_scene_switch.rs)
        kind("blas", Kind::Blas),
        kind("tlas", Kind::Tlas),
    ]
    .concat()
}

/// The renderer's features whose GPU memory the line names, in the order
/// `Renderer::gpu_bytes_by_feature` gives them.
pub const FEATURES: [&str; 7] = [
    "shadow cascades",
    "character tiles",
    "lamp shadows",
    "virtual shadow pages",
    "virtual geometry",
    "impulse field",
    "clouds",
];

/// What `note_frame` last found each feature holds, in bytes.
static FEATURE_BYTES: [AtomicU64; FEATURES.len()] = [const { AtomicU64::new(0) }; FEATURES.len()];

/// The static BLASes' and the textures' parts of the line, from the last `note_frame`.
static TEXTURES: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

fn static_blas_part(m: crate::scene::StaticBlasMemory) -> String {
    let mb = |bytes: u64| bytes as f64 / MIB;
    format!(
        "; static blas (MB): {:.1} in {}, of them compacted {:.1} in {} (before {:.1}), waiting {}",
        mb(m.bytes),
        m.count,
        mb(m.compacted_bytes),
        m.compacted,
        mb(m.compacted_before),
        m.waiting
    )
}

/// `; by feature (MB): shadow cascades 48.0, ...`, from the last `note_frame`.
fn features_line() -> String {
    let parts: Vec<String> = FEATURES
        .iter()
        .zip(&FEATURE_BYTES)
        .map(|(name, bytes)| format!("{name} {:.1}", bytes.load(Relaxed) as f64 / MIB))
        .collect();
    format!("; by feature (MB): {}", parts.join(", "))
}

/// Whether `BLOOM_MEM_STATS` is set (read once).
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("BLOOM_MEM_STATS").is_some())
}

/// Milliseconds since the first look, +1 (0 is "never").
fn now_ms() -> u64 {
    static START: std::sync::OnceLock<crate::Instant> = std::sync::OnceLock::new();
    START.get_or_init(crate::Instant::now).elapsed().as_millis() as u64 + 1
}

/// When the line was last printed (`now_ms`), by either the game thread or the log's own.
static PRINTED_AT: AtomicU64 = AtomicU64::new(0);
/// Lines printed, and the last of them (`printed`).
static PRINTED: AtomicU64 = AtomicU64::new(0);
static LAST_LINE: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

/// Claims the next line when at least `gap_ms` have gone by since the last one. Only one caller
/// wins for each line.
fn due(gap_ms: u64) -> bool {
    let now = now_ms();
    let last = PRINTED_AT.load(Relaxed);
    (last == 0 || now.saturating_sub(last) >= gap_ms)
        && PRINTED_AT
            .compare_exchange(last, now, Relaxed, Relaxed)
            .is_ok()
}

/// The whole line, as printed.
pub fn line() -> String {
    format!(
        "bloom mem: {}{}{}{}{}",
        process_part(),
        kinds_part(),
        features_line(),
        shares_line(),
        TEXTURES
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    )
}

fn print() {
    let line = line();
    crate::ffi::log_error(&line);
    *LAST_LINE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner()) = line;
    PRINTED.fetch_add(1, Relaxed);
}

/// How many `bloom mem:` lines were printed since launch, and the last one; for a test or a
/// readout. (0, "") without `BLOOM_MEM_STATS`.
pub fn printed() -> (u64, String) {
    (
        PRINTED.load(Relaxed),
        LAST_LINE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone(),
    )
}

/// The game thread prints at least this long after the last line.
const FRAME_GAP_MS: u64 = 1000;
/// The log's own thread prints only when no line came for this long: no frame ended.
const THREAD_GAP_MS: u64 = 1500;

/// `BLOOM_MEM_STATS`: at the end of each frame (engine.rs `end_frame`), on the game thread. About
/// once a second it notes what the renderer's features hold and prints the line. Without the
/// variable it does nothing.
pub fn note_frame(renderer: &mut crate::renderer::Renderer, scene: &SceneGraph) {
    if !enabled() || !due(FRAME_GAP_MS) {
        return;
    }
    for (at, bytes) in FEATURE_BYTES.iter().zip(renderer.gpu_bytes_by_feature()) {
        at.store(bytes, Relaxed);
    }
    *TEXTURES
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner()) =
        static_blas_part(scene.static_blas_memory()) + &renderer.texture_memory_line();
    print();
}

/// `BLOOM_MEM_STATS`: starts the thread that prints the line while no frame ends (engine.rs, when
/// the engine is made). Once a process; nothing without the variable, and nothing in a browser,
/// which has no threads.
pub fn start() {
    #[cfg(not(target_arch = "wasm32"))]
    {
        static STARTED: std::sync::Once = std::sync::Once::new();
        if !enabled() {
            return;
        }
        STARTED.call_once(|| {
            let _ = std::thread::Builder::new()
                .name("bloom-mem-stats".into())
                .spawn(|| loop {
                    if due(THREAD_GAP_MS) {
                        print();
                    }
                    std::thread::sleep(std::time::Duration::from_millis(250));
                });
        });
    }
}

/// The process as the kernel counts it (Apple's systems): the footprint, to watch for growth; then
/// where it is: graphics (the GPU's own; 0 where the GPU shares the memory), cpu (the process's
/// anonymous memory: its heap, decoded pictures and sound, the engine's and the game's own data),
/// compressed (anonymous memory the system compressed) and external (file pages and memory others
/// mapped in). Elsewhere the footprint, where the platform says (`getMemoryFootprintMb`).
#[cfg(target_vendor = "apple")]
fn process_part() -> String {
    #[repr(C)]
    struct TaskVmInfo {
        virtual_size: u64,
        region_count: i32,
        page_size: i32,
        resident_size: u64,
        resident_size_peak: u64,
        device: u64,
        device_peak: u64,
        internal: u64,
        internal_peak: u64,
        external: u64,
        external_peak: u64,
        reusable: u64,
        reusable_peak: u64,
        purgeable_volatile_pmap: u64,
        purgeable_volatile_resident: u64,
        purgeable_volatile_virtual: u64,
        compressed: u64,
        compressed_peak: u64,
        compressed_lifetime: u64,
        phys_footprint: u64,
        rest: [u64; 16],
    }
    extern "C" {
        static mach_task_self_: u32;
        // As task_info is declared in C (and in device_info.rs): flavor a natural_t, info an
        // integer_t array.
        fn task_info(task: u32, flavor: u32, info: *mut i32, count: *mut u32) -> i32;
    }
    // SAFETY: a zeroed plain-data struct, and its size in integer_t units, as task_info takes them.
    let mut info: TaskVmInfo = unsafe { std::mem::zeroed() };
    let mut count = (std::mem::size_of::<TaskVmInfo>() / 4) as u32;
    // TASK_VM_INFO = 22
    let ok = unsafe {
        task_info(
            mach_task_self_,
            22,
            &mut info as *mut TaskVmInfo as *mut i32,
            &mut count,
        )
    } == 0;
    if !ok {
        return "footprint unknown".to_owned();
    }
    format!(
        "footprint {} MB, graphics (device) {} MB, cpu {} MB, compressed {} MB, external {} MB",
        info.phys_footprint >> 20,
        info.device >> 20,
        info.internal >> 20,
        info.compressed >> 20,
        info.external >> 20,
    )
}

#[cfg(not(target_vendor = "apple"))]
fn process_part() -> String {
    let footprint = super::device_info::device_metric(4);
    if footprint >= 0.0 {
        format!("footprint {footprint:.0} MB")
    } else {
        "footprint unknown".to_owned()
    }
}

/// What the game thread last found the memory goes to (`note_shares`), in bytes; read by the log's
/// own thread, which may not look at the engine.
static SHARES: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
const FIGURE_VERTICES: usize = 0;
const FINEST_LEVEL: usize = 1;
const CPU_SKINNED: usize = 2;
const CPU_MODELS: usize = 3;
const CPU_MODELS_SKINNED: usize = 6;
const STREAMED: usize = 4;
const STREAMED_FLOOR: usize = 5;

/// `BLOOM_MEM_STATS`: once a second, on the game thread (engine.rs `end_frame`), where the vertex,
/// CPU geometry and texture memory goes, for `log_line`. It looks at every model, so not every frame.
pub fn note_shares(
    renderer: &crate::renderer::Renderer,
    models: &ModelManager,
    scene: &SceneGraph,
) {
    if !enabled() {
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
        (CPU_MODELS_SKINNED, skinned_cpu_geometry_bytes(models)),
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
        "; vertices of figures {} (finest level alone {}), CPU copies: figures' {} models' {} (skinned {}), \
         streamed textures {} (floor {}), pipelines {compiled} ({first_use} on first use, longest \
         wait {worst:.1} ms)",
        mb(FIGURE_VERTICES),
        mb(FINEST_LEVEL),
        mb(CPU_SKINNED),
        mb(CPU_MODELS),
        mb(CPU_MODELS_SKINNED),
        mb(STREAMED),
        mb(STREAMED_FLOOR),
    )
}

/// A texture's bytes as made: every level of every layer, in its format's blocks. (A 3D texture
/// with levels counts each level at the full depth: the clouds' noise has one.)
pub fn texture_bytes(texture: &crate::gpu::Texture) -> u64 {
    let size = texture.size();
    let format = texture.format();
    let (block_w, block_h) = format.block_dimensions();
    let block = format
        .block_copy_size(None)
        .or_else(|| format.target_pixel_byte_cost())
        .unwrap_or(4);
    let level = |at: u32| {
        let (w, h) = ((size.width >> at).max(1), (size.height >> at).max(1));
        u64::from(w.div_ceil(block_w)) * u64::from(h.div_ceil(block_h)) * u64::from(block)
    };
    (0..texture.mip_level_count()).map(level).sum::<u64>()
        * u64::from(size.depth_or_array_layers.max(1))
}

/// `getGpuMemoryMb(15..18)`: the static meshes' BLASes, those of them that are compacted, and what
/// these took before, in MiB; then how many wait for compaction.
pub fn static_blas_metric(scene: &SceneGraph, what: u32) -> f64 {
    let m = scene.static_blas_memory();
    match what {
        15 => m.bytes as f64 / MIB,
        16 => m.compacted_bytes as f64 / MIB,
        17 => m.compacted_before as f64 / MIB,
        _ => m.waiting as f64,
    }
}

/// Bytes of model and node geometry held on the CPU. A mesh that several models and nodes share counts
/// once. It looks at every model and node: for a readout, not for every frame.
pub fn cpu_geometry_bytes(models: &ModelManager, scene: &SceneGraph) -> u64 {
    let mut seen = std::collections::HashSet::new();
    let mut bytes = 0;
    let mut add = |mesh: &Arc<MeshData>| {
        if seen.insert(Arc::as_ptr(mesh) as usize) {
            let second = mesh.secondary_tex_coords.as_ref().map_or(0, Vec::len);
            let deltas = mesh.morph.as_ref().map_or(0, |targets| targets.byte_size());
            bytes += mesh.vertices.bytes() + mesh.indices.len() * 4 + second * 8 + deltas;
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

/// Of the models' bytes in `cpu_geometry_bytes`, those of meshes that hang on joints or are morphed:
/// what `setModelSkinnedCpuGeometry(false)` takes, or, after it, what some meshes keep in spite of it.
pub fn skinned_cpu_geometry_bytes(models: &ModelManager) -> u64 {
    let mut seen = std::collections::HashSet::new();
    let mut bytes = 0;
    for (_, model) in models.models.iter() {
        for mesh in &model.meshes {
            let deltas = mesh.morph.as_ref().map_or(0, |targets| targets.byte_size());
            let here = mesh.gpu_only().is_none() && (deltas > 0 || mesh.vertices.any_skin());
            if here && seen.insert(Arc::as_ptr(mesh) as usize) {
                bytes += mesh.vertices.bytes() + mesh.indices.len() * 4 + deltas;
            }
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
                if geometry.layout == VertexLayout::Full96 && geometry.figure.is_none() {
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
