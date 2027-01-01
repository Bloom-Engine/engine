//! Models loaded on threads (`loadModelAsync`).
//!
//! `loadModel` reads, parses and uploads a model in one call on the main
//! thread: a scene switch that loads a few hundred megabytes of models stops
//! the game for seconds. Here the call returns a model handle at once. Loader
//! threads read the file, parse it with the staged importer (the world
//! streamer's) and prepare every image (the KTX2 levels to upload, or decoded
//! texels with their mips). The main thread then makes the textures at the
//! start of each frame, no more than the upload budget a frame
//! (`setModelUploadBudget`; one texture is always made, however large), and puts the model into its
//! handle when the last one is in. The result is what `loadModel` makes of the
//! same file: the same meshes and materials, textures shared by content with
//! other models, streamed textures where streaming is on, and the same source
//! cache (a file already loaded is shared at once).
//!
//! Until the model is in, its handle behaves as an unknown one for the calls
//! that read it (draws draw nothing, bounds are the origin, counts are 0),
//! with a warning once per handle in debug builds or with `BLOOM_DEBUG_ASYNC`.
//! Attaching it to a scene node is kept and done when it is in; the calls that
//! need the model's data now (virtual geometry) refuse with a log line.
//! Settings kept by handle (foliage wind and the like) are kept as for any
//! model. `unloadModel` of a loading model cancels the load.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver};
use std::sync::{Arc, Condvar, Mutex};

use crate::gpu;
use crate::models::PreparedRigid;
use crate::models::{dependencies, unchanged, Dependencies, ModelData, ModelManager, SourceId};
use crate::renderer::shared_textures::{ModelShares, SharedTextureKey};
use crate::renderer::texture_store::{block_format_supported, build_rgba_mip_chain, RgbaMipChain};
use crate::renderer::texture_streaming::{prepare_compressed, PreparedCompressed, StreamSource};
use crate::renderer::Renderer;
use crate::scene::{SceneGeometryKey, SceneGraph};
use crate::staging::StagedTexture;

/// Upload bytes a frame by default (`setModelUploadBudget`).
pub const DEFAULT_UPLOAD_BUDGET: usize = 64 << 20;
/// Loader threads. One on an Apple TV, where a second import in flight is memory it may not have.
const THREADS: usize = if cfg!(target_os = "tvos") { 1 } else { 2 };

/// Models read or being built at once (`State::Reading` and `State::Committing`): a model read
/// holds its whole decoded geometry and its textures until the frames have built it, so loads asked
/// faster than frames build them pile up. The rest wait their turn (`State::Queued`) without having
/// read anything. Two on an Apple TV (one built while the next is read), else no limit;
/// `BLOOM_MODEL_LOADS_AT_ONCE=<n>` sets it anywhere, for measuring.
fn loads_at_once() -> usize {
    static AT_ONCE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *AT_ONCE.get_or_init(|| {
        std::env::var("BLOOM_MODEL_LOADS_AT_ONCE")
            .ok()
            .and_then(|n| n.parse::<usize>().ok())
            .map(|n| n.max(1))
            .unwrap_or(if cfg!(target_os = "tvos") {
                2
            } else {
                usize::MAX
            })
    })
}

/// Models finished (their geometry made GPU buffers, their CPU copies freed) in one frame: one on
/// an Apple TV, where each frees and allocates a model's geometry at once; elsewhere no limit (`None`).
const FINISHES_A_FRAME: Option<usize> = if cfg!(target_os = "tvos") {
    Some(1)
} else {
    None
};

/// What a finished model freed goes back to the system now (Apple's allocator keeps freed
/// medium-sized blocks for reuse, which counts against an app's memory until the system asks).
fn give_back_freed() {
    #[cfg(any(target_os = "tvos", target_os = "ios"))]
    {
        extern "C" {
            fn malloc_zone_pressure_relief(zone: *mut std::ffi::c_void, goal: usize) -> usize;
        }
        // SAFETY: a null zone means every zone; the goal 0 asks for all that can be given.
        unsafe { malloc_zone_pressure_relief(std::ptr::null_mut(), 0) };
    }
}

/// One image of a loading model, as a loader thread left it.
pub(crate) enum Tex {
    /// A texture another model held when the load was asked: nothing was read.
    /// Taken at commit; if it went meanwhile, a loader thread prepares it then.
    Shared {
        key: SharedTextureKey,
        staged: StagedTexture,
    },
    /// KTX2 levels to upload as blocks, in a format the device takes. `key`:
    /// shared by content; `own`: the image is in the model's own file (only
    /// those are offered for sharing, as `loadModel` does).
    Compressed {
        prepared: PreparedCompressed,
        key: Option<SharedTextureKey>,
        own: bool,
        is_normal: bool,
        is_srgb: bool,
    },
    /// Decoded texels with their mips.
    Rgba(RgbaMipChain),
    /// An image the importer already holds (a `data:` URI, a loose glTF's
    /// buffer): registered as `commitModel` registers it.
    Inline(StagedTexture),
    Failed,
}

impl Tex {
    fn upload_bytes(&self) -> usize {
        match self {
            Tex::Shared { .. } | Tex::Failed => 0,
            Tex::Compressed { prepared, .. } => prepared.upload_bytes(),
            Tex::Rgba(chain) => chain.data.len(),
            Tex::Inline(staged) => match &staged.compressed {
                Some(image) => image.levels.iter().map(Vec::len).sum(),
                None => staged.data.len(),
            },
        }
    }

    /// The bytes making it uploads now: none when its texture is shared.
    fn cost(&self, renderer: &Renderer) -> usize {
        match self {
            Tex::Compressed { key: Some(key), .. } if renderer.shared_texture_held(*key) => 0,
            _ => self.upload_bytes(),
        }
    }
}

/// The key an image is shared by, as `loadModel` takes it
/// (`shared_textures::image_key`): its content hash, use and size cap, never for an
/// image that feeds an alpha mask.
fn share_key(staged: &StagedTexture, cap: u32) -> Option<SharedTextureKey> {
    if staged.feeds_alpha_mask || staged.alpha_coverage_reference.is_some() {
        return None;
    }
    let hash = staged.source.as_ref()?.content_hash?;
    Some((hash, staged.is_normal, staged.is_srgb, cap))
}

fn read_range(path: &Path, offset: u64, length: u64) -> Option<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(path).ok()?;
    file.seek(SeekFrom::Start(offset)).ok()?;
    let mut bytes = vec![0u8; usize::try_from(length).ok()?];
    file.read_exact(&mut bytes).ok()?;
    Some(bytes)
}

/// Prepare one staged image without the renderer. `model` is the model's file
/// (its images stream where streaming is on, as `loadModel` streams them);
/// `cap`, the model texture size cap when the load was asked;
/// `features`, the device's; `shared`, the keys of the textures shared when the
/// load was asked.
pub(crate) fn prepare(
    staged: StagedTexture,
    model: &Path,
    streaming: Option<u32>,
    cap: u32,
    features: gpu::Features,
    shared: &HashSet<SharedTextureKey>,
    decoded: &mut HashMap<(PathBuf, u64), Arc<(Vec<u8>, u32, u32)>>,
) -> Tex {
    let Some(source) = staged.source.clone() else {
        // texels already decoded: their mips here, off the main thread
        if staged.compressed.is_none() && !staged.data.is_empty() {
            return Tex::Rgba(build_rgba_mip_chain(
                staged.width,
                staged.height,
                &staged.data,
                staged.is_normal,
                staged.is_srgb,
                staged.alpha_coverage_reference,
            ));
        }
        return Tex::Inline(staged);
    };
    let own = source.path == model;
    let key = share_key(&staged, cap);
    crate::renderer::shared_textures::check_source(key, &source.path, || {
        read_range(&source.path, source.offset, source.length)
    });
    if let Some(key) = key.filter(|key| shared.contains(key)) {
        return Tex::Shared { key, staged };
    }
    if !staged.feeds_alpha_mask {
        let stream_source = StreamSource {
            path: source.path.clone(),
            offset: source.offset,
            length: source.length,
            top_level: 0,
        };
        // only an image inside the model's own file streams (`loadModel` has no
        // file range for the others); blocks the device does not take are decoded
        let prepared = prepare_compressed(&stream_source, streaming.filter(|_| own), cap)
            .filter(|prepared| block_format_supported(features, prepared.format()));
        if let Some(prepared) = prepared {
            return Tex::Compressed {
                prepared,
                key,
                own,
                is_normal: staged.is_normal,
                is_srgb: staged.is_srgb,
            };
        }
    }
    // decoded: once for an image the model uses as several variants (a mask's
    // coverage levels)
    let id = (source.path.clone(), source.offset);
    let image = match decoded.get(&id) {
        Some(image) => image.clone(),
        None => {
            let Some(bytes) = read_range(&source.path, source.offset, source.length) else {
                return Tex::Failed;
            };
            let name = source.path.to_string_lossy();
            let Some(image) = crate::models::decode_image_rgba(&bytes, &name, cap) else {
                return Tex::Failed;
            };
            let image = Arc::new(image);
            decoded.insert(id, image.clone());
            image
        }
    };
    let (rgba, width, height) = &*image;
    Tex::Rgba(build_rgba_mip_chain(
        *width,
        *height,
        rgba,
        staged.is_normal,
        staged.is_srgb,
        staged.alpha_coverage_reference,
    ))
}

/// What one loading model asks of a loader thread.
struct Job {
    handle: u64,
    path: PathBuf,
    streaming: Option<u32>,
    /// The model texture size cap when the load was asked (`setMaxTextureSize`).
    cap: u32,
    features: gpu::Features,
    /// The renderer has a ray scene, which reads the parts of figures.
    ray_queries: bool,
    progress: Arc<Progress>,
    work: Work,
}

enum Work {
    Verify(Dependencies),
    /// Read the file and prepare its images. `shared`: textures held now.
    Model {
        shared: Arc<HashSet<SharedTextureKey>>,
    },
    /// Prepare the image of slot `index`: its shared texture went before commit.
    Image {
        index: usize,
        staged: Box<StagedTexture>,
    },
}

/// How far a loader thread is with a model; also how it is told to stop, and
/// where its work goes in the loader's queue (`priority`, the bits of an f64:
/// lower first; `set_priority`).
#[derive(Default)]
struct Progress {
    cancelled: AtomicBool,
    images: AtomicU32,
    prepared: AtomicU32,
    priority: AtomicU64,
}

impl Progress {
    fn priority(&self) -> f64 {
        f64::from_bits(self.priority.load(Ordering::Relaxed))
    }
}

struct Done {
    handle: u64,
    result: Loaded,
}

enum Loaded {
    Verified(Option<Dependencies>),
    /// The file read (as identified when it was opened) and its images. (The model is boxed: it is
    /// large, and it goes on boxed into `State::Committing`.)
    Model(Option<(SourceId, Box<ModelData>, Vec<Tex>, Geometry)>),
    Image {
        index: usize,
        tex: Box<Tex>,
    },
}

fn run_job(job: Job) -> Done {
    let handle = job.handle;
    let result = match job.work {
        Work::Verify(inputs) => Loaded::Verified(
            (!job.progress.cancelled.load(Ordering::Relaxed) && unchanged(&job.path, &inputs))
                .then_some(inputs),
        ),
        Work::Model { shared } => Loaded::Model(
            load_model(
                &job.path,
                job.streaming,
                job.cap,
                job.features,
                job.ray_queries,
                &shared,
                &job.progress,
            )
            .map(|(source, model, textures, keys)| (source, Box::new(model), textures, keys)),
        ),
        Work::Image { index, staged } => Loaded::Image {
            index,
            tex: Box::new(prepare(
                *staged,
                &job.path,
                job.streaming,
                job.cap,
                job.features,
                &HashSet::new(),
                &mut HashMap::new(),
            )),
        },
    };
    Done { handle, result }
}

fn load_model(
    path: &Path,
    streaming: Option<u32>,
    cap: u32,
    features: gpu::Features,
    ray_queries: bool,
    shared: &HashSet<SharedTextureKey>,
    progress: &Progress,
) -> Option<(SourceId, ModelData, Vec<Tex>, Geometry)> {
    if progress.cancelled.load(Ordering::Relaxed) {
        return None;
    }
    // SAFETY: an asset file, not rewritten while one model loads from it.
    let (data, meta) = unsafe { crate::file_map::read_with_metadata(path) }.ok()?;
    let staged = crate::models::load_referenced_cancel(&data, path, &progress.cancelled)?;
    progress
        .images
        .store(staged.textures.len() as u32, Ordering::Relaxed);
    let mut decoded = HashMap::new();
    let mut textures = Vec::with_capacity(staged.textures.len());
    for texture in staged.textures {
        if progress.cancelled.load(Ordering::Relaxed) {
            return None;
        }
        textures.push(prepare(
            texture,
            path,
            streaming,
            cap,
            features,
            shared,
            &mut decoded,
        ));
        progress.prepared.fetch_add(1, Ordering::Relaxed);
    }
    if progress.cancelled.load(Ordering::Relaxed) {
        return None;
    }
    let keys = geometry_keys(&staged.model, ray_queries);
    Some((SourceId::of_file(&meta), staged.model, textures, keys))
}

/// Each mesh's scene geometry key, by mesh index (`None`: one the scene does
/// not hash, as its geometry is on the GPU alone or empty): hashed here, on a
/// loader thread, instead of in the frame that first shows the mesh.
type Keys = Vec<Option<SceneGeometryKey>>;

/// What the loader thread made of a model's meshes for the frames that build it.
struct Geometry {
    keys: Keys,
    /// By mesh index, with `setModelCpuGeometry(false)`: a static mesh's GPU-only
    /// geometry, encoded here so the frames only make its buffers, a mesh at a
    /// time within the build budget (`State::Committing::built`).
    rigid: Vec<Option<PreparedRigid>>,
}

fn geometry_keys(model: &ModelData, ray_queries: bool) -> Geometry {
    // a mesh placed more than once is one Arc: prepared at its first place
    let mut seen = HashSet::new();
    let figure = model.is_figure();
    let rigid: Vec<Option<PreparedRigid>> = model
        .meshes
        .iter()
        .map(|mesh| {
            if !seen.insert(Arc::as_ptr(mesh)) {
                None
            } else if mesh.skinned_releasable(figure) {
                Some(mesh.prepare_skinned(figure))
            } else {
                mesh.releasable()
                    .then(|| mesh.prepare_static(figure, ray_queries))
            }
        })
        .collect();
    let keys = model
        .meshes
        .iter()
        .zip(&rigid)
        .map(|(mesh, rigid)| {
            if rigid.is_some() {
                return None; // GPU-only once built: the scene reads its key there
            }
            (mesh.gpu_only().is_none() && !mesh.indices.is_empty() && !mesh.vertices.is_empty())
                .then(|| SceneGraph::geometry_key_of(&mesh.vertices.to_vertices(), &mesh.indices))
        })
        .collect();
    Geometry { keys, rigid }
}

/// The loader threads' work: each takes the job of the lowest priority value
/// (the first asked among equals) when it is free, so a priority changed while
/// a model waits counts, and a cancelled one is passed over at once.
#[derive(Default)]
struct Jobs {
    queue: Mutex<(Vec<(u64, Job)>, bool)>,
    more: Condvar,
}

impl Jobs {
    fn push(&self, job: Job) {
        let mut queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        static ASKED: AtomicU64 = AtomicU64::new(0);
        queue.0.push((ASKED.fetch_add(1, Ordering::Relaxed), job));
        self.more.notify_one();
    }

    /// The next job, `None` when the loader is closed.
    fn take(&self) -> Option<Job> {
        let mut queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if queue.1 {
                return None;
            }
            let next = queue
                .0
                .iter()
                .enumerate()
                .min_by(|(_, (a, x)), (_, (b, y))| {
                    // a cancelled job first: it ends at once
                    let live = |job: &Job| !job.progress.cancelled.load(Ordering::Relaxed);
                    (live(x), x.progress.priority(), a)
                        .partial_cmp(&(live(y), y.progress.priority(), b))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(index, _)| index);
            if let Some(index) = next {
                return Some(queue.0.remove(index).1);
            }
            queue = self.more.wait(queue).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn close(&self) {
        self.queue.lock().unwrap_or_else(|e| e.into_inner()).1 = true;
        self.more.notify_all();
    }
}

struct Loader {
    jobs: Arc<Jobs>,
    done: Receiver<Done>,
}

impl Drop for Loader {
    fn drop(&mut self) {
        self.jobs.close();
    }
}

impl Loader {
    /// `None` where threads cannot be started (the web).
    fn start() -> Option<Self> {
        if cfg!(target_arch = "wasm32") {
            return None;
        }
        let jobs = Arc::new(Jobs::default());
        let (outbox, done) = channel::<Done>();
        for index in 0..THREADS {
            let (inbox, outbox) = (jobs.clone(), outbox.clone());
            std::thread::Builder::new()
                .name(format!("bloom-model-load-{index}"))
                .spawn(move || {
                    while let Some(job) = inbox.take() {
                        if outbox.send(run_job(job)).is_err() {
                            break;
                        }
                    }
                })
                .ok()?;
        }
        Some(Self { jobs, done })
    }
}

/// A scene attach asked of a loading model, done when it is in.
#[derive(Clone, Debug)]
pub enum Deferred {
    /// `set`: what the game set on the node after asking
    /// (`SceneGraph::watch_sets`), kept over the attach.
    Attach {
        node: f64,
        mesh: usize,
        set: Arc<AtomicU16>,
    },
    AttachLod {
        node: f64,
        mesh: usize,
        lod: usize,
        max_coverage: f32,
    },
}

/// What an attach fills, and so what a later one replaces: a node's geometry,
/// or one of its reduced-detail levels.
type Place = (u64, Option<usize>);

impl Deferred {
    fn place(&self) -> Place {
        match self {
            Deferred::Attach { node, .. } => (node.to_bits(), None),
            Deferred::AttachLod { node, lod, .. } => (node.to_bits(), Some(*lod)),
        }
    }

    fn mesh(&self) -> usize {
        match self {
            Deferred::Attach { mesh, .. } | Deferred::AttachLod { mesh, .. } => *mesh,
        }
    }
}

enum State {
    /// Waiting for a load slot. Keep only the fingerprints for a cache check,
    /// or take the shared-texture snapshot when an ordinary read starts.
    Queued(Option<Dependencies>),
    /// On a loader thread.
    Reading,
    /// Another load of the same file is under way (`leader`): this one shares
    /// its import when it is in, as a second `loadModel` of a file does.
    Following { leader: u64 },
    /// Its textures being made, `next` the first not made yet.
    Committing {
        model: Box<ModelData>,
        textures: Vec<Tex>,
        slots: Vec<u32>,
        shares: ModelShares,
        total: usize,
        made: usize,
        /// The next texture is with a loader thread again (`Work::Image`).
        waiting: bool,
        geometry: Geometry,
        /// Meshes past the build step (their buffers made, or none to make).
        built: usize,
    },
}

struct Pending {
    path: PathBuf,
    /// The file as it was when the load was asked, then as it was read.
    source: SourceId,
    state: State,
    progress: Arc<Progress>,
    /// Each with its place in the order of all attaches asked.
    deferred: Vec<(u64, Deferred)>,
    /// A read of the loading model was logged.
    warned: bool,
}

/// The engine's loading models.
pub struct AsyncModels {
    loader: Option<Loader>,
    started: bool,
    pending: HashMap<u64, Pending>,
    /// Commit order: the order of the requests.
    order: VecDeque<u64>,
    /// Attaches deferred so far.
    asked: u64,
    budget: usize,
    /// Models in whose nodes are held while their geometry goes up
    /// (scene/load_hold.rs): not ready until every one is prepared.
    holding: HashMap<u64, Hold>,
}

/// A model's held nodes, and how many of them were prepared at the last pump.
struct Hold {
    nodes: Vec<f64>,
    ready: usize,
}

impl Default for AsyncModels {
    fn default() -> Self {
        Self {
            loader: None,
            started: false,
            pending: HashMap::new(),
            order: VecDeque::new(),
            asked: 0,
            budget: DEFAULT_UPLOAD_BUDGET,
            holding: HashMap::new(),
        }
    }
}

fn debug_async() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(debug_assertions)
            || std::env::var("BLOOM_DEBUG_ASYNC").is_ok_and(|v| !v.is_empty() && v != "0")
    })
}

impl AsyncModels {
    /// Bytes of textures made a frame, at most; one texture is always made.
    pub fn set_upload_budget(&mut self, bytes: usize) {
        self.budget = bytes;
    }

    pub fn is_pending(&self, handle: f64) -> bool {
        self.pending.contains_key(&handle.to_bits())
    }

    /// Whether the model is in: false while it loads, and for a failed or
    /// unknown handle.
    pub fn is_ready(&self, models: &ModelManager, handle: f64) -> bool {
        !self.is_pending(handle)
            && !self.holding.contains_key(&handle.to_bits())
            && models.get(handle).is_some()
    }

    /// While the model's textures and buffers are being made: the meshes past
    /// the build step (`setModelCpuGeometry(false)`) and its mesh count. For tests.
    #[doc(hidden)]
    pub fn meshes_built(&self, handle: f64) -> Option<(usize, usize)> {
        match &self.pending.get(&handle.to_bits())?.state {
            State::Committing { model, built, .. } => Some((*built, model.meshes.len())),
            _ => None,
        }
    }

    /// The model's nodes are held while their geometry goes up (`load_hold.rs`).
    pub fn is_holding(&self, handle: f64) -> bool {
        self.holding.contains_key(&handle.to_bits())
    }

    /// The holds whose nodes are all prepared end now, at the start of a frame,
    /// each model's at once; their models are ready.
    fn end_holds(&mut self, scene: &mut SceneGraph) {
        self.holding.retain(|_, hold| {
            hold.ready = hold
                .nodes
                .iter()
                .filter(|&&node| scene.hold_ready(node))
                .count();
            if hold.ready < hold.nodes.len() {
                return true;
            }
            for &node in &hold.nodes {
                scene.release_hold(node);
            }
            false
        });
    }

    /// 0 to 1 while loading (reading and preparing the images is the first
    /// half, making them the second), 1 when in, -1 for a failed load or an
    /// unknown handle.
    pub fn progress(&self, models: &ModelManager, handle: f64) -> f64 {
        let Some(pending) = self.pending.get(&handle.to_bits()) else {
            if let Some(hold) = self.holding.get(&handle.to_bits()) {
                return 0.9 + 0.1 * hold.ready as f64 / hold.nodes.len().max(1) as f64;
            }
            return if models.get(handle).is_some() {
                1.0
            } else {
                -1.0
            };
        };
        let read = || {
            let images = pending.progress.images.load(Ordering::Relaxed);
            let prepared = pending.progress.prepared.load(Ordering::Relaxed);
            if images == 0 {
                0.0
            } else {
                0.5 * f64::from(prepared.min(images)) / f64::from(images)
            }
        };
        match &pending.state {
            State::Queued(_) => 0.0,
            State::Reading => read(),
            State::Following { leader } => {
                self.pending
                    .get(leader)
                    .map_or(0.0, |leader| match &leader.state {
                        State::Committing { total, made, .. } => {
                            0.5 + 0.4 * (*made as f64 / (*total).max(1) as f64)
                        }
                        _ => 0.0,
                    })
            }
            State::Committing { total, made, .. } => {
                0.5 + 0.4 * (*made as f64 / (*total).max(1) as f64)
            }
        }
    }

    /// A call that reads the model was made while it loads: say so once per
    /// handle where debugging is asked for. True when the handle is loading.
    pub fn read_while_loading(&mut self, handle: f64, call: &str) -> bool {
        let Some(pending) = self.pending.get_mut(&handle.to_bits()) else {
            return false;
        };
        if debug_async() && !std::mem::replace(&mut pending.warned, true) {
            eprintln!(
                "bloom: {call} on a model still loading (loadModelAsync): it reads as an empty \
                 model until isModelReady; wait for it"
            );
        }
        true
    }

    /// `bloom_scene_attach_model` of a loading model: kept for when it is in.
    /// False when the handle is not loading.
    pub fn defer_attach(
        &mut self,
        handle: f64,
        scene: &mut SceneGraph,
        node: f64,
        mesh: usize,
    ) -> bool {
        self.is_pending(handle)
            && self.defer(
                handle,
                Deferred::Attach {
                    node,
                    mesh,
                    set: scene.watch_sets(node),
                },
            )
    }

    /// `bloom_scene_attach_model_lod` of a loading model: kept for when it is in.
    pub fn defer_attach_lod(
        &mut self,
        handle: f64,
        node: f64,
        mesh: usize,
        lod: usize,
        max_coverage: f32,
    ) -> bool {
        self.defer(
            handle,
            Deferred::AttachLod {
                node,
                mesh,
                lod,
                max_coverage,
            },
        )
    }

    // An earlier attach to the same place is not dropped here: whether this one
    // can be done (its mesh exists, its model loads) is known when it is in.
    fn defer(&mut self, handle: f64, deferred: Deferred) -> bool {
        let Some(pending) = self.pending.get_mut(&handle.to_bits()) else {
            return false;
        };
        self.asked += 1;
        pending.deferred.push((self.asked, deferred));
        true
    }

    /// An attach to `node` was done now (`lod`: as that reduced-detail level):
    /// an earlier one kept for a loading model would undo it when the model is
    /// in, so it goes. Only for an attach that was done, not a refused one.
    pub fn attached_now(&mut self, node: f64, lod: Option<usize>) {
        self.forget((node.to_bits(), lod), u64::MAX);
    }

    /// The attaches to `place` asked before the `before`th go.
    fn forget(&mut self, place: Place, before: u64) {
        for pending in self.pending.values_mut() {
            pending
                .deferred
                .retain(|(asked, d)| *asked >= before || d.place() != place);
        }
    }

    /// The attaches kept for `handle`, whose model is in. The latest to each
    /// place that the model can do is done; what was asked earlier of the models
    /// still loading for that place goes, what was asked later is done after.
    fn attach_deferred(
        &mut self,
        handle: f64,
        deferred: Vec<(u64, Deferred)>,
        models: &ModelManager,
        scene: &mut SceneGraph,
    ) -> Vec<f64> {
        let mut attached = Vec::new();
        let Some(model) = models.get(handle) else {
            return attached;
        };
        let count = model.meshes.len();
        let mut last: HashMap<Place, u64> = HashMap::new();
        for (asked, d) in &deferred {
            if d.mesh() < count {
                last.insert(d.place(), *asked);
            } else {
                eprintln!(
                    "bloom: loadModelAsync: the model has {count} meshes; an attach of mesh {} \
                     asked while it loaded is not done",
                    d.mesh()
                );
            }
        }
        for (asked, d) in deferred {
            if last.get(&d.place()) != Some(&asked) {
                continue;
            }
            match &d {
                Deferred::Attach { node, mesh, set } => {
                    scene.attach_model_mesh_late(
                        *node,
                        Arc::clone(&model.meshes[*mesh]),
                        model.mesh_transform(*mesh),
                        model.mesh_cast_shadow(*mesh),
                        set.load(Ordering::Relaxed),
                    );
                    scene.set_node_joint(*node, model.mesh_joint(*mesh));
                    attached.push(*node);
                }
                Deferred::AttachLod {
                    node,
                    mesh,
                    lod,
                    max_coverage,
                } => scene.set_lod_model_mesh(
                    *node,
                    *lod,
                    Arc::clone(&model.meshes[*mesh]),
                    *max_coverage,
                ),
            }
            self.forget(d.place(), asked);
        }
        attached
    }

    /// Hold the nodes a model just went into until their geometry is up
    /// (`load_hold.rs`); the model is not ready meanwhile.
    fn hold(&mut self, bits: u64, nodes: Vec<f64>, scene: &mut SceneGraph) {
        let nodes: Vec<f64> = nodes
            .into_iter()
            .filter(|&node| scene.hold_node(node))
            .collect();
        if !nodes.is_empty() {
            self.holding.insert(bits, Hold { nodes, ready: 0 });
        }
    }

    /// Start loading the model file `path` (already resolved). Returns its
    /// handle, or 0 when the file cannot be read. Where no thread can be
    /// started the model loads now, as `loadModel`.
    pub fn request(
        &mut self,
        path: &Path,
        models: &mut ModelManager,
        renderer: &mut Renderer,
    ) -> f64 {
        // only asked about here: a loader thread reads it
        let meta = std::fs::File::open(path).and_then(|file| file.metadata());
        let Some(meta) = meta.ok().filter(|meta| meta.is_file()) else {
            eprintln!("bloom: loadModelAsync: cannot read {}", path.display());
            return 0.0;
        };
        let source = SourceId::of_file(&meta);
        let verify = if let Some(shared) = models.source_candidate(path, source) {
            let Some(inputs) = dependencies(&shared) else {
                let handle = models.models.alloc(shared);
                renderer.note_model_file(handle, path);
                return handle;
            };
            Some(inputs)
        } else {
            None
        };
        if !self.started {
            self.started = true;
            self.loader = Loader::start();
        }
        // the pipelines its first draws use build now, on the prewarm threads
        crate::renderer::lazy_pipeline::expect_scene_loads();
        if self.loader.is_none() {
            // SAFETY: an asset file, not rewritten while one model loads from it.
            let Ok(data) = (unsafe { crate::file_map::read(path) }) else {
                eprintln!("bloom: loadModelAsync: cannot read {}", path.display());
                return 0.0;
            };
            if !renderer.texture_streaming_on() {
                data.will_need_all();
            }
            return models.load_model_with_textures_from_source_path(&data, path, renderer);
        }
        let handle = models.models.reserve();
        renderer.note_model_file(handle, path);
        let bits = handle.to_bits();
        let leader = self
            .pending
            .iter()
            .find(|(_, p)| {
                p.path == path && p.source == source && !matches!(p.state, State::Following { .. })
            })
            .map(|(&leader, _)| leader);
        let progress = Arc::new(Progress::default());
        let state = match leader {
            Some(leader) => State::Following { leader },
            None => self.start_or_queue(bits, path, renderer, &progress, verify),
        };
        self.pending.insert(
            bits,
            Pending {
                path: path.to_path_buf(),
                source,
                state,
                progress,
                deferred: Vec::new(),
                warned: false,
            },
        );
        self.order.push_back(bits);
        handle
    }

    /// Models read or being built now (`loads_at_once`).
    fn in_flight(&self) -> usize {
        self.pending
            .values()
            .filter(|p| matches!(p.state, State::Reading | State::Committing { .. }))
            .count()
    }

    /// Read the model now if there is room for it (`loads_at_once`), else let it wait its turn.
    fn start_or_queue(
        &self,
        bits: u64,
        path: &Path,
        renderer: &Renderer,
        progress: &Arc<Progress>,
        verify: Option<Dependencies>,
    ) -> State {
        if self.in_flight() < loads_at_once() {
            let work = verify.map_or_else(|| read_model(renderer), Work::Verify);
            self.submit(bits, path, renderer, progress, work);
            State::Reading
        } else {
            State::Queued(verify)
        }
    }

    /// Where a load goes among the others: lower first (`loadModelAsync`'s
    /// default is 0), the first asked first among equals. Changeable while it
    /// loads: the loader threads take their next model by it, and the frames
    /// start and make the loads' textures and meshes in its order. A model that
    /// shares another's import (the same file) lends that load its priority when
    /// lower. False when `handle` is not loading.
    pub fn set_priority(&mut self, handle: f64, priority: f64) -> bool {
        let bits = handle.to_bits();
        let Some(pending) = self.pending.get(&bits) else {
            return false;
        };
        let priority = if priority.is_nan() { 0.0 } else { priority };
        pending
            .progress
            .priority
            .store(priority.to_bits(), Ordering::Relaxed);
        if let State::Following { leader } = pending.state {
            if let Some(leader) = self.pending.get(&leader) {
                if priority < leader.progress.priority() {
                    leader
                        .progress
                        .priority
                        .store(priority.to_bits(), Ordering::Relaxed);
                }
            }
        }
        true
    }

    /// The loads by priority, then in the order asked.
    fn by_priority(&self) -> Vec<u64> {
        let mut order: Vec<u64> = self.order.iter().copied().collect();
        order.sort_by(|a, b| {
            let priority = |bits| {
                self.pending
                    .get(bits)
                    .map_or(0.0, |p| p.progress.priority())
            };
            priority(a).total_cmp(&priority(b))
        });
        order
    }

    /// The models that waited their turn, by priority, while there is room.
    fn start_queued(&mut self, renderer: &Renderer) {
        for bits in self.by_priority() {
            let pending = &self.pending[&bits];
            let State::Queued(verify) = &pending.state else {
                continue;
            };
            let state = self.start_or_queue(
                bits,
                &pending.path,
                renderer,
                &pending.progress,
                verify.clone(),
            );
            if matches!(state, State::Queued(_)) {
                break;
            }
            self.pending.get_mut(&bits).unwrap().state = state;
        }
    }

    fn submit(
        &self,
        handle: u64,
        path: &Path,
        renderer: &Renderer,
        progress: &Arc<Progress>,
        work: Work,
    ) {
        let job = Job {
            handle,
            path: path.to_path_buf(),
            streaming: renderer.texture_streaming_floor(),
            cap: crate::models::max_model_texture_size(),
            features: renderer.device_features(),
            ray_queries: renderer.hw_rt_enabled,
            progress: progress.clone(),
            work,
        };
        if let Some(loader) = &self.loader {
            loader.jobs.push(job);
        }
    }

    /// `unloadModel` of a loading model: the load stops, what it made goes, and
    /// the handle becomes invalid. False when the handle is not loading.
    pub fn cancel(
        &mut self,
        handle: f64,
        models: &mut ModelManager,
        renderer: &mut Renderer,
    ) -> bool {
        let bits = handle.to_bits();
        let Some(pending) = self.pending.remove(&bits) else {
            return false;
        };
        self.order.retain(|&h| h != bits);
        pending.progress.cancelled.store(true, Ordering::Relaxed);
        if let State::Committing { slots, .. } = pending.state {
            release_slots(renderer, &slots);
        }
        models.models.release_reserved(handle);
        self.hand_over(bits, &pending.path, renderer);
        true
    }

    /// The load `leader` ended without a model to share: the first load that
    /// followed it reads the file itself, and the others follow that one.
    fn hand_over(&mut self, leader: u64, path: &Path, renderer: &Renderer) {
        let followers: Vec<u64> = self
            .order
            .iter()
            .copied()
            .filter(|h| {
                matches!(self.pending.get(h), Some(Pending { state: State::Following { leader: l }, .. }) if *l == leader)
            })
            .collect();
        let Some((&first, rest)) = followers.split_first() else {
            return;
        };
        let progress = self.pending[&first].progress.clone();
        let state = self.start_or_queue(first, path, renderer, &progress, None);
        self.pending.get_mut(&first).unwrap().state = state;
        for h in rest {
            self.pending.get_mut(h).unwrap().state = State::Following { leader: first };
        }
    }

    fn fail(&mut self, bits: u64, models: &mut ModelManager, renderer: &mut Renderer) {
        let Some(pending) = self.pending.remove(&bits) else {
            return;
        };
        self.order.retain(|&h| h != bits);
        eprintln!(
            "bloom: loadModelAsync: cannot load {}",
            pending.path.display()
        );
        if let State::Committing { slots, .. } = &pending.state {
            release_slots(renderer, slots);
        }
        models.models.release_reserved(f64::from_bits(bits));
        // the ones that waited on this load fail with it, as a load of the file would
        let followers: Vec<u64> = self
            .pending
            .iter()
            .filter(|(_, p)| matches!(p.state, State::Following { leader } if leader == bits))
            .map(|(&h, _)| h)
            .collect();
        for h in followers {
            self.fail(h, models, renderer);
        }
    }

    /// The frame's share: take what the loader threads finished, make textures
    /// up to the budget, and put the finished models into their handles.
    pub fn pump(
        &mut self,
        models: &mut ModelManager,
        renderer: &mut Renderer,
        scene: &mut SceneGraph,
    ) {
        let finished: Vec<Done> = match &self.loader {
            Some(loader) => loader.done.try_iter().collect(),
            None => Vec::new(),
        };
        for done in finished {
            let Some(pending) = self.pending.get_mut(&done.handle) else {
                continue; // cancelled: what was prepared is dropped
            };
            match done.result {
                Loaded::Verified(inputs) => {
                    // Hold only fingerprints across the wait. The last handle may have gone.
                    let shared = inputs.and_then(|checked| {
                        models
                            .source_candidate(&pending.path, pending.source)
                            .filter(|m| {
                                dependencies(m).is_some_and(|live| Arc::ptr_eq(&live, &checked))
                            })
                    });
                    if let Some(shared) = shared {
                        let pending = self.pending.remove(&done.handle).unwrap();
                        self.order.retain(|&h| h != done.handle);
                        self.publish(done.handle, pending, shared, models, renderer, scene);
                    } else {
                        let (path, progress) = (pending.path.clone(), pending.progress.clone());
                        self.submit(
                            done.handle,
                            &path,
                            renderer,
                            &progress,
                            read_model(renderer),
                        );
                    }
                }
                Loaded::Model(Some((source, model, textures, geometry))) => {
                    pending.source = source;
                    let count = textures.len();
                    pending.state = State::Committing {
                        model,
                        total: textures.iter().map(Tex::upload_bytes).sum(),
                        textures,
                        slots: Vec::with_capacity(count),
                        shares: ModelShares::default(),
                        made: 0,
                        waiting: false,
                        geometry,
                        built: 0,
                    };
                }
                Loaded::Model(None) => self.fail(done.handle, models, renderer),
                Loaded::Image { index, tex } => {
                    if let State::Committing {
                        textures, waiting, ..
                    } = &mut pending.state
                    {
                        textures[index] = *tex;
                        *waiting = false;
                    }
                }
            }
        }
        self.end_holds(scene);
        if self.pending.is_empty() {
            scene.no_attach_waits();
            return;
        }
        self.start_queued(renderer);
        // the shared-texture calls note what they take for a `loadModel` in
        // progress; none is, so the note is cleared again at the end
        renderer.shared_import_begin();
        let budget = self.budget;
        // the frame's main-thread share for loads, shared with the held nodes' uploads
        let ms = scene.load_hold_budget_ms();
        let frame = crate::Instant::now();
        let over = |frame: crate::Instant| frame.elapsed().as_secs_f64() * 1000.0 >= ms;
        let mut spent = 0usize;
        let mut made_any = false;
        let mut finished_now = 0;
        'models: for bits in self.by_priority() {
            let Some(pending) = self.pending.get_mut(&bits) else {
                continue;
            };
            let State::Committing {
                model,
                textures,
                slots,
                shares,
                total,
                made,
                waiting,
                geometry,
                built,
                ..
            } = &mut pending.state
            else {
                continue;
            };
            while slots.len() < textures.len() {
                if *waiting {
                    continue 'models;
                }
                let index = slots.len();
                let cost = textures[index].cost(renderer);
                if cost > 0 && made_any && (spent.saturating_add(cost) > budget || over(frame)) {
                    break 'models; // the budget is spent: on next frame
                }
                let tex = std::mem::replace(&mut textures[index], Tex::Failed);
                // (a texture read again was not in the total)
                *made = (*made + tex.upload_bytes()).min(*total);
                match commit(tex, renderer, shares) {
                    Ok(slot) => {
                        renderer.note_model_texture(slot, Some(&pending.path));
                        slots.push(slot);
                    }
                    Err(staged) => {
                        *waiting = true;
                        let (path, progress) = (pending.path.clone(), pending.progress.clone());
                        self.submit(
                            bits,
                            &path,
                            renderer,
                            &progress,
                            Work::Image { index, staged },
                        );
                        continue 'models;
                    }
                }
                spent += cost;
                made_any |= cost > 0;
            }
            // then the meshes' buffers (setModelCpuGeometry(false), and the skinned meshes' switch), a
            // mesh at a time
            while *built < model.meshes.len() {
                if made_any && over(frame) {
                    break 'models;
                }
                let index = *built;
                *built += 1;
                let Some(prepared) = geometry.rigid[index].take() else {
                    continue;
                };
                let old = Arc::clone(&model.meshes[index]);
                let left_out =
                    prepared.skinned_switch && model.left_out(&old, renderer.skin_lod_first());
                if left_out || !old.takes(&prepared, renderer) {
                    continue; // it keeps its CPU geometry
                }
                let mut mesh = Arc::clone(&old);
                // (the model's places of it, and `old`, share it: one copy, its CPU geometry dropped below)
                let data = Arc::make_mut(&mut mesh);
                data.upload_prepared(renderer, prepared);
                made_any = true;
                for place in model.meshes.iter_mut() {
                    if Arc::ptr_eq(place, &old) {
                        *place = Arc::clone(&mesh);
                    }
                }
            }
            self.finish(bits, models, renderer, scene);
            give_back_freed();
            finished_now += 1;
            if FINISHES_A_FRAME.is_some_and(|most| finished_now >= most) {
                break;
            }
        }
        renderer.shared_import_end(true);
        scene.load_hold_spent(frame.elapsed().as_secs_f64() * 1000.0);
        // the room the finished models left
        self.start_queued(renderer);
    }

    fn finish(
        &mut self,
        bits: u64,
        models: &mut ModelManager,
        renderer: &mut Renderer,
        scene: &mut SceneGraph,
    ) {
        let Some(mut pending) = self.pending.remove(&bits) else {
            return;
        };
        self.order.retain(|&h| h != bits);
        let State::Committing {
            model,
            slots,
            geometry,
            ..
        } = std::mem::replace(&mut pending.state, State::Reading)
        else {
            return;
        };
        let mut model = *model;
        remap_textures(&mut model, &slots);
        model.release_cpu_geometry(renderer);
        for (mesh, key) in model.meshes.iter().zip(geometry.keys) {
            if let Some(key) = key.filter(|_| mesh.gpu_only().is_none()) {
                scene.note_geometry_key(mesh, key);
            }
        }
        models.remember_source(&pending.path, pending.source, &model);
        self.publish(bits, pending, model, models, renderer, scene);
    }

    fn publish(
        &mut self,
        bits: u64,
        pending: Pending,
        model: ModelData,
        models: &mut ModelManager,
        renderer: &mut Renderer,
        scene: &mut SceneGraph,
    ) {
        let inputs = dependencies(&model);
        let handle = f64::from_bits(bits);
        if models.models.fill(handle, model) {
            let nodes = self.attach_deferred(handle, pending.deferred, models, scene);
            self.hold(bits, nodes, scene);
        }
        // A follower may have arrived after the worker read an older buffer.
        let followers: Vec<u64> = self
            .order
            .iter()
            .copied()
            .filter(|h| {
                matches!(self.pending.get(h), Some(Pending { state: State::Following { leader }, .. }) if *leader == bits)
            })
            .collect();
        for follower in followers {
            if let Some(inputs) = &inputs {
                let state = self.start_or_queue(
                    follower,
                    &pending.path,
                    renderer,
                    &self.pending[&follower].progress,
                    Some(inputs.clone()),
                );
                self.pending.get_mut(&follower).unwrap().state = state;
                continue;
            }
            let follower_handle = f64::from_bits(follower);
            let Some(shared) = models.get(handle).cloned() else {
                self.fail(follower, models, renderer);
                continue;
            };
            let Some(waiting) = self.pending.remove(&follower) else {
                continue;
            };
            self.order.retain(|&h| h != follower);
            if models.models.fill(follower_handle, shared) {
                let nodes = self.attach_deferred(follower_handle, waiting.deferred, models, scene);
                self.hold(follower, nodes, scene);
            }
        }
    }
}

/// Reading a whole model, the textures shared now left out.
fn read_model(renderer: &Renderer) -> Work {
    Work::Model {
        shared: Arc::new(renderer.shared_texture_keys()),
    }
}

/// A model's hold on its texture slots goes (a cancelled or failed load).
fn release_slots(renderer: &mut Renderer, slots: &[u32]) {
    let mut seen = HashSet::new();
    for &slot in slots {
        if slot != 0 && seen.insert(slot) {
            renderer.release_model_texture(slot);
        }
    }
}

/// Make one texture; its slot (0, the white texture, when it cannot be made, as
/// `loadModel` gives). `Err`: the texture it shared was unloaded since the load
/// was asked, and the image has to be prepared after all.
fn commit(
    tex: Tex,
    renderer: &mut Renderer,
    shares: &mut ModelShares,
) -> Result<u32, Box<StagedTexture>> {
    Ok(match tex {
        Tex::Failed => 0,
        Tex::Rgba(chain) => renderer.register_texture_mip_chain(&chain),
        Tex::Inline(staged) => staged.register(renderer),
        Tex::Shared { key, staged } => {
            return renderer
                .shared_texture_hold(shares, Some(key))
                .ok_or_else(|| Box::new(staged));
        }
        Tex::Compressed {
            prepared,
            key,
            own,
            is_normal,
            is_srgb,
        } => {
            // another model may have made it since the load was asked
            if let Some(slot) = renderer.shared_texture_hold(shares, key) {
                return Ok(slot);
            }
            match renderer.register_prepared_compressed(prepared, is_normal, is_srgb) {
                Some(slot) => {
                    if own {
                        renderer.shared_texture_register(shares, key, slot);
                    }
                    slot
                }
                None => 0,
            }
        }
    })
}

/// Point a staged model's texture references (1-based staged indices; 0 is the
/// white texture, as the importer writes it) at the renderer slots made for them.
pub(crate) fn remap_textures(model: &mut ModelData, slots: &[u32]) {
    model.map_texture_indices(|index| {
        if let Some(i) = *index {
            *index = Some(match i as usize {
                0 => 0,
                s => slots.get(s - 1).copied().unwrap_or(0),
            });
        }
    });
}

#[cfg(test)]
#[path = "models_async_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "models_async_stall_bench.rs"]
mod stall_bench;
