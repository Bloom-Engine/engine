//! Models loaded on threads (`loadModelAsync`).
//!
//! `loadModel` reads, parses and uploads a model in one call on the main
//! thread: a scene switch that loads a few hundred megabytes of models stops
//! the game for seconds. Here the call returns a model handle at once. Loader
//! threads read the file, parse it with the staged importer (the world
//! streamer's) and prepare every image (the KTX2 levels to upload, or decoded
//! texels with their mips). The main thread then makes the textures at the
//! start of each frame, no more than the upload budget a frame
//! (`setModelUploadBudget`; one is always made, however large), then, within the
//! same budget, the vertex and index buffers of the meshes that scene nodes wait
//! for (encoded on the loader threads), and puts the model into its handle when
//! the last one is in. The result is what `loadModel` makes of the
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
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};

use crate::gpu;
use crate::models::{MeshData, ModelData, ModelManager, SourceId};
use crate::renderer::shared_textures::{ModelShares, SharedTextureKey};
use crate::renderer::texture_store::{block_format_supported, build_rgba_mip_chain, RgbaMipChain};
use crate::renderer::texture_streaming::{prepare_compressed, PreparedCompressed, StreamSource};
use crate::renderer::Renderer;
use crate::scene::mesh_buffers::{EncodedMesh, MeshBuffers};
use crate::scene::{SceneGeometryKey, SceneGraph};
use crate::staging::StagedTexture;

/// Upload bytes a frame by default (`setModelUploadBudget`).
pub const DEFAULT_UPLOAD_BUDGET: usize = 64 << 20;
/// Loader threads.
const THREADS: usize = 2;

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
/// (`shared_textures::image_key`): its content hash and use, never for an
/// image that feeds an alpha mask.
fn share_key(staged: &StagedTexture) -> Option<SharedTextureKey> {
    if staged.feeds_alpha_mask || staged.alpha_coverage_reference.is_some() {
        return None;
    }
    let hash = staged.source.as_ref()?.content_hash?;
    Some((hash, staged.is_normal, staged.is_srgb))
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
/// `features`, the device's; `shared`, the keys of the textures shared when the
/// load was asked.
pub(crate) fn prepare(
    staged: StagedTexture,
    model: &Path,
    streaming: bool,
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
    let key = share_key(&staged);
    if let Some(key) = key.filter(|key| shared.contains(key)) {
        return Tex::Shared { key, staged };
    }
    if !staged.feeds_alpha_mask {
        let stream_source = StreamSource {
            path: source.path.clone(),
            offset: source.offset,
            length: source.length,
        };
        // only an image inside the model's own file streams (`loadModel` has no
        // file range for the others); blocks the device does not take are decoded
        let prepared = prepare_compressed(&stream_source, streaming && own)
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
            let Some(image) = crate::models::decode_image_rgba(&bytes, &name) else {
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
    streaming: bool,
    features: gpu::Features,
    progress: Arc<Progress>,
    work: Work,
}

enum Work {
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

/// How far a loader thread is with a model; also how it is told to stop.
#[derive(Default)]
struct Progress {
    cancelled: AtomicBool,
    images: AtomicU32,
    prepared: AtomicU32,
}

struct Done {
    handle: u64,
    result: Loaded,
}

/// A model file read on a loader thread.
struct Read {
    source: SourceId,
    model: ModelData,
    textures: Vec<Tex>,
    /// Of each of the model's meshes.
    meshes: Vec<Arc<EncodedMesh>>,
}

enum Loaded {
    /// The file read (as identified when it was opened) and its images.
    Model(Option<Read>),
    Image {
        index: usize,
        tex: Box<Tex>,
    },
}

fn run_job(job: Job) -> Done {
    let handle = job.handle;
    let result = match job.work {
        Work::Model { shared } => Loaded::Model(load_model(
            &job.path,
            job.streaming,
            job.features,
            &shared,
            &job.progress,
        )),
        Work::Image { index, staged } => Loaded::Image {
            index,
            tex: Box::new(prepare(
                *staged,
                &job.path,
                job.streaming,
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
    streaming: bool,
    features: gpu::Features,
    shared: &HashSet<SharedTextureKey>,
    progress: &Progress,
) -> Option<Read> {
    if progress.cancelled.load(Ordering::Relaxed) {
        return None;
    }
    // SAFETY: an asset file, not rewritten while one model loads from it.
    let (data, meta) = unsafe { crate::file_map::read_with_metadata(path) }.ok()?;
    let staged = crate::models::load_gltf_staged_referenced(&data, path)?;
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
            features,
            shared,
            &mut decoded,
        ));
        progress.prepared.fetch_add(1, Ordering::Relaxed);
    }
    let mut meshes = Vec::with_capacity(staged.model.meshes.len());
    // (a primitive placed many times is encoded once)
    let mut encoded: HashMap<*const MeshData, Arc<EncodedMesh>> = HashMap::new();
    for mesh in &staged.model.meshes {
        if progress.cancelled.load(Ordering::Relaxed) {
            return None;
        }
        let encoded = encoded
            .entry(Arc::as_ptr(mesh))
            .or_insert_with(|| Arc::new(EncodedMesh::of(mesh)));
        meshes.push(encoded.clone());
    }
    Some(Read {
        source: SourceId::of_file(&meta),
        model: staged.model,
        textures,
        meshes,
    })
}

struct Loader {
    jobs: Sender<Job>,
    done: Receiver<Done>,
}

impl Loader {
    /// `None` where threads cannot be started (the web).
    fn start() -> Option<Self> {
        if cfg!(target_arch = "wasm32") {
            return None;
        }
        let (jobs, inbox) = channel::<Job>();
        let (outbox, done) = channel::<Done>();
        let inbox = Arc::new(Mutex::new(inbox));
        for index in 0..THREADS {
            let (inbox, outbox) = (inbox.clone(), outbox.clone());
            std::thread::Builder::new()
                .name(format!("bloom-model-load-{index}"))
                .spawn(move || loop {
                    let job = match inbox.lock().unwrap().recv() {
                        Ok(job) => job,
                        Err(_) => break,
                    };
                    if outbox.send(run_job(job)).is_err() {
                        break;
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

/// A mesh of the model, and whether it is for a reduced-detail level (whose
/// buffers are for drawing only).
type BufferUse = (usize, bool);

/// A loading model's meshes: encoded, and the buffers made of them so far.
#[derive(Default)]
struct Meshes {
    encoded: Vec<Arc<EncodedMesh>>,
    /// By geometry, and whether for a reduced-detail level.
    made: HashMap<(SceneGeometryKey, bool), MeshBuffers>,
}

impl Deferred {
    fn place(&self) -> Place {
        match self {
            Deferred::Attach { node, .. } => (node.to_bits(), None),
            Deferred::AttachLod { node, lod, .. } => (node.to_bits(), Some(*lod)),
        }
    }

    /// The buffers the attach needs.
    fn buffers(&self) -> BufferUse {
        (self.mesh(), matches!(self, Deferred::AttachLod { .. }))
    }

    fn node(&self) -> f64 {
        match self {
            Deferred::Attach { node, .. } | Deferred::AttachLod { node, .. } => *node,
        }
    }

    fn mesh(&self) -> usize {
        match self {
            Deferred::Attach { mesh, .. } | Deferred::AttachLod { mesh, .. } => *mesh,
        }
    }
}

enum State {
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
        /// Made after the textures.
        meshes: Meshes,
        total: usize,
        made: usize,
        /// The next texture is with a loader thread again (`Work::Image`).
        waiting: bool,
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
        !self.is_pending(handle) && models.get(handle).is_some()
    }

    /// 0 to 1 while loading (reading and preparing the images is the first
    /// half, making them the second), 1 when in, -1 for a failed load or an
    /// unknown handle.
    pub fn progress(&self, models: &ModelManager, handle: f64) -> f64 {
        let Some(pending) = self.pending.get(&handle.to_bits()) else {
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
            State::Reading => read(),
            State::Following { leader } => {
                self.pending
                    .get(leader)
                    .map_or(0.0, |leader| match &leader.state {
                        State::Committing { total, made, .. } => {
                            0.5 + 0.5 * (*made as f64 / (*total).max(1) as f64)
                        }
                        _ => 0.0,
                    })
            }
            State::Committing { total, made, .. } => {
                0.5 + 0.5 * (*made as f64 / (*total).max(1) as f64)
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
        meshes: &Meshes,
        models: &ModelManager,
        scene: &mut SceneGraph,
    ) {
        let Some(model) = models.get(handle) else {
            return;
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
            let (index, lod) = d.buffers();
            let key = meshes.encoded[index].key;
            let buffers = meshes.made.get(&(key, lod));
            match &d {
                Deferred::Attach { node, mesh, set } => {
                    scene.attach_model_mesh_late(
                        *node,
                        Arc::clone(&model.meshes[*mesh]),
                        model.mesh_transform(*mesh),
                        model.mesh_cast_shadow(*mesh),
                        set.load(Ordering::Relaxed),
                    );
                    if let Some(buffers) = buffers {
                        scene.give_mesh_buffers(*node, key, buffers);
                    }
                }
                Deferred::AttachLod {
                    node,
                    mesh,
                    lod,
                    max_coverage,
                } => {
                    let shared = &model.meshes[*mesh];
                    if let Some(buffers) = buffers {
                        scene.note_lod_buffers(shared, buffers.clone());
                    }
                    scene.set_lod_model_mesh(*node, *lod, Arc::clone(shared), *max_coverage);
                }
            }
            self.forget(d.place(), asked);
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
        if let Some(shared) = models.share_source(path, source) {
            return models.models.alloc(shared);
        }
        if !self.started {
            self.started = true;
            self.loader = Loader::start();
        }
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
            None => {
                self.submit(bits, path, renderer, &progress, read_model(renderer));
                State::Reading
            }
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
            streaming: renderer.texture_streaming_on(),
            features: renderer.device_features(),
            progress: progress.clone(),
            work,
        };
        if let Some(loader) = &self.loader {
            // the threads live as long as the loader; a send fails only if one panicked
            let _ = loader.jobs.send(job);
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
        self.submit(first, path, renderer, &progress, read_model(renderer));
        self.pending.get_mut(&first).unwrap().state = State::Reading;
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
                Loaded::Model(Some(read)) => {
                    pending.source = read.source;
                    let textures = read.textures;
                    let count = textures.len();
                    pending.state = State::Committing {
                        model: Box::new(read.model),
                        total: textures.iter().map(Tex::upload_bytes).sum(),
                        textures,
                        slots: Vec::with_capacity(count),
                        shares: ModelShares::default(),
                        meshes: Meshes {
                            encoded: read.meshes,
                            made: HashMap::new(),
                        },
                        made: 0,
                        waiting: false,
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
        if self.pending.is_empty() {
            scene.no_attach_waits();
            return;
        }
        // the shared-texture calls note what they take for a `loadModel` in
        // progress; none is, so the note is cleared again at the end
        renderer.shared_import_begin();
        let budget = self.budget;
        let mut spent = 0usize;
        let mut made_any = false;
        let order: Vec<u64> = self.order.iter().copied().collect();
        'models: for bits in order {
            let Some(pending) = self.pending.get_mut(&bits) else {
                continue;
            };
            let State::Committing {
                textures,
                slots,
                shares,
                total,
                made,
                waiting,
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
                if cost > 0 && made_any && spent.saturating_add(cost) > budget {
                    break 'models; // the budget is spent: on next frame
                }
                let tex = std::mem::replace(&mut textures[index], Tex::Failed);
                // (a texture read again was not in the total)
                *made = (*made + tex.upload_bytes()).min(*total);
                match commit(tex, renderer, shares) {
                    Ok(slot) => slots.push(slot),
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
            for wanted in self.buffers_wanted(bits, scene) {
                let Some(Pending {
                    state: State::Committing { model, meshes, .. },
                    ..
                }) = self.pending.get_mut(&bits)
                else {
                    break;
                };
                let (index, lod) = wanted;
                let (Some(mesh), Some(encoded)) =
                    (model.meshes.get(index), meshes.encoded.get(index))
                else {
                    continue; // (an attach of a mesh the model does not have)
                };
                if mesh.vertices.is_empty()
                    || mesh.indices.is_empty()
                    || meshes.made.contains_key(&(encoded.key, lod))
                    || (!lod && scene.holds_geometry(encoded.key))
                {
                    continue;
                }
                let cost = encoded.upload_bytes(mesh);
                if made_any && spent.saturating_add(cost) > budget {
                    break 'models;
                }
                let buffers = scene.make_mesh_buffers(&renderer.device, mesh, encoded, lod);
                meshes.made.insert((encoded.key, lod), buffers);
                spent += cost;
                made_any = true;
            }
            self.finish(bits, models, scene);
        }
        renderer.shared_import_end(true);
    }

    /// What the attaches waiting for `bits` (its own, and those of the loads
    /// that follow it) need on the GPU when it is in: the meshes of the nodes the
    /// next prepare would upload. A hidden node gets its buffers when it shows.
    fn buffers_wanted(&self, bits: u64, scene: &SceneGraph) -> Vec<BufferUse> {
        let mut wanted: Vec<BufferUse> = self
            .pending
            .iter()
            .filter(|(&h, p)| {
                h == bits || matches!(p.state, State::Following { leader } if leader == bits)
            })
            .flat_map(|(_, p)| &p.deferred)
            .filter(|(_, d)| scene.prepares_node(d.node()))
            .map(|(_, d)| d.buffers())
            .collect();
        wanted.sort_unstable();
        wanted.dedup();
        wanted
    }

    fn finish(&mut self, bits: u64, models: &mut ModelManager, scene: &mut SceneGraph) {
        let Some(pending) = self.pending.remove(&bits) else {
            return;
        };
        self.order.retain(|&h| h != bits);
        let State::Committing {
            model,
            slots,
            meshes,
            ..
        } = pending.state
        else {
            return;
        };
        let mut model = *model;
        remap_textures(&mut model, &slots);
        for (mesh, encoded) in model.meshes.iter().zip(&meshes.encoded) {
            scene.note_geometry_key(mesh, encoded.key);
        }
        models.remember_source(&pending.path, pending.source, &model);
        let handle = f64::from_bits(bits);
        if models.models.fill(handle, model) {
            self.attach_deferred(handle, pending.deferred, &meshes, models, scene);
        }
        // the loads of the same file that waited: they share this import
        let followers: Vec<u64> = self
            .order
            .iter()
            .copied()
            .filter(|h| {
                matches!(self.pending.get(h), Some(Pending { state: State::Following { leader }, .. }) if *leader == bits)
            })
            .collect();
        for follower in followers {
            let follower_handle = f64::from_bits(follower);
            let Some(shared) = models.share_source(&pending.path, pending.source) else {
                break; // (the model just remembered is alive, so it is shared)
            };
            let Some(waiting) = self.pending.remove(&follower) else {
                continue;
            };
            self.order.retain(|&h| h != follower);
            if models.models.fill(follower_handle, shared) {
                self.attach_deferred(follower_handle, waiting.deferred, &meshes, models, scene);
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
