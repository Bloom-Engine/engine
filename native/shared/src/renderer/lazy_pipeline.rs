//! Pipelines that compile when they are first used, or ahead of that on
//! background threads.
//!
//! Creating a pipeline compiles its shaders for the GPU (on Metal: WGSL ->
//! MSL -> `newLibraryWithSource`, synchronously). `Renderer::new` used to
//! create every pipeline of every feature up front, one after another: 57
//! pipelines and ~10.8 s on an M1 Max with a cold shader cache, of which a
//! game at the Medium preset used 16. A `LazyRenderPipeline` keeps an owned
//! copy of its descriptor (shader modules and layouts are reference-counted
//! handles) and compiles on the first `Deref`, so a feature that never runs
//! never compiles. `prewarm` compiles a set of pipelines in parallel on
//! background threads; a draw that needs one of them waits for that one only.
//!
//! Correctness never depends on prewarming: whatever path a frame takes, its
//! pipelines are built on first use. Prewarming (`Renderer::prewarm_pipelines`)
//! only decides when.
//!
//! `BLOOM_PIPELINE_LOG=1` prints each compile with its time and thread, so a
//! compile on the render thread (a hitch) shows up.

use crate::gpu;
use std::ops::Deref;
use std::sync::{Arc, Mutex, OnceLock};

#[cfg(not(target_arch = "wasm32"))]
pub(super) type Init<P> = Box<dyn FnOnce() -> P + Send>;
// wgpu objects are not Send on the web; nothing is built off-thread there.
#[cfg(target_arch = "wasm32")]
pub(super) type Init<P> = Box<dyn FnOnce() -> P>;

type Override<'a> = (&'a gpu::RenderPipeline, Option<&'a gpu::ShaderModule>);
#[cfg(not(target_arch = "wasm32"))]
type Recipe<P> = Box<dyn Fn(Option<Override<'_>>) -> P + Send>;
#[cfg(target_arch = "wasm32")]
type Recipe<P> = Box<dyn Fn(Option<Override<'_>>) -> P>;

enum Builder<P> {
    Once(Mutex<Option<Init<P>>>),
    Skin(Box<SkinBuilder<P>>),
}

// Only opted-in render pipelines keep a second pipeline and a reusable recipe.
struct SkinBuilder<P> {
    build: Mutex<Recipe<P>>,
    pipeline: OnceLock<P>,
}

struct Inner<P> {
    label: String,
    cell: OnceLock<P>,
    init: Builder<P>,
    /// A scene pipeline's twin with the impulse bend in its vertex stage (`BLOOM_BEND`), used
    /// in its place once a game bends a model (`bend_in_use`).
    bent: Option<Box<Bent<P>>>,
}

struct Bent<P> {
    init: Mutex<Option<Init<P>>>,
    cell: OnceLock<P>,
}

/// Whether a model has been bent in the impulse field in this process (`setModelImpulseBend`).
/// Until then the scene pipelines are built without the bend (`override BLOOM_BEND` in
/// shaders/common/impulse_bend.wgsl), so a game that bends nothing pays nothing in its vertex
/// stages; from then on every scene pipeline is its bent twin, built on first use.
static BEND_IN_USE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn bend_in_use() -> bool {
    BEND_IN_USE.load(std::sync::atomic::Ordering::Relaxed)
}

/// From now on, the scene pipelines bend: the prewarm and the fabrics' warm-up see the change
/// and compile the twins.
pub(crate) fn use_bend() {
    BEND_IN_USE.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// The vertex entry point of the scene shader: the pipelines that have a bent twin.
const BENDABLE_ENTRY: &str = "vs_main_scene";

/// A pipeline built on first use. Derefs to the wgpu pipeline; cloning shares it.
pub struct Lazy<P>(Arc<Inner<P>>);

impl<P> Clone for Lazy<P> {
    fn clone(&self) -> Self {
        Lazy(self.0.clone())
    }
}

pub type LazyRenderPipeline = Lazy<gpu::RenderPipeline>;
pub type LazyComputePipeline = Lazy<gpu::ComputePipeline>;

impl<P> Lazy<P> {
    pub(super) fn from_init(label: String, init: Init<P>) -> Self {
        Lazy(Arc::new(Inner {
            label,
            cell: OnceLock::new(),
            init: Builder::Once(Mutex::new(Some(init))),
            bent: None,
        }))
    }

    /// An already-built pipeline (one created at runtime, where it is needed at once).
    pub fn ready(pipeline: P) -> Self {
        let cell = OnceLock::new();
        let _ = cell.set(pipeline);
        Lazy(Arc::new(Inner {
            label: String::new(),
            cell,
            init: Builder::Once(Mutex::new(None)),
            bent: None,
        }))
    }

    /// The pipeline, compiling it on this thread unless it is built or being built: once a
    /// model is bent (`bend_in_use`), a scene pipeline's bent twin.
    pub fn get(&self) -> &P {
        match &self.0.bent {
            Some(bent) if bend_in_use() => bent.cell.get_or_init(|| {
                let build = bent
                    .init
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
                    .expect("bent pipeline initializer already taken");
                self.compile(build)
            }),
            _ => self.plain(),
        }
    }

    /// The pipeline without the bend, whatever `bend_in_use` says.
    fn plain(&self) -> &P {
        self.0.cell.get_or_init(|| match &self.0.init {
            Builder::Skin(skin) => {
                let build = skin.build.lock().unwrap_or_else(|e| e.into_inner());
                self.compile(|| build(None))
            }
            Builder::Once(init) => {
                let build = init
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
                    .expect("lazy pipeline initializer already taken");
                self.compile(build)
            }
        })
    }

    fn compile(&self, build: impl FnOnce() -> P) -> P {
        let started = crate::Instant::now();
        let pipeline = build();
        let first_use = std::thread::current().name() != Some("bloom-pipeline-warm");
        counts::note(started.elapsed(), first_use);
        if log_enabled() {
            let thread = std::thread::current();
            eprintln!(
                "bloom: pipeline {} compiled in {:.1} ms, {}",
                self.0.label,
                started.elapsed().as_secs_f64() * 1000.0,
                match thread.name() {
                    Some("bloom-pipeline-warm") => "a prewarm thread",
                    _ => "first use (the thread waited)",
                }
            );
        }
        pipeline
    }

    pub fn is_built(&self) -> bool {
        match &self.0.bent {
            Some(bent) if bend_in_use() => bent.cell.get().is_some(),
            _ => self.0.cell.get().is_some(),
        }
    }

    /// Whether this pipeline has a bent twin (a scene pipeline).
    #[cfg(test)]
    pub(super) fn bendable(&self) -> bool {
        self.0.bent.is_some()
    }

    pub fn label(&self) -> &str {
        &self.0.label
    }
}

impl<P> Deref for Lazy<P> {
    type Target = P;
    fn deref(&self) -> &P {
        self.get()
    }
}

fn log_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("BLOOM_PIPELINE_LOG").is_some())
}

// ------------------------------------------------------------ creating, with retries

/// How often a pipeline the driver failed to compile is tried again.
const COMPILE_ATTEMPTS: u32 = 4;

/// `create` (a pipeline creation) with its errors caught: a pipeline the driver could not compile
/// (an internal or out-of-memory error) is tried again a few times, and one that still fails, or
/// that wgpu rejects, ends the app with the pipeline's name and wgpu's message.
///
/// The retries are for small devices: on a 2 GB Apple TV HD (A8) under memory pressure the
/// system can stop Metal's shader compiler service in the middle of a compile, and the pipeline
/// then fails with an internal error that the next attempt doesn't have. Uncaught, that error went
/// to wgpu's default handler, which panics without saying which pipeline it was (tvOS 1.0 (13) of
/// a game aborted at launch on App Review's Apple TV HD in a prewarm thread this way).
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn create_checked<P>(
    device: &gpu::Device,
    label: Option<&str>,
    create: impl Fn() -> P,
) -> P {
    let name = label.unwrap_or("(unlabeled)");
    // Before, too: a driver that dies in its compiler never gets to "compiled in".
    if log_enabled() {
        eprintln!("bloom: pipeline {name} compiling");
    }
    for attempt in 1..=COMPILE_ATTEMPTS {
        // error scopes are per thread, so a prewarm thread only catches its own pipeline's errors
        let oom = device.push_error_scope(gpu::ErrorFilter::OutOfMemory);
        let internal = device.push_error_scope(gpu::ErrorFilter::Internal);
        let validation = device.push_error_scope(gpu::ErrorFilter::Validation);
        let pipeline = create();
        let rejected = resolved(validation.pop());
        let failed = resolved(internal.pop()).or(resolved(oom.pop()));
        if let Some(err) = rejected {
            panic!("bloom: pipeline {name} is invalid: {err}");
        }
        match failed {
            None => return pipeline,
            Some(err) if attempt < COMPILE_ATTEMPTS => {
                eprintln!(
                    "bloom: pipeline {name} failed to compile (attempt {attempt} of {COMPILE_ATTEMPTS}), trying again: {err}"
                );
                std::thread::sleep(std::time::Duration::from_millis(100 * attempt as u64));
            }
            Some(err) => {
                panic!("bloom: pipeline {name} failed to compile {COMPILE_ATTEMPTS} times: {err}")
            }
        }
    }
    unreachable!()
}

/// The web: wgpu's error scopes resolve asynchronously there, so errors go to the device's handler.
#[cfg(target_arch = "wasm32")]
pub(super) fn create_checked<P>(
    _device: &gpu::Device,
    _label: Option<&str>,
    create: impl Fn() -> P,
) -> P {
    create()
}

/// The result of an error scope's `pop()`: on native wgpu-core the future is ready at once.
#[cfg(not(target_arch = "wasm32"))]
fn resolved(future: impl std::future::Future<Output = Option<gpu::Error>>) -> Option<gpu::Error> {
    let mut future = std::pin::pin!(future);
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    match future.as_mut().poll(&mut cx) {
        std::task::Poll::Ready(err) => err,
        // not ready: nothing to wait on here; report nothing rather than block
        std::task::Poll::Pending => None,
    }
}

// ------------------------------------------------------------ owned descriptors

#[derive(Clone)]
struct OwnedCompilation {
    constants: Vec<(String, f64)>,
    zero_initialize_workgroup_memory: bool,
}

impl OwnedCompilation {
    fn new(o: &gpu::PipelineCompilationOptions<'_>) -> Self {
        OwnedCompilation {
            constants: o
                .constants
                .iter()
                .map(|(k, v)| (k.to_string(), *v))
                .collect(),
            zero_initialize_workgroup_memory: o.zero_initialize_workgroup_memory,
        }
    }
}

#[derive(Clone)]
struct OwnedVertexBuffer {
    array_stride: gpu::BufferAddress,
    step_mode: gpu::VertexStepMode,
    attributes: Vec<gpu::VertexAttribute>,
}

#[derive(Clone)]
struct OwnedFragment {
    module: gpu::ShaderModule,
    entry_point: Option<String>,
    compilation: OwnedCompilation,
    targets: Vec<Option<gpu::ColorTargetState>>,
}

impl LazyRenderPipeline {
    /// Records `desc` and compiles it on first use (see the module docs).
    pub fn new(device: &gpu::Device, desc: &gpu::RenderPipelineDescriptor<'_>) -> Self {
        Self::record(device, desc, None)
    }

    pub(crate) fn skinnable(
        device: &gpu::Device,
        shader: &super::cor_pipeline::Shader,
        layout: &super::cor_pipeline::Layout,
        desc: &gpu::RenderPipelineDescriptor<'_>,
    ) -> Self {
        match shader.vertex {
            Some(vertex) => Self::record(device, desc, Some((vertex, layout.count))),
            None => Self::new(device, desc),
        }
    }

    pub(super) fn has_skin_recipe(&self) -> bool {
        matches!(self.0.init, Builder::Skin(_))
    }

    pub(super) fn cor_built(&self) -> bool {
        matches!(&self.0.init, Builder::Skin(s) if s.pipeline.get().is_some())
    }

    pub(crate) fn for_skin(&self, cor: bool) -> &gpu::RenderPipeline {
        if cor {
            self.specialized(self.plain(), None)
        } else {
            self.get()
        }
    }

    pub(super) fn specialized(
        &self,
        plain: &gpu::RenderPipeline,
        shader: Option<&gpu::ShaderModule>,
    ) -> &gpu::RenderPipeline {
        let Builder::Skin(skin) = &self.0.init else {
            unreachable!("no skinned vertex stage")
        };
        skin.pipeline.get_or_init(|| {
            let build = skin.build.lock().unwrap_or_else(|e| e.into_inner());
            self.compile(|| build(Some((plain, shader))))
        })
    }

    fn record(
        device: &gpu::Device,
        desc: &gpu::RenderPipelineDescriptor<'_>,
        skin: Option<(super::cor_pipeline::Vertex, u32)>,
    ) -> Self {
        let device = device.clone();
        let label = desc.label.map(str::to_owned);
        let layout = desc.layout.cloned();
        let vs_module = desc.vertex.module.clone();
        let vs_entry = desc.vertex.entry_point.map(str::to_owned);
        let vs_compilation = OwnedCompilation::new(&desc.vertex.compilation_options);
        let buffers: Vec<OwnedVertexBuffer> = desc
            .vertex
            .buffers
            .iter()
            .map(|b| OwnedVertexBuffer {
                array_stride: b.array_stride,
                step_mode: b.step_mode,
                attributes: b.attributes.to_vec(),
            })
            .collect();
        let primitive = desc.primitive;
        let depth_stencil = desc.depth_stencil.clone();
        let multisample = desc.multisample;
        let fragment = desc.fragment.as_ref().map(|f| OwnedFragment {
            module: f.module.clone(),
            entry_point: f.entry_point.map(str::to_owned),
            compilation: OwnedCompilation::new(&f.compilation_options),
            targets: f.targets.to_vec(),
        });
        let multiview_mask = desc.multiview_mask;
        let cache = desc.cache.cloned();
        let name = label.clone().unwrap_or_else(|| "(unlabeled)".to_owned());
        let bendable = vs_entry.as_deref() == Some(BENDABLE_ENTRY);
        let build = move |variant: Option<Override<'_>>, bend: bool| {
            let extended;
            let generated;
            let (vs_module, layout) = if let Some((plain, material)) = variant {
                let (vertex, count) = skin.unwrap();
                extended = super::cor_pipeline::extended(&device, plain, count, material.is_some());
                let module = if let Some(module) = material {
                    module
                } else {
                    generated = vertex.module(&device);
                    &generated
                };
                (module, Some(&extended))
            } else {
                (&vs_module, layout.as_ref())
            };
            let mut vs_constants: Vec<(&str, f64)> = vs_compilation
                .constants
                .iter()
                .map(|(k, v)| (k.as_str(), *v))
                .collect();
            if bend {
                vs_constants.push(("BLOOM_BEND", 1.0));
            }
            let mut vertex_buffers: Vec<gpu::VertexBufferLayout<'_>> = buffers
                .iter()
                .map(|b| gpu::VertexBufferLayout {
                    array_stride: b.array_stride,
                    step_mode: b.step_mode,
                    attributes: &b.attributes,
                })
                .collect();
            // The material's lazy descriptor may describe its packed sibling.
            if variant.is_some()
                && vertex_buffers.first().is_some_and(|b| {
                    b.array_stride
                        == std::mem::size_of::<super::vertex_formats::StaticVertex3D>() as u64
                })
            {
                vertex_buffers[0] = super::Vertex3D::desc();
                vertex_buffers.pop();
            }
            let fs_constants: Vec<(&str, f64)> = fragment
                .as_ref()
                .map(|f| {
                    f.compilation
                        .constants
                        .iter()
                        .map(|(k, v)| (k.as_str(), *v))
                        .collect()
                })
                .unwrap_or_default();
            create_checked(&device, label.as_deref(), || {
                device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
                    label: label.as_deref(),
                    layout,
                    vertex: gpu::VertexState {
                        module: vs_module,
                        entry_point: vs_entry.as_deref(),
                        compilation_options: gpu::PipelineCompilationOptions {
                            constants: &vs_constants,
                            zero_initialize_workgroup_memory: vs_compilation
                                .zero_initialize_workgroup_memory,
                        },
                        buffers: &vertex_buffers,
                    },
                    primitive,
                    depth_stencil: depth_stencil.clone(),
                    multisample,
                    fragment: fragment.as_ref().map(|f| gpu::FragmentState {
                        module: &f.module,
                        entry_point: f.entry_point.as_deref(),
                        compilation_options: gpu::PipelineCompilationOptions {
                            constants: &fs_constants,
                            zero_initialize_workgroup_memory: f
                                .compilation
                                .zero_initialize_workgroup_memory,
                        },
                        targets: &f.targets,
                    }),
                    multiview_mask,
                    cache: cache.as_ref(),
                })
            })
        };
        let bent = bendable.then(|| {
            let build = build.clone();
            Box::new(Bent {
                init: Mutex::new(Some(Box::new(move || build(None, true)) as Init<_>)),
                cell: OnceLock::new(),
            })
        });
        let init = if skin.is_none() {
            Builder::Once(Mutex::new(Some(
                Box::new(move || build(None, false)) as Init<_>
            )))
        } else {
            #[cfg(test)]
            super::cor_skin::count(4);
            Builder::Skin(Box::new(SkinBuilder {
                build: Mutex::new(Box::new(move |variant| build(variant, false))),
                pipeline: OnceLock::new(),
            }))
        };
        Lazy(Arc::new(Inner {
            label: name,
            cell: OnceLock::new(),
            init,
            bent,
        }))
    }
}

impl LazyComputePipeline {
    /// Records `desc` and compiles it on first use (see the module docs).
    pub fn new(device: &gpu::Device, desc: &gpu::ComputePipelineDescriptor<'_>) -> Self {
        let device = device.clone();
        let label = desc.label.map(str::to_owned);
        let layout = desc.layout.cloned();
        let module = desc.module.clone();
        let entry_point = desc.entry_point.map(str::to_owned);
        let compilation = OwnedCompilation::new(&desc.compilation_options);
        let cache = desc.cache.cloned();
        let name = label.clone().unwrap_or_else(|| "(unlabeled)".to_owned());
        Lazy::from_init(
            name,
            Box::new(move || {
                let constants: Vec<(&str, f64)> = compilation
                    .constants
                    .iter()
                    .map(|(k, v)| (k.as_str(), *v))
                    .collect();
                create_checked(&device, label.as_deref(), || {
                    device.create_compute_pipeline(&gpu::ComputePipelineDescriptor {
                        label: label.as_deref(),
                        layout: layout.as_ref(),
                        module: &module,
                        entry_point: entry_point.as_deref(),
                        compilation_options: gpu::PipelineCompilationOptions {
                            constants: &constants,
                            zero_initialize_workgroup_memory: compilation
                                .zero_initialize_workgroup_memory,
                        },
                        cache: cache.as_ref(),
                    })
                })
            }),
        )
    }
}

// ------------------------------------------------------------ prewarming

/// Something `prewarm` can build: a lazy pipeline of either kind.
pub trait Warm {
    fn build(&self);
    fn is_built(&self) -> bool;
}

impl<P> Warm for Lazy<P> {
    fn build(&self) {
        let _ = self.get();
    }
    fn is_built(&self) -> bool {
        Lazy::is_built(self)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub type WarmHandle = Arc<dyn Warm + Send + Sync>;
#[cfg(target_arch = "wasm32")]
pub type WarmHandle = Arc<dyn Warm>;

#[cfg(not(target_arch = "wasm32"))]
impl<P: Send + Sync + 'static> Lazy<P> {
    pub fn warm_handle(&self) -> WarmHandle {
        Arc::new(self.clone())
    }
}

#[cfg(target_arch = "wasm32")]
impl<P: 'static> Lazy<P> {
    pub fn warm_handle(&self) -> WarmHandle {
        Arc::new(self.clone())
    }
}

/// The prewarm threads of one renderer. Dropping it tells them to start nothing more and waits
/// for what they are compiling: a compile cannot be interrupted, so that is at most one pipeline
/// per thread. Without the wait a thread could still be inside the driver's shader compiler when
/// the process exits (on Vulkan a crash at exit: the driver's own state is gone by then).
#[derive(Default)]
pub struct Prewarming {
    #[cfg(not(target_arch = "wasm32"))]
    batches: Vec<(
        Arc<std::sync::atomic::AtomicBool>,
        Vec<std::thread::JoinHandle<()>>,
    )>,
}

impl Prewarming {
    /// Whether a thread is still compiling something, for any caller of `prewarm`. Once none is,
    /// no pipeline gets built in the background any more: what is missing then because no
    /// thread could be started builds on first use. After a build that
    /// panicked, drawing with its pipeline panics again (`Builder::Once`: the recipe is used up) or
    /// tries the build again (`Builder::Skin`). A "ready" call must not wait past that in any of
    /// these cases: it looks at its pipelines first, then here.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn compiling(&self) -> bool {
        let mut threads = self.batches.iter().flat_map(|(_, threads)| threads);
        threads.any(|thread| !thread.is_finished())
    }

    #[cfg(target_arch = "wasm32")]
    pub(super) fn compiling(&self) -> bool {
        false
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for Prewarming {
    fn drop(&mut self) {
        for (stop, _) in &self.batches {
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        for (_, threads) in self.batches.drain(..) {
            for thread in threads {
                let _ = thread.join();
            }
        }
    }
}

/// How long a process that ends waits for its prewarm threads.
#[cfg(any(bloom_vulkan, bloom_d3d12))]
const EXIT_LIMIT: std::time::Duration = std::time::Duration::from_secs(3);

#[cfg(any(bloom_vulkan, bloom_d3d12))]
impl Prewarming {
    /// Tells the threads to start nothing more and waits for what they are compiling, but not
    /// longer than `limit`: a compile stuck in a driver must not keep a game from ending. The
    /// number of threads still compiling then. Those are let go: they run on until the process
    /// ends and are cut off wherever they are, as every prewarm thread was before this.
    fn stop_within(&mut self, limit: std::time::Duration) -> usize {
        let until = crate::Instant::now() + limit;
        for (stop, _) in &self.batches {
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let threads = self.batches.drain(..).flat_map(|(_, threads)| threads);
        let mut running: Vec<_> = threads.collect();
        loop {
            let (done, still): (Vec<_>, Vec<_>) =
                running.into_iter().partition(|thread| thread.is_finished());
            for thread in done {
                let _ = thread.join();
            }
            running = still;
            if running.is_empty() || crate::Instant::now() >= until {
                return running.len();
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }
}

#[cfg(not(any(bloom_vulkan, bloom_d3d12)))]
impl super::Renderer {
    /// Exists so that the platform crates need no backend cfg; does nothing off Bloom's Vulkan and
    /// Direct3D 12, the backends whose prewarm threads must be stopped when the process ends.
    ///
    /// # Safety
    /// As the Vulkan backend's: the renderer stays where it is until the process ends.
    #[inline]
    pub unsafe fn stop_prewarm_at_exit(&mut self) {}
}

#[cfg(any(bloom_vulkan, bloom_d3d12))]
impl super::Renderer {
    /// Has the process, when it ends, stop this renderer's prewarm threads and wait for them
    /// (`Prewarming::stop_within`, three seconds). A game ends without dropping its engine, and
    /// a thread could then still be inside the driver's shader compiler, or DXC, when their
    /// own state goes (`docs/vulkan-backend-known-issues.md`). Nothing else is done at the end:
    /// no GPU object is dropped.
    ///
    /// # Safety
    /// The renderer must stay where it is until the process ends: call it on the engine's
    /// renderer once the engine is in its static.
    pub unsafe fn stop_prewarm_at_exit(&mut self) {
        use std::sync::atomic::{AtomicPtr, Ordering};
        static OWNER: AtomicPtr<Prewarming> = AtomicPtr::new(std::ptr::null_mut());
        extern "C" {
            fn atexit(hook: extern "C" fn()) -> i32;
        }
        extern "C" fn hook() {
            let owner = OWNER.load(Ordering::Acquire);
            if owner.is_null() {
                return;
            }
            // The game's loop is over; nothing else names the renderer now.
            let left = unsafe { &mut *owner }.stop_within(EXIT_LIMIT);
            if left > 0 {
                eprintln!("bloom: {left} pipeline threads were still compiling at exit");
            }
        }
        if OWNER.swap(&mut self.prewarming, Ordering::AcqRel).is_null() {
            unsafe { atexit(hook) };
        }
    }
}

/// A model load started (`loadModelAsync`): the GPU-driven pipelines its
/// first draws use are built from the next frame on, on the prewarm threads,
/// instead of on first use in the frame the model shows.
static LOADS_EXPECTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn expect_scene_loads() {
    LOADS_EXPECTED.store(true, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(all(test, not(target_arch = "wasm32")))]
thread_local! {
    /// How many more prewarm threads this test's thread can start (`with_threads`).
    static THREADS_LEFT: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}

/// Runs `test` as on a system that starts only `count` more prewarm threads.
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(super) fn with_threads<R>(count: usize, test: impl FnOnce() -> R) -> R {
    THREADS_LEFT.set(count);
    let result = test();
    THREADS_LEFT.set(usize::MAX);
    result
}

#[cfg(not(target_arch = "wasm32"))]
fn start_thread(
    work: impl FnOnce() + Send + 'static,
) -> std::io::Result<std::thread::JoinHandle<()>> {
    #[cfg(test)]
    match THREADS_LEFT.get() {
        0 => return Err(std::io::Error::other("the test allows no more threads")),
        left => THREADS_LEFT.set(left - 1),
    }
    std::thread::Builder::new()
        .name("bloom-pipeline-warm".to_owned())
        .spawn(work)
}

/// Compile these pipelines in parallel on background threads (a few at a
/// time: the GPU driver compiles in its own processes). Returns at once.
/// The threads belong to `owner` and end with it (`Prewarming`).
/// If only some threads start, they do all of the work; if none does, the pipelines
/// build on first use. It is not tried again (`Prewarming::compiling`).
/// On the web this does nothing; pipelines build on first use there.
#[cfg(not(target_arch = "wasm32"))]
pub fn prewarm(owner: &mut Prewarming, pipelines: Vec<WarmHandle>) {
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, Ordering};
    owner
        .batches
        .retain(|(_, threads)| threads.iter().any(|thread| !thread.is_finished()));
    let queue: VecDeque<WarmHandle> = pipelines.into_iter().filter(|p| !p.is_built()).collect();
    if queue.is_empty() {
        return;
    }
    let stop = Arc::new(AtomicBool::new(false));
    let mut threads = Vec::new();
    // Apple TV: one at a time. The Apple TV HD has 2 GB, and each compile in flight adds to
    // the memory of Metal's compiler service (see `create_checked`).
    let most = if cfg!(target_os = "tvos") { 1 } else { 8 };
    // BLOOM_PREWARM_WORKERS=<n>: a knob for diagnosis only, to find out whether a driver's fault
    // needs compiles in parallel. It is read in every build and overrules the limit above.
    let asked = std::env::var("BLOOM_PREWARM_WORKERS")
        .ok()
        .and_then(|n| n.parse().ok());
    let most = asked.map_or(most, |n: usize| n.max(1));
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, most)
        .min(queue.len());
    let queue = Arc::new(Mutex::new(queue));
    // The threads still working: the last to end a batch that ran to its end says where the
    // shaders came from (`gpu::say_cooked_counts`, a line only with a pack of cooked shaders).
    let working = Arc::new(std::sync::atomic::AtomicUsize::new(workers));
    let ended = |working: &std::sync::atomic::AtomicUsize, count: usize, stop: &AtomicBool| {
        if working.fetch_sub(count, Ordering::AcqRel) == count && !stop.load(Ordering::Relaxed) {
            gpu::say_cooked_counts();
        }
    };
    for _ in 0..workers {
        let queue = queue.clone();
        let stop = stop.clone();
        let working = working.clone();
        let spawned = start_thread(move || {
            loop {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                let next = queue.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
                match next {
                    Some(p) => p.build(),
                    None => break,
                }
            }
            ended(&working, 1, &stop);
        });
        match spawned {
            Ok(thread) => threads.push(thread),
            Err(_) => break,
        }
    }
    if threads.len() < workers {
        ended(&working, workers - threads.len(), &stop);
    }
    owner.batches.push((stop, threads));
}

#[cfg(target_arch = "wasm32")]
pub fn prewarm(_owner: &mut Prewarming, _pipelines: Vec<WarmHandle>) {}

// ------------------------------------------------------------ what a frame needs

impl super::Renderer {
    /// Starts compiling, in the background, the pipelines the current
    /// settings draw with, whenever those settings change (the first frame,
    /// a quality preset, a feature toggled at runtime). Called at the start
    /// of each frame; cheap when nothing changed.
    ///
    /// The conditions mirror the frame code (measured per quality preset with
    /// a pipeline-use trace). If they drift, a frame compiles what it misses
    /// on first use: slower, never wrong.
    pub(super) fn prewarm_pipelines(&mut self, scene_3d: bool) {
        let loads = LOADS_EXPECTED.load(std::sync::atomic::Ordering::Relaxed);
        let cloth = self.fabrics_to_warm();
        if !cloth.is_empty() {
            prewarm(&mut self.prewarming, cloth);
        }
        let hair = self.strands_to_warm();
        if !hair.is_empty() {
            prewarm(&mut self.prewarming, hair);
        }
        // the previous frame queued GPU-driven draws (meshes that qualify: not
        // skinned-compat, blended, refractive or layered); the first such frame
        // starts these, later ones find them built
        let gpu_driven_draws = scene_3d
            && self.gpu_driven.enabled()
            && (loads || !self.gpu_driven.draw_scratch.is_empty());
        let upscale = self.render_scale < 0.999 && !self.taa_enabled;
        let flags = [
            scene_3d,
            gpu_driven_draws,
            self.shadow_map.enabled,
            self.taa_enabled,
            self.ssao_enabled,
            self.bloom_enabled,
            self.auto_exposure,
            self.cas_strength > 0.0,
            upscale,
            self.ssr_enabled,
            self.ssgi_enabled,
            self.dof_enabled,
            self.motion_blur_enabled,
            self.sss_enabled,
            self.pt_kernel_wanted(),
            // the first bend: the scene pipelines become their bent twins
            bend_in_use(),
            self.contact_occlusion.wanted(),
        ];
        let signature = flags
            .iter()
            .enumerate()
            .fold(0u64, |acc, (i, on)| acc | ((*on as u64) << i));
        if signature == self.prewarm_signature {
            return;
        }
        self.prewarm_signature = signature;

        let mut wanted: Vec<WarmHandle> = vec![self.pipeline_2d.warm_handle()];
        if scene_3d {
            // each mesh pipeline in both vertex formats (vertex_formats.rs)
            for pipelines in [
                &self.scene_depth_pipeline,
                &self.scene_depth_opaque_pipeline,
                &self.scene_node_depth_pipeline,
            ] {
                wanted.extend(pipelines.warm_handles());
            }
            // (and their leaf twins: a tree's first frame does not wait)
            wanted.extend(self.scene_pipeline.warm_handles());
            // the depth-equal pipelines only draw after a prepass that drew (scene_pass.rs)
            if super::scene_pass::depth_prepass_draws_default() {
                for pipelines in [
                    &self.scene_pipeline_prepassed,
                    &self.scene_node_pipeline_prepassed,
                ] {
                    wanted.extend(pipelines.warm_handles());
                }
            }
            wanted.extend([
                self.scene_compose_pipeline.warm_handle(),
                self.composite_pipeline.warm_handle(),
            ]);
            if let Some(froxel) = &self.froxel {
                wanted.push(froxel.assign_pipeline.warm_handle());
            }
            if self.shadow_map.enabled {
                wanted.extend(self.shadow_map.pipeline.warm_handles());
                wanted.push(self.shadow_map.pipeline_skinned.warm_handle());
            }
            if gpu_driven_draws {
                wanted.extend(self.gpu_driven.warm_handles());
            }
            if self.taa_enabled {
                wanted.push(self.taa_pipeline.warm_handle());
            }
            if upscale {
                wanted.push(self.upscale_pipeline.warm_handle());
            }
            if self.ssao_enabled || self.ssgi_enabled {
                wanted.push(self.hiz_linearize_pipeline.warm_handle());
            }
            if self.ssao_enabled {
                wanted.extend([
                    self.ssao_pipeline.warm_handle(),
                    self.ssao_blur_pipeline.warm_handle(),
                    self.occlusion.warm_handle(),
                ]);
            }
            wanted.extend(self.contact_occlusion.warm_handles(&self.device));
            if self.bloom_enabled {
                wanted.extend([
                    self.bloom_pipeline_threshold_downsample.warm_handle(),
                    self.bloom_pipeline_downsample.warm_handle(),
                    self.bloom_pipeline_upsample.warm_handle(),
                ]);
            }
            if self.auto_exposure {
                wanted.push(self.exposure_pipeline.warm_handle());
            }
            if self.cas_strength > 0.0 {
                wanted.push(self.cas_pipeline.warm_handle());
            }
            if self.ssr_enabled {
                wanted.push(self.ssr_pipeline.warm_handle());
                wanted.push(self.ssr_temporal_pipeline.warm_handle());
            }
            if self.ssgi_enabled {
                wanted.extend([
                    self.hiz_downsample_pipeline.warm_handle(),
                    self.probe_place_pipeline.warm_handle(),
                    self.probe_temporal_pipeline.warm_handle(),
                    self.probe_spatial_pipeline.warm_handle(),
                    self.probe_resolve_pipeline.warm_handle(),
                ]);
                wanted.extend(self.card_capture_pipeline.warm_handles());
                // hardware ray queries where the device has them, else the SDF tracers
                match &self.probe_trace_hw_pipeline {
                    Some(hw) => wanted.push(hw.warm_handle()),
                    None => wanted.push(self.probe_trace_pipeline.warm_handle()),
                }
                match &self.card_light_hw_pipeline {
                    Some(hw) => wanted.push(hw.warm_handle()),
                    None => wanted.push(self.card_light_pipeline.warm_handle()),
                }
                match &self.wsrc_bake_hw_pipeline {
                    Some(hw) => wanted.push(hw.warm_handle()),
                    None => wanted.push(self.wsrc_bake_pipeline.warm_handle()),
                }
            }
            if self.dof_enabled {
                wanted.push(self.dof_pipeline.warm_handle());
            }
            if self.motion_blur_enabled {
                wanted.push(self.motion_blur_pipeline.warm_handle());
            }
            if self.sss_enabled {
                wanted.push(self.sss_pipeline.warm_handle());
            }
            if self.pt_kernel_wanted() {
                wanted.extend(
                    [
                        &self.pt_pipeline,
                        &self.pt_atrous_mid_pipeline,
                        &self.pt_atrous_final_pipeline,
                    ]
                    .into_iter()
                    .flatten()
                    .map(|p| p.warm_handle()),
                );
            }
        }
        prewarm(&mut self.prewarming, wanted);
    }
}

/// How many pipelines were compiled, how many of them on first use (the thread that drew waited for
/// it), and the longest such wait (`BLOOM_MEM_STATS`, app_services/memory_figures.rs).
pub(crate) mod counts {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    static COMPILED: AtomicU64 = AtomicU64::new(0);
    static FIRST_USE: AtomicU64 = AtomicU64::new(0);
    static WORST_FIRST_USE_US: AtomicU64 = AtomicU64::new(0);

    pub(super) fn note(took: std::time::Duration, first_use: bool) {
        COMPILED.fetch_add(1, Relaxed);
        if first_use {
            FIRST_USE.fetch_add(1, Relaxed);
            WORST_FIRST_USE_US.fetch_max(took.as_micros() as u64, Relaxed);
        }
    }

    /// (compiled, on first use, the longest first-use wait in ms)
    pub(crate) fn now() -> (u64, u64, f64) {
        (
            COMPILED.load(Relaxed),
            FIRST_USE.load(Relaxed),
            WORST_FIRST_USE_US.load(Relaxed) as f64 / 1000.0,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn counting(label: &str, counter: Arc<AtomicUsize>) -> Lazy<u32> {
        Lazy::from_init(
            label.to_owned(),
            Box::new(move || {
                counter.fetch_add(1, Ordering::SeqCst);
                7
            }),
        )
    }

    #[test]
    fn builds_once_on_first_use() {
        let n = Arc::new(AtomicUsize::new(0));
        let p = counting("p", n.clone());
        assert!(!p.is_built());
        assert_eq!(
            n.load(Ordering::SeqCst),
            0,
            "creating a lazy pipeline must not build it"
        );
        assert_eq!(*p, 7);
        let q = p.clone();
        assert_eq!(*q, 7);
        assert_eq!(n.load(Ordering::SeqCst), 1);
        assert!(q.is_built());
    }

    #[test]
    fn ready_is_built() {
        assert!(Lazy::ready(3u32).is_built());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn prewarm_builds_in_background_and_first_use_waits() {
        let n = Arc::new(AtomicUsize::new(0));
        let slow: Lazy<u32> = {
            let n = n.clone();
            Lazy::from_init(
                "slow".to_owned(),
                Box::new(move || {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    n.fetch_add(1, Ordering::SeqCst);
                    9
                }),
            )
        };
        let others: Vec<Lazy<u32>> = (0..6)
            .map(|i| counting(&format!("p{i}"), n.clone()))
            .collect();
        let mut handles = vec![slow.warm_handle()];
        handles.extend(others.iter().map(|p| p.warm_handle()));
        let mut owner = Prewarming::default();
        prewarm(&mut owner, handles);
        // racing the warm thread: either way it is built exactly once
        assert_eq!(*slow, 9);
        for p in &others {
            assert_eq!(**p, 7);
        }
        assert_eq!(n.load(Ordering::SeqCst), 7);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn wait_for_the_threads(owner: &Prewarming) {
        let start = std::time::Instant::now();
        while owner.compiling() {
            assert!(start.elapsed().as_secs() < 60, "the threads never ended");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// No thread starts: nothing is compiling, and first use builds. Only one starts: it builds
    /// everything. All start: the same, and `compiling` says so while they work.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn prewarm_threads_that_do_not_start_leave_nothing_to_wait_for() {
        for threads in [0, 1, usize::MAX] {
            // (dropped after `go`: a failed check must not wait for the held build)
            let mut owner = Prewarming::default();
            let n = Arc::new(AtomicUsize::new(0));
            let (go, gate) = std::sync::mpsc::channel::<()>();
            let held: Lazy<u32> = Lazy::from_init(
                "held".to_owned(),
                Box::new(move || {
                    let _ = gate.recv();
                    7
                }),
            );
            let others: Vec<Lazy<u32>> = (0..20)
                .map(|i| counting(&format!("p{i}"), n.clone()))
                .collect();
            let mut handles = vec![held.warm_handle()];
            handles.extend(others.iter().map(|p| p.warm_handle()));
            with_threads(threads, || prewarm(&mut owner, handles));
            assert_eq!(owner.compiling(), threads > 0, "{threads} threads");
            drop(go);
            wait_for_the_threads(&owner);
            let built = if threads > 0 { 20 } else { 0 };
            assert_eq!(n.load(Ordering::SeqCst), built, "{threads} threads");
            assert_eq!(held.is_built(), threads > 0, "{threads} threads");
            assert!(others.iter().all(|p| **p == 7));
            assert_eq!(*held, 7);
            assert_eq!(n.load(Ordering::SeqCst), 20, "each is built once");
        }
    }

    /// A pipeline whose build panics (where a panic unwinds) ends its thread, and the wait. Its
    /// recipe (`Builder::Once`) is used up; what the thread had not come to builds.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_prewarm_thread_that_panics_leaves_nothing_to_wait_for() {
        let n = Arc::new(AtomicUsize::new(0));
        let tries = Arc::new(AtomicUsize::new(0));
        let count = tries.clone();
        let broken: Lazy<u32> = Lazy::from_init(
            "broken".to_owned(),
            Box::new(move || -> u32 {
                count.fetch_add(1, Ordering::SeqCst);
                panic!("a test's broken pipeline")
            }),
        );
        let after = counting("after", n.clone());
        let mut owner = Prewarming::default();
        with_threads(1, || {
            prewarm(&mut owner, vec![broken.warm_handle(), after.warm_handle()])
        });
        wait_for_the_threads(&owner);
        assert!(!broken.is_built() && !after.is_built());
        assert_eq!(*after, 7, "what it left builds on first use");
        let again = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| *broken));
        assert!(again.is_err(), "a failed build is an error at the draw too");
        assert_eq!(tries.load(Ordering::SeqCst), 1, "and is not tried again");
    }

    /// Dropping the owner: nothing more is started, and what is being built is waited for.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn dropping_the_owner_ends_its_prewarm_threads() {
        let n = Arc::new(AtomicUsize::new(0));
        let slow: Vec<Lazy<u32>> = (0..40)
            .map(|i| {
                let n = n.clone();
                Lazy::from_init(
                    format!("slow{i}"),
                    Box::new(move || {
                        std::thread::sleep(std::time::Duration::from_millis(30));
                        n.fetch_add(1, Ordering::SeqCst);
                        1
                    }),
                )
            })
            .collect();
        let mut owner = Prewarming::default();
        prewarm(&mut owner, slow.iter().map(|p| p.warm_handle()).collect());
        drop(owner);
        let built = n.load(Ordering::SeqCst);
        assert!(built < 40, "the threads went on to the end: {built} built");
        std::thread::sleep(std::time::Duration::from_millis(150));
        assert_eq!(
            n.load(Ordering::SeqCst),
            built,
            "a thread was still building after the drop"
        );
    }

    /// At exit: threads that end are waited for, one that does not is let go after the limit.
    #[cfg(any(bloom_vulkan, bloom_d3d12))]
    #[test]
    fn stopping_within_a_limit_lets_a_stuck_thread_go() {
        use std::time::{Duration, Instant};
        let stuck = |millis: u64| {
            let init = Box::new(move || {
                std::thread::sleep(Duration::from_millis(millis));
                1
            });
            Lazy::<u32>::from_init(format!("sleeps {millis}"), init)
        };
        let quick: Vec<Lazy<u32>> = (0..4).map(|_| stuck(20)).collect();
        let mut owner = Prewarming::default();
        prewarm(&mut owner, quick.iter().map(|p| p.warm_handle()).collect());
        assert_eq!(owner.stop_within(Duration::from_secs(2)), 0);

        let slow = [stuck(1500)];
        let mut owner = Prewarming::default();
        prewarm(&mut owner, slow.iter().map(|p| p.warm_handle()).collect());
        std::thread::sleep(Duration::from_millis(50));
        let began = Instant::now();
        assert_eq!(owner.stop_within(Duration::from_millis(100)), 1);
        assert!(
            began.elapsed() < Duration::from_millis(600),
            "{:?}",
            began.elapsed()
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn try_device() -> Option<(gpu::Device, gpu::Queue)> {
        crate::test_device::found(
            "lazy_pipeline.rs: no device from try_device",
            try_device_or_none(),
        )
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn try_device_or_none() -> Option<(gpu::Device, gpu::Queue)> {
        let instance = gpu::Instance::new(gpu::InstanceDescriptor {
            backends: gpu::Backends::all(),
            ..crate::gpu_env::descriptor()
        });
        let adapter =
            pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
                .ok()?;
        pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor::default())).ok()
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn compute(device: &gpu::Device, label: &str, entry: &str) -> LazyComputePipeline {
        let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("lazy_pipeline_test"),
            source: gpu::ShaderSource::Wgsl("@compute @workgroup_size(1) fn main() {}".into()),
        });
        LazyComputePipeline::new(
            device,
            &gpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            },
        )
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_valid_pipeline_builds_through_the_error_scopes() {
        let Some((device, _queue)) = try_device() else {
            return;
        };
        let p = compute(&device, "ok", "main");
        let _ = p.get();
        assert!(p.is_built());
    }

    /// wgpu's default handler panicked without the pipeline's name (the Apple TV HD review
    /// crash); a rejected pipeline now names itself.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn an_invalid_pipeline_panics_with_its_name() {
        let Some((device, _queue)) = try_device() else {
            return;
        };
        let p = compute(&device, "broken_test_pipeline", "no_such_entry");
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = p.get();
        }))
        .expect_err("an invalid pipeline must not build quietly");
        let msg = err.downcast_ref::<String>().cloned().unwrap_or_default();
        assert!(msg.contains("broken_test_pipeline"), "{msg}");
        assert!(msg.contains("is invalid"), "{msg}");
    }
}
