//! Packs of cooked shaders, made offline (RFC 0004, section 4). A run records the shader
//! requests its pipelines make (`Instance::record_shader_requests`, a `FolderSink` writes one
//! `.request` file each); `pack` cooks them for one backend, in every variant its devices may
//! want, into a pack a program ships and uses (`ShaderPack`, `Instance::use_shader_pack`).
//!
//! What is recorded and the pack in use hold for the whole process, as the option
//! `Options::shaders` says them (`CookedShaders`): the last instance to say one holds.
//!
//! ```no_run
//! let requests = bgpu::cook::requests_in(&["recorded"])?;
//! let target = bgpu::cook::CookTarget::Vulkan { variants: None };
//! let mut out = std::fs::File::create("vulkan.pack").expect("a pack file");
//! let summary = bgpu::cook::pack(&target, &requests, "the golden suite", &mut out)?;
//! assert!(summary.refused.is_empty(), "{}", summary.said);
//! # Ok::<(), bgpu::cook::CookError>(())
//! ```
//!
//! Each backend cooks with a tool of the system, found on `PATH`: `spirv-val` judges Vulkan's
//! modules, Xcode's `metal` and `metallib` (through `xcrun`) compile Metal's, and DXC compiles
//! Direct3D 12's. A missing tool is a `CookError` that names it. A module the tool refuses is
//! left out and named in `PackSummary::refused`; the pack is written all the same.

use std::path::Path;

/// One recorded shader request: an entry point of a text, its constants, the lengths its layout
/// gives to arrays without one, and what the backend's cooker must know.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShaderRequest {
    bytes: Vec<u8>,
}

impl ShaderRequest {
    /// A request from the bytes of its file. Not one: `CookError::NotARequest`.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, CookError> {
        match super::cooked::read(&bytes) {
            Some(_) => Ok(Self { bytes }),
            None => Err(CookError::NotARequest("bytes".into())),
        }
    }

    /// The bytes of its file.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The backend that asked: its section of a pack (`SPV1`, `MTL1`, `DXL1`).
    pub fn backend(&self) -> [u8; 4] {
        self.read().tag
    }

    /// Its name, the same for the same request on every computer and in every variant: a
    /// `FolderSink` names its file so, and keeps one of each.
    pub fn name(&self) -> String {
        let request = self.read();
        let [a, b] = request.key(super::cooked::hash(request.wgsl.as_bytes()), &[]);
        format!("{a:016x}{b:016x}")
    }

    /// A pipeline's request.
    pub(crate) fn of(request: &super::cooked::Request<'_>) -> Self {
        Self {
            bytes: request.written(),
        }
    }

    pub(crate) fn read(&self) -> super::cooked::Request<'_> {
        super::cooked::read(&self.bytes).expect("read when it was made")
    }
}

/// Where the shader requests of a run go (`Instance::record_shader_requests`): every request
/// each time it is made, from any thread. Keeping one of each is the sink's to do.
pub trait ShaderRequestSink: Send + Sync + 'static {
    fn record(&self, request: &ShaderRequest);
}

/// Each request into a folder, one `<name>.request` file each (`ShaderRequest::name`), written
/// whole or not at all; one already there is not written again. The folder is made if it is
/// not there. A file that cannot be written is left out, and the run goes on.
#[derive(Clone, Debug)]
pub struct FolderSink {
    folder: std::path::PathBuf,
}

impl FolderSink {
    pub fn new(folder: impl Into<std::path::PathBuf>) -> Self {
        let folder = folder.into();
        let _ = std::fs::create_dir_all(&folder);
        Self { folder }
    }
}

impl ShaderRequestSink for FolderSink {
    fn record(&self, request: &ShaderRequest) {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        let path = self.folder.join(format!("{}.request", request.name()));
        if path.exists() {
            return;
        }
        static NUMBER: AtomicU64 = AtomicU64::new(0);
        let number = NUMBER.fetch_add(1, Relaxed);
        let part = self
            .folder
            .join(format!(".{}-{number}.part", std::process::id()));
        if std::fs::write(&part, request.as_bytes()).is_ok() {
            let _ = std::fs::rename(&part, &path);
        }
    }
}

/// A pack of cooked shaders to use (`Instance::use_shader_pack`): read whole and checked
/// against the hash it ends with. One that is cut short or changed is an `InvalidData` error;
/// a program goes on without it, and its shaders are cooked in the process.
pub struct ShaderPack {
    pub(crate) pack: super::cooked::Pack,
}

impl ShaderPack {
    /// A pack from its bytes, which it keeps.
    pub fn from_bytes(bytes: Vec<u8>) -> std::io::Result<Self> {
        let pack = super::cooked::from_bytes(bytes)?;
        Ok(Self { pack })
    }

    /// A pack from its file, which it keeps open: a module is read when it is asked for.
    pub fn from_path(path: impl AsRef<Path>) -> std::io::Result<Self> {
        let pack = super::cooked::open(path.as_ref())?;
        Ok(Self { pack })
    }

    /// How many modules it holds.
    pub fn modules(&self) -> usize {
        self.pack.modules()
    }

    /// Which run asked for what is in it, in its maker's words.
    pub fn about(&self) -> &str {
        self.pack.about()
    }
}

impl std::fmt::Debug for ShaderPack {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShaderPack")
            .field("modules", &self.modules())
            .field("about", &self.about())
            .finish()
    }
}

/// The requests in these folders (the `.request` files a recording run wrote), in the order of
/// their file names. A request is named by its key, so folders recorded on several devices add
/// up: a name met twice is read once.
pub fn requests_in(folders: &[impl AsRef<Path>]) -> Result<Vec<ShaderRequest>, CookError> {
    let mut files = Vec::new();
    for folder in folders {
        let folder = folder.as_ref();
        let io = |error: std::io::Error| CookError::Io(format!("{}: {error}", folder.display()));
        for file in std::fs::read_dir(folder).map_err(io)? {
            let file = file.map_err(io)?.path();
            if file.extension().is_some_and(|e| e == "request") {
                files.push(file);
            }
        }
    }
    files.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
    files.dedup_by(|a, b| a.file_name() == b.file_name());
    let mut requests = Vec::with_capacity(files.len());
    for file in files {
        let bytes = std::fs::read(&file)
            .map_err(|error| CookError::Io(format!("{}: {error}", file.display())))?;
        let request = ShaderRequest::from_bytes(bytes)
            .map_err(|_| CookError::NotARequest(file.display().to_string()))?;
        requests.push(request);
    }
    Ok(requests)
}

/// The backend a pack is cooked for, and in which of its variants. Each list is
/// comma-separated, as the pack's text repeats it; `None` is the backend's default.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CookTarget {
    /// SPIR-V. `variants`: of `checked`, `robust`, `checked-zero`, `robust-zero`,
    /// `checked-zero-device`, `robust-zero-device`; all by default.
    Vulkan { variants: Option<String> },
    /// metallibs. `systems`: of `macos`, `ios`, `tvos`, `visionos`; `macos` by default.
    /// `salt`, for measurements only: a comment on top of every compiled text (not of its key),
    /// so that the system's shader cache sees new libraries.
    Metal {
        systems: Option<String>,
        salt: Option<String>,
    },
    /// DXIL. `models`: the minor numbers of the shader models 6.x; the lowest and the highest
    /// by default. `dxc_folder`: where DXC is (`Options::dxc_folder`), else where an instance
    /// said, the program's folder, the system's search path and the newest Windows SDK.
    D3d12 {
        models: Option<String>,
        dxc_folder: Option<std::path::PathBuf>,
    },
}

/// What `pack` did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct PackSummary {
    /// Requests of this backend.
    pub requests: usize,
    pub modules: usize,
    /// Of the modules.
    pub bytes: usize,
    /// One line for each module the tool refused, left out of the pack.
    pub refused: Vec<String>,
    /// All of it in a line.
    pub said: String,
}

/// Why no pack was made.
#[derive(Debug)]
#[non_exhaustive]
pub enum CookError {
    /// A file that could not be read or written.
    Io(String),
    /// A file, or bytes, that are not a request.
    NotARequest(String),
    /// A tool of the system that is not there, or did not run.
    Tool { tool: String, error: String },
    /// A variant, system or shader model the backend does not know.
    Unknown(String),
    /// A backend this build cannot cook for.
    Unsupported(String),
}

impl std::fmt::Display for CookError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CookError::Io(what) => write!(f, "{what}"),
            CookError::NotARequest(what) => write!(f, "{what}: not a shader request"),
            CookError::Tool { tool, error } => write!(f, "{tool}: {error}"),
            CookError::Unknown(what) => write!(f, "{what}"),
            CookError::Unsupported(what) => write!(f, "this build cannot cook for {what}"),
        }
    }
}

impl std::error::Error for CookError {}

/// Cooks the requests of `target`'s backend (the others are passed over) and writes the pack to
/// `out`. `about` says which run asked; it ships in the pack, so no names of people, computers
/// or folders.
pub fn pack(
    target: &CookTarget,
    requests: &[ShaderRequest],
    about: &str,
    out: &mut impl std::io::Write,
) -> Result<PackSummary, CookError> {
    let (bytes, summary) = match target {
        CookTarget::Vulkan { variants } => vulkan(requests, variants.as_deref(), about)?,
        CookTarget::Metal { systems, salt } => {
            metal(requests, systems.as_deref(), salt.as_deref(), about)?
        }
        CookTarget::D3d12 { models, dxc_folder } => {
            super::vocab::set_dxc_folder(dxc_folder.as_deref());
            d3d12(requests, models.as_deref(), about)?
        }
    };
    out.write_all(&bytes)
        .map_err(|error| CookError::Io(format!("the pack: {error}")))?;
    Ok(summary)
}

type Cooked = Result<(Vec<u8>, PackSummary), CookError>;

#[cfg(any(feature = "shader-cook", bloom_vulkan))]
fn vulkan(requests: &[ShaderRequest], variants: Option<&str>, about: &str) -> Cooked {
    super::vulkan::cooked::pack(requests, variants, about)
}

#[cfg(not(any(feature = "shader-cook", bloom_vulkan)))]
fn vulkan(_: &[ShaderRequest], _: Option<&str>, _: &str) -> Cooked {
    Err(CookError::Unsupported(
        "Vulkan (a build with the shader-cook feature can)".into(),
    ))
}

#[cfg(bloom_metal)]
fn metal(
    requests: &[ShaderRequest],
    systems: Option<&str>,
    salt: Option<&str>,
    about: &str,
) -> Cooked {
    super::metal::cooked::pack(requests, systems, salt, about)
}

#[cfg(not(bloom_metal))]
fn metal(_: &[ShaderRequest], _: Option<&str>, _: Option<&str>, _: &str) -> Cooked {
    Err(CookError::Unsupported(
        "Metal (a build whose backend is Metal can)".into(),
    ))
}

#[cfg(any(feature = "d3d12-backend", bloom_d3d12))]
fn d3d12(requests: &[ShaderRequest], models: Option<&str>, about: &str) -> Cooked {
    super::d3d12::cooked::pack(requests, models, about)
}

#[cfg(not(any(feature = "d3d12-backend", bloom_d3d12)))]
fn d3d12(_: &[ShaderRequest], _: Option<&str>, _: &str) -> Cooked {
    Err(CookError::Unsupported(
        "Direct3D 12 (a build with the d3d12-backend feature can)".into(),
    ))
}
