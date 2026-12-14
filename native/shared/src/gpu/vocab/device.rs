//! What a device is asked for and what it answers (slice 4): features, the device descriptor,
//! errors and their handler, what a poll returns, object counters, an adapter request's error and
//! the copy alignments. Shapes, values, messages and methods as wgpu-types 29 and wgpu 29 (under
//! wgpu's MIT/Apache-2.0 licence); `Limits` is in limits.rs.
//!
//! `Features` names the features Bloom asks for or reads, not all of wgpu's; a backend converts
//! them by name (`gpu::wgpu_vocab::features`), so their bits are Bloom's own.

use super::super::types::flags;
use super::super::Label;
use super::instance::{Backend, Backends};
use super::limits::Limits;
use std::fmt;
use std::sync::atomic::{AtomicIsize, Ordering};

flags! {
    /// What a device can do beyond the core: what the engine asks for, and what adapters report.
    Features:
    TEXTURE_COMPRESSION_BC = 0;
    TEXTURE_COMPRESSION_ETC2 = 1;
    TEXTURE_COMPRESSION_ASTC = 2;
    TIMESTAMP_QUERY = 3;
    INDIRECT_FIRST_INSTANCE = 4;
    SHADER_F16 = 5;
    RG11B10UFLOAT_RENDERABLE = 6;
    BGRA8UNORM_STORAGE = 7;
    FLOAT32_FILTERABLE = 8;
    DUAL_SOURCE_BLENDING = 9;
    DEPTH32FLOAT_STENCIL8 = 10;
    DEPTH_CLIP_CONTROL = 11;
    TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES = 12;
    MULTI_DRAW_INDIRECT_COUNT = 13;
    PRIMITIVE_INDEX = 14;
    TEXTURE_BINDING_ARRAY = 15;
    SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING = 16;
    EXPERIMENTAL_RAY_QUERY = 17;
}

impl Default for Features {
    fn default() -> Self {
        Self::empty()
    }
}

impl std::ops::Sub for Features {
    type Output = Self;
    /// What `self` has that `other` has not.
    fn sub(self, other: Self) -> Self {
        Self::from_bits_truncate(self.bits() & !other.bits())
    }
}

/// Whether features wgpu calls experimental may be asked for.
#[derive(Debug, Default, Copy, Clone)]
pub struct ExperimentalFeatures {
    enabled: bool,
}

impl ExperimentalFeatures {
    pub const fn disabled() -> Self {
        Self { enabled: false }
    }

    /// # Safety
    /// Experimental features may be unsound; the caller takes that on.
    pub const unsafe fn enabled() -> Self {
        Self { enabled: true }
    }

    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }
}

/// Whether the device records an API trace (the crate's `trace` feature; render-perf only).
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub enum Trace {
    #[default]
    Off,
    #[cfg(feature = "trace")]
    Directory(std::path::PathBuf),
    #[cfg(feature = "trace")]
    Memory,
}

/// How the device should weigh speed against memory when it allocates.
#[derive(Clone, Debug, Default)]
pub enum MemoryHints {
    #[default]
    Performance,
    MemoryUsage,
    Manual {
        suballocated_device_memory_block_size: std::ops::Range<u64>,
    },
}

/// What a device is asked for.
#[derive(Clone, Debug, Default)]
pub struct DeviceDescriptor<'a> {
    pub label: Label<'a>,
    pub required_features: Features,
    pub required_limits: Limits,
    pub experimental_features: ExperimentalFeatures,
    pub memory_hints: MemoryHints,
    pub trace: Trace,
}

/// The cause of an error: `Send + Sync` where threads are, as wgpu's.
#[cfg(not(target_arch = "wasm32"))]
pub type ErrorSource = Box<dyn std::error::Error + Send + Sync + 'static>;
#[cfg(target_arch = "wasm32")]
pub type ErrorSource = Box<dyn std::error::Error + 'static>;

/// An error the device reports, to an error scope or to its handler.
#[derive(Debug)]
pub enum Error {
    OutOfMemory {
        source: ErrorSource,
    },
    Validation {
        source: ErrorSource,
        description: String,
    },
    Internal {
        source: ErrorSource,
        description: String,
    },
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::OutOfMemory { source } => Some(source.as_ref()),
            Error::Validation { source, .. } => Some(source.as_ref()),
            Error::Internal { source, .. } => Some(source.as_ref()),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::OutOfMemory { .. } => f.write_str("Out of Memory"),
            Error::Validation { description, .. } => f.write_str(description),
            Error::Internal { description, .. } => f.write_str(description),
        }
    }
}

/// What is called with an error no scope caught.
pub trait UncapturedErrorHandler: Fn(Error) + Send + Sync + 'static {}
impl<T> UncapturedErrorHandler for T where T: Fn(Error) + Send + Sync + 'static {}

/// What a poll found.
#[derive(Debug, PartialEq, Eq)]
pub enum PollStatus {
    /// Nothing was submitted that is not done.
    QueueEmpty,
    /// The wait ended because the work was done.
    WaitSucceeded,
    /// A `Poll` looked once.
    Poll,
}

impl PollStatus {
    pub fn is_queue_empty(&self) -> bool {
        matches!(self, Self::QueueEmpty)
    }

    pub fn wait_finished(&self) -> bool {
        matches!(self, Self::WaitSucceeded | Self::QueueEmpty)
    }
}

/// Why a poll failed.
#[derive(Debug)]
pub enum PollError {
    Timeout,
    WrongSubmissionIndex(u64, u64),
}

impl fmt::Display for PollError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PollError::Timeout => {
                f.write_str("The requested Wait timed out before the submission was completed.")
            }
            PollError::WrongSubmissionIndex(requested, successful) => write!(
                f,
                "Tried to wait using a submission index ({requested}) \
                that has not been returned by a successful submission \
                (last successful submission: {successful}"
            ),
        }
    }
}

impl std::error::Error for PollError {}

/// A count of live objects or bytes.
pub struct InternalCounter {
    value: AtomicIsize,
}

impl InternalCounter {
    pub const fn new() -> Self {
        Self {
            value: AtomicIsize::new(0),
        }
    }

    #[inline]
    pub fn read(&self) -> isize {
        self.value.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn take(&self) -> isize {
        self.value.swap(0, Ordering::Relaxed)
    }

    #[inline]
    pub fn add(&self, value: isize) {
        self.value.fetch_add(value, Ordering::Relaxed);
    }

    #[inline]
    pub fn sub(&self, value: isize) {
        self.value.fetch_add(-value, Ordering::Relaxed);
    }

    #[inline]
    pub fn set(&self, value: isize) {
        self.value.store(value, Ordering::Relaxed);
    }
}

impl Clone for InternalCounter {
    fn clone(&self) -> Self {
        Self {
            value: AtomicIsize::new(self.read()),
        }
    }
}

impl Default for InternalCounter {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for InternalCounter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.read().fmt(f)
    }
}

/// Every count a backend keeps, in one list, for whoever copies them one by one.
#[cfg_attr(bloom_native, allow(unused_macros))]
macro_rules! with_hal_counters {
    ($macro_name:ident) => {
        $macro_name!(
            buffers,
            textures,
            texture_views,
            bind_groups,
            bind_group_layouts,
            render_pipelines,
            compute_pipelines,
            pipeline_layouts,
            samplers,
            command_encoders,
            shader_modules,
            query_sets,
            fences,
            buffer_memory,
            texture_memory,
            acceleration_structure_memory,
            memory_allocations
        );
    };
}
#[cfg(not(bloom_native))]
pub(crate) use with_hal_counters;

/// Live objects and bytes, by kind.
#[derive(Clone, Debug, Default)]
pub struct HalCounters {
    pub buffers: InternalCounter,
    pub textures: InternalCounter,
    pub texture_views: InternalCounter,
    pub bind_groups: InternalCounter,
    pub bind_group_layouts: InternalCounter,
    pub render_pipelines: InternalCounter,
    pub compute_pipelines: InternalCounter,
    pub pipeline_layouts: InternalCounter,
    pub samplers: InternalCounter,
    pub command_encoders: InternalCounter,
    pub shader_modules: InternalCounter,
    pub query_sets: InternalCounter,
    pub fences: InternalCounter,
    pub buffer_memory: InternalCounter,
    pub texture_memory: InternalCounter,
    pub acceleration_structure_memory: InternalCounter,
    pub memory_allocations: InternalCounter,
}

/// wgpu-core's counts; none are kept.
#[derive(Clone, Debug, Default)]
pub struct CoreCounters {}

/// What `Device::get_internal_counters` answers.
#[derive(Clone, Debug, Default)]
pub struct InternalCounters {
    pub core: CoreCounters,
    pub hal: HalCounters,
}

/// Why no adapter was found.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum RequestAdapterError {
    NotFound {
        active_backends: Backends,
        requested_backends: Backends,
        supported_backends: Backends,
        no_fallback_backends: Backends,
        no_adapter_backends: Backends,
        incompatible_surface_backends: Backends,
    },
    EnvNotSet,
}

impl std::error::Error for RequestAdapterError {}

impl fmt::Display for RequestAdapterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RequestAdapterError::NotFound {
                active_backends,
                requested_backends,
                supported_backends,
                no_fallback_backends,
                no_adapter_backends,
                incompatible_surface_backends,
            } => {
                write!(f, "No suitable graphics adapter found; ")?;
                let mut first = true;
                for backend in [
                    Backend::Noop,
                    Backend::Vulkan,
                    Backend::Metal,
                    Backend::Dx12,
                    Backend::Gl,
                    Backend::BrowserWebGpu,
                ] {
                    let bit = Backends::from_bits_truncate(1 << backend as u32);
                    let comma = if std::mem::take(&mut first) { "" } else { ", " };
                    let explanation = if !requested_backends.contains(bit) {
                        "not requested"
                    } else if !supported_backends.contains(bit) {
                        "support not compiled in"
                    } else if no_adapter_backends.contains(bit) {
                        "found no adapters"
                    } else if incompatible_surface_backends.contains(bit) {
                        "not compatible with provided surface"
                    } else if no_fallback_backends.contains(bit) {
                        "had no fallback adapters"
                    } else if !active_backends.contains(bit) {
                        if backend == Backend::Noop {
                            "not explicitly enabled"
                        } else {
                            "drivers/libraries could not be loaded"
                        }
                    } else {
                        "[unknown reason]"
                    };
                    write!(f, "{comma}{backend} {explanation}")?;
                }
            }
            RequestAdapterError::EnvNotSet => f.write_str("WGPU_ADAPTER_NAME not set")?,
        }
        Ok(())
    }
}

/// A buffer copy's offset and size are multiples of this.
pub const COPY_BUFFER_ALIGNMENT: u64 = 4;
/// A texture copy's bytes per row are a multiple of this.
pub const COPY_BYTES_PER_ROW_ALIGNMENT: u32 = 256;
