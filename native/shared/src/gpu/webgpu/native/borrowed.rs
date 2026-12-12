//! Debt, and the only file in `gpu/webgpu` that may name wgpu. The plain data the renderer and
//! this backend share (formats, limits, descriptors without objects) is still wgpu's, lent to
//! every backend of Bloom's own. Bloom's own types replace it slice by slice; each slice deletes
//! names here. The backend cannot pass its gate or become the browser's default while this file
//! has a name in it (`tools/gpu_facade.py` counts them).

pub use ::wgpu::wgt::{InternalCounters, PollError, PollStatus, PollType as PollTypeOf};
pub use ::wgpu::{
    rwh, DeviceDescriptor, Error, ExperimentalFeatures, Features, Limits, Trace,
    COPY_BUFFER_ALIGNMENT, COPY_BYTES_PER_ROW_ALIGNMENT,
};
pub use ::wgpu::{RequestAdapterError, UncapturedErrorHandler};
