//! The objects that create the others. Their creation methods take Bloom's
//! descriptors and convert them here; everything else is wgpu's own method,
//! reached through `Deref`. Creation is not a per-frame path.

#[cfg(not(bloom_hybrid))]
use super::BufferDescriptor;
use super::{types, Buffer, BufferInitDescriptor, BufferUsages};
use std::future::Future;
use std::ops::Deref;

macro_rules! wraps {
    ($(#[$doc:meta])* $name:ident) => {
        $(#[$doc])*
        #[derive(Clone, Debug)]
        #[repr(transparent)]
        pub struct $name(::wgpu::$name);

        impl Deref for $name {
            type Target = ::wgpu::$name;
            #[inline(always)]
            fn deref(&self) -> &Self::Target {
                &self.0
            }
        }
    };
}

wraps!(Instance);
wraps!(Adapter);
wraps!(Queue);

#[derive(Clone, Debug)]
#[repr(transparent)]
pub struct Device(::wgpu::Device);

impl Device {
    /// Whether two handles are one device.
    pub fn same(&self, other: &Device) -> bool {
        self.0 == other.0
    }
}

impl Deref for Device {
    type Target = ::wgpu::Device;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// What is submitted: wgpu's own, or in the hybrid a list.
#[cfg(not(bloom_hybrid))]
type Submitted = super::CommandBuffer;
#[cfg(bloom_hybrid)]
type Submitted = super::hybrid::CommandBuffer;

/// An error scope: wgpu's, answering in Bloom's `Error`.
#[must_use = "an error scope is popped to read what it caught"]
pub struct ErrorScope(::wgpu::ErrorScopeGuard);

impl ErrorScope {
    /// What the scope caught. Ready at once on native wgpu.
    pub fn pop(self) -> impl Future<Output = Option<super::Error>> {
        let popped = self.0.pop();
        async move { popped.await.map(super::wgpu_vocab::error_of) }
    }
}

/// A set of queries: wgpu's, as the backend's own type, because Bloom's timestamp writes name it.
#[repr(transparent)]
#[derive(Debug, Clone)]
pub struct QuerySet(pub(super) ::wgpu::QuerySet);

/// What a submission returns, to wait for: wgpu's, as the backend's own type, because Bloom's
/// `PollType` names it.
#[repr(transparent)]
#[derive(Debug, Clone)]
pub struct SubmissionIndex(pub(super) ::wgpu::SubmissionIndex);

impl Queue {
    #[inline(always)]
    pub fn submit(&self, commands: impl IntoIterator<Item = Submitted>) -> SubmissionIndex {
        #[cfg(not(bloom_hybrid))]
        let commands = commands.into_iter().map(|commands| commands.0);
        #[cfg(feature = "vulkan-hybrid")]
        return SubmissionIndex(super::hybrid::submit(&self.0, commands));
        #[cfg(not(feature = "vulkan-hybrid"))]
        SubmissionIndex(self.0.submit(commands))
    }
}

/// Bloom's `PollType` in wgpu's terms.
#[inline(always)]
fn poll_type(poll: super::PollType) -> ::wgpu::PollType {
    match poll {
        super::PollType::Wait {
            submission_index,
            timeout,
        } => ::wgpu::PollType::Wait {
            submission_index: submission_index.map(|index| index.0),
            timeout,
        },
        super::PollType::Poll => ::wgpu::PollType::Poll,
    }
}

impl Queue {
    #[inline(always)]
    pub fn write_texture(
        &self,
        texture: super::TexelCopyTextureInfo<'_>,
        data: &[u8],
        layout: super::TexelCopyBufferLayout,
        size: super::Extent3d,
    ) {
        self.0.write_texture(
            super::wgpu_textures::copy(texture),
            data,
            super::wgpu_vocab::buffer_layout(layout),
            super::wgpu_vocab::extent(size),
        );
    }
}

impl Instance {
    pub fn new(desc: super::InstanceDescriptor) -> Self {
        Self(::wgpu::Instance::new(super::wgpu_vocab::instance(desc)))
    }

    /// A surface for raw window handles.
    ///
    /// # Safety
    /// The handles stay valid for as long as the surface lives.
    pub unsafe fn create_surface_unsafe<'window>(
        &self,
        target: super::vocab::SurfaceTargetUnsafe,
    ) -> Result<super::Surface<'window>, ::wgpu::CreateSurfaceError> {
        // SAFETY: the caller's, as above.
        unsafe {
            self.0
                .create_surface_unsafe(super::wgpu_vocab::surface_target_unsafe(target))
                .map(super::Surface)
        }
    }

    /// A surface for a canvas.
    #[cfg(target_arch = "wasm32")]
    pub fn create_surface<'window>(
        &self,
        target: super::vocab::SurfaceTarget<'window>,
    ) -> Result<super::Surface<'window>, ::wgpu::CreateSurfaceError> {
        self.0
            .create_surface(super::wgpu_vocab::surface_target(target))
            .map(super::Surface)
    }

    pub fn request_adapter(
        &self,
        options: &super::RequestAdapterOptions<'_, '_>,
    ) -> impl Future<Output = Result<Adapter, super::RequestAdapterError>> {
        let adapter = self
            .0
            .request_adapter(&super::wgpu_vocab::request_adapter(options));
        async move {
            adapter
                .await
                .map(Adapter)
                .map_err(super::wgpu_vocab::adapter_error_of)
        }
    }

    pub fn enumerate_adapters(
        &self,
        backends: super::Backends,
    ) -> impl Future<Output = Vec<Adapter>> {
        let adapters = self
            .0
            .enumerate_adapters(super::wgpu_vocab::backends(backends));
        async move { adapters.await.into_iter().map(Adapter).collect() }
    }
}

impl Adapter {
    /// Whether the adapter can present to `surface`, as Bloom's own backends answer it.
    pub fn is_surface_supported(&self, surface: &super::Surface<'_>) -> bool {
        self.0.is_surface_supported(&surface.0)
    }

    pub fn get_info(&self) -> super::AdapterInfo {
        super::wgpu_vocab::adapter_info(self.0.get_info())
    }

    /// The features Bloom names that the adapter has.
    pub fn features(&self) -> super::Features {
        super::wgpu_vocab::features_of(self.0.features())
    }

    pub fn limits(&self) -> super::Limits {
        super::wgpu_vocab::limits_of(&self.0.limits())
    }

    pub fn request_device(
        &self,
        desc: &super::DeviceDescriptor<'_>,
    ) -> impl Future<Output = Result<(Device, Queue), ::wgpu::RequestDeviceError>> {
        #[cfg(test)]
        {
            let info = self.0.get_info();
            if info.backend == ::wgpu::Backend::Dx12
                && crate::test_device::warp(
                    info.vendor,
                    info.device,
                    &info.name,
                    info.device_type == ::wgpu::DeviceType::Cpu,
                )
            {
                crate::test_device::warp_turn();
            }
        }
        let device = self.0.request_device(&super::wgpu_vocab::device(desc));
        async move {
            device.await.map(|(device, queue)| {
                let device = Device(device);
                (device, Queue(queue))
            })
        }
    }
}

impl Device {
    #[inline(always)]
    pub(super) fn wgpu(&self) -> &::wgpu::Device {
        &self.0
    }

    pub fn adapter_info(&self) -> super::AdapterInfo {
        super::wgpu_vocab::adapter_info(self.0.adapter_info())
    }

    pub fn create_query_set(&self, desc: &super::QuerySetDescriptor<'_>) -> QuerySet {
        QuerySet(self.0.create_query_set(&super::wgpu_vocab::query_set(desc)))
    }

    /// Looks at the device's work, or waits for it.
    #[cfg(not(all(target_arch = "wasm32", feature = "web-goldens")))]
    #[inline(always)]
    pub fn poll(&self, poll: super::PollType) -> Result<super::PollStatus, super::PollError> {
        super::wgpu_vocab::poll_of(self.0.poll(poll_type(poll)))
    }

    /// Catches the errors `filter` names until the scope is popped or dropped.
    pub fn push_error_scope(&self, filter: super::vocab::ErrorFilter) -> ErrorScope {
        ErrorScope(
            self.0
                .push_error_scope(super::wgpu_vocab::error_filter(filter)),
        )
    }

    /// The features Bloom names that the device has.
    pub fn features(&self) -> super::Features {
        super::wgpu_vocab::features_of(self.0.features())
    }

    pub fn limits(&self) -> super::Limits {
        super::wgpu_vocab::limits_of(&self.0.limits())
    }

    /// Live objects and bytes, as wgpu-hal counts them.
    pub fn get_internal_counters(&self) -> super::InternalCounters {
        super::wgpu_vocab::counters_of(self.0.get_internal_counters())
    }

    /// Calls `handler` with each error no scope caught.
    pub fn on_uncaptured_error(&self, handler: std::sync::Arc<dyn super::UncapturedErrorHandler>) {
        self.0
            .on_uncaptured_error(std::sync::Arc::new(move |error| {
                handler(super::wgpu_vocab::error_of(error))
            }));
    }

    /// The golden tests in a browser only (`web_goldens`). In a page wgpu's `poll` returns at
    /// once, whatever was asked: nothing can be waited for there. In this build a `Wait`
    /// suspends until the browser reports the submitted work done, so code that maps a buffer,
    /// polls and reads keeps its meaning. A shipped web build has no such wait: the places in
    /// the renderer that read straight after a poll and are compiled for wasm32
    /// (`flush_sdf_cache_writes`, the morph timing, the GPU profiler's `frame_end`) are a
    /// fault there if a game reaches them.
    #[cfg(all(target_arch = "wasm32", feature = "web-goldens"))]
    pub fn poll(&self, poll: super::PollType) -> Result<super::PollStatus, super::PollError> {
        let wait = poll.is_wait();
        let status = super::wgpu_vocab::poll_of(self.0.poll(poll_type(poll)));
        if wait {
            crate::web_goldens::wait_for_gpu();
        }
        status
    }

    #[cfg(not(bloom_hybrid))]
    pub fn create_buffer(&self, desc: &BufferDescriptor<'_>) -> Buffer {
        Buffer::new(self.0.create_buffer(&::wgpu::BufferDescriptor {
            label: desc.label,
            size: desc.size,
            usage: buffer_usages(desc.usage),
            mapped_at_creation: desc.mapped_at_creation,
        }))
    }
}

/// `device.create_buffer_init` and `device.create_texture_with_data`.
pub trait DeviceExt {
    fn create_buffer_init(&self, desc: &BufferInitDescriptor<'_>) -> Buffer;

    fn create_texture_with_data(
        &self,
        queue: &Queue,
        desc: &super::TextureDescriptor<'_>,
        order: super::vocab::util::TextureDataOrder,
        data: &[u8],
    ) -> super::Texture;
}

impl DeviceExt for Device {
    fn create_buffer_init(&self, desc: &BufferInitDescriptor<'_>) -> Buffer {
        Buffer::new(::wgpu::util::DeviceExt::create_buffer_init(
            &self.0,
            &::wgpu::util::BufferInitDescriptor {
                label: desc.label,
                contents: desc.contents,
                usage: buffer_usages(desc.usage),
            },
        ))
    }

    fn create_texture_with_data(
        &self,
        queue: &Queue,
        desc: &super::TextureDescriptor<'_>,
        order: super::vocab::util::TextureDataOrder,
        data: &[u8],
    ) -> super::Texture {
        let order = super::wgpu_vocab::texture_data_order(order);
        let view_formats = super::wgpu_vocab::formats(desc.view_formats);
        let desc = super::wgpu_vocab::texture(desc, &view_formats);
        super::Texture(::wgpu::util::DeviceExt::create_texture_with_data(
            &self.0, &queue.0, &desc, order, data,
        ))
    }
}

/// Bloom's buffer usages and wgpu's, flag by flag.
const BUFFER_USAGES: [(BufferUsages, ::wgpu::BufferUsages); 12] = [
    (BufferUsages::MAP_READ, ::wgpu::BufferUsages::MAP_READ),
    (BufferUsages::MAP_WRITE, ::wgpu::BufferUsages::MAP_WRITE),
    (BufferUsages::COPY_SRC, ::wgpu::BufferUsages::COPY_SRC),
    (BufferUsages::COPY_DST, ::wgpu::BufferUsages::COPY_DST),
    (BufferUsages::INDEX, ::wgpu::BufferUsages::INDEX),
    (BufferUsages::VERTEX, ::wgpu::BufferUsages::VERTEX),
    (BufferUsages::UNIFORM, ::wgpu::BufferUsages::UNIFORM),
    (BufferUsages::STORAGE, ::wgpu::BufferUsages::STORAGE),
    (BufferUsages::INDIRECT, ::wgpu::BufferUsages::INDIRECT),
    (
        BufferUsages::QUERY_RESOLVE,
        ::wgpu::BufferUsages::QUERY_RESOLVE,
    ),
    (BufferUsages::BLAS_INPUT, ::wgpu::BufferUsages::BLAS_INPUT),
    (BufferUsages::TLAS_INPUT, ::wgpu::BufferUsages::TLAS_INPUT),
];

pub(super) fn buffer_usages(usage: types::BufferUsages) -> ::wgpu::BufferUsages {
    let mut out = ::wgpu::BufferUsages::empty();
    for (flag, theirs) in BUFFER_USAGES {
        if usage.contains(flag) {
            out |= theirs;
        }
    }
    out
}

/// wgpu's buffer usages as Bloom's: what `Buffer::usage` answers.
pub(super) fn buffer_usages_of(usage: ::wgpu::BufferUsages) -> types::BufferUsages {
    let mut out = types::BufferUsages::empty();
    for (flag, theirs) in BUFFER_USAGES {
        if usage.contains(theirs) {
            out = out.union(flag);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each of our flags arrives as wgpu's flag of the same name, and alone.
    #[test]
    fn buffer_usages_keep_their_names() {
        for (name, flag) in BufferUsages::FLAGS {
            assert_eq!(
                Some(buffer_usages(*flag)),
                ::wgpu::BufferUsages::from_name(name),
                "{name}"
            );
            assert_eq!(buffer_usages_of(buffer_usages(*flag)), *flag, "{name} back");
        }
        assert!(buffer_usages(BufferUsages::empty()).is_empty());
        assert_eq!(
            buffer_usages(BufferUsages::UNIFORM | BufferUsages::COPY_DST),
            ::wgpu::BufferUsages::UNIFORM | ::wgpu::BufferUsages::COPY_DST
        );
    }
}
