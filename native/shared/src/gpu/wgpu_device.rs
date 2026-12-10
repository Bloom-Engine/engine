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
#[cfg_attr(not(feature = "frame-buffer-check"), repr(transparent))]
pub struct Device(
    ::wgpu::Device,
    #[cfg(feature = "frame-buffer-check")] pub(super) std::sync::Arc<super::frame_buffer::Check>,
);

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

impl Queue {
    #[inline(always)]
    pub fn submit(&self, commands: impl IntoIterator<Item = Submitted>) -> ::wgpu::SubmissionIndex {
        #[cfg(not(bloom_hybrid))]
        let commands = commands.into_iter().map(|commands| commands.0);
        #[cfg(feature = "metal-hybrid")]
        let commands = commands.into_iter().flat_map(|c| c.0).map(|c| c.0);
        #[cfg(feature = "vulkan-hybrid")]
        return super::hybrid::submit(&self.0, commands);
        #[cfg(not(feature = "vulkan-hybrid"))]
        self.0.submit(commands)
    }
}

impl Instance {
    pub fn new(desc: ::wgpu::InstanceDescriptor) -> Self {
        Self(::wgpu::Instance::new(desc))
    }

    pub fn request_adapter(
        &self,
        options: &::wgpu::RequestAdapterOptions<'_, '_>,
    ) -> impl Future<Output = Result<Adapter, ::wgpu::RequestAdapterError>> {
        let adapter = self.0.request_adapter(options);
        async move { adapter.await.map(Adapter) }
    }

    pub fn enumerate_adapters(
        &self,
        backends: ::wgpu::Backends,
    ) -> impl Future<Output = Vec<Adapter>> {
        let adapters = self.0.enumerate_adapters(backends);
        async move { adapters.await.into_iter().map(Adapter).collect() }
    }
}

impl Adapter {
    pub fn request_device(
        &self,
        desc: &::wgpu::DeviceDescriptor<'_>,
    ) -> impl Future<Output = Result<(Device, Queue), ::wgpu::RequestDeviceError>> {
        let device = self.0.request_device(desc);
        async move {
            device.await.map(|(device, queue)| {
                let device = Device(
                    device,
                    #[cfg(feature = "frame-buffer-check")]
                    Default::default(),
                );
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
        desc: &::wgpu::TextureDescriptor<'_>,
        order: ::wgpu::util::TextureDataOrder,
        data: &[u8],
    ) -> ::wgpu::Texture;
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
        desc: &::wgpu::TextureDescriptor<'_>,
        order: ::wgpu::util::TextureDataOrder,
        data: &[u8],
    ) -> ::wgpu::Texture {
        ::wgpu::util::DeviceExt::create_texture_with_data(&self.0, &queue.0, desc, order, data)
    }
}

pub(super) fn buffer_usages(usage: types::BufferUsages) -> ::wgpu::BufferUsages {
    use ::wgpu::BufferUsages as W;
    let mut out = W::empty();
    for (flag, theirs) in [
        (BufferUsages::MAP_READ, W::MAP_READ),
        (BufferUsages::MAP_WRITE, W::MAP_WRITE),
        (BufferUsages::COPY_SRC, W::COPY_SRC),
        (BufferUsages::COPY_DST, W::COPY_DST),
        (BufferUsages::INDEX, W::INDEX),
        (BufferUsages::VERTEX, W::VERTEX),
        (BufferUsages::UNIFORM, W::UNIFORM),
        (BufferUsages::STORAGE, W::STORAGE),
        (BufferUsages::INDIRECT, W::INDIRECT),
        (BufferUsages::QUERY_RESOLVE, W::QUERY_RESOLVE),
        (BufferUsages::BLAS_INPUT, W::BLAS_INPUT),
    ] {
        if usage.contains(flag) {
            out |= theirs;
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
        }
        assert!(buffer_usages(BufferUsages::empty()).is_empty());
        assert_eq!(
            buffer_usages(BufferUsages::UNIFORM | BufferUsages::COPY_DST),
            ::wgpu::BufferUsages::UNIFORM | ::wgpu::BufferUsages::COPY_DST
        );
    }
}
