//! A mesh's index buffer and the width of its indices.
//!
//! A mesh whose indices all fit in 16 bits has them in 16, half the memory. Which width a buffer has
//! travels with it, so that a pass binds it with the right one: `set_index_buffer(x.slice(..), x.format())`.
//! Everything else sees the plain buffer (`Deref`). The shared arena and the
//! immediate-mode geometry hold 32-bit indices (`wide`), as shaders read the arena as words.

use crate::gpu::{self, util::DeviceExt};
use std::ops::Deref;

#[derive(Clone, Debug)]
pub struct IndexBuffer {
    buffer: gpu::Buffer,
    format: gpu::IndexFormat,
}

impl IndexBuffer {
    /// A buffer of `indices`, in 16 bits where they fit.
    pub(crate) fn new(
        device: &gpu::Device,
        label: &str,
        indices: &[u32],
        usage: gpu::BufferUsages,
    ) -> Self {
        let narrow: Option<Vec<u16>> = indices.iter().map(|&i| u16::try_from(i).ok()).collect();
        let (contents, format): (&[u8], _) = match &narrow {
            Some(indices) => (bytemuck::cast_slice(indices), gpu::IndexFormat::Uint16),
            None => (bytemuck::cast_slice(indices), gpu::IndexFormat::Uint32),
        };
        Self {
            buffer: device.create_buffer_init(&gpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage: usage | gpu::BufferUsages::INDEX,
            }),
            format,
        }
    }

    /// A buffer that holds 32-bit indices.
    pub(crate) fn wide(buffer: gpu::Buffer) -> Self {
        Self {
            buffer,
            format: gpu::IndexFormat::Uint32,
        }
    }

    pub(crate) fn format(&self) -> gpu::IndexFormat {
        self.format
    }

    /// Bytes an index takes.
    pub(crate) fn width(&self) -> u64 {
        match self.format {
            gpu::IndexFormat::Uint16 => 2,
            gpu::IndexFormat::Uint32 => 4,
        }
    }
}

impl Deref for IndexBuffer {
    type Target = gpu::Buffer;

    fn deref(&self) -> &gpu::Buffer {
        &self.buffer
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indices_take_16_bits_where_they_fit() {
        let Some((device, _queue)) = crate::test_device::found("index_buffer.rs", device()) else {
            return;
        };
        let make =
            |indices: &[u32]| IndexBuffer::new(&device, "test", indices, gpu::BufferUsages::INDEX);
        let narrow = make(&[0, 65_535, 2]);
        assert_eq!(narrow.format(), gpu::IndexFormat::Uint16);
        // three indices, padded to a whole word
        assert_eq!((narrow.width(), narrow.size()), (2, 8));
        let wide = make(&[0, 65_536, 2]);
        assert_eq!(wide.format(), gpu::IndexFormat::Uint32);
        assert_eq!((wide.width(), wide.size()), (4, 12));
    }

    fn device() -> Option<(gpu::Device, gpu::Queue)> {
        let instance = gpu::Instance::new(gpu::InstanceDescriptor {
            backends: gpu::Backends::all(),
            ..crate::gpu_env::descriptor()
        });
        let adapter =
            pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
                .ok()?;
        pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor::default())).ok()
    }
}
