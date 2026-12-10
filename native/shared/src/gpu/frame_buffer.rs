//! Uniforms that are written in every frame that reads them.

use super::{BindingResource, Buffer, BufferDescriptor, BufferUsages, Device, Queue};
use bytemuck::Pod;
use std::marker::PhantomData;

/// One `T`, written whole. A native backend keeps a copy per frame in flight
/// and writes the current one, so a value from an earlier frame is not there
/// any more: a buffer written only when something changes must not be one of
/// these. wgpu keeps one copy and stages the write.
///
/// The `frame-buffer-check` feature finds the buffers that break the rule.
pub struct FrameBuffer<T> {
    buffer: Buffer,
    #[cfg(feature = "frame-buffer-check")]
    check: std::sync::Arc<check::State>,
    value: PhantomData<fn(&T)>,
}

impl Device {
    pub fn create_frame_buffer<T: Pod>(&self, label: &str) -> FrameBuffer<T> {
        let buffer = self.create_buffer(&BufferDescriptor {
            label: Some(label),
            size: size_of::<T>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        FrameBuffer {
            #[cfg(feature = "frame-buffer-check")]
            check: self.1.register(&buffer, label),
            buffer,
            value: PhantomData,
        }
    }
}

impl<T: Pod> FrameBuffer<T> {
    #[inline(always)]
    #[cfg_attr(feature = "frame-buffer-check", track_caller)]
    pub fn write(&self, queue: &Queue, value: &T) {
        #[cfg(feature = "frame-buffer-check")]
        self.check.written();
        queue.write_buffer(&self.buffer, 0, bytemuck::bytes_of(value));
    }

    #[inline(always)]
    pub fn as_entire_binding(&self) -> BindingResource<'_> {
        self.buffer.as_entire_binding()
    }
}

/// After the last submit of a frame. Nothing to do on wgpu.
#[cfg(not(feature = "metal-native"))]
#[inline(always)]
pub fn frame_ended(_device: &Device, _queue: &Queue) {
    #[cfg(feature = "frame-buffer-check")]
    _device.1.frame_ended(_queue);
    #[cfg(feature = "metal-hybrid")]
    super::hybrid::frame_ended();
}

#[cfg(feature = "frame-buffer-check")]
pub(super) use check::Check;

/// Overwrites every frame buffer after each frame. A picture that changes
/// with the feature on reads a buffer its frame did not write.
#[cfg(feature = "frame-buffer-check")]
mod check {
    use std::panic::Location;
    use std::sync::{Arc, Mutex, Weak};

    pub struct State {
        label: String,
        last: Mutex<Option<&'static Location<'static>>>,
    }

    /// The frame buffers of one device. Kept in it: ids repeat between instances.
    #[derive(Default)]
    pub struct Check(Mutex<Vec<(::wgpu::Buffer, Weak<State>)>>);

    impl std::fmt::Debug for Check {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("Check")
        }
    }

    impl State {
        /// Two writes in a frame are wrong if a submit between them reads the first.
        #[track_caller]
        pub fn written(&self) {
            let here = Location::caller();
            if let Some(before) = self.last.lock().unwrap().replace(here) {
                eprintln!(
                    "frame buffer {} written twice in a frame: {before}, {here}",
                    self.label
                );
            }
        }
    }

    impl Check {
        pub fn register(&self, buffer: &::wgpu::Buffer, label: &str) -> Arc<State> {
            let state = Arc::new(State {
                label: label.into(),
                last: Mutex::new(None),
            });
            let entry = (buffer.clone(), Arc::downgrade(&state));
            self.0.lock().unwrap().push(entry);
            state
        }

        pub fn frame_ended(&self, queue: &::wgpu::Queue) {
            self.0.lock().unwrap().retain(|(buffer, state)| {
                let Some(state) = state.upgrade() else {
                    return false;
                };
                *state.last.lock().unwrap() = None;
                // About zero as a float, small as a loop count.
                let junk = vec![7u32; buffer.size() as usize / 4];
                queue.write_buffer(buffer, 0, bytemuck::cast_slice(&junk));
                true
            });
        }
    }
}
