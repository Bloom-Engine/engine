//! `Device::destroy`, through the facade only. The work submitted before finishes (its
//! `on_submitted_work_done` is called by the time `destroy` returns), the lost callback hears
//! `Destroyed` once, and after it nothing reports an error: a buffer is made (invalid), a write and
//! a command buffer that names it do nothing, a mapping fails, a poll returns, and a second
//! `destroy` is not heard. With `Validation::Default` an uncaught error would end the process, so
//! the test reaching its end is part of the proof.

use super::resolve_tests::device;
use crate::gpu;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::{Arc, Mutex};

fn buffer(device: &gpu::Device, label: &str) -> gpu::Buffer {
    device.create_buffer(&gpu::BufferDescriptor {
        label: Some(label),
        size: 256,
        usage: gpu::BufferUsages::COPY_SRC
            | gpu::BufferUsages::COPY_DST
            | gpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    })
}

#[test]
fn a_destroyed_device_is_lost_and_does_nothing_more() {
    let Some((device, queue)) = device() else {
        return;
    };
    let heard = Arc::new(Mutex::new(Vec::new()));
    let into = heard.clone();
    device.set_device_lost_callback(move |reason, message| {
        into.lock().unwrap().push((reason, message));
    });

    // Work before: it finishes, and who waits for it hears so.
    let before = buffer(&device, "before");
    queue.write_buffer(&before, 0, &[7; 256]);
    queue.submit(std::iter::empty::<gpu::CommandBuffer>());
    let done = Arc::new(AtomicBool::new(false));
    let into = done.clone();
    queue.on_submitted_work_done(move || into.store(true, SeqCst));

    device.destroy();
    assert!(
        done.load(SeqCst),
        "the work submitted before destroy was finished and heard"
    );
    {
        let heard = heard.lock().unwrap();
        assert_eq!(heard.len(), 1, "the lost callback, once: {heard:?}");
        assert_eq!(heard[0].0, gpu::DeviceLostReason::Destroyed);
    }

    // After: no errors, and nothing runs.
    let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
    let after = buffer(&device, "after");
    queue.write_buffer(&after, 0, &[1; 256]);
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("after destroy"),
    });
    encoder.copy_buffer_to_buffer(&before, 0, &after, 0, 256);
    queue.submit([encoder.finish()]);
    let mapped = Arc::new(Mutex::new(None));
    let into = mapped.clone();
    before
        .slice(..)
        .map_async(gpu::MapMode::Read, move |result| {
            *into.lock().unwrap() = Some(result.is_ok());
        });
    let _ = device.poll(gpu::PollType::wait_indefinitely());
    assert_eq!(*mapped.lock().unwrap(), Some(false), "a mapping fails");
    assert!(
        pollster::block_on(scope.pop()).is_none(),
        "a destroyed device reports no errors"
    );

    device.destroy();
    assert_eq!(
        heard.lock().unwrap().len(),
        1,
        "a second destroy is not heard"
    );
    eprintln!("device destroy: ok");
}
