//! `destroy` with `Validation::Full`, through the facade only. A command buffer recorded before
//! a buffer it copies from is destroyed is refused when submitted after: a validation error,
//! nothing submitted, and no crash (its memory may be freed by then). Commands and writes that
//! name the buffer after it is destroyed are validation errors too. The colour target the copy
//! would have made green keeps the red of the submit before.
//!
//! Not on D3D12, where `destroy` only marks the object, so far (`life.rs`).

use super::resolve_tests::{device, read, target};
use crate::gpu;

const SIZE: u32 = 64;

#[test]
fn a_command_buffer_naming_a_destroyed_buffer_is_refused() {
    let Some((device, queue)) = device() else {
        return;
    };
    device.set_validation(gpu::Validation::Full);

    let usage = gpu::TextureUsages::RENDER_ATTACHMENT
        | gpu::TextureUsages::COPY_SRC
        | gpu::TextureUsages::COPY_DST;
    let colour = target(&device, 1, usage);
    let colour_view = colour.create_view(&Default::default());
    let row = SIZE * 4;
    let green = device.create_buffer(&gpu::BufferDescriptor {
        label: Some("green texels"),
        size: (row * SIZE) as u64,
        usage: gpu::BufferUsages::COPY_SRC | gpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let texels: Vec<u8> = [0, 255, 0, 255].repeat((SIZE * SIZE) as usize);
    queue.write_buffer(&green, 0, &texels);

    // Red, submitted and valid.
    let mut encoder =
        device.create_command_encoder(&gpu::CommandEncoderDescriptor { label: Some("red") });
    let red = [Some(gpu::ColorTarget::new(
        &colour_view,
        gpu::LoadOp::Clear(gpu::Color::RED),
        gpu::StoreOp::Store,
    ))];
    encoder.begin_render(&gpu::RenderTargets {
        label: Some("red"),
        color: &red,
        depth: None,
        timestamps: None,
    });
    queue.submit([encoder.finish()]);

    // Green, copied from the buffer, recorded while the buffer is whole.
    let copy = |encoder: &mut gpu::CommandEncoder| {
        encoder.copy_buffer_to_texture(
            gpu::TexelCopyBufferInfo {
                buffer: &green,
                layout: gpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(SIZE),
                },
            },
            colour.as_image_copy(),
            gpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
        )
    };
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("green"),
    });
    copy(&mut encoder);
    let stale = encoder.finish();

    // Destroyed, then submitted: refused, nothing goes.
    green.destroy();
    let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
    queue.submit([stale]);
    let error = pollster::block_on(scope.pop()).expect("an error at submit");
    let error = error.to_string();
    assert!(error.contains("destroyed since it was recorded"), "{error}");

    // Named after: a recording error, and its submit refused too.
    let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("after"),
    });
    copy(&mut encoder);
    let error = pollster::block_on(scope.pop()).expect("an error at the copy");
    let error = error.to_string();
    assert!(error.contains("is destroyed"), "{error}");
    let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
    queue.submit([encoder.finish()]);
    let error = pollster::block_on(scope.pop()).expect("an error at the second submit");
    assert!(error.to_string().contains("a command buffer is invalid"));

    // Written after: an error, not a write.
    let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
    queue.write_buffer(&green, 0, &texels[..4]);
    let error = pollster::block_on(scope.pop()).expect("an error at write_buffer");
    assert!(error.to_string().contains("is destroyed"));

    let encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
        label: Some("read back"),
    });
    let (bytes, row) = read(&device, &queue, encoder, &colour);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let at = (y * row + x * 4) as usize;
            assert_eq!(bytes[at..at + 4], [255, 0, 0, 255], "texel ({x}, {y})");
        }
    }
    eprintln!("destroy refused: ok");
}
