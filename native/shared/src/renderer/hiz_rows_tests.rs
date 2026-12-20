//! Level 0 of the linear-depth pyramid is one depth per 2x2 pixels, the same choice in every
//! row (issue 859). It read the depth buffer with a nearest sampler at the exact corner between
//! four pixels, where rounding picks either row, and picked differently from row to row: depth
//! off by a pixel's slope in some rows and not others, which the contact march turned into
//! lines along screen rows on a face up close.
//!
//! A plane tilted away from the camera fills the picture; on a plane 1/depth is linear in
//! screen y, so down every column its second difference is near zero against its first.

use super::Renderer;
use crate::{engine::EngineState, gpu};

const PLANE: u64 = 0x859_0201;

fn engine(w: u32, h: u32, scale: f32) -> Option<EngineState> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::all(),
        ..crate::gpu_env::descriptor()
    });
    let adapter = crate::test_device::found(
        "hiz rows: no GPU",
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default())).ok(),
    )?;
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .ok()?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, w, h));
    let r = &mut eng.renderer;
    r.set_taa_enabled(false);
    r.set_render_scale(scale);
    r.set_ssao_enabled(true);
    let plane = eng.models.gen_mesh_cube(40.0, 0.1, 40.0);
    assert!(eng
        .renderer
        .cache_model_data(PLANE, eng.models.get(plane).unwrap()));
    Some(eng)
}

/// Level 0 of the pyramid after one frame looking down at the plane: (width, height, depths).
fn level0(eng: &mut EngineState) -> (u32, u32, Vec<f32>) {
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.begin_mode_3d(0.0, 0.8, 0.0, 0.0, 0.0, -1.5, 0.0, 1.0, 0.0, 50.0, 0.0);
    r.set_directional_light(0.0, 1.0, 0.3, 255.0, 255.0, 255.0, 1.0);
    r.draw_model_cached(PLANE, [0.0, -0.05, -20.0], 1.0, [0.7, 0.7, 0.7, 1.0]);
    eng.end_frame();
    let r = &eng.renderer;
    let texture = &r.hiz_textures[0];
    let (w, h) = (texture.width(), texture.height());
    let row = (w * 4).div_ceil(256) * 256;
    let buffer = r.device.create_buffer(&gpu::BufferDescriptor {
        label: Some("hiz_rows_readback"),
        size: u64::from(row * h),
        usage: gpu::BufferUsages::MAP_READ | gpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = r
        .device
        .create_command_encoder(&gpu::CommandEncoderDescriptor { label: None });
    encoder.copy_texture_to_buffer(
        gpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: gpu::Origin3d::ZERO,
            aspect: gpu::TextureAspect::All,
        },
        gpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(h),
            },
        },
        gpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    r.queue.submit([encoder.finish()]);
    let slice = buffer.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(gpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    let _ = r.device.poll(gpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    receiver.recv().unwrap().unwrap();
    let bytes = slice.get_mapped_range().to_vec();
    buffer.unmap();
    let mut depths = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        let start = (y * row) as usize;
        depths.extend_from_slice(bytemuck::cast_slice(
            &bytes[start..start + (w * 4) as usize],
        ));
    }
    (w, h, depths)
}

/// Down every column of the lower half (the plane): the largest second difference of 1/depth
/// against the column's mean first difference.
fn worst_row_step(w: u32, h: u32, depths: &[f32]) -> f64 {
    let mut worst = 0f64;
    for x in (w / 8..w * 7 / 8).step_by(3) {
        let inv: Vec<f64> = (h / 2..h - 2)
            .map(|y| 1.0 / f64::from(depths[(y * w + x) as usize]))
            .collect();
        let first =
            inv.windows(2).map(|p| (p[1] - p[0]).abs()).sum::<f64>() / (inv.len() - 1) as f64;
        for p in inv.windows(3) {
            worst = worst.max((p[2] - 2.0 * p[1] + p[0]).abs() / first.max(1e-12));
        }
    }
    worst
}

#[test]
fn the_depth_pyramid_takes_the_same_depth_in_every_row() {
    for (w, h, scale) in [
        (960, 540, 1.0),
        (1280, 720, 1.0),
        (1366, 768, 1.0),
        (1920, 1080, 0.77),
    ] {
        let Some(mut eng) = engine(w, h, scale) else {
            return;
        };
        let (lw, lh, depths) = level0(&mut eng);
        let worst = worst_row_step(lw, lh, &depths);
        eprintln!("{w}x{h} at {scale}: level 0 {lw}x{lh}, worst row step {worst:.3}");
        assert!(
            worst < 0.25,
            "{w}x{h} at {scale}: rows of level 0 jump by {worst:.3} of a row's step"
        );
    }
}
