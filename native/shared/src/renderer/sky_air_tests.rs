//! `sky_air.rs`: the values with everything off are the neutral ones, and each setting reaches the
//! pictures it is for.

use super::*;
use crate::engine::EngineState;
use crate::gpu;

fn engine(w: u32, h: u32) -> Option<EngineState> {
    let instance = gpu::Instance::new(crate::gpu_env::descriptor());
    let adapter = crate::test_device::found(
        "sky air: no adapter",
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default())).ok(),
    )?;
    let (device, queue) = crate::test_device::found(
        "sky air: no device",
        pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok(),
    )?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, w, h));
    // Drift, noise and sky then depend on the frame count alone.
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    Some(eng)
}

#[test]
fn the_far_key_is_the_skys_and_off_it_limits_nothing() {
    let shader = crate::renderer::shaders::TAA_SHADER_WGSL;
    assert!(shader.contains("const TAA_SKY_KEY: f32 = 10000.0;"));
    assert_eq!(taa_far_key(true), 10_000.0);
    // The shader's keys are 1 / max(|w|, 1e-6): at most 1e6.
    assert!(taa_far_key(false) > 1.0e6 && taa_far_key(false).is_finite());
}

/// `source` as naga takes it, on a machine without a graphics card too.
fn validate(name: &str, source: &str) {
    let module = gpu::naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(source)));
    gpu::naga::valid::Validator::new(
        gpu::naga::valid::ValidationFlags::all(),
        gpu::naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{name}: {e:?}"));
}

#[test]
fn the_taa_shader_validates() {
    validate("taa", crate::renderer::shaders::TAA_SHADER_WGSL);
}

/// The depth keys TAA stored for a frame over a plain that reaches 60 km, from 300 m up.
fn far_plain_keys(far_match: bool) -> Option<Vec<f32>> {
    let mut eng = engine(256, 256)?;
    let r = &mut eng.renderer;
    r.set_taa_enabled(true);
    r.set_render_scale(1.0);
    r.set_camera_clip_planes(1.0, 100_000.0);
    r.set_taa_far_match(far_match);
    for _ in 0..3 {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.begin_mode_3d(0.0, 300.0, 0.0, 0.0, 300.0, -10.0, 0.0, 1.0, 0.0, 30.0, 0.0);
        r.draw_plane(0.0, 0.0, 0.0, 120_000.0, 120_000.0, 60.0, 90.0, 60.0, 255.0);
        r.end_mode_3d();
        eng.end_frame();
    }
    let r = &eng.renderer;
    let mut keys = Vec::new();
    // Both of the pair: which one the last frame wrote does not matter here.
    for (texture, view) in r
        .taa_depth_history_textures
        .iter()
        .zip(&r.taa_depth_history_views)
    {
        keys.extend(read_red(r, view, texture.width(), texture.height()));
    }
    Some(keys)
}

/// The red channel of a texture, read by a compute pass (the depth history is not a copy source).
fn read_red(r: &Renderer, view: &gpu::TextureView, w: u32, h: u32) -> Vec<f32> {
    let size = u64::from(w * h * 4);
    let make = |label: &str, usage: gpu::BufferUsages| {
        r.device.create_buffer(&gpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let values = make(
        "sky_air_test_values",
        gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_SRC,
    );
    let read = make(
        "sky_air_test_read",
        gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
    );
    let module = r.device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("sky_air_test_shader"),
        source: gpu::ShaderSource::Wgsl(READ_RED_WGSL.into()),
    });
    let pipeline = r
        .device
        .create_compute_pipeline(&gpu::ComputePipelineDescriptor {
            label: Some("sky_air_test_pipeline"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
    let group = r.device.create_bind_group(&gpu::BindGroupDescriptor {
        label: Some("sky_air_test_bg"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            gpu::BindGroupEntry {
                binding: 0,
                resource: gpu::BindingResource::TextureView(view),
            },
            gpu::BindGroupEntry {
                binding: 1,
                resource: values.as_entire_binding(),
            },
        ],
    });
    let mut encoder = r.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
    }
    encoder.copy_buffer_to_buffer(&values, 0, &read, 0, size);
    r.queue.submit([encoder.finish()]);
    read.slice(..)
        .map_async(gpu::MapMode::Read, |result| result.unwrap());
    let _ = r.device.poll(gpu::PollType::wait_indefinitely());
    let data = read.slice(..).get_mapped_range().to_vec();
    data.chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

const READ_RED_WGSL: &str = "
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> values: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(source);
    if (id.x < size.x && id.y < size.y) {
        values[id.y * size.x + id.x] = textureLoad(source, vec2<i32>(id.xy), 0).r;
    }
}
";

/// A plain beyond 10 km: its depth keys pass the sky's without the far match, and end at it with
/// the match; the keys of everything nearer are the same.
#[test]
fn the_far_match_ends_the_depth_keys_at_the_skys() {
    let (Some(off), Some(on)) = (far_plain_keys(false), far_plain_keys(true)) else {
        return;
    };
    assert_eq!(off.len(), on.len());
    let beyond = off.iter().filter(|k| **k > 10_100.0).count();
    assert!(
        beyond > 100,
        "only {beyond} keys beyond the sky's: no far plain"
    );
    let farthest = on.iter().copied().fold(0.0f32, f32::max);
    assert!(
        farthest <= 10_000.0,
        "a key of {farthest} with the far match"
    );
    for (i, (a, b)) in off.iter().zip(&on).enumerate() {
        if *a < 9_900.0 {
            assert_eq!(a, b, "key {i}, nearer than the limit");
        }
    }
}
