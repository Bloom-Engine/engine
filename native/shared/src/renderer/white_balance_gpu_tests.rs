use super::*;
use crate::engine::EngineState;
use crate::gpu;
use crate::renderer::{
    formats, quality_readback::ReadbackKind, LazyRenderPipeline, COMPOSITE_SHADER_WGSL,
};

fn scene(width: u32, height: u32) -> Option<EngineState> {
    let instance = gpu::Instance::new(crate::gpu_env::descriptor());
    let adapter = crate::test_device::found(
        "white balance: no adapter",
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default())).ok(),
    )?;
    let (device, queue) = crate::test_device::found(
        "white balance: no device",
        pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            required_features: adapter.features() & gpu::Features::TIMESTAMP_QUERY,
            ..Default::default()
        }))
        .ok(),
    )?;
    eprintln!("white balance: {}", adapter.get_info().name);
    let mut r = Renderer::new_headless(device, queue, width, height);
    r.set_taa_enabled(false);
    r.set_render_scale(1.0);
    r.set_ssao_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_ssr_enabled(false);
    r.set_bloom_enabled(false);
    r.set_shadows_enabled(false);
    r.set_aerial_perspective_strength(0.0);
    r.load_env_from_hdr(4, 2, &[0.0; 24]);
    r.set_env_intensity(0.0);
    Some(EngineState::new(r))
}

fn card(eng: &mut EngineState, screenshot: bool) {
    let light = transform(RGB_FROM_XYZ, source_white(2000.0));
    let [red, green, blue] = light.map(|c| 255.0 * c / light[0]);
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.begin_mode_3d(0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
    r.set_ambient_light(0.0, 0.0, 0.0, 0.0);
    r.set_directional_light(0.0, 0.0, 1.0, red, green, blue, 3.0);
    r.draw_cube(0.0, 0.0, 0.0, 3.0, 3.0, 0.1, 128.0, 128.0, 128.0, 255.0);
    r.screenshot_requested = screenshot;
    eng.end_frame();
}

// Use the real composite bindings for both the old arithmetic and the linear HDR probe.
fn pipeline(r: &Renderer, source: String, format: gpu::TextureFormat) -> LazyRenderPipeline {
    let module = r.device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("white_balance_test"),
        source: gpu::ShaderSource::Wgsl(source.into()),
    });
    let layout = r
        .device
        .create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&r.composite_layout)],
            immediate_size: 0,
        });
    LazyRenderPipeline::new(
        &r.device,
        &gpu::RenderPipelineDescriptor {
            label: Some("white_balance_test"),
            layout: Some(&layout),
            vertex: gpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(gpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                targets: &[Some(gpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: gpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        },
    )
}

#[test]
fn off_matches_the_unmodified_composite_byte_for_byte() {
    let Some(mut eng) = scene(128, 128) else {
        return;
    };
    let frame = |eng: &mut EngineState| {
        card(eng, true);
        eng.renderer.screenshot_data.take().unwrap().2
    };
    let default = frame(&mut eng);
    assert!(default.chunks_exact(4).any(|p| p != &default[..4]));
    eng.renderer.set_white_balance(2000.0, 1.0);
    assert!(frame(&mut eng) != default);
    eng.renderer.set_white_balance(2000.0, 0.0);
    assert!(frame(&mut eng) == default);
    eng.renderer.set_white_balance(0.0, 1.0);
    assert!(frame(&mut eng) == default);

    // Remove the gain and its branch entirely, independently of the uploaded uniform.
    let (prefix, rest) = COMPOSITE_SHADER_WGSL.split_once("fn balance(").unwrap();
    let (_, rest) = rest.split_once("\n}").unwrap();
    let (body, rest) = rest.split_once("if (u.white_balance").unwrap();
    let (_, tail) = rest.split_once('}').unwrap();
    let legacy = format!("{prefix}{}{tail}", body.replace("balance(", "("));
    eng.renderer.composite_pipeline =
        pipeline(&eng.renderer, legacy, gpu::TextureFormat::Bgra8UnormSrgb);
    assert!(frame(&mut eng) == default);
}

#[test]
fn grey_card_under_2000_k() {
    let Some(mut eng) = scene(64, 64) else { return };
    card(&mut eng, false);
    let r = &mut eng.renderer;
    // Stop before the display curve, which changes luminance. Manual exposure is one.
    let (linear, _) = COMPOSITE_SHADER_WGSL
        .split_once("var ldr = tonemap_select(hdr);")
        .unwrap();
    r.composite_pipeline = pipeline(
        r,
        format!("{linear}return vec4<f32>(hdr, 1.0); }}"),
        formats::HDR_FORMAT,
    );
    let (texture, view) = formats::create_hdr_rt(&r.device, 1, 1);
    let mut measure = |strength| {
        r.set_white_balance(2000.0, strength);
        let mut encoder = r
            .device
            .create_command_encoder(&gpu::CommandEncoderDescriptor { label: None });
        r.record_final_composite_pass(&mut encoder, &mut eng.profiler, &view, 0);
        let read = r.record_quality_texture(
            &mut encoder,
            &texture,
            "card",
            ReadbackKind::Hdr,
            gpu::TextureAspect::All,
            8,
        );
        r.queue.submit([encoder.finish()]);
        let slice = read.buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(gpu::MapMode::Read, move |result| tx.send(result).unwrap());
        let _ = r.device.poll(gpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv().unwrap().unwrap();
        let data = slice.get_mapped_range();
        let rgb: [f64; 3] = std::array::from_fn(|i| {
            half::f16::from_le_bytes([data[2 * i], data[2 * i + 1]]).to_f64()
        });
        drop(data);
        read.buffer.unmap();
        rgb
    };
    let [off, mid, on] = [0.0, 0.5, 1.0].map(&mut measure);
    eprintln!("card HDR: {off:?} -> {mid:?} -> {on:?}");
    assert!(off[0] > off[1] && off[1] > off[2] && off[2] > 0.0);
    let y = transform(XYZ_FROM_RGB, off)[1];
    assert!((transform(XYZ_FROM_RGB, on)[1] / y - 1.0).abs() < 0.01);
    let [lo, hi] = [f64::min, f64::max].map(|f| on.into_iter().reduce(f).unwrap());
    assert!(hi - lo < 0.01 * lo);
    for i in 0..3 {
        assert!((mid[i] - (off[i] + on[i]) / 2.0).abs() < 0.01 * y);
    }
}

#[test]
#[ignore = "GPU timestamp benchmark"]
fn composite_cost_1080p() {
    let Some(mut eng) = scene(1920, 1080) else {
        return;
    };
    if !eng.profiler.has_gpu() {
        eprintln!("skip: no GPU timestamps");
        return;
    }
    let mut times = [Vec::new(), Vec::new()];
    for frame in 0..220 {
        let on = frame % 2;
        eng.renderer.set_white_balance(2000.0, on as f32);
        eng.profiler.set_enabled(true);
        card(&mut eng, false);
        if frame >= 20 {
            let us = eng
                .profiler
                .snapshot()
                .into_iter()
                .find_map(|(name, _, gpu)| (name == "final_composite_pass").then_some(gpu?))
                .expect("composite timestamp");
            times[on].push(us);
        }
        // Start a fresh window so adjacent settings never share samples.
        eng.profiler.set_enabled(false);
    }
    let [off, on] = times.map(|mut t| {
        t.sort_by(f64::total_cmp);
        (t[49] + t[50]) / 2.0
    });
    eprintln!("1080p composite, 100 alternating pairs, median GPU us: off {off:.2}, on {on:.2}, delta {:.2}",on-off);
}
