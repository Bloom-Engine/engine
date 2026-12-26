//! Render-target sizing invariant.
//!
//! The pass chain computes viewports and compute dispatches from
//! `render_extent()` (surface * render_scale) and writes into the
//! depth/HDR/G-buffer targets. Those two must agree from the very first
//! frame.
//!
//! The golden suite cannot cover this: its harness explicitly selects native
//! render scale immediately after construction, which resizes and repairs the
//! invariant before
//! anything renders. A real host does not — every `attach_engine`
//! platform (macOS/iOS/tvOS/Linux/Android) boots and then only resizes
//! when the OS-reported window size *changes*, which is false on frame
//! 1. That left those platforms rendering against targets sized to the
//! full surface while the passes ran at half extent: post-FX silently
//! dropped out, and the depth-snapshot copy failed validation outright
//! whenever a scene-reading translucent material was in view.

use bloom_shared::gpu;
use bloom_shared::profiler::Profiler;
use bloom_shared::renderer::Renderer;
use bloom_shared::scene::SceneGraph;

fn try_renderer() -> Option<Renderer> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        ..bloom_shared::gpu_env::descriptor()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()?;
    if adapter.get_info().device_type == gpu::DeviceType::Cpu {
        return None;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .ok()?;
    Some(Renderer::new_headless(device, queue, 256, 256))
}

/// Straight out of the constructor — no resize, no TAA toggle, which is
/// exactly what a freshly attached host looks like on frame 1.
#[test]
fn render_targets_match_render_extent_at_construction() {
    let Some(r) = try_renderer() else {
        eprintln!("no GPU adapter — skipping");
        return;
    };
    assert_eq!(
        r.render_target_extent(),
        r.render_extent(),
        "render targets disagree with render_extent straight out of the \
         constructor — the boot path is not honouring render_scale"
    );
}

/// The invariant must survive the scale/TAA setters and an explicit
/// resize, not just hold at construction.
#[test]
fn render_targets_track_render_extent_through_changes() {
    let Some(mut r) = try_renderer() else {
        eprintln!("no GPU adapter — skipping");
        return;
    };

    r.set_render_scale(1.0);
    assert_eq!(
        r.render_target_extent(),
        r.render_extent(),
        "after set_render_scale(1.0)"
    );

    r.set_render_scale(0.5);
    assert_eq!(
        r.render_target_extent(),
        r.render_extent(),
        "after set_render_scale(0.5)"
    );

    r.resize(640, 480, 640, 480);
    assert_eq!(r.render_target_extent(), r.render_extent(), "after resize");

    r.set_taa_enabled(false);
    assert_eq!(
        r.render_target_extent(),
        r.render_extent(),
        "after set_taa_enabled(false)"
    );
    assert_eq!(
        r.render_scale(),
        0.5,
        "TAA toggles must not silently change render resolution"
    );
}

#[test]
fn quality_presets_own_resolution_reconstruction_and_sharpening() {
    let Some(mut r) = try_renderer() else {
        eprintln!("no GPU adapter — skipping");
        return;
    };

    let expected = [
        (0, (128, 128), false, 0, 0.0),
        (1, (172, 172), false, 1, 0.25),
        (2, (192, 192), true, 1, 0.40),
        (3, (218, 218), true, 1, 0.45),
        (4, (256, 256), true, 1, 0.85),
    ];
    for (preset, extent, taa, upscale, sharpen) in expected {
        r.apply_quality_preset(preset);
        assert_eq!(r.render_extent(), extent, "preset {preset} extent");
        assert_eq!(r.taa_enabled, taa, "preset {preset} TAA");
        assert_eq!(r.upscale_mode, upscale, "preset {preset} upscale");
        assert_eq!(
            r.sharpen_strength, sharpen,
            "preset {preset} composite sharpen"
        );
        assert_eq!(r.cas_strength, 0.0, "preset {preset} extra CAS pass");
    }
}

/// The deferred frame path must honor the render-target override — the
/// regression this pins: until 2026-07-17, `end_frame_with_scene` acquired
/// the surface unconditionally and ignored `rt_color_view`, so
/// render-to-texture silently no-oped for every 3D app (the editor's
/// thumbnails drew as nothing; even a bare clear never reached the texture).
///
/// The test shape makes the old behavior impossible to miss: headless there
/// is no surface, so without the override branch the frame early-returns and
/// the RT stays all zeros. With the fix, the frame's final passes write the
/// RT — we read it back and require the clear color to have arrived.
#[test]
fn deferred_frame_writes_render_target_override() {
    let Some(mut r) = try_renderer() else {
        eprintln!("no GPU adapter — skipping");
        return;
    };

    const W: u32 = 64;
    const H: u32 = 64;
    let (_bg_idx, tex_idx) = r.create_render_texture(W, H);

    // Arm the override exactly the way bloom_begin_texture_mode does.
    let color_view = r
        .get_texture_ref(tex_idx)
        .expect("render texture registered")
        .create_view(&gpu::TextureViewDescriptor::default());
    let depth_tex = r.device.create_texture(&gpu::TextureDescriptor {
        label: Some("test_rt_depth"),
        size: gpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: gpu::TextureDimension::D2,
        format: gpu::TextureFormat::Depth32Float,
        usage: gpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    r.rt_depth_view = Some(depth_tex.create_view(&gpu::TextureViewDescriptor::default()));
    r.rt_depth_texture = Some(depth_tex);
    r.rt_color_view = Some(color_view);
    r.rt_width = W;
    r.rt_height = H;

    // A distinctive clear so "the frame arrived" is unambiguous.
    r.set_clear_color(255.0, 0.0, 255.0, 255.0);

    let mut scene = SceneGraph::new();
    let mut profiler = Profiler::new();
    r.begin_frame();
    r.end_frame_with_scene(&mut scene, &mut profiler);

    // Clear the override (endTextureMode).
    r.end_texture_mode();

    // Read the RT back and look at the center pixel.
    let tex = r
        .get_texture_ref(tex_idx)
        .expect("render texture registered");
    let bpr = (W * 4 + 255) & !255;
    let buf = r.device.create_buffer(&gpu::BufferDescriptor {
        label: Some("test_rt_readback"),
        size: (bpr * H) as u64,
        usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = r
        .device
        .create_command_encoder(&gpu::CommandEncoderDescriptor { label: None });
    enc.copy_texture_to_buffer(
        gpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: gpu::Origin3d::ZERO,
            aspect: gpu::TextureAspect::All,
        },
        gpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bpr),
                rows_per_image: Some(H),
            },
        },
        gpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
    );
    r.queue.submit(std::iter::once(enc.finish()));

    let slice = buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(gpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = r.device.poll(gpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    rx.recv().expect("map callback").expect("map ok");

    let data = slice.get_mapped_range();
    let center = ((H / 2) * bpr + (W / 2) * 4) as usize;
    let px = [
        data[center],
        data[center + 1],
        data[center + 2],
        data[center + 3],
    ];
    drop(data);

    // Channel order differs by surface format (RGBA vs BGRA) and the clear
    // rides through tonemapping — so the contract is deliberately loose:
    // the pixel must be MAGENTA-ISH (both outer channels well above the
    // middle one), which an untouched all-zeros texture can never satisfy.
    assert!(
        px[0] > 60 && px[2] > 60 && px[1] < px[0] / 2 && px[1] < px[2] / 2,
        "render target did not receive the deferred frame (center pixel {:?}) — \
         end_frame_with_scene is ignoring rt_color_view again",
        px
    );
}

/// The output scale applies once, to the window's size. Changing the render
/// scale (dynamic resolution does it all the time) or the temporal upscaler
/// rebuilds from the window, never from the already scaled surface: that once
/// applied the output scale again per change, and a 4K window at 0.75 ended at
/// 1215 x 683 after four render-scale steps.
#[test]
fn output_scale_does_not_compound_through_render_scale_changes() {
    let Some(mut r) = try_renderer() else {
        eprintln!("no GPU adapter — skipping");
        return;
    };
    r.set_output_scale(0.5);
    assert_eq!((r.physical_width(), r.physical_height()), (128, 128));
    for s in [0.75, 0.5, 1.0, 0.6, 0.85] {
        r.set_render_scale(s);
        assert_eq!(
            (r.physical_width(), r.physical_height()),
            (128, 128),
            "surface shrank after set_render_scale({s})"
        );
        assert_eq!(r.render_target_extent(), r.render_extent());
    }
    r.set_temporal_upscale(false);
    r.set_temporal_upscale(true);
    assert_eq!((r.physical_width(), r.physical_height()), (128, 128));
    r.set_output_scale(1.0);
    assert_eq!((r.physical_width(), r.physical_height()), (256, 256));
}

/// Below an output scale of 1 the pipeline shrinks and the presented texture does not, through
/// every kind of resize and back at 1.
#[test]
fn the_screen_keeps_its_size_below_an_output_scale_of_one() {
    let Some(mut r) = try_renderer() else {
        eprintln!("no GPU adapter — skipping");
        return;
    };
    r.set_screen_scale(true);
    r.set_output_scale(0.5);
    assert_eq!(r.screen_size(), (256, 256));
    assert_eq!((r.physical_width(), r.physical_height()), (128, 128));
    r.set_render_scale(0.75);
    assert_eq!(r.screen_size(), (256, 256));
    r.window_resized(300, 200, 300, 200);
    assert_eq!(r.screen_size(), (300, 200));
    assert_eq!((r.physical_width(), r.physical_height()), (150, 100));
    r.set_output_scale(1.0);
    assert_eq!(r.screen_size(), (300, 200));
    assert_eq!((r.physical_width(), r.physical_height()), (300, 200));
    r.set_output_scale(0.5);
    r.set_screen_scale(false);
    assert_eq!(r.screen_size(), (150, 100));
}

/// The setter says whether there was a probe to set.
#[test]
fn planar_reflection_distance_reports_a_missing_probe() {
    let Some(mut r) = try_renderer() else {
        eprintln!("no GPU adapter — skipping");
        return;
    };
    assert!(!r.set_planar_reflection_distance(0, 50.0));
    assert!(!r.set_planar_reflection_distance(1, 50.0));
    let probe = r.create_planar_reflection(0.0, [0.0, 1.0, 0.0], 64);
    assert!(r.set_planar_reflection_distance(probe, 50.0));
}

/// Dropping a renderer releases every GPU object it made. The material system
/// once `mem::forget`-ed a stub depth texture, two views and a sampler; each
/// handle holds the device, so no renderer's device or memory heaps were ever
/// freed (about 580 MB per renderer on a Radeon 760M, and the golden suite ran
/// out of memory after ~30 renderers).
#[test]
fn dropping_a_renderer_releases_its_textures() {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        ..bloom_shared::gpu_env::descriptor()
    });
    let Ok(adapter) =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
    else {
        eprintln!("no GPU adapter — skipping");
        return;
    };
    if adapter.get_info().device_type == gpu::DeviceType::Cpu {
        eprintln!("software adapter — skipping");
        return;
    }
    let Ok((device, queue)) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..Default::default()
    })) else {
        return;
    };
    let keep = device.clone();
    let mut r = Renderer::new_headless(device, queue, 256, 256);
    r.begin_frame();
    r.end_frame();
    // Counted by every wgpu-hal backend. Texture memory is not: Metal's leaves it at zero.
    let live = keep.get_internal_counters().hal;
    assert!(
        live.textures.read() > 0 && live.texture_views.read() > 0,
        "wgpu counters are off: the check would be vacuous"
    );
    drop(r);
    let _ = keep.poll(gpu::PollType::wait_indefinitely());
    let after = keep.get_internal_counters().hal;
    assert_eq!(
        (
            after.textures.read(),
            after.texture_views.read(),
            after.texture_memory.read()
        ),
        (0, 0, 0),
        "textures outlived their renderer"
    );
}
