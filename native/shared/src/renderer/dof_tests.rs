use super::PostFxSource;
use crate::engine::EngineState;
use crate::gpu;
use crate::renderer::{Renderer, Vertex3D};
use std::cell::Cell;

thread_local! {
    // Render one reference frame through the old input without affecting other tests.
    pub(super) static REFERENCE_SOURCE: Cell<Option<PostFxSource>> = const { Cell::new(None) };
}

const GATES: [f32; 5] = [0.0, -4.0, -8.0, -12.0, -16.0];

fn scene(width: u32) -> Option<EngineState> {
    let instance = gpu::Instance::new(crate::gpu_env::descriptor());
    let adapter = crate::test_device::found(
        "DoF: no adapter",
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default())).ok(),
    )?;
    let (device, queue) = crate::test_device::found(
        "DoF: no device",
        pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok(),
    )?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, width, width / 2));
    let r = &mut eng.renderer;
    r.set_auto_exposure(false);
    r.set_ssao_enabled(false);
    r.set_ssr_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_platform_upscaler(false);
    r.set_taa_enabled(false);
    r.set_render_scale(1.0);
    r.set_bloom_enabled(true);
    r.set_bloom_intensity(0.65);
    r.set_fog_color(0.08, 0.21, 0.38);
    r.set_fog_density(0.055);
    r.set_dof_enabled(true);
    r.set_dof_focus_distance(5.0);
    r.set_dof_aperture(0.028);
    r.set_dof_range(0.8, 0.8, 0.016);

    // The nearest pair of lamps stays sharp while the others recede into fog.
    for z in GATES {
        for x in [-2.6, 2.6] {
            let vertex = |dx: f32, y: f32| Vertex3D {
                position: [x + dx, y, z + 0.31],
                normal: [0.0, 0.0, 1.0],
                color: [1.0; 4],
                ..Default::default()
            };
            let lamp = eng.scene.create_node();
            eng.scene.update_geometry(
                lamp,
                vec![
                    vertex(-0.09, 0.6),
                    vertex(0.09, 0.6),
                    vertex(0.09, 2.4),
                    vertex(-0.09, 2.4),
                ],
                vec![0, 1, 2, 0, 2, 3],
            );
            eng.scene.set_material_emissive_factor(lamp, 24.0, 5.0, 0.4);
        }
    }
    Some(eng)
}

fn frame(eng: &mut EngineState) -> Vec<u8> {
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.begin_mode_3d(0.0, 1.5, 5.0, 0.0, 1.5, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
    r.set_ambient_light(180.0, 210.0, 255.0, 0.25);
    r.set_directional_light(0.6, 1.0, 0.25, 255.0, 230.0, 190.0, 1.5);
    r.draw_cube(0.0, -0.1, -8.0, 40.0, 0.2, 32.0, 50.0, 60.0, 80.0, 255.0);
    r.draw_cube(0.0, 4.0, -22.0, 48.0, 20.0, 1.0, 30.0, 40.0, 60.0, 255.0);
    for z in GATES.map(f64::from) {
        for x in [-2.6, 2.6] {
            r.draw_cube(x, 1.5, z, 0.6, 3.0, 0.6, 45.0, 55.0, 75.0, 255.0);
        }
        r.draw_cube(0.0, 3.15, z, 6.0, 0.3, 0.7, 85.0, 95.0, 120.0, 255.0);
    }
    r.screenshot_requested = true;
    eng.end_frame();
    eng.renderer.screenshot_data.take().unwrap().2
}

fn assert_same(a: &[u8], b: &[u8], route: &str) {
    assert_eq!(a.len(), b.len());
    assert!(
        a.chunks_exact(4).any(|p| p != &a[..4]),
        "{route}: flat frame"
    );
    let changed = a
        .chunks_exact(4)
        .zip(b.chunks_exact(4))
        .filter(|(p, q)| p != q)
        .count();
    assert_eq!(
        changed,
        0,
        "{route}: differing pixels out of {}",
        a.len() / 4
    );
}

#[test]
fn in_focus_dof_keeps_the_native_composite_without_taa() {
    let Some(mut eng) = scene(256) else { return };
    eng.renderer.set_dof_enabled(false);
    let plain = frame(&mut eng);
    eng.renderer.set_dof_enabled(true);
    eng.renderer
        .set_dof_range(f32::INFINITY, f32::INFINITY, 0.0);
    let sharp = frame(&mut eng);
    assert_same(&plain, &sharp, "native without TAA");
    assert!(eng.renderer.dof_bind_group_cache[PostFxSource::Composed as usize].is_some());
}

#[test]
fn dof_keeps_the_same_taa_and_upscale_inputs() {
    use PostFxSource::{Taa0, Taa1, Upscale};
    let (Some(mut actual), Some(mut reference)) = (scene(256), scene(256)) else {
        return;
    };
    // Match the jitter and history on both runs, including both TAA cache slots.
    for (name, scale, taa, tsr, platform, sources) in [
        ("native TAA", 1.0, true, false, false, [Taa0, Taa1]),
        ("TSR", 0.5, true, true, false, [Taa0, Taa1]),
        ("TAA then spatial", 0.5, true, false, false, [Upscale; 2]),
        (
            "spatial without TAA",
            0.5,
            false,
            false,
            false,
            [Upscale; 2],
        ),
        ("MetalFX", 0.5, true, true, true, [Upscale; 2]),
    ] {
        for eng in [&mut actual, &mut reference] {
            eng.renderer.set_render_scale(scale);
            eng.renderer.set_taa_enabled(taa);
            eng.renderer.set_temporal_upscale(tsr);
        }
        if !actual.renderer.set_platform_upscaler(platform)
            || !reference.renderer.set_platform_upscaler(platform)
        {
            eprintln!("skip: MetalFX unavailable");
            continue;
        }
        let upscaled = actual.renderer.platform_upscaled_frames();
        for source in sources {
            REFERENCE_SOURCE.set(Some(source));
            let expected = frame(&mut reference);
            let result = frame(&mut actual);
            assert_same(&expected, &result, name);
            assert!(
                actual.renderer.dof_bind_group_cache[source as usize].is_some(),
                "{name}: {source:?}"
            );
        }
        if platform {
            assert_eq!(actual.renderer.platform_upscaled_frames() - upscaled, 2);
        }
    }
}

#[test]
#[ignore = "write the PR images"]
fn capture_dof_taa_off() {
    let Some(mut eng) = scene(1024) else { return };
    let dir = std::path::Path::new("../../target/dof-taa-off");
    std::fs::create_dir_all(dir).unwrap();
    REFERENCE_SOURCE.set(Some(PostFxSource::Hdr));
    let before = frame(&mut eng);
    let after = frame(&mut eng);
    assert!(before != after);
    for (name, mut pixels) in [("before.png", before), ("after.png", after)] {
        // The headless surface stores BGRA.
        for pixel in pixels.chunks_exact_mut(4) {
            pixel.swap(0, 2);
        }
        image::save_buffer(dir.join(name), &pixels, 1024, 512, image::ColorType::Rgba8).unwrap();
    }
}
