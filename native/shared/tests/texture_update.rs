//! A texture a game rewrites every frame (`updateTextureRgba8`) shows its new pixels in the frame
//! it was rewritten, under the same handle; another size is refused.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::renderer::Renderer;

const SIZE: u32 = 64;

fn engine() -> Option<EngineState> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        backend_options: gpu::BackendOptions::from_env_or_default(),
        ..bloom_shared::gpu_env::descriptor()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()?;
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        required_features: adapter.features(),
        ..Default::default()
    }))
    .ok()?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, SIZE, SIZE));
    // The engine's fixed clock: time-driven content (the sky, wind, dither noise, drift) then
    // depends on the frame count, not on how long a cold first run took.
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    eng.renderer.set_taa_enabled(false);
    Some(eng)
}

fn solid(rgb: [u8; 3]) -> Vec<u8> {
    (0..SIZE * SIZE)
        .flat_map(|_| [rgb[0], rgb[1], rgb[2], 255])
        .collect()
}

/// A frame with the texture drawn over the whole picture; the middle pixel, RGB.
fn shot(eng: &mut EngineState, idx: u32) -> [u8; 3] {
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.set_clear_color(0.0, 0.0, 0.0, 255.0);
    r.draw_texture(idx, 0.0, 0.0, 255.0, 255.0, 255.0, 255.0);
    r.screenshot_requested = true;
    eng.end_frame();
    let (_, _, rgba) = eng.renderer.screenshot_data.take().expect("a picture");
    let i = ((SIZE / 2 * SIZE + SIZE / 2) * 4) as usize;
    // (BGRA)
    [rgba[i + 2], rgba[i + 1], rgba[i]]
}

#[test]
fn a_texture_rewritten_each_frame_shows_its_new_pixels_that_frame() {
    let Some(mut eng) = engine() else {
        eprintln!("skip: no GPU device");
        return;
    };
    let handle = {
        let EngineState {
            textures, renderer, ..
        } = &mut eng;
        textures.load_texture_rgba8(renderer, SIZE, SIZE, &solid([220, 20, 20]), 0)
    };
    assert!(handle > 0.0);
    let idx = eng
        .textures
        .get(handle)
        .expect("the texture")
        .bind_group_idx;
    let first = shot(&mut eng, idx);
    let mut seen = vec![first];
    for rgb in [[20u8, 220, 20], [20, 20, 220], [220, 220, 20]] {
        let written = {
            let EngineState {
                textures, renderer, ..
            } = &mut eng;
            textures.update_texture_rgba8(renderer, handle, SIZE, SIZE, &solid(rgb), 0)
        };
        assert!(written, "the update was refused");
        let got = shot(&mut eng, idx);
        seen.push(got);
        println!("wrote {rgb:?}, the frame shows {got:?}");
        let strongest = (0..3).max_by_key(|&c| got[c]).unwrap();
        let wanted = (0..3).max_by_key(|&c| rgb[c]).unwrap();
        if rgb[0] == rgb[1] && rgb[0] > 100 {
            assert!(
                got[0] > 150 && got[1] > 150 && got[2] < 100,
                "yellow wanted, got {got:?}"
            );
        } else {
            assert_eq!(
                strongest, wanted,
                "the frame of the update shows {got:?}, wanted {rgb:?}"
            );
        }
    }
    println!("middle pixel frame by frame: {seen:?}");
    // Another size, or an unknown handle: refused, nothing written.
    let EngineState {
        textures, renderer, ..
    } = &mut eng;
    assert!(!textures.update_texture_rgba8(renderer, handle, 32, 32, &vec![0; 32 * 32 * 4], 0));
    assert!(!textures.update_texture_rgba8(renderer, 9999.0, SIZE, SIZE, &solid([0, 0, 0]), 0));
}
