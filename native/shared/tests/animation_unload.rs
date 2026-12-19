//! Loading a skinned model with its animation, drawing it posed, and letting
//! it all go (`free_animation`, `forget_animation`, the model unload) leaves
//! nothing behind: done over and over, the animation registry, the renderer's
//! per-animation history and, where the backend counts it, live GPU memory
//! come back to where the first round left them.
//!
//! Runs on a non-CPU GPU adapter and skips gracefully without one, like the
//! golden suite.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::gpu::memory::Kind;
use bloom_shared::renderer::Renderer;
use std::path::Path;

const FOX: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../examples/test-gltf-watch/assets/Fox.glb"
);

fn try_engine() -> Option<EngineState> {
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
    let renderer = Renderer::new_headless(device, queue, 128, 128);
    let mut eng = EngineState::new(renderer);
    // The engine's fixed clock: time-driven content (the sky, wind, dither noise, drift) then
    // depends on the frame count, not on how long a cold first run took.
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    Some(eng)
}

/// Live bytes of the kinds a model and its animation own.
fn live() -> [i64; 3] {
    [
        gpu::memory::live(Kind::Texture),
        gpu::memory::live(Kind::VertexBuffer),
        gpu::memory::live(Kind::IndexBuffer),
    ]
}

fn frame(eng: &mut EngineState, draw: impl FnOnce(&mut EngineState)) {
    eng.begin_frame();
    draw(eng);
    eng.end_frame();
}

/// One round: load, instance, draw posed for a few frames, let go, and let
/// the GPU finish with what was freed: the round ends with the GPU idle and its dropped objects
/// freed, so `live()` reads the same at the end of every round.
fn round(eng: &mut EngineState) {
    let data = std::fs::read(FOX).expect("Fox.glb");
    let path = Path::new(FOX);
    let model = {
        let EngineState {
            ref mut models,
            ref mut renderer,
            ..
        } = *eng;
        models.load_model_with_textures_from_source_path(&data, path, renderer)
    };
    assert!(model != 0.0, "the model loads");
    let clips = eng.models.load_model_animation_file(path);
    assert!(clips != 0.0, "its animation loads");
    let anim = eng.models.instantiate_animation(clips);
    assert!(anim != 0.0, "an instance is made");
    let bits = model.to_bits();
    for i in 0..3 {
        frame(eng, |eng| {
            eng.models.update_model_animation(anim, 0, i as f32 * 0.1);
            let matrices = eng
                .models
                .get_animation(anim)
                .unwrap()
                .joint_matrices
                .clone();
            eng.renderer.set_joint_matrices_scaled(
                anim.to_bits(),
                &matrices,
                1.0,
                [0.0, 0.0, -5.0],
                0.0,
                1.0,
            );
            let m = eng.models.get(model).unwrap();
            assert!(eng.renderer.cache_model_if_static_with_transforms(
                bits,
                &m.meshes,
                &m.mesh_transforms
            ));
            assert!(eng.renderer.is_model_skinned(bits));
            eng.renderer
                .draw_model_cached_skinned(bits, [0.0, 0.0, -5.0], 0.01, [1.0; 4]);
        });
    }
    // as bloom_free_animation and bloom_unload_model do
    for a in [anim, clips] {
        eng.renderer.forget_animation(a.to_bits());
        assert!(eng.models.free_animation(a), "a live animation is freed");
        assert!(!eng.models.free_animation(a), "a freed handle is not live");
    }
    eng.renderer.detach_model_virtual_geometry(bits);
    eng.renderer.evict_model_cache(bits);
    let textures = eng.models.exclusive_texture_indices(model);
    eng.models.unload_model(model);
    for t in textures {
        eng.renderer.release_model_texture(t);
    }
    for _ in 0..4 {
        frame(eng, |_| {});
    }
    // A dropped GPU object leaves the live count only once the submissions that may name it are
    // done (bgpu's Metal frees it then, in a poll or at a frame's end). The frames above submit
    // but do not wait: the model's texture (its 1024 x 1024 picture with mips, 5,652,480 bytes on
    // Metal) was most often still counted here, and whether the first and the last round agreed
    // came down to timing. Waiting for all submitted work frees all that was dropped before the
    // count is read.
    let _ = eng.renderer.device.poll(gpu::PollType::wait_indefinitely());
}

#[test]
fn a_skinned_model_and_its_animation_load_and_unload_without_leaving_anything() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skipped: no non-CPU GPU adapter");
        return;
    };
    let animations_before = eng.models.animations.iter().count();
    round(&mut eng);
    let after_first = live();
    for _ in 0..4 {
        round(&mut eng);
    }
    assert_eq!(
        eng.models.animations.iter().count(),
        animations_before,
        "every animation handle is freed"
    );
    assert_eq!(
        eng.renderer.animation_history_counts(),
        (0, 0),
        "no pose history or morphed vertex buffer is kept for a freed animation"
    );
    if gpu::memory::counted() {
        assert_eq!(
            live(),
            after_first,
            "live texture, vertex and index bytes come back to the first round's"
        );
    }
}
