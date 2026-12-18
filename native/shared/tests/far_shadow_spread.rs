//! The far sun-shadow layer is redrawn in parts over frames (`far_shadow.rs`,
//! `FAR_CASTERS_PER_FRAME`), into a staging map copied in when complete; receivers keep the old
//! map meanwhile. A wall 60 m off casts onto the ground beyond the camera cascades, among 1,000
//! small static boxes, so a redraw takes three parts.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::renderer::{Renderer, Vertex3D};

fn engine(size: u32) -> Option<EngineState> {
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
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, size, size));
    // The engine's fixed clock: time-driven content (the sky, wind, dither noise, drift) then
    // depends on the frame count, not on how long a cold first run took.
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    let r = &mut eng.renderer;
    r.set_taa_enabled(false);
    r.set_ssao_enabled(false);
    r.set_ssr_enabled(false);
    r.set_bloom_enabled(false);
    r.set_auto_exposure(false);
    Some(eng)
}

/// A box of half-extents `h` centred at `c`, as a scene node.
fn add_box(eng: &mut EngineState, c: [f32; 3], h: [f32; 3]) {
    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for axis in 0..3 {
        for sign in [-1.0f32, 1.0] {
            let mut n = [0.0f32; 3];
            n[axis] = sign;
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            let base = vertices.len() as u32;
            for (a, b) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let mut p = c;
                p[axis] += sign * h[axis];
                p[u] += a * h[u];
                p[v] += b * h[v];
                vertices.push(Vertex3D {
                    position: p,
                    normal: n,
                    color: [0.6, 0.6, 0.6, 1.0],
                    uv: [0.0; 2],
                    joints: [0.0; 4],
                    weights: [0.0; 4],
                    tangent: [0.0; 4],
                });
            }
            if sign > 0.0 {
                indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            } else {
                indices.extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
            }
        }
    }
    let node = eng.scene.create_node();
    eng.scene.update_geometry(node, vertices, indices);
}

/// One frame from `eye` toward the wall; the picture's mean brightness.
fn frame(eng: &mut EngineState, eye: [f32; 3]) -> f64 {
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.set_clear_color(120.0, 150.0, 200.0, 255.0);
    r.begin_mode_3d(
        eye[0], eye[1], eye[2], 0.0, 0.0, -60.0, 0.0, 1.0, 0.0, 60.0, 0.0,
    );
    r.set_ambient_light(255.0, 255.0, 255.0, 0.1);
    // A low sun from +x: the wall's shadow falls toward -x across the ground.
    r.set_directional_light(0.9, 0.3, 0.0, 255.0, 255.0, 255.0, 3.0);
    r.screenshot_requested = true;
    eng.end_frame();
    let (_, _, rgba) = eng
        .renderer
        .screenshot_data
        .take()
        .expect("a headless picture");
    let sum: f64 = rgba
        .chunks_exact(4)
        .map(|p| (f64::from(p[0]) + f64::from(p[1]) + f64::from(p[2])) / 3.0)
        .sum();
    sum / (rgba.len() / 4) as f64
}

#[test]
fn the_far_map_is_redrawn_in_parts_and_the_old_one_serves_meanwhile() {
    let Some(mut eng) = engine(256) else {
        eprintln!("skip: no GPU device");
        return;
    };
    eng.renderer.set_shadows_enabled(true);
    // The camera cascades end at 10 m: the wall's shadow 60 m off is the far map's alone.
    eng.renderer.set_shadow_distance(10.0);
    add_box(&mut eng, [0.0, -0.5, -60.0], [200.0, 0.5, 200.0]);
    add_box(&mut eng, [12.0, 10.0, -60.0], [1.0, 10.0, 25.0]);
    for i in 0..1000 {
        let (x, z) = ((i % 40) as f32 * 4.0 - 80.0, -20.0 - (i / 40) as f32 * 4.0);
        add_box(&mut eng, [x, 0.25, z], [0.25, 0.25, 0.25]);
    }
    let eye = [0.0, 3.0, 0.0];
    for _ in 0..4 {
        frame(&mut eng, eye);
    }
    let lit = frame(&mut eng, eye);
    // A following box of 260 m: drawn in parts.
    eng.renderer
        .set_far_shadow(f32::NAN, f32::NAN, 130.0, 130.0, -20.0, 60.0, 100_000);
    let mut frames = 0;
    while eng.renderer.far_shadow_stat(0) == 0.0 && frames < 20 {
        frame(&mut eng, eye);
        frames += 1;
    }
    let casters = eng.renderer.far_shadow_stat(1);
    let parts = (casters as usize).div_ceil(bloom_shared::far_shadow::FAR_CASTERS_PER_FRAME);
    let shadowed = frame(&mut eng, eye);
    eprintln!(
        "far map: {casters} casters drawn in {frames} frames ({parts} parts); picture {lit:.1} \
         without it, {shadowed:.1} with it"
    );
    assert!(casters > 1000.0, "the far map held only {casters} casters");
    assert_eq!(
        frames, parts,
        "the first far map took {frames} frames for {parts} parts"
    );
    assert!(
        shadowed < lit - 1.0,
        "the far map does not shadow the ground beyond the cascades: {shadowed:.1} against {lit:.1}"
    );
    // The camera moves past a quarter of the box: the box is drawn anew, in parts, and the
    // picture keeps the old map's shadow meanwhile (it does not flash lit).
    let moved = [70.0, 3.0, 0.0];
    let before = frame(&mut eng, moved);
    let mut worst: f64 = 0.0;
    for _ in 0..parts + 1 {
        worst = worst.max(frame(&mut eng, moved) - before);
    }
    eprintln!(
        "re-centred: redraws {}, the picture at most {worst:.2} brighter during the redraw",
        eng.renderer.far_shadow_stat(0)
    );
    assert_eq!(
        eng.renderer.far_shadow_stat(0),
        2.0,
        "the re-centred box was not drawn"
    );
    assert!(
        worst < 1.0,
        "the picture went {worst:.2} brighter while the far map was redrawn"
    );
}
