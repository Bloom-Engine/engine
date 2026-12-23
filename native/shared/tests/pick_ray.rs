//! Picking: `Renderer::inverse_vp_matrix()` is in the layout `screen_to_ray` expects, and
//! `raycast_scene` finds a translated node.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::picking::{raycast_scene, screen_to_ray};
use bloom_shared::renderer::{Renderer, Vertex3D};

fn try_renderer() -> Option<Renderer> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        ..bloom_shared::gpu_env::descriptor()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()?;
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .ok()?;
    Some(Renderer::new_headless(device, queue, 200, 100))
}

fn quad_at(z: f32) -> (Vec<Vertex3D>, Vec<u32>) {
    let v = |x: f32, y: f32| Vertex3D {
        position: [x, y, z],
        normal: [0.0, 0.0, 1.0],
        ..Default::default()
    };
    (
        vec![v(-0.5, -0.5), v(0.5, -0.5), v(0.5, 0.5), v(-0.5, 0.5)],
        vec![0, 1, 2, 0, 2, 3],
    )
}

#[test]
fn the_centre_pick_ray_starts_at_the_near_plane_and_looks_down_the_view_axis() {
    let Some(mut r) = try_renderer() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    // Camera at z 5 looking down -z; no TAA jitter, which would shift the ray by a sub-pixel.
    r.set_taa_enabled(false);
    r.begin_mode_3d(0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 60.0, 0.0);
    let inv = r.inverse_vp_matrix();
    let (o, d) = screen_to_ray(100.0, 50.0, 200.0, 100.0, &inv, &r.camera_pos());
    assert!(o[0].abs() < 1e-3 && o[1].abs() < 1e-3, "origin {o:?}");
    let near = 5.0 - o[2];
    assert!(
        near > 0.0 && near < 1.0,
        "origin {o:?} is not at a near plane"
    );
    assert!(
        d[0].abs() < 1e-4 && d[1].abs() < 1e-4 && (d[2] + 1.0).abs() < 1e-4,
        "dir {d:?}"
    );
}

#[test]
fn an_off_centre_pick_hits_the_object_there() {
    let Some(mut r) = try_renderer() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    r.set_taa_enabled(false);
    let mut eng = EngineState::new(r);
    eng.renderer
        .begin_mode_3d(0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 60.0, 0.0);
    // A unit quad at z 0, moved to x 1, y 0.5: it covers x 0.5..1.5, y 0..1.
    let node = eng.scene.create_node();
    let (verts, idx) = quad_at(0.0);
    eng.scene.update_geometry(node, verts, idx);
    let mut m = [[0.0f32; 4]; 4];
    for i in 0..4 {
        m[i][i] = 1.0;
    }
    m[3] = [1.0, 0.5, 0.0, 1.0];
    eng.scene.set_transform(node, m);

    // Project the quad's centre (1, 0.5, 0) to a pixel with the same matrices, then pick it.
    let vp = bloom_shared::renderer::mat4_multiply(
        bloom_shared::renderer::mat4_perspective(60f32.to_radians(), 2.0, 0.1, 1000.0),
        bloom_shared::renderer::mat4_look_at([0.0, 0.0, 5.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
    );
    let c = bloom_shared::renderer::mat4_mul_vec4(&vp, &[1.0, 0.5, 0.0, 1.0]);
    let (nx, ny) = (c[0] / c[3], c[1] / c[3]);
    let (px, py) = ((nx + 1.0) * 0.5 * 200.0, (1.0 - ny) * 0.5 * 100.0);

    let inv = eng.renderer.inverse_vp_matrix();
    let cam = eng.renderer.camera_pos();
    let (o, d) = screen_to_ray(px, py, 200.0, 100.0, &inv, &cam);
    let hit = raycast_scene(&eng.scene, &o, &d);
    assert!(hit.hit, "ray {o:?} {d:?} missed the quad");
    assert!((hit.point[0] - 1.0).abs() < 0.02 && (hit.point[1] - 0.5).abs() < 0.02);
    assert!(hit.point[2].abs() < 0.02, "{:?}", hit.point);

    // A pixel left of the quad's edge misses it.
    let (o, d) = screen_to_ray(px - 80.0, py, 200.0, 100.0, &inv, &cam);
    assert!(!raycast_scene(&eng.scene, &o, &d).hit);
}
