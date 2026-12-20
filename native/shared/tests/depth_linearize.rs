//! `mat4_perspective` (renderer/util.rs) maps view depth to the 0..1 clip depth the GPU APIs use,
//! depth 0 at `near`. It used to be the OpenGL -1..1 matrix drawn into a 0..1 depth buffer, which
//! clipped at about twice `near`. Every pass turns depth back into distance from the projection's
//! own `proj[2][2]` and `proj[3][2]`, without a remap to -1..1; these tests hold both ends.

use bloom_shared::renderer::{mat4_invert, mat4_mul_vec4, mat4_perspective, mat4_transpose};

const MATERIAL_ABI: &str = include_str!("../shaders/material_abi.wgsl");

/// The clip position of a point `distance` metres straight ahead of the camera.
fn clip_at(p: &[[f32; 4]; 4], distance: f32) -> [f32; 4] {
    mat4_mul_vec4(p, &[0.0, 0.0, -distance, 1.0])
}

/// The rasteriser keeps a point when 0 <= z <= w.
fn kept(p: &[[f32; 4]; 4], distance: f32) -> bool {
    let c = clip_at(p, distance);
    c[3] > 0.0 && c[2] >= 0.0 && c[2] <= c[3]
}

#[test]
fn the_near_clip_is_where_the_game_set_it() {
    for far in [100.0f32, 1000.0, 20_000.0] {
        let p = mat4_perspective(1.0, 16.0 / 9.0, 0.3, far);
        assert!(kept(&p, 0.35), "far {far}: 0.35 m clipped with near 0.3");
        assert!(!kept(&p, 0.25), "far {far}: 0.25 m kept with near 0.3");
        // The near plane at depth 0, the far plane at depth 1.
        let n = clip_at(&p, 0.3);
        let f = clip_at(&p, far);
        assert!((n[2] / n[3]).abs() < 1e-6, "near depth {}", n[2] / n[3]);
        assert!(
            (f[2] / f[3] - 1.0).abs() < 1e-6,
            "far depth {}",
            f[2] / f[3]
        );
        // The forearm of the report: 0.52 m from the camera, near 0.3, was cut.
        assert!(kept(&p, 0.52));
    }
}

/// The two forms the passes use: eye-space z (negative ahead) and view distance.
fn eye_z(p: &[[f32; 4]; 4], d: f32) -> f32 {
    -p[3][2] / (d + p[2][2])
}
fn distance(p: &[[f32; 4]; 4], d: f32) -> f32 {
    p[3][2] / (d + p[2][2])
}

#[test]
fn every_linearization_gives_back_the_distance() {
    // Each pass's formula, as the WGSL spells it: (file, text). Each is eye_z or distance above.
    let sources: [(&str, &str, &str); 7] = [
        (
            "material_abi linearize_depth",
            MATERIAL_ABI,
            "return -b / (z_ndc + a);",
        ),
        (
            "Hi-Z / AO linear_depth",
            include_str!("../src/renderer/shaders/ao.rs"),
            "u.params.w / (d + u.params.z)",
        ),
        (
            "depth of field",
            include_str!("../src/renderer/shaders/dof.rs"),
            "u.proj.y / (d + u.proj.x)",
        ),
        (
            "bokeh",
            include_str!("../src/renderer/shaders/bokeh.wgsl"),
            "u.projection.y / (d + u.projection.x)",
        ),
        (
            "volumetric fog",
            include_str!("../src/renderer/volumetric_fog.rs"),
            "p.lin.y / (depth + p.lin.x)",
        ),
        (
            "volumetric clouds",
            include_str!("../src/renderer/volumetric_clouds.rs"),
            "p.lin.y / (depth + p.lin.x)",
        ),
        (
            "AO upsample",
            include_str!("../src/renderer/shaders/post.rs"),
            "abs(u.depth.y / (d + u.depth.x))",
        ),
    ];
    for (name, wgsl, formula) in sources {
        assert!(
            wgsl.contains(formula),
            "{name}: formula changed, check this test"
        );
    }
    for (near, far) in [
        (0.01f32, 1000.0f32),
        (0.1, 500.0),
        (0.3, 2000.0),
        (0.5, 100.0),
    ] {
        let p = mat4_perspective(1.0, 16.0 / 9.0, near, far);
        // (`mat4_invert` gives the inverse transposed for `mat4_mul_vec4`: see `mat4_transpose`.)
        let inv = mat4_transpose(mat4_invert(p));
        for dist in [near * 1.01, near * 2.0, 1.0, 10.0, 0.5 * far] {
            let c = clip_at(&p, dist);
            let d = c[2] / c[3];
            assert!((0.0..=1.0).contains(&d), "depth {d} at {dist} m");
            // f32 depth near 1 holds far distances to about a percent at near 0.01.
            let tol = if dist > 100.0 { 1e-2 } else { 1e-3 };
            for (got, what) in [(-eye_z(&p, d), "eye z"), (distance(&p, d), "distance")] {
                assert!(
                    ((got - dist) / dist).abs() < tol,
                    "near {near}, far {far}: {dist} m gave depth {d}, {what} {got}"
                );
            }
            // The inverse matrix, as SSR, TAA and the reconstructions use it.
            let v = mat4_mul_vec4(&inv, &[0.0, 0.0, d, 1.0]);
            let back = -v[2] / v[3];
            assert!(
                ((back - dist) / dist).abs() < tol,
                "inverse: {dist} m gave {back}"
            );
        }
    }
}

#[test]
fn the_path_tracer_depth_approximation_fits_the_projection() {
    // pt.rs `lin_depth`, pt_atrous.rs and pt_temporal_diagnostics.wgsl: n / (1 - d) at near 0.01.
    for (name, src) in [
        ("pt", include_str!("../src/renderer/shaders/pt.rs")),
        (
            "pt_atrous",
            include_str!("../src/renderer/shaders/pt_atrous.rs"),
        ),
        (
            "pt_temporal_diagnostics",
            include_str!("../src/renderer/pt_temporal_diagnostics.wgsl"),
        ),
    ] {
        assert!(
            src.contains("return 0.01 / max(1.0 - d"),
            "{name}: approximation changed"
        );
    }
    let p = mat4_perspective(1.0, 16.0 / 9.0, 0.01, 1000.0);
    for dist in [0.5f32, 5.0, 50.0] {
        let c = clip_at(&p, dist);
        let d = c[2] / c[3];
        let approx = 0.01 / (1.0 - d).max(1e-6);
        assert!(
            ((approx - dist) / dist).abs() < 0.1,
            "{dist} m: approximation {approx}"
        );
    }
}

#[test]
fn a_pick_ray_starts_at_the_near_plane() {
    let view =
        bloom_shared::renderer::mat4_look_at([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]);
    let p = mat4_perspective(1.0, 1.0, 0.3, 100.0);
    let inv = mat4_transpose(mat4_invert(bloom_shared::renderer::mat4_multiply(p, view)));
    let (origin, dir) =
        bloom_shared::picking::screen_to_ray(50.0, 50.0, 100.0, 100.0, &inv, &[0.0, 0.0, 0.0]);
    assert!((origin[2] + 0.3).abs() < 1e-3, "origin {origin:?}");
    assert!((dir[2] + 1.0).abs() < 1e-4, "direction {dir:?}");
}
