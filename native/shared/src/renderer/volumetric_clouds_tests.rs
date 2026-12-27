//! `volumetric_clouds.rs`: the uniform's layout, the shaders, the march's turn and its noise.

use super::*;

#[test]
fn params_match_the_wgsl_layout() {
    // 3 mat4 + 14 vec4 + 8 vec4 of lights.
    assert_eq!(std::mem::size_of::<CloudParams>(), 3 * 64 + 22 * 16);
}

#[test]
fn the_turn_order_is_the_bayer_matrix_and_visits_every_pixel() {
    let table = [
        (0, 0),
        (2, 2),
        (2, 0),
        (0, 2),
        (1, 1),
        (3, 3),
        (3, 1),
        (1, 3),
        (1, 0),
        (3, 2),
        (3, 0),
        (1, 2),
        (0, 1),
        (2, 3),
        (2, 1),
        (0, 3),
    ];
    for (k, want) in table.iter().enumerate() {
        assert_eq!(bayer_offset(k as u32, 2), *want, "turn {k}");
    }
    for bits in [2, 3] {
        let side = 1u32 << bits;
        let mut seen = std::collections::HashSet::new();
        for k in 0..side * side {
            let (x, y) = bayer_offset(k, bits);
            assert!(x < side && y < side);
            seen.insert((x, y));
        }
        assert_eq!(
            seen.len() as u32,
            side * side,
            "{side}x{side} misses pixels"
        );
    }
}

#[test]
fn shaders_parse_and_validate() {
    for (name, body) in [("march", MARCH_WGSL), ("apply", APPLY_WGSL)] {
        let src = source(body);
        let module = gpu::naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&src)));
        gpu::naga::valid::Validator::new(
            gpu::naga::valid::ValidationFlags::all(),
            gpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{name}: {e:?}"));
    }
}

/// The volume tiles: opposite faces meet as neighbouring texels do inside it.
#[test]
fn the_noise_tiles_and_spans_its_range() {
    let n = 16usize;
    let v = noise_volume(n as u32);
    let at = |x: usize, y: usize, z: usize, c: usize| v[((z * n + y) * n + x) * 4 + c] as f32;
    for c in 0..4 {
        let (mut seam, mut inner, mut count) = (0.0, 0.0, 0.0);
        for z in 0..n {
            for y in 0..n {
                seam += (at(n - 1, y, z, c) - at(0, y, z, c)).abs();
                inner += (at(n / 2, y, z, c) - at(n / 2 + 1, y, z, c)).abs();
                count += 1.0;
            }
        }
        let (seam, inner) = (seam / count, inner / count);
        assert!(
            seam < inner * 1.6 + 2.0,
            "channel {c}: the seam steps {seam:.1} against {inner:.1} inside"
        );
        let (lo, hi) = (0..n * n * n).fold((255.0f32, 0.0f32), |(lo, hi), i| {
            let x = v[i * 4 + c] as f32;
            (lo.min(x), hi.max(x))
        });
        assert!(hi - lo > 100.0, "channel {c} spans only {lo}..{hi}");
    }
}

#[test]
fn rigid_inverse_undoes_a_look_at() {
    let view =
        crate::renderer::util::mat4_look_at([3.0, 2.0, -5.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]);
    let inv = rigid_inverse(&view);
    assert!((inv[3][0] - 3.0).abs() < 1e-4 && (inv[3][2] + 5.0).abs() < 1e-4);
}
