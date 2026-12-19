use super::*;

#[test]
fn planckian_chromaticities() {
    // CIE 1931 2° blackbody xy, rounded to four places.
    for (t, x, y) in [
        (1000.0, 0.6528, 0.3445),
        (2000.0, 0.5267, 0.4133),
        (3000.0, 0.4369, 0.4041),
        (5000.0, 0.3451, 0.3516),
        (6500.0, 0.3135, 0.3236),
        (10000.0, 0.2806, 0.2883),
        (25000.0, 0.2525, 0.2522),
    ] {
        let [a, b] = planckian_xy(t);
        let tolerance = 0.0004;
        assert!(
            (a - x).abs() < tolerance && (b - y).abs() < tolerance,
            "{t}: {a} {b}"
        );
    }
}

#[test]
fn identity_and_limits() {
    for (t, s) in [
        (0.0, 1.0),
        (-1.0, 1.0),
        (2000.0, 0.0),
        (2000.0, -0.5),
        (6504.0, 1.0),
        (f32::NAN, 1.0),
        (3000.0, f32::NAN),
    ] {
        assert_eq!(adaptation(t, s), OFF);
    }
    assert_eq!(adaptation(1.0, 2.0), adaptation(1000.0, 1.0));
    assert_eq!(adaptation(50000.0, 1.0), adaptation(25000.0, 1.0));
}

#[test]
fn a_neutral_reflector_keeps_its_luminance() {
    for t in [1000.0, 2000.0, 3000.0, 5000.0, 10000.0, 25000.0] {
        let light = transform(RGB_FROM_XYZ, source_white(t));
        for s in [0.0, 0.5, 1.0] {
            let rows = adaptation(t as f32, s as f32);
            let rgb = transform(
                rows.map(|[r, g, b, _]| [r as f64, g as f64, b as f64]),
                light,
            );
            for i in 0..3 {
                assert!(
                    (rgb[i] - (light[i] * (1.0 - s) + s)).abs() < 1e-5,
                    "{t}: {rgb:?}"
                );
            }
            assert!((transform(XYZ_FROM_RGB, rgb)[1] - 1.0).abs() < 1e-5);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[path = "white_balance_gpu_tests.rs"]
mod gpu_tests;
