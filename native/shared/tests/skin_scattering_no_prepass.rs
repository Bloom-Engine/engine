//! Skin scattering where the opaque pass has no depth prepass: a surface drawn over skin after
//! it leaves the skin's light in the skin's target under it. The passes must not spread that
//! onto the surface. (The file's own process, because the prepass is chosen once a process.)

#[path = "skin_scattering.rs"]
#[allow(dead_code)]
mod base;

use base::{cache_scene, engine, render, SIZE};

#[test]
fn a_sheet_millimetres_over_skin_keeps_none_of_the_skin_s_spread_light() {
    std::env::set_var("BLOOM_DEPTH_PREPASS", "0");
    let Some(mut eng) = engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    assert!(eng
        .renderer
        .set_skin_material_profile("flat_test_skin", [0.5, 0.2, 0.1]));
    assert!(eng
        .renderer
        .set_skin_scattering([3.67, 1.37, 0.68], [0.8, 0.52, 0.42]));
    // A sheet 8 mm over the slab from x = -20 mm to 0. Under the 45 degree sun its shadow on
    // the slab runs from -12 to +8 mm: one edge of it lies under the sheet, the other in view.
    // Seen from 0.8 m (6 cm across), the sheet is 1 % nearer than the skin under it.
    cache_scene(
        &mut eng,
        0x5CA7_0003,
        Some(([-0.01, 0.0, 0.0085], [0.02, 0.8, 0.001])),
    );
    let (eye, fov) = (0.8, 4.2947);
    eng.renderer.set_skin_scattering_spread(false);
    let plain = render(&mut eng, 0x5CA7_0003, "sheet-unspread", eye, fov);
    eng.renderer.set_skin_scattering_spread(true);
    let spread = render(&mut eng, 0x5CA7_0003, "sheet-spread", eye, fov);
    let px = |mm: f32| ((mm + 30.0) / 60.0 * SIZE as f32) as u32;
    let differing = |x0: u32, x1: u32| -> usize {
        (SIZE / 4..3 * SIZE / 4)
            .flat_map(|y| (x0..x1).map(move |x| ((y * SIZE + x) * 3) as usize))
            .filter(|i| (0..3).any(|c| plain[i + c].to_bits() != spread[i + c].to_bits()))
            .count()
    };
    // the shadow's edge in view, at +8 mm, is spread
    assert!(differing(px(6.0), px(10.0)) > 100, "the passes did not run");
    // the sheet, well inside its outline, is as it was drawn: over the edge under it too
    assert_eq!(
        differing(px(-18.0), px(-2.0)),
        0,
        "the sheet took light spread from the skin under it"
    );
}
