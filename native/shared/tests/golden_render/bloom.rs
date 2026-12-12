//! The bloom chain (`renderer/postfx_chain.rs`): four downsample passes and
//! three upsample passes, added to the picture in the composite pass.
//!
//! Self-checking, no reference image. A small cube lit far above the bloom
//! threshold stands before a black background. With bloom the light of the
//! cube spreads over the background beside it; without it the background stays
//! black. Few of the other golden frames hold a pixel above the threshold, so
//! they do not show whether the chain draws.

#[allow(unused_imports)]
use super::*;

#[cfg(target_arch = "wasm32")]
use bloom_web_test_macro::test;

#[test]
fn bloom_spreads_a_bright_surface_over_the_dark_beside_it() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let (vertices, indices) = cube_verts(0.5, [1.0, 1.0, 1.0, 1.0]);
    let node = eng.scene.create_node();
    eng.scene.update_geometry(node, vertices, indices);

    let shoot = |eng: &mut EngineState, intensity: f32| {
        eng.renderer.set_bloom_intensity(intensity);
        render(eng, 4, |eng| {
            let r = &mut eng.renderer;
            r.set_clear_color(0.0, 0.0, 0.0, 255.0);
            r.begin_mode_3d(0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
            r.set_ambient_light(255.0, 255.0, 255.0, 0.0);
            r.set_directional_light(0.0, 0.0, 1.0, 255.0, 255.0, 255.0, 40.0);
        })
    };
    let (width, height, plain) = shoot(&mut eng, 0.0);
    let (_, _, bloomed) = shoot(&mut eng, 1.0);

    // The cube covers the middle; a column a quarter in from the left is background.
    let at = |rgba: &[u8], x: u32, y: u32| -> u32 {
        let i = ((y * width + x) * 4) as usize;
        u32::from(rgba[i]) + u32::from(rgba[i + 1]) + u32::from(rgba[i + 2])
    };
    let (middle, beside) = ((width / 2, height / 2), (width / 2 - width / 5, height / 2));
    let cube = at(&plain, middle.0, middle.1);
    let (dark, lit) = (
        at(&plain, beside.0, beside.1),
        at(&bloomed, beside.0, beside.1),
    );
    let changed = plain
        .chunks_exact(4)
        .zip(bloomed.chunks_exact(4))
        .filter(|(a, b)| a != b)
        .count();
    eprintln!(
        "bloom: {changed} of {} pixels changed; the cube {cube}, beside it {dark} without and {lit} with",
        plain.len() / 4
    );
    assert!(cube > 600, "the cube is not bright: {cube}");
    assert_eq!(
        dark, 0,
        "the background beside the cube is not black without bloom"
    );
    assert!(lit >= 6, "bloom spreads no light beside the cube: {lit}");
}
