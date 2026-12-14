//! The lit fog (`renderer/volumetric_fog.rs`): its two compute passes and the
//! pass that blends it into the composed image.
//!
//! Self-checking, no reference image. A lit scene is drawn for several frames
//! with the fog off and with it on, so that from the second frame the scatter
//! pass reads the volume the frame before wrote. The fog must change the
//! picture, and it must brighten the dark background, where only its own
//! in-scattered light can.

#[allow(unused_imports)]
use super::*;

#[cfg(target_arch = "wasm32")]
use bloom_web_test_macro::test;

fn placed(sx: f32, sy: f32, sz: f32, x: f32, y: f32, z: f32) -> [[f32; 4]; 4] {
    let mut m = [[0.0f32; 4]; 4];
    m[0][0] = sx;
    m[1][1] = sy;
    m[2][2] = sz;
    m[3] = [x, y, z, 1.0];
    m
}

#[test]
fn the_lit_fog_scatters_light_into_the_composed_image() {
    if !bloom_shared::renderer::Renderer::lit_fog_supported() {
        eprintln!("skip: no lit fog on this platform");
        return;
    }
    let Some(mut eng) = try_engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    eng.renderer.set_shadows_enabled(true);
    let mut add = |color: [f32; 4], transform: [[f32; 4]; 4]| {
        let (vertices, indices) = cube_verts(0.5, color);
        let node = eng.scene.create_node();
        eng.scene.update_geometry(node, vertices, indices);
        eng.scene.set_transform(node, transform);
    };
    add(
        [0.5, 0.5, 0.5, 1.0],
        placed(30.0, 0.2, 30.0, 0.0, -0.1, 0.0),
    );
    add([0.8, 0.3, 0.2, 1.0], placed(1.5, 3.0, 1.5, 0.0, 1.5, 0.0));

    let shoot = |eng: &mut EngineState, fog: bool| {
        eng.renderer.set_volumetric_fog(fog, 0.08, 0.0, 0.0, 60.0);
        eng.renderer
            .set_volumetric_fog_light([0.02, 0.02, 0.03], 1.0, 1.0, 0.4);
        render(eng, 6, |eng| {
            let r = &mut eng.renderer;
            r.set_clear_color(0.0, 0.0, 0.0, 255.0);
            r.begin_mode_3d(7.0, 4.0, 9.0, 0.0, 1.5, 0.0, 0.0, 1.0, 0.0, 60.0, 0.0);
            r.set_ambient_light(255.0, 255.0, 255.0, 0.05);
            r.set_directional_light(-0.4, 1.0, 0.3, 255.0, 240.0, 220.0, 2.0);
            r.add_point_light(2.5, 2.0, 2.5, 10.0, 0.3, 0.6, 1.0, 8.0);
        })
        .2
    };
    let clear = shoot(&mut eng, false);
    let foggy = shoot(&mut eng, true);

    let brightness = |rgba: &[u8]| -> f64 {
        let sum: u64 = rgba
            .chunks_exact(4)
            .map(|p| u64::from(p[0]) + u64::from(p[1]) + u64::from(p[2]))
            .sum();
        sum as f64 / (rgba.len() / 4 * 3) as f64
    };
    // The top rows of the picture are background, black without the fog.
    let top = clear.len() / 8;
    let (sky_clear, sky_foggy) = (brightness(&clear[..top]), brightness(&foggy[..top]));
    let changed = clear
        .chunks_exact(4)
        .zip(foggy.chunks_exact(4))
        .filter(|(a, b)| a != b)
        .count();
    eprintln!(
        "lit fog: {changed} of {} pixels changed; background {sky_clear:.2} without, {sky_foggy:.2} with",
        clear.len() / 4
    );
    assert!(
        changed > clear.len() / 4 / 4,
        "the fog changed only {changed} pixels"
    );
    assert!(
        sky_foggy > sky_clear + 1.0,
        "the fog scatters no light in front of the background: {sky_clear:.2} without, {sky_foggy:.2} with"
    );
}
