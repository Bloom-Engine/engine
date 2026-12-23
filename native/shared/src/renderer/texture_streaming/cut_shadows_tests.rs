//! What a level swap leaves behind: the cached shadows of alpha-cut casters, and the bind groups
//! of hidden scene nodes. On the GPU; skipped without BC textures.

use super::draws_tests::{model, renderer, square, texture_with, Texture, FLOOR, MODEL, WHITE};
use crate::engine::EngineState;
use crate::models::MaterialAlphaMode;
use crate::renderer::{Vertex3D, IDENTITY_MAT4};
use crate::shadows::NUM_CASCADES;

/// Longer than the shadows wait for further swaps, and than a lamp's face for its next rebuild.
const SETTLED: usize = 40;

#[derive(Clone, Copy, PartialEq)]
enum Light {
    Sun,
    Lamp,
}

fn engine() -> Option<EngineState> {
    let mut r = renderer()?;
    r.set_texture_streaming(256.0);
    // only the tests raise the textures
    r.set_texture_streaming_ceiling(256);
    r.set_shadows_enabled(true);
    Some(EngineState::new(r))
}

/// A texture whose full size is cut away whole and whose smaller levels are solid.
fn cut_texture(eng: &mut EngineState, test: &str) -> Texture {
    texture_with(&mut eng.renderer, test, 0)
}

/// A level square of `half` metres to each side. Its texture is stretched, so that a shadow map
/// samples the sharpest level there is.
fn corners(half: f32) -> Vec<Vertex3D> {
    let vertex = |u: f32, v: f32| Vertex3D {
        position: [(u * 2.0 - 1.0) * half, 0.0, (v * 2.0 - 1.0) * half],
        normal: [0.0, 1.0, 0.0],
        color: [1.0; 4],
        uv: [0.4 + u * 0.02, 0.4 + v * 0.02],
        ..Default::default()
    };
    [(0., 0.), (1., 0.), (1., 1.), (0., 1.)]
        .map(|(u, v)| vertex(u, v))
        .into()
}

const INDICES: [u32; 6] = [0, 2, 1, 0, 3, 2];

/// `corners` as a scene node at a place, cut by the texture `cut` at `cutoff` (0: solid).
fn card(
    eng: &mut EngineState,
    half: f32,
    [x, y, z]: [f32; 3],
    cut: Option<u32>,
    cutoff: f32,
) -> f64 {
    let node = eng.scene.create_node();
    eng.scene
        .update_geometry(node, corners(half), INDICES.into());
    let mut place = IDENTITY_MAT4;
    place[3] = [x, y, z, 1.0];
    eng.scene.set_transform(node, place);
    if let Some(slot) = cut {
        eng.scene.set_material_texture(node, slot);
        eng.scene.set_material_alpha_cutoff(node, cutoff);
    }
    node
}

/// Frames from under a card one metre above the floor, looking down: the floor alone, all of it
/// in the card's shadow. `draw` adds what is drawn anew every frame.
fn frames(eng: &mut EngineState, light: Light, count: usize, draw: impl Fn(&mut EngineState)) {
    for _ in 0..count {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.begin_mode_3d(0., 0.8, 0., 0., 0., 0., 0., 0., -1., 40., 0.);
        r.set_ambient_light(255., 255., 255., 0.02);
        let sun = if light == Light::Sun { 3.0 } else { 0.0 };
        r.set_directional_light(0., 1., 0., 255., 255., 255., sun);
        if light == Light::Lamp {
            r.add_point_light_with_shadow(0., 2., 0., 8., 1., 1., 1., 8.);
        }
        draw(eng);
        eng.end_frame();
    }
}

/// The mean of the floor's picture after a few more frames.
fn brightness(eng: &mut EngineState, light: Light, draw: impl Fn(&mut EngineState)) -> f32 {
    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let next = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let name = format!("bloom_cut_shadow_{}_{next}", std::process::id());
    let dir = std::env::temp_dir().join(name);
    frames(eng, light, 8, &draw);
    eng.renderer.screenshot_requested = true;
    eng.renderer.pending_quality_capture_dir = Some(dir.to_string_lossy().into_owned());
    frames(eng, light, 1, &draw);
    let picture = std::fs::read(dir.join("hdr-scene.pfm")).expect("the picture");
    let _ = std::fs::remove_dir_all(&dir);
    let pixels = picture.splitn(4, |byte| *byte == b'\n').nth(3).unwrap();
    let values = pixels
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    values.sum::<f32>() / (pixels.len() / 4) as f32
}

fn set_level(eng: &mut EngineState, t: &Texture, level: u32) {
    assert!(eng.renderer.set_texture_resident_level(t.slot, level));
}

fn redraws(eng: &EngineState) -> [u64; 2] {
    eng.renderer.shadow_cache_redraws()
}

fn nothing(_: &mut EngineState) {}

#[test]
fn a_still_nodes_sun_shadow_is_cut_by_the_raised_texture() {
    let Some(mut eng) = engine() else { return };
    let t = cut_texture(&mut eng, "sun_node");
    card(&mut eng, 10.0, [0.; 3], None, 0.0);
    card(&mut eng, 2.0, [0., 1., 0.], Some(t.slot), 0.5);
    frames(&mut eng, Light::Sun, SETTLED, nothing);
    let small = brightness(&mut eng, Light::Sun, nothing);
    set_level(&mut eng, &t, 0);
    let whole = brightness(&mut eng, Light::Sun, nothing);
    eng.renderer.shadow_map.invalidate();
    let fresh = brightness(&mut eng, Light::Sun, nothing);
    assert!(fresh > 3.0 * small, "the card's shadow: {small} {fresh}");
    assert!(
        (whole - fresh).abs() < 0.05 * fresh,
        "the shadow is as if drawn anew: {small} {whole} {fresh}"
    );
}

#[test]
fn a_still_models_sun_shadow_is_cut_by_the_raised_texture() {
    let Some(mut eng) = engine() else { return };
    let t = cut_texture(&mut eng, "sun_model");
    card(&mut eng, 10.0, [0.; 3], None, 0.0);
    let mut mesh = square(t.slot, false);
    mesh.alpha_mode = MaterialAlphaMode::Mask;
    mesh.alpha_cutoff = 0.5;
    mesh.vertices = corners(2.0).into();
    mesh.indices = INDICES.into();
    assert!(eng.renderer.cache_model_data(MODEL, &model(mesh)));
    let draw = |eng: &mut EngineState| {
        eng.renderer
            .draw_model_cached(MODEL, [0., 1., 0.], 1.0, WHITE);
    };
    frames(&mut eng, Light::Sun, SETTLED, draw);
    let small = brightness(&mut eng, Light::Sun, draw);
    set_level(&mut eng, &t, 0);
    let whole = brightness(&mut eng, Light::Sun, draw);
    eng.renderer.shadow_map.invalidate();
    let fresh = brightness(&mut eng, Light::Sun, draw);
    assert!(fresh > 3.0 * small, "the card's shadow: {small} {fresh}");
    assert!(
        (whole - fresh).abs() < 0.05 * fresh,
        "the shadow is as if drawn anew: {small} {whole} {fresh}"
    );
}

/// The card is behind the camera: its cube face is built again all the same.
#[test]
fn a_still_nodes_lamp_shadow_is_cut_by_the_raised_texture() {
    let Some(mut eng) = engine() else { return };
    if !eng.renderer.set_local_light_shadows(1, 512) {
        return;
    }
    let t = cut_texture(&mut eng, "lamp_node");
    card(&mut eng, 10.0, [0.; 3], None, 0.0);
    card(&mut eng, 2.0, [0., 1., 0.], Some(t.slot), 0.5);
    frames(&mut eng, Light::Lamp, 2 * SETTLED, nothing);
    let small = brightness(&mut eng, Light::Lamp, nothing);
    let before = redraws(&eng)[1];
    set_level(&mut eng, &t, 0);
    frames(&mut eng, Light::Lamp, 2 * SETTLED, nothing);
    let whole = brightness(&mut eng, Light::Lamp, nothing);
    let built = redraws(&eng)[1] - before;
    // (a card this wide reaches the face below the lamp and the four beside it)
    assert!((1..=5).contains(&built), "faces built again: {built}");
    if eng.renderer.local_light_shadows_on_scene_models() {
        assert!(whole > 3.0 * small, "the card's shadow: {small} {whole}");
    }
}

/// What a swap costs: the cascades its casters are in, once, however many swaps come together;
/// nothing for a texture that cuts no shadow, or for one that gives levels back.
#[test]
fn only_the_cascades_of_a_cut_caster_are_redrawn_and_not_every_frame() {
    let Some(mut eng) = engine() else { return };
    let cut = cut_texture(&mut eng, "cost_cut");
    let far = cut_texture(&mut eng, "cost_far");
    let solid = cut_texture(&mut eng, "cost_solid");
    card(&mut eng, 10.0, [0.; 3], None, 0.0);
    card(&mut eng, 2.0, [0., 1., 0.], Some(cut.slot), 0.5);
    card(&mut eng, 1.0, [30., 1., 0.], Some(far.slot), 0.5);
    card(&mut eng, 2.0, [0., 1.2, 0.], Some(solid.slot), 0.0);
    frames(&mut eng, Light::Sun, SETTLED, nothing);
    let mut last = redraws(&eng)[0];
    let mut cost = |eng: &mut EngineState, count: usize| {
        frames(eng, Light::Sun, count, nothing);
        let now = redraws(eng)[0];
        now - std::mem::replace(&mut last, now)
    };
    assert_eq!(cost(&mut eng, SETTLED), 0, "a still scene");

    set_level(&mut eng, &solid, 0);
    assert_eq!(cost(&mut eng, SETTLED), 0, "a solid caster's texture");

    set_level(&mut eng, &cut, 0);
    let near = cost(&mut eng, 1);
    assert!((1..=NUM_CASCADES as u64).contains(&near), "at once: {near}");
    assert_eq!(cost(&mut eng, SETTLED), 0, "and once");

    set_level(&mut eng, &cut, FLOOR);
    assert_eq!(cost(&mut eng, SETTLED), 0, "a level given back");

    set_level(&mut eng, &far, 0);
    let away = cost(&mut eng, SETTLED);
    assert!(
        (1..NUM_CASCADES as u64).contains(&away),
        "not the cascades without the caster: {away}"
    );

    // a raise every other frame, for a second
    let mut burst = 0;
    for _ in 0..30 {
        set_level(&mut eng, &cut, 0);
        burst += cost(&mut eng, 1);
        set_level(&mut eng, &cut, FLOOR);
        burst += cost(&mut eng, 1);
    }
    burst += cost(&mut eng, SETTLED);
    assert!(
        (near..=3 * near).contains(&burst),
        "30 raises in 60 frames: {burst} redraws, {near} for one"
    );
    eprintln!("cascade redraws: one swap {near}, a far caster's {away}, 30 in 60 frames {burst}");
}

/// The bind groups a node holds that show its textures.
fn held(eng: &EngineState, node: f64) -> [bool; 2] {
    let node = eng.scene.nodes.get(node).unwrap();
    [
        node.gpu_material_bg.is_some(),
        node.gpu_shadow_cutout_bg.is_some(),
    ]
}

#[test]
fn a_hidden_node_lets_go_of_the_texture_that_was_replaced() {
    let Some(mut eng) = engine() else { return };
    let t = cut_texture(&mut eng, "hidden");
    let other = cut_texture(&mut eng, "hidden_other");
    card(&mut eng, 10.0, [0.; 3], None, 0.0);
    let node = card(&mut eng, 2.0, [0., 1., 0.], Some(t.slot), 0.5);
    let kept = card(&mut eng, 2.0, [0., 1.1, 0.], Some(other.slot), 0.5);
    frames(&mut eng, Light::Sun, 4, nothing);
    eng.scene.set_visible(node, false);
    eng.scene.set_visible(kept, false);
    frames(&mut eng, Light::Sun, SETTLED, nothing);
    assert_eq!(held(&eng, node), [true; 2]);
    set_level(&mut eng, &t, 0);
    frames(&mut eng, Light::Sun, 8, nothing);
    // (each bind group keeps the texture it was made with in memory)
    assert_eq!(held(&eng, node), [false; 2]);
    assert_eq!(held(&eng, kept), [true; 2], "nothing of its was replaced");

    // shown again: solid no longer, and cast so
    eng.scene.set_visible(node, true);
    let shown = brightness(&mut eng, Light::Sun, nothing);
    assert_eq!(held(&eng, node), [true; 2]);
    eng.scene.set_visible(node, false);
    let without = brightness(&mut eng, Light::Sun, nothing);
    assert!(
        (shown - without).abs() < 0.05 * without,
        "it shows the full size, which is cut away: {shown} {without}"
    );
}
