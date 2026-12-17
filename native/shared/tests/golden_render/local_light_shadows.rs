//! Shadows from local lights on the engine's own scene shader
//! (`renderer/local_light_shadows.rs`, EN-069).
//!
//! Self-checking, no reference image. A lamp stands on one side of a wall. A
//! red cube stands behind the wall, a green cube beside it in the lamp's
//! light. With the lamp's shadow switched on the red cube must lose the
//! lamp's light and the green cube must keep it; and a lamp that did not ask
//! for a shadow must draw exactly as it does with the feature off.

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

/// Mean brightness (0 to 255) of the pixels `mask` selects, and how many.
fn mean_where(rgba: &[u8], mask: &[bool]) -> (f64, usize) {
    let (mut sum, mut count) = (0.0f64, 0usize);
    for (pixel, selected) in rgba.chunks_exact(4).zip(mask) {
        if *selected {
            sum += (f64::from(pixel[0]) + f64::from(pixel[1]) + f64::from(pixel[2])) / 3.0;
            count += 1;
        }
    }
    (sum / count.max(1) as f64, count)
}

#[test]
fn a_wall_shadows_a_scene_node_from_a_local_light() {
    // The feature needs the high capability tier, which the plain golden
    // device (no optional features requested) is not; the path-tracing
    // goldens' device is. The tier is decided once per process by the first
    // renderer, so in a full run of this suite this test only does its work
    // when a high-tier renderer came first; run alone, it always does.
    // An error is a failure, not a skip: with BGPU_BACKEND set it says that backend cannot run this.
    let Some((mut eng, _)) = try_engine_rt().expect("a high-tier GPU device") else {
        eprintln!("skip: no high-tier GPU device");
        return;
    };
    // The local-light maps are drawn from the sun's caster lists.
    eng.renderer.set_shadows_enabled(true);
    if !eng.renderer.set_local_light_shadows(4, 512) {
        eprintln!("skip: this device does not carry local-light shadows");
        return;
    }
    if !eng.renderer.local_light_shadows_on_scene_models() {
        eprintln!("skip: the scene shader does not sample local-light shadows here");
        return;
    }

    let mut add = |color: [f32; 4], transform: [[f32; 4]; 4]| {
        let (vertices, indices) = cube_verts(0.5, color);
        let node = eng.scene.create_node();
        eng.scene.update_geometry(node, vertices, indices);
        eng.scene.set_transform(node, transform);
    };
    // Floor, a wall in the plane x = 0, the red cube behind it (seen from the
    // lamp at x = -3), the green cube past the wall's end, in the light.
    add(
        [0.5, 0.5, 0.5, 1.0],
        placed(14.0, 0.2, 14.0, 0.0, -0.1, 0.0),
    );
    add([0.5, 0.5, 0.5, 1.0], placed(0.2, 5.0, 3.0, 0.0, 2.5, 0.0));
    add([1.0, 0.1, 0.1, 1.0], placed(1.0, 1.0, 1.0, 2.5, 0.5, 0.0));
    add([0.1, 1.0, 0.1, 1.0], placed(1.0, 1.0, 1.0, -2.0, 0.5, 3.0));

    #[derive(Clone, Copy, PartialEq)]
    enum Lamp {
        None,
        Plain,
        Shadowed,
    }
    let shoot = |eng: &mut EngineState, lamp: Lamp| {
        // 3 frames to draw the six faces, 12 to fade the shadow in.
        render(eng, 24, |eng| {
            let r = &mut eng.renderer;
            r.set_clear_color(0.0, 0.0, 40.0, 255.0);
            r.begin_mode_3d(5.0, 6.0, 0.01, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 60.0, 0.0);
            r.set_ambient_light(255.0, 255.0, 255.0, 0.02);
            r.set_directional_light(0.0, 1.0, 0.0, 255.0, 255.0, 255.0, 0.0);
            match lamp {
                Lamp::None => {}
                Lamp::Plain => r.add_point_light(-3.0, 3.0, 0.0, 12.0, 1.0, 1.0, 1.0, 12.0),
                Lamp::Shadowed => {
                    r.add_point_light_with_shadow(-3.0, 3.0, 0.0, 12.0, 1.0, 1.0, 1.0, 12.0);
                }
            }
        })
        .2
    };

    let dark = shoot(&mut eng, Lamp::None);
    let plain = shoot(&mut eng, Lamp::Plain);
    let shadowed = shoot(&mut eng, Lamp::Shadowed);
    // Off again: a lamp that asks for a shadow is an ordinary lamp.
    assert!(!eng.renderer.set_local_light_shadows(0, 512));
    let switched_off = shoot(&mut eng, Lamp::Shadowed);

    // The cubes, found by their colour where the unshadowed lamp lights them.
    let red: Vec<bool> = plain
        .chunks_exact(4)
        .map(|p| p[0] > p[1].max(p[2]).saturating_add(40))
        .collect();
    let green: Vec<bool> = plain
        .chunks_exact(4)
        .map(|p| p[1] > p[0].max(p[2]).saturating_add(40))
        .collect();
    let (red_plain, red_pixels) = mean_where(&plain, &red);
    let (green_plain, green_pixels) = mean_where(&plain, &green);
    assert!(
        red_pixels > 200 && green_pixels > 200,
        "the cubes are not in the picture: {red_pixels} red, {green_pixels} green pixels"
    );
    let (red_dark, _) = mean_where(&dark, &red);
    let (red_shadowed, _) = mean_where(&shadowed, &red);
    let (green_shadowed, _) = mean_where(&shadowed, &green);
    eprintln!(
        "local light shadow on scene nodes: red cube {red_plain:.1} lit, {red_shadowed:.1} \
         shadowed, {red_dark:.1} without the lamp; green cube {green_plain:.1} lit, \
         {green_shadowed:.1} with the shadow on"
    );
    // Without the fix the red cube is lit straight through the wall.
    assert!(
        red_plain > red_dark + 10.0,
        "the lamp does not reach the red cube at all: {red_plain:.1} against {red_dark:.1}"
    );
    // Behind the wall it gets what it gets without the lamp.
    assert!(
        (red_shadowed - red_dark).abs() < 2.0,
        "the wall does not shadow the red cube: {red_shadowed:.1} shadowed, {red_dark:.1} \
         without the lamp, {red_plain:.1} lit"
    );
    // In the light nothing is lost.
    assert!(
        (green_shadowed - green_plain).abs() < 2.0,
        "the cube in the light changed: {green_plain:.1} to {green_shadowed:.1}"
    );
    // A shadow only ever removes light. (The margin is for the sharpening
    // pass, which lifts a pixel a little when its neighbour gets darker.)
    let brighter = plain
        .chunks_exact(4)
        .zip(shadowed.chunks_exact(4))
        .filter(|(a, b)| (0..3).any(|c| b[c] > a[c].saturating_add(12)))
        .count();
    assert_eq!(
        brighter, 0,
        "{brighter} pixels got brighter with the shadow on"
    );
    // Switched off, the shadow-asking lamp is the plain lamp (to within what
    // the temporal passes leave between two runs of the same frame).
    let largest = plain
        .iter()
        .zip(&switched_off)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert!(
        largest <= 2,
        "a shadow-asking lamp with the feature switched off differs from a plain lamp by up \
         to {largest} of 255"
    );
}

/// A square panel in the plane x = 0 whose vertices follow the last of `joints` joints only.
fn cache_panel(eng: &mut EngineState, handle: u64, joints: usize) {
    let vertex = |y: f32, z: f32| Vertex3D {
        position: [0.0, y * 1.5, z * 1.5],
        normal: [-1.0, 0.0, 0.0],
        color: [0.5, 0.5, 0.5, 1.0],
        uv: [0.0; 2],
        joints: [(joints - 1) as f32, 0.0, 0.0, 0.0],
        weights: [1.0, 0.0, 0.0, 0.0],
        tangent: [0.0, 1.0, 0.0, 1.0],
    };
    assert!(eng.renderer.cache_model_if_static(
        handle,
        &[MeshData {
            material_name: None,
            vertices: vec![
                vertex(-1.0, -1.0),
                vertex(1.0, -1.0),
                vertex(1.0, 1.0),
                vertex(-1.0, 1.0),
            ]
            .into(),
            secondary_tex_coords: None,
            fabric: None,
            indices: vec![0, 1, 2, 0, 2, 3],
            texture_idx: None,
            normal_texture_idx: None,
            metallic_roughness_texture_idx: None,
            specular_glossiness_factor: None,
            emissive_texture_idx: None,
            occlusion_texture_idx: None,
            metallic_factor: 0.0,
            roughness_factor: 1.0,
            emissive_factor: [0.0; 3],
            alpha_mode: MaterialAlphaMode::Opaque,
            alpha_cutoff: 0.0,
            alpha_coverage_mips: false,
            double_sided: true,
            transmission: Default::default(),
            layered_pbr: Default::default(),
            texture_params: Default::default(),
            morph: None,
        }]
    ));
    assert!(eng.renderer.is_model_skinned(handle));
}

/// A skinned caster shadows from a lamp on whichever page of the joint
/// palette its pose lies (`renderer/joint_pages.rs`). The lamp's pass used to
/// bind the first page for all of them, so a figure past the first 1024
/// joints of a frame cast no shadow.
#[test]
fn a_skinned_caster_past_the_first_joint_page_shadows_from_a_local_light() {
    const PANEL: u64 = 0x701A_0011;
    const FILLER: u64 = 0x701A_0012;
    const JOINTS: usize = 23;
    const PAGE: usize = 1024;
    let Some((mut eng, _)) = try_engine_rt().expect("a high-tier GPU device") else {
        eprintln!("skip: no high-tier GPU device");
        return;
    };
    eng.renderer.set_shadows_enabled(true);
    if !eng.renderer.set_local_light_shadows(4, 512)
        || !eng.renderer.local_light_shadows_on_scene_models()
    {
        eprintln!("skip: this device does not carry local-light shadows on scene models");
        return;
    }
    let mut add = |color: [f32; 4], transform: [[f32; 4]; 4]| {
        let (vertices, indices) = cube_verts(0.5, color);
        let node = eng.scene.create_node();
        eng.scene.update_geometry(node, vertices, indices);
        eng.scene.set_transform(node, transform);
    };
    add(
        [0.5, 0.5, 0.5, 1.0],
        placed(14.0, 0.2, 14.0, 0.0, -0.1, 0.0),
    );
    add([1.0, 0.1, 0.1, 1.0], placed(1.0, 1.0, 1.0, 2.5, 0.5, 0.0));
    cache_panel(&mut eng, PANEL, JOINTS);
    cache_panel(&mut eng, FILLER, PAGE);

    // `pages` whole pages of joints are posed before the panel, if there is one.
    let shoot = |eng: &mut EngineState, panel: Option<usize>| {
        render(eng, 24, |eng| {
            let r = &mut eng.renderer;
            r.set_clear_color(0.0, 0.0, 40.0, 255.0);
            r.begin_mode_3d(5.0, 6.0, 0.01, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 60.0, 0.0);
            r.set_ambient_light(255.0, 255.0, 255.0, 0.02);
            r.set_directional_light(0.0, 1.0, 0.0, 255.0, 255.0, 255.0, 0.0);
            r.add_point_light_with_shadow(-3.0, 3.0, 0.0, 12.0, 1.0, 1.0, 1.0, 12.0);
            let Some(pages) = panel else { return };
            // Every joint a wrong page or offset could reach is far away.
            let away = placed(1.0, 1.0, 1.0, 500.0, 500.0, 0.0);
            for page in 0..pages {
                let key = 0x10_0100 + page as u64;
                r.set_joint_matrices_scaled(key, &[away; PAGE], 1.0, [0.0; 3], 0.0, 1.0);
                r.draw_model_cached_skinned(FILLER, [0.0; 3], 1.0, [1.0; 4]);
            }
            let mut palette = [away; JOINTS];
            palette[JOINTS - 1] = placed(1.0, 1.0, 1.0, 0.0, 1.5, 0.0);
            r.set_joint_matrices_scaled(0x10_0001, &palette, 1.0, [0.0; 3], 0.0, 1.0);
            r.draw_model_cached_skinned(PANEL, [0.0; 3], 1.0, [1.0; 4]);
        })
        .2
    };

    let lit = shoot(&mut eng, None);
    let red: Vec<bool> = lit
        .chunks_exact(4)
        .map(|p| p[0] > p[1].max(p[2]).saturating_add(40))
        .collect();
    let (lit, pixels) = mean_where(&lit, &red);
    assert!(pixels > 200, "no red cube in the picture: {pixels} pixels");
    let first = mean_where(&shoot(&mut eng, Some(0)), &red).0;
    assert_eq!(eng.renderer.joint_page_count(), 1);
    assert!(
        first < lit - 10.0,
        "a skinned panel on the first page does not shadow the cube: {first:.1}, {lit:.1} lit"
    );
    for pages in [1, 2] {
        let later = mean_where(&shoot(&mut eng, Some(pages)), &red).0;
        assert_eq!(eng.renderer.joint_page_count(), pages + 1);
        eprintln!("red cube {lit:.1} lit, {first:.1} behind a panel on page 0, {later:.1} on page {pages}");
        assert!(
            (later - first).abs() < 2.0,
            "a skinned panel on joint page {pages} shadows the cube to {later:.1}, on page 0 to \
             {first:.1}; {lit:.1} lit"
        );
    }
}

/// Two shadowed lamps share the turns to redraw a cube face. Near lamp A a
/// box comes and goes (gone each time its face may be rebuilt, so A's face
/// asks for a redraw on every turn); near lamp B a
/// box is taken away once. When the turns went in slot order, A's face took
/// every one and B kept the shadow of the box that was gone, for ever. B must
/// come out as a cube drawn afresh from the final scene draws it.
#[test]
fn a_face_waiting_for_its_redraw_gets_its_turn() {
    let Some((mut eng, _)) = try_engine_rt().expect("a high-tier GPU device") else {
        eprintln!("skip: no high-tier GPU device");
        return;
    };
    eng.renderer.set_shadows_enabled(true);
    if !eng.renderer.set_local_light_shadows(2, 256) {
        eprintln!("skip: this device does not carry local-light shadows");
        return;
    }
    if !eng.renderer.local_light_shadows_on_scene_models() {
        eprintln!("skip: the scene shader does not sample local-light shadows here");
        return;
    }
    let mut add = |color: [f32; 4], transform: [[f32; 4]; 4]| {
        let (vertices, indices) = cube_verts(0.5, color);
        let node = eng.scene.create_node();
        eng.scene.update_geometry(node, vertices, indices);
        eng.scene.set_transform(node, transform);
        node
    };
    add(
        [0.5, 0.5, 0.5, 1.0],
        placed(20.0, 0.2, 20.0, 0.0, -0.1, 0.0),
    );
    // A is nearer the camera, so it is ranked (and placed) first.
    let blinking = add([0.6, 0.6, 0.6, 1.0], placed(1.0, 1.0, 1.0, -2.5, 0.5, 2.0));
    let taken = add([0.6, 0.6, 0.6, 1.0], placed(1.0, 1.0, 1.0, 4.0, 0.5, 0.0));

    let mut frame = 0u32;
    let mut shoot = |eng: &mut EngineState, frames: u32, blink: bool| {
        let mut shot = 0u32;
        render(eng, frames, |eng| {
            frame += 1;
            shot += 1;
            // Three frames there, three gone: a caster is only taken for a
            // mover on the frame it appears, so from its second frame it is
            // in the face's drawing, and gone it asks for a redraw. Six
            // frames divide the 30 between two rebuilds of a face, so it is
            // gone each time the face may be rebuilt. It stays for the last frames of every
            // shot, so the pictures agree about it.
            eng.scene.set_visible(
                blinking,
                !blink || shot + 3 > frames || (frame / 3) % 2 == 0,
            );
            let r = &mut eng.renderer;
            r.set_clear_color(0.0, 0.0, 40.0, 255.0);
            r.begin_mode_3d(0.0, 8.0, 9.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 60.0, 0.0);
            r.set_ambient_light(255.0, 255.0, 255.0, 0.02);
            r.set_directional_light(0.0, 1.0, 0.0, 255.0, 255.0, 255.0, 0.0);
            r.add_point_light_with_shadow(-4.0, 2.5, 2.0, 5.0, 1.0, 1.0, 1.0, 12.0);
            r.add_point_light_with_shadow(4.0, 2.5, -2.0, 5.0, 1.0, 1.0, 1.0, 12.0);
        })
        .2
    };

    let before = shoot(&mut eng, 90, true);
    eng.scene.set_visible(taken, false);
    // Four and a half rebuild spacings: B's face must have had its turn.
    let after = shoot(&mut eng, 140, true);
    // The reference: maps made anew (another size and back), every face
    // drawn from the final scene.
    assert!(eng.renderer.set_local_light_shadows(2, 512));
    assert!(eng.renderer.set_local_light_shadows(2, 256));
    let reference = shoot(&mut eng, 40, false);

    // Where taking the box away changed the picture: the box and its shadow.
    let changed: Vec<bool> = before
        .chunks_exact(4)
        .zip(reference.chunks_exact(4))
        .map(|(a, b)| (0..3).any(|c| a[c].abs_diff(b[c]) > 24))
        .collect();
    let pixels = changed.iter().filter(|c| **c).count();
    let (mut off, mut stale) = (0.0f64, 0usize);
    for (index, selected) in changed.iter().enumerate() {
        if !selected {
            continue;
        }
        let at = index * 4;
        let to_reference: u32 = (0..3)
            .map(|c| u32::from(after[at + c].abs_diff(reference[at + c])))
            .sum();
        let to_before: u32 = (0..3)
            .map(|c| u32::from(after[at + c].abs_diff(before[at + c])))
            .sum();
        off += f64::from(to_reference) / 3.0;
        if to_before < to_reference {
            stale += 1;
        }
    }
    let off = off / pixels.max(1) as f64;
    eprintln!(
        "face turns: {pixels} pixels changed with the box; after the wait they are {off:.1} \
         of 255 from a fresh drawing, {stale} still nearer the old one"
    );
    assert!(
        pixels > 200,
        "taking the box away changed only {pixels} pixels"
    );
    assert!(
        off < 3.0 && stale * 20 < pixels,
        "lamp B kept the shadow of a box that is gone: {off:.1} of 255 from a fresh drawing, \
         {stale} of {pixels} pixels nearer the old picture"
    );
}

/// Something big goes at once (a door opens, a cart leaves): every face that
/// saw it must be right within a few frames, not one face per rebuild
/// spacing. Four boxes stand round one lamp, one in each side face; all four
/// are taken away together.
#[test]
fn faces_that_lose_casters_together_are_redrawn_together() {
    let Some((mut eng, _)) = try_engine_rt().expect("a high-tier GPU device") else {
        eprintln!("skip: no high-tier GPU device");
        return;
    };
    eng.renderer.set_shadows_enabled(true);
    if !eng.renderer.set_local_light_shadows(1, 256) {
        eprintln!("skip: this device does not carry local-light shadows");
        return;
    }
    if !eng.renderer.local_light_shadows_on_scene_models() {
        eprintln!("skip: the scene shader does not sample local-light shadows here");
        return;
    }
    let mut add = |transform: [[f32; 4]; 4]| {
        let (vertices, indices) = cube_verts(0.5, [0.6, 0.6, 0.6, 1.0]);
        let node = eng.scene.create_node();
        eng.scene.update_geometry(node, vertices, indices);
        eng.scene.set_transform(node, transform);
        node
    };
    add(placed(20.0, 0.2, 20.0, 0.0, -0.1, 0.0));
    let boxes = [
        add(placed(0.6, 1.0, 0.6, 1.5, 0.5, 0.0)),
        add(placed(0.6, 1.0, 0.6, -1.5, 0.5, 0.0)),
        add(placed(0.6, 1.0, 0.6, 0.0, 0.5, 1.5)),
        add(placed(0.6, 1.0, 0.6, 0.0, 0.5, -1.5)),
    ];
    let shoot = |eng: &mut EngineState, frames: u32| {
        render(eng, frames, |eng| {
            let r = &mut eng.renderer;
            r.set_clear_color(0.0, 0.0, 40.0, 255.0);
            r.begin_mode_3d(0.0, 8.0, 7.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 60.0, 0.0);
            r.set_ambient_light(255.0, 255.0, 255.0, 0.02);
            r.set_directional_light(0.0, 1.0, 0.0, 255.0, 255.0, 255.0, 0.0);
            r.add_point_light_with_shadow(0.0, 1.5, 0.0, 6.0, 1.0, 1.0, 1.0, 12.0);
        })
        .2
    };
    let before = shoot(&mut eng, 60);
    for node in boxes {
        eng.scene.set_visible(node, false);
    }
    let after = shoot(&mut eng, 8);
    assert!(eng.renderer.set_local_light_shadows(1, 512));
    assert!(eng.renderer.set_local_light_shadows(1, 256));
    let reference = shoot(&mut eng, 40);

    let changed: Vec<usize> = (0..before.len() / 4)
        .filter(|&i| (0..3).any(|c| before[i * 4 + c].abs_diff(reference[i * 4 + c]) > 24))
        .collect();
    let off = changed
        .iter()
        .map(|&i| {
            (0..3)
                .map(|c| f64::from(after[i * 4 + c].abs_diff(reference[i * 4 + c])))
                .sum::<f64>()
                / 3.0
        })
        .sum::<f64>()
        / changed.len().max(1) as f64;
    eprintln!(
        "faces redrawn together: {} pixels changed with the boxes; 8 frames later they are \
         {off:.1} of 255 from a fresh drawing",
        changed.len()
    );
    assert!(
        changed.len() > 400,
        "taking the boxes away changed only {} pixels",
        changed.len()
    );
    assert!(
        off < 3.0,
        "8 frames after the boxes went the lamp still shows their shadows: {off:.1} of 255 \
         from a fresh drawing"
    );
}

/// Column-major `a * b`.
fn mul4(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0f32; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] = (0..4).map(|k| a[k][r] * b[c][k]).sum();
        }
    }
    out
}

/// A door leaf 0.1 m thick, 2 m high and 1.5 m wide, hinged at (1.5, 0, -0.75) and turned `yaw`
/// radians about it: at 0 it stands in the plane x = 1.5 between the lamp and the room behind.
fn door_leaf(yaw: f32) -> [[f32; 4]; 4] {
    let leaf = placed(0.1, 2.0, 1.5, 0.0, 1.0, 0.75);
    let (s, c) = yaw.sin_cos();
    let mut turn = placed(1.0, 1.0, 1.0, 1.5, 0.0, -0.75);
    turn[0] = [c, 0.0, -s, 0.0];
    turn[2] = [s, 0.0, c, 0.0];
    mul4(turn, leaf)
}

/// A door that swings open in a lamp's light (a static scene node moved by its transform) lets
/// the lamp into the room behind it within a few frames of stopping, and shuts it out again as
/// quickly: the face that held the shut leaf is drawn again, not kept until a rebuild comes round.
#[test]
fn a_door_that_opens_lets_the_lamp_in_within_a_few_frames() {
    let _guard = lock_rt_goldens();
    let Some((mut eng, _)) = try_engine_rt().expect("a high-tier GPU device") else {
        eprintln!("skip: no high-tier GPU device");
        return;
    };
    eng.renderer.set_shadows_enabled(true);
    if !eng.renderer.set_local_light_shadows(2, 512)
        || !eng.renderer.local_light_shadows_on_scene_models()
    {
        eprintln!("skip: no local-light shadows on scene models here");
        return;
    }
    let mut add = |color: [f32; 4], transform: [[f32; 4]; 4]| {
        let (vertices, indices) = cube_verts(0.5, color);
        let node = eng.scene.create_node();
        eng.scene.update_geometry(node, vertices, indices);
        eng.scene.set_transform(node, transform);
        node
    };
    add(
        [0.5, 0.5, 0.5, 1.0],
        placed(14.0, 0.2, 14.0, 0.0, -0.1, 0.0),
    );
    add([1.0, 0.1, 0.1, 1.0], placed(1.0, 1.0, 1.0, 3.0, 0.5, 0.0));
    let door = add([0.4, 0.3, 0.2, 1.0], door_leaf(0.0));
    let open = std::f32::consts::FRAC_PI_2;
    let frame = |eng: &mut EngineState, yaw: f32| -> Vec<u8> {
        eng.scene.set_transform(door, door_leaf(yaw));
        render(eng, 1, |eng| {
            let r = &mut eng.renderer;
            r.set_clear_color(0.0, 0.0, 40.0, 255.0);
            r.begin_mode_3d(-1.0, 4.0, 6.0, 2.0, 0.5, 0.0, 0.0, 1.0, 0.0, 60.0, 0.0);
            r.set_ambient_light(255.0, 255.0, 255.0, 0.02);
            r.set_directional_light(0.0, 1.0, 0.0, 255.0, 255.0, 255.0, 0.0);
            r.add_point_light_with_shadow(0.0, 1.5, 0.0, 10.0, 1.0, 1.0, 1.0, 12.0);
        })
        .2
    };
    let settle = |eng: &mut EngineState, yaw: f32| {
        let mut last = Vec::new();
        for _ in 0..40 {
            last = frame(eng, yaw);
        }
        last
    };
    // The red box, found where the lamp lights it with the door open (maps drawn afresh).
    let lit = settle(&mut eng, open);
    let red: Vec<bool> = lit
        .chunks_exact(4)
        .map(|p| p[0] > p[1].max(p[2]).saturating_add(40))
        .collect();
    let (lit_red, pixels) = mean_where(&lit, &red);
    assert!(
        pixels > 200,
        "the red box is not in the picture: {pixels} pixels"
    );
    assert!(eng.renderer.set_local_light_shadows(2, 256));
    assert!(eng.renderer.set_local_light_shadows(2, 512));
    let (shut_red, _) = mean_where(&settle(&mut eng, 0.0), &red);
    assert!(
        shut_red < lit_red - 10.0,
        "the shut door does not shadow the box: {shut_red:.1} against {lit_red:.1} lit"
    );
    // Frames after the swing ends until the box is within `near` of where it ends up.
    let swing = |eng: &mut EngineState, from: f32, to: f32, goal: f64| -> usize {
        for k in 1..=30 {
            frame(eng, from + (to - from) * k as f32 / 30.0);
        }
        (0..60)
            .find(|_| (mean_where(&frame(eng, to), &red).0 - goal).abs() < 3.0)
            .unwrap_or(60)
    };
    let opened = swing(&mut eng, 0.0, open, lit_red);
    let shut = swing(&mut eng, open, 0.0, shut_red);
    eprintln!(
        "door: box {lit_red:.1} lit, {shut_red:.1} shut; lit {opened} frames after opening, dark \
         {shut} after shutting"
    );
    assert!(
        opened <= 6,
        "the room stayed dark {opened} frames after the door opened"
    );
    assert!(
        shut <= 6,
        "the room stayed lit {shut} frames after the door shut"
    );
}
