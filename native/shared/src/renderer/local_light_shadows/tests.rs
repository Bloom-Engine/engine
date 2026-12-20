//! Tests of the local lights' shadow cubes (split from local_light_shadows.rs).

use super::*;

fn open_planes() -> [[f32; 4]; 6] {
    [
        [1.0, 0.0, 0.0, 100.0],
        [-1.0, 0.0, 0.0, 100.0],
        [0.0, 1.0, 0.0, 100.0],
        [0.0, -1.0, 0.0, 100.0],
        [0.0, 0.0, 1.0, 100.0],
        [0.0, 0.0, -1.0, 100.0],
    ]
}

#[test]
fn only_a_rigid_mover_stops_casting_before_the_light_ends() {
    assert_eq!(caster_reach(8.0, false, false), 8.0);
    assert_eq!(caster_reach(8.0, true, false), 6.0);
    assert_eq!(caster_reach(8.0, true, true), 8.0);
}

#[test]
fn lights_at_one_place_share_a_cube_with_the_longest_reach() {
    let mut a = request(0, 3.0);
    a.source = 0.05;
    let mut b = request(1, 3.0);
    b.range = 20.0;
    let c = request(2, 7.0);
    let merged = merge_co_located(&[a, b, c]);
    assert_eq!(merged.len(), 2);
    assert_eq!(merged[0].light_index, 0);
    assert_eq!(merged[0].range, 20.0);
    assert_eq!(merged[0].source, 0.05);
    assert_eq!(merged[1].light_index, 2);
}

fn request(index: u16, x: f32) -> Request {
    Request {
        light_index: index,
        position: [x, 2.0, 0.0],
        range: 12.0,
        source: 0.0,
        moving: false,
    }
}

fn indices(chosen: &[(Request, bool)]) -> Vec<u16> {
    chosen
        .iter()
        .map(|(request, _)| request.light_index)
        .collect()
}

#[test]
fn nearest_lights_win_the_budget_and_ties_keep_submission_order() {
    let requests = [
        request(3, 40.0),
        request(1, 5.0),
        request(2, 5.0),
        request(0, 90.0),
    ];
    let chosen = select(&requests, [0.0, 2.0, 0.0], &open_planes(), 3, |_| false);
    assert_eq!(indices(&chosen), [1, 2, 3]);
    assert!(chosen.iter().all(|(_, in_view)| *in_view));
}

#[test]
fn a_light_in_view_is_preferred_to_a_nearer_one_out_of_view() {
    let mut planes = open_planes();
    // Only x >= 30 is in view.
    planes[0] = [1.0, 0.0, 0.0, -30.0];
    // From x = 20: light 0 is 20 m away and out of view, light 1 is 25 m
    // away and in view.
    let requests = [request(0, 0.0), request(1, 45.0)];
    let chosen = select(&requests, [20.0, 2.0, 0.0], &planes, 1, |_| false);
    assert_eq!(indices(&chosen), [1]);
    // With room for both, the one out of view keeps a cube and is flagged.
    let chosen = select(&requests, [20.0, 2.0, 0.0], &planes, 2, |_| false);
    assert_eq!(indices(&chosen), [1, 0]);
    assert_eq!(chosen[1].1, false);
}

#[test]
fn a_light_that_holds_a_cube_is_not_displaced_by_one_slightly_nearer() {
    // Light 0 is 22 m away, light 1 is 20 m away; one cube.
    let requests = [request(0, 22.0), request(1, -20.0)];
    let camera = [0.0, 2.0, 0.0];
    let fresh = select(&requests, camera, &open_planes(), 1, |_| false);
    assert_eq!(indices(&fresh), [1]);
    let holding = select(&requests, camera, &open_planes(), 1, |request| {
        request.light_index == 0
    });
    assert_eq!(indices(&holding), [0]);
}

fn ndc(vp: &[[f32; 4]; 4], point: [f32; 3]) -> [f32; 3] {
    let clip = mat4_mul_vec4(vp, &[point[0], point[1], point[2], 1.0]);
    [clip[0] / clip[3], clip[1] / clip[3], clip[2] / clip[3]]
}

/// The shader's face choice (major axis, in +X -X +Y -Y +Z -Z order).
fn shader_face(direction: [f32; 3]) -> usize {
    let a = direction.map(f32::abs);
    if a[0] >= a[1] && a[0] >= a[2] {
        usize::from(direction[0] < 0.0)
    } else if a[1] >= a[2] {
        2 + usize::from(direction[1] < 0.0)
    } else {
        4 + usize::from(direction[2] < 0.0)
    }
}

#[test]
fn every_direction_lands_inside_the_face_the_shader_picks() {
    let position = [3.0, 2.0, -7.0];
    let resolution = 512;
    let vps = face_vps(position, 12.0, resolution);
    let guard = 1.0 - projection_scale(resolution);
    let mut checked = 0;
    for xi in -4..=4 {
        for yi in -4..=4 {
            for zi in -4..=4 {
                let direction = [xi as f32, yi as f32, zi as f32];
                if direction == [0.0; 3] {
                    continue;
                }
                let point = [
                    position[0] + direction[0],
                    position[1] + direction[1],
                    position[2] + direction[2],
                ];
                let projected = ndc(&vps[shader_face(direction)], point);
                // Inside the face, and never in the guard band.
                assert!(projected[0].abs() <= 1.0 - guard + 1.0e-4, "{direction:?}");
                assert!(projected[1].abs() <= 1.0 - guard + 1.0e-4, "{direction:?}");
                assert!((0.0..=1.0).contains(&projected[2]), "{direction:?}");
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 9 * 9 * 9 - 1);
}

#[test]
fn depth_runs_from_the_near_plane_to_the_range() {
    let vps = face_vps([0.0; 3], 12.0, 256);
    assert!(ndc(&vps[0], [NEAR, 0.0, 0.0])[2].abs() < 1.0e-4);
    assert!((ndc(&vps[0], [12.0, 0.0, 0.0])[2] - 1.0).abs() < 1.0e-4);
}

#[test]
fn the_static_cache_adds_what_appears_and_rebuilds_only_for_what_left_in_view() {
    // Nothing drawn yet: build, whatever else is true.
    assert_eq!(static_work(false, false, false, false), StaticWork::Build);
    // A caster came into the camera's view: add it, keep the rest.
    assert_eq!(static_work(true, true, false, true), StaticWork::Add);
    // A caster left the list but its place is off screen: it was culled
    // by the game, not removed. Keep its shadow.
    assert_eq!(static_work(true, false, false, true), StaticWork::Nothing);
    // It left the list and its place is on screen: rebuild, when due.
    assert_eq!(static_work(true, false, true, true), StaticWork::Build);
    assert_eq!(static_work(true, false, true, false), StaticWork::Nothing);
    // Not due yet, but something new arrived: still add it meanwhile.
    assert_eq!(static_work(true, true, true, false), StaticWork::Add);
}

#[test]
fn the_scene_variant_shadows_both_light_loops_and_still_parses() {
    let canonical = crate::renderer::shaders::SCENE_SHADER;
    let clustered = crate::renderer::froxel::clustered_scene_shader(canonical);
    for (source, index) in [(canonical, "i"), (clustered.as_str(), "light_index")] {
        let variant = scene_shader(source);
        let call =
            format!("pl.color.w * atten2 * local_light_shadow({index}, in.world_pos, in.normal)");
        assert_eq!(variant.matches(&call).count(), 1, "{index}");
        assert_eq!(variant.matches(SCENE_POINT_INTENSITY).count(), 1);
        assert!(variant.contains("@group(1) @binding(16) var local_shadow_maps"));
        assert!(variant.contains("@group(1) @binding(17) var<uniform> local_shadows"));
        assert!(!variant.contains("view.point_lights"));
        assert!(!variant.contains("@binding(13)") || source.contains("@binding(13)"));
        gpu::naga::front::wgsl::parse_str(&variant)
            .unwrap_or_else(|error| panic!("{index}: {}", error.emit_to_string(&variant)));
    }
    // Nothing to shadow, nothing changed.
    assert_eq!(scene_shader("fn f() {}"), "fn f() {}");
    // The canonical source never carries the feature.
    assert!(!canonical.contains("local_light_shadow"));
}

#[test]
fn the_scene_bindings_are_free_in_the_lighting_group() {
    // 0 to 9: lighting, 10 to 12: froxels, 13 to 15: virtual shadow maps.
    assert!(SCENE_TEXTURE_BINDING > 15 && SCENE_PARAMS_BINDING > SCENE_TEXTURE_BINDING);
    let entries = scene_layout_entries();
    assert_eq!(entries[0].binding, SCENE_TEXTURE_BINDING);
    assert_eq!(entries[1].binding, SCENE_PARAMS_BINDING);
}

#[test]
fn the_parameter_block_matches_the_wgsl_layout() {
    // words 16 + light_slot 256 * 16 + 8 slots of (6 * 64 + 16 + 16 + 16).
    assert_eq!(PARAMS_BYTES, 16 + 4096 + 8 * 432);
    assert!(MATERIAL_HELPER.contains("array<vec4<u32>, 256>"));
    assert!(MATERIAL_HELPER.contains("array<LocalLightShadowSlot, 8>"));
    assert!(MATERIAL_HELPER.contains("@group(1) @binding(13)"));
    assert!(MATERIAL_HELPER.contains("@group(1) @binding(14)"));
}
