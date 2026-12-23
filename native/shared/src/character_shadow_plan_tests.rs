//! Which casters a character's tile is given: other figures by proxy, and none for a figure out of
//! view (`CharacterShadows::plan`).

use super::*;

const SUN: [f32; 3] = [0.0, 1.0, 1.0];
const FULL: u32 = 90_000;
const PROXY: u32 = 4_000;

/// A figure 0.5 m wide and 1.8 m tall at (x, z), under pose `key`, of model `key + 100`: two full
/// meshes and, with `proxy`, a proxy.
fn figure(casters: &mut Vec<Caster>, key: u32, x: f32, z: f32, proxy: bool) {
    let mesh = |stand_in: bool, triangles: u32| Caster {
        wmin: [x - 0.25, 0.0, z - 0.25],
        wmax: [x + 0.25, 1.8, z + 0.25],
        character: (!stand_in).then_some(key),
        figure: Some((key, u64::from(key) + 100)),
        stand_in,
        dynamic: true,
        triangles,
    };
    casters.extend([mesh(false, FULL), mesh(false, FULL)]);
    if proxy {
        casters.push(mesh(true, PROXY));
    }
}

fn camera() -> [[f32; 4]; 4] {
    let view = crate::renderer::mat4_look_at([0.0, 1.2, 4.0], [0.0, 0.9, 0.0], [0.0, 1.0, 0.0]);
    let proj = crate::renderer::mat4_perspective(50.0f32.to_radians(), 1.0, 0.05, 100.0);
    crate::renderer::mat4_multiply(proj, view)
}

fn tiles(active: u32) -> CharacterShadows {
    CharacterShadows {
        active,
        range: 20.0,
        ..Default::default()
    }
}

fn plan(state: &mut CharacterShadows, casters: &[Caster]) -> Vec<TilePlan> {
    let at = [0.0, 1.2, 4.0];
    state.plan(casters, SUN, at, Some(&camera()), 2048, None)
}

/// The plans with the camera to one side, nearest pose 1's figure at the origin: that one's tile
/// comes first, its neighbours toward the sun (+z) stand off to the side of the picture.
fn from_the_side(state: &mut CharacterShadows, casters: &[Caster]) -> Vec<TilePlan> {
    let view = crate::renderer::mat4_look_at([4.0, 1.2, -1.4], [0.0, 0.9, -1.4], [0.0, 1.0, 0.0]);
    let proj = crate::renderer::mat4_perspective(50.0f32.to_radians(), 1.0, 0.05, 100.0);
    let vp = crate::renderer::mat4_multiply(proj, view);
    state.plan(casters, SUN, [4.0, 1.2, -1.4], Some(&vp), 2048, None)
}

/// As [`from_the_side`], pose 1's figure with `others` (pose, x, z, whether it has a proxy).
fn sunward(others: &[(u32, f32, f32, bool)]) -> Vec<TilePlan> {
    let mut casters = Vec::new();
    figure(&mut casters, 1, 0.0, 0.0, true);
    for &(key, x, z, proxy) in others {
        figure(&mut casters, key, x, z, proxy);
    }
    from_the_side(&mut tiles(2), &casters)
}

#[test]
fn its_own_figure_is_drawn_in_full_and_never_from_its_proxy() {
    let plans = sunward(&[]);
    assert_eq!(plans[0].casters, [0, 1]);
    assert_eq!(plans[0].figures, [2 * FULL, 0, 0]);
}

#[test]
fn a_far_figure_is_drawn_from_its_proxy_and_one_without_in_full() {
    let plans = sunward(&[(2, 0.0, 1.2, true)]);
    assert_eq!(plans[0].figures, [2 * FULL, 0, PROXY]);
    assert_eq!(plans[0].casters, [0, 1, 5], "the proxy once, and it alone");
    let plans = sunward(&[(2, 0.0, 1.2, false)]);
    assert_eq!(plans[0].figures, [2 * FULL, 2 * FULL, 0]);
    // the one without a proxy does not take the near figure's place
    let plans = sunward(&[(2, 0.0, 0.55, false), (3, 0.0, 0.7, true)]);
    assert_eq!(plans[0].figures, [2 * FULL, 4 * FULL, 0]);
}

#[test]
fn only_the_nearest_near_figure_is_drawn_in_full() {
    let plans = sunward(&[(2, 0.0, 0.6, true)]);
    assert_eq!(plans[0].figures, [2 * FULL, 2 * FULL, 0]);
    let plans = sunward(&[(2, 0.0, 0.7, true), (3, 0.1, 0.6, true)]);
    assert_eq!(plans[0].figures, [2 * FULL, 2 * FULL, PROXY]);
    assert!(plans[0].casters.contains(&6), "the nearer of the two");
}

#[test]
fn a_figure_whose_other_meshes_do_not_cast_or_are_fewer_is_not_drawn_from_its_proxy() {
    let mut casters = Vec::new();
    figure(&mut casters, 1, 0.0, 0.0, true);
    figure(&mut casters, 2, 0.0, 1.2, true);
    // (no sun shadow: its meshes are not in the frame's list)
    let last = casters.pop().unwrap();
    casters.truncate(3);
    casters.push(last);
    let plans = from_the_side(&mut tiles(2), &casters);
    assert_eq!(plans[0].casters, [0, 1]);
    // (its coarsest level is smaller than the proxy)
    casters.truncate(3);
    figure(&mut casters, 2, 0.0, 1.2, true);
    casters[3].triangles = 1_000;
    casters[4].triangles = 1_000;
    let plans = from_the_side(&mut tiles(2), &casters);
    assert_eq!(plans[0].figures, [2 * FULL, 2_000, 0]);
}

#[test]
fn a_figure_with_a_second_model_on_its_pose_keeps_that_ones_shadow() {
    let mut casters = Vec::new();
    figure(&mut casters, 1, 0.0, 0.0, true);
    figure(&mut casters, 2, 0.0, 1.2, true);
    // a garment drawn as its own model with the second figure's pose, without a proxy
    figure(&mut casters, 2, 0.0, 1.2, false);
    casters[6].figure = Some((2, 7));
    casters[7].figure = Some((2, 7));
    let plans = from_the_side(&mut tiles(2), &casters);
    assert_eq!(plans[0].casters, [0, 1, 5, 6, 7]);
}

#[test]
fn a_breathing_figure_does_not_flicker_at_the_line() {
    // (the boxes are 0.5 m deep: a gap of 0.25 m is a distance of 0.75 m)
    let mut state = tiles(2);
    let mut kinds = Vec::new();
    let mut step = |distance: f32| {
        let mut casters = Vec::new();
        figure(&mut casters, 1, 0.0, 0.0, true);
        figure(&mut casters, 2, 0.0, distance, true);
        kinds.push(from_the_side(&mut state, &casters)[0].figures[1] > 0);
    };
    // comes near, breathes on the line, and goes; 4 cm either way
    (0..20).for_each(|i| step(1.2 - 0.0225 * i as f32));
    (0..120).for_each(|i| step(0.75 + 0.04 * (i as f32 * 0.7).sin()));
    (0..20).for_each(|i| step(0.75 + 0.0225 * i as f32));
    let changes = kinds.windows(2).filter(|k| k[0] != k[1]).count();
    assert!(!kinds[0] && !kinds[159]);
    assert_eq!(changes, 2, "once in, once out");
}

#[test]
fn two_near_figures_do_not_take_turns() {
    let mut state = tiles(2);
    let mut full = Vec::new();
    for i in 0..60 {
        let sway = 0.03 * (i as f32 * 0.9).sin();
        let mut casters = Vec::new();
        figure(&mut casters, 1, 0.0, 0.0, true);
        figure(&mut casters, 2, 0.0, 0.65 + sway, true);
        figure(&mut casters, 3, 0.1, 0.65 - sway, true);
        full.push(from_the_side(&mut state, &casters)[0].casters.contains(&3));
    }
    assert!(full.windows(2).all(|k| k[0] == k[1]), "{full:?}");
}

/// Two keyed figures, 0.8 m between their middles at last (a gap of 0.3 m: within the hold, too far
/// to be taken for near), after `before` was packed ahead of them. Their tile's plan at each step.
fn near_then(before: &[(u32, u64)], keys: [u64; 2]) -> (Vec<TilePlan>, CharacterShadows) {
    let mut state = tiles(2);
    let mut frame = |distance: f32, before: &[(u32, u64)]| {
        state.poses.clear();
        let mut casters = Vec::new();
        for &(offset, key) in before {
            state.note_pose(offset, Some(key));
        }
        let first = 2 * before.len() as u32;
        for ((at, key), z) in (0u32..).zip(keys).zip([0.0, distance]) {
            state.note_pose(first + 2 * at, Some(key));
            figure(&mut casters, first + 2 * at, 0.0, z, true);
        }
        from_the_side(&mut state, &casters)
    };
    assert!(frame(0.7, &[])[0].figures[1] > 0, "near");
    let plans = frame(0.8, before);
    (plans, state)
}

#[test]
fn a_near_figure_is_held_when_another_is_drawn_before_it() {
    let held = [2 * FULL, 2 * FULL, 0];
    assert_eq!(near_then(&[], [7, 8]).0[0].figures, held);
    let (plans, state) = near_then(&[(0, 9)], [7, 8]);
    assert_eq!(plans[0].figures, held, "offsets 0 and 2, then 2 and 4");
    // and its tile's fit goes on from its own, not from the one that had its offset
    let ids: Vec<_> = state.fits.iter().map(|(id, _)| *id).collect();
    assert_eq!(ids, [FigureId::Keyed(7, 0), FigureId::Keyed(8, 0)]);
}

#[test]
fn figures_under_one_key_are_told_apart_and_one_without_goes_by_its_offset() {
    // (a crowd on one animation: its members share the key)
    let (plans, state) = near_then(&[], [7, 7]);
    assert_eq!(plans[0].figures, [2 * FULL, 2 * FULL, 0]);
    assert_eq!(
        state.near[0],
        (FigureId::Keyed(7, 0), FigureId::Keyed(7, 1))
    );
    let mut state = tiles(2);
    state.note_pose(4, None);
    assert_eq!(state.figure_id(4), FigureId::Offset(4));
}

#[test]
fn a_figure_out_of_view_takes_no_tile_and_still_casts() {
    let mut casters = Vec::new();
    // the nearest to the camera is behind it, sunward of the one in the picture
    figure(&mut casters, 2, 0.0, 4.6, true);
    figure(&mut casters, 1, 0.0, 0.0, true);
    casters[0].wmax[1] = 6.0;
    casters[1].wmax[1] = 6.0;
    casters[2].wmax[1] = 6.0;
    let mut state = tiles(1);
    let plans = plan(&mut state, &casters);
    assert_eq!(plans.len(), 1);
    assert_eq!(plans[0].figures, [2 * FULL, 0, PROXY]);
    assert_eq!(plans[0].casters, [2, 3, 4]);
    // nobody in the picture: no tile, and the fit is kept for when it is back
    let kept = state
        .fits
        .iter()
        .find(|(key, _)| *key == FigureId::Offset(1))
        .unwrap()
        .1;
    casters.truncate(3);
    figure(&mut casters, 1, 30.0, 0.0, true);
    state.range = 60.0;
    assert!(plan(&mut state, &casters).is_empty());
    assert_eq!(
        state
            .fits
            .iter()
            .find(|(key, _)| *key == FigureId::Offset(1))
            .unwrap()
            .1,
        kept
    );
}
