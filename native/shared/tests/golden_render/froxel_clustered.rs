//! The froxel-clustered point lights against the plain reference loop, on the same device.
//!
//! The clustered loop shades with the same math as the reference loop, over the lights the
//! assignment pass put in the fragment's froxel, in the same order. A light the assignment
//! leaves out of a froxel it reaches is light missing from those pixels, so the two pictures
//! of one scene must agree to the bit, or nearly where a shader compiler orders the sums
//! differently. A golden cannot catch that by itself: it is only as right as the path it was
//! made with (the clustered golden of 2026-07 was made while far lights were being lost).
//!
//! `BLOOM_DISABLE_FROXEL` is read once, when a renderer is made, so the reference picture is
//! drawn by a child run of this test binary with it set: setting it in this process would
//! reach the other tests that make renderers on their own threads.

use super::*;
#[cfg(target_arch = "wasm32")]
use bloom_web_test_macro::test;

const CHILD_OUTPUT: &str = "BLOOM_FROXEL_PARITY_OUT";

/// Largest per-channel difference allowed between the two loops.
const MAX_CHANNEL_DIFF: u8 = 2;
/// Share of channels allowed to differ at all.
const MAX_DIFFERING_CHANNELS: f64 = 0.001;

/// The scene of `golden_many_point_lights_clustered_scene`: a floor and a ring of cubes under 40
/// coloured point lights, enough that most froxels see only a few of them, so a broken cluster
/// lookup or assignment cannot hide. Six frames, the last one captured.
pub(super) fn render_scene(eng: &mut EngineState) -> (u32, u32, Vec<u8>) {
    let scale_translate = |sx: f32, sy: f32, sz: f32, x: f32, y: f32, z: f32| -> [[f32; 4]; 4] {
        let mut m = [[0.0f32; 4]; 4];
        m[0][0] = sx;
        m[1][1] = sy;
        m[2][2] = sz;
        m[3][3] = 1.0;
        m[3][0] = x;
        m[3][1] = y;
        m[3][2] = z;
        m
    };
    let (floor_v, floor_i) = cube_verts(0.5, [0.45, 0.45, 0.45, 1.0]);
    let floor = eng.scene.create_node();
    eng.scene.update_geometry(floor, floor_v, floor_i);
    eng.scene
        .set_transform(floor, scale_translate(14.0, 0.2, 14.0, 0.0, -0.1, 0.0));

    let (cube_v, cube_i) = cube_verts(0.5, [0.8, 0.8, 0.8, 1.0]);
    for i in 0..6u32 {
        let t = i as f32 / 6.0 * std::f32::consts::TAU;
        let node = eng.scene.create_node();
        eng.scene
            .update_geometry(node, cube_v.clone(), cube_i.clone());
        eng.scene.set_transform(
            node,
            scale_translate(1.0, 1.0, 1.0, t.cos() * 2.2, 0.5, t.sin() * 2.2),
        );
    }

    render(eng, 6, |eng| {
        let r = &mut eng.renderer;
        r.set_clear_color(2.0, 2.0, 4.0, 255.0);
        r.begin_mode_3d(6.0, 7.0, 6.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 60.0, 0.0);
        for i in 0..40u32 {
            let t = i as f32 / 40.0 * std::f32::consts::TAU;
            let (sx, sz) = (t.cos() * 4.0, t.sin() * 4.0);
            let (lr, lg, lb) = (
                0.5 + 0.5 * (t).cos(),
                0.5 + 0.5 * (t + 2.094).cos(),
                0.5 + 0.5 * (t + 4.189).cos(),
            );
            r.add_point_light(sx, 1.2, sz, 3.5, lr, lg, lb, 1.6);
        }
    })
}

/// The child: draws the scene through the reference loop and writes its RGBA bytes where
/// the parent asked. Does nothing in an ordinary run.
#[test]
fn froxel_reference_loop_child_capture() {
    let Some(output) = std::env::var_os(CHILD_OUTPUT) else {
        return;
    };
    let mut eng = try_engine().expect("the parent found an adapter; the child must too");
    assert!(
        eng.renderer.froxel.is_none(),
        "BLOOM_DISABLE_FROXEL=1 left the clustered path on: the parity test would compare it with itself"
    );
    let (_, _, rgba) = render_scene(&mut eng);
    files::write(&output, rgba).expect("write the reference-loop frame");
}

#[test]
fn froxel_clustered_matches_reference_loop() {
    if cfg!(target_arch = "wasm32") {
        eprintln!("skip: a page cannot start this test again as a process of its own");
        return;
    }
    if std::env::var_os(CHILD_OUTPUT).is_some() {
        return;
    }
    let Some(mut eng) = try_engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    if std::env::var_os("BLOOM_DISABLE_FROXEL").is_some() || eng.renderer.froxel.is_none() {
        eprintln!(
            "skip: the clustered path is off here (BLOOM_DISABLE_FROXEL or no storage buffers)"
        );
        return;
    }
    let (w, h, clustered) = render_scene(&mut eng);
    drop(eng);

    let output = files::temp_dir().join(format!(
        "bloom-froxel-parity-{}-reference.rgba",
        files::process_id()
    ));
    let status = std::process::Command::new(std::env::current_exe().expect("this test binary"))
        .arg("--exact")
        .arg("froxel_clustered::froxel_reference_loop_child_capture")
        .arg("--nocapture")
        .env(CHILD_OUTPUT, &output)
        .env("BLOOM_DISABLE_FROXEL", "1")
        .status()
        .expect("launch the reference-loop child");
    assert!(status.success(), "the reference-loop child failed");
    let reference = files::read(&output).expect("read the reference-loop frame");
    let _ = files::remove_file(&output);
    assert_eq!(
        reference.len(),
        clustered.len(),
        "the two frames differ in size"
    );

    let mut max = 0u8;
    let mut differing = 0usize;
    for (&a, &b) in clustered.iter().zip(&reference) {
        let d = a.abs_diff(b);
        max = max.max(d);
        differing += usize::from(d != 0);
    }
    let share = differing as f64 / clustered.len() as f64;
    if max > MAX_CHANNEL_DIFF || share > MAX_DIFFERING_CHANNELS {
        let dir = golden_artifact_dir("froxel_parity");
        let _ = files::create_dir_all(&dir);
        let _ = files::save_buffer(
            dir.join("clustered.png"),
            &clustered,
            w,
            h,
            image::ColorType::Rgba8,
        );
        let _ = files::save_buffer(
            dir.join("reference.png"),
            &reference,
            w,
            h,
            image::ColorType::Rgba8,
        );
        panic!(
            "froxel-clustered lights differ from the reference loop: max channel difference {max} \
             (limit {MAX_CHANNEL_DIFF}), {:.3}% of channels differ (limit {:.3}%); frames in {}",
            100.0 * share,
            100.0 * MAX_DIFFERING_CHANNELS,
            dir.display()
        );
    }
}
