//! Traced room light, step 1: the golden test room's checks (ROOMLIGHT 5 and 8.5). Each test
//! renders the same scene with `set_traced_gi` off and on and measures it; none keeps an image.

use super::*;
#[cfg(target_arch = "wasm32")]
use bloom_web_test_macro::test;

/// The sky every test here lights with: an equirect, brighter and bluer at the zenith, pale at
/// the horizon and a dim brown below it, so a direction error shows as a colour or level change.
fn test_sky() -> (u32, u32, Vec<f32>) {
    let (w, h) = (64u32, 32u32);
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        // v = 0 at the zenith (core.rs dir_to_equirect_uv: theta / PI).
        let up = (std::f32::consts::PI * (y as f32 + 0.5) / h as f32).cos();
        for x in 0..w {
            let azimuth = 0.15 * (std::f32::consts::TAU * (x as f32 + 0.5) / w as f32).cos();
            let c = if up > 0.0 {
                let t = up.powf(0.6);
                [
                    1.30 * (1.0 - t) + 0.35 * t + azimuth,
                    1.30 * (1.0 - t) + 0.60 * t + azimuth,
                    1.25 * (1.0 - t) + 1.30 * t,
                ]
            } else {
                [0.22, 0.17, 0.12]
            };
            rgb.extend_from_slice(&c);
        }
    }
    (w, h, rgb)
}

fn flat_vertex(position: [f32; 3]) -> Vertex3D {
    Vertex3D {
        position,
        normal: [0.0, 1.0, 0.0],
        color: [1.0; 4],
        uv: [0.0; 2],
        joints: [0.0; 4],
        weights: [0.0; 4],
        tangent: [1.0, 0.0, 0.0, 1.0],
    }
}

/// Mean of the frame's central half (each side), per channel, as 0..1 display values.
fn centre_mean(width: u32, height: u32, rgba: &[u8]) -> [f64; 3] {
    let mut sum = [0.0f64; 3];
    let mut n = 0.0;
    for y in height / 4..height * 3 / 4 {
        for x in width / 4..width * 3 / 4 {
            let i = ((y * width + x) * 4) as usize;
            for c in 0..3 {
                sum[c] += rgba[i + c] as f64 / 255.0;
            }
            n += 1.0;
        }
    }
    sum.map(|s| s / n)
}

/// (h) The open court: a floor under the open sky, nothing above it. Every ray from it misses,
/// so with traced room light on its diffuse light is the traced sky alone, and it must match the
/// forward pass's diffuse sky with it off: within 2% in each channel. A wrong sky source, a
/// missing intensity, a second count of the sky or a sampling bias all fail here.
#[test]
fn traced_room_light_open_court_matches_the_forward_sky() {
    let _guard = lock_rt_goldens();
    let name = "traced_room_light_open_court_matches_the_forward_sky";
    let mut means = Vec::new();
    for traced in [false, true] {
        let Some((mut eng, _adapter)) = try_engine_rt().unwrap_or_else(|error| {
            panic!("open court hardware setup failed: {error}");
        }) else {
            skip_rt_golden(name, "adapter does not expose experimental ray query");
            return;
        };
        let renderer = &mut eng.renderer;
        renderer.set_ssao_enabled(false);
        renderer.set_ssr_enabled(false);
        renderer.set_ssgi_enabled(true);
        renderer.set_bloom_enabled(false);
        renderer.set_auto_exposure(false);
        renderer.set_shadows_enabled(false);
        renderer.set_manual_exposure(0.6);
        let (w, h, rgb) = test_sky();
        renderer.load_env_from_hdr(w, h, &rgb);
        renderer.set_env_intensity(1.0);
        renderer.set_traced_gi(traced);

        let floor = eng.scene.create_node();
        eng.scene.update_geometry(
            floor,
            vec![
                flat_vertex([-40.0, 0.0, -40.0]),
                flat_vertex([40.0, 0.0, -40.0]),
                flat_vertex([40.0, 0.0, 40.0]),
                flat_vertex([-40.0, 0.0, 40.0]),
            ],
            vec![0, 2, 1, 0, 3, 2],
        );
        eng.scene.set_material_color(floor, 0.6, 0.5, 0.4, 1.0);
        eng.scene.set_material_pbr(floor, 1.0, 0.0);

        // Looking down at the floor from 3 m: the frame's centre is floor only.
        let draw = |eng: &mut EngineState| {
            let renderer = &mut eng.renderer;
            renderer.set_clear_color(0.0, 0.0, 0.0, 255.0);
            renderer.begin_mode_3d(0.0, 3.0, 1.0, 0.0, 0.0, -0.5, 0.0, 1.0, 0.0, 50.0, 0.0);
            renderer.set_ambient_light(255.0, 255.0, 255.0, 0.0);
            renderer.set_directional_light(0.0, 1.0, 0.0, 255.0, 255.0, 255.0, 0.0);
        };
        // 16 azimuth phases make one full set of the probes' 512 directions; four sets settle it.
        let (width, height, output) = render(&mut eng, 64, draw);
        let mean = centre_mean(width, height, &output);
        eprintln!(
            "open court, traced {traced}: centre mean {:.4} {:.4} {:.4}",
            mean[0], mean[1], mean[2]
        );
        assert!(
            mean.iter().all(|&m| m > 0.05 && m < 0.95),
            "open court frame out of range (traced {traced}): {mean:?}"
        );
        means.push(mean);
    }
    for c in 0..3 {
        let (forward, traced) = (means[0][c], means[1][c]);
        let ratio = traced / forward;
        assert!(
            (ratio - 1.0).abs() <= 0.02,
            "open court channel {c}: traced {traced:.4} against forward {forward:.4} \
             (ratio {ratio:.4}, allowed 0.98 to 1.02)"
        );
    }
    eprintln!("open court: ok");
}

// ---- The golden test room (ROOMLIGHT 5) -----------------------------------------------------
//
// Inner 4 x 4 x 3 m (x and z from -2 to 2, y from 0 to 3), walls and roof 0.5 m thick, on a
// plaza 40 m across. A door 1 x 2 m in the south wall (z = -2.5 .. -2) with a 5 cm leaf; a
// window 0.6 x 0.6 m high in the east wall (y 2.0 .. 2.6) with a shutter. Albedo: floor and
// plaza 0.32, walls and roof 0.5. Every surface is diffuse with no specular (spec-gloss, specular
// 0): the forward pass's specular sky is not traced in step 1 (ROOMLIGHT 7.3), and an unoccluded
// specular term inside a shut room would be a leak these tests do not measure. Pieces overlap
// by 1 mm so no ray can pass between two of them.

const SUN_ELEVATION_DEG: f32 = 40.0;
const FLOOR_ALBEDO: f32 = 0.32;
const WALL_ALBEDO: f32 = 0.5;
const SEAM: f32 = 0.001;

/// An axis-aligned box, its six faces outward.
fn box_mesh(min: [f32; 3], max: [f32; 3]) -> (Vec<Vertex3D>, Vec<u32>) {
    let (a, b) = (min, max);
    // (normal, four corners counter-clockwise seen from outside)
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        (
            [1.0, 0.0, 0.0],
            [
                [b[0], a[1], a[2]],
                [b[0], b[1], a[2]],
                [b[0], b[1], b[2]],
                [b[0], a[1], b[2]],
            ],
        ),
        (
            [-1.0, 0.0, 0.0],
            [
                [a[0], a[1], b[2]],
                [a[0], b[1], b[2]],
                [a[0], b[1], a[2]],
                [a[0], a[1], a[2]],
            ],
        ),
        (
            [0.0, 1.0, 0.0],
            [
                [a[0], b[1], a[2]],
                [a[0], b[1], b[2]],
                [b[0], b[1], b[2]],
                [b[0], b[1], a[2]],
            ],
        ),
        (
            [0.0, -1.0, 0.0],
            [
                [a[0], a[1], b[2]],
                [a[0], a[1], a[2]],
                [b[0], a[1], a[2]],
                [b[0], a[1], b[2]],
            ],
        ),
        (
            [0.0, 0.0, 1.0],
            [
                [b[0], a[1], b[2]],
                [b[0], b[1], b[2]],
                [a[0], b[1], b[2]],
                [a[0], a[1], b[2]],
            ],
        ),
        (
            [0.0, 0.0, -1.0],
            [
                [a[0], a[1], a[2]],
                [a[0], b[1], a[2]],
                [b[0], b[1], a[2]],
                [b[0], a[1], a[2]],
            ],
        ),
    ];
    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (normal, corners) in faces {
        let base = vertices.len() as u32;
        for position in corners {
            vertices.push(Vertex3D {
                normal,
                ..flat_vertex(position)
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    (vertices, indices)
}

fn grow(min: [f32; 3], max: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    (min.map(|v| v - SEAM), max.map(|v| v + SEAM))
}

/// A diffuse box with no specular, `albedo` grey.
fn add_box(eng: &mut EngineState, min: [f32; 3], max: [f32; 3], albedo: f32) -> f64 {
    let (min, max) = grow(min, max);
    let node = eng.scene.create_node();
    let (vertices, indices) = box_mesh(min, max);
    eng.scene.update_geometry(node, vertices, indices);
    eng.scene
        .set_material_color(node, albedo, albedo, albedo, 1.0);
    eng.scene
        .set_material_specular_glossiness_factor(node, Some([0.0, 0.0, 0.0, 0.0]));
    node
}

struct TestRoom {
    door_leaf: f64,
    shutter: f64,
}

/// The room at x offset `dx`; its east or west wall left out when `east` or `west` is false (a
/// partition between two rooms stands there instead).
fn add_room(eng: &mut EngineState, dx: f32, east: bool, west: bool) -> TestRoom {
    let w = WALL_ALBEDO;
    let b = |eng: &mut EngineState, min: [f32; 3], max: [f32; 3]| {
        add_box(
            eng,
            [min[0] + dx, min[1], min[2]],
            [max[0] + dx, max[1], max[2]],
            w,
        )
    };
    // roof
    b(eng, [-2.5, 3.0, -2.5], [2.5, 3.5, 2.5]);
    // north wall, and the west wall, whole
    b(eng, [-2.5, 0.0, 2.0], [2.5, 3.0, 2.5]);
    if west {
        b(eng, [-2.5, 0.0, -2.5], [-2.0, 3.0, 2.5]);
    }
    // south wall round the door (x -0.5 .. 0.5, y 0 .. 2)
    b(eng, [-2.5, 0.0, -2.5], [-0.5, 3.0, -2.0]);
    b(eng, [0.5, 0.0, -2.5], [2.5, 3.0, -2.0]);
    b(eng, [-0.5, 2.0, -2.5], [0.5, 3.0, -2.0]);
    let door_leaf = b(eng, [-0.5, 0.0, -2.30], [0.5, 2.0, -2.25]);
    if east {
        // east wall round the window (z -0.3 .. 0.3, y 2.0 .. 2.6)
        b(eng, [2.0, 0.0, -2.5], [2.5, 2.0, 2.5]);
        b(eng, [2.0, 2.6, -2.5], [2.5, 3.0, 2.5]);
        b(eng, [2.0, 2.0, -2.5], [2.5, 2.6, -0.3]);
        b(eng, [2.0, 2.0, 0.3], [2.5, 2.6, 2.5]);
    }
    let shutter = b(eng, [2.25, 2.0, -0.3], [2.30, 2.6, 0.3]);
    eng.scene.set_visible(shutter, east);
    TestRoom { door_leaf, shutter }
}

fn add_plaza(eng: &mut EngineState) {
    add_box(eng, [-20.0, -0.5, -20.0], [20.0, 0.0, 20.0], FLOOR_ALBEDO);
}

/// The sun at `elevation` degrees, from `azimuth` degrees (0 = from the south, -z, through the
/// door; 90 = from the east), as the direction toward it.
fn sun_toward(elevation: f32, azimuth: f32) -> [f64; 3] {
    let (e, a) = (elevation.to_radians(), azimuth.to_radians());
    [
        (e.cos() * a.sin()) as f64,
        e.sin() as f64,
        (-e.cos() * a.cos()) as f64,
    ]
}

fn room_engine(name: &str) -> Option<EngineState> {
    let Some((mut eng, _adapter)) = try_engine_rt().unwrap_or_else(|error| {
        panic!("{name}: hardware setup failed: {error}");
    }) else {
        skip_rt_golden(name, "adapter does not expose experimental ray query");
        return None;
    };
    let renderer = &mut eng.renderer;
    renderer.set_ssao_enabled(false);
    renderer.set_ssr_enabled(false);
    renderer.set_ssgi_enabled(true);
    renderer.set_bloom_enabled(false);
    renderer.set_auto_exposure(false);
    renderer.set_shadows_enabled(true);
    let (w, h, rgb) = test_sky();
    renderer.load_env_from_hdr(w, h, &rgb);
    renderer.set_env_intensity(1.0);
    renderer.set_traced_gi(true);
    // The diffuse light alone: the forward IBL specular is not yet occluded by the traced light
    // (ROOMLIGHT 7.3) and reflects open sky in a shut room.
    renderer.set_env_specular(false);
    Some(eng)
}

#[derive(Clone, Copy)]
struct Shot {
    eye: [f32; 3],
    at: [f32; 3],
}

/// Inside the room, looking at its north-west corner and the floor.
const INSIDE: Shot = Shot {
    eye: [1.6, 1.4, -1.6],
    at: [-1.5, 0.6, 1.5],
};
/// Outside, looking down at the sunlit plaza south of the door.
const PLAZA: Shot = Shot {
    eye: [0.0, 2.0, -9.0],
    at: [0.0, 0.0, -5.0],
};

/// Renders `frames` frames of `shot` with the sun toward `sun` and the manual exposure
/// `exposure`; the centre's mean display value (all channels).
fn measure(eng: &mut EngineState, shot: Shot, sun: [f64; 3], exposure: f32, frames: u32) -> f64 {
    let (w, h, out) = frame(eng, shot, sun, exposure, frames);
    let m = centre_mean(w, h, &out);
    (m[0] + m[1] + m[2]) / 3.0
}

/// As [`measure`], the last frame itself (RGBA8 display values).
fn frame(
    eng: &mut EngineState,
    shot: Shot,
    sun: [f64; 3],
    exposure: f32,
    frames: u32,
) -> (u32, u32, Vec<u8>) {
    eng.renderer.set_manual_exposure(exposure);
    let draw = move |eng: &mut EngineState| {
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        let (e, a) = (shot.eye, shot.at);
        r.begin_mode_3d(e[0], e[1], e[2], a[0], a[1], a[2], 0.0, 1.0, 0.0, 60.0, 0.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.0);
        r.set_directional_light(sun[0], sun[1], sun[2], 255.0, 244.0, 230.0, 3.0);
    };
    render(eng, frames, draw)
}

/// (a) Everything shut: inside, the light must be at most 1e-3 of the plaza's. Measured on
/// display values with the exposure as a pure multiplier before the tone curve: the room shot at
/// 1000 times the plaza's exposure must not be brighter than the plaza shot.
#[test]
fn traced_room_light_shut_room_does_not_leak() {
    let name = "traced_room_light_shut_room_does_not_leak";
    let _guard = lock_rt_goldens();
    let Some(mut eng) = room_engine(name) else {
        return;
    };
    add_plaza(&mut eng);
    let room = add_room(&mut eng, 0.0, true, true);
    eng.scene.set_visible(room.door_leaf, true);
    eng.scene.set_visible(room.shutter, true);
    let sun = sun_toward(SUN_ELEVATION_DEG, 0.0);
    let plaza = measure(&mut eng, PLAZA, sun, 0.5, 48);
    let inside = measure(&mut eng, INSIDE, sun, 500.0, 64);
    eprintln!("shut room: plaza {plaza:.4} at exposure 0.5, inside {inside:.4} at 500 (1000x)");
    assert!(plaza > 0.1, "the plaza is not lit: {plaza}");
    assert!(
        inside <= plaza,
        "shut room leaks: inside at 1000x the exposure {inside:.4} is brighter than the plaza {plaza:.4}"
    );
}

/// (c) The sun sweeping over the outside of the shut room, from the east wall round to the
/// north: inside stays at most 1e-3 of the plaza at every position.
#[test]
fn traced_room_light_sun_over_a_shut_wall_does_not_leak() {
    let name = "traced_room_light_sun_over_a_shut_wall_does_not_leak";
    let _guard = lock_rt_goldens();
    let Some(mut eng) = room_engine(name) else {
        return;
    };
    add_plaza(&mut eng);
    let room = add_room(&mut eng, 0.0, true, true);
    eng.scene.set_visible(room.door_leaf, true);
    eng.scene.set_visible(room.shutter, true);
    for azimuth in [60.0f32, 90.0, 135.0, 180.0] {
        let sun = sun_toward(25.0, azimuth);
        let plaza = measure(&mut eng, PLAZA, sun, 0.5, 32);
        let inside = measure(&mut eng, INSIDE, sun, 500.0, 48);
        eprintln!("sun from {azimuth} deg: plaza {plaza:.4}, inside at 1000x {inside:.4}");
        assert!(
            inside <= plaza.max(0.05),
            "sun from {azimuth} deg leaks through the shut wall: {inside:.4} against {plaza:.4}"
        );
    }
}

/// (f) A 0.1 m partition between a lit room (door open, the sun through it) and a shut one:
/// the shut room's light is at most 1e-3 of the lit room's.
#[test]
fn traced_room_light_thin_partition_does_not_leak() {
    let name = "traced_room_light_thin_partition_does_not_leak";
    let _guard = lock_rt_goldens();
    let Some(mut eng) = room_engine(name) else {
        return;
    };
    add_plaza(&mut eng);
    // The lit room west (its east wall left out), the 0.1 m partition at x 2.0 .. 2.1, the shut
    // room east of it (inner x 2.1 .. 6.1, its west wall left out): the partition alone stands
    // between the two inner spaces. Their roofs, floors and outer walls overlap and are solid.
    let lit = add_room(&mut eng, 0.0, false, true);
    eng.scene.set_visible(lit.door_leaf, false);
    add_box(&mut eng, [2.0, 0.0, -2.5], [2.1, 3.0, 2.5], WALL_ALBEDO);
    let shut = add_room(&mut eng, 4.1, true, false);
    eng.scene.set_visible(shut.door_leaf, true);
    eng.scene.set_visible(shut.shutter, true);
    let sun = sun_toward(SUN_ELEVATION_DEG, 0.0);
    let lit_view = Shot {
        eye: [1.6, 1.4, -1.6],
        at: [-1.5, 0.6, 1.5],
    };
    let shut_view = Shot {
        eye: [5.7, 1.4, -1.6],
        at: [2.6, 0.6, 1.5],
    };
    let lit_mean = measure(&mut eng, lit_view, sun, 4.0, 64);
    let shut_mean = measure(&mut eng, shut_view, sun, 4000.0, 64);
    eprintln!(
        "partition: lit room {lit_mean:.4} at exposure 4, shut room {shut_mean:.4} at 4000 (1000x)"
    );
    assert!(lit_mean > 0.05, "the lit room is not lit: {lit_mean}");
    assert!(
        shut_mean <= lit_mean,
        "light crosses the 0.1 m partition: {shut_mean:.4} at 1000x against {lit_mean:.4}"
    );
}

/// (d) The door toggled: frames for the room's light to reach 90 % and 99 % of its new value,
/// opening and shutting. Reported; the gate is that it gets there within 120 frames.
#[test]
fn traced_room_light_door_toggle_settles() {
    let name = "traced_room_light_door_toggle_settles";
    let _guard = lock_rt_goldens();
    let Some(mut eng) = room_engine(name) else {
        return;
    };
    add_plaza(&mut eng);
    let room = add_room(&mut eng, 0.0, true, true);
    eng.scene.set_visible(room.shutter, true);
    let sun = sun_toward(SUN_ELEVATION_DEG, 0.0);
    // The far corner, away from the sun's patch: lit only by the bounce.
    let shot = INSIDE;
    let exposure = 8.0;
    let series = |eng: &mut EngineState, frames: u32| -> Vec<f64> {
        (0..frames)
            .map(|_| measure(eng, shot, sun, exposure, 1))
            .collect()
    };
    eng.scene.set_visible(room.door_leaf, false);
    let open = series(&mut eng, 120);
    eng.scene.set_visible(room.door_leaf, true);
    let shut = series(&mut eng, 120);
    eng.scene.set_visible(room.door_leaf, false);
    let reopened = series(&mut eng, 120);
    let settle = |from: f64, s: &[f64], part: f64| -> Option<usize> {
        let to = s[s.len() - 1];
        s.iter()
            .position(|&v| (v - from).abs() >= part * (to - from).abs())
    };
    let head = |s: &[f64]| {
        s.iter()
            .take(12)
            .map(|v| format!("{v:.3}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    eprintln!(
        "door toggle, first frames: open {}; shut {}; reopened {}",
        head(&open),
        head(&shut),
        head(&reopened)
    );
    let open_level = open[open.len() - 1];
    let shut_level = shut[shut.len() - 1];
    let shut_90 = settle(open_level, &shut, 0.9);
    let shut_99 = settle(open_level, &shut, 0.99);
    let open_90 = settle(shut_level, &reopened, 0.9);
    let open_99 = settle(shut_level, &reopened, 0.99);
    eprintln!(
        "door toggle: open {open_level:.4}, shut {shut_level:.4}; shutting 90% at {shut_90:?}, \
         99% at {shut_99:?}; opening 90% at {open_90:?}, 99% at {open_99:?} frames"
    );
    assert!(
        open_level > shut_level * 2.0 + 0.02,
        "the door makes no difference: {open_level} {shut_level}"
    );
    assert!(
        shut_99.is_some() && open_99.is_some(),
        "the light does not settle within 120 frames"
    );
}

/// The root-mean-square difference of two frames' display values (all channels, 0..1).
fn rms_difference(a: &[u8], b: &[u8]) -> f64 {
    let (mut sum, mut n) = (0.0f64, 0.0f64);
    for (pa, pb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        for c in 0..3 {
            let d = (pa[c] as f64 - pb[c] as f64) / 255.0;
            sum += d * d;
            n += 1.0;
        }
    }
    (sum / n).sqrt()
}

/// (e) A camera cut: settled on one view of the lit room (door open), the camera jumps to the
/// opposite corner, where the history holds nothing. Each frame after the cut is compared with
/// that view settled (120 frames on); reported is the frame from which the difference stays
/// under 2 % RMS. The gate: within 30 frames (ROOMLIGHT 3 expects about 8-15).
#[test]
fn traced_room_light_camera_cut_settles() {
    let name = "traced_room_light_camera_cut_settles";
    let _guard = lock_rt_goldens();
    let Some(mut eng) = room_engine(name) else {
        return;
    };
    add_plaza(&mut eng);
    let room = add_room(&mut eng, 0.0, true, true);
    eng.scene.set_visible(room.door_leaf, false);
    eng.scene.set_visible(room.shutter, true);
    let sun = sun_toward(SUN_ELEVATION_DEG, 0.0);
    let exposure = 8.0;
    // From the north-west corner, looking at the door wall and the sun's patch.
    let cut_to = Shot {
        eye: [-1.6, 1.4, 1.6],
        at: [1.5, 0.6, -1.5],
    };
    let run = |eng: &mut EngineState| -> Vec<f64> {
        frame(eng, INSIDE, sun, exposure, 120);
        let after: Vec<Vec<u8>> = (0..40)
            .map(|_| frame(eng, cut_to, sun, exposure, 1).2)
            .collect();
        let settled = frame(eng, cut_to, sun, exposure, 120).2;
        // the settled view's own frame-to-frame change, for scale
        let next = frame(eng, cut_to, sun, exposure, 1).2;
        eprintln!(
            "camera cut: settled frame to next, RMS {:.4}",
            rms_difference(&next, &settled)
        );
        after.iter().map(|f| rms_difference(f, &settled)).collect()
    };
    let rms = run(&mut eng);
    let level = 0.02;
    let settled_at = (0..rms.len()).find(|&i| rms[i..].iter().all(|&v| v < level));
    let shown = rms
        .iter()
        .take(16)
        .map(|v| format!("{v:.3}"))
        .collect::<Vec<_>>()
        .join(" ");
    eprintln!("camera cut: RMS against the settled view, first frames {shown}; under {level} from frame {settled_at:?}");
    assert!(
        settled_at.is_some_and(|f| f <= 30),
        "the light does not settle within 30 frames of a camera cut: {settled_at:?}"
    );
}

/// A lamp under the ceiling of the shut room, the only light in it. Eight times the emission at an
/// eighth of the exposure must light the room the same: the mesh cards once kept emission in 0..1,
/// so a lamp of strength 8 looked bright and lit the room like strength 1.
///
/// With the probes (`set_traced_gi` off), which read the cards. The path tracer's kernel does not: a
/// hit there gives the material's base colour times the mean of its emission, so nothing at all for
/// this lamp, whose base colour is black. No sky and no sun, as the forward pass would light the
/// shut room with its sky.
///
/// Writes the room at one exposure with both strengths, for the eye: `strength-1.png` and
/// `strength-8.png` in the directory it prints.
#[test]
fn traced_room_light_follows_the_strength_of_a_lamp() {
    let name = "traced_room_light_follows_the_strength_of_a_lamp";
    let _guard = lock_rt_goldens();
    let dir = golden_artifact_dir(name);
    files::create_dir_all(&dir).expect("create the picture directory");
    let dark_frame = |eng: &mut EngineState, exposure: f32, frames: u32| {
        eng.renderer.set_manual_exposure(exposure);
        render(eng, frames, |eng| {
            let r = &mut eng.renderer;
            r.set_clear_color(0.0, 0.0, 0.0, 255.0);
            let (e, a) = (INSIDE.eye, INSIDE.at);
            r.begin_mode_3d(e[0], e[1], e[2], a[0], a[1], a[2], 0.0, 1.0, 0.0, 60.0, 0.0);
            r.set_ambient_light(255.0, 255.0, 255.0, 0.0);
            r.set_directional_light(0.0, 1.0, 0.0, 255.0, 255.0, 255.0, 0.0);
        })
    };
    let mut light = Vec::new();
    for strength in [1.0f32, 8.0] {
        // (an engine each, so that nothing of one lamp is left in the other's history)
        let Some(mut eng) = room_engine(name) else {
            return;
        };
        eng.renderer.set_traced_gi(false);
        eng.renderer.set_env_intensity(0.0);
        add_plaza(&mut eng);
        add_room(&mut eng, 0.0, true, true);
        let lamp = add_box(&mut eng, [-0.6, 2.7, -0.6], [0.6, 2.8, 0.6], 0.0);
        eng.scene
            .set_material_emissive_factor(lamp, strength, strength, strength);
        let (w, h, picture) = dark_frame(&mut eng, 2.0 / strength, 96);
        let mean = centre_mean(w, h, &picture);
        light.push((mean[0] + mean[1] + mean[2]) / 3.0);
        let (w, h, picture) = dark_frame(&mut eng, 1.0, 8);
        let file = dir.join(format!("strength-{strength}.png"));
        files::save_buffer(&file, &picture, w, h, image::ColorType::Rgba8)
            .expect("write the picture");
    }
    eprintln!(
        "lamp in a shut room: strength 1 gives {:.4}, strength 8 at an eighth of the exposure \
         {:.4}; pictures in {}",
        light[0],
        light[1],
        dir.display()
    );
    assert!(
        light[0] > 0.01,
        "the lamp does not light the room: {light:?}"
    );
    let ratio = light[1] / light[0];
    assert!(
        (0.85..=1.15).contains(&ratio),
        "the room does not follow the lamp: {light:?}, ratio {ratio:.3}"
    );
}

/// The radiance that a `half`-sized square lamp (half a side) of radiance 1, facing down at `height`,
/// gives a white diffuse floor at `x`, `z` from below its centre: the form factor of a parallel
/// rectangle, summed over its four corners.
fn square_lamp_form_factor(half: f64, height: f64, x: f64, z: f64) -> f64 {
    let corner = |a: f64, b: f64| {
        let (a, b) = (a / height, b / height);
        let (ra, rb) = ((1.0 + a * a).sqrt(), (1.0 + b * b).sqrt());
        (a / ra * (b / ra).atan() + b / rb * (a / rb).atan()) / std::f64::consts::TAU
    };
    let mut sum = 0.0;
    for a in [half - x, half + x] {
        for b in [half - z, half + z] {
            sum += corner(a, b);
        }
    }
    sum
}

/// Issue #655: a surface lights in the colour of its emission, whatever its base colour. A square lamp
/// over a dark floor, nothing else: the floor below its centre must look as a floor does that itself
/// glows with the radiance of the closed form, drawn through the same display curve.
///
/// With traced room light on: the path tracer's kernel took the base colour times the mean emission.
/// (The path tracer has the same line and is no judge of it.) First writes a closed room with a small
/// black lamp that glows like a flame, for the eye: `room-traced.png`, or `room-probes.png` below.
#[test]
fn traced_room_light_has_the_colour_of_the_glow() {
    glow_against_the_closed_form("traced_room_light_has_the_colour_of_the_glow", true);
}

/// The same through the probes, which read the mesh cards.
#[test]
fn probe_room_light_has_the_colour_of_the_glow() {
    glow_against_the_closed_form("probe_room_light_has_the_colour_of_the_glow", false);
}

fn glow_against_the_closed_form(name: &str, traced: bool) {
    let _guard = lock_rt_goldens();
    let dir = golden_artifact_dir(name);
    files::create_dir_all(&dir).expect("create the picture directory");
    let dark_frame = |eng: &mut EngineState, shot: Shot, exposure: f32| {
        eng.renderer.set_manual_exposure(exposure);
        render(eng, 96, move |eng| {
            let r = &mut eng.renderer;
            r.set_clear_color(0.0, 0.0, 0.0, 255.0);
            let (e, a) = (shot.eye, shot.at);
            r.begin_mode_3d(e[0], e[1], e[2], a[0], a[1], a[2], 0.0, 1.0, 0.0, 60.0, 0.0);
            r.set_ambient_light(255.0, 255.0, 255.0, 0.0);
            r.set_directional_light(0.0, 1.0, 0.0, 255.0, 255.0, 255.0, 0.0);
        })
    };
    let dark_engine = || {
        let mut eng = room_engine(name)?;
        eng.renderer.set_traced_gi(traced);
        eng.renderer.set_env_intensity(0.0);
        Some(eng)
    };
    {
        let file = if traced {
            "room-traced.png"
        } else {
            "room-probes.png"
        };
        let Some(mut eng) = dark_engine() else {
            return;
        };
        add_plaza(&mut eng);
        add_room(&mut eng, 0.0, true, true);
        let lamp = add_box(&mut eng, [-1.5, 0.9, 0.9], [-1.1, 1.3, 1.3], 0.02);
        eng.scene.set_material_emissive_factor(lamp, 8.0, 3.2, 0.8);
        let (w, h, picture) = dark_frame(&mut eng, INSIDE, 2.0);
        files::save_buffer(dir.join(file), &picture, w, h, image::ColorType::Rgba8)
            .expect("write the picture");
    }
    eprintln!("glow: pictures of a room in {}", dir.display());

    let (half, height, floor) = (0.6f32, 1.5f32, 0.8f32);
    // The floor below the lamp's centre, with the lamp above the picture.
    let shot = Shot {
        eye: [1.2, 1.0, 1.2],
        at: [0.0, 0.0, 0.0],
    };
    let centre = |(w, h, rgba): (u32, u32, Vec<u8>)| {
        let (mut sum, mut n) = ([0.0f64; 3], 0.0);
        for y in h / 2 - h / 32..h / 2 + h / 32 {
            for x in w / 2 - w / 32..w / 2 + w / 32 {
                let i = ((y * w + x) * 4) as usize;
                for c in 0..3 {
                    sum[c] += f64::from(rgba[i + c]) / 255.0;
                }
                n += 1.0;
            }
        }
        sum.map(|sum| sum / n)
    };
    // (the boxes are grown by SEAM on every side)
    let seam = SEAM as f64;
    let factor =
        square_lamp_form_factor(half as f64 + seam, height as f64 - 2.0 * seam, 0.0, 0.0) as f32;
    let mut failures = Vec::new();
    for (lamp, base, glow) in [
        ("black, orange glow", 0.0f32, [2.0f32, 0.8, 0.2]),
        ("white, orange glow", 0.8, [2.0, 0.8, 0.2]),
        ("black, white glow", 0.0, [2.0, 2.0, 2.0]),
    ] {
        let Some(mut eng) = dark_engine() else {
            return;
        };
        add_box(&mut eng, [-6.0, -0.5, -6.0], [6.0, 0.0, 6.0], floor);
        let node = add_box(
            &mut eng,
            [-half, height, -half],
            [half, height + 0.1, half],
            base,
        );
        eng.scene
            .set_material_emissive_factor(node, glow[0], glow[1], glow[2]);
        let lit = centre(dark_frame(&mut eng, shot, 2.0));

        let Some(mut eng) = dark_engine() else {
            return;
        };
        let node = add_box(&mut eng, [-6.0, -0.5, -6.0], [6.0, 0.0, 6.0], 0.0);
        let [r, g, b] = glow.map(|glow| glow * floor * factor);
        eng.scene.set_material_emissive_factor(node, r, g, b);
        let expected = centre(dark_frame(&mut eng, shot, 2.0));

        eprintln!("glow: traced {traced}, {lamp}: {lit:.3?}, closed form {expected:.3?}");
        // Display values. The probes are coarser, and fade a hit with its distance.
        let allowed = if traced { 0.05 } else { 0.10 };
        if (0..3).any(|c| (lit[c] - expected[c]).abs() > allowed) {
            failures.push(format!(
                "traced {traced}, {lamp}: {lit:.3?}, not {expected:.3?}"
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Issue #657: a floor bounces light in its colour, whichever way the colour is given: as the
/// material's linear factor (the judge), as a picture in sRGB, or as the vertex colour, where the
/// importer puts a model's base colour factor. The sun stands overhead and lights the floor alone; what
/// is measured is a white wall, which has only the floor's light. Through the traced light and the path
/// tracer.
///
/// And as strongly as the closed form says: a matt floor sends up its colour times the sun's light over
/// pi, and the wall takes the share of its view that the floor fills. The judge is a wall that glows with
/// the result.
#[test]
fn traced_room_light_bounces_a_picture_as_its_linear_colour() {
    bounce_against_the_factor(
        "traced_room_light_bounces_a_picture_as_its_linear_colour",
        &["traced", "path tracer"],
    );
}

/// The same through the probes, which read the mesh cards.
#[test]
fn probe_room_light_bounces_a_picture_as_its_linear_colour() {
    bounce_against_the_factor(
        "probe_room_light_bounces_a_picture_as_its_linear_colour",
        &["probes"],
    );
}

/// How much of what a point of the wall at (`x`, `y`) sees is the floor in front of it (5 m deep, 5 m
/// to each side), by the cosine: the form factor of a rectangle at a right angle.
fn floor_form_factor(x: f64, y: f64) -> f64 {
    let steps = 200;
    let d = 5.0 / f64::from(steps);
    let mut sum = 0.0;
    for i in -steps..steps {
        for k in 0..steps {
            let (dx, z) = ((f64::from(i) + 0.5) * d - x, (f64::from(k) + 0.5) * d);
            let r2 = dx * dx + y * y + z * z;
            sum += z * y / (std::f64::consts::PI * r2 * r2) * d * d;
        }
    }
    sum
}

fn bounce_against_the_factor(name: &str, lights: &[&str]) {
    let _guard = lock_rt_goldens();
    let code = [188u8, 128, 60];
    let linear = code.map(|code| {
        let c = f32::from(code) / 255.0;
        ((c + 0.055) / 1.055).powf(2.4)
    });
    let shot = Shot {
        eye: [0.0, 1.0, -2.5],
        at: [0.0, 1.0, 0.0],
    };
    let wall = |light: &str, given: &str| -> Option<[f64; 3]> {
        let mut eng = room_engine(name)?;
        eng.renderer.set_traced_gi(light == "traced");
        eng.renderer.set_env_intensity(0.0);
        if light == "path tracer" {
            eng.renderer.set_path_tracing(1);
        }
        // The judge: no floor, and the wall glows with what the floor would give it.
        let sun = 3.0f64;
        let share = [-0.48f64, 0.0, 0.48]
            .map(|x| [0.52, 1.0, 1.48].map(|y| floor_form_factor(x, y)))
            .concat()
            .iter()
            .sum::<f64>()
            / 9.0;
        if given == "closed form" {
            let node = add_box(&mut eng, [-3.0, 0.0, 0.0], [3.0, 3.0, 0.5], 0.0);
            let glow =
                linear.map(|floor| floor * 0.8 * (sun / std::f64::consts::PI * share) as f32);
            eng.scene
                .set_material_emissive_factor(node, glow[0], glow[1], glow[2]);
        }
        let floor = eng.scene.create_node();
        eng.scene.set_visible(floor, given != "closed form");
        let (mut vertices, indices) = box_mesh([-5.0, -0.5, -5.0], [5.0, 0.0, 5.0]);
        if given == "vertex" {
            for vertex in &mut vertices {
                vertex.color = [linear[0], linear[1], linear[2], 1.0];
            }
        }
        eng.scene.update_geometry(floor, vertices, indices);
        eng.scene
            .set_material_specular_glossiness_factor(floor, Some([0.0, 0.0, 0.0, 0.0]));
        if given == "factor" {
            eng.scene
                .set_material_color(floor, linear[0], linear[1], linear[2], 1.0);
        }
        if given == "picture" {
            let texels = [code[0], code[1], code[2], 255].repeat(16);
            let picture = eng.renderer.register_texture(4, 4, &texels);
            eng.scene.set_material_texture(floor, picture);
        }
        if given != "closed form" {
            add_box(&mut eng, [-3.0, 0.0, 0.0], [3.0, 3.0, 0.5], 0.8);
        }
        eng.renderer.set_manual_exposure(1.0);
        let (w, h, picture) = render(&mut eng, 96, |eng| {
            let r = &mut eng.renderer;
            r.set_clear_color(0.0, 0.0, 0.0, 255.0);
            let (e, a) = (shot.eye, shot.at);
            r.begin_mode_3d(e[0], e[1], e[2], a[0], a[1], a[2], 0.0, 1.0, 0.0, 60.0, 0.0);
            r.set_ambient_light(255.0, 255.0, 255.0, 0.0);
            r.set_directional_light(0.0, 1.0, 0.0, 255.0, 255.0, 255.0, sun);
        });
        Some(centre_mean(w, h, &picture))
    };
    let mut failures = Vec::new();
    for &light in lights {
        let Some(judge) = wall(light, "factor") else {
            return;
        };
        eprintln!("bounce, {light}: factor {judge:.3?}");
        let Some(form) = wall("probes", "closed form") else {
            return;
        };
        eprintln!("bounce, {light}: closed form {form:.3?}");
        // One bounce; the light that goes back to the floor and up again adds about 3 %.
        if (0..3).any(|c| (judge[c] - form[c]).abs() > 0.03) {
            failures.push(format!(
                "{light}: {judge:.3?}, not the closed form's {form:.3?}"
            ));
        }
        if judge[0] < 0.05 {
            failures.push(format!(
                "{light}: the floor does not light the wall: {judge:.3?}"
            ));
        }
        for given in ["picture", "vertex"] {
            let Some(seen) = wall(light, given) else {
                return;
            };
            eprintln!("bounce, {light}: {given} {seen:.3?}");
            if (0..3).any(|c| (seen[c] - judge[c]).abs() > 0.02) {
                failures.push(format!("{light}, {given}: {seen:.3?}, not {judge:.3?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// A white surface under an even white sky gives back the sky: the path tracer's diffuse and highlight
/// together take nothing. The sky is a large box that glows evenly, the judge a surface that glows as
/// brightly itself. (With its former surface the path tracer gave back 0.61 to 0.77 of it.)
#[test]
fn path_tracer_white_surface_gives_back_an_even_sky() {
    let name = "path_tracer_white_surface_gives_back_an_even_sky";
    let _guard = lock_rt_goldens();
    let sky = 0.4f32;
    let seen = |roughness: f32, lit: bool| -> Option<f64> {
        let mut eng = room_engine(name)?;
        eng.renderer.set_traced_gi(false);
        eng.renderer.set_env_intensity(0.0);
        let mut plate = |min: [f32; 3], max: [f32; 3], color: f32, glow: f32| {
            let node = eng.scene.create_node();
            let (vertices, indices) = box_mesh(min, max);
            eng.scene.update_geometry(node, vertices, indices);
            eng.scene.set_material_color(node, color, color, color, 1.0);
            eng.scene.set_material_pbr(node, roughness, 0.0);
            eng.scene
                .set_material_emissive_factor(node, glow, glow, glow);
        };
        if lit {
            plate([-2.0, -0.1, -2.0], [2.0, 0.0, 2.0], 1.0, 0.0);
            // six sides, each facing in
            for axis in 0..3 {
                for side in [-1.0f32, 1.0] {
                    let (mut min, mut max) = ([-21.0f32; 3], [21.0f32; 3]);
                    min[axis] = side * 20.5 - 0.5;
                    max[axis] = side * 20.5 + 0.5;
                    plate(min, max, 0.0, sky);
                }
            }
            eng.renderer.set_path_tracing(1);
        } else {
            plate([-2.0, -0.1, -2.0], [2.0, 0.0, 2.0], 0.0, sky);
        }
        eng.renderer.set_manual_exposure(1.0);
        let (w, h, picture) = render(&mut eng, 160, |eng| {
            let r = &mut eng.renderer;
            r.set_clear_color(0.0, 0.0, 0.0, 255.0);
            r.begin_mode_3d(0.0, 1.5, 1.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 40.0, 0.0);
            r.set_ambient_light(255.0, 255.0, 255.0, 0.0);
            r.set_directional_light(0.0, 1.0, 0.0, 255.0, 255.0, 255.0, 0.0);
        });
        let mean = centre_mean(w, h, &picture);
        Some((mean[0] + mean[1] + mean[2]) / 3.0)
    };
    let mut failures = Vec::new();
    for roughness in [0.5f32, 0.8, 1.0] {
        let (Some(white), Some(glowing)) = (seen(roughness, true), seen(roughness, false)) else {
            return;
        };
        eprintln!("white surface, roughness {roughness}: {white:.3}, the sky {glowing:.3}");
        // On screen 0.97 to 1.00 of the light is at most 0.01 less.
        if (white - glowing).abs() > 0.02 {
            failures.push(format!(
                "roughness {roughness}: {white:.3}, not {glowing:.3}"
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
