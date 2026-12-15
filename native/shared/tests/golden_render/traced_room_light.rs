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
