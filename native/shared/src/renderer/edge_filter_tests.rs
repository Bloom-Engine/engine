//! The edge filter of scene compose: which switch decides it, and that it leaves the sky's edge
//! alone. The pictures: a dark tower against a bright sky, in haze, with a pale step before it, so
//! that the tower's outline is the sky's edge and the step's is an edge between two surfaces.

use super::EdgeFilter;
use crate::engine::EngineState;
use crate::gpu;
use crate::renderer::Renderer;

const SIZE: usize = 192;

#[test]
fn unset_it_follows_the_cutout_reconstruction_and_set_it_decides() {
    let mut filter = EdgeFilter::default();
    assert_eq!([false, true].map(|cutout| filter.on(cutout)), [false, true]);
    assert!(filter.set(0.0));
    assert_eq!([false, true].map(|cutout| filter.on(cutout)), [false; 2]);
    assert!(filter.set(1.0));
    assert_eq!([false, true].map(|cutout| filter.on(cutout)), [true; 2]);
    // No mode: the last one stays.
    for none in [2.0, 0.5, -2.0, f64::NAN, f64::INFINITY] {
        assert!(!filter.set(none), "{none}");
        assert_eq!([false, true].map(|cutout| filter.on(cutout)), [true; 2]);
    }
    assert!(filter.set(-1.0));
    assert_eq!([false, true].map(|cutout| filter.on(cutout)), [false, true]);
}

/// The filter's own arithmetic, as in the shader: the weight of a neighbour at depth `adjacent`.
fn weight(z: f32, adjacent: f32) -> f32 {
    const SKY_DEPTH: f32 = 0.99999994;
    if (z >= SKY_DEPTH) != (adjacent >= SKY_DEPTH) {
        return 0.0;
    }
    let separation = (z - adjacent).abs() / (1.0 - z.min(adjacent)).max(0.00001);
    let t = ((separation - 0.015) / (0.12 - 0.015)).clamp(0.0, 1.0);
    0.62 * t * t * (3.0 - 2.0 * t)
}

#[test]
fn the_sky_is_mixed_with_nothing_and_surfaces_are_as_before() {
    let shader = crate::renderer::SCENE_COMPOSE_SHADER_WGSL;
    for line in [
        "let separation = abs(z-adjacent) / max(0.00001, 1.0-min(z,adjacent));",
        "let sky_edge = (z >= SKY_DEPTH) != (adjacent >= SKY_DEPTH);",
        "let w = select(0.62*smoothstep(0.015,0.12,separation), 0.0, sky_edge);",
    ] {
        assert!(shader.contains(line), "not in the shader: {line}");
    }
    // A wall 40 m away and one 20 m away, near plane 0.1 m, far plane 1000 m.
    let depth = |z: f32| 1000.0 * (z - 0.1) / (z * (1000.0 - 0.1));
    let (near, far, sky) = (depth(20.0), depth(40.0), 1.0);
    assert_eq!([weight(sky, far), weight(far, sky)], [0.0; 2]);
    assert_eq!([weight(near, far), weight(far, near)], [0.62; 2]);
    assert_eq!([weight(sky, sky), weight(far, far)], [0.0; 2]);
}

/// The composite's occlusion (the shader is not run here: only its text and its validity).
#[test]
fn the_sky_takes_no_occlusion_and_the_shaders_validate() {
    let composite = crate::renderer::COMPOSITE_SHADER_WGSL;
    assert!(composite.contains("if (d0 >= 0.99999994) { return vec2<f32>(1.0); }"));
    for (name, source) in [
        ("compose", crate::renderer::SCENE_COMPOSE_SHADER_WGSL),
        ("composite", composite),
    ] {
        let module = gpu::naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(source)));
        gpu::naga::valid::Validator::new(
            gpu::naga::valid::ValidationFlags::all(),
            gpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{name}: {e:?}"));
    }
}

/// An engine without the effects that reach over an edge or gather over frames.
fn engine() -> Option<EngineState> {
    let instance = gpu::Instance::new(crate::gpu_env::descriptor());
    let adapter = crate::test_device::found(
        "edge filter: no adapter",
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default())).ok(),
    )?;
    let (device, queue) = crate::test_device::found(
        "edge filter: no device",
        pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok(),
    )?;
    let size = SIZE as u32;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, size, size));
    let r = &mut eng.renderer;
    r.set_auto_exposure(false);
    r.set_manual_exposure(1.0);
    r.set_ssao_enabled(false);
    r.set_ssr_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_bloom_enabled(false);
    r.set_shadows_enabled(false);
    r.set_sharpen_strength(0.0);
    r.set_platform_upscaler(false);
    r.set_taa_enabled(false);
    r.set_render_scale(1.0);
    // Bilinear: an output pixel reads the rendered pixels less than one away and no others.
    r.set_upscale_mode(0);
    r.set_camera_clip_planes(0.1, 1000.0);
    r.set_fog_color(0.7, 0.75, 0.8);
    r.set_fog_height_falloff(0.0, 0.0);
    r.set_fog_density(0.02);
    Some(eng)
}

/// The scene, or its sky alone.
fn picture(eng: &mut EngineState, tower: bool) -> Vec<u8> {
    let mut shot = None;
    // (the first frame after a change may still build its pipelines)
    for last in [false, true] {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.set_clear_color(200.0, 215.0, 235.0, 255.0);
        r.begin_mode_3d(0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 45.0, 0.0);
        r.set_ambient_light(200.0, 210.0, 230.0, 0.5);
        r.set_directional_light(0.3, 0.6, 0.7, 255.0, 250.0, 240.0, 1.5);
        if tower {
            // 70 pixels wide and high about the centre, and 35 by 18 below it, inside the first.
            r.draw_cube(0.0, 0.0, -40.0, 12.0, 12.0, 0.5, 10.0, 10.0, 10.0, 255.0);
            r.draw_cube(0.0, -2.0, -20.0, 3.0, 1.5, 0.5, 220.0, 215.0, 205.0, 255.0);
        } else {
            // Behind the camera, so that the frame is a 3D one like the others.
            r.draw_cube(0.0, 0.0, 40.0, 1.0, 1.0, 1.0, 10.0, 10.0, 10.0, 255.0);
        }
        r.end_mode_3d();
        r.screenshot_requested = last;
        eng.end_frame();
        shot = eng.renderer.screenshot_data.take().or(shot);
    }
    let (w, h, pixels) = shot.expect("a picture");
    assert_eq!((w as usize, h as usize), (SIZE, SIZE));
    pixels
}

/// The pixels (by index) of `a` that differ from `b` by more than `by(b's value)` in a channel.
fn differing(a: &[u8], b: &[u8], by: impl Fn(u8) -> f32) -> Vec<usize> {
    a.chunks_exact(4)
        .zip(b.chunks_exact(4))
        .enumerate()
        .filter(|(_, (p, q))| (0..3).any(|c| f32::from(p[c].abs_diff(q[c])) > by(q[c])))
        .map(|(i, _)| i)
        .collect()
}

/// With the filter on, no pixel that shows nothing but sky without it takes any of the tower.
/// Below a render scale of 1 those are the pixels one rendered pixel and more from its edge.
#[test]
fn no_rim_stands_round_a_tower_against_the_sky() {
    let Some(mut eng) = engine() else {
        return;
    };
    for scale in [1.0, 0.67] {
        eng.renderer.set_render_scale(scale);
        eng.renderer.set_cutout_reconstruction(true);
        let sky = picture(&mut eng, false);
        assert!(sky.chunks_exact(4).all(|p| p[..3].iter().all(|&c| c > 100)));
        assert!(eng.renderer.set_scene_edge_filter(0.0));
        let bare = picture(&mut eng, true);
        assert!(eng.renderer.set_scene_edge_filter(-1.0));
        let filtered = picture(&mut eng, true);
        eng.renderer.set_fog_density(0.0);
        let clear = picture(&mut eng, true);
        eng.renderer.set_fog_density(0.02);

        // The tower stands in the picture, and in haze.
        let tower = differing(&bare, &sky, |_| 1.0);
        assert!(
            (4000..7500).contains(&tower.len()),
            "scale {scale}: {} pixels of tower",
            tower.len()
        );
        let hazed = differing(&filtered, &clear, |_| 8.0).len();
        assert!(
            hazed > 3000,
            "scale {scale}: haze on {hazed} pixels of tower"
        );
        // The filter runs: it softens the step's outline before the tower ...
        let softened = differing(&filtered, &bare, |_| 4.0);
        assert!(
            softened.len() > 50,
            "scale {scale}: the filter changed {} pixels",
            softened.len()
        );
        // ... and nothing else, on neither side of the tower's edge.
        let step = |i: usize| (70..122).contains(&(i % SIZE)) && (104..135).contains(&(i / SIZE));
        let stray = softened.iter().filter(|&&i| !step(i)).count();
        assert_eq!(stray, 0, "scale {scale}: changed away from the step");

        let rim = differing(&filtered, &sky, |c| 0.02 * f32::from(c));
        let rim = rim
            .iter()
            .filter(|&&i| tower.binary_search(&i).is_err())
            .count();
        eprintln!(
            "scale {scale}: {} pixels of tower, {} softened, {rim} of sky off by over 2 %",
            tower.len(),
            softened.len()
        );
        assert_eq!(rim, 0, "scale {scale}: a rim in the sky");
    }
}

/// Unset, the filter comes and goes with `set_cutout_reconstruction`; set, it is on or off
/// whatever that says.
#[test]
fn the_filter_has_a_switch_of_its_own() {
    let Some(mut eng) = engine() else {
        return;
    };
    let apart = |a: &[u8], b: &[u8]| differing(a, b, |_| 2.0).len();
    // Before the setter is ever called.
    let without = picture(&mut eng, true);
    eng.renderer.set_cutout_reconstruction(true);
    let with = picture(&mut eng, true);
    let softened = differing(&with, &without, |_| 4.0).len();
    assert!(softened > 50, "the filter changed {softened} pixels");

    assert!(eng.renderer.set_scene_edge_filter(0.0));
    let off = picture(&mut eng, true);
    assert_eq!(apart(&off, &without), 0, "0 is not off");
    assert!(eng.renderer.set_scene_edge_filter(1.0));
    let on = picture(&mut eng, true);
    assert_eq!(apart(&on, &with), 0, "1 is not the filter as it was");
    eng.renderer.set_cutout_reconstruction(false);
    let alone = picture(&mut eng, true);
    assert_eq!(apart(&alone, &with), 0, "1 needs the cutouts' switch");
    // No mode: the filter stays on.
    assert!(!eng.renderer.set_scene_edge_filter(3.0));
    let kept = picture(&mut eng, true);
    assert_eq!(apart(&kept, &with), 0, "a value that is no mode changed it");
    assert!(eng.renderer.set_scene_edge_filter(-1.0));
    let again = picture(&mut eng, true);
    assert_eq!(apart(&again, &without), 0, "-1 does not follow again");
}
