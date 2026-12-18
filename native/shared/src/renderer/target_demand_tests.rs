//! Post-effect targets made on demand (target_demand.rs): 1x1 while their effect is off, their size
//! the frame it is switched on, and the picture of that frame the one a run that had the effect on
//! all along draws at the same frame. Every effect that carries history from frame to frame is off
//! (TAA, which is on by default, SSAO, SSR, SSGI, auto exposure), so that the two runs differ only
//! in the target that was made again; a still camera.

use crate::engine::EngineState;
use crate::gpu;
use crate::renderer::Renderer;

fn engine() -> Option<EngineState> {
    let what = "target_demand_tests.rs";
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::all(),
        ..crate::gpu_env::descriptor()
    });
    let adapter = crate::test_device::found(
        &format!("{what}: no adapter"),
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default())).ok(),
    )?;
    let (device, queue) = crate::test_device::found(
        &format!("{what}: no device"),
        pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
            label: Some("target_demand_test"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok(),
    )?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, 64, 64));
    let r = &mut eng.renderer;
    r.set_auto_exposure(false);
    r.set_taa_enabled(false);
    r.set_ssao_enabled(false);
    r.set_ssr_enabled(false);
    r.set_ssgi_enabled(false);
    Some(eng)
}

/// One frame of two cubes, one near and one far (so depth of field has something to blur).
fn frame(eng: &mut EngineState) -> Vec<u8> {
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.set_clear_color(40.0, 60.0, 90.0, 255.0);
    r.begin_mode_3d(0.0, 1.0, 6.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
    r.set_directional_light(0.3, -1.0, 0.2, 255.0, 250.0, 240.0, 2.0);
    r.draw_cube(-0.8, 0.0, 2.0, 1.0, 1.0, 1.0, 220.0, 120.0, 60.0, 255.0);
    r.draw_cube(1.5, 0.0, -6.0, 2.0, 2.0, 2.0, 60.0, 200.0, 90.0, 255.0);
    r.screenshot_requested = true;
    eng.end_frame();
    let (_, _, picture) = eng
        .renderer
        .screenshot_data
        .take()
        .expect("a headless picture");
    picture
}

fn differing(a: &[u8], b: &[u8]) -> usize {
    assert_eq!(a.len(), b.len());
    a.chunks_exact(4)
        .zip(b.chunks_exact(4))
        .filter(|(p, q)| p.iter().zip(q.iter()).any(|(x, y)| x.abs_diff(*y) > 4))
        .count()
}

fn size(t: &gpu::Texture) -> (u32, u32) {
    (t.width(), t.height())
}

fn dof_on(r: &mut Renderer, on: bool) {
    r.set_dof_enabled(on);
    r.set_dof_aperture(if on { 0.6 } else { 0.0 });
    r.set_dof_focus_distance(4.0);
}

#[test]
fn depth_of_field_makes_its_target_when_switched_on_and_draws_as_if_always_on() {
    let (Some(mut from_start), Some(mut later)) = (engine(), engine()) else {
        return;
    };
    dof_on(&mut from_start.renderer, true);
    frame(&mut from_start);
    frame(&mut from_start);
    let first = frame(&mut from_start);
    let full = size(&from_start.renderer.dof_rt_texture);
    assert!(full.0 > 1 && full.1 > 1, "on: {full:?}");

    for _ in 0..2 {
        frame(&mut later);
        assert_eq!(size(&later.renderer.dof_rt_texture), (1, 1), "off: 1x1");
    }
    dof_on(&mut later.renderer, true);
    let switched = frame(&mut later);
    assert_eq!(size(&later.renderer.dof_rt_texture), full);
    let pixels = first.len() / 4;
    let off = differing(&first, &switched);
    assert!(
        off <= pixels / 1000,
        "the frame depth of field came on differs in {off} pixels from one on from the start"
    );
    // and off again: given back
    dof_on(&mut later.renderer, false);
    frame(&mut later);
    assert_eq!(size(&later.renderer.dof_rt_texture), (1, 1));
}

#[test]
fn every_effect_target_is_1x1_while_off_and_its_size_once_on() {
    let Some(mut eng) = engine() else {
        return;
    };
    frame(&mut eng);
    let r = &eng.renderer;
    for (name, t) in [
        ("dof", &r.dof_rt_texture),
        ("motion blur", &r.motion_blur_rt_texture),
        ("sss", &r.sss_rt_texture),
        ("cas", &r.cas_rt_texture),
        ("taa", &r.taa_textures[0]),
        ("taa depth", &r.taa_depth_history_textures[0]),
    ] {
        assert_eq!(size(t), (1, 1), "{name} off");
    }
    let r = &mut eng.renderer;
    r.set_motion_blur_enabled(true);
    r.set_motion_blur_strength(1.0);
    r.set_sss_enabled(true);
    r.set_sss_strength(1.0);
    r.set_cas_strength(0.5);
    r.set_taa_enabled(true);
    frame(&mut eng);
    let r = &eng.renderer;
    for (name, t) in [
        ("motion blur", &r.motion_blur_rt_texture),
        ("sss", &r.sss_rt_texture),
        ("cas", &r.cas_rt_texture),
        ("taa", &r.taa_textures[1]),
        ("taa depth", &r.taa_depth_history_textures[1]),
    ] {
        let (w, h) = size(t);
        assert!(w > 1 && h > 1, "{name} on: {w}x{h}");
    }
}

#[test]
fn taa_switched_on_later_draws_like_a_run_with_its_history_started_again() {
    let (Some(mut from_start), Some(mut later)) = (engine(), engine()) else {
        return;
    };
    from_start.renderer.set_taa_enabled(true);
    frame(&mut from_start);
    frame(&mut from_start);
    // Its history started again with the frame the other run turns TAA on (the switch drops it).
    from_start.renderer.set_taa_enabled(false);
    from_start.renderer.set_taa_enabled(true);
    let first = frame(&mut from_start);
    for _ in 0..2 {
        frame(&mut later);
        assert_eq!(size(&later.renderer.taa_textures[0]), (1, 1), "off: 1x1");
    }
    later.renderer.set_taa_enabled(true);
    let switched = frame(&mut later);
    assert_eq!(
        size(&later.renderer.taa_textures[0]),
        size(&from_start.renderer.taa_textures[0])
    );
    let pixels = first.len() / 4;
    let off = differing(&first, &switched);
    assert!(
        off <= pixels / 1000,
        "the frame TAA came on differs in {off} pixels from one on from the start"
    );
}

/// The screen-space effects with history: SSAO, SSR, SSGI.
#[derive(Clone, Copy, Debug)]
enum Screen {
    Ssao,
    Ssr,
    Ssgi,
}

fn screen_on(r: &mut Renderer, effect: Screen, on: bool) {
    match effect {
        Screen::Ssao => r.set_ssao_enabled(on),
        Screen::Ssr => r.set_ssr_enabled(on),
        Screen::Ssgi => r.set_ssgi_enabled(on),
    }
}

fn screen_sizes(r: &Renderer, effect: Screen) -> Vec<(u32, u32)> {
    match effect {
        Screen::Ssao => vec![
            size(&r.ssao_rt_texture),
            size(&r.ssao_blur_rt_texture),
            size(&r.ssao_history_textures[1]),
        ],
        Screen::Ssr => vec![size(&r.ssr_rt_texture), size(&r.ssr_history_textures[1])],
        Screen::Ssgi => vec![
            size(&r.ssgi_rt_textures[1]),
            size(&r.probe_trace_tex),
            size(&r.probe_history_textures[1]),
        ],
    }
}

#[test]
fn screen_effect_targets_are_1x1_while_off_and_switched_on_draw_like_a_run_that_had_them_on() {
    for effect in [Screen::Ssao, Screen::Ssr, Screen::Ssgi] {
        let (Some(mut reference), Some(mut later)) = (engine(), engine()) else {
            return;
        };
        // The reference has the effect on all along; its history starts again (the switch's
        // own reset) at the frame the other run switches it on.
        screen_on(&mut reference.renderer, effect, true);
        frame(&mut reference);
        frame(&mut reference);
        screen_on(&mut reference.renderer, effect, false);
        screen_on(&mut reference.renderer, effect, true);
        let first = frame(&mut reference);
        for (w, h) in screen_sizes(&reference.renderer, effect) {
            assert!(w > 1 && h > 1, "{effect:?} on: {w}x{h}");
        }

        for _ in 0..2 {
            frame(&mut later);
            for at in screen_sizes(&later.renderer, effect) {
                assert_eq!(at, (1, 1), "{effect:?} off");
            }
        }
        screen_on(&mut later.renderer, effect, true);
        let switched = frame(&mut later);
        assert_eq!(
            screen_sizes(&later.renderer, effect),
            screen_sizes(&reference.renderer, effect)
        );
        let pixels = first.len() / 4;
        let off = differing(&first, &switched);
        assert!(
            off <= pixels / 1000,
            "{effect:?}: the frame it came on differs in {off} pixels from the reference"
        );
    }
}
