//! The mip bias (`shadow_cascade_splits.w`: log2 of the render scale below native, and
//! `set_temporal_mip_bias` while TAA runs) reaches the scene shader whether or not the sun's shadow
//! pass runs: it was written by that pass alone, and a scene without sun shadows was textured at
//! the reduced scale's coarser mips.

use crate::gpu;
use crate::renderer::Renderer;

fn renderer() -> Option<Renderer> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::all(),
        ..crate::gpu_env::descriptor()
    });
    let adapter = crate::test_device::found(
        "mip bias: no adapter",
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default())).ok(),
    )?;
    let (device, queue) = crate::test_device::found(
        "mip bias: no device",
        pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok(),
    )?;
    Some(Renderer::new_headless(device, queue, 160, 90))
}

#[test]
fn the_mip_bias_does_not_need_the_shadow_pass() {
    let Some(mut r) = renderer() else {
        return;
    };
    for (scale, shadows) in [(0.75, false), (0.75, true), (0.5, false), (1.0, false)] {
        r.set_shadows_enabled(shadows);
        r.set_render_scale(scale);
        r.begin_frame_at(0.0);
        r.begin_mode_3d(0.0, 2.0, 6.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 50.0, 0.0);
        let bias = r.lighting_uniforms.shadow_cascade_splits[3];
        let want = if scale < 0.999 { scale.log2() } else { 0.0 };
        assert!(
            (bias - want).abs() < 1e-6,
            "at render scale {scale}, shadows {shadows}: mip bias {bias}, {want} wanted"
        );
    }
}

#[test]
fn the_offset_acts_only_while_a_temporal_resolve_runs() {
    let Some(mut r) = renderer() else {
        return;
    };
    let bias = |r: &mut Renderer, scale: f32, taa: bool| {
        r.set_render_scale(scale);
        r.set_taa_enabled(taa);
        r.begin_frame_at(0.0);
        r.begin_mode_3d(0.0, 2.0, 6.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 50.0, 0.0);
        r.lighting_uniforms.shadow_cascade_splits[3]
    };
    assert_eq!(bias(&mut r, 0.5, true), -1.0, "no offset unless one is set");
    assert!(r.set_temporal_mip_bias(-1.0));
    assert_eq!(bias(&mut r, 0.5, true), -2.0);
    assert_eq!(bias(&mut r, 1.0, true), -1.0);
    assert_eq!(bias(&mut r, 0.5, false), -1.0);
    assert_eq!(bias(&mut r, 1.0, false), 0.0);
    // Refused, so -1 stays; then clamped.
    assert!(!r.set_temporal_mip_bias(f64::INFINITY));
    assert_eq!(bias(&mut r, 0.5, true), -2.0);
    assert!(r.set_temporal_mip_bias(-9.0));
    assert_eq!(bias(&mut r, 0.5, true), -3.0);
}
