use crate::{engine::EngineState, gpu, renderer::Renderer};

const W: u32 = 1024;
const H: u32 = 640;

fn engine() -> Option<EngineState> {
    let instance = gpu::Instance::new(crate::gpu_env::descriptor());
    let adapter = crate::test_device::found(
        "GTAO: no adapter",
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default())).ok(),
    )?;
    let (device, queue) = crate::test_device::found(
        "GTAO: no device",
        pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok(),
    )?;
    let mut r = Renderer::new_headless(device, queue, W, H);
    r.set_auto_exposure(false);
    r.set_shadows_enabled(false);
    r.set_ssr_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_bloom_enabled(false);
    r.set_aerial_perspective_strength(0.);
    Some(EngineState::new(r))
}

fn plane_material(e: &mut EngineState) -> crate::renderer::material_system::MaterialHandle {
    let h = e.models.gen_mesh_cube(60., 40., 0.1);
    let mesh = (*e.models.get(h).unwrap().meshes[0]).clone();
    assert!(e.renderer.cache_model_if_static(2, &[mesh]));
    // Mark the face as indirectly lit so the composite applies AO without a shadow map.
    e.renderer
        .compile_material(
            r#"
#include "material_abi.wgsl"
@vertex fn vs_main(v: VertexInput) -> @builtin(position) vec4<f32> {
    return draw.mvp * vec4<f32>(v.position, 1.0);
}
@fragment fn fs_main() -> OpaqueOut {
    var out: OpaqueOut;
    out.hdr = vec4<f32>(0.19, 0.21, 0.23, 1.0);
    out.albedo = vec4<f32>(0.5, 0.5, 0.5, 1.0);
    return out;
}
"#,
        )
        .unwrap()
}

#[derive(Debug)]
struct Face {
    peak: f64,
    rms: f64,
    mean: f64,
}

fn measure(rgba: &[u8]) -> Face {
    // Stay clear of edges. Averaging down each column isolates vertical stripes.
    let columns: Vec<f64> = (W / 4..3 * W / 4)
        .map(|x| {
            (H / 4..3 * H / 4)
                .map(|y| {
                    let p = &rgba[((y * W + x) * 4) as usize..];
                    0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64
                })
                .sum::<f64>()
                / (H / 2) as f64
        })
        .collect();
    // Subtract the local mean so a slow lighting gradient doesn't count as a stripe.
    let mut peak = 0.0_f64;
    let mut energy = 0.;
    for band in columns.windows(33) {
        let d = band[16] - band.iter().sum::<f64>() / 33.;
        peak = peak.max(d.abs());
        energy += d * d;
    }
    Face {
        peak,
        rms: (energy / (columns.len() - 32) as f64).sqrt(),
        mean: columns.iter().sum::<f64>() / columns.len() as f64,
    }
}

#[test]
fn open_slope_stays_unoccluded() {
    let Some(mut eng) = engine() else { return };
    let material = plane_material(&mut eng);
    let mut render = |enabled| {
        eng.renderer.set_ssao_enabled(enabled);
        eng.renderer.reset_temporal_history();
        let mut frames = Vec::new();
        for frame in 1..=64 {
            eng.begin_frame();
            let r = &mut eng.renderer;
            // Look obliquely across one wide face, with no nearby occluders.
            r.begin_mode_3d(5., 0., 2.5, 0., 0., 0., 0., 1., 0., 36., 0.);
            r.submit_material_draw(material, 2, 0, [0., 0., -0.05], 1., [1.; 4]);
            let capture = matches!(frame, 10 | 64);
            r.screenshot_requested = capture;
            eng.end_frame();
            if capture {
                let (w, h, rgba) = eng.renderer.screenshot_data.take().unwrap();
                assert_eq!((w, h), (W, H));
                frames.push(measure(&rgba));
            }
        }
        frames
    };
    let off = render(false);
    let on = render(true);
    assert!(eng.renderer.ssao_history_frame > 0);
    for ((floor, face), frame) in off.iter().zip(on).zip([10, 64]) {
        assert!(floor.mean > 40., "missing face: {floor:?}");
        assert!(
            face.peak <= floor.peak + 1.
                && face.rms <= floor.rms + 1.
                && face.mean >= floor.mean - 1.,
            "frame {frame}: {face:?}, SSAO off {floor:?}"
        );
    }
}
