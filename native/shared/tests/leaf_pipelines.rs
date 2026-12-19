//! A cut-out material's draw takes the pipeline with a leaf's diffuse transmission compiled in
//! (`vertex_formats::LeafPipelines`, `override BLOOM_LEAF`); every other draw takes the plain one.
//! A green card lit only from behind: as a cut-out it lets the sun through (the leaf's
//! transmission), as an opaque material it stays as dark as its front's ambient.

use bloom_shared::engine::EngineState;
use bloom_shared::gpu;
use bloom_shared::models::{MaterialAlphaMode, MeshData};
use bloom_shared::renderer::{Renderer, Vertex3D};

/// `frames` frames drawn by `draw`; the last one's picture (width, height, bytes).
fn render(
    eng: &mut EngineState,
    frames: u32,
    mut draw: impl FnMut(&mut EngineState),
) -> (u32, u32, Vec<u8>) {
    let mut shot = None;
    for i in 0..frames {
        eng.begin_frame();
        draw(eng);
        eng.renderer.screenshot_requested = i + 1 == frames;
        eng.end_frame();
        if i + 1 == frames {
            shot = eng.renderer.screenshot_data.take();
        }
    }
    shot.expect("a headless picture")
}

const OPAQUE_CARD: u64 = 0x1EAF_0001;
const CUTOUT_CARD: u64 = 0x1EAF_0002;

fn cache_card(eng: &mut EngineState, handle: u64, alpha_mode: MaterialAlphaMode) {
    let corner = |x: f32, y: f32| Vertex3D {
        position: [x, y, 0.0],
        normal: [0.0, 0.0, 1.0],
        color: [0.3, 0.6, 0.2, 1.0],
        uv: [x * 0.5 + 0.5, y * 0.5 + 0.5],
        joints: [0.0; 4],
        weights: [0.0; 4],
        tangent: [1.0, 0.0, 0.0, 1.0],
    };
    let cutout = alpha_mode == MaterialAlphaMode::Mask;
    assert!(eng.renderer.cache_model_if_static(
        handle,
        &[MeshData {
            material_name: None,
            vertices: vec![
                corner(-1.0, -1.0),
                corner(1.0, -1.0),
                corner(1.0, 1.0),
                corner(-1.0, 1.0)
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
            alpha_mode,
            alpha_cutoff: if cutout { 0.5 } else { 0.0 },
            alpha_coverage_mips: false,
            double_sided: true,
            transmission: Default::default(),
            layered_pbr: Default::default(),
            texture_params: Default::default(),
            morph: None,
        }]
    ));
}

/// Mean brightness of the card in the middle of the picture.
fn card_brightness(eng: &mut EngineState, handle: u64) -> f64 {
    let (w, h, rgba) = render(eng, 8, |eng| {
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.02);
        // The sun behind the card: it lights only the far side.
        r.set_directional_light(0.0, 0.0, -1.0, 255.0, 255.0, 255.0, 3.0);
        r.draw_model_cached(handle, [0.0; 3], 1.0, [1.0; 4]);
    });
    let (w, h) = (w as usize, h as usize);
    let mut sum = 0.0;
    let mut n = 0usize;
    for y in h * 2 / 5..h * 3 / 5 {
        for x in w * 2 / 5..w * 3 / 5 {
            let p = &rgba[(y * w + x) * 4..(y * w + x) * 4 + 3];
            sum += (f64::from(p[0]) + f64::from(p[1]) + f64::from(p[2])) / 3.0;
            n += 1;
        }
    }
    sum / n.max(1) as f64
}

#[test]
fn a_cut_out_card_lets_the_sun_through_and_an_opaque_one_does_not() {
    let Some(mut eng) = engine_sized(256) else {
        eprintln!("skip: no GPU device");
        return;
    };
    eng.renderer.set_shadows_enabled(false);
    cache_card(&mut eng, OPAQUE_CARD, MaterialAlphaMode::Opaque);
    cache_card(&mut eng, CUTOUT_CARD, MaterialAlphaMode::Mask);
    let opaque = card_brightness(&mut eng, OPAQUE_CARD);
    let cutout = card_brightness(&mut eng, CUTOUT_CARD);
    eprintln!("card lit from behind: opaque {opaque:.1}, cut-out {cutout:.1}");
    assert!(
        cutout > opaque + 10.0,
        "the cut-out card did not let the sun through ({cutout:.1} against the opaque {opaque:.1}): \
         its draw did not take the leaf pipeline"
    );
}

/// The GPU-driven batches draw the leaves apart, with the leaf pipeline: 24 opaque cards on the
/// left of the picture and 24 cut-out cards on the right, enough draws for the batches
/// (`GPU_DRIVEN_MIN_DRAWS`), lit from behind. The cut-outs let the sun through.
#[test]
fn the_gpu_driven_batches_draw_their_leaves_with_the_leaf_pipeline() {
    let Some(mut eng) = engine_sized(256) else {
        eprintln!("skip: no GPU device");
        return;
    };
    eng.renderer.set_shadows_enabled(false);
    cache_card(&mut eng, OPAQUE_CARD, MaterialAlphaMode::Opaque);
    cache_card(&mut eng, CUTOUT_CARD, MaterialAlphaMode::Mask);
    let (w, h, rgba) = render(&mut eng, 8, |eng| {
        let r = &mut eng.renderer;
        r.set_clear_color(0.0, 0.0, 0.0, 255.0);
        r.begin_mode_3d(0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 60.0, 0.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.02);
        r.set_directional_light(0.0, 0.0, -1.0, 255.0, 255.0, 255.0, 3.0);
        for i in 0..24 {
            let y = (i / 4) as f32 * 0.9 - 2.25;
            let x = (i % 4) as f32 * 0.9 + 0.45;
            r.draw_model_cached(OPAQUE_CARD, [-x, y, 0.0], 0.4, [1.0; 4]);
            r.draw_model_cached(CUTOUT_CARD, [x, y, 0.0], 0.4, [1.0; 4]);
        }
    });
    let report = eng.renderer.renderer_capability_report_json();
    let submitted = report
        .split("\"gpu_driven\":")
        .nth(1)
        .and_then(|rest| rest.split("\"submitted\":").nth(1))
        .and_then(|rest| rest.split([',', '}']).next())
        .and_then(|n| n.trim().parse::<u32>().ok())
        .unwrap_or(0);
    if submitted < 32 {
        eprintln!("skip: the draws did not go through the GPU-driven batches ({submitted})");
        return;
    }
    let (w, h) = (w as usize, h as usize);
    let half = |left: bool| {
        let (mut sum, mut n) = (0.0f64, 0usize);
        for y in 0..h {
            for x in 0..w {
                if (x < w / 2) != left {
                    continue;
                }
                let p = &rgba[(y * w + x) * 4..(y * w + x) * 4 + 3];
                let v = (f64::from(p[0]) + f64::from(p[1]) + f64::from(p[2])) / 3.0;
                if v > 4.0 {
                    sum += v;
                    n += 1;
                }
            }
        }
        sum / n.max(1) as f64
    };
    let (opaque, cutout) = (half(true), half(false));
    eprintln!("{submitted} GPU-driven draws, lit from behind: opaque cards {opaque:.1}, cut-outs {cutout:.1}");
    assert!(
        cutout > opaque + 10.0,
        "the batched cut-outs did not let the sun through ({cutout:.1} against {opaque:.1})"
    );
}

/// What the leaf terms cost a cached model's draw that is no leaf: a wall filling a 2048 x 2048
/// frame, drawn opaque (the plain pipeline) and as a cut-out (the leaf twin; its alpha 1 never
/// discards), in alternating blocks of one run. A measurement: run it alone, by name.
#[test]
#[ignore = "a measurement: run it alone"]
fn measure_the_leaf_terms_on_a_wall() {
    let Some(mut eng) = engine_sized(2048) else {
        eprintln!("skip: no GPU device");
        return;
    };
    eng.renderer.set_shadows_enabled(false);
    cache_card(&mut eng, OPAQUE_CARD, MaterialAlphaMode::Opaque);
    cache_card(&mut eng, CUTOUT_CARD, MaterialAlphaMode::Mask);
    let block = |eng: &mut EngineState, handle: u64| -> f64 {
        eng.profiler.set_enabled(false);
        eng.profiler.set_enabled(true);
        for _ in 0..90 {
            eng.begin_frame();
            let r = &mut eng.renderer;
            r.set_clear_color(0.0, 0.0, 0.0, 255.0);
            r.begin_mode_3d(0.0, 0.0, 0.6, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 90.0, 0.0);
            r.set_ambient_light(255.0, 255.0, 255.0, 0.1);
            r.set_directional_light(0.3, -0.5, -0.8, 255.0, 255.0, 255.0, 1.0);
            r.draw_model_cached(handle, [0.0; 3], 1.0, [1.0; 4]);
            eng.end_frame();
        }
        let rows = eng.profiler.snapshot();
        rows.iter()
            .find_map(|(label, _, gpu)| (*label == "main_hdr_pass").then_some((*gpu)?))
            .unwrap_or(0.0)
            / 1000.0
    };
    block(&mut eng, OPAQUE_CARD);
    block(&mut eng, CUTOUT_CARD);
    let mut differences = Vec::new();
    for pair in 0..10 {
        let (plain, leaf) = if pair % 2 == 0 {
            let p = block(&mut eng, OPAQUE_CARD);
            (p, block(&mut eng, CUTOUT_CARD))
        } else {
            let l = block(&mut eng, CUTOUT_CARD);
            (block(&mut eng, OPAQUE_CARD), l)
        };
        println!("pair {pair}: plain {plain:.3} ms, leaf twin {leaf:.3} ms");
        differences.push(leaf - plain);
    }
    differences.sort_by(f64::total_cmp);
    println!(
        "the leaf terms cost {:.3} ms on 4.19 million pixels (median of 10; {:.3} to {:.3})",
        (differences[4] + differences[5]) / 2.0,
        differences[0],
        differences[9]
    );
}

/// An engine drawing `size` x `size`, with GPU timestamps, the frame's extras off.
fn engine_sized(size: u32) -> Option<EngineState> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        backend_options: gpu::BackendOptions::from_env_or_default(),
        ..bloom_shared::gpu_env::descriptor()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()?;
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        // (everything the adapter offers: the GPU-driven path wants its indirect and table features)
        required_features: adapter.features(),
        ..Default::default()
    }))
    .ok()?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, size, size));
    // The engine's fixed clock: time-driven content (the sky, wind, dither noise, drift) then
    // depends on the frame count, not on how long a cold first run took.
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    let r = &mut eng.renderer;
    r.set_taa_enabled(false);
    r.set_render_scale(1.0);
    r.set_ssao_enabled(false);
    r.set_ssr_enabled(false);
    r.set_bloom_enabled(false);
    r.set_auto_exposure(false);
    Some(eng)
}
