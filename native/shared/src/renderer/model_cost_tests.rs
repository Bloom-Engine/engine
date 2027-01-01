//! Cached models and their glTF materials left out by name: the tags without a GPU, and pictures in
//! which exactly the named thing is missing. That the variables reach this, and that the names
//! survive loading, is in `tests/model_cost_round.rs`.

use super::*;
use crate::engine::EngineState;
use crate::gpu;
use crate::models::{MaterialLayeredPbr, MaterialTransmission, MeshData};
use crate::renderer::{Vertex3D, IDENTITY_MAT4};

fn tags(list: &str) -> Vec<ModelTag> {
    model_tags(list.split(','), "")
}

fn skipping(list: &str) -> ModelTags {
    ModelTags {
        skip: tags(list),
        ..Default::default()
    }
}

#[test]
fn the_tags_are_picked_out_of_the_lists() {
    let list = "cached_models, model:crate.glb ,model_material:cloth,material:cloth,model:,models";
    let found = tags(list);
    let texts: Vec<String> = found.iter().map(ModelTag::text).collect();
    assert_eq!(texts, ["model:crate.glb", "model_material:cloth"]);
    let list = [
        "skip:model:crate",
        "model:figure",
        "skip:model_material:a/b",
    ];
    let found = model_tags(list.into_iter(), "skip:");
    let texts: Vec<String> = found.iter().map(ModelTag::text).collect();
    assert_eq!(texts, ["model:crate", "model_material:a/b"]);
    assert!(is_model_tag("model:a") && is_model_tag("model_material:a"));
    assert!(!is_model_tag("material:a") && !is_model_tag("models"));
}

#[test]
fn a_tag_means_a_file_a_material_or_both() {
    let figure = (Some("figure.v2.glb"), Some("cloth"));
    let means = |tag: &str, (file, material)| tags(tag)[0].means(file, material);
    for tag in [
        "model:figure.v2.glb",
        "model:figure.v2",
        "model:figure",
        "model:*",
        "model_material:cloth",
        "model_material:*",
        "model_material:figure.v2/cloth",
        "model_material:figure.v2.glb/*",
        "model_material:*/cloth",
    ] {
        assert!(means(tag, figure), "{tag}");
    }
    for tag in [
        "model:figur",
        "model:figure.glb",
        "model:cloth",
        "model:#0",
        "model_material:clot",
        "model_material:figure.v2",
        "model_material:crate/cloth",
        "model_material:figure.v2/skin",
    ] {
        assert!(!means(tag, figure), "{tag}");
    }
    // a slash in the material's own name
    assert!(means("model_material:a/b", (None, Some("a/b"))));
    // without a file or a name there is still the number of the legend
    assert!(!means("model_material:cloth", (None, None)));
    for of in [figure, (None, Some("cloth")), (None, None)] {
        let ids = Ids::of(of.0, of.1);
        assert!(means(&format!("model:#{:08x}", ids.model), of));
        assert!(means(&format!("model_material:#{:08x}", ids.part), of));
    }
    assert_ne!(
        Ids::of(Some("a"), Some("b")).part,
        Ids::of(None, Some("b")).part
    );
}

#[test]
fn a_tag_that_means_nothing_is_found() {
    let list = "model:figure,model:figur,model_material:cloth,model_material:crate/cloth";
    let mut cost = ModelCost::new(skipping(list));
    let (file, cloth) = (Arc::from("figure.glb"), Arc::from("cloth"));
    let part = Part::new(&cost.tags, Some(&file), Some(&cloth), "opaque");
    assert!(part.skip && !part.alternate && !part.round_model && !part.round_part);
    cost.parts.insert(1, part);
    assert_eq!(
        cost.unknown(),
        ["model:figur", "model_material:crate/cloth"]
    );
}

/// Into the log of a passing run too.
fn names_say(line: &str) {
    let _ = std::io::Write::write_fmt(&mut std::io::stderr(), format_args!("cost names: {line}\n"));
}

#[test]
fn a_file_is_named_with_any_number_of_extensions_dropped() {
    let means = |tag: &str, file| tags(tag)[0].means(Some(file), Some("wool"));
    for name in ["sheep", "sheep.astc", "sheep.astc.glb"] {
        assert!(means(&format!("model:{name}"), "sheep.astc.glb"), "{name}");
        let part = format!("model_material:{name}/wool");
        assert!(means(&part, "sheep.astc.glb"), "{name}");
        assert!(
            !means(&format!("model:{name}"), "sheep_b.astc.glb"),
            "{name}"
        );
        names_say(&format!(
            "model:{name} is sheep.astc.glb, not sheep_b.astc.glb"
        ));
    }
    assert!(!means("model:astc", "sheep.astc.glb"));
    assert!(!means("model:glb", "sheep.astc.glb"));
}

#[test]
fn an_unmatched_name_is_listed_until_it_draws() {
    let list = "model:sheepe,model:sheepe,model:barn,model_material:woo,\
                model_material:sheep/woo,model:crate,model:#0";
    let mut cost = ModelCost::new(skipping(list));
    let mut draw = |id, file: &str, material: &str| {
        let (file, material) = (Arc::from(file), Arc::from(material));
        let part = Part::new(&cost.tags, Some(&file), Some(&material), "opaque");
        cost.parts.insert(id, part);
        material_cost::unmatched_line(cost.unmatched()).expect("a line")
    };
    let line = draw(1, "sheep.astc.glb", "wool");
    names_say(&line);
    assert_eq!(
        line,
        "bloom material-cost: NOT MEASURED, no such name has drawn: \
         model:sheepe (did you mean model:sheep?), model:barn, \
         model_material:woo (did you mean model_material:wool?), \
         model_material:sheep/woo (did you mean model_material:sheep/wool?), model:crate, \
         model:#0"
    );
    let line = draw(2, "crate.glb", "wood");
    names_say(&line);
    assert!(!line.contains("model:crate"), "{line}");
    assert!(line.contains("model:barn"), "{line}");
    assert_eq!(material_cost::unmatched_line(Vec::new()), None);
}

const WIDTH: u32 = 224;
const HEIGHT: u32 = 64;
/// A column's width in the world, in the plane the models stand in.
const COLUMN: f32 = 2.0711;
const FIGURE: f64 = 1001.0;
const CRATE: f64 = 1002.0;
const SHED: f64 = 1003.0;
/// What stands in each column: model and material.
const COLUMNS: [(&str, &str); 7] = [
    ("figure", "skin"),
    ("figure", "cloth"),
    ("figure", "hair"),
    ("crate", "wood"),
    ("crate", "net"),
    ("crate", "glass"),
    ("shed", "wood"),
];

fn engine() -> Option<EngineState> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::all(),
        ..crate::gpu_env::descriptor()
    });
    let adapter = crate::test_device::found(
        "model_cost_tests.rs: no adapter",
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default())).ok(),
    )?;
    let batches = crate::renderer::gpu_driven::GPU_DRIVEN_FEATURES
        | crate::renderer::material_indirection::TIER_A_FEATURES;
    let (device, queue) = crate::test_device::found(
        "model_cost_tests.rs: no device",
        pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
            label: Some("model_cost_test"),
            required_features: adapter.features() & batches,
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok(),
    )?;
    let mut eng = EngineState::new(Renderer::new_headless(device, queue, WIDTH, HEIGHT));
    eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
    let r = &mut eng.renderer;
    r.set_taa_enabled(false);
    r.set_render_scale(1.0);
    r.set_ssao_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_ssr_enabled(false);
    r.set_bloom_enabled(false);
    r.set_motion_blur_enabled(false);
    r.set_auto_exposure(false);
    r.set_manual_exposure(1.0);
    r.set_aerial_perspective_strength(0.0);
    r.set_shadows_enabled(false);
    Some(eng)
}

/// A glowing card in the middle of its column.
fn card(name: &str, column: usize, z: f32, skinned: bool) -> MeshData {
    let middle = (column as f32 - 3.0) * COLUMN;
    let corner = |x: f32, y: f32| Vertex3D {
        position: [middle + x, y, z],
        normal: [0.0, 0.0, 1.0],
        color: [1.0; 4],
        uv: [0.0; 2],
        joints: [0.0; 4],
        weights: [if skinned { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0],
        tangent: [1.0, 0.0, 0.0, 1.0],
    };
    let corners = [(-0.6, -0.6), (0.6, -0.6), (0.6, 0.6), (-0.6, 0.6)];
    MeshData {
        material_name: Some(name.into()),
        vertices: corners.map(|(x, y)| corner(x, y)).to_vec().into(),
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
        emissive_factor: [0.8, 0.4, 0.2],
        alpha_mode: MaterialAlphaMode::Opaque,
        alpha_cutoff: 0.0,
        alpha_coverage_mips: false,
        double_sided: true,
        transmission: Default::default(),
        layered_pbr: Default::default(),
        texture_params: Default::default(),
        morph: None,
    }
}

/// The three models: skinned, layered, blended, cut out, refractive and plain.
fn cache_models(r: &mut Renderer) {
    let mut cloth = card("cloth", 1, 0.0, true);
    cloth.layered_pbr = MaterialLayeredPbr {
        clearcoat_authored: true,
        clearcoat_factor: 1.0,
        ..Default::default()
    };
    let mut hair = card("hair", 2, 0.0, true);
    hair.alpha_mode = MaterialAlphaMode::Blend;
    let figure = [card("skin", 0, 0.0, true), cloth, hair];
    let mut net = card("net", 4, 0.0, false);
    net.alpha_mode = MaterialAlphaMode::Mask;
    net.alpha_cutoff = 0.5;
    let mut glass = card("glass", 5, 0.0, false);
    glass.transmission = MaterialTransmission {
        authored: true,
        factor: 0.5,
        ..Default::default()
    };
    let wood = card("wood", 3, 0.0, false);
    let models = [
        (FIGURE, "figure.glb", figure.to_vec()),
        (CRATE, "crate.glb", vec![wood, net, glass]),
        (SHED, "shed.glb", vec![card("wood", 6, 0.0, false)]),
    ];
    for (handle, file, meshes) in models {
        r.model_cost.files.insert(handle.to_bits(), file.into());
        assert!(r.cache_model_if_static(handle.to_bits(), &meshes));
    }
}

/// The picture of a frame that draws what `draw` asks for and leaves out what `list` names.
fn picture(eng: &mut EngineState, list: &str, draw: impl Fn(&mut Renderer)) -> Vec<u8> {
    let cost = &mut eng.renderer.model_cost;
    cost.tags = skipping(list);
    cost.parts.clear();
    cost.left_out = None;
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.set_clear_color(0.0, 0.0, 0.0, 255.0);
    r.begin_mode_3d(0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
    draw(r);
    r.screenshot_requested = true;
    eng.end_frame();
    eng.renderer.screenshot_data.take().expect("a picture").2
}

fn draw_models(r: &mut Renderer) {
    r.set_joint_matrices_scaled(7, &[IDENTITY_MAT4], 1.0, [0.0; 3], 0.0, 1.0);
    r.draw_model_cached_skinned(FIGURE.to_bits(), [0.0; 3], 1.0, [1.0; 4]);
    for model in [CRATE, SHED] {
        r.draw_model_cached(model.to_bits(), [0.0; 3], 1.0, [1.0; 4]);
    }
}

/// Into the log of a passing run too, where the test harness keeps `eprintln!` back.
fn say(line: &str) {
    let _ = std::io::Write::write_fmt(
        &mut std::io::stderr(),
        format_args!("model_cost_tests.rs: {line}\n"),
    );
}

/// How many pixels of a column differ, and by how much at most.
fn difference(a: &[u8], b: &[u8], column: usize) -> (usize, u8) {
    let (mut pixels, mut most) = (0, 0);
    for (at, (a, b)) in a.chunks_exact(4).zip(b.chunks_exact(4)).enumerate() {
        if at % WIDTH as usize * COLUMNS.len() / WIDTH as usize == column {
            let by = a.iter().zip(b).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
            pixels += usize::from(by > 0);
            most = most.max(by);
        }
    }
    (pixels, most)
}

#[test]
fn exactly_the_named_model_or_material_is_missing() {
    let Some(mut eng) = engine() else { return };
    cache_models(&mut eng.renderer);
    // sorted transparency, then weighted
    for mode in [0, 1] {
        eng.renderer.set_transparency_composition_mode(mode);
        // (pipelines made on the way: the first frame is not looked at)
        picture(&mut eng, "", draw_models);
        let whole = picture(&mut eng, "", draw_models);
        let empty = picture(&mut eng, "", |_| {});
        for (column, what) in COLUMNS.iter().enumerate() {
            let (pixels, most) = difference(&whole, &empty, column);
            assert!(pixels > 100 && most > 20, "{what:?}: {pixels}, {most}");
        }
        for (list, missing) in [
            ("model:figure", vec![0, 1, 2]),
            ("model:crate.glb", vec![3, 4, 5]),
            ("model_material:skin", vec![0]),
            ("model_material:cloth", vec![1]),
            ("model_material:hair", vec![2]),
            ("model_material:wood", vec![3, 6]),
            ("model_material:shed/wood", vec![6]),
            ("model_material:net", vec![4]),
            ("model_material:glass", vec![5]),
            ("model_material:skin,model:shed", vec![0, 6]),
            ("model:*", (0..7).collect()),
            ("model:barn,material:wood", vec![]),
        ] {
            let without = picture(&mut eng, list, draw_models);
            for (column, what) in COLUMNS.iter().enumerate() {
                let (other, than) = match missing.contains(&column) {
                    true => (&empty, "an empty column"),
                    false => (&whole, "the whole picture"),
                };
                // the glass shows a copy of the picture behind it, blurred a little
                let may = if what.1 == "glass" { 2 } else { 0 };
                let (pixels, most) = difference(&without, other, column);
                assert!(
                    most <= may,
                    "mode {mode}, {list}: {what:?} has {pixels} pixels other than {than}, by {most}"
                );
            }
        }
        assert!(picture(&mut eng, "", draw_models) == whole, "off again");
    }
}

/// What the prepass drew stays: a card left out hides the card behind it.
#[test]
fn a_model_left_out_keeps_its_depth() {
    if !crate::renderer::scene_pass::depth_prepass_draws_default() {
        eprintln!("skip: no depth prepass here");
        return;
    }
    let Some(mut eng) = engine() else { return };
    let r = &mut eng.renderer;
    for (handle, name, z) in [(CRATE, "front", 0.0), (SHED, "back", -0.5)] {
        assert!(r.cache_model_if_static(handle.to_bits(), &[card(name, 3, z, false)]));
    }
    let both = |r: &mut Renderer| {
        for model in [CRATE, SHED] {
            r.draw_model_cached(model.to_bits(), [0.0; 3], 1.0, [1.0; 4]);
        }
    };
    picture(&mut eng, "", both);
    let whole = picture(&mut eng, "", both);
    let empty = picture(&mut eng, "", |_| {});
    let without = picture(&mut eng, "model_material:front", both);
    assert!(difference(&whole, &empty, 3).0 > 100);
    assert_eq!(difference(&without, &empty, 3), (0, 0));
    let without = picture(&mut eng, "model_material:back", both);
    assert!(without == whole, "the one behind was hidden anyway");
}

/// A model in the GPU-driven batches: it leaves them, and the others are drawn as before, also when
/// too few for a batch are left.
#[test]
fn a_model_in_the_batches_is_left_out_too() {
    let Some(mut eng) = engine() else { return };
    let r = &mut eng.renderer;
    if !r.gpu_driven.enabled() {
        say("skip: no GPU-driven batches on this device");
        return;
    }
    let all: Vec<MeshData> = (0..7)
        .map(|column| card(COLUMNS[column].1, column, 0.0, false))
        .collect();
    assert!(r.cache_model_if_static(CRATE.to_bits(), &all));
    // 35 draws, of which the two columns of wood are 10
    let draw = |r: &mut Renderer| {
        for i in 0..5 {
            let y = (i as f32 - 2.0) * 0.35;
            r.draw_model_cached(CRATE.to_bits(), [0.0, y, i as f32 * 0.01], 1.0, [1.0; 4]);
        }
    };
    picture(&mut eng, "", draw);
    let whole = picture(&mut eng, "", draw);
    assert!(eng.renderer.gpu_driven.submitting());
    let empty = picture(&mut eng, "", |_| {});
    let without = picture(&mut eng, "model_material:wood", draw);
    assert!(eng.renderer.gpu_driven.submitting(), "25 are left");
    for (column, (_, name)) in COLUMNS.iter().enumerate() {
        let gone = *name == "wood";
        assert!(difference(&whole, &empty, column).0 > 100);
        let other = if gone { &empty } else { &whole };
        assert_eq!(difference(&without, other, column), (0, 0), "{column}");
    }
    let nothing = picture(&mut eng, "model:*", draw);
    assert!(nothing == empty);
    say("a model in the GPU-driven batches was left out of them");
    assert!(picture(&mut eng, "", draw) == whole, "off again");
}

/// No tag: no name is kept, nothing is looked at, nothing is left out.
#[test]
fn without_a_tag_nothing_is_kept() {
    let Some(mut eng) = engine() else { return };
    let tagged = eng.renderer.model_cost.wanted();
    assert!(!tagged, "the tests run without the variables");
    let r = &mut eng.renderer;
    r.note_model_file(CRATE, Path::new("models/crate.glb"));
    assert!(r.cache_model_if_static(CRATE.to_bits(), &[card("wood", 3, 0.0, false)]));
    let draw = |r: &mut Renderer| r.draw_model_cached(CRATE.to_bits(), [0.0; 3], 1.0, [1.0; 4]);
    let whole = picture(&mut eng, "", draw);
    let cost = &eng.renderer.model_cost;
    assert!(cost.files.is_empty() && cost.parts.is_empty());
    assert!(cost.left_out.is_none() && cost.frames == 0);
    assert!(model_file_to_keep(Path::new("models/crate.glb")).is_none());

    eng.renderer.model_cost.tags = skipping("model:crate");
    eng.renderer
        .note_model_file(CRATE, Path::new("models/crate.glb"));
    assert_eq!(eng.renderer.model_cost.files.len(), 1);
    assert!(picture(&mut eng, "model:crate", draw) != whole);
    assert!(picture(&mut eng, "model:barn", draw) == whole);
    eng.renderer.model_cost.forget(CRATE.to_bits());
    assert!(eng.renderer.model_cost.files.is_empty());
}
