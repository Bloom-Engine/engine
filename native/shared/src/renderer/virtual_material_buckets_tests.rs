use super::*;

fn pairs(list: &[(u32, u32)]) -> MaterialPairs {
    let mut out = [(0, 0); 5];
    out[..list.len()].copy_from_slice(list);
    out
}

#[test]
fn materials_sharing_textures_share_a_bucket() {
    let plan = plan_buckets(&[
        (3, pairs(&[(1, 1), (2, 1)])),
        (4, pairs(&[(1, 1), (2, 1)])),
        (5, pairs(&[])),
    ]);
    assert_eq!(plan.buckets.len(), 1);
    assert_eq!(plan.buckets[0].entries, vec![(1, 1), (2, 1)]);
    assert_eq!(plan.buckets[0].members, vec![3, 4, 5]);
    assert_eq!(plan.table, vec![1, 0, 0, 1, 1, 1]);
}

#[test]
fn a_bucket_holds_at_most_five_pairs_and_eight_materials() {
    // Three materials of three own textures each: two pairs fit beside
    // three, so each material opens a bucket of its own after the first.
    let plan = plan_buckets(&[
        (1, pairs(&[(1, 1), (2, 1), (3, 1)])),
        (2, pairs(&[(4, 1), (5, 1), (6, 1)])),
        (3, pairs(&[(7, 1), (8, 1), (9, 1)])),
    ]);
    assert_eq!(plan.buckets.len(), 3);
    for bucket in &plan.buckets {
        assert!(bucket.entries.len() < BUCKET_ENTRIES);
    }
    assert_eq!(plan.table, vec![1, 1, 2, 3]);

    let many: Vec<_> = (1..=20).map(|slot| (slot, pairs(&[(1, 1)]))).collect();
    let plan = plan_buckets(&many);
    assert_eq!(plan.buckets.len(), 3);
    assert!(plan
        .buckets
        .iter()
        .all(|bucket| bucket.members.len() <= BUCKET_MEMBERS));
    // Each material is in exactly the bucket the table names.
    for slot in 1..=20u32 {
        let bucket = plan.table[slot as usize] as usize - 1;
        assert!(plan.buckets[bucket].members.contains(&slot));
    }
}

#[test]
fn a_material_with_five_textures_fits_one_bucket() {
    let five = pairs(&[(1, 1), (2, 2), (3, 3), (4, 4), (5, 5)]);
    let plan = plan_buckets(&[(9, five), (9, five)]);
    assert_eq!(plan.buckets.len(), 1);
    assert_eq!(plan.buckets[0].entries.len(), 5);
    assert_eq!(plan.buckets[0].members, vec![9]);
    // The fallback pair is entry 0 and never takes a place.
    let plan = plan_buckets(&[(2, pairs(&[(0, 0), (0, 0), (1, 1)]))]);
    assert_eq!(plan.buckets[0].entries, vec![(1, 1)]);
}

#[test]
fn bucket_shader_parses_and_samples_only_with_explicit_gradients() {
    let gpu = super::super::gpu_driven::make_gpu_scene_shader(super::super::shaders::SCENE_SHADER);
    let shade = make_bucket_shader(&gpu);
    let module = gpu::naga::front::wgsl::parse_str(&shade)
        .unwrap_or_else(|error| panic!("bucket shading WGSL failed to parse: {error:?}"));
    let mut validator = gpu::naga::valid::Validator::new(
        gpu::naga::valid::ValidationFlags::all(),
        gpu::naga::valid::Capabilities::all(),
    );
    validator
        .validate(&module)
        .unwrap_or_else(|error| panic!("bucket shading WGSL failed to validate: {error:?}"));
    assert!(!shade.contains("binding_array"));
    assert!(!shade.contains("global_textures"));
    assert!(shade.contains("if (!bloom_bucket_owns(visibility.draw_id)) { discard; }"));
    // What the visibility pass runs: the specialized shading function and
    // everything after it. None of the implicit-derivative samplers (level 0
    // in the bucket header) may be reached from there.
    let shading = &shade[shade
        .find("fn shade_main_scene(")
        .expect("shading function")..];
    for implicit in [
        "bloom_sample_base_color(",
        "bloom_sample_raw(",
        "bloom_sample_raw_bias(",
        "bloom_sample_registered_color_bias(",
        "bloom_sample_normal_raw_bias(",
        "bloom_sample_normal(",
    ] {
        assert!(
            !shading.contains(implicit),
            "the bucket shading calls {implicit}"
        );
    }
    // The only texture ids it samples are the five roles the plan binds.
    for field in ["texture_ids_0.", "texture_ids_1.x"] {
        assert!(shading.contains(field));
    }
    for unplanned in [
        "texture_ids_1.y",
        "texture_ids_1.z",
        "texture_ids_1.w",
        "texture_ids_2",
    ] {
        assert!(
            !shading.contains(unplanned),
            "the bucket shading reads {unplanned}, which no bucket binds"
        );
    }
}

#[test]
fn classify_shader_validates() {
    let module = gpu::naga::front::wgsl::parse_str(CLASSIFY_WGSL)
        .unwrap_or_else(|error| panic!("classify WGSL failed to parse: {error:?}"));
    gpu::naga::valid::Validator::new(
        gpu::naga::valid::ValidationFlags::all(),
        gpu::naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|error| panic!("classify WGSL failed to validate: {error:?}"));
}
