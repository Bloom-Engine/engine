//! The tiling fabric layer from a fabric's six files: registered as a page registers it (the
//! files as bytes, the description from the script call's numbers), drawn on a skinned patch.
//! In a page the files come from the runner as any fixture does.
use super::*;
use bloom_shared::models::MaterialFabric;
use bloom_shared::renderer::fabric_layer::{FabricDesc, FabricFiles};
#[cfg(target_arch = "wasm32")]
use bloom_web_test_macro::test;

/// A patch of 0.3 m of cloth in metres of cloth, its material asking for `fabric`.
fn patch(eng: &mut EngineState, handle: u64, fabric: MaterialFabric) {
    let corner = |x: f32, y: f32| Vertex3D {
        position: [x, y, 0.0],
        normal: [0.0, 0.0, 1.0],
        color: [0.5, 0.4, 0.3, 0.998],
        uv: [0.0, 0.0],
        joints: [0.0; 4],
        weights: [1.0, 0.0, 0.0, 0.0],
        tangent: [1.0, 0.0, 0.0, 1.0],
    };
    let at = [(-0.15, -0.15), (0.15, -0.15), (0.15, 0.15), (-0.15, 0.15)];
    let cube = eng.models.gen_mesh_cube(1.0, 1.0, 1.0);
    let mut mesh = (*eng.models.get(cube).unwrap().meshes[0]).clone();
    mesh.material_name = Some("patch_cloth".into());
    mesh.vertices = at.map(|(x, y)| corner(x, y)).to_vec().into();
    mesh.indices = vec![0, 1, 2, 0, 2, 3];
    mesh.secondary_tex_coords = Some(at.map(|(x, y)| [x, y]).to_vec());
    mesh.fabric = Some(fabric);
    mesh.roughness_factor = 0.8;
    mesh.double_sided = true;
    assert!(eng.renderer.cache_model_if_static(handle, &[mesh]));
}

const SUN: [f64; 2] = [0.5, 0.866];

/// The patch's picture, mean brightness and contrast over the middle of it.
fn drawn(eng: &mut EngineState, handle: u64) -> (Vec<u8>, f64, f64) {
    drawn_by(eng, handle, SUN, 3.0, &[])
}

/// `drawn` by a sun of that strength and lamps, each its place and its strength.
fn drawn_by(
    eng: &mut EngineState,
    handle: u64,
    [x, z]: [f64; 2],
    sun: f64,
    lamps: &[([f32; 3], f32)],
) -> (Vec<u8>, f64, f64) {
    let (width, height, rgba) = render(eng, 2, |eng| {
        let r = &mut eng.renderer;
        r.begin_mode_3d(0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 24.0, 0.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.1);
        r.set_env_intensity(0.0);
        r.set_directional_light(x, 0.0, z, 255.0, 255.0, 255.0, sun);
        for ([x, y, z], strength) in lamps {
            r.add_point_light(*x, *y, *z, 4.0, 1.0, 1.0, 1.0, *strength);
        }
        r.set_joint_matrices_scaled(
            0x20_0001,
            &[bloom_shared::renderer::IDENTITY_MAT4],
            1.0,
            [0.0; 3],
            0.0,
            1.0,
        );
        r.draw_model_cached_skinned(handle, [0.0; 3], 1.0, [1.0; 4]);
    });
    let (mut sum, mut squares, mut count) = (0.0f64, 0.0f64, 0.0f64);
    for y in height / 4..height * 3 / 4 {
        for x in width / 4..width * 3 / 4 {
            let at = ((y * width + x) * 4) as usize;
            let lum = 0.2126 * rgba[at] as f64
                + 0.7152 * rgba[at + 1] as f64
                + 0.0722 * rgba[at + 2] as f64;
            sum += lum;
            squares += lum * lum;
            count += 1.0;
        }
    }
    let mean = sum / count;
    let contrast = (squares / count - mean * mean).max(0.0).sqrt() / mean.max(1e-9);
    (rgba, mean, contrast)
}

/// The fixture's fabric, "plain_weave", registered from its files.
fn register(eng: &mut EngineState) {
    register_with_tile(eng, 0.02);
}

fn register_with_tile(eng: &mut EngineState, tile_m: f64) {
    let folder = root().join("tests/fixtures/fabric");
    let file = |what: &str| {
        files::read_file(&folder.join(format!("plain_weave_{what}.png")))
            .unwrap_or_else(|| panic!("the fixture plain_weave_{what}.png"))
    };
    let (albedo, occlusion, roughness) = (file("albedo"), file("ao"), file("rough"));
    let (height, sheen, normal) = (file("height"), file("sheen"), file("normal"));
    // 8 by 8 yarns, a plain weave (its repeat 2 by 2), a pale fuzz
    let desc = FabricDesc::from_numbers(tile_m, [8.0, 8.0], [2.0, 2.0], [0.8, 0.7, 0.6], 0.55);
    assert_eq!(
        eng.renderer.register_fabric_files(
            "plain_weave",
            &desc,
            &FabricFiles {
                albedo: &albedo,
                occlusion: &occlusion,
                roughness: &roughness,
                height: &height,
                sheen: &sheen,
                normal: &normal,
            },
        ),
        Ok(())
    );
}

fn bare_engine() -> Option<EngineState> {
    let mut eng = try_engine()?;
    eng.renderer.set_auto_exposure(false);
    eng.renderer.set_ssao_enabled(false);
    eng.renderer.set_ssgi_enabled(false);
    eng.renderer.set_ssr_enabled(false);
    eng.renderer.set_bloom_enabled(false);
    Some(eng)
}

/// A fabric registered from its files shows its yarns on a garment that names it, and leaves
/// one that names another fabric as it was.
#[test]
fn fabric_from_files_shows_its_yarns() {
    let Some(mut eng) = bare_engine() else { return };
    eng.renderer.set_fabric_detail(2);
    patch(&mut eng, 0x7001, MaterialFabric::new("plain_weave", 0.02));
    patch(&mut eng, 0x7002, MaterialFabric::new("another", 0.02));
    let (before, _, flat) = drawn(&mut eng, 0x7001);
    let (other_before, ..) = drawn(&mut eng, 0x7002);

    register(&mut eng);
    let (after, _, woven) = drawn(&mut eng, 0x7001);
    let (other_after, ..) = drawn(&mut eng, 0x7002);
    let changed = before
        .chunks_exact(4)
        .zip(after.chunks_exact(4))
        .filter(|(a, b)| a[..3].iter().zip(&b[..3]).any(|(a, b)| a.abs_diff(*b) > 8))
        .count();
    println!(
        "fabric from files: contrast {flat:.4} without, {woven:.4} with; {changed} pixels changed"
    );
    assert!(
        flat < 0.01,
        "the patch without its fabric is not flat: {flat}"
    );
    assert!(woven > 0.05, "no yarns to see: contrast {woven}");
    assert!(changed > (W * H / 4) as usize, "{changed} pixels changed");
    assert!(
        other_before == other_after,
        "a garment that names another fabric changed"
    );
}

#[test]
fn uneven_threads_keep_the_mean_brightness_of_the_fabric() {
    let Some(mut eng) = bare_engine() else { return };
    register(&mut eng);
    let cloth = MaterialFabric::new("plain_weave", 0.02);
    patch(&mut eng, 0x7001, cloth.clone());
    patch(
        &mut eng,
        0x7002,
        MaterialFabric {
            thread_width: 0.0,
            thread_shade: 0.0,
            ..cloth.clone()
        },
    );
    patch(
        &mut eng,
        0x7003,
        MaterialFabric {
            thread_width: 0.2,
            thread_shade: 0.16,
            ..cloth
        },
    );
    for level in [0, 1, 2] {
        eng.renderer.set_fabric_detail(level);
        let (plain, ..) = drawn(&mut eng, 0x7001);
        let (zero, mean, _) = drawn(&mut eng, 0x7002);
        let (uneven, varied, _) = drawn(&mut eng, 0x7003);
        assert!(plain == zero, "level {level}: zero changed the picture");
        let changed = zero
            .chunks_exact(4)
            .zip(uneven.chunks_exact(4))
            .filter(|(a, b)| a[..3] != b[..3])
            .count();
        println!("level {level}: {changed} pixels changed, brightness {mean:.3} to {varied:.3}");
        assert!(
            changed > (W * H / 4) as usize,
            "level {level}: {changed} pixels changed"
        );
        assert!(
            (varied - mean).abs() <= 0.03 * mean,
            "level {level}: {mean} to {varied}"
        );
    }
}

#[test]
fn thread_contrast_and_relief_change_the_same_weave() {
    let Some(mut eng) = bare_engine() else { return };
    register(&mut eng);
    let cloth = MaterialFabric::new("plain_weave", 0.02);
    let look = |thread_contrast, thread_relief| MaterialFabric {
        thread_contrast,
        thread_relief,
        ..cloth.clone()
    };
    patch(&mut eng, 0x7001, cloth.clone());
    patch(&mut eng, 0x7002, look(1.0, 1.0));
    patch(&mut eng, 0x7003, look(1.8, 1.0));
    patch(&mut eng, 0x7004, look(1.0, 0.5));

    for level in [0, 1, 2] {
        eng.renderer.set_fabric_detail(level);
        let (plain, mean, contrast) = drawn(&mut eng, 0x7001);
        let (neutral, ..) = drawn(&mut eng, 0x7002);
        assert!(
            plain == neutral,
            "level {level}: unit scales changed the picture"
        );
        let (_, new_mean, stronger) = drawn(&mut eng, 0x7003);
        println!("level {level}: contrast {contrast:.4} to {stronger:.4}, brightness {mean:.3} to {new_mean:.3}");
        assert!(
            stronger > contrast,
            "level {level}: {contrast} to {stronger}"
        );
        assert!(
            (new_mean - mean).abs() <= 0.03 * mean,
            "level {level}: {mean} to {new_mean}"
        );

        // A low sun shows the difference between the yarns' slopes.
        let low = [0.98, 0.2];
        let (original, _, raised) = drawn_by(&mut eng, 0x7001, low, 3.0, &[]);
        let (softer, _, soft) = drawn_by(&mut eng, 0x7004, low, 3.0, &[]);
        println!("level {level}: low sun contrast {raised:.4} to {soft:.4}");
        if bloom_shared::renderer::scene_shading_reduced() {
            // Only the whole tile's spread is available without the normal map.
            assert!(original != softer, "level {level}: relief had no effect");
        } else {
            assert!(soft < raised, "level {level}: {raised} to {soft}");
        }
    }
}

#[test]
fn thread_shade_still_shows_with_four_threads_per_pixel() {
    let Some(mut eng) = bare_engine() else { return };
    // A finer weave keeps the patch filling the picture.
    register_with_tile(&mut eng, 0.001);
    let mut cloth = MaterialFabric::new("plain_weave", 0.001);
    patch(&mut eng, 0x7001, cloth.clone());
    cloth.thread_shade = 0.16;
    patch(&mut eng, 0x7002, cloth);
    let (_, _, plain) = drawn(&mut eng, 0x7001);
    let (_, _, shaded) = drawn(&mut eng, 0x7002);
    println!("four threads per pixel: contrast {plain:.4} to {shaded:.4}");
    assert!(shaded > plain + 0.005, "contrast {plain} to {shaded}");
}

/// A flame made of three lamps in one place lights cloth as one lamp of their strength does,
/// beside a lamp from the other side about as strong as each of the three. (Where the three took
/// both places among the strongest lights and the other took one of them a pixel further, the
/// cloth changed along an edge.)
#[test]
fn lamps_in_one_place_light_cloth_as_one_lamp() {
    let Some(mut eng) = bare_engine() else { return };
    register(&mut eng);
    patch(&mut eng, 0x7001, MaterialFabric::new("plain_weave", 0.02));
    let (flame, other) = ([-0.8, 0.2, 0.4], [0.8, 0.1, 0.4]);
    for level in [2, 1] {
        eng.renderer.set_fabric_detail(level);
        for beside in [0.9, 1.1] {
            let (one, ..) = drawn_by(&mut eng, 0x7001, SUN, 0.0, &[(flame, 3.0), (other, beside)]);
            let (three, ..) = drawn_by(
                &mut eng,
                0x7001,
                SUN,
                0.0,
                &[(flame, 1.0), (flame, 1.0), (other, beside), (flame, 1.0)],
            );
            let most = one.iter().zip(&three).map(|(a, b)| a.abs_diff(*b)).max();
            let lit = one.iter().copied().max();
            println!("level {level}, the other {beside}: apart by {most:?} of 255, lit to {lit:?}");
            assert!(
                most <= Some(2),
                "level {level}, {beside}: apart by {most:?}"
            );
        }
    }
}
