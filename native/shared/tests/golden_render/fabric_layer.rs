//! The tiling fabric layer from a fabric's six files: registered as a page registers it (the
//! files as bytes, the description from the script call's numbers), drawn on a skinned patch.
//! In a page the files come from the runner as any fixture does.
use super::*;
use bloom_shared::models::MaterialFabric;
use bloom_shared::renderer::fabric_layer::{FabricDesc, FabricFiles};
#[cfg(target_arch = "wasm32")]
use bloom_web_test_macro::test;

/// A patch of 0.3 m of cloth in metres of cloth, its material asking for `fabric`.
fn patch(eng: &mut EngineState, handle: u64, fabric: &str) {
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
    mesh.fabric = Some(MaterialFabric {
        name: fabric.into(),
        tile_m: 0.02,
    });
    mesh.roughness_factor = 0.8;
    mesh.double_sided = true;
    assert!(eng.renderer.cache_model_if_static(handle, &[mesh]));
}

/// The patch's picture, and how much its brightness varies over the middle of it (standard
/// deviation over mean of the luminance).
fn drawn(eng: &mut EngineState, handle: u64) -> (Vec<u8>, f64) {
    drawn_by(eng, handle, 3.0, &[])
}

/// `drawn` by a sun of that strength and lamps, each its place and its strength.
fn drawn_by(
    eng: &mut EngineState,
    handle: u64,
    sun: f64,
    lamps: &[([f32; 3], f32)],
) -> (Vec<u8>, f64) {
    let (width, height, rgba) = render(eng, 2, |eng| {
        let r = &mut eng.renderer;
        r.begin_mode_3d(0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 24.0, 0.0);
        r.set_ambient_light(255.0, 255.0, 255.0, 0.1);
        r.set_env_intensity(0.0);
        r.set_directional_light(0.5, 0.0, 0.866, 255.0, 255.0, 255.0, sun);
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
    (rgba, contrast)
}

/// The fixture's fabric, "plain_weave", registered from its files.
fn register(eng: &mut EngineState) {
    let folder = root().join("tests/fixtures/fabric");
    let file = |what: &str| {
        files::read_file(&folder.join(format!("plain_weave_{what}.png")))
            .unwrap_or_else(|| panic!("the fixture plain_weave_{what}.png"))
    };
    let (albedo, occlusion, roughness) = (file("albedo"), file("ao"), file("rough"));
    let (height, sheen, normal) = (file("height"), file("sheen"), file("normal"));
    // 8 by 8 yarns on a tile of 2 cm, a plain weave (its repeat 2 by 2), a pale fuzz
    let desc = FabricDesc::from_numbers(0.02, [8.0, 8.0], [2.0, 2.0], [0.8, 0.7, 0.6], 0.55);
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
    patch(&mut eng, 0x7001, "plain_weave");
    patch(&mut eng, 0x7002, "another");
    let (before, flat) = drawn(&mut eng, 0x7001);
    let (other_before, _) = drawn(&mut eng, 0x7002);

    register(&mut eng);
    let (after, woven) = drawn(&mut eng, 0x7001);
    let (other_after, _) = drawn(&mut eng, 0x7002);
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

/// A flame made of three lamps in one place lights cloth as one lamp of their strength does,
/// beside a lamp from the other side about as strong as each of the three. (Where the three took
/// both places among the strongest lights and the other took one of them a pixel further, the
/// cloth changed along an edge.)
#[test]
fn lamps_in_one_place_light_cloth_as_one_lamp() {
    let Some(mut eng) = bare_engine() else { return };
    register(&mut eng);
    patch(&mut eng, 0x7001, "plain_weave");
    let (flame, other) = ([-0.8, 0.2, 0.4], [0.8, 0.1, 0.4]);
    for level in [2, 1] {
        eng.renderer.set_fabric_detail(level);
        for beside in [0.9, 1.1] {
            let (one, _) = drawn_by(&mut eng, 0x7001, 0.0, &[(flame, 3.0), (other, beside)]);
            let (three, _) = drawn_by(
                &mut eng,
                0x7001,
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
