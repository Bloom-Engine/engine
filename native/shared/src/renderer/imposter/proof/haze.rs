use super::*;

fn manual(e: &mut EngineState) -> Vec<u8> {
    start(e, 32., [1., 0.65, 0.3]);
    assert!(e.renderer.draw_imposter(1, 1, [0.; 3], 0., 1.));
    e.renderer.screenshot_requested = true;
    e.end_frame();
    assert!(depth(&e.renderer).iter().filter(|&&d| d < 1.).count() > 200);
    e.renderer.screenshot_data.take().unwrap().2
}

#[test]
fn atmosphere_rollback() {
    let Some(mut e) = headless(false, 320, 256) else {
        return;
    };
    let raw = cook::bake(&source(false), false, 7, 64).unwrap();
    assert_eq!(e.renderer.load_imposter(&raw), 1);
    let original = manual(&mut e);
    let broken = "fn imposter_atmosphere(h:vec3f,p:vec3f,c:vec3f)->vec3f { return unknown_haze; }";
    let magenta = "fn imposter_atmosphere(h:vec3f,p:vec3f,c:vec3f)->vec3f { return vec3f(1,0,1); }";
    let check_failure = |e: &mut EngineState, previous: &[u8]| {
        assert_ne!(e.renderer.set_imposter_atmosphere(broken), 0);
        let err = e.renderer.imposter_atmosphere_error();
        assert!(err.contains("unknown_haze") && err.contains("wgsl:1:"));
        assert!(manual(e) == previous);
    };
    check_failure(&mut e, &original);
    assert_eq!(e.renderer.set_imposter_atmosphere(magenta), 0);
    assert_eq!(e.renderer.imposter_atmosphere_error(), "");
    let tinted = manual(&mut e);
    assert!(tinted != original);
    check_failure(&mut e, &tinted);
    // Exercise the browser's deferred swap with a simulated late device
    // failure. Neither a pending check nor a rejected pair can be drawn.
    #[cfg(not(lean_mrt))]
    {
        let finish = e.renderer.prepare_web_imposter_atmosphere(HAZE).unwrap();
        assert!(manual(&mut e) == tinted);
        finish(&mut e.renderer, Err("pipeline rejected".into()));
        assert!(e
            .renderer
            .imposter_atmosphere_error()
            .contains("pipeline rejected"));
        assert!(manual(&mut e) == tinted);
    }
    assert_eq!(e.renderer.set_imposter_atmosphere(""), 0);
    assert_eq!(e.renderer.imposter_atmosphere_error(), "");
    assert!(manual(&mut e) == original);
    eprintln!(
        "{} bytes identical after clear and failed replacements",
        original.len()
    );
}

const HAZE: &str = include_str!("haze.wgsl");

fn setup(r: &mut Renderer) -> u32 {
    r.set_shadows_enabled(false);
    r.set_camera_clip_planes(5., 3500.);
    r.set_env_diffuse_intensity(0.);
    let mut sky = vec![];
    for y in 0..32 {
        let t = y as f32 / 32.;
        for _ in 0..64 {
            sky.extend([0.16 + 0.94 * t, 0.36 + 0.72 * t, 0.98 - 0.15 * t]);
        }
    }
    r.load_env_from_hdr(64, 32, &sky);
    r.set_env_intensity(0.75);
    let src = source(false);
    assert_eq!(
        r.load_imposter(&cook::bake(&src, false, 9, 128).unwrap()),
        1
    );
    assert!(r.cache_model_if_static(4, &[tree_mesh(&src)]));
    r.set_model_imposter(4, 1);
    let material = r
        .compile_material_instanced_bucket(
            &format!("{}\n{HAZE}", include_str!("trees.wgsl")),
            1,
            false,
        )
        .unwrap();
    let t = &src.textures[0];
    let array = r.create_texture_array(&[(&t.data, t.width, t.height)]);
    r.set_material_texture_array(material, 0, array);
    material
}

fn mean(s: &Shot, keep: impl Fn(usize) -> bool) -> (usize, V) {
    let mut n = 0;
    let mut sum = [0.; 3];
    for (i, p) in s.rgb.chunks_exact(3).enumerate() {
        if s.depth[i] < 1. && keep(i) {
            n += 1;
            for k in 0..3 {
                sum[k] += p[k] as f32;
            }
        }
    }
    assert!(n > 500, "only {n} tree pixels");
    (n, sum.map(|x| x / n as f32))
}

#[test]
fn atmosphere_split_fade() {
    let Some(mut e) = headless(false, 640, 384) else {
        return;
    };
    assert_eq!(e.renderer.set_imposter_atmosphere(HAZE), 0);
    let material = setup(&mut e.renderer);
    for d in [600_f32, 2000.] {
        let trees: Vec<_> = (-3..=3)
            .flat_map(|i| [i as f32 * 8., 0., 0., i as f32 * 0.78, 1., 1., 1., 1., 1.])
            .collect();
        let buffer = e.renderer.create_instance_buffer(&trees, 7);
        let mut frame = |time, bias, expected: [usize; 2]| {
            let r = &mut e.renderer;
            r.begin_frame_at(time);
            r.set_imposter_lod_bias(bias);
            r.begin_mode_3d(
                0.,
                4.,
                d,
                0.,
                4.,
                0.,
                0.,
                1.,
                0.,
                (18. / d).atan().to_degrees() * 2.,
                0.,
            );
            r.set_ambient_light(255., 255., 255., 0.6);
            r.set_directional_light(0., 1., 0., 255., 255., 255., 0.);
            r.submit_material_draw_instanced_at(material, 4, 0, (buffer, 7), [0.; 3], 0.);
            let s = finish(&mut e);
            assert_eq!(split::counts(&e.renderer, 0)[..2], expected);
            s
        };
        let t = d as f64;
        let mesh = frame(t, 10., [7, 0]);
        frame(t + 1., 0.05, [7, 7]);
        let mid = frame(t + 1.125, 0.05, [7, 7]);
        let far = frame(t + 1.375, 0.05, [0, 7]);
        let (nm, m) = mean(&mesh, |_| true);
        let (nf, f) = mean(&far, |_| true);
        // Where both silhouettes cover a pixel and the depths differ,
        // the winning depth identifies which half of the dissolve drew it.
        let common =
            |i: usize| mesh.depth[i] < 1. && far.depth[i] < 1. && mesh.depth[i] != far.depth[i];
        let (na, a) = mean(&mid, |i| common(i) && mid.depth[i] == mesh.depth[i]);
        let (nb, b) = mean(&mid, |i| common(i) && mid.depth[i] == far.depth[i]);
        eprintln!(
            "{d}m mesh {nm} {m:.3?} quad {nf} {f:.3?} delta {:.3?}",
            sub(f, m)
        );
        eprintln!(
            "mid mesh {na} {a:.3?} quad {nb} {b:.3?} delta {:.3?}",
            sub(b, a)
        );
        assert!(sub(f, m).into_iter().chain(sub(b, a)).all(|v| v.abs() < 2.));
        assert!((0.45..0.55).contains(&(na as f32 / (na + nb) as f32)));
    }
}

#[test]
#[ignore = "writes target/haze/hill.png"]
fn atmosphere_hill() {
    let Some(mut e) = headless(false, 1280, 720) else {
        return;
    };
    let r = &mut e.renderer;
    let material = setup(r);
    let hill = |x: f32, d: f32| {
        0.095 * (d - 600.)
            + 26. * (d * 0.012 + 0.9 * (x * 0.009).sin()).cos()
            + 14. * (x * 0.013 + d * 0.007).sin()
            + 4. * (x * 0.029 + d * 0.024).cos()
    };
    let mut ground = Geometry::default();
    let mut trees = vec![];
    let mut seed = 101u32;
    let mut rand = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed as f32 / u32::MAX as f32
    };
    for j in 0..=320 {
        for i in 0..=240 {
            let x = (i as f32 - 120.) * 5.;
            let d = 500. + j as f32 * 5.;
            let slope = (hill(x - 2., d) - hill(x + 2., d)) * 0.25;
            let sun = (0.7 + 0.55 * slope + 0.12 * (x * 0.04 + d * 0.013).sin()).clamp(0.25, 1.);
            let k = ground.0.len() as u32;
            ground.0.push(Vertex3D {
                position: [x, hill(x, d), -d],
                normal: [0., 1., 0.],
                color: [0.54 * sun, 0.51 * sun, 0.19 * sun, 1.],
                uv: [-1.; 2],
                tangent: [0.; 4],
                weights: [0.; 4],
                joints: [0.; 4],
            });
            if i < 240 && j < 320 {
                ground
                    .1
                    .extend([k, k + 1, k + 241, k + 241, k + 1, k + 242]);
            }
            if (600.0..2000.).contains(&d)
                && x.abs() < d * 0.26
                && rand() < 0.22 + 0.16 * (0.033 * x + 0.022 * d).cos()
            {
                let x = x + rand() * 5.;
                let d = d + rand() * 5.;
                let tint = 0.55 + 0.45 * rand();
                trees.extend([
                    x,
                    hill(x, d) - 0.25,
                    -d,
                    std::f32::consts::TAU * rand(),
                    0.8 + 1.25 * rand(),
                    tint,
                    tint,
                    tint,
                    1.,
                ]);
            }
        }
    }
    assert!(r.cache_model_if_static(5, &[ground.mesh(false)]));
    let identity = r.create_instance_buffer(&[0., 0., 0., 0., 1., 1., 1., 1., 1.], 1);
    let n = trees.len() as u32 / 9;
    let forest = r.create_instance_buffer(&trees, n);
    let mut pair = image::RgbImage::new(2560, 720);
    for (i, hook) in ["", HAZE].into_iter().enumerate() {
        let r = &mut e.renderer;
        assert_eq!(r.set_imposter_atmosphere(hook), 0);
        r.begin_frame_at(i as f64);
        r.set_imposter_lod_bias(0.1);
        r.begin_mode_3d(0., 118., 0., 0., 80., -1000., 0., 1., 0., 16., 0.);
        r.set_ambient_light(255., 245., 229., 0.65);
        r.set_directional_light(0., 1., 0., 255., 255., 255., 0.);
        r.submit_material_draw_instanced_at(material, 4, 0, (forest, n), [0.; 3], 0.);
        r.submit_material_draw_instanced_at(material, 5, 0, (identity, 1), [0.; 3], 0.);
        let shot = finish(&mut e);
        let counts = split::counts(&e.renderer, 0);
        eprintln!("hill {i}: {} meshes, {} impostors", counts[0], counts[1]);
        assert_eq!(counts[0], 0);
        assert!(counts[1] > 1000);
        let frame = image::RgbImage::from_raw(1280, 720, shot.rgb).unwrap();
        image::imageops::replace(&mut pair, &frame, i as i64 * 1280, 0);
    }
    std::fs::create_dir_all("../../target/haze").unwrap();
    pair.save("../../target/haze/hill.png").unwrap();
}
