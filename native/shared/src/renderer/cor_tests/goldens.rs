use super::{capture::*, *};

const SIZE: u32 = 256;

fn image(r: &Renderer, cor: bool, shadow: bool, motion: bool) -> Vec<u8> {
    let source = base(shadow, cor);
    let fs = if shadow {
        "@fragment fn capture()->@location(0) vec4<f32>{return vec4<f32>(1.0);}"
    } else if motion {
        r#"@fragment fn capture(v:VertexOutputScene)->@location(0) vec4<f32>{
            let vel = (v.curr_clip.xy/v.curr_clip.w - v.prev_clip.xy/v.prev_clip.w)*0.5;
            return vec4<f32>(vec2<f32>(0.5)+vel*5.0,0.5,1.0);
        }"#
    } else {
        r#"@fragment fn capture(v:VertexOutputScene)->@location(0) vec4<f32>{
            let shade = 0.4+0.6*abs(dot(normalize(v.normal),normalize(vec3<f32>(0.45,0.4,1.0))));
            return vec4<f32>(shade*vec3<f32>(0.32,0.78,1.0),1.0);
        }"#
    };
    let p = pipeline(
        r,
        shadow,
        cor,
        source + fs,
        if shadow {
            "vs_shadow_skinned"
        } else {
            "vs_main_scene"
        },
        false,
    );
    let tex = texture(r, SIZE, SIZE, gpu::TextureFormat::Rgba8Unorm);
    let view = tex.create_view(&Default::default());
    let mut enc = r.device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_render(&gpu::RenderTargets {
            label: Some("cor_golden"),
            color: &[Some(gpu::ColorTarget::new(
                &view,
                gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                gpu::StoreOp::Store,
            ))],
            depth: None,
            timestamps: None,
        });
        pass.set_pipeline(&p);
        bind(r, &mut pass, shadow, cor);
        pass.draw_indexed(0..mesh(r, cor).index_count, 0, 0..1);
    }
    let b = r.record_quality_texture(
        &mut enc,
        &tex,
        "cor",
        quality_readback::ReadbackKind::Rgba8,
        gpu::TextureAspect::All,
        4,
    );
    r.queue.submit([enc.finish()]);
    read(r, &b.buffer)
}

fn golden(name: &str, rgba: &[u8]) {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/golden/{name}.png"));
    if std::env::var("BLOOM_UPDATE_GOLDEN").as_deref() == Ok("1") {
        image::save_buffer(&path, rgba, SIZE, SIZE, image::ColorType::Rgba8).unwrap();
        return;
    }
    let expected = image::open(path).unwrap().to_rgba8();
    assert_eq!(expected.dimensions(), (SIZE, SIZE));
    let outliers = rgba
        .chunks_exact(4)
        .zip(expected.pixels())
        .filter(|(p, q)| p.iter().zip(q.0).any(|(&a, b)| a.abs_diff(b) > 4))
        .count();
    assert!(outliers < 64, "{name}: {outliers} outliers");
}

fn area(v: &[Point]) -> f32 {
    let ring = &v[SIDES * (RINGS / 2)..];
    (0..SIDES)
        .map(|i| cross(ring[i], ring[(i + 1) % SIDES])[1])
        .sum::<f32>()
        .abs()
        * 0.5
}

fn center(ring: &[Point]) -> Point {
    std::array::from_fn(|k| ring.iter().map(|p| p[k]).sum::<f32>() / SIDES as f32)
}

// Split each triangular prism into three signed tetrahedra. Count a fold back
// through the inner surface as lost volume, even where triangles overlap.
fn elbow(v: &[Point]) -> [f32; 3] {
    let tetra = |a, b, c, d| dot(sub(b, a), cross(sub(c, a), sub(d, a))) / 6.;
    let (mut inner, mut outer) = (0., 0.);
    for row in 8..24 {
        let a = &v[row * SIDES..(row + 1) * SIDES];
        let b = &v[(row + 1) * SIDES..(row + 2) * SIDES];
        let (p, q) = (center(a), center(b));
        for i in 0..SIDES {
            let j = (i + 1) % SIDES;
            let vol =
                tetra(p, a[j], a[i], q) + tetra(q, a[j], a[i], b[i]) + tetra(q, a[j], b[i], b[j]);
            if (SIDES / 4..3 * SIDES / 4).contains(&i) {
                inner += vol;
            } else {
                outer += vol;
            }
        }
    }
    let ring = &v[SIDES * (RINGS / 2)..SIDES * (RINGS / 2 + 1)];
    [inner, outer, length(sub(ring[0], center(ring)))]
}

#[test]
fn cor_wrist_elbow_shadow_and_motion() {
    let Some(mut r) = renderer(false) else { return };
    let fixture = cylinder(SIDES, RINGS);
    let count = fixture.vertices.len() as u32;
    let rest = fixture.vertices.positions();
    let [inner, outer, radius] = elbow(rest);
    let mut losses = Vec::new();
    let mut folds = Vec::new();
    let pose = |axis, angle| {
        [IDENTITY_MAT4, rotation(axis, angle)].map(|mut m| {
            m[3][2] = 0.5;
            m
        })
    };
    for cor in [false, true] {
        cache(&mut r, &fixture, cor);
        stage(&mut r, cor, pose(1, 130.));
        stage(&mut r, cor, pose(1, 170.));
        let wrist = image(&r, cor, false, false);
        golden(if cor { "cor_wrist" } else { "cor_wrist_lbs" }, &wrist);
        let ratio = area(&points(&r, false, cor, count)[0]) / area(rest);
        eprintln!("CoR {cor}, wrist area retained {:.2}%", ratio * 100.);
        if cor {
            assert!(ratio >= 0.9);
            let shadow = image(&r, true, true, false);
            assert!(
                shadow
                    .chunks_exact(4)
                    .zip(wrist.chunks_exact(4))
                    .filter(|(a, b)| a[3] != b[3])
                    .count()
                    < 4
            );
            golden("cor_shadow", &shadow);
            let motion = image(&r, true, false, true);
            golden("cor_motion", &motion);
            assert!(motion
                .chunks_exact(4)
                .any(|p| p[3] > 0 && p[0].abs_diff(128) > 20));
            stage(&mut r, true, pose(1, 170.));
            let stopped = image(&r, true, false, true);
            assert!(stopped
                .chunks_exact(4)
                .all(|p| p[3] == 0 || p[0].abs_diff(128) <= 1 && p[1].abs_diff(128) <= 1));
        } else {
            assert!(ratio < 0.02);
        }
        stage(&mut r, cor, pose(2, 110.));
        golden(
            if cor { "cor_elbow" } else { "cor_elbow_lbs" },
            &image(&r, cor, false, false),
        );
        let [inside, outside, bulge] = elbow(&points(&r, false, cor, count)[0]);
        let loss = 1. - (inside + outside) / (inner + outer);
        eprintln!("CoR {cor}, inner loss {:.2}%, outer volume change {:+.2}%, outer radius {:+.2}%, total loss {:.2}%",100.*(1.-inside/inner),100.*(outside/outer-1.),100.*(bulge/radius-1.),100.*loss);
        assert!(bulge <= radius * 1.05);
        losses.push(loss);
        folds.push(1.0 - inside / inner);
    }
    assert!(folds[1] < folds[0]);
    assert!(losses[1] < losses[0]);
}
