//! Run with cargo test --release --lib imposter::proof -- --ignored --nocapture
use super::*;
use crate::{
    engine::EngineState,
    models::{MeshData, ModelData},
    staging::{StagedModel, StagedTexture},
};
use std::{fmt::Write, sync::Arc};
const W: u32 = 1920;
const H: u32 = 1080;
const ROOT: &str = "../../target/imposter";
const TREE: V = [-6., 0., 0.];
const TOWN: V = [7., 0., 0.];

#[derive(Default)]
struct Geometry(Vec<Vertex3D>, Vec<u32>);
impl Geometry {
    fn quad(&mut self, c: V, u: V, v: V, color: V) {
        let n = unit(cross(u, v));
        let start = self.0.len() as u32;
        for [x, y] in [[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]] {
            self.0.push(Vertex3D {
                position: from_fn(|i| c[i] + x * u[i] + y * v[i]),
                normal: n,
                color: [color[0], color[1], color[2], 1.],
                uv: [(1. + x) * 0.5, (1. - y) * 0.5],
                tangent: [0.; 4],
                weights: [0.; 4],
                joints: [0.; 4],
            });
        }
        self.1.extend([0, 1, 2, 0, 2, 3].map(|i| start + i));
    }
    fn block(&mut self, c: V, half: V, color: V) {
        let axes: [V; 3] = from_fn(|i| from_fn(|j| if i == j { half[i] } else { 0. }));
        for i in 0..3 {
            for sign in [-1., 1.] {
                self.quad(
                    from_fn(|k| c[k] + axes[i][k] * sign),
                    axes[(i + 1) % 3].map(|f| f * sign),
                    axes[(i + 2) % 3],
                    color,
                );
            }
        }
    }
    fn mesh(self, leaf: bool) -> MeshData {
        MeshData {
            material_name: None,
            vertices: self.0.into(),
            secondary_tex_coords: None,
            fabric: None,
            indices: self.1,
            texture_idx: leaf.then_some(1),
            normal_texture_idx: None,
            metallic_roughness_texture_idx: None,
            specular_glossiness_factor: None,
            emissive_texture_idx: None,
            occlusion_texture_idx: None,
            metallic_factor: 0.,
            roughness_factor: 0.92,
            emissive_factor: [0.; 3],
            alpha_mode: if leaf {
                MaterialAlphaMode::Mask
            } else {
                MaterialAlphaMode::Opaque
            },
            alpha_cutoff: if leaf { 0.5 } else { 0. },
            alpha_coverage_mips: leaf,
            double_sided: leaf,
            transmission: Default::default(),
            layered_pbr: Default::default(),
            texture_params: Default::default(),
            morph: None,
        }
    }
}
fn source(building: bool) -> StagedModel {
    let mut g = Geometry::default();
    let mut textures = vec![];
    let mut meshes = vec![];
    if building {
        for (x, z, h, w) in [
            (-4., -1., 5., 2.2),
            (0., -2., 8., 1.8),
            (3.8, 0., 4., 2.),
            (-1., 2., 3., 1.8),
        ] {
            let plaster = [0.78, 0.54, 0.32];
            g.block([x, h * 0.5 - 0.15, z], [w, h * 0.5 + 0.15, 1.8], plaster);
            for side in [-1., 1.] {
                g.block(
                    [x + side * (w - 0.5), h * 0.5, z + 2.2],
                    [0.5, h * 0.5, 0.45],
                    plaster,
                );
            }
            g.block([x, h - 0.4, z + 2.2], [w, 0.4, 0.45], plaster);
            g.block(
                [x, h + 0.08, z + 0.35],
                [w + 0.14, 0.1, 2.38],
                [0.56, 0.25, 0.12],
            );
            g.block([x, 1., z + 1.81], [0.55, 1., 0.02], [0.16, 0.08, 0.04]);
        }
        meshes.push(g.mesh(false));
    } else {
        let mut seed = 42u32;
        let mut rand = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed as f32 / u32::MAX as f32 * 2. - 1.
        };
        g.block([0., 2., 0.], [0.38, 2.35, 0.38], [0.24, 0.12, 0.046]);
        let mut leaves = Geometry::default();
        for centre in [
            [-1.6, 4., 0.2],
            [1.5, 4.4, -0.5],
            [0., 5., 1.3],
            [0.2, 5.6, -1.3],
            [0., 6.4, 0.],
            [-1.2, 5.6, -0.4],
            [1.4, 5.5, 0.6],
        ] {
            for _ in 0..64 {
                let v = unit([rand(), rand(), rand()]);
                let r = rand().abs().cbrt() * 1.45;
                let c = from_fn(|i| centre[i] + r * v[i]);
                let normal = unit([rand(), rand(), rand()]);
                let right = unit(cross(normal, [0., 1., 0.]));
                let up = cross(normal, right);
                leaves.quad(
                    c,
                    right.map(|x| x * 0.42),
                    up.map(|x| x * 0.29),
                    [0.62 + 0.2 * rand(), 0.86 + rand() * 0.13, 0.58],
                );
            }
        }
        meshes.extend([g.mesh(false), leaves.mesh(true)]);
        let mut data = vec![];
        for y in 0..64 {
            for x in 0..64 {
                let (x, y) = (x as f32 / 32. - 1., y as f32 / 32. - 1.);
                let mut leaf = false;
                for j in -2..=2 {
                    let u = x - j as f32 * 0.35;
                    let v = y + 0.8 * u;
                    leaf |= (u / 0.152).powi(2) + (v / 0.83).powi(2) < 1.;
                }
                data.extend([138, 172, 78, if leaf { 255 } else { 0 }]);
            }
        }
        textures.push(StagedTexture {
            width: 64,
            height: 64,
            data,
            is_normal: false,
            is_srgb: true,
            alpha_coverage_reference: Some(0.5),
            compressed: None,
            source: None,
            feeds_alpha_mask: true,
        });
    }
    let n = meshes.len();
    StagedModel {
        model: ModelData {
            meshes: meshes.into_iter().map(Arc::new).collect(),
            mesh_transforms: vec![IDENTITY_MAT4; n],
            mesh_cast_shadows: vec![true; n],
            mesh_sources: vec![None; n],
            mesh_joints: vec![],
            skin_lod: Default::default(),
            bbox_min: [-4., -0.4, -4.],
            bbox_max: [4., 8.4, 4.],
            source_geometry_sha256: None,
        },
        textures,
        file: None,
    }
}
fn tree_mesh(src: &StagedModel) -> MeshData {
    // One cutout primitive for trunk and cards. Negative U identifies
    // solid vertices, so both versions use the same leaf mask.
    let mut g = Geometry::default();
    for (i, m) in src.model.meshes.iter().enumerate() {
        let start = g.0.len() as u32;
        g.1.extend(m.indices.iter().map(|j| j + start));
        for mut v in m.vertices.to_vertices() {
            if i == 0 {
                v.uv[0] = -1.;
            }
            g.0.push(v);
        }
    }
    g.mesh(false)
}
fn height(x: f32, z: f32) -> f32 {
    let t = ((x * x + z * z).sqrt() - 18.).max(0.);
    (t / 42.).min(1.)
        * (3. * (0.05 * x).sin() + 2. * (0.099 * z).sin() - 0.05 * z
            + 0.035 * x * (0.023 * z).cos())
}
fn ground() -> MeshData {
    let mut g = Geometry::default();
    for j in -100..=100 {
        for i in -100..=100 {
            let x = i as f32 * 6.;
            let z = j as f32 * 6.;
            let h = height(x, z);
            let n = unit([
                height(x - 1., z) - height(x + 1., z),
                2.,
                height(x, z - 1.) - height(x, z + 1.),
            ]);
            let k = g.0.len() as u32;
            g.0.push(Vertex3D {
                position: [x, h, z],
                normal: n,
                color: [0.37, 0.39, 0.15, 1.],
                uv: [0.; 2],
                tangent: [0.; 4],
                weights: [0.; 4],
                joints: [0.; 4],
            });
            if i < 100 && j < 100 {
                g.1.extend([k, k + 201, k + 1, k + 201, k + 202, k + 1]);
            }
        }
    }
    g.mesh(false)
}
fn headless(timing: bool, width: u32, height: u32) -> Option<EngineState> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::all(),
        ..crate::gpu_env::descriptor()
    });
    let adapter = crate::test_device::found(
        "imposter: no adapter",
        pollster::block_on(instance.request_adapter(&Default::default())).ok(),
    )?;
    eprintln!("{:?}", adapter.get_info());
    let codec = adapter.features()
        & (gpu::Features::TEXTURE_COMPRESSION_BC | gpu::Features::TEXTURE_COMPRESSION_ASTC);
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        required_features: codec
            | if timing {
                gpu::Features::TIMESTAMP_QUERY
            } else {
                gpu::Features::empty()
            },
        ..Default::default()
    }))
    .unwrap();
    let mut e = EngineState::new(Renderer::new_headless(device, queue, width, height));
    e.set_quality_fixed_timestep(Some(1. / 60.));
    let r = &mut e.renderer;
    r.set_taa_enabled(false);
    r.set_ssao_enabled(false);
    r.set_motion_blur_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_ssr_enabled(false);
    r.set_bloom_enabled(false);
    r.set_fog_density(0.);
    r.set_render_scale(1.);
    r.set_manual_exposure(1.);
    Some(e)
}
fn engine(timing: bool) -> EngineState {
    let mut e = headless(timing, W, H).unwrap();
    let r = &mut e.renderer;
    assert!(r
        .device
        .features()
        .contains(gpu::Features::TEXTURE_COMPRESSION_BC));
    r.set_shadows_enabled(true);
    r.set_shadows_always_fresh(true);
    r.set_procedural_sky(true, 1., 1., 0.25);
    for building in [false, true] {
        let mut src = source(building);
        let raw = cook::bake(&src, building, 13, 128).unwrap();
        let bytes = bc7(&raw, building);
        let id = r.load_imposter(bytes);
        assert_eq!(id, 1 + building as u32);
        eprintln!("asset {id}: {} bytes", bytes.len() - HEADER);
        if !building {
            let t = &src.textures[0];
            let tex = r.register_texture_kind_with_alpha_coverage(
                t.width,
                t.height,
                &t.data,
                false,
                Some(0.5),
            );
            Arc::make_mut(&mut src.model.meshes[1]).texture_idx = Some(tex);
        }
        assert!(r.cache_model_data(id as u64, &src.model));
    }
    assert!(r.cache_model_if_static(3, &[ground()]));
    e
}
fn start(e: &mut EngineState, d: f32, sun: V) {
    e.begin_frame();
    let r = &mut e.renderer;
    r.begin_mode_3d(0., 4. + d * 0.055, d, 0., 4., 0., 0., 1., 0., 60., 0.);
    r.set_ambient_light(192., 216., 255., 0.27);
    let [x, y, z] = unit(sun);
    r.set_sun_direction(x, y, z, 1.);
    r.set_directional_light(x as f64, y as f64, z as f64, 255., 235., 200., 3.2);
}
struct Shot {
    rgb: Vec<u8>,
    depth: Vec<f32>,
}
fn finish(e: &mut EngineState) -> Shot {
    e.renderer.screenshot_requested = true;
    e.end_frame();
    let r = &mut e.renderer;
    let (w, h, bytes) = r.screenshot_data.take().unwrap();
    assert_eq!((w, h), r.render_extent());
    let rgb = bytes
        .chunks_exact(4)
        .flat_map(|b| [b[2], b[1], b[0]])
        .collect();
    Shot {
        rgb,
        depth: depth(r),
    }
}
fn depth(r: &Renderer) -> Vec<f32> {
    let mut enc = r.device.create_command_encoder(&Default::default());
    let read = r.record_quality_texture(
        &mut enc,
        &r.depth_texture,
        "surface",
        quality_readback::ReadbackKind::Depth,
        gpu::TextureAspect::DepthOnly,
        4,
    );
    r.queue.submit([enc.finish()]);
    let bytes = read_bytes(r, &read.buffer);
    assert_eq!(read.padded_bytes_per_row, read.width * 4);
    bytemuck::cast_slice(&bytes).to_vec()
}

#[test]
fn imposter_lod_covers_once_across_resize() {
    let Some(mut e) = headless(false, 192, 192) else {
        return;
    };
    let src = source(true);
    let r = &mut e.renderer;
    r.set_platform_upscaler(false);
    assert!(r.cache_model_data(1, &src.model));
    let id = r.load_imposter(&cook::bake(&src, true, 5, 64).unwrap());
    assert_ne!(id, 0);

    // Replay the same jitter sequence for each side. Reading separate depth
    // buffers exposes overlaps that depth testing a combined draw would hide.
    let mut replay = |key, mesh: bool, fade: bool| {
        e.renderer.resize(192, 192, 192, 192);
        e.renderer.set_taa_enabled(false);
        let mut masks = Vec::new();
        for (frame, time) in [0., 1., 1.05, 1.10, 1.15, 1.20].into_iter().enumerate() {
            let r = &mut e.renderer;
            if frame == 1 {
                r.set_taa_enabled(true);
            }
            if frame == 4 {
                let before = r.draw_frame;
                r.resize(256, 192, 256, 192);
                assert_eq!(r.draw_frame, before);
            }
            r.begin_frame_at(time);
            assert_eq!(r.taa_frame_index, [0, 0, 1, 2, 0, 1][frame]);
            r.begin_mode_3d(0., 5., 16., 0., 4., 0., 0., 1., 0., 60., 0.);
            if fade {
                r.set_imposter_lod_bias(if frame == 0 { 1. } else { 0.1 });
                r.draw_imposter_lod(1, id, key, [0.; 3], 0., 1., 2.);
                if frame >= 2 {
                    let a = r.imposters.as_mut().unwrap().assets.get_mut(&id).unwrap();
                    assert_eq!((r.model_draw_commands.len(), a.instances.len()), (1, 1));
                    if mesh {
                        a.instances.clear();
                        a.keys.clear();
                    } else {
                        r.model_draw_commands.clear();
                    }
                }
            } else if mesh {
                r.draw_model_cached_rotated(1, [0.; 3], 1., 0., [1.; 4]);
            } else {
                assert!(r.draw_imposter(id, key, [0.; 3], 0., 1.));
            }
            e.end_frame();
            if frame >= 2 {
                masks.push(depth(&e.renderer));
            }
        }
        masks
    };
    let far = replay(1, false, true);
    let near = replay(2, true, true);
    let mesh = replay(3, true, false);
    let quad = replay(4, false, false);
    let (mut holes, mut overlaps) = (0, 0);
    for i in 0..far.len() {
        let mut counts = [0; 4];
        for p in 0..mesh[i].len() {
            if mesh[i][p] < 1. && quad[i][p] < 1. {
                counts[(near[i][p] < 1.) as usize + 2 * (far[i][p] < 1.) as usize] += 1;
            }
        }
        let [empty, mesh_only, quad_only, both] = counts;
        eprintln!(
            "frame {}: {empty} holes, {both} overlaps, {mesh_only} mesh, {quad_only} impostor",
            i + 2
        );
        assert!(mesh_only + both > 100 && quad_only + both > 100);
        holes += empty;
        overlaps += both;
    }
    assert_eq!((holes, overlaps), (0, 0), "(holes, overlaps)");
}
fn read_bytes(r: &Renderer, b: &gpu::Buffer) -> Vec<u8> {
    let slice = b.slice(..);
    slice.map_async(gpu::MapMode::Read, |result| result.unwrap());
    let _ = r.device.poll(gpu::PollType::wait_indefinitely());
    let data = slice.get_mapped_range().to_vec();
    b.unmap();
    data
}
fn shot(e: &mut EngineState, d: f32, sun: V, mode: u32, town: bool) -> Shot {
    start(e, d, sun);
    let r = &mut e.renderer;
    r.draw_model_cached(3, [0.; 3], 1., [1.; 4]);
    for (i, p) in [TREE, TOWN]
        .into_iter()
        .enumerate()
        .take(if town { 2 } else { 1 })
    {
        let id = i as u32 + 1;
        let yaw = if i == 0 { 0. } else { 0.24 };
        match mode {
            1 => r.draw_model_cached_rotated(id as u64, p, 1., yaw, [1.; 4]),
            2 | 4 | 6 => {
                assert!(r.draw_imposter(id + mode - 2, 1, p, yaw, 1.));
            }
            3 => r.draw_imposter_lod(id as u64, id, 1, p, yaw, 1., 6.24),
            _ => {}
        }
    }
    finish(e)
}
fn luma(s: &Shot, i: usize) -> f32 {
    let c = &s.rgb[3 * i..];
    (0.2126 * c[0] as f32 + 0.7152 * c[1] as f32 + 0.0722 * c[2] as f32) / 255.
}
fn stats(s: &Shot, ground: &Shot, tree: bool, d: f32) -> [f32; 5] {
    let mut all = vec![];
    let mut top = vec![];
    for (i, &z) in s.depth.iter().enumerate() {
        let x = i as u32 % W;
        if z >= ground.depth[i] || (x < W / 2) != tree {
            continue;
        }
        all.push(luma(s, i));
        if !tree || ((i as u32 / W) as f32) < H as f32 * 0.5 + 1.7 * 935. / d {
            top.push(luma(s, i));
        }
    }
    top.sort_by(f32::total_cmp);
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
    let n = (top.len() / 3).max(1);
    assert!(all.len() > 5);
    let dark = mean(&top[..n]);
    let bright = mean(&top[top.len() - n..]);
    [mean(&all), bright, dark, bright - dark, all.len() as f32]
}
#[test]
#[ignore]
fn hill() {
    let mut e = engine(false);
    let astc = e
        .renderer
        .device
        .features()
        .contains(gpu::Features::TEXTURE_COMPRESSION_ASTC);
    for building in [false, true] {
        let raw = cook::bake(&source(building), building, 13, 128).unwrap();
        assert_eq!(e.renderer.load_imposter(&raw), 3 + building as u32);
        precision(&raw, bc7(&raw, building), "bc7");
    }
    if astc {
        for building in [false, true] {
            let raw = cook::bake(&source(building), building, 13, 128).unwrap();
            let bytes = package(&raw, "astc");
            precision(&raw, &bytes, "astc");
            assert_eq!(e.renderer.load_imposter(&bytes), 5 + building as u32);
        }
    }
    let mut quality = String::from(
        "m,sun,asset,format,shared_pixels,absolute_luma_error_255,streak_255,pier,recess\n",
    );
    std::fs::create_dir_all(ROOT).unwrap();
    let mut csv = String::from("m,sun,asset,representation,mean,bright,dark,contrast,pixels\n");
    for d in [100., 150., 300., 600.] {
        for (name, sun) in [
            ("east", [1., 0.28, 0.24]),
            ("noon", [0.1, 1., 0.25]),
            ("west", [-1., 0.28, 0.24]),
        ] {
            let bg = shot(&mut e, d, sun, 0, true);
            let mut pair = vec![0; (W * H * 6) as usize];
            let raw = shot(&mut e, d, sun, 4, true);
            for (mode, format) in [(1, "mesh"), (2, "bc7"), (6, "astc")] {
                if mode == 6 && !astc {
                    continue;
                }
                let _ = shot(&mut e, d, sun, mode, true);
                let s = shot(&mut e, d, sun, mode, true);
                for tree in [true, false] {
                    let asset = if tree { "tree" } else { "block" };
                    let mut count = 0;
                    let mut total = 0.;
                    for (i, &z) in s.depth.iter().enumerate() {
                        if (i as u32 % W < W / 2) == tree
                            && z < bg.depth[i]
                            && raw.depth[i] < bg.depth[i]
                        {
                            count += 1;
                            total += (luma(&s, i) - luma(&raw, i)).abs() as f64;
                        }
                    }
                    let mut metrics = String::from(",,");
                    if !tree && name == "east" && d <= 150. {
                        let [hp, pier, recess] = wall(&s, d);
                        metrics = format!("{hp:.4},{pier:.5},{recess:.5}");
                    }
                    writeln!(
                        quality,
                        "{d},{name},{asset},{format},{count},{:.5},{metrics}",
                        255. * total / count as f64
                    )
                    .unwrap();
                    if mode == 6 {
                        continue;
                    }
                    let [m, b, a, c, n] = stats(&s, &bg, tree, d);
                    writeln!(
                        csv,
                        "{d},{name},{},{},{m:.5},{b:.5},{a:.5},{c:.5},{n}",
                        if tree { "tree" } else { "block" },
                        if mode == 1 { "mesh" } else { "imposter" }
                    )
                    .unwrap();
                }
                if mode == 6 {
                    continue;
                }
                for (i, row) in s.rgb.chunks_exact(3 * W as usize).enumerate() {
                    let k = (2 * i + mode as usize - 1) * W as usize * 3;
                    pair[k..k + row.len()].copy_from_slice(row);
                }
            }
            image::save_buffer(
                format!("{ROOT}/{d}-{name}.png"),
                &pair,
                W * 2,
                H,
                image::ColorType::Rgb8,
            )
            .unwrap();
        }
    }
    crops();
    std::fs::write(format!("{ROOT}/quality.csv"), quality).unwrap();
    std::fs::write(format!("{ROOT}/pictures.csv"), &csv).unwrap();
    eprintln!("{csv}");
}

// A dedicated buffer lets all 10k trees cast, beyond the scene's per-cascade cap.
fn mesh_pass<'a>(
    r: &'a Renderer,
    pass: &mut gpu::RenderPass<'a>,
    shadow: bool,
    group: &'a gpu::BindGroup,
) {
    for (i, m) in r.model_gpu_cache[&1].as_ref().unwrap().iter().enumerate() {
        let geo = r.gpu_driven.mesh_draw(&m.geometry, m.index_count);
        let leaf = m.alpha_mode == MaterialAlphaMode::Mask;
        if shadow {
            pass.set_pipeline(r.shadow_caster_pipeline(leaf as u8, geo.layout));
            if leaf {
                pass.set_bind_group(1, m.shadow_cutout_bg.as_ref().unwrap(), &[]);
            }
        } else {
            pass.set_pipeline(r.scene_pipeline.get_leaf(geo.layout, leaf).for_skin(false));
            pass.set_bind_group(1, &r.lighting_bind_group, &[]);
            pass.set_bind_group(2, &m.material_bg, &[]);
            pass.set_bind_group(3, &r.joint_bind_group, &[]);
        }
        pass.set_vertex_buffer(0, geo.vertex.slice(..));
        bind_skin_zero(pass, geo.layout, 1, r.gpu_driven.skin_zero());
        pass.set_index_buffer(geo.index.slice(..), geo.index.format());
        for cmd in r.model_draw_commands.iter().filter(|cmd| cmd.mesh_idx == i) {
            if shadow {
                pass.set_bind_group(
                    0,
                    group,
                    &[cmd.uniform_slot as u32 * crate::shadows::SHADOW_UNIFORM_STRIDE],
                );
            } else {
                pass.set_bind_group(0, &r.model_uniform_bind_groups[cmd.uniform_slot], &[]);
            }
            pass.draw_indexed(geo.index_range(), geo.base_vertex, 0..1);
        }
    }
}

#[test]
#[ignore]
fn cost() {
    let mut e = engine(true);
    let sun = [0., 1., 1.];
    let _ = shot(&mut e, 400., sun, 0, false);
    let mut report = String::from("instances,representation,pass,q1_ms,median_ms,q3_ms\n");
    for count in [1000, 10000] {
        start(&mut e, 400., sun);
        let r = &mut e.renderer;
        let vp = mat4_multiply(
            util::mat4_ortho(-320., 320., -180., 180., 1., 1400.),
            util::mat4_look_at([0., 500., 500.], [0.; 3], [0., 1., 0.]),
        );
        for i in 0..count {
            let pos = [
                ((i % 125) as f32 - 62.) * 5.,
                0.,
                ((i / 125) as f32 - 39.) * 5.,
            ];
            r.draw_model_cached(1, pos, 0.65, [1.; 4]);
            r.draw_imposter(1, i + 1, pos, 0., 0.65);
        }
        r.prepare_imposters();
        r.flush_model_uniforms();
        let stride = crate::shadows::SHADOW_UNIFORM_STRIDE as usize;
        let mut data = vec![0u8; r.model_draw_commands.len() * stride];
        for cmd in &r.model_draw_commands {
            let u = crate::shadows::ShadowUniforms {
                model: cmd.model,
                light_vp: vp,
                misc: [0.; 4],
                wind: [0.; 4],
            };
            let i = cmd.uniform_slot * stride;
            data[i..i + std::mem::size_of_val(&u)].copy_from_slice(bytemuck::bytes_of(&u));
        }
        let buf = r
            .device
            .create_buffer_init(&gpu::util::BufferInitDescriptor {
                label: None,
                usage: gpu::BufferUsages::UNIFORM,
                contents: &data,
            });
        let group = r.device.create_bind_group(&gpu::BindGroupDescriptor {
            label: None,
            layout: &r.shadow_map.uniform_layout,
            entries: &[gpu::BindGroupEntry {
                binding: 0,
                resource: gpu::BindingResource::Buffer(gpu::BufferBinding {
                    buffer: &buf,
                    offset: 0,
                    size: std::num::NonZeroU64::new(std::mem::size_of::<
                        crate::shadows::ShadowUniforms,
                    >() as u64),
                }),
            }],
        });
        let buffer = |usage| {
            r.device.create_buffer(&gpu::BufferDescriptor {
                label: None,
                size: 256,
                usage,
                mapped_at_creation: false,
            })
        };
        let queries = r.device.create_query_set(&gpu::QuerySetDescriptor {
            label: None,
            ty: gpu::QueryType::Timestamp,
            count: 4,
        });
        let resolve = buffer(gpu::BufferUsages::QUERY_RESOLVE | gpu::BufferUsages::COPY_SRC);
        let staging = buffer(gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ);
        let views = skin_scattering::main_pass_targets(None)
            .iter()
            .map(|t| {
                r.device
                    .create_texture(&gpu::TextureDescriptor {
                        label: None,
                        size: gpu::Extent3d {
                            width: W,
                            height: H,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: gpu::TextureDimension::D2,
                        format: t.as_ref().unwrap().format,
                        usage: gpu::TextureUsages::RENDER_ATTACHMENT,
                        view_formats: &[],
                    })
                    .create_view(&Default::default())
            })
            .collect::<Vec<_>>();
        let colors = views
            .iter()
            .map(|v| {
                Some(gpu::ColorTarget::new(
                    v,
                    gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                    gpu::StoreOp::Store,
                ))
            })
            .collect::<Vec<_>>();
        let mut times = [(); 2].map(|_| [(); 2].map(|_| Vec::<f64>::new()));
        for frame in 0..144 {
            let mode = frame % 2;
            let mut enc = r.device.create_command_encoder(&Default::default());
            for i in 0..2 {
                let mut pass = enc.begin_render(&gpu::RenderTargets {
                    label: Some("imposter timing"),
                    color: if i == 0 { &colors } else { &[] },
                    depth: Some(gpu::DepthTarget::new(
                        &r.depth_view,
                        gpu::LoadOp::Clear(1.),
                        gpu::StoreOp::Store,
                    )),
                    timestamps: Some(gpu::RenderPassTimestampWrites {
                        query_set: &queries,
                        beginning_of_pass_write_index: Some(i * 2),
                        end_of_pass_write_index: Some(i * 2 + 1),
                    }),
                });
                let sys = r.imposters.as_ref().unwrap();
                if mode == 0 {
                    mesh_pass(r, &mut pass, i == 1, &group)
                } else if i == 0 {
                    sys.draw(&mut pass, &r.lighting_bind_group)
                } else {
                    sys.shadow(&mut pass, &r.queue, 0, vp)
                }
            }
            enc.resolve_query_set(&queries, 0..4, &resolve, 0);
            enc.copy_buffer_to_buffer(&resolve, 0, &staging, 0, 32);
            r.queue.submit([enc.finish()]);
            let bytes = read_bytes(r, &staging);
            let ticks: [u64; 4] = bytemuck::pod_read_unaligned(&bytes[..32]);
            if frame >= 16 {
                for (i, pair) in ticks.chunks_exact(2).enumerate() {
                    assert!(pair[1] > pair[0]);
                    times[mode][i].push(
                        (pair[1] - pair[0]) as f64 * r.queue.get_timestamp_period() as f64 * 1e-6,
                    );
                }
            }
        }
        for (label, sets) in ["mesh", "imposter"].into_iter().zip(&mut times) {
            for (pass, v) in ["camera", "shadow"].into_iter().zip(sets) {
                v.sort_by(f64::total_cmp);
                let q = |i: usize| (v[i] + v[i - 1]) * 0.5;
                writeln!(
                    report,
                    "{count},{label},{pass},{:.5},{:.5},{:.5}",
                    q(16),
                    q(32),
                    q(48)
                )
                .unwrap();
            }
        }
        eprintln!("{report}");
    }
    std::fs::create_dir_all(ROOT).unwrap();
    std::fs::write(format!("{ROOT}/timing.csv"), report).unwrap();
}

fn trunk(s: &Shot, bg: &Shot, r: &Renderer) -> (i32, f32) {
    let [x, y, _, w] = mat4_mul_vec4(&r.current_vp_matrix, &[TREE[0], 0., 0., 1.]);
    let col = ((x / w + 1.) * W as f32 * 0.5) as usize;
    let row = ((1. - y / w) * H as f32 * 0.5) as usize;
    for j in (row - 5..=row + 3).rev() {
        let k = j * W as usize + col;
        if s.depth[k] < bg.depth[k] {
            let p = mat4_mul_vec4(
                &mat4_transpose(r.current_inv_proj_matrix),
                &[0., 0., s.depth[k], 1.],
            );
            return (j as i32, -p[2] / p[3]);
        }
    }
    panic!("no trunk at terrain");
}
#[test]
#[ignore]
fn crossings() {
    let mut e = engine(false);
    let sun = [0.1, 1., 0.25];
    let mut report = String::new();
    let backgrounds = [130., 170.].map(|d| {
        let bg = shot(&mut e, d, sun, 0, false);
        let mesh = shot(&mut e, d, sun, 1, false);
        let far = shot(&mut e, d, sun, 2, false);
        let a = trunk(&mesh, &bg, &e.renderer);
        let b = trunk(&far, &bg, &e.renderer);
        writeln!(report, "{d} m, trunk (row, m) mesh {a:?}, imposter {b:?}").unwrap();
        assert_eq!(a.0, b.0);
        // Allow one screen pixel at the tree, including depth quantisation.
        assert!((a.1 - b.1).abs() < d / 935., "{report}");
        bg
    });
    // Keep submitting the same placement without intervening reference frames.
    for _ in 0..3 {
        let _ = shot(&mut e, 130., sun, 3, false);
    }
    for index in [1, 0, 1, 0] {
        let d = [130., 170.][index];
        let mut means = vec![];
        for _ in 0..34 {
            let s = shot(&mut e, d, sun, 3, false);
            means.push(stats(&s, &backgrounds[index], true, d)[0]);
        }
        let delta = (means[0] - means[16]).abs() * 255.;
        writeln!(
            report,
            "{d} m, frame 0 → 16 {:.5} → {:.5}, change {delta:.3}/255",
            means[0], means[16]
        )
        .unwrap();
        assert!(delta <= 2., "{report}");
    }
    let sun = [1., 0.9, 0.2];
    let bg = shot(&mut e, 38., sun, 0, false);
    for mode in [1, 2] {
        let _ = shot(&mut e, 38., sun, mode, false);
        let s = shot(&mut e, 38., sun, mode, false);
        let count = (0..s.depth.len())
            .filter(|&i| {
                s.depth[i] == bg.depth[i] && bg.depth[i] < 1. && luma(&bg, i) - luma(&s, i) > 0.05
            })
            .count();
        assert!(count > 0);
        writeln!(
            report,
            "{} shadow, {count} ground pixels",
            if mode == 1 { "mesh" } else { "imposter" }
        )
        .unwrap();
    }
    eprintln!("{report}");
    std::fs::create_dir_all(ROOT).unwrap();
    std::fs::write(format!("{ROOT}/crossings.txt"), report).unwrap();
}

#[test]
fn round_trip() {
    let data = cook::bake(&source(false), false, 5, 32).unwrap();
    let s = Spec::parse(&data).unwrap();
    assert!(Spec::parse(&data[..data.len() - 1]).is_none());
    assert_eq!(s.grid, 5);
    let base = &data[HEADER..HEADER + 4 * s.texels()];
    assert!(base.chunks_exact(4).any(|p| p[3] == 255 && p[1] > p[0]));
    let mut bad = data;
    bad[4] += 1;
    assert!(Spec::parse(&bad).is_none());
}
// Every proof uses the same two immutable procedural sources.
fn bc7(raw: &[u8], building: bool) -> &'static [u8] {
    use std::sync::OnceLock;
    static PACKAGES: [OnceLock<Vec<u8>>; 2] = [OnceLock::new(), OnceLock::new()];
    PACKAGES[building as usize].get_or_init(|| package(raw, "bc7"))
}

fn package(raw: &[u8], family: &str) -> Vec<u8> {
    use std::{
        io::Write,
        process::{Command, Stdio},
    };
    let bin = std::env::current_exe()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join(if cfg!(windows) {
            "bloom-cook.exe"
        } else {
            "bloom-cook"
        });
    let mut child = Command::new(bin)
        .args(["imposter", "-", "-", "--format", family])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(raw).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    out.stdout
}

// Compare exactly the texels used by the GPU, including the mip tail.
// Running the fallback also checks that the original depth bytes survive.
fn precision(raw: &[u8], compressed: &[u8], family: &str) {
    let spec = Spec::parse(raw).unwrap();
    let [_, (_, a), (_, depth)] = pipeline::arrays(spec, raw, gpu::Features::empty()).unwrap();
    let [_, (_, b), (_, z)] = pipeline::arrays(spec, compressed, gpu::Features::empty()).unwrap();
    assert!(depth == z && a.len() == b.len());
    let direct = pipeline::arrays(
        spec,
        compressed,
        gpu::Features::TEXTURE_COMPRESSION_BC | gpu::Features::TEXTURE_COMPRESSION_ASTC,
    )
    .unwrap();
    let bytes = direct.iter().map(|(_, data)| data.len()).sum::<usize>();
    assert_eq!(bytes, 14_776_346);
    assert_eq!(raw.len() - HEADER, 36_918_050);
    eprintln!(
        "{family} arrays: {bytes} bytes, decoded: {} bytes",
        raw.len() - HEADER
    );
    let mut rough = 0.;
    let mut angle = 0.;
    let mut count = 0.;
    for ((x, y), z) in a
        .chunks_exact(4)
        .zip(b.chunks_exact(4))
        .zip(z.chunks_exact(2))
    {
        if z == [0, 0] {
            continue;
        }
        let n = |s: &[u8]| decode([s[0], s[3]].map(|v| (v as f32 - 128.) / 127.), false);
        angle += dot(n(x), n(y)).clamp(-1., 1.).acos().to_degrees() as f64;
        rough += x[1].abs_diff(y[1]) as f64 / 255.;
        count += 1.;
    }
    eprintln!(
        "{family} building={} {count} texels: mean angle {} deg, roughness MAE {}",
        spec.hemi,
        angle / count,
        rough / count
    );
}

// Same offsets and gutters as the reviewer's first sheet.
fn crops() {
    let mut sheet = image::RgbImage::from_pixel(1450, 1110, image::Rgb([255; 3]));
    for (name, x, y, w, h, top) in [
        ("100-east", 877, 482, 240, 120, 0),
        ("150-east", 908, 500, 160, 80, 370),
        ("150-noon", 911, 501, 160, 80, 620),
        ("300-west", 893, 500, 160, 80, 870),
    ] {
        let frame = image::open(format!("{ROOT}/{name}.png"))
            .unwrap()
            .into_rgb8();
        for i in 0..2 {
            let crop = image::imageops::crop_imm(&frame, x + i * W, y, w, h).to_image();
            let enlarged = image::imageops::resize(&crop, 3 * w, 3 * h, image::imageops::Nearest);
            image::imageops::replace(&mut sheet, &enlarged, (i * (3 * w + 10)) as i64, top);
        }
    }
    sheet.save(format!("{ROOT}/crops_round3.png")).unwrap();
    defects(&sheet);
}

/// Depth before a plane just behind the tree, between 0.5 and 2.4 m
/// above the ground. Count left/right boundary changes between rows.
fn trunk_edges(s: &Shot, r: &Renderer, d: f32) -> (usize, usize, usize) {
    let project = |h, z| {
        let [x, y, z, w] = mat4_mul_vec4(&r.current_vp_matrix, &[TREE[0], h, z, 1.]);
        (
            (x / w + 1.) * W as f32 * 0.5,
            (1. - y / w) * H as f32 * 0.5,
            z / w,
        )
    };
    let (x, start, _) = project(2.4, 0.);
    let end = project(0.5, 0.).1;
    let far = project(0., -1.).2;
    let radius = (935. / d).ceil() as usize;
    let mut previous = None;
    let (mut jumps, mut rows, mut holes) = (0, 0, 0);
    for y in start.ceil() as usize..end.floor() as usize {
        let offset = y * W as usize;
        let mut cols =
            (x as usize - radius..=x as usize + radius).filter(|&x| s.depth[offset + x] < far);
        let left = cols.next().unwrap();
        let right = cols.next_back().unwrap_or(left);
        holes += (left..right)
            .filter(|&x| s.depth[offset + x] >= far)
            .count();
        if let Some((a, b)) = previous {
            jumps += left.abs_diff(a) + right.abs_diff(b);
        }
        previous = Some((left, right));
        rows += 1;
    }
    (jumps, 2 * (rows - 1), holes)
}

fn wall(s: &Shot, d: f32) -> [f32; 3] {
    // Half-open rectangles in one 1920x1080 view. Left jamb of
    // tower, and left recess above its door including the sun patch.
    let (pier, recess) = if d == 100. {
        ([1012, 507, 1019, 526], [983, 541, 1001, 559])
    } else {
        ([995, 519, 1000, 530], [976, 541, 989, 552])
    };
    let columns = |[x, y, x1, y1]: [usize; 4]| {
        (x..x1)
            .map(|i| (y..y1).map(|j| luma(s, j * W as usize + i)).sum::<f32>() / (y1 - y) as f32)
            .collect::<Vec<_>>()
    };
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
    let c = columns(pier);
    let hp = c
        .windows(3)
        .map(|w| (w[1] - 0.5 * (w[0] + w[2])).abs())
        .sum::<f32>()
        / (c.len() - 2) as f32;
    [255. * hp, mean(&c), mean(&columns(recess))]
}

#[test]
#[ignore]
fn edges() {
    let mut e = engine(false);
    let mut csv = String::from("m,taa,representation,frame,edge_variation_px,comparisons,holes\n");
    for d in [100., 150., 300.] {
        for taa in [false, true] {
            for mode in [1, 2] {
                e.renderer.set_taa_enabled(false);
                e.renderer.set_taa_enabled(taa);
                for frame in 0..if taa { 16 } else { 1 } {
                    let s = shot(&mut e, d, [1., 0.28, 0.24], mode, false);
                    if taa && frame < 8 {
                        continue;
                    }
                    let (changes, edges, holes) = trunk_edges(&s, &e.renderer, d);
                    writeln!(
                        csv,
                        "{d},{taa},{},{frame},{changes},{edges},{holes}",
                        if mode == 1 { "mesh" } else { "imposter" }
                    )
                    .unwrap();
                }
            }
        }
    }
    eprintln!("{csv}");
    std::fs::create_dir_all(ROOT).unwrap();
    std::fs::write(format!("{ROOT}/edges.csv"), csv).unwrap();
}

#[test]
fn compressed_layout_and_fallback() {
    use crate::compressed_texture::{BlockFormat, CompressedArray};
    let raw = cook::bake(&source(true), true, 3, 96).unwrap();
    let spec = Spec::parse(&raw).unwrap();
    assert_eq!(
        spec.texels(),
        9 * (96 * 96 + 48 * 48 + 24 * 24 + 12 * 12 + 6 * 6 + 3 * 3 + 1)
    );
    for format in [
        BlockFormat::Bc7,
        BlockFormat::Astc {
            width: 4,
            height: 4,
        },
    ] {
        let packed = cook::compress(&raw, |_, width, layers, srgb| {
            let levels = (0..=width.ilog2())
                .map(|level| {
                    let side = width >> level;
                    let mut data = Vec::new();
                    for layer in 0..layers {
                        let mut block = [0; 16];
                        if format == BlockFormat::Bc7 {
                            block[0] = 64; // mode 6
                        } else {
                            block[..8].fill(255);
                            block[0] = 252;
                            block[1] = 253;
                        }
                        block[12] = (layer + level) as u8;
                        data.extend(block.repeat(format.level_bytes(side, side) / 16));
                    }
                    data
                })
                .collect();
            Ok(CompressedArray {
                format,
                width,
                height: width,
                layers,
                srgb,
                levels,
            })
        })
        .unwrap();
        let direct = pipeline::arrays(spec, &packed, format.required_feature()).unwrap();
        assert_eq!(direct[0].0, format.array_texture_format(true).unwrap());
        assert_eq!(direct[1].0, format.array_texture_format(false).unwrap());
        assert_eq!(direct[0].1[direct[0].1.len() - 4], 14);
        let decoded = pipeline::arrays(spec, &packed, gpu::Features::empty()).unwrap();
        assert_eq!(decoded[0].0, gpu::TextureFormat::Rgba8UnormSrgb);
        assert_eq!(decoded[1].0, gpu::TextureFormat::Rgba8Unorm);
        assert_eq!(decoded[1].1.len(), 4 * spec.texels());
        assert!(decoded[2].1.as_ref() == &raw[HEADER + 8 * spec.texels()..]);
        assert!(
            pipeline::arrays(spec, &packed[..packed.len() - 1], format.required_feature())
                .is_none()
        );
        let mut bad = packed;
        bad[HEADER + 4 + 32] = 10; // KTX2 layer count disagrees
        assert!(pipeline::arrays(spec, &bad, format.required_feature()).is_none());
    }
}
// Take the two crops from the same pixels as the review sheet. If the
// round-two sheet is still present, put that baseline in the middle.
fn defects(after: &image::RgbImage) {
    let before = image::open(format!("{ROOT}/crops_round2.png"))
        .ok()
        .map(|p| p.into_rgb8());
    let mut sheet = image::RgbImage::from_pixel(3 * 320 + 16, 2 * 240 + 8, image::Rgb([255; 3]));
    let mut report = String::new();
    for (row, (x0, y0, top, x, y)) in [(911, 501, 620, 960, 510), (893, 500, 870, 940, 510)]
        .into_iter()
        .enumerate()
    {
        for (i, (label, src)) in [
            ("mesh", Some(after)),
            ("before", before.as_ref()),
            ("after", Some(after)),
        ]
        .into_iter()
        .enumerate()
        {
            let Some(src) = src else { continue };
            let get = |u: u32, v: u32| {
                *src.get_pixel(
                    if i == 0 { 0 } else { 490 } + 3 * (u - x0),
                    top + 3 * (v - y0),
                )
            };
            let pixel = |u, v| {
                let [r, g, b] = get(u, v).0.map(f64::from);
                0.2126 * r + 0.7152 * g + 0.0722 * b
            };
            let crop = image::RgbImage::from_fn(320, 240, |u, v| get(x + u / 4, y + v / 4));
            image::imageops::replace(&mut sheet, &crop, 328 * i as i64, 248 * row as i64);
            if row == 0 {
                for (face, x0, x1, y0, y1) in
                    [("wall", 976, 987, 541, 553), ("pier", 970, 974, 537, 563)]
                {
                    let (mut sum, mut hp, mut n) = (0., 0., 0.);
                    for v in y0..y1 {
                        for u in x0..x1 {
                            let c = pixel(u, v);
                            sum += c;
                            if u > x0 && u + 1 < x1 && v > y0 && v + 1 < y1 {
                                hp += (c - 0.25
                                    * (pixel(u - 1, v)
                                        + pixel(u + 1, v)
                                        + pixel(u, v - 1)
                                        + pixel(u, v + 1)))
                                .abs();
                            }
                            n += 1.;
                        }
                    }
                    writeln!(
                        report,
                        "{label} {face} mean {:.3}, high pass {:.3}",
                        sum / n,
                        hp / f64::from((x1 - x0 - 2) * (y1 - y0 - 2))
                    )
                    .unwrap();
                }
            } else {
                for (face, xs, ys) in [
                    ("tower outer", 972..978, 529..536),
                    ("tower inner", 982..987, 530..540),
                    ("left edge", 960..966, 539..551),
                ] {
                    let mut peak = 0.;
                    let mut width = 0.;
                    for v in ys.clone() {
                        peak += xs.clone().map(|u| pixel(u, v)).fold(0., f64::max);
                        width += xs.clone().filter(|&u| pixel(u, v) > 155.).count() as f64;
                    }
                    writeln!(
                        report,
                        "{label} {face} mean peak {:.3}, width {:.3} px",
                        peak / ys.len() as f64,
                        width / ys.len() as f64
                    )
                    .unwrap();
                }
            }
        }
    }
    if before.is_some() {
        sheet.save(format!("{ROOT}/defects_round3.png")).unwrap();
    }
    eprintln!("{report}");
    std::fs::write(format!("{ROOT}/defects.txt"), report).unwrap();
}

mod haze;
mod split;
