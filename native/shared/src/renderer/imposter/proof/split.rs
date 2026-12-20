use super::*;
use crate::renderer::material_instancing::pack_instances;
const COUNT: u32 = 10000;
const ORIGIN: V = [5., 0., -3.];

struct Hill {
    material: u32,
    trees: u32,
    blocks: u32,
    data: Vec<[f32; 12]>,
}
impl Hill {
    fn new(r: &mut Renderer) -> Self {
        Self::with(r, include_str!("hill.wgsl"))
    }
    fn with(r: &mut Renderer, shader: &str) -> Self {
        let src = source(false);
        let mesh = tree_mesh(&src);
        for id in [4, 5] {
            assert!(r.cache_model_if_static(id, std::slice::from_ref(&mesh)));
        }
        let mut buildings = source(true).model.meshes[0].as_ref().clone();
        let mut verts = buildings.vertices.to_vertices();
        for v in &mut verts {
            v.uv[0] = -1.;
        }
        buildings.vertices = verts.into();
        assert!(r.cache_model_if_static(6, &[buildings]));
        let material = r
            .compile_material_instanced_bucket(shader, 1, false)
            .unwrap();
        let tex = &src.textures[0];
        let array = r.create_texture_array(&[(&tex.data, tex.width, tex.height)]);
        r.set_material_texture_array(material, 0, array);
        assert!(r.set_material_casts_shadow(material, 3, 1., true));
        r.set_model_imposter(4, 1);
        r.set_model_imposter(6, 2);
        r.set_shadow_distance(900.);
        r.set_camera_clip_planes(0.5, 1600.);
        let mut raw = Vec::new();
        let mut blocks = Vec::new();
        let mut seed = 8641u32;
        let mut rand = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed as f32 / u32::MAX as f32
        };
        for i in 0..COUNT {
            let x = (i % 125) as f32 * 6. - 372. + (rand() - 0.5) * 5.;
            let z = 22. - (i / 125) as f32 * 7.3 + 4. * rand();
            let y = height(x, z) - 0.25;
            let scale = 0.63 + 0.44 * rand();
            raw.extend([
                x - ORIGIN[0],
                y,
                z - ORIGIN[2],
                6.28 * rand(),
                scale,
                1.,
                1.,
                1.,
                1.,
            ]);
            if i % 61 == 0 {
                blocks.extend([
                    x - ORIGIN[0],
                    y,
                    z - ORIGIN[2],
                    rand() - 0.5,
                    1.35,
                    1.,
                    1.,
                    1.,
                    1.,
                ]);
            }
        }
        let mut packed = pack_instances(&raw, COUNT, None, false);
        for (i, p) in packed.data.chunks_exact_mut(12).enumerate() {
            p[9..].copy_from_slice(&[0.625, -3.5, i as f32]);
        }
        let data = bytemuck::cast_slice(&packed.data).to_vec();
        let trees = r.create_instance_buffer_packed(packed);
        let blocks = r.create_instance_buffer(&blocks, blocks.len() as u32 / 9);
        Self {
            material,
            trees,
            blocks,
            data,
        }
    }
    fn submit(&self, r: &mut Renderer, model: u64, far: bool) {
        r.begin_mode_3d(
            0.,
            if far { 65. } else { 22. },
            if far { 260. } else { 40. },
            0.,
            6.,
            -115.,
            0.,
            1.,
            0.,
            60.,
            0.,
        );
        r.set_ambient_light(192., 216., 255., 0.27);
        let [x, y, z] = unit([1., 0.65, 0.3]);
        r.set_sun_direction(x, y, z, 1.);
        r.set_directional_light(x as f64, y as f64, z as f64, 255., 235., 200., 3.2);
        r.submit_material_draw_instanced_at(
            self.material,
            model,
            0,
            (self.trees, COUNT),
            ORIGIN,
            0.,
        );
    }
}
fn download(r: &Renderer, src: &gpu::Buffer, n: u64) -> Vec<u8> {
    let b = r.device.create_buffer(&gpu::BufferDescriptor {
        label: None,
        size: n,
        usage: gpu::BufferUsages::MAP_READ | gpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = r.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(src, 0, &b, 0, n);
    r.queue.submit([enc.finish()]);
    read_bytes(r, &b)
}
pub(super) fn counts(r: &Renderer, slot: usize) -> [usize; 8] {
    let b = r
        .material_system
        .instance_cull
        .split(slot)
        .expect("GPU split active");
    let bytes = download(r, &b.args, 160);
    let args: &[u32] = bytemuck::cast_slice(&bytes);
    from_fn(|i| {
        assert_eq!(args[5 * i + 4], 0);
        if i % 2 != 0 {
            assert_eq!(args[5 * i], 6);
        }
        args[5 * i + 1] as usize
    })
}
#[test]
#[ignore]
fn split_hill() {
    let mut e = engine(false);
    let h = Hill::new(&mut e.renderer);
    for _ in 0..2 {
        e.begin_frame();
        let r = &mut e.renderer;
        h.submit(r, 4, false);
        r.submit_material_draw_instanced_at(
            h.material,
            6,
            0,
            (h.blocks, COUNT.div_ceil(61)),
            ORIGIN,
            0.,
        );
        r.draw_model_cached(3, [0.; 3], 1., [1.; 4]);
        let s = finish(&mut e);
        std::fs::create_dir_all(ROOT).unwrap();
        image::save_buffer(
            format!("{ROOT}/split_hill.png"),
            &s.rgb,
            W,
            H,
            image::ColorType::Rgb8,
        )
        .unwrap();
        for slot in 0..2 {
            let c = counts(&e.renderer, slot);
            eprintln!("hill {slot} {c:?}");
            assert!(c[0] > 0 && c[1] > 0);
        }
    }
}

#[derive(Default, Clone, Copy)]
struct Oracle {
    far: bool,
    changed: Option<f64>,
}
impl Oracle {
    fn choose(&mut self, first: bool, now: f64, ppm: f32, limit: f32) -> (bool, bool, f32, bool) {
        if first {
            self.far = ppm < limit;
        } else if self.changed.is_none_or(|t| now - t >= 0.5)
            && (if self.far {
                ppm > limit * 1.1
            } else {
                ppm < limit * 0.9
            })
        {
            self.far = !self.far;
            self.changed = Some(now);
        }
        let elapsed = self.changed.map_or(1., |t| now - t);
        let t = (elapsed * 4.).min(1.) as f32;
        (
            !self.far || elapsed < 0.25,
            self.far || elapsed < 0.25,
            1. - t,
            self.far == (t >= 0.5),
        )
    }
}
fn check_lists(
    r: &Renderer,
    h: &Hill,
    states: &mut [Oracle],
    now: f64,
    phase: u32,
    masks: &mut std::collections::BTreeSet<(u32, u32)>,
) -> ([usize; 8], usize, usize) {
    let c = counts(r, 0);
    let b = r.material_system.instance_cull.split(0).unwrap();
    let data = download(r, &b.records, u64::from(COUNT) * 8 * 48);
    let rec: &[[f32; 12]] = bytemuck::cast_slice(&data);
    let cuts = download(r, &b.fade, u64::from(COUNT) * 2 * 4);
    let cuts: &[f32] = bytemuck::cast_slice(&cuts);
    let mut actual = vec![[None; 8]; COUNT as usize];
    for (list, n) in c.into_iter().enumerate() {
        for j in 0..n {
            let k = list * COUNT as usize + j;
            let i = rec[k][11] as usize;
            let mut original = h.data[i];
            if list % 2 == 1 {
                for a in 0..3 {
                    original[a] += ORIGIN[a];
                }
            }
            assert_eq!(rec[k], original);
            assert!(actual[i][list]
                .replace(if list < 2 { cuts[k] as u32 } else { 0 })
                .is_none());
        }
    }
    let mesh = &r.model_gpu_cache[&4].as_ref().unwrap()[0];
    let reach = instance_cull::reach(mesh.local_min, mesh.local_max);
    let camera = mat4_multiply(r.current_proj_matrix_unjittered, r.current_view_matrix);
    let planes = [
        camera,
        r.shadow_map.light_vps[0],
        r.shadow_map.light_vps[1],
        r.shadow_map.light_vps[2],
    ]
    .map(|m| crate::scene::extract_frustum_planes(&m));
    let mut expected = [0; 8];
    let mut pairs = 0;
    let mut outside = 0;
    let limit = r.imposters.as_ref().unwrap().split_spec(1).unwrap().0;
    for (i, p) in h.data.iter().enumerate() {
        let pos = from_fn(|a| p[a] + ORIGIN[a]);
        let visible = planes.map(|planes| {
            planes.iter().all(|q| {
                let n = [q[0], q[1], q[2]];
                dot(pos, n) + q[3] >= -reach * p[4] * dot(n, n).sqrt()
            })
        });
        let ppm = r.projected_pixels_per_metre(pos, r.render_extent().1) * p[4] * r.imposter_bias;
        let (near, far, boundary, casts_far) = states[i].choose(now == 0., now, ppm, limit);
        let cut =
            ((states[i].far as u32) << 23) | (phase << 17) | (boundary * 65536.).round() as u32;
        let mut reference = [None; 8];
        if visible[0] {
            if near {
                reference[0] = Some(cut);
            }
            if far {
                reference[1] = Some(cut);
            }
            if near && far {
                pairs += 1;
                masks.insert((actual[i][0].unwrap(), actual[i][1].unwrap()));
            }
        }
        for light in 1..4 {
            if visible[light] {
                reference[2 * light + casts_far as usize] = Some(0);
                if !visible[0] {
                    outside += 1;
                }
            }
        }
        assert_eq!(reference, actual[i], "instance {i} at {now}s, ppm {ppm}");
        for j in 0..8 {
            expected[j] += reference[j].is_some() as usize;
        }
    }
    assert_eq!(c, expected);
    (c, pairs, outside)
}

// Run both production coverage predicates on each pixel for every distinct
// pair read from the camera lists. Count both holes and double coverage.
fn check_masks(r: &Renderer, masks: &std::collections::BTreeSet<(u32, u32)>) {
    let mut code = include_str!("../../instance_cull/dither.wgsl").to_owned();
    code.push_str(
        "
@group(0) @binding(0) var<storage, read_write> errors: atomic<u32>;
@compute @workgroup_size(8,8)
fn probe(@builtin(global_invocation_id) id:vec3<u32>){
    let p=vec2<f32>(id.xy)+0.5;
",
    );
    for &(a, b) in masks {
        assert_eq!(a >> 17, b >> 17);
        // Check every fixed-point noise value, including exact ties.
        let incoming = b >> 23 != 0;
        for n in 0..65536 {
            let mesh = (n < (a & 131071)) == incoming;
            let imposter = (n >= (b & 131071)) == incoming;
            assert_ne!(mesh, imposter);
        }
        let phase = (b >> 17) & 63;
        let boundary = b & 131071;
        let compare = if incoming { ">=" } else { "<" };
        writeln!(
            code,
            "{{
                let expected = bloom_dissolve_noise(p, {phase}.0) {compare} {boundary}.0 / 65536.0;
                if bloom_keep_mesh(p,{a}u)==expected || bloom_keep_imposter(p,{b}u)!=expected {{
                    atomicAdd(&errors,1u);
                }}
            }}"
        )
        .unwrap();
    }
    code.push('}');
    let pipeline = r
        .device
        .create_compute_pipeline(&gpu::ComputePipelineDescriptor {
            label: Some("complementary masks"),
            layout: None,
            module: &r.device.create_shader_module(gpu::ShaderModuleDescriptor {
                label: None,
                source: gpu::ShaderSource::Wgsl(code.into()),
            }),
            entry_point: Some("probe"),
            compilation_options: Default::default(),
            cache: None,
        });
    let errors = r.device.create_buffer(&gpu::BufferDescriptor {
        label: None,
        size: 4,
        usage: gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let group = r.device.create_bind_group(&gpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[gpu::BindGroupEntry {
            binding: 0,
            resource: errors.as_entire_binding(),
        }],
    });
    let mut enc = r.device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&gpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(W / 8, H / 8, 1);
    }
    r.queue.submit([enc.finish()]);
    assert_eq!(download(r, &errors, 4), [0; 4]);
}

#[test]
#[ignore]
fn split_lists() {
    let mut e = engine(false);
    let h = Hill::new(&mut e.renderer);
    let mut states = vec![Oracle::default(); COUNT as usize];
    let mut report = String::new();
    let mut masks = std::collections::BTreeSet::new();
    let mut total_pairs = 0;
    let mut total_outside = 0;
    for (time, bias) in [
        (0., 1.),
        (0.0625, 1.05),
        (0.125, 2.1),
        (0.1875, 0.6),
        (0.25, 0.6),
        (0.375, 0.6),
        (0.5625, 0.6),
        (0.625, 0.6),
        (0.75, 0.6),
        (0.875, 0.6),
    ] {
        let r = &mut e.renderer;
        r.set_taa_enabled(time > 0.);
        r.begin_frame_at(time);
        let phase = r.taa_frame_index % 64;
        r.set_imposter_lod_bias(bias);
        h.submit(r, 4, false);
        e.end_frame();
        let (c, pairs, outside) =
            check_lists(&e.renderer, &h, &mut states, time, phase, &mut masks);
        if time == 0.0625 {
            assert_eq!(pairs, 0);
        }
        writeln!(
            report,
            "{time:.4} s bias {bias:.2} {c:?}, {pairs} pairs, {outside} off-camera casters"
        )
        .unwrap();
        total_pairs += pairs;
        total_outside += outside;
    }
    assert!(total_pairs > 0 && total_outside > 0);
    check_masks(&e.renderer, &masks);
    writeln!(
        report,
        "{total_pairs} pairs, {} distinct masks, {} pixels tested on GPU, zero holes or overlaps",
        masks.len(),
        masks.len() * W as usize * H as usize
    )
    .unwrap();
    eprintln!("{report}");
    std::fs::create_dir_all(ROOT).unwrap();
    std::fs::write(format!("{ROOT}/split_counts.txt"), report).unwrap();
    let r = &mut e.renderer;
    r.unload_imposter(1);
    r.begin_frame_at(1.);
    h.submit(r, 4, false);
    e.end_frame();
    assert!(e.renderer.material_system.instance_cull.split(0).is_none());
    assert!(e.renderer.instance_cull_counts()[0].1 > 0);
}

// Bracket the real culler, cascade recording and opaque dispatch in a single
// command buffer. The timestamp at the end of a one-thread marker excludes
// the marker itself. Drain after the camera so frames never overlap.
#[test]
#[ignore]
fn split_cost() {
    let mut e = engine(true);
    let h = Hill::new(&mut e.renderer);
    e.begin_frame();
    h.submit(&mut e.renderer, 4, true);
    e.end_frame();
    let mut profiler = crate::profiler::Profiler::new();
    let r = &mut e.renderer;
    let c = counts(r, 0);
    assert!(c[1] > 0 && c[3] + c[5] + c[7] > 0);
    let marker = r
        .device
        .create_compute_pipeline(&gpu::ComputePipelineDescriptor {
            label: Some("hill start"),
            layout: None,
            module: &r.device.create_shader_module(gpu::ShaderModuleDescriptor {
                label: None,
                source: gpu::ShaderSource::Wgsl("@compute @workgroup_size(1) fn start() {}".into()),
            }),
            entry_point: Some("start"),
            compilation_options: Default::default(),
            cache: None,
        });
    let queries = r.device.create_query_set(&gpu::QuerySetDescriptor {
        label: None,
        ty: gpu::QueryType::Timestamp,
        count: 4,
    });
    let buffer = |usage| {
        r.device.create_buffer(&gpu::BufferDescriptor {
            label: None,
            size: 32,
            usage,
            mapped_at_creation: false,
        })
    };
    let resolve = buffer(gpu::BufferUsages::QUERY_RESOLVE | gpu::BufferUsages::COPY_SRC);
    let staging = buffer(gpu::BufferUsages::MAP_READ | gpu::BufferUsages::COPY_DST);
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
    let mut times = [Vec::new(), Vec::new()];
    let mut csv = String::from("frame,representation,total_ms,camera_ms\n");
    for frame in 0..144 {
        let mode = frame % 2;
        let t = (frame + 1) as f64 / 60.;
        r.begin_frame_at(t);
        h.submit(r, [5, 4][mode], true);
        r.material_system_begin_frame(t as f32, 1. / 60.);
        r.material_system.flush_per_draw(&r.queue);
        let mut enc = r.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&gpu::ComputePassDescriptor {
                label: Some("hill start"),
                timestamp_writes: Some(gpu::ComputePassTimestampWrites {
                    query_set: &queries,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                }),
            });
            pass.set_pipeline(&marker);
            pass.dispatch_workgroups(1, 1, 1);
        }
        r.record_instance_cull(&mut enc);
        assert_eq!(
            r.material_system.instance_cull.split(0).is_some(),
            mode == 1
        );
        r.record_shadow_pass(&mut enc, &mut profiler, &mut e.scene);
        r.flush_lighting_uniforms();
        {
            let mut pass = enc.begin_render(&gpu::RenderTargets {
                label: Some("hill camera"),
                color: &colors,
                depth: Some(gpu::DepthTarget::new(
                    &r.depth_view,
                    gpu::LoadOp::Clear(1.),
                    gpu::StoreOp::Store,
                )),
                timestamps: Some(gpu::RenderPassTimestampWrites {
                    query_set: &queries,
                    beginning_of_pass_write_index: Some(2),
                    end_of_pass_write_index: Some(3),
                }),
            });
            r.dispatch_opaque_materials(&mut pass);
        }
        enc.resolve_query_set(&queries, 0..4, &resolve, 0);
        enc.copy_buffer_to_buffer(&resolve, 0, &staging, 0, 32);
        r.queue.submit([enc.finish()]);
        let ticks: [u64; 4] = bytemuck::pod_read_unaligned(&read_bytes(r, &staging));
        assert!(
            ticks[1] > 0 && ticks[3] > ticks[2] && ticks[2] > ticks[1],
            "{ticks:?}"
        );
        if frame >= 16 {
            let ms = |i: usize| {
                (ticks[3] - ticks[i]) as f64 * r.queue.get_timestamp_period() as f64 / 1e6
            };
            times[mode].push(ms(1));
            writeln!(
                csv,
                "{frame},{},{:.6},{:.6}",
                ["mesh", "split"][mode],
                ms(1),
                ms(2)
            )
            .unwrap();
        }
    }
    let mut report = format!("far counts {c:?}, camera and cascades (ms), q1 median q3\n");
    for (name, v) in ["mesh", "split"].into_iter().zip(&mut times) {
        v.sort_by(f64::total_cmp);
        let q = |i: usize| (v[i] + v[i - 1]) / 2.;
        writeln!(report, "{name} {:.5} {:.5} {:.5}", q(16), q(32), q(48)).unwrap();
    }
    eprintln!("{report}");
    std::fs::create_dir_all(ROOT).unwrap();
    std::fs::write(format!("{ROOT}/split_timing.csv"), csv).unwrap();
    std::fs::write(format!("{ROOT}/split_timing.txt"), report).unwrap();
}

#[test]
#[ignore]
fn split_views_and_fallback() {
    use crate::renderer::split_views::SplitCamera;
    let mut e = engine(false);
    let h = Hill::new(&mut e.renderer);
    let r = &mut e.renderer;
    r.set_split_view_count(2);
    // View 0 alone would choose all impostors. A second orthographic
    // camera, facing the other way, needs the meshes even off screen.
    r.set_split_view_camera(
        0,
        SplitCamera {
            pos: [0., 65., 260.],
            target: [0., 6., -115.],
            fovy: 60.,
            ..Default::default()
        },
    );
    r.set_split_view_camera(
        1,
        SplitCamera {
            pos: [0., 30., 0.],
            target: [0., 30., 1.],
            projection: 1.,
            fovy: 24.,
            ..Default::default()
        },
    );
    r.begin_frame_at(0.);
    h.submit(r, 4, true);
    let mut enc = r.device.create_command_encoder(&Default::default());
    r.record_instance_cull(&mut enc);
    r.queue.submit([enc.finish()]);
    let c = counts(r, 0);
    assert!(c[0] > 0 && c[1] == 0, "{c:?}");
    r.set_split_view_count(0);
    r.begin_frame_at(1.);
    // The olive in model 1 has separate trunk and card primitives.
    // It must not be replaced by two copies of the whole atlas.
    r.set_model_imposter(1, 1);
    h.submit(r, 1, true);
    let mut enc = r.device.create_command_encoder(&Default::default());
    r.record_instance_cull(&mut enc);
    r.queue.submit([enc.finish()]);
    assert!(r.material_system.instance_cull.split(0).is_none());
    assert!(r.instance_cull_counts()[0].1 > 0);
}

// The split pipeline must keep the material's own alpha cut-out: a clear part of a card
// shows what is behind it, as with the culler off.
#[test]
#[ignore]
fn split_keeps_cutout() {
    let (w, h) = (480, 270);
    let Some(mut e) = headless(false, w, h) else {
        return;
    };
    let r = &mut e.renderer;
    r.set_shadows_enabled(true);
    r.set_clear_color(255., 0., 255., 255.);
    for building in [false, true] {
        let mut src = source(building);
        let raw = cook::bake(&src, building, 13, 128).unwrap();
        let id = r.load_imposter(bc7(&raw, building));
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
    let hill = Hill::with(r, include_str!("cutout.wgsl"));
    let mut pictures = vec![];
    for on in [true, false] {
        e.renderer.set_instance_cull_enabled(on);
        for _ in 0..3 {
            e.begin_frame();
            let r = &mut e.renderer;
            // close to a few rows of trees: every instance is a mesh, none fades
            r.begin_mode_3d(0., 9., -30., 0., 4., -70., 0., 1., 0., 60., 0.);
            r.set_ambient_light(192., 216., 255., 0.27);
            let [x, y, z] = unit([1., 0.65, 0.3]);
            r.set_sun_direction(x, y, z, 1.);
            r.set_directional_light(x as f64, y as f64, z as f64, 255., 235., 200., 3.2);
            r.submit_material_draw_instanced_at(
                hill.material,
                4,
                0,
                (hill.trees, COUNT),
                ORIGIN,
                0.,
            );
            e.renderer.screenshot_requested = true;
            e.end_frame();
        }
        pictures.push(e.renderer.screenshot_data.take().unwrap().2);
    }
    // The lower part of the picture is near: only meshes, none of them fading to an impostor.
    let near = (w * h / 2) as usize * 4;
    let differ = pictures[0][near..]
        .chunks_exact(4)
        .zip(pictures[1][near..].chunks_exact(4))
        .filter(|(a, b)| a.iter().zip(*b).any(|(x, y)| x.abs_diff(*y) > 48))
        .count();
    if let Ok(dir) = std::env::var("BLOOM_TEST_PICTURES") {
        for (i, p) in pictures.iter().enumerate() {
            let rgb: Vec<u8> = p.chunks_exact(4).flat_map(|b| [b[2], b[1], b[0]]).collect();
            image::save_buffer(
                format!("{dir}/cutout_{i}.png"),
                &rgb,
                w,
                h,
                image::ColorType::Rgb8,
            )
            .unwrap();
        }
    }
    eprintln!("{differ} pixels differ with the split on and off");
    assert!(
        differ * 100 < (w * h / 2) as usize,
        "{differ} pixels differ"
    );
}
