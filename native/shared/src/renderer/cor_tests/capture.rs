//! Draw one point per input vertex into float targets. Only the clip coordinate
//! changes for capture. The actual scene and shadow vertex entries do the posing.
use super::*;
use gpu::util::DeviceExt;

pub(super) fn renderer(timing: bool) -> Option<Renderer> {
    renderer_with_features(timing, false)
}

fn renderer_with_features(timing: bool, ray: bool) -> Option<Renderer> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::all(),
        ..crate::gpu_env::descriptor()
    });
    let adapter = crate::test_device::found(
        "CoR: no GPU adapter",
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default())).ok(),
    )?;
    let features = if timing {
        gpu::Features::TIMESTAMP_QUERY
    } else if ray {
        adapter.features() & gpu::Features::EXPERIMENTAL_RAY_QUERY
    } else {
        gpu::Features::empty()
    };
    if timing {
        eprintln!("CoR timing on {:?}", adapter.get_info());
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        required_features: features,
        experimental_features: unsafe { gpu::ExperimentalFeatures::enabled() },
        ..Default::default()
    }))
    .unwrap();
    Some(Renderer::new_headless(device, queue, 256, 256))
}

pub(super) fn cache(r: &mut Renderer, mesh: &MeshData, cor: bool) {
    let mut m = mesh.clone();
    if !cor {
        m.vertices.cor = None;
    }
    assert!(r.cache_model_if_static(handle(cor), &[m]));
}

fn handle(cor: bool) -> u64 {
    1 + u64::from(cor)
}

pub(super) fn stage(r: &mut Renderer, cor: bool, pose: [Matrix; 2]) {
    r.begin_frame();
    r.current_vp_matrix = IDENTITY_MAT4;
    r.velocity_ref_vp = IDENTITY_MAT4;
    r.set_joint_matrices(&pose);
    r.draw_model_cached_skinned(handle(cor), [0.; 3], 1., [1.; 4]);
    assert_eq!(r.model_draw_commands[0].cor, cor);
    flush_capture(r);
}

fn flush_capture(r: &mut Renderer) {
    r.flush_joint_matrices();
    r.flush_model_uniforms();
    let shadow = crate::shadows::ShadowUniforms {
        light_vp: IDENTITY_MAT4,
        model: IDENTITY_MAT4,
        misc: [0.; 4],
        wind: [0.; 4],
    };
    r.queue
        .write_buffer(&r.shadow_map.uniform_buffer, 0, bytemuck::bytes_of(&shadow));
}

pub(super) fn buffer(r: &Renderer, size: u64, usage: gpu::BufferUsages) -> gpu::Buffer {
    r.device.create_buffer(&gpu::BufferDescriptor {
        label: None,
        size,
        usage,
        mapped_at_creation: false,
    })
}

pub(super) fn read(r: &Renderer, b: &gpu::Buffer) -> Vec<u8> {
    let slice = b.slice(..);
    slice.map_async(gpu::MapMode::Read, |result| result.unwrap());
    let _ = r.device.poll(gpu::PollType::wait_indefinitely());
    let bytes = slice.get_mapped_range().to_vec();
    b.unmap();
    bytes
}

pub(super) fn texture(r: &Renderer, w: u32, h: u32, format: gpu::TextureFormat) -> gpu::Texture {
    r.device.create_texture(&gpu::TextureDescriptor {
        label: None,
        size: gpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: gpu::TextureDimension::D2,
        format,
        usage: gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

pub(super) fn mesh(r: &Renderer, cor: bool) -> &GpuMesh {
    &r.model_gpu_cache[&handle(cor)].as_ref().unwrap()[0]
}

pub(super) fn bind<'a>(r: &'a Renderer, pass: &mut gpu::RenderPass<'a>, shadow: bool, cor: bool) {
    let m = &r.model_gpu_cache[&handle(cor)].as_ref().unwrap()[r.model_draw_commands[0].mesh_idx];
    let geo = r.gpu_driven.mesh_draw(&m.geometry, m.index_count);
    let offset = r.model_draw_commands[0].joint_offset;
    let geo = r.morph.morph_vertex(geo, &r.model_draw_commands[0]);
    let joints = m
        .skin_group(&r.model_draw_commands[0])
        .unwrap_or_else(|| r.joint_page_bind_group(joint_pages::joint_page_of(offset)));
    if shadow {
        pass.set_bind_group(0, &r.shadow_map.uniform_bind_group, &[0]);
        pass.set_bind_group(1, joints, &[]);
    } else {
        pass.set_bind_group(0, &r.model_uniform_bind_groups[0], &[]);
        pass.set_bind_group(1, &r.lighting_bind_group, &[]);
        pass.set_bind_group(2, &m.material_bg, &[]);
        pass.set_bind_group(3, joints, &[]);
    }
    pass.set_vertex_buffer(0, geo.vertex.slice(..));
    pass.set_index_buffer(geo.index.slice(..), geo.index.format());
}

pub(super) struct Ray {
    pub pipeline: gpu::ComputePipeline,
    pub group: gpu::BindGroup,
    pub dst: gpu::Buffer,
}

pub(super) fn ray(r: &Renderer, cor: bool, count: u32) -> Ray {
    let cmd = &r.model_draw_commands[0];
    let index = r
        .pt_dynamic_draws
        .first()
        .map_or(cmd.mesh_idx, |d| d.mesh_idx);
    let m = &r.model_gpu_cache[&handle(cor)].as_ref().unwrap()[index];
    let centers = m
        .cor
        .as_deref()
        .filter(|_| r.pt_dynamic_draws.first().is_none_or(|d| d.cor));
    let (layout, pipeline) = pt_dynamic_skin::skin_pipeline(&r.device, centers.is_some());
    let src = r
        .morph
        .vertex_buffer(handle(cor), cmd.joint_offset, index)
        .unwrap_or(r.gpu_driven.mesh_draw(&m.geometry, m.index_count).vertex);
    let dst = buffer(
        r,
        u64::from(count + 1) * 96,
        gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_SRC,
    );
    let params = r
        .device
        .create_buffer_init(&gpu::util::BufferInitDescriptor {
            label: None,
            usage: gpu::BufferUsages::UNIFORM,
            contents: &[
                bytemuck::bytes_of(&IDENTITY_MAT4),
                bytemuck::bytes_of(&[
                    1,
                    count,
                    joint_pages::joint_offset_in_page(cmd.joint_offset) as u32,
                    0,
                ]),
            ]
            .concat(),
        });
    let group = r.skin_window_group(
        &layout,
        &params,
        src,
        &dst,
        (0, dst.size()),
        cmd.joint_offset,
        centers,
    );
    Ray {
        pipeline,
        group,
        dst,
    }
}

fn ray_points(r: &Renderer, cor: bool, count: u32) -> Vec<Point> {
    ray_vertices(r, cor, count)
        .into_iter()
        .map(|v| v.position)
        .collect()
}

fn ray_vertices(r: &Renderer, cor: bool, count: u32) -> Vec<Vertex3D> {
    let ray = ray(r, cor, count);
    read_window(r, &ray, count)
}

fn read_window(r: &Renderer, ray: &Ray, count: u32) -> Vec<Vertex3D> {
    let mut encoder = r.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        pass.set_pipeline(&ray.pipeline);
        pass.set_bind_group(0, &ray.group, &[]);
        pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
    }
    let size = u64::from(count) * 96;
    let staging = buffer(
        r,
        size,
        gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
    );
    encoder.copy_buffer_to_buffer(&ray.dst, 96, &staging, 0, size);
    r.queue.submit([encoder.finish()]);
    read(r, &staging)
        .chunks_exact(96)
        .map(|v| bytemuck::pod_read_unaligned(v))
        .collect()
}

pub(super) fn base(shadow: bool, cor: bool) -> String {
    let source = if shadow {
        crate::shadows::SHADOW_SHADER_SKINNED
    } else {
        SCENE_SHADER
    };
    if cor {
        cor_shader::specialize(
            source,
            if shadow {
                cor_shader::Kind::Shadow
            } else {
                cor_shader::Kind::Scene
            },
        )
    } else {
        source.to_owned()
    }
}

fn point_source(shadow: bool, cor: bool, count: u32) -> String {
    let mut source = base(shadow, cor);
    if shadow && !cor {
        source = source.replace(
            "struct ShadowVertexInput {",
            "struct ShadowVertexInput { @builtin(vertex_index) vertex_index:u32,",
        );
    }
    let (input, body) = if shadow {
        source = source
            .replace("@vertex\nfn vs_shadow_skinned", "fn vs_shadow_skinned")
            .replace("-> @builtin(position) vec4<f32>", "-> vec4<f32>");
        (
            "ShadowVertexInput",
            "let now=vs_shadow_skinned(v); let prev=now;",
        )
    } else {
        source = source.replace("@vertex\nfn vs_main_scene", "fn vs_main_scene");
        (
            "VertexInputScene",
            "let result=vs_main_scene(v); let now=result.curr_clip; let prev=result.prev_clip;",
        )
    };
    source
        + &format!(
            r#"
struct Measured {{
    @builtin(position) clip: vec4<f32>,
    @location(0) now: vec4<f32>,
    @location(1) prev: vec4<f32>,
}}
@vertex fn measure(v:{input})->Measured {{
    {body}
    let x = (f32(v.vertex_index)+0.5)*2.0/{count}.0-1.0;
    return Measured(vec4<f32>(x,0.0,0.5,1.0),now,prev);
}}
struct Pair {{ @location(0) now:vec4<f32>, @location(1) prev:vec4<f32> }}
@fragment fn capture(v:Measured)->Pair {{ return Pair(v.now,v.prev); }}
"#
        )
}

pub(super) fn pipeline(
    r: &Renderer,
    shadow: bool,
    cor: bool,
    source: String,
    entry: &str,
    points: bool,
) -> gpu::RenderPipeline {
    let d = &r.device;
    let shader = d.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("cor_measure"),
        source: gpu::ShaderSource::Wgsl(source.into()),
    });
    let layout = joint_pages::joint_layout(d, cor);
    let groups = if shadow {
        vec![Some(&r.shadow_map.uniform_layout), Some(&layout)]
    } else {
        vec![
            Some(&r.uniform_3d_layout),
            Some(&r.lighting_layout),
            Some(&r.scene_material_layout),
            Some(&layout),
        ]
    };
    let pl = d.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &groups,
        immediate_size: 0,
    });
    let targets = vec![
        Some(gpu::ColorTargetState {
            format: if points {
                gpu::TextureFormat::Rgba32Float
            } else {
                gpu::TextureFormat::Rgba8Unorm
            },
            blend: None,
            write_mask: gpu::ColorWrites::ALL
        });
        if points { 2 } else { 1 }
    ];
    d.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: Some("cor_measure"),
        layout: Some(&pl),
        vertex: gpu::VertexState {
            module: &shader,
            entry_point: Some(entry),
            buffers: &[Vertex3D::desc()],
            compilation_options: Default::default(),
        },
        fragment: Some(gpu::FragmentState {
            module: &shader,
            entry_point: Some("capture"),
            targets: &targets,
            compilation_options: Default::default(),
        }),
        primitive: gpu::PrimitiveState {
            topology: if points {
                gpu::PrimitiveTopology::PointList
            } else {
                gpu::PrimitiveTopology::TriangleList
            },
            ..Default::default()
        },
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    })
}

pub(super) fn points(r: &Renderer, shadow: bool, cor: bool, count: u32) -> [Vec<Point>; 2] {
    let use_cor = cor && r.model_draw_commands[0].cor;
    measure(r, shadow, cor, count, point_source(shadow, use_cor, count))
}

fn measure(r: &Renderer, shadow: bool, cor: bool, count: u32, source: String) -> [Vec<Point>; 2] {
    assert_eq!(count % 16, 0);
    let pipeline = pipeline(
        r,
        shadow,
        cor && r.model_draw_commands[0].cor,
        source,
        "measure",
        true,
    );
    let textures = [(); 2].map(|_| texture(r, count, 1, gpu::TextureFormat::Rgba32Float));
    let views = textures
        .each_ref()
        .map(|t| t.create_view(&Default::default()));
    let mut enc = r.device.create_command_encoder(&Default::default());
    {
        let targets = views.each_ref().map(|v| {
            Some(gpu::ColorTarget::new(
                v,
                gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                gpu::StoreOp::Store,
            ))
        });
        let mut pass = enc.begin_render(&gpu::RenderTargets {
            label: None,
            color: &targets,
            depth: None,
            timestamps: None,
        });
        pass.set_pipeline(&pipeline);
        bind(r, &mut pass, shadow, cor);
        pass.draw(0..count, 0..1);
    }
    let reads = textures.each_ref().map(|t| {
        r.record_quality_texture(
            &mut enc,
            t,
            "cor",
            quality_readback::ReadbackKind::Hdr,
            gpu::TextureAspect::All,
            16,
        )
    });
    r.queue.submit([enc.finish()]);
    reads.map(|b| {
        read(r, &b.buffer)
            .chunks_exact(16)
            .map(|v| {
                let [x, y, z, w]: [f32; 4] = bytemuck::pod_read_unaligned(v);
                assert!((w - 1.).abs() < 1e-6);
                [x, y, z]
            })
            .collect()
    })
}

fn compare(a: &[Point], b: &[Point]) {
    assert_eq!(a.len(), b.len());
    let error = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| length(sub(x, y)))
        .reduce(f32::max)
        .unwrap();
    eprintln!("maximum error {error}");
    assert!(error < TOL);
}

#[test]
fn cor_position_parity_and_history() {
    let Some(mut r) = renderer(false) else { return };
    let fixture = cylinder(SIDES, RINGS);
    cache(&mut r, &fixture, true);
    let count = fixture.vertices.len() as u32;
    let mut previous: Option<Vec<Point>> = None;
    for (axis, angle) in [(1, 170.), (2, 110.)] {
        stage(&mut r, true, [IDENTITY_MAT4, rotation(axis, angle)]);
        let [scene, prev] = points(&r, false, true, count);
        let [shadow, _] = points(&r, true, true, count);
        let ray = ray_points(&r, true, count);
        let expected = reference(&fixture, axis, angle, true);
        compare(&prev, previous.as_ref().unwrap_or(&expected));
        for path in [&scene, &shadow, &ray] {
            compare(path, &expected);
        }
        compare(&scene, &shadow);
        compare(&scene, &ray);
        compare(&ray, &shadow);
        previous = Some(expected);
    }
}

#[test]
fn cor_non_similarity_and_ordinary_invariance() {
    let Some(mut r) = renderer(false) else { return };
    let fixture = cylinder(SIDES, RINGS);
    let count = fixture.vertices.len() as u32;
    cache(&mut r, &fixture, false);
    let pose = [IDENTITY_MAT4, mat4_scale(rotation(1, 170.), [1., 1.4, 1.])];
    stage(&mut r, false, pose);
    let ordinary = points(&r, false, false, count)[0].clone();
    assert!(mesh(&r, false).cor.is_none() && r.cor.is_none());
    cache(&mut r, &fixture, true);
    for other in [pose[1], mat4_scale(rotation(1, 170.), [0.9; 3])] {
        stage(&mut r, false, [IDENTITY_MAT4, other]);
        let linear = points(&r, false, false, count)[0].clone();
        if other == pose[1] {
            assert_eq!(linear, ordinary);
        }
        stage(&mut r, true, [IDENTITY_MAT4, other]);
        assert_eq!(points(&r, false, true, count)[0], linear);
        assert_eq!(
            points(&r, true, true, count)[0],
            points(&r, true, false, count)[0]
        );
        assert_eq!(ray_points(&r, true, count), ray_points(&r, false, count));
    }
}

#[test]
fn cor_morph_release_on_a_second_page_and_antipodes() {
    let Some(mut r) = renderer(false) else { return };
    let mut fixture = cylinder(SIDES, RINGS);
    let count = fixture.vertices.len();
    let mut builder = crate::morph_targets::MorphTargetsBuilder::new(count);
    builder.add_target(0, Some(&vec![[0.125, 0., 0.]; count]), None, None, |_, d| d);
    fixture.morph = Some(Arc::new(
        builder.build(Arc::new(vec!["width".into()])).unwrap(),
    ));
    cache(&mut r, &fixture, true);
    let mut prior = None::<Vec<Point>>;
    for weight in [1., 0.] {
        r.begin_frame();
        r.current_vp_matrix = IDENTITY_MAT4;
        r.velocity_ref_vp = IDENTITY_MAT4;
        let padding = vec![IDENTITY_MAT4; 1024];
        r.place_staged_joint_group(&padding, &padding).unwrap();
        r.place_staged_joint_group(&padding[..7], &padding[..7])
            .unwrap();
        r.set_joint_matrices_scaled(
            19,
            &[IDENTITY_MAT4, rotation(1, 170.)],
            0.01,
            [0.; 3],
            0.,
            1.,
        );
        r.stage_morph_weights(19, &[weight]);
        r.draw_model_cached_skinned(handle(true), [0.; 3], 0.01, [1.; 4]);
        r.flush_joint_matrices();
        r.flush_model_uniforms();
        assert_eq!(r.model_draw_commands[0].joint_offset, 1031.);
        let shadow = crate::shadows::ShadowUniforms {
            light_vp: IDENTITY_MAT4,
            model: IDENTITY_MAT4,
            misc: [7., 0., 0., 0.],
            wind: [0.; 4],
        };
        r.queue
            .write_buffer(&r.shadow_map.uniform_buffer, 0, bytemuck::bytes_of(&shadow));
        let [now, prev] = points(&r, false, true, count as u32);
        let mut morphed = fixture.clone();
        let mut verts = fixture.vertices.to_vertices();
        for v in &mut verts {
            v.position[0] += 0.125 * weight;
        }
        morphed.vertices = verts.into();
        morphed.vertices.cor = fixture.vertices.cor.clone();
        let expected = reference(&morphed, 1, 170., true)
            .into_iter()
            .map(|p| p.map(|x| x * 0.01))
            .collect::<Vec<_>>();
        compare(&now, &expected);
        r.split.active = true;
        r.split.index = 1;
        r.flush_joint_matrices();
        compare(&points(&r, false, true, count as u32)[0], &expected);
        r.split.active = false;
        r.split.index = 0;
        compare(&prev, prior.as_ref().unwrap_or(&expected));
        compare(&points(&r, true, true, count as u32)[0], &expected);
        compare(&ray_points(&r, true, count as u32), &expected);
        prior = Some(expected);
    }
    stage(&mut r, true, [rotation(1, -119.9), rotation(1, -120.1)]);
    let expected = reference(&fixture, 1, -0.2, true)
        .into_iter()
        .map(|p| transform(&rotation(1, -119.9), p))
        .collect::<Vec<_>>();
    compare(&points(&r, false, true, count as u32)[0], &expected);
}

#[test]
fn cor_mixed_frame_and_material_helper() {
    let Some(mut r) = renderer(false) else { return };
    let fixture = cylinder(SIDES, RINGS);
    cache(&mut r, &fixture, false);
    r.set_taa_enabled(false);
    r.set_auto_exposure(false);
    r.set_ssgi_enabled(false);
    r.set_ssao_enabled(false);
    r.set_film_grain(0.);
    r.set_bloom_enabled(false);
    r.set_shadows_enabled(true);
    let mut scene = crate::scene::SceneGraph::new();
    let mut profiler = crate::profiler::Profiler::new();
    let mut render = |r: &mut Renderer, ids: &[u64]| {
        r.begin_frame();
        r.set_clear_color(41., 28., 87., 255.);
        r.begin_mode_3d(0., 0., 3., 0., 0., 0., 0., 1., 0., 42., 0.);
        for &id in ids {
            let at = [if id == 1 { 0. } else { 0.55 }, 0., 0.];
            r.set_joint_matrices_scaled(id, &[IDENTITY_MAT4, rotation(1, 170.)], 1., at, 0., 1.);
            r.draw_model_cached_skinned(id, at, 1., [1.; 4]);
        }
        r.screenshot_requested = true;
        r.end_frame_with_scene(&mut scene, &mut profiler);
        r.screenshot_data.take().unwrap().2
    };
    let before = render(&mut r, &[1]);
    assert!(before.chunks_exact(4).any(|p| p != &before[..4]));
    assert!(r.cor.is_none());
    assert!(!r.scene_pipeline.full.cor_built());
    assert!(!r.scene_depth_opaque_pipeline.full.cor_built());
    assert!(!r.shadow_map.pipeline_skinned.cor_built());
    cache(&mut r, &fixture, true);
    let both = render(&mut r, &[1, 2, 1]);
    assert!(before != both);
    let after = render(&mut r, &[1]);
    let changed = before.iter().zip(&after).filter(|(x, y)| x != y).count();
    assert_eq!(changed, 0, "ordinary pixels changed after mixed draws");
    let material = r
        .compile_material(
            r#"
#include "material_abi.wgsl"
@vertex fn vs_main(v:VertexInput)->@builtin(position) vec4<f32>{
    return view.view_proj * world_position_from_skinned(v.position,v,true);
}
@fragment fn fs_main()->OpaqueOut {
    var o:OpaqueOut;
    o.hdr=vec4<f32>(1.0);
    return o;
}
"#,
        )
        .unwrap();
    r.begin_frame();
    r.begin_mode_3d(0., 0., 3., 0., 0., 0., 0., 1., 0., 42., 0.);
    r.set_joint_matrices(&[IDENTITY_MAT4; 7]);
    r.draw_model_cached_skinned(1, [0.; 3], 1., [1.; 4]);
    r.set_joint_matrices(&[IDENTITY_MAT4, rotation(1, 170.)]);
    r.submit_material_draw(material, 2, 0, [0.; 3], 1., [1.; 4]);
    r.end_frame_with_scene(&mut scene, &mut profiler);
    let draw = r.material_system.commands[0].skin.as_ref().unwrap();
    assert!(draw.group.is_some() && draw.bounds.is_some());
    assert_eq!(draw.offset, 7.);
    r.evict_model_cache(2);
    assert!(r.material_system.commands.iter().all(|c| c.skin.is_none()));
    assert!(r.cor.is_none());
}

#[test]
fn cor_widened_levels_keep_centers_but_ray_proxies_are_linear() {
    use crate::models::{ModelData, SkinLod, SkinLodPlacement::Only};
    let Some(mut r) = renderer(false) else { return };
    let mut proxy = cylinder(16, 9);
    proxy.material_name = Some(RAY_PROXY_MATERIAL.into());
    let mut model = ModelData {
        meshes: vec![Arc::new(cylinder(48, 33)), Arc::new(cylinder(32, 17))],
        mesh_transforms: vec![],
        mesh_sources: vec![],
        mesh_joints: vec![],
        mesh_cast_shadows: vec![],
        source_geometry_sha256: None,
        bbox_min: [-1.; 3],
        bbox_max: [1.; 3],
        skin_lod: SkinLod {
            thresholds: vec![10.],
            placements: vec![Only(0), Only(1)],
        },
    };
    for m in &mut model.meshes {
        Arc::make_mut(m).vertices.cor_levels = 2;
    }
    // Exercise ray submission and its compute window even without hardware ray queries.
    r.hw_rt_enabled = true;
    r.ray_scene_allowed = true;
    r.ssgi_enabled = true;
    for use_proxy in [false, true] {
        if use_proxy {
            model.meshes.push(Arc::new(proxy.clone()));
            model.skin_lod.placements.push(Only(0));
        }
        assert!(r.cache_model_data(handle(true), &model));
        for level in [0, 1] {
            r.set_skin_lod_force(level);
            stage(&mut r, true, [IDENTITY_MAT4, rotation(1, 170.)]);
            assert_eq!(r.model_draw_commands.len(), 1);
            assert_eq!(r.model_draw_commands[0].mesh_idx, level as usize);
            let visible = &model.meshes[level as usize];
            let expected = reference(visible, 1, 170., true);
            for shadow in [false, true] {
                compare(
                    &points(&r, shadow, true, expected.len() as u32)[0],
                    &expected,
                );
            }
            let index = if use_proxy { 2 } else { 0 };
            assert_eq!(r.pt_dynamic_draws.len(), 1);
            assert_eq!(r.pt_dynamic_draws[0].mesh_idx, index);
            assert_eq!(r.proxy_draws.len(), usize::from(use_proxy));
            if use_proxy {
                assert_eq!(r.proxy_draws[0].draw.mesh_idx, index);
                let _ = Renderer::proxy_casters(
                    &r.morph,
                    &r.proxy_draws,
                    &r.model_gpu_cache,
                    &r.gpu_driven,
                );
            }
            let uploaded = &r.model_gpu_cache[&handle(true)].as_ref().unwrap()[index];
            assert_eq!(uploaded.cor.is_some(), !use_proxy);
            let expected = reference(&model.meshes[index], 1, 170., !use_proxy);
            let ray = ray_vertices(&r, true, expected.len() as u32);
            compare(
                &ray.iter().map(|v| v.position).collect::<Vec<_>>(),
                &expected,
            );
            if use_proxy {
                continue;
            }
            let middle = ray[ray.len() / 2 - 24];
            let rot = rotation(1, 85.);
            compare(&[middle.normal], &[transform(&rot, [1., 0., 0.])]);
            compare(
                &[middle.tangent[..3].try_into().unwrap()],
                &[transform(&rot, [0., 0., 1.])],
            );
            assert_eq!(middle.tangent[3], -1.);
        }
        r.evict_model_cache(handle(true));
    }
}

/// A figure's ray proxy is morphed by its own targets where it stands in for the figure (the
/// lamps' cubes, the character shadow tiles, the ray scene), whatever level is drawn, and nowhere
/// else. The proxy has one of the figure's targets, as an exporter leaves it.
#[test]
fn a_ray_proxy_takes_its_own_morphed_vertices() {
    use crate::models::{ModelData, SkinLod, SkinLodPlacement::Only};
    let Some(mut r) = renderer(false) else { return };
    let names = Arc::new(["jaw", "blink", "skirt"].map(String::from).to_vec());
    let morphed = |mut mesh: MeshData, slots: &[u32], skip_inactive: bool| {
        let count = mesh.vertices.len();
        let mut builder = crate::morph_targets::MorphTargetsBuilder::new(count);
        for &slot in slots {
            let delta = [0.125 * (slot + 1) as f32, 0., 0.];
            builder.add_target(slot, Some(&vec![delta; count]), None, None, |_, d| d);
        }
        let mut targets = builder.build(names.clone()).unwrap();
        if skip_inactive {
            targets.skip_inactive_slots();
        }
        mesh.morph = Some(Arc::new(targets));
        mesh.vertices.cor = None;
        Arc::new(mesh)
    };
    // The frame's job count and vertices, and whether the proxy casts from vertices of its own.
    let submit = |r: &mut Renderer, key: u64, weights: [f32; 3], lamps: bool, tiles: u32| {
        r.begin_frame();
        r.set_immediate_local_cast(lamps);
        r.character_shadows.active = tiles;
        r.set_joint_matrices_scaled(key, &[IDENTITY_MAT4; 2], 1., [0.; 3], 0., 1.);
        r.stage_morph_weights(key, &weights);
        r.draw_model_cached_skinned(handle(false), [0.; 3], 1., [1.; 4]);
        flush_capture(r);
        assert_eq!(r.model_draw_commands[0].mesh_idx, 1);
        let mesh = &r.model_gpu_cache[&handle(false)].as_ref().unwrap()[2];
        let shared = r.gpu_driven.mesh_draw(&mesh.geometry, mesh.index_count);
        let casters =
            Renderer::proxy_casters(&r.morph, &r.proxy_draws, &r.model_gpu_cache, &r.gpu_driven);
        let own = r.morph.vertex_buffer(handle(false), 0., 2);
        assert_eq!(casters.vbs.len(), usize::from(lamps || tiles > 0));
        for vertex in &casters.vbs {
            assert!(std::ptr::eq(*vertex, own.unwrap_or(shared.vertex)));
        }
        let stats = r.morph_frame_stats();
        (stats.jobs, stats.vertices, own.is_some())
    };
    const SKIRT: [f32; 3] = [0., 0., 0.5];
    const JAW: [f32; 3] = [0.5, 0., 0.];
    let (fine, coarse, small) = (cylinder(48, 33), cylinder(32, 17), cylinder(16, 9));
    let (body, proxy) = (32 * 17, 16 * 9);
    r.set_skin_lod_force(1);
    for skip_inactive in [false, true] {
        let mut small = small.clone();
        small.material_name = Some(RAY_PROXY_MATERIAL.into());
        let model = ModelData {
            meshes: vec![
                morphed(fine.clone(), &[0, 1, 2], false),
                morphed(coarse.clone(), &[0, 1, 2], false),
                morphed(small.clone(), &[2], skip_inactive),
            ],
            mesh_transforms: vec![],
            mesh_sources: vec![],
            mesh_joints: vec![],
            mesh_cast_shadows: vec![],
            source_geometry_sha256: None,
            bbox_min: [-1.; 3],
            bbox_max: [1.; 3],
            skin_lod: SkinLod {
                thresholds: vec![10.],
                placements: vec![Only(0), Only(1), Only(0)],
            },
        };
        assert!(r.cache_model_data(handle(false), &model));
        let key = 40 + 10 * u64::from(skip_inactive);
        r.set_local_light_shadows(0, 0);
        assert_eq!(submit(&mut r, key, SKIRT, true, 0), (1, body, false));
        r.set_local_light_shadows(1, 128);
        // (the process's first device decides whether any gets cubes: tests/ray_proxy_morph.rs has
        // a process of its own)
        let cubes = r.shadow_map.local_lights.active();
        if cubes {
            assert_eq!(submit(&mut r, key, SKIRT, true, 0), (2, body + proxy, true));
        }
        assert_eq!(submit(&mut r, key, SKIRT, false, 0), (1, body, false));
        assert_eq!(
            submit(&mut r, key, SKIRT, false, 1),
            (2, body + proxy, true)
        );
        // Weights at zero: no job at all. A shape the proxy lacks: its author can spare it.
        assert_eq!(submit(&mut r, key + 1, [0.; 3], false, 1), (0, 0, false));
        let jobs = if skip_inactive {
            (1, body, false)
        } else {
            (2, body + proxy, true)
        };
        assert_eq!(submit(&mut r, key + 2, JAW, false, 1), jobs);
        // The ray scene alone.
        r.hw_rt_enabled = true;
        r.ray_scene_allowed = true;
        r.ssgi_enabled = true;
        assert!(submit(&mut r, key, SKIRT, false, 0).2);
        assert_eq!(r.pt_dynamic_draws.len(), 1);
        assert_eq!(r.pt_dynamic_draws[0].mesh_idx, 2);
        assert!(r.pt_dynamic_draws[0].morphed);
        let expected: Vec<Point> = small
            .vertices
            .positions()
            .iter()
            .map(|p| [p[0] + 0.1875, p[1], p[2]])
            .collect();
        compare(&ray_points(&r, false, expected.len() as u32), &expected);
        r.hw_rt_enabled = false;
        r.evict_model_cache(handle(false));
    }
}

#[test]
fn cor_seam_reference_and_ray_fallback_tangents() {
    let Some(mut r) = renderer(false) else { return };
    let mut fixture = cylinder(8, 5);
    let centers = fixture.vertices.cor.clone();
    let mut verts = fixture.vertices.to_vertices();
    let count = verts.len() as u32;
    let mut seam = verts[16];
    seam.weights = [1. / 3., 1. / 3., 1. / 3., 0.];
    for (i, joints) in [[0., 1., 2., 0.], [1., 2., 0., 0.]].into_iter().enumerate() {
        seam.joints = joints;
        verts[16 + i] = seam;
    }
    verts[0].weights = [0.; 4];
    let rigid = verts[0].tangent;
    fixture.vertices = verts.into();
    fixture.vertices.cor = centers;
    let centers = Arc::get_mut(fixture.vertices.cor.as_mut().unwrap()).unwrap();
    centers.positions[17] = centers.positions[16];
    cache(&mut r, &fixture, true);
    let mut pose = [IDENTITY_MAT4, rotation(1, 120.), rotation(1, -120.)];
    let submit = |r: &mut Renderer, pose: &[Matrix]| {
        r.begin_frame();
        r.set_joint_matrices(pose);
        r.draw_model_cached_skinned(handle(true), [0.; 3], 1., [1.; 4]);
        r.flush_joint_matrices();
    };
    submit(&mut r, &pose);
    let window = ray(&r, true, count);
    let first = read_window(&r, &window, count);
    compare(&[first[16].position], &[first[17].position]);
    assert_eq!(first[0].tangent, rigid);
    pose[1] = mat4_scale(rotation(1, 90.), [1., 2., 1.]);
    pose[2] = IDENTITY_MAT4;
    submit(&mut r, &pose);
    let second = read_window(&r, &window, count);
    let expected = [1. / 5f32.sqrt(), 0., 2. / 5f32.sqrt()];
    compare(&[second[16].tangent[..3].try_into().unwrap()], &[expected]);
    assert_eq!(second[16].tangent[3], -1.);
}

const SKIN_MATERIAL: &str = r#"
#include "material_abi.wgsl"
@vertex fn vs_main(v:VertexInput)->@builtin(position) vec4<f32>{
    return view.view_proj * world_position_from_skinned(v.position,v,true);
}
@fragment fn fs_main()->OpaqueOut {return OpaqueOut();}
"#;

#[test]
fn cor_sampled_animation_stages_morph_with_joints() {
    let Some(mut r) = renderer(false) else { return };
    let mut mesh = cylinder(8, 5);
    let count = mesh.vertices.len();
    let mut builder = crate::morph_targets::MorphTargetsBuilder::new(count);
    builder.add_target(0, Some(&vec![[0.125, 0., 0.]; count]), None, None, |_, d| d);
    mesh.morph = Some(Arc::new(
        builder.build(Arc::new(vec!["width".into()])).unwrap(),
    ));
    r.cache_model_if_static(7, &[mesh]);
    let mat = r.compile_material(SKIN_MATERIAL).unwrap();
    let (mut models, handle) = crate::anim_morph::tests::sampled_instance();
    models.anim_set_morph_weight(handle, 0, 0.5);
    r.begin_frame();
    crate::anim_morph::sample_and_stage(&mut models, &mut r, handle, 0, 0.5, 1., [0.; 3], 0.);
    r.submit_material_draw(mat, 7, 0, [0.; 3], 1., [1.; 4]);
    r.flush_joint_matrices();
    assert_eq!(models.anim_morph_weight(handle, 0), 0.75);
    assert!(r.morph.vertex_buffer(7, 0., 0).is_some());
}

#[test]
fn cor_material_figure_shares_mixed_pose_and_page() {
    let Some(mut r) = renderer(false) else { return };
    let mut mesh = cylinder(8, 5);
    let count = mesh.vertices.len();
    let mut builder = crate::morph_targets::MorphTargetsBuilder::new(count);
    builder.add_target(0, Some(&vec![[0.125, 0., 0.]; count]), None, None, |_, d| d);
    mesh.morph = Some(Arc::new(
        builder.build(Arc::new(vec!["width".into()])).unwrap(),
    ));
    let mut plain = mesh.clone();
    plain.vertices.cor = None;
    r.cache_model_if_static(7, &[plain, mesh.clone(), mesh]);
    let mat = r.compile_material(SKIN_MATERIAL).unwrap();
    r.begin_frame();
    let pad = [IDENTITY_MAT4; 1024];
    r.place_staged_joint_group(&pad, &pad).unwrap();
    let a = [mat4_translate(IDENTITY_MAT4, [7., 0., 0.]); 2];
    let b = [rotation(1, 90.); 2];
    r.set_joint_matrices(&a);
    r.stage_morph_weights(10, &[1.]);
    r.set_joint_matrices(&b);
    r.stage_morph_weights(11, &[0.]);
    for _ in 0..2 {
        for i in 0..3 {
            r.submit_material_draw(mat, 7, i, [0.; 3], 1., [1.; 4]);
        }
    }
    assert_eq!(&r.frame_joint_data_prev[1024..], &[a, b].concat());
    assert_eq!(&r.frame_joint_data[1024..], &[a, b].concat());
    assert_eq!(r.cor.as_ref().unwrap().figures.len(), 2);
    r.flush_joint_matrices();
    for index in 0..3 {
        assert!(r.morph.vertex_buffer(7, 1024., index).is_some());
        assert!(r.morph.vertex_buffer(7, 1026., index).is_none());
    }
    let system = &r.material_system;
    for i in 0..6 {
        let draw = system.commands[i].skin.as_ref().unwrap();
        assert_eq!(draw.offset, 1024. + 2. * (i / 3) as f32);
        assert!(draw.group.is_some());
        assert_eq!(draw.shader.is_some(), i % 3 != 0);
        assert_eq!(
            system.per_draw_scratch[i].uniforms.skin_info[0],
            (i / 3 * 2) as u32
        );
    }
    let (lo, hi) = system.instance_bounds(&system.commands[1], ([-1.; 3], [1.; 3]));
    assert!(lo[0] < -7. && hi[0] > 7.);
}

#[test]
fn cor_reload_waits_for_next_frame() {
    use material_pipeline::{Bucket, FragmentProfile};
    let Some(mut r) = renderer(false) else { return };
    let mesh = cylinder(8, 5);
    cache(&mut r, &mesh, true);
    let path = std::env::temp_dir().join(format!("bloom-cor-reload-{}.wgsl", std::process::id()));
    std::fs::write(&path, SKIN_MATERIAL).unwrap();
    let mat = r
        .compile_material_from_file(&path, FragmentProfile::Opaque, Bucket::Opaque, false)
        .unwrap();
    let submit = |r: &mut Renderer| {
        r.set_joint_matrices(&[IDENTITY_MAT4; 2]);
        r.submit_material_draw(mat, handle(true), 0, [0.; 3], 1., [1.; 4]);
    };
    r.begin_frame();
    submit(&mut r);
    std::fs::write(
        &path,
        SKIN_MATERIAL.replace(
            "world_position_from_skinned(v.position,v,true)",
            "vec4<f32>(v.position,1.0)",
        ),
    )
    .unwrap();
    r.material_hot_reload.test_inject_event(path.clone());
    r.poll_material_hot_reload();
    assert!(r.material_system.pipelines[mat as usize - 1]
        .as_ref()
        .unwrap()
        .skin_module
        .is_some());
    r.flush_joint_matrices();
    r.begin_frame();
    r.poll_material_hot_reload();
    submit(&mut r);
    assert!(r.material_system.commands.iter().all(|c| c.skin.is_none()));
    std::fs::remove_file(path).unwrap();
}

#[test]
fn cor_impulse_displaces_the_pose_in_the_main_pass_and_far_cascade() {
    use material_shadow::CasterStage;
    let Some(mut r) = renderer(false) else { return };
    cache(&mut r, &cylinder(16, 5), true);
    let source = r#"
// bloom: reads_impulse
#include "material_abi.wgsl"
@vertex fn vs_main(v: VertexInput) -> @builtin(position) vec4<f32> {
    var p = world_position_from_skinned(v.position, v, true);
    p.x += 0.5 * impulse_at(vec2<f32>(0.25));
    return view.view_proj * p;
}
@fragment fn fs_main() -> OpaqueOut { return OpaqueOut(); }
"#;
    let mat = r.compile_material(source).unwrap();
    r.begin_frame();
    r.impulse_field.submit_splat(0.25, 0.25, 1., 1.);
    r.set_joint_matrices(&[mat4_translate(IDENTITY_MAT4, [-0.25, 0., 0.5]); 2]);
    r.submit_material_draw(mat, handle(true), 0, [0.; 3], 1., [1.; 4]);
    r.flush_joint_matrices();
    let sys = &mut r.material_system;
    assert!(sys.commands[0].skin_module().is_some());
    sys.flush_per_draw(&r.queue);
    let mut view: material_system::PerViewUniforms = bytemuck::Zeroable::zeroed();
    view.view_proj = IDENTITY_MAT4;
    view.impulse_rect = r.impulse_field.rect;
    view.impulse_prev_rect = r.impulse_field.prev_rect;
    sys.update_frame_uniforms(&r.device, &r.queue, &bytemuck::Zeroable::zeroed(), &view);
    let colors: Vec<_> = skin_scattering::main_pass_targets(None)
        .into_iter()
        .map(|t| texture(&r, 64, 64, t.unwrap().format).create_view(&Default::default()))
        .collect();
    let attachments: Vec<_> = colors
        .iter()
        .map(|v| {
            Some(gpu::ColorTarget::new(
                v,
                gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                gpu::StoreOp::Store,
            ))
        })
        .collect();
    let mut enc = r.device.create_command_encoder(&Default::default());
    r.impulse_field.update(&r.queue, &mut enc);
    let copies = [false, true].map(|shadow| {
        let depth = texture(&r, 64, 64, formats::DEPTH_FORMAT);
        let target = depth.create_view(&Default::default());
        {
            let mut pass = enc.begin_render(&gpu::RenderTargets {
                label: None,
                color: if shadow { &[] } else { &attachments },
                timestamps: None,
                depth: Some(gpu::DepthTarget::new(
                    &target,
                    gpu::LoadOp::Clear(1.),
                    gpu::StoreOp::Store,
                )),
            });
            let fetch = material_shadow::cached_meshes(&r.model_gpu_cache, &r.gpu_driven);
            if shadow {
                r.material_system.draw_shadow_casters(
                    &r.queue,
                    &mut pass,
                    (2, CasterStage::Moving),
                    IDENTITY_MAT4,
                    fetch,
                );
            } else {
                r.material_system.dispatch(&mut pass, None, None, fetch);
            }
        }
        r.record_quality_texture(
            &mut enc,
            &depth,
            "cor_impulse",
            quality_readback::ReadbackKind::Depth,
            gpu::TextureAspect::DepthOnly,
            4,
        )
    });
    r.queue.submit([enc.finish()]);
    for (shadow, copy) in [false, true].into_iter().zip(copies) {
        let bytes = read(&r, &copy.buffer);
        let row = &bytemuck::cast_slice::<u8, f32>(&bytes)[32 * 64..];
        // The pose alone centres at pixel 24. The splat moves it to pixel 40.
        assert_eq!(row[24], 1., "shadow={shadow}");
        assert!(row[40] < 0.9, "shadow={shadow}");
    }
}

#[test]
fn cor_posed_tile_reaches_the_light() {
    let Some(mut r) = renderer(false) else { return };
    let mat = r.compile_material_instanced(SKIN_MATERIAL).unwrap();
    assert!(r.set_material_casts_shadow(mat, 2, 1., false));
    let instances =
        r.create_instance_buffer(&[0., 0., 0., 0., 1., 1., 1., 1., 1.].repeat(512), 512);
    cache(&mut r, &cylinder(8, 5), true);
    r.begin_frame();
    r.set_joint_matrices(&[mat4_translate(IDENTITY_MAT4, [7., 0., 0.]); 2]);
    r.submit_material_draw_instanced(mat, handle(true), 0, instances, 512);
    r.flush_joint_matrices();
    let planes = [[1., 0., 0., -5.]; 6];
    let fetch = material_shadow::cached_meshes(&r.model_gpu_cache, &r.gpu_driven);
    let system = &r.material_system;
    let cmd = &system.commands[0];
    let (_, lo, hi) = fetch(handle(true), 0).unwrap();
    let tile = system.instance_buffers[instances as usize - 1]
        .as_ref()
        .unwrap()
        .tiles[0];
    let outside = |(a, b)| crate::scene::aabb_outside_frustum(&planes, a, b);
    assert!(outside(tile.world_bounds(lo, hi)));
    let (a, b) = system.instance_bounds(cmd, (lo, hi));
    assert!(!outside(tile.world_bounds(a, b)));
    assert!(system.moving_shadow_casters(1, &planes, fetch));
    assert_eq!(system.cached_shadow_casters(1, &planes, 0, fetch).1, 0);
}

#[test]
fn cor_opt_out_builds_only_ordinary_materials() {
    cor_skin::COUNTS.with(|c| c.set([0; 6]));
    let Some(mut r) = renderer(false) else { return };
    let source = SKIN_MATERIAL.replace(
        "world_position_from_skinned(v.position,v,true)",
        "vec4<f32>(v.position,1.0)",
    );
    let plain = r.compile_material(&source).unwrap();
    let helper = r.compile_material(SKIN_MATERIAL).unwrap();
    let fixture = cylinder(8, 5);
    cache(&mut r, &fixture, false);
    r.begin_frame();
    r.set_joint_matrices(&[IDENTITY_MAT4; 2]);
    for _ in 0..10 {
        r.submit_material_draw(helper, handle(false), 0, [0.; 3], 1., [1.; 4]);
    }
    assert_eq!(r.pending_skin_groups.len(), 1);
    r.draw_model_cached_skinned(handle(false), [0.; 3], 1., [1.; 4]);
    r.end_frame_with_scene(
        &mut crate::scene::SceneGraph::new(),
        &mut crate::profiler::Profiler::new(),
    );
    let mat = r.material_system.pipelines[helper as usize - 1]
        .as_ref()
        .unwrap();
    assert!(!mat.pipeline.has_skin_recipe());
    assert!(!r.scene_pipeline.full.has_skin_recipe());
    assert!(!r.shadow_map.pipeline_skinned.has_skin_recipe());
    assert_eq!(
        cor_skin::COUNTS.with(|c| c.get()),
        [0; 6],
        "model lookups, uploads, rotations, draw records, recipes, shader specializations"
    );
    r.begin_frame();
    assert!(r.cor.is_none());
    assert!(r.material_system.commands.iter().all(|c| c.skin.is_none()));
    assert!(r.material_system.pipelines[helper as usize - 1]
        .as_ref()
        .unwrap()
        .skin_module
        .is_none());
    cache(&mut r, &fixture, true);
    r.submit_material_draw(plain, handle(true), 0, [0.; 3], 1., [1.; 4]);
    assert!(r.material_system.commands.iter().all(|c| c.skin.is_none()));
    let mat = r.material_system.pipelines[plain as usize - 1]
        .as_ref()
        .unwrap();
    assert!(mat.skin_module.is_none());
    assert!(!mat.pipeline.has_skin_recipe());
    r.set_joint_matrices(&[IDENTITY_MAT4, rotation(1, 150.)]);
    r.submit_material_draw(helper, handle(true), 0, [0.; 3], 1., [1.; 4]);
    r.flush_joint_matrices();
    let dst = r.material_system.commands[1]
        .skin
        .as_ref()
        .unwrap()
        .posed
        .as_ref()
        .unwrap();
    let staging = buffer(
        &r,
        dst.size(),
        gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
    );
    let mut enc = r.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(dst, 0, &staging, 0, dst.size());
    r.queue.submit([enc.finish()]);
    let positions: Vec<_> = read(&r, &staging)
        .chunks_exact(96)
        .map(|v| bytemuck::pod_read_unaligned::<Vertex3D>(v).position)
        .collect();
    compare(&positions, &reference(&fixture, 1, 150., true));
    let counts = cor_skin::COUNTS.with(|c| c.get());
    assert_eq!(&counts[..4], &[2, 1, 4, 1]);
    assert!(counts[4] > 0 && counts[5] > 0);
}

#[test]
fn cor_vertex_recipes_compile() {
    use cor_pipeline::Vertex as V;
    let Some(r) = renderer(false) else { return };
    for recipe in [
        V::Scene,
        V::Fabric(false),
        V::Fabric(true),
        V::Skin,
        V::Light,
        V::Hair,
        V::Shadow(false),
        V::Shadow(true),
    ] {
        let _ = recipe.module(&r.device);
    }
    for uv in [false, true] {
        for recipe in [
            V::Layered(uv),
            V::Refractive(uv),
            V::LayeredRefractive(uv),
            V::Transmitted(uv),
        ] {
            let _ = recipe.module(&r.device);
        }
    }
}

#[test]
fn cor_first_covered_frame_flushes_once() {
    let Some(mut r) = renderer_with_features(false, true) else {
        return;
    };
    eprintln!("Covered frame hardware ray queries: {}", r.hw_rt_enabled);
    cache(&mut r, &cylinder(8, 5), true);
    r.set_scene_covered(true);
    r.set_ssgi_enabled(true);
    let mut scene = crate::scene::SceneGraph::new();
    for frame in 1..=2 {
        r.begin_frame();
        r.set_joint_matrices(&[IDENTITY_MAT4, rotation(1, frame as f32 * 60.)]);
        r.draw_model_cached_skinned(2, [0.; 3], 1., [1.; 4]);
        r.covered_frame(&mut scene);
        let state = r.cor.as_ref().unwrap();
        assert_eq!((state.flushes, state.extracted), (frame, frame * 2));
        assert!(mesh(&r, true).cor_group(0.).is_some());
    }
}

#[test]
fn cor_scope_owns_one_pose_across_materials_and_batches() {
    let Some(mut r) = renderer(false) else { return };
    let fixture = cylinder(8, 5);
    cache(&mut r, &fixture, false);
    r.cache_model_if_static(8, &[fixture.clone(), fixture]);
    let first = r.compile_material(SKIN_MATERIAL).unwrap();
    let second = r.compile_material(SKIN_MATERIAL).unwrap();
    let instanced = r.compile_material_instanced(SKIN_MATERIAL).unwrap();
    let buffer = r.create_instance_buffer(&[0., 0., 0., 0., 1., 1., 1., 1., 1.], 1);
    r.begin_frame();
    for _ in 0..6 {
        r.set_joint_matrices(&[IDENTITY_MAT4; 2]);
    }
    let draw = |r: &mut Renderer, mat, i| r.submit_material_draw(mat, 8, i, [0.; 3], 1., [1.; 4]);
    for _ in 0..2 {
        draw(&mut r, first, 0);
        draw(&mut r, second, 1);
    }
    for i in 0..2 {
        r.submit_material_draw_instanced(instanced, 8, i, buffer, 1);
    }
    for index in 0..2 {
        assert!(r.begin_material_tiles(8, 3, index));
        for _ in 0..2 {
            r.submit_material_draw_instanced_kept(instanced, 8, index, buffer, 1, 1.);
        }
        r.end_material_tiles(8);
    }
    assert!(r.begin_material_figure(8));
    assert!(!r.begin_material_tiles(8, 3, 0));
    draw(&mut r, first, 1);
    r.draw_model_cached_skinned(8, [0.; 3], 1., [1.; 4]);
    assert_eq!(r.model_draw_commands.last().unwrap().joint_offset, 8.);
    r.submit_material_draw_dissolve(second, 8, 0, 0.5);
    r.submit_material_draw_instanced_kept(instanced, 8, 0, buffer, 1, 1.);
    r.end_material_figure(8);
    assert!(r.begin_material_figure(8));
    r.draw_model_cached_skinned(8, [0.; 3], 1., [1.; 4]);
    draw(&mut r, second, 1);
    r.end_material_figure(8);
    assert!(r.pending_skin_groups.is_empty());
    assert_eq!(
        r.material_system
            .commands
            .iter()
            .map(|cmd| cmd.skin.as_ref().unwrap().offset as usize)
            .collect::<Vec<_>>(),
        [0, 0, 2, 2, 4, 4, 6, 6, 6, 6, 8, 8, 8, 10]
    );
    r.set_joint_matrices(&[IDENTITY_MAT4; 17]);
    r.draw_model_cached_skinned(1, [0.; 3], 1., [1.; 4]);
    draw(&mut r, first, 0);
    assert_eq!(r.cor.as_ref().unwrap().figures.len(), 6);
    r.flush_joint_matrices();
    assert_eq!(r.cor.as_ref().unwrap().extracted, 12);
}

#[test]
fn cor_dead_helper_keeps_pose_for_reachable_call() {
    let Some(mut r) = renderer(false) else { return };
    cache(&mut r, &cylinder(8, 5), true);
    let src = SKIN_MATERIAL.replace("@vertex", "fn pose(v:VertexInput)->vec4<f32>{return world_position_from_skinned(v.position,v,true);}\n@vertex")
        .replace("view.view_proj * world_position_from_skinned(v.position,v,true)", "view.view_proj * vec4<f32>(v.position,1.)");
    let dead = r.compile_material(&src).unwrap();
    let live = r
        .compile_material(&src.replace(
            "view.view_proj * vec4<f32>(v.position,1.)",
            "view.view_proj * pose(v)",
        ))
        .unwrap();
    r.begin_frame();
    r.set_joint_matrices(&[IDENTITY_MAT4; 2]);
    for mat in [dead, live] {
        r.submit_material_draw(mat, 2, 0, [0.; 3], 1., [1.; 4]);
        assert_eq!(r.pending_skin_groups.len(), usize::from(mat == dead));
        assert_eq!(
            r.material_system.commands.last().unwrap().skin.is_some(),
            mat == live
        );
    }
}

#[test]
fn cor_rigid_accessory_keeps_packed_layout_and_bounds() {
    let Some(mut r) = renderer(false) else { return };
    let mut mesh = cylinder(8, 5);
    mesh.alpha_mode = MaterialAlphaMode::Mask;
    mesh.alpha_cutoff = 0.5;
    let mut linear = mesh.clone();
    linear.vertices.cor = None;
    let mut rigid = linear.clone();
    let mut vertices = rigid.vertices.to_vertices();
    for v in &mut vertices {
        v.position[0] += 12.;
        v.joints = [0.; 4];
        v.weights = [0.; 4];
    }
    rigid.vertices = vertices.into();
    let prepared = rigid.prepare_static(true, false);
    rigid.upload_prepared(&r, prepared);
    r.cache_model_if_static(3, &[rigid, linear, mesh]);
    let mat = r.compile_material(SKIN_MATERIAL).unwrap();
    r.begin_frame();
    r.set_joint_matrices(&[IDENTITY_MAT4; 2]);
    for i in 0..3 {
        r.submit_material_draw(mat, 3, i, [2., 0., 0.], 1., [1.; 4]);
    }
    r.flush_joint_matrices();
    let commands = &r.material_system.commands;
    assert!(commands[0].skin.is_none());
    assert!(commands[1].skin.as_ref().unwrap().bounds.unwrap().1[0] > 14.);
    assert!(commands[1].skin_module().is_none() && commands[2].skin_module().is_some());
    let meshes = r.model_gpu_cache[&3].as_ref().unwrap();
    assert_eq!(
        r.gpu_driven
            .mesh_draw(&meshes[0].geometry, meshes[0].index_count)
            .layout,
        VertexLayout::arena()
    );
    assert!(meshes.iter().all(|m| m.shadow_cutout_bg.is_some()));
    for cor in [false, true] {
        let _ = r.shadow_map.pipeline_skinned_cutout.for_skin(cor);
    }
}

#[test]
fn cor_curvature_sees_centimetre_scale() {
    let Some(mut r) = renderer(false) else { return };
    let fixture = cylinder(16, 5);
    let count = fixture.vertices.len() as u32;
    cache(&mut r, &fixture, true);
    let mut m = IDENTITY_MAT4;
    for i in 0..3 {
        m[i][i] = 0.01;
    }
    stage(&mut r, true, [m; 2]);
    // Read the profile's actual curvature for unit bind curvature.
    let source = skin_profile::skin_shader_source(&point_source(false, true, count))
        .replacen("@location(7) skin_weight: vec2<f32>,", "", 1)
        .replace("in.skin_weight.y /", "1.0 /")
        .replace("vec2<f32>(in.skin_weight.x,", "vec2<f32>(1.0,")
        .replace(
            "let now=result.curr_clip;",
            "let now=vec4<f32>(result.skin_weight,0.,1.);",
        );
    let [values, _] = measure(&r, false, true, count, source);
    assert!(
        values.iter().all(|v| (v[1] - 100.).abs() < 0.001),
        "{:?}",
        values[0]
    );
}

#[test]
fn cor_masked_shadow_keeps_ordinary_silhouette() {
    check_masked_shadow(false);
}

#[test]
fn cor_masked_shadow_follows_base_texture_offset() {
    check_masked_shadow(true);
}

fn check_masked_shadow(transformed: bool) {
    let Some(mut r) = renderer(false) else { return };
    let mut fixture = cylinder(16, 5);
    let mut verts = fixture.vertices.to_vertices();
    for v in &mut verts {
        if transformed {
            v.uv = [if v.position[1] > 0. { 0.25 } else { 0.75 }, 0.5];
        } else {
            v.color[3] = if v.position[1] > 0. { 1. } else { 0. };
        }
    }
    if transformed {
        fixture.texture_idx =
            Some(r.register_texture(2, 1, &[255, 255, 255, 0, 255, 255, 255, 255]));
        fixture.texture_params.transforms[0].row_0[2] = 0.5;
    }
    let centers = fixture.vertices.cor.clone();
    fixture.vertices = verts.into();
    fixture.vertices.cor = centers;
    fixture.alpha_mode = MaterialAlphaMode::Mask;
    fixture.alpha_cutoff = 0.5;
    let mut linear = fixture.clone();
    linear.vertices.cor = None;
    r.cache_model_if_static(1, &[linear.clone()]);
    r.cache_model_if_static(2, &[fixture, linear]);
    for (flagged, index, kind) in [(true, 0, 5), (true, 1, 4), (false, 0, 2)] {
        stage(
            &mut r,
            flagged,
            [mat4_translate(IDENTITY_MAT4, [0., 0., 0.5]); 2],
        );
        let depth = texture(&r, 64, 64, gpu::TextureFormat::Depth32Float);
        let view = depth.create_view(&Default::default());
        let mut enc = r.device.create_command_encoder(&Default::default());
        let cmd = &r.model_draw_commands[index];
        let m = &r.model_gpu_cache[&cmd.cache_handle].as_ref().unwrap()[index];
        let geo = r.gpu_driven.mesh_draw(&m.geometry, m.index_count);
        let mut cutouts = Vec::new();
        let mask = r.cached_cutout(cmd, m, &mut cutouts);
        let entry = shadow_pass::ShadowDrawEntry::cached_skin(cmd, m, &geo, 0, mask, 1).unwrap();
        assert_eq!(entry.kind(), kind);
        assert_eq!(cutouts.len(), usize::from(flagged));
        {
            let mut pass = enc.begin_render(&gpu::RenderTargets {
                label: None,
                color: &[],
                timestamps: None,
                depth: Some(gpu::DepthTarget::new(
                    &view,
                    gpu::LoadOp::Clear(1.),
                    gpu::StoreOp::Store,
                )),
            });
            pass.set_pipeline(r.shadow_caster_pipeline(entry.kind(), entry.layout));
            pass.set_bind_group(0, &r.shadow_map.uniform_bind_group, &[0]);
            entry.bind_caster(&mut pass, r.joint_page_bind_groups(), &cutouts);
            pass.set_vertex_buffer(0, geo.vertex.slice(..));
            pass.set_index_buffer(geo.index.slice(..), geo.index.format());
            pass.draw_indexed(geo.index_range(), geo.base_vertex, 0..1);
        }
        let copy = r.record_quality_texture(
            &mut enc,
            &depth,
            "mask",
            quality_readback::ReadbackKind::Hdr,
            gpu::TextureAspect::DepthOnly,
            4,
        );
        r.queue.submit([enc.finish()]);
        let bytes = read(&r, &copy.buffer);
        let at = |y: usize| {
            bytemuck::pod_read_unaligned::<f32>(&bytes[4 * (64 * y + 32)..4 * (64 * y + 33)])
        };
        assert!(at(16) < 0.9);
        if flagged {
            assert_eq!(at(48), 1.);
        } else {
            assert!(at(48) < 0.9);
        }
    }
}

#[test]
fn cor_omitted_fine_level_keeps_material_pose_without_center_buffers() {
    let Some(mut r) = renderer(false) else { return };
    let bytes = crate::models::edit_skin_lod_glb(Some(true), |doc| {
        doc["skins"][0]["extras"] = serde_json::json!({"bloomCenterOfRotation":true});
        doc["nodes"][0]["extras"]["skin_lod"][0]["replaces"] = serde_json::json!([[0, 0], [0, 1]]);
        doc["meshes"].as_array_mut().unwrap().truncate(3);
    });
    let model = crate::models::load_gltf_staged(&bytes).unwrap().model;
    r.set_skin_lod_first(1);
    assert!(r.cache_model_data(7, &model));
    assert!(r.model_gpu_cache[&7]
        .as_ref()
        .unwrap()
        .iter()
        .all(|m| m.cor.is_none()));
    let mat = r.compile_material(SKIN_MATERIAL).unwrap();
    r.begin_frame();
    for _ in 0..2 {
        r.set_joint_matrices(&[IDENTITY_MAT4]);
    }
    for _ in 0..2 {
        for i in 0..model.meshes.len() {
            r.submit_material_draw(mat, 7, i, [0.; 3], 1., [1.; 4]);
        }
    }
    assert!(r.pending_skin_groups.is_empty());
    r.flush_joint_matrices();
    assert!(r.cor.as_ref().unwrap().pages.is_empty());
    let slots = &r.material_system.per_draw_scratch;
    assert_eq!(
        slots
            .iter()
            .map(|s| s.uniforms.skin_info[0])
            .collect::<Vec<_>>(),
        [0, 0, 1, 1]
    );
    cache(&mut r, &cylinder(8, 5), true);
    assert!(r.material_system.centers_enabled);
}

#[test]
fn cor_zero_scale_shares_one_scoped_pose() {
    let Some(mut r) = renderer(false) else { return };
    cache(&mut r, &cylinder(8, 5), true);
    let mat = r.compile_material(SKIN_MATERIAL).unwrap();
    let a = [IDENTITY_MAT4; 2];
    let b = [rotation(1, 80.); 2];
    let probe = |r: &mut Renderer| r.draw_model_cached_skinned(2, [0.; 3], 0., [1.; 4]);
    for first in [true, false] {
        r.begin_frame();
        r.set_joint_matrices(&a);
        r.set_joint_matrices(&b);
        assert!(r.begin_material_figure(2));
        if first {
            probe(&mut r);
        }
        r.submit_material_draw(mat, 2, 0, [0.; 3], 1., [1.; 4]);
        if !first {
            probe(&mut r);
        }
        r.end_material_figure(2);
        assert_eq!(r.pending_skin_groups.len(), 1);
        assert_eq!(r.frame_joint_data, a);
        assert!(r.model_draw_commands.is_empty());
        r.draw_model_cached_skinned(2, [0.; 3], 1., [1.; 4]);
        assert_eq!(&r.frame_joint_data[2..], &b);
        r.flush_joint_matrices();
    }
    r.begin_frame();
    r.set_joint_matrices(&a);
    r.set_joint_matrices(&b);
    probe(&mut r);
    r.draw_model_cached_skinned(2, [0.; 3], 1., [1.; 4]);
    assert_eq!(r.frame_joint_data, b);
}

fn rigid_morph(body: &MeshData) -> MeshData {
    let mut rigid = body.clone();
    let mut verts = rigid.vertices.to_vertices();
    for v in &mut verts {
        v.joints = [0.; 4];
        v.weights = [0.; 4];
    }
    let count = verts.len();
    rigid.vertices = verts.into();
    let mut builder = crate::morph_targets::MorphTargetsBuilder::new(count);
    builder.add_target(0, Some(&vec![[2., 0., 0.]; count]), None, None, |_, d| d);
    rigid.morph = Some(Arc::new(
        builder.build(Arc::new(vec!["width".into()])).unwrap(),
    ));
    rigid
}

#[test]
fn cor_rigid_morph_uses_its_own_figure_in_either_order() {
    let Some(mut r) = renderer(false) else { return };
    let body = cylinder(8, 5);
    let rigid = rigid_morph(&body);
    r.cache_model_if_static(7, &[rigid.clone(), body.clone()]);
    r.cache_model_if_static(8, &[body, rigid]);
    let mat = r.compile_material(SKIN_MATERIAL).unwrap();
    r.begin_frame();
    for key in 1..=4 {
        r.set_joint_matrices(&[IDENTITY_MAT4; 2]);
        r.stage_morph_weights(key, &[key as f32 * 0.25]);
    }
    for handle in [7, 7, 8, 8] {
        for i in 0..2 {
            r.submit_material_draw(mat, handle, i, [0.; 3], 1., [1.; 4]);
        }
    }
    r.flush_joint_matrices();
    for (figure, index) in [0, 0, 1, 1].into_iter().enumerate() {
        let cmd = &r.material_system.commands[figure * 2 + index];
        let offset = (figure * 2) as f32;
        assert!(r
            .morph
            .vertex_buffer(cmd.mesh_handle, offset, index)
            .is_some());
        let m = &r.model_gpu_cache[&cmd.mesh_handle].as_ref().unwrap()[index];
        let base = r.gpu_driven.mesh_draw(&m.geometry, m.index_count).vertex;
        let draw = cmd.skin.as_ref().unwrap();
        assert_eq!(draw.offset, offset);
        assert!(std::ptr::eq(
            cmd.material_vertex(base),
            draw.vertex.as_ref().unwrap()
        ));
        assert!(cmd.skin_module().is_none());
    }
}

#[test]
fn cor_rigid_morph_shadow_keeps_whole_figure_dynamic() {
    let Some(mut r) = renderer(false) else { return };
    for flagged in [true, false] {
        let mut body = cylinder(8, 5);
        if !flagged {
            body.vertices.cor = None;
        }
        let rigid = rigid_morph(&body);
        let id = handle(flagged);
        r.cache_model_if_static(id, &[body, rigid]);
        for nonce in 1..=2 {
            r.begin_frame();
            r.set_joint_matrices(&[IDENTITY_MAT4; 2]);
            r.stage_morph_weights(id, &[0.5 * nonce as f32]);
            r.draw_model_cached_skinned(id, [0.; 3], 1., [1.; 4]);
            r.flush_joint_matrices();
            let cmd = &r.model_draw_commands[1];
            let m = &r.model_gpu_cache[&id].as_ref().unwrap()[1];
            let geo = r
                .morph
                .morph_vertex(r.gpu_driven.mesh_draw(&m.geometry, m.index_count), cmd);
            let entry =
                shadow_pass::ShadowDrawEntry::cached_skin(cmd, m, &geo, 0, -1, nonce).unwrap();
            assert!(entry.dynamic);
            assert_eq!(entry.sig, nonce);
            assert_eq!(Some((entry.wmin, entry.wmax)), cmd.bounds_override);
            assert!(entry.wmax[0] > 2.);
            if !flagged {
                assert_eq!(entry.kind(), 2);
            }
        }
    }
}

#[test]
fn cor_body_follows_clothes_and_rays_keep_the_finest_geometry() {
    use crate::models::{ModelData, SkinLod, SkinLodPlacement::*};
    let Some(mut r) = renderer(false) else { return };
    let body = Arc::new(cylinder(32, 17));
    let mut coarse = cylinder(8, 5);
    coarse.vertices.cor = None;
    let model = ModelData {
        meshes: vec![body.clone(), Arc::new(cylinder(16, 9)), Arc::new(coarse)],
        mesh_transforms: vec![],
        mesh_sources: vec![],
        mesh_joints: vec![],
        mesh_cast_shadows: vec![],
        source_geometry_sha256: None,
        bbox_min: [-1.; 3],
        bbox_max: [1.; 3],
        skin_lod: SkinLod {
            thresholds: vec![64.],
            placements: vec![Always, Only(0), Only(1)],
        },
    };
    assert!(r.cache_model_data(handle(true), &model));
    r.hw_rt_enabled = true;
    r.ray_scene_allowed = true;
    r.ssgi_enabled = true;
    let count = body.vertices.len() as u32;
    let mut extracted = 0;
    for (time, distance, near) in [
        (0., 1., true),
        (1., 4., false),
        (1.25, 4., false),
        (2., 1., true),
        (2.25, 1., true),
    ] {
        r.begin_frame_at(time);
        r.begin_mode_3d(0., 0., distance, 0., 0., 0., 0., 1., 0., 90., 0.);
        r.current_vp_matrix = IDENTITY_MAT4;
        r.velocity_ref_vp = IDENTITY_MAT4;
        r.set_joint_matrices(&[IDENTITY_MAT4, rotation(1, 170.)]);
        r.draw_model_cached_skinned(handle(true), [0.; 3], 1., [1.; 4]);
        flush_capture(&mut r);
        let draws = &r.model_draw_commands;
        let switching = time == 1. || time == 2.;
        assert_eq!(draws.len(), if switching { 3 } else { 2 });
        assert!(!draws[0].fading && draws[0].cast_shadow);
        for cmd in draws {
            let expected = match cmd.mesh_idx {
                0 => near,
                1 => true,
                2 => false,
                _ => unreachable!(),
            };
            assert_eq!(cmd.cor, expected);
            let mesh = &r.model_gpu_cache[&cmd.cache_handle].as_ref().unwrap()[cmd.mesh_idx];
            let geo = r.gpu_driven.mesh_draw(&mesh.geometry, mesh.index_count);
            let caster =
                shadow_pass::ShadowDrawEntry::cached_skin(cmd, mesh, &geo, 0, -1, 0).unwrap();
            assert_eq!(caster.cor.is_some(), expected);
            for pipeline in [
                r.scene_pipeline.get(geo.layout),
                r.scene_depth_opaque_pipeline.get(geo.layout),
                &r.shadow_map.pipeline_skinned,
            ] {
                assert_eq!(
                    std::ptr::eq(pipeline.for_skin(cmd.cor), pipeline.get()),
                    !expected
                );
            }
        }
        let rays: Vec<_> = r
            .pt_dynamic_draws
            .iter()
            .map(|d| (d.mesh_idx, d.cor))
            .collect();
        assert_eq!(rays, [(0, near), (1, near)]);
        if near || switching {
            extracted += 2;
        }
        assert_eq!(r.cor.as_ref().unwrap().extracted, extracted);
        if !switching {
            assert_eq!(draws[1].mesh_idx, if near { 1 } else { 2 });
            let expected = reference(&body, 1, 170., near);
            compare(&points(&r, false, true, count)[0], &expected);
            compare(&points(&r, true, true, count)[0], &expected);
            compare(&ray_points(&r, true, count), &expected);
        }
    }
}

#[test]
fn cor_material_scope_uses_one_distance_for_early_and_inline_shaders() {
    let Some(mut r) = renderer(false) else { return };
    let early = r.compile_material(SKIN_MATERIAL).unwrap();
    cache(&mut r, &cylinder(8, 5), true);
    let inline = r.compile_material(SKIN_MATERIAL).unwrap();
    r.begin_frame_at(0.);
    r.begin_mode_3d(0., 0., 0., 0., 0., -1., 0., 1., 0., 90., 0.);
    for distance in [4., 0.5] {
        r.set_joint_matrices(&[IDENTITY_MAT4, rotation(1, 90.)]);
        assert!(r.begin_material_figure(handle(true)));
        for mat in [early, inline] {
            r.submit_material_draw(mat, handle(true), 0, [0., 0., -distance], 1., [1.; 4]);
        }
        r.draw_model_cached_skinned(handle(true), [0., 0., -distance], 1., [1.; 4]);
        r.end_material_figure(handle(true));
    }
    r.flush_joint_matrices();
    for (i, cmd) in r.material_system.commands.iter().enumerate() {
        let skin = cmd.skin.as_ref().unwrap();
        assert_eq!(skin.cor, i >= 2);
        assert_eq!(skin.posed.is_some(), i == 2);
        assert_eq!(skin.shader.is_some(), i == 3);
        assert_eq!(skin.cor, r.model_draw_commands[i / 2].cor);
    }
    assert_eq!(r.cor.as_ref().unwrap().extracted, 2);
}

#[test]
fn cor_change_invalidates_still_and_cut_ray_windows() {
    let Some(r) = renderer(false) else { return };
    let source = buffer(&r, 96, gpu::BufferUsages::STORAGE);
    let geometry = buffer(&r, 96, gpu::BufferUsages::STORAGE);
    for pooled in [false, true] {
        let mut still = pt_dyn_still::Still::default();
        for (cor, cut, expected) in [
            (true, false, false),
            (true, false, true),
            (false, false, false),
            (false, true, true),
            (true, true, false),
        ] {
            still.begin(1, ([0.; 3], [0.; 3]));
            let inputs = pt_dyn_still::Inputs {
                cor,
                pose: (0, 0),
                model: &IDENTITY_MAT4,
                source: &source,
                geometry: &geometry,
                v_base: 0,
                v_count: 1,
                written: (0, 0),
            };
            assert_eq!(
                still.decide(0, pooled, 0, false, false, cut, inputs),
                expected
            );
        }
    }
}
