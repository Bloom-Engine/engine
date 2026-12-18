//! Draw one point per input vertex into float targets. Only the clip coordinate
//! changes for capture. The actual scene and shadow vertex entries do the posing.
use super::*;
use gpu::util::DeviceExt;

pub(super) fn renderer(timing: bool) -> Option<Renderer> {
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
    } else {
        gpu::Features::empty()
    };
    if timing {
        eprintln!("CoR timing on {:?}", adapter.get_info());
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        required_features: features,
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
    assert_eq!(r.model_draw_commands[0].cor, cor);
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
        .cor_group(offset)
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
    let (layout, pipeline) = pt_dynamic_skin::skin_pipeline(&r.device, cor);
    let cmd = &r.model_draw_commands[0];
    let index = r
        .pt_dynamic_draws
        .first()
        .map_or(cmd.mesh_idx, |d| d.mesh_idx);
    let m = &r.model_gpu_cache[&handle(cor)].as_ref().unwrap()[index];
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
        m.cor.as_deref(),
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
    assert_eq!(count % 16, 0);
    let pipeline = pipeline(
        r,
        shadow,
        cor,
        point_source(shadow, cor, count),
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
    assert!(mesh(&r, false).cor.is_none() && r.cor.pages.is_empty() && r.cor.ray.is_none());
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
    assert!(r.cor.pages.is_empty());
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
    let draw = &r.material_system.cor_draws[&0];
    assert!(draw.group.is_some() && draw.bounds.is_some());
    assert_eq!(draw.offset, 7.);
    r.evict_model_cache(2);
    assert!(r.material_system.cor_draws.is_empty());
    assert!(r.cor.pages.is_empty() && r.cor.models.is_empty());
}

#[test]
fn cor_lod_and_proxy_use_their_own_centers() {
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
            assert_eq!(r.lamp_proxy_draws.len(), usize::from(use_proxy));
            if use_proxy {
                assert_eq!(r.lamp_proxy_draws[0].mesh_idx, index);
                let _ = Renderer::lamp_proxies(
                    &r.morph,
                    &r.lamp_proxy_draws,
                    &r.model_gpu_cache,
                    &r.gpu_driven,
                );
            }
            let expected = reference(&model.meshes[index], 1, 170., true);
            let ray = ray_vertices(&r, true, expected.len() as u32);
            compare(
                &ray.iter().map(|v| v.position).collect::<Vec<_>>(),
                &expected,
            );
            let middle = ray[ray.len() / 2 - if use_proxy { 8 } else { 24 }];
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
        r.submit_material_draw(mat, 7, usize::MAX, [0.; 3], 1., [1.; 4]);
    }
    assert_eq!(&r.frame_joint_data_prev[1024..], &[a, b].concat());
    assert_eq!(&r.frame_joint_data[1024..], &[a, b].concat());
    assert_eq!(r.cor.figures.len(), 2);
    r.flush_joint_matrices();
    for index in 0..3 {
        assert!(r.morph.vertex_buffer(7, 1024., index).is_some());
        assert!(r.morph.vertex_buffer(7, 1026., index).is_none());
    }
    let system = &r.material_system;
    for i in 0..6 {
        let draw = &system.cor_draws[&i];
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
    assert!(r.material_system.cor_draws.is_empty());
    std::fs::remove_file(path).unwrap();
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
    r.submit_material_draw(helper, handle(false), 0, [0.; 3], 1., [1.; 4]);
    assert_eq!(r.cor.models.capacity(), 0);
    assert_eq!(r.cor.pages.capacity(), 0);
    assert_eq!(r.cor.figures.capacity(), 0);
    assert_eq!(r.material_system.cor_draws.capacity(), 0);
    assert!(r.material_system.pipelines[helper as usize - 1]
        .as_ref()
        .unwrap()
        .skin_module
        .is_none());
    cache(&mut r, &fixture, true);
    r.submit_material_draw(plain, handle(true), 0, [0.; 3], 1., [1.; 4]);
    assert_eq!(r.material_system.cor_draws.capacity(), 0);
    let mat = r.material_system.pipelines[plain as usize - 1]
        .as_ref()
        .unwrap();
    assert!(mat.skin_module.is_none());
    assert!(!mat.pipeline.has_skin_recipe());
}

#[test]
fn cor_vertex_recipes_compile() {
    use cor_pipeline::Vertex as V;
    let Some(r) = renderer(false) else { return };
    for recipe in [V::Scene, V::Fabric, V::Skin, V::Light, V::Hair, V::Shadow] {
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
