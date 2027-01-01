//! Draw known linear colours and distances into the real post-FX inputs.
use super::*;
use crate::engine::EngineState;
use crate::renderer::{create_hdr_rt, DEPTH_FORMAT};
use half::f16;

#[path = "bokeh_tap_tests.rs"]
mod taps;

#[test]
fn webgpu_and_aperture_grid() {
    let shader = naga::front::wgsl::parse_str(SHADER).unwrap();
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&shader)
    .unwrap();
    for (class, limit) in [
        (DeviceClass::Desktop, 8.),
        (DeviceClass::MobileHigh, 8.),
        (DeviceClass::MobileMid, 5.),
    ] {
        for radius in [1., 14.4, 21.6, 28.8, 216.] {
            let step = grid_scale(class, radius) as f32;
            assert!(radius / step <= limit);
            assert!(step == 2. || radius / step > limit * 0.5);
        }
    }
    let mut offsets = std::collections::HashSet::from([(0, 0)]);
    for &[x, y, _, _] in kernel() {
        let (x, y) = (x as i32, y as i32);
        for pair in [(x, y), (-y, x), (-x, -y), (y, -x)] {
            assert!(offsets.insert(pair));
        }
    }
    for y in -8..=8 {
        for x in -8..=8 {
            assert_eq!(
                offsets.contains(&(x, y)),
                ((x * x + y * y) as f32) < 8.5 * 8.5
            );
        }
    }
    assert!(kernel().windows(2).all(|p| p[0][2] <= p[1][2]));
}

fn engine(w: u32, h: u32, timing: bool) -> Option<EngineState> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::all(),
        ..crate::gpu_env::descriptor()
    });
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("skip bokeh: no adapter");
        return None;
    };
    let mut features = gpu::Features::empty();
    if timing {
        eprintln!("GPU {}", adapter.get_info().name);
        features |= gpu::Features::TIMESTAMP_QUERY;
        if !adapter.features().contains(features) {
            eprintln!("skip bokeh: no GPU timestamps");
            return None;
        }
    }
    let Ok((device, queue)) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_features: features,
        required_limits: adapter.limits(),
        ..Default::default()
    })) else {
        eprintln!("skip bokeh: no device");
        return None;
    };
    let mut r = Renderer::new_headless(device, queue, w, h);
    r.set_taa_enabled(false);
    r.set_render_scale(1.0);
    r.set_auto_exposure(false);
    r.set_ssao_enabled(false);
    r.set_ssr_enabled(false);
    r.set_ssgi_enabled(false);
    r.set_cas_strength(0.);
    r.set_dof_focus_distance(10.);
    r.set_dof_aperture(0.1);
    r.set_dof_enabled(true);
    r.bokeh.class = DeviceClass::Desktop;
    r.set_dof_bokeh(true);
    Some(EngineState::new(r))
}

fn encoder(r: &Renderer) -> gpu::CommandEncoder {
    r.device
        .create_command_encoder(&gpu::CommandEncoderDescriptor {
            label: Some("bokeh test"),
        })
}

type Pixel = [f32; 4];

fn read(r: &Renderer, tex: &gpu::Texture) -> Vec<Pixel> {
    let (width, height) = (tex.width(), tex.height());
    let stride = (width * 8).next_multiple_of(256);
    let staging = r.device.create_buffer(&gpu::BufferDescriptor {
        label: Some("bokeh readback"),
        size: u64::from(stride * height),
        usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut commands = encoder(r);
    commands.copy_texture_to_buffer(
        gpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: gpu::Origin3d::ZERO,
            aspect: gpu::TextureAspect::All,
        },
        gpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: Some(height),
            },
        },
        gpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    r.queue.submit([commands.finish()]);
    let slice = staging.slice(..);
    slice.map_async(gpu::MapMode::Read, |result| result.unwrap());
    let _ = r.device.poll(gpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    let bytes = slice.get_mapped_range();
    let data = bytes
        .chunks_exact(stride as usize)
        .flat_map(|row| {
            row[..width as usize * 8].chunks_exact(8).map(|p| {
                std::array::from_fn(|i| f16::from_le_bytes([p[i * 2], p[i * 2 + 1]]).to_f32())
            })
        })
        .collect();
    drop(bytes);
    staging.unmap();
    data
}

const SCENE: &str = "
@group(0) @binding(0) var frame: texture_2d<f32>;
@vertex fn vs_main(@builtin(vertex_index) i:u32) -> @builtin(position) vec4f {
    return vec4f(f32((i & 1u)*4u)-1.0, f32((i>>1u)*4u)-1.0, 0, 1);
}
struct Out { @location(0) hdr:vec4f, @location(1) composed:vec4f, @builtin(frag_depth) depth:f32 }
@fragment fn fs(@builtin(position) pos:vec4f) -> Out {
    let p = textureLoad(frame, vec2i(pos.xy), 0);
    // The card fixture stores hard alpha. Other fixtures store distance directly.
    var z = p.a;
    var rgb = p.rgb;
    if p.a <= 1.0 {
        z = 25.0;
        if p.a >= 0.5 {
            z = 10.0;
            rgb = vec3f(0.2,0.6,0.1);
        }
    }
    let composed = vec4f(rgb, fract(pos.x / 16.0));
    let depth = select(PROJ_B / z - PROJ_A, PROJ_B - z * PROJ_A, ORTHO);
    return Out(vec4f(rgb, 1), composed, depth);
}";

fn pipeline(
    r: &Renderer,
    code: &str,
    layout: &gpu::BindGroupLayout,
    scene: bool,
) -> gpu::RenderPipeline {
    let shader = r.device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("test"),
        source: gpu::ShaderSource::Wgsl(code.into()),
    });
    let pl = r
        .device
        .create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(layout)],
            immediate_size: 0,
        });
    let colors: Vec<_> = (0..if scene { 2 } else { 1 })
        .map(|_| {
            Some(gpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: None,
                write_mask: gpu::ColorWrites::ALL,
            })
        })
        .collect();
    r.device
        .create_render_pipeline(&gpu::RenderPipelineDescriptor {
            label: Some("test"),
            layout: Some(&pl),
            vertex: gpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(gpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                targets: &colors,
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: scene.then_some(gpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(gpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        })
}

struct Scene {
    texture: gpu::Texture,
    group: gpu::BindGroup,
    pipeline: gpu::RenderPipeline,
}

fn camera(r: &mut Renderer) {
    r.begin_mode_3d(0., 0., 0., 0., 0., -1., 0., 1., 0., 60., 0.);
}

impl Scene {
    fn new(r: &mut Renderer) -> Self {
        camera(r);
        Self::with_camera(r)
    }

    fn with_camera(r: &mut Renderer) -> Self {
        r.ensure_postfx_targets();
        // The ordinary DoF output never needs COPY_SRC.
        let (w, h) = r.pipeline_size();
        (r.dof_rt_texture, r.dof_rt_view) = create_hdr_rt(&r.device, w, h);
        let (width, height) = r.render_extent();
        let texture = r.device.create_texture(&gpu::TextureDescriptor {
            label: Some("procedural color and z"),
            size: gpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let layout = r
            .device
            .create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &[gpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: gpu::ShaderStages::FRAGMENT,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: true },
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                }],
            });
        let group = r.device.create_bind_group(&gpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[gpu::BindGroupEntry {
                binding: 0,
                resource: gpu::BindingResource::TextureView(
                    &texture.create_view(&Default::default()),
                ),
            }],
        });
        let proj = r.current_proj_matrix;
        let code = SCENE
            .replace("ORTHO", if proj[3][3] > 0.5 { "true" } else { "false" })
            .replace("PROJ_A", &format!("({:?})", proj[2][2]))
            .replace("PROJ_B", &format!("({:?})", proj[3][2]));
        Self {
            texture,
            group,
            pipeline: pipeline(r, &code, &layout, true),
        }
    }

    fn upload(&self, r: &Renderer, pixel: impl Fn(u32, u32) -> Pixel) {
        let (width, height) = r.render_extent();
        let mut data = Vec::with_capacity((width * height) as usize);
        for y in 0..height {
            for x in 0..width {
                data.push(pixel(x, y).map(|v| f16::from_f32(v).to_bits()));
            }
        }
        r.queue.write_texture(
            gpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: gpu::Origin3d::ZERO,
                aspect: gpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&data),
            gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 8),
                rows_per_image: Some(height),
            },
            gpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let mut commands = encoder(r);
        let color = |view| {
            Some(gpu::ColorTarget::new(
                view,
                gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                gpu::StoreOp::Store,
            ))
        };
        let mut pass = commands.begin_render(&gpu::RenderTargets {
            label: Some("test geometry"),
            color: &[color(&r.hdr_rt_view), color(&r.composed_rt_view)],
            depth: Some(gpu::DepthTarget::new(
                &r.depth_view,
                gpu::LoadOp::Clear(1.),
                gpu::StoreOp::Store,
            )),
            timestamps: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.draw(0..3, 0..1);
        drop(pass);
        r.queue.submit([commands.finish()]);
    }
}

fn resolve(r: &mut Renderer, bokeh: bool, cap: f32) -> Vec<Pixel> {
    r.set_dof_bokeh(bokeh);
    r.set_dof_range(0.01, 0.01, cap);
    let mut commands = encoder(r);
    r.record_postfx_tail(&mut commands, &mut Profiler::new());
    r.queue.submit([commands.finish()]);
    let image = read(r, &r.dof_rt_texture);
    // Comparisons by min and max pass over a NaN.
    assert!(image.iter().flatten().all(|v| v.is_finite()));
    image
}

#[test]
fn hdr_discs_at_1080p() {
    // At 1080p the 2% and 4% caps select different grid scales than at 720p.
    let Some(mut eng) = engine(1920, 1080, false) else {
        return;
    };
    let r = &mut eng.renderer;
    let scene = Scene::new(r);
    check_discs::<1920, 1080>(r, &scene);
}

fn check_discs<const W: usize, const H: usize>(r: &mut Renderer, scene: &Scene) {
    let (cx, cy) = (W / 2, H / 2);
    // A light against a more distant background can have exactly the same capped
    // radius. Rejecting it by raw depth produces a hot spot only in this case.
    for (light, background) in [(25., 25.), (25., 60.), (4., 4.)] {
        scene.upload(r, |x, y| {
            let point =
                (cx..cx + 2).contains(&(x as usize)) && (cy..cy + 2).contains(&(y as usize));
            [
                if point { 256. } else { 0. },
                0.,
                0.,
                if point { light } else { background },
            ]
        });
        for cap in [0.02, 0.04] {
            let image = resolve(r, true, cap);
            let radius = cap * H as f32;
            let mut bins = vec![(0., 0); (radius * 1.6) as usize];
            let mut energy = 0.;
            let mut peak = f32::MIN;
            for (i, p) in image.iter().enumerate() {
                let (x, y) = (i % W, i / W);
                assert_eq!(
                    p[3],
                    ((x % 16) as f32 + 0.5) / 16.,
                    "composed alpha at {x},{y}"
                );
                let d = (x as f32 - cx as f32 - 0.5).hypot(y as f32 - cy as f32 - 0.5);
                energy += p[0];
                peak = peak.max(p[0]);
                if let Some((sum, n)) = bins.get_mut(d as usize) {
                    *sum += p[0];
                    *n += 1;
                }
            }
            let profile: Vec<f32> = bins.iter().map(|(s, n)| s / *n as f32).collect();
            let inner = &profile[..(radius * 0.8).ceil() as usize];
            let mean = inner.iter().sum::<f32>() / inner.len() as f32;
            eprintln!("disc {H}p {cap} z={light}/{background}: energy {energy}, peak {peak}, profile {profile:.3?}");
            assert!((870.0..1180.).contains(&energy));
            let low = inner.iter().copied().reduce(f32::min).unwrap();
            let high = inner.iter().copied().reduce(f32::max).unwrap();
            eprintln!(
                "spread {:.3}%, centre error {:.3}%",
                100. * (high - low) / mean,
                100. * (inner[0] - mean).abs() / mean
            );
            assert!(
                high - low < 0.15 * mean,
                "disc spread {low}..{high} vs {mean}"
            );
            assert!((inner[0] - mean).abs() < 0.15 * mean);
            // Flat runs count as a single peak if bracketed by strictly lower bins.
            let mut distinct = profile[..radius.ceil() as usize].to_vec();
            distinct.dedup();
            let rings = distinct
                .windows(3)
                .filter(|v| v[1] > v[0] && v[1] > v[2])
                .count();
            assert_eq!(rings, 0, "radial profile {profile:?}");
            assert!(peak < 1.6 * mean);
            assert_eq!(peaks(&profile, mean * 0.14), 1);
        }
    }
}

#[test]
fn mid_blur_bar_occludes_brighter_far_background() {
    let Some(mut eng) = engine(256, 720, false) else {
        return;
    };
    let r = &mut eng.renderer;
    let scene = Scene::new(r);
    // At 11.125 m the radius is 7.22 px. Even the centre of this
    // 32 px bar is within reach of the background's 28.8 px disc.
    let bar = [0.25, 0.5, 1., 11.125];
    scene.upload(r, |x, _| {
        if (112..144).contains(&x) {
            bar
        } else {
            [16., 8., 4., 60.]
        }
    });
    let image = resolve(r, true, 0.04);
    // The first and last pixel centres tested are 7.5 px inside the bar.
    for row in image.chunks_exact(256) {
        for pixel in &row[119..137] {
            for c in 0..3 {
                assert!((pixel[c] - bar[c]).abs() <= 0.03 * bar[c], "bar {pixel:?}");
            }
        }
    }
}

#[test]
fn disc_line_coverage_halo_and_slope() {
    const W: usize = 768;
    const H: usize = 720;
    let Some(mut eng) = engine(W as u32, H as u32, false) else {
        return;
    };
    let r = &mut eng.renderer;
    let scene = Scene::new(r);
    let (cx, cy) = (W / 2, H / 2);
    check_discs::<W, H>(r, &scene);
    scene.upload(r, |x, _| {
        [if x == cx as u32 { 20. } else { 0. }, 0., 0., 25.]
    });
    let line = resolve(r, true, 0.04);
    let band: Vec<_> = line[cy * W..(cy + 1) * W].iter().map(|p| p[0]).collect();
    assert_eq!(peaks(&band, 0.08), 1, "line {:?}", &band[cx - 40..cx + 40]);
    scene.upload(r, |x, _| {
        if x < cx as u32 {
            [1., 0., 0., 4.]
        } else {
            [0., 1., 0., 10.]
        }
    });
    let near = resolve(r, true, 0.04);
    let coverage: Vec<_> = (0..40).map(|x| near[cy * W + cx + x][0]).collect();
    eprintln!("near {coverage:.3?}");
    assert!((near[cy * W + cx - 1][0] - coverage[0]).abs() < 0.18);
    assert!(
        coverage[0] > 0.3
            && coverage[0] < 0.8
            && coverage[14] > 0.06
            && coverage[14] < 0.35
            && coverage[32] < 0.04
    );
    assert!(coverage.windows(2).all(|p| p[1] <= p[0] + 0.02));
    scene.upload(r, |x, _| {
        if x < cx as u32 {
            [1., 0., 0., 10.]
        } else {
            [0., 0., 1., 25.]
        }
    });
    let halo = resolve(r, true, 0.04);

    assert!(halo[cy * W + cx..(cy + 1) * W]
        .iter()
        .all(|p| p[0] < 0.01 && p[2] > 0.9));
    scene.upload(r, |_, y| {
        let v = y as f32 / H as f32;
        [v, v, v, 11. + 25. * v]
    });
    let slope = resolve(r, true, 0.04);
    for y in 32..H - 32 {
        let i = y * W + cx;
        assert!(slope[i][0] + 0.002 >= slope[i - W][0], "band at {y}");
    }
}

// Count peaks separated by a dip of at least the given prominence.
fn peaks(values: &[f32], prominence: f32) -> usize {
    let (mut high, mut low, mut rising, mut count) = (0f32, 0f32, false, 0);
    for v in values.iter().copied().chain([0.]) {
        low = low.min(v);
        high = high.max(v);
        if !rising && v - low > prominence {
            rising = true;
            high = v;
        }
        if rising && high - v > prominence {
            rising = false;
            low = v;
            count += 1;
        }
    }
    count
}

fn frame(eng: &mut EngineState, shot: bool) -> Option<Vec<u8>> {
    draw_frame(eng, shot, false)
}

fn draw_frame(eng: &mut EngineState, shot: bool, typical: bool) -> Option<Vec<u8>> {
    eng.begin_frame();
    let r = &mut eng.renderer;
    r.set_clear_color(35., 45., 70., 255.);
    camera(r);
    r.set_directional_light(0.3, -1., -0.8, 255., 250., 240., 2.);
    r.draw_cube(0., 0., -27., 60., 36., 1., 60., 90., 220., 255.);
    if typical {
        // At z=10 and 60 degrees vertical FoV, cover the right two thirds at 16:9.
        let sixth = 10. * (30f64.to_radians()).tan() * (16. / 9.) / 3.;
        r.draw_cube(sixth, 0., -10.5, 4. * sixth, 12., 1., 220., 120., 60., 255.);
    } else {
        r.draw_cube(-2., 0., -10.5, 4., 5., 1., 220., 120., 60., 255.);
        r.draw_cube(0.6, 0., -4., 0.35, 4., 0.2, 60., 200., 90., 255.);
    }
    r.screenshot_requested = shot;
    eng.end_frame();
    eng.renderer.screenshot_data.take().map(|(_, _, p)| p)
}

#[test]
fn switches_resize_lens_and_fallback() {
    let Some(mut eng) = engine(192, 128, false) else {
        return;
    };
    eng.renderer.set_dof_bokeh(false);
    eng.renderer.set_dof_range(0., 0., 0.04);
    frame(&mut eng, true);
    let old = frame(&mut eng, true).unwrap();
    eng.renderer.set_dof_enabled(false);
    let off = frame(&mut eng, true).unwrap();
    assert_ne!(old, off);
    eng.renderer.set_dof_bokeh(true);
    assert_eq!(frame(&mut eng, true).unwrap(), off);
    assert_eq!(eng.renderer.bokeh.targets.size(), (1, 1));
    eng.renderer.set_dof_enabled(true);
    eng.renderer.bokeh.class = DeviceClass::MobileMid;
    eng.renderer.set_dof_lens(85., 1.4, 24.);
    assert!(
        (eng.renderer.bokeh.scale(10., 0.1) - 0.085f32.powi(2) / (1.4 * 9.915 * 0.024)).abs()
            < 1e-6
    );
    let mid = frame(&mut eng, true).unwrap();
    assert_ne!(mid, old);
    assert_eq!(eng.renderer.bokeh.targets.size(), (96, 64));
    eng.renderer.resize(193, 129, 193, 129);
    frame(&mut eng, true);
    assert_eq!(eng.renderer.bokeh.targets.size(), (97, 65));
    eng.renderer.resize(192, 128, 192, 128);
    eng.renderer.bokeh.class = DeviceClass::MobileLow;
    eng.renderer.set_dof_bokeh(true);
    assert_eq!(frame(&mut eng, true).unwrap(), old);
    eng.renderer.bokeh.class = DeviceClass::Desktop;
    eng.renderer.set_dof_bokeh(false);
    assert_eq!(frame(&mut eng, true).unwrap(), old);
    eng.renderer.set_dof_lens(85., 0., 24.);
    assert_eq!(eng.renderer.bokeh.scale(10., 0.1), 0.1);
    let t = &eng.renderer.bokeh.targets;
    for target in t.levels.iter().chain([&t.near, &t.far]) {
        assert_eq!((target.texture.width(), target.texture.height()), (1, 1));
    }
}

#[test]
#[ignore = "writes the six HDR comparison images"]
fn comparison_pngs() {
    let (w, h) = (1280, 720);
    let Some(mut eng) = engine(w, h, false) else {
        return;
    };
    let r = &mut eng.renderer;
    let scene = Scene::new(r);
    scene.upload(r, |x, y| {
        let (x, y) = (x as f32, y as f32);
        let mut p = [0.009, 0.016, 0.032, 60.];
        for (i, (cx, cy, z, rgb)) in [
            (185., 180., 45., [1., 0.42, 0.12]),
            (350., 440., 16., [0.18, 0.55, 1.]),
            (605., 260., 24., [0.24, 0.9, 0.6]),
            (740., 550., 13., [1., 0.2, 0.12]),
            (890., 160., 38., [1., 0.65, 0.2]),
            (1070., 420., 20., [0.2, 0.45, 1.]),
            (1160., 600., 50., [1., 0.38, 0.1]),
            (235., 570., 30., [1., 0.7, 0.38]),
        ]
        .into_iter()
        .enumerate()
        {
            if (x - cx).hypot(y - cy) < 3. + (i % 2) as f32 * 2. {
                p = [rgb[0] * 80., rgb[1] * 80., rgb[2] * 80., z];
            }
        }
        let edge = 850. + (y * 0.03).sin() * 26. + (y * 0.4).sin() * 8.;
        if x > edge && x < edge + 65. && y > 245. {
            p = [0.06, 0.35, 0.26, 10.];
        }
        if (x - 400. - y * 0.15).abs() < 44. {
            p = [0.6, 0.14, 0.05, 4.];
        }
        p
    });
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/dof-bokeh");
    std::fs::create_dir_all(&dir).unwrap();
    for (cap, label) in [(0.006, "0.6"), (0.02, "2"), (0.04, "4")] {
        for (bokeh, name) in [(false, "old"), (true, "bokeh")] {
            let pixels = resolve(r, bokeh, cap);
            let rgb: Vec<u8> = pixels
                .iter()
                .flat_map(|p| {
                    p[..3]
                        .iter()
                        .map(|&v| ((v / (1. + v)).powf(1. / 2.2) * 255.).round() as u8)
                })
                .collect();
            image::save_buffer(
                dir.join(format!("{name}-{label}pct.png")),
                &rgb,
                w,
                h,
                image::ColorType::Rgb8,
            )
            .unwrap();
        }
    }
}

#[test]
#[ignore = "64 measured frames per mode, resolution and device class"]
fn timing() {
    fn stats(mut times: Vec<f64>) -> String {
        times.sort_by(f64::total_cmp);
        let q = |i: usize| (times[i - 1] + times[i]) / 2000.;
        format!("{:.3} [{:.3}, {:.3}]", q(32), q(16), q(48))
    }
    const PASSES: [&str; 5] = [
        "dof_prefilter",
        "dof_tiles",
        "dof_gather",
        "dof_post",
        "dof_composite",
    ];
    for (w, h) in [(1920, 1080), (2560, 1440), (3840, 2160)] {
        let Some(mut eng) = engine(w, h, true) else {
            return;
        };
        eng.renderer.set_taa_enabled(true);
        // The last is the largest radius on the half grid, where the limit on the reads counts most.
        for (class, typical, cap) in [
            (DeviceClass::Desktop, false, 0.02),
            (DeviceClass::Desktop, true, 0.02),
            (DeviceClass::MobileMid, false, 0.02),
            (DeviceClass::Desktop, false, 15.9 / h as f32),
        ] {
            if typical && h != 1080 {
                continue;
            }
            eng.renderer.set_dof_range(0.1, 0.1, cap);
            eng.renderer.bokeh.class = class;
            let mut samples: [[Vec<f64>; 7]; 4] = Default::default();
            for i in 0..68 {
                for (mode, times) in samples.iter_mut().enumerate() {
                    eng.renderer.set_dof_enabled(mode != 2);
                    eng.renderer.set_dof_bokeh(mode == 1 || mode == 3);
                    eng.renderer.bokeh.every_texel = mode == 3;
                    // Reset rolling averages so a snapshot is exactly one frame.
                    eng.profiler.set_enabled(false);
                    eng.profiler.set_enabled(true);
                    draw_frame(&mut eng, false, typical);
                    if i < 4 {
                        continue;
                    }
                    let rows = eng.profiler.snapshot();
                    let time = |name: &str| {
                        rows.iter()
                            .filter(|row| row.0 == name)
                            .filter_map(|row| row.2)
                            .sum::<f64>()
                            .max(0.)
                    };
                    let passes = PASSES.map(time);
                    let dof = time("dof_pass") + passes.iter().sum::<f64>();
                    let frame = eng.profiler.frame_history()[0].1;
                    assert!(
                        frame > 0. && (mode == 2 || dof > 0.),
                        "missing GPU times: {rows:?}"
                    );
                    for (samples, value) in
                        times.iter_mut().zip(passes.into_iter().chain([dof, frame]))
                    {
                        samples.push(value);
                    }
                }
            }
            eprintln!("{class:?} {w}x{h} typical={typical} cap={cap} ms: {PASSES:?}, DoF, frame");
            for (times, mode) in
                samples
                    .into_iter()
                    .zip(["old", "bokeh", "off", "bokeh, every texel"])
            {
                eprintln!("{mode} {}", times.map(stats).join(" | "));
            }
        }
    }
}

// Read the same circle functions and bindings as each production shader.
fn probe(r: &Renderer, shader: &gpu::RenderPipeline, bokeh: bool) -> Vec<Pixel> {
    let source = if r.taa_enabled && (r.render_scale >= 0.999 || r.taa_upscales()) {
        [PostFxSource::Taa0, PostFxSource::Taa1][r.taa_current_idx]
    } else if r.render_scale < 0.999 {
        PostFxSource::Upscale
    } else {
        // Both paths read the composed scene when nothing reconstructs it.
        PostFxSource::Composed
    };
    let bind = if bokeh {
        &r.bokeh.bindings[source as usize].get().unwrap().composite
    } else {
        r.dof_bind_group_cache[source as usize].as_ref().unwrap()
    };
    let mut enc = encoder(r);
    let mut pass = enc.begin_render(&gpu::RenderTargets {
        label: Some("CoC transition"),
        color: &[Some(gpu::ColorTarget::new(
            &r.dof_rt_view,
            gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
            gpu::StoreOp::Store,
        ))],
        depth: None,
        timestamps: None,
    });
    pass.set_pipeline(shader);
    pass.set_bind_group(0, bind, &[]);
    pass.draw(0..3, 0..1);
    drop(pass);
    r.queue.submit([enc.finish()]);
    read(r, &r.dof_rt_texture)
}

fn variance(v: &[f32]) -> f32 {
    let mean = v.iter().sum::<f32>() / v.len() as f32;
    v.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / v.len() as f32
}

fn bokeh_probe(r: &Renderer) -> gpu::RenderPipeline {
    let passes = r.bokeh.passes.get_or_init(|| Passes::new(&r.device));
    let probe = "
        @fragment fn fs(v:Vertex)->@location(0) vec4f {
            return vec4f(coc(distance_at(v.pos.xy)) / u.circle.w);
        }";
    pipeline(
        r,
        &[SHADER, probe].concat(),
        &passes.composite.layout,
        false,
    )
}

#[test]
fn orthographic_coc_matches_scene_depth_and_taa_key() {
    let Some(mut eng) = engine(160, 64, false) else {
        return;
    };
    let r = &mut eng.renderer;
    let shader = bokeh_probe(r);
    // Use exactly representable NDC depths even in the half-float history.
    r.set_camera_clip_planes(1., 65.);
    let depths = [5., 8., 10., 12., 25.];
    let [raw, key] = [false, true].map(|taa| {
        r.set_taa_enabled(taa);
        r.begin_mode_3d(0., 0., 0., 0., 0., -1., 0., 1., 0., 20., 1.);
        assert_eq!(
            r.current_proj_matrix[3][3], 1.,
            "expected orthographic projection"
        );
        let scene = Scene::with_camera(r);
        scene.upload(r, |x, _| [1., 1., 1., depths[x as usize / 32]]);
        resolve(r, true, 0.04);
        let image = probe(r, &shader, true);
        std::array::from_fn::<_, 5, _>(|i| image[32 * 160 + i * 32 + 16][0])
    });
    for ((z, raw), key) in depths.into_iter().zip(raw).zip(key) {
        let off = (z - 10.).signum() * ((z - 10.).abs() - 0.01).max(0.);
        let expected = (0.1 * off / z).clamp(-0.04, 0.04);
        assert!(
            (raw - expected).abs() < 0.00004,
            "z={z} raw={raw} expected={expected}"
        );
        assert_eq!(key, raw, "z={z}");
    }
}

#[test]
fn mask_jitter_sweep() {
    let Some(mut eng) = engine(256, 256, false) else {
        return;
    };
    let r = &mut eng.renderer;
    let new = bokeh_probe(r);
    let old_probe = "
        @fragment fn fs(v:VsOut)->@location(0) vec4f {
            return vec4f(circle(view_distance(v.uv)));
        }";
    let old = pipeline(
        r,
        &[crate::renderer::DOF_SHADER_WGSL, old_probe].concat(),
        &r.dof_layout,
        false,
    );

    for (taa, scale, tsr) in [
        (true, 1., true),
        (false, 1., false),
        (true, 0.75, true),
        (true, 0.75, false),
    ] {
        r.set_taa_enabled(taa);
        r.set_temporal_upscale(tsr);
        r.set_render_scale(scale);
        let scene = Scene::new(r);
        let mut variances = Vec::new();
        for (bokeh, shader) in [(false, &old), (true, &new)] {
            r.taa_history_valid = false;
            r.taa_current_idx = 0;
            let mut colors: [Vec<f32>; 3] = Default::default();
            let mut edges = Vec::new();
            for phase in 0..16 {
                r.taa_frame_index = phase;
                camera(r);
                let width = r.render_extent().0 as f32;
                // With TAA disabled production jitter is zero. Inject the same phases
                // to exercise the fallback against a deliberately shifted depth buffer.
                if !taa {
                    let i = phase + 1;
                    r.current_jitter_ndc = [
                        (crate::renderer::halton(i, 2) - 0.5) * 2. / width,
                        (crate::renderer::halton(i, 3) - 0.5) * 2. / width,
                    ];
                }
                let dx = -0.5 * r.current_jitter_ndc[0] * width;
                let dy = 0.5 * r.current_jitter_ndc[1] * width;
                let edge = width * 0.5 + 0.5;
                // The card ends at the centre of a pixel along each axis.
                // A bright strip behind it makes any far blur leak easy to measure.
                scene.upload(r, |x, y| {
                    let u = x as f32 + 0.5 - dx - edge;
                    let v = y as f32 + 0.5 - dy - edge;
                    let alpha = if x < 12 {
                        // Alternating depth distinguishes this frame's key from history.
                        (phase % 2) as f32
                    } else {
                        (u <= 0. && v <= 0.) as u8 as f32
                    };
                    [
                        if (3.0..5.0).contains(&u) { 10. } else { 0.2 },
                        0.1,
                        0.4,
                        alpha,
                    ]
                });
                let color = resolve(r, bokeh, 0.04);
                let coc = probe(r, shader, bokeh);
                let at = 96 * 256 + 128;
                for (channel, data) in colors.iter_mut().enumerate() {
                    data.push(color[at][channel]);
                }
                if bokeh && taa && tsr {
                    assert_eq!(
                        coc[4][0] > 0.035,
                        phase % 2 == 0,
                        "stale TAA key at phase {phase}"
                    );
                }
                edges.push(coc[at][0]);
                if bokeh && !taa {
                    let row = 128 * 256 + 96;
                    assert!(
                        coc[row][0] < 0.001 && coc[row + 256][0] > 0.035,
                        "phase {phase}, y shift {dy}"
                    );
                    assert!(
                        coc[at][0] < 0.001 && coc[at + 1][0] > 0.035,
                        "phase {phase}, shift {dx}, transition {:?}",
                        &coc[at - 1..=at + 2]
                    );
                }
                if taa {
                    r.prev_vp_matrix = r.current_vp_matrix;
                    r.prev_proj_matrix_unjittered = r.current_proj_matrix_unjittered;
                    r.prev_view_matrix = r.current_view_matrix;
                    r.taa_current_idx = 1 - r.taa_current_idx;
                }
            }
            let rgb_variance: f32 = colors.iter().map(|channel| variance(channel)).sum();
            eprintln!(
                "taa={taa} scale={scale} tsr={tsr} bokeh={bokeh} CoC variance {} color variance {}",
                variance(&edges),
                rgb_variance
            );
            variances.push((variance(&edges), rgb_variance));
        }
        assert!(
            variances[1].0 < variances[0].0 * 0.5 && variances[1].1 < variances[0].1 * 0.5,
            "{variances:?}"
        );
    }
}
