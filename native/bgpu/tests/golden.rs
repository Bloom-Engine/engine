//! bgpu's golden pictures (docs/rfc/0004-bgpu.md, step 5): what a WebGPU program draws, through
//! bgpu's public API only, judged against `tests/golden/<picture>.png` by bgpu's own copy of the
//! tolerance rule (`common::judge`). A picture on the platform's expected-failure list
//! (`tests/golden_*_expected.txt`) may fail; one that passes there says so, to be taken off.
//!
//! `BGPU_UPDATE_GOLDEN=1 cargo test --test golden` writes the goldens; commit only the pictures a
//! change moved on purpose, after looking at them.

mod common;

use bgpu::gpu;
use bgpu::gpu::util::{BufferInitDescriptor, DeviceExt};
use common::{FORMAT, SIZE};

/// A picture: its name, and what draws it into a fresh target, read back as RGBA.
type Picture = fn(&gpu::Device, &gpu::Queue) -> Vec<u8>;

const PICTURES: &[(&str, Picture)] = &[
    ("clear", clear),
    ("triangle", triangle),
    ("instanced_quads", instanced_quads),
    ("texture_sampling", texture_sampling),
    ("depth_stencil", depth_stencil),
    ("msaa_resolve", msaa_resolve),
    ("blending", blending),
    ("compute_storage", compute_storage),
    ("array_layer", array_layer),
    ("copies", copies),
];

#[test]
fn the_golden_pictures_match() {
    let Some((adapter, device, queue)) = common::device(gpu::Features::empty()) else {
        return;
    };
    let expected = common::expected_failures(&adapter);
    let mut failures = Vec::new();
    for (name, picture) in PICTURES {
        let scope = device.push_error_scope(gpu::ErrorFilter::Validation);
        let rgba = picture(&device, &queue);
        let error = pollster::block_on(scope.pop());
        let verdict = match error {
            Some(error) => Some(format!("a validation error: {error}")),
            None => common::judge(name, &rgba),
        };
        let listed = expected.iter().any(|listed| listed == name);
        match (verdict, listed) {
            (None, true) => {
                eprintln!("golden {name}: passes, and is on the expected list: take it off")
            }
            (None, false) => {}
            (Some(why), true) => eprintln!("golden {name}: expected failure ({why})"),
            (Some(why), false) => failures.push(format!("{name}: {why}")),
        }
    }
    assert!(
        failures.is_empty(),
        "golden pictures:\n  {}",
        failures.join("\n  ")
    );
    eprintln!("golden: {} pictures", PICTURES.len());
}

/// Two triangles covering the rectangle `(x0, y0)`-`(x1, y1)` of clip space, by vertex index.
const RECT: &str = "
fn rect(i: u32, x0: f32, y0: f32, x1: f32, y1: f32) -> vec2<f32> {
    var x = array<f32, 6>(x0, x1, x0, x0, x1, x1);
    var y = array<f32, 6>(y0, y0, y1, y1, y0, y1);
    return vec2<f32>(x[i], y[i]);
}
";

fn module(device: &gpu::Device, source: &str) -> gpu::ShaderModule {
    device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: None,
        source: gpu::ShaderSource::Wgsl(format!("{RECT}{source}").into()),
    })
}

/// A render pipeline of `vs` and `fs` in `module`, automatic layout, into the pictures' format.
struct Pipeline<'a> {
    module: &'a gpu::ShaderModule,
    vs: &'a str,
    fs: &'a str,
    buffers: &'a [gpu::VertexBufferLayout<'a>],
    blend: Option<gpu::BlendState>,
    writes: gpu::ColorWrites,
    depth_stencil: Option<gpu::DepthStencilState>,
    samples: u32,
}

impl<'a> Pipeline<'a> {
    fn new(module: &'a gpu::ShaderModule, vs: &'a str, fs: &'a str) -> Self {
        Self {
            module,
            vs,
            fs,
            buffers: &[],
            blend: None,
            writes: gpu::ColorWrites::ALL,
            depth_stencil: None,
            samples: 1,
        }
    }

    fn build(&self, device: &gpu::Device) -> gpu::RenderPipeline {
        device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
            label: Some(self.vs),
            layout: None,
            vertex: gpu::VertexState {
                module: self.module,
                entry_point: Some(self.vs),
                compilation_options: Default::default(),
                buffers: self.buffers,
            },
            primitive: gpu::PrimitiveState::default(),
            depth_stencil: self.depth_stencil.clone(),
            multisample: gpu::MultisampleState {
                count: self.samples,
                ..Default::default()
            },
            fragment: Some(gpu::FragmentState {
                module: self.module,
                entry_point: Some(self.fs),
                compilation_options: Default::default(),
                targets: &[Some(gpu::ColorTargetState {
                    format: FORMAT,
                    blend: self.blend,
                    write_mask: self.writes,
                })],
            }),
            multiview_mask: None,
            cache: None,
        })
    }
}

fn encoder(device: &gpu::Device) -> gpu::CommandEncoder {
    device.create_command_encoder(&gpu::CommandEncoderDescriptor { label: None })
}

/// A pass clearing `view` to `clear`, with no depth.
fn pass<'e>(
    encoder: &'e mut gpu::CommandEncoder,
    view: &gpu::TextureView,
    clear: gpu::Color,
) -> gpu::RenderPass<'e> {
    let color = [Some(gpu::ColorTarget::new(
        view,
        gpu::LoadOp::Clear(clear),
        gpu::StoreOp::Store,
    ))];
    encoder.begin_render(&gpu::RenderTargets {
        label: None,
        color: &color,
        depth: None,
        timestamps: None,
    })
}

const GREY: gpu::Color = gpu::Color {
    r: 0.25,
    g: 0.25,
    b: 0.25,
    a: 1.0,
};

fn clear(device: &gpu::Device, queue: &gpu::Queue) -> Vec<u8> {
    let target = common::target(device, 1);
    let view = target.create_view(&Default::default());
    let mut encoder = encoder(device);
    let colour = gpu::Color {
        r: 0.2,
        g: 0.4,
        b: 0.6,
        a: 0.8,
    };
    drop(pass(&mut encoder, &view, colour));
    common::read(device, queue, encoder, &target, 0)
}

/// One triangle, its vertices' positions and colours from a vertex buffer, interpolated.
fn triangle(device: &gpu::Device, queue: &gpu::Queue) -> Vec<u8> {
    let module = module(
        device,
        "
struct Out { @builtin(position) at: vec4<f32>, @location(0) colour: vec3<f32> }
@vertex fn vs(@location(0) at: vec2<f32>, @location(1) colour: vec3<f32>) -> Out {
    return Out(vec4<f32>(at, 0.0, 1.0), colour);
}
@fragment fn fs(in: Out) -> @location(0) vec4<f32> { return vec4<f32>(in.colour, 1.0); }
",
    );
    #[rustfmt::skip]
    let vertices: [f32; 15] = [
        -0.8, -0.8, 1.0, 0.0, 0.0,
        0.8, -0.8, 0.0, 1.0, 0.0,
        0.0, 0.8, 0.0, 0.0, 1.0,
    ];
    let buffer = device.create_buffer_init(&BufferInitDescriptor {
        label: Some("triangle"),
        contents: bytes(&vertices),
        usage: gpu::BufferUsages::VERTEX,
    });
    let attributes = [
        gpu::VertexAttribute {
            format: gpu::VertexFormat::Float32x2,
            offset: 0,
            shader_location: 0,
        },
        gpu::VertexAttribute {
            format: gpu::VertexFormat::Float32x3,
            offset: 8,
            shader_location: 1,
        },
    ];
    let layout = [gpu::VertexBufferLayout {
        array_stride: 20,
        step_mode: gpu::VertexStepMode::Vertex,
        attributes: &attributes,
    }];
    let pipeline = Pipeline {
        buffers: &layout,
        ..Pipeline::new(&module, "vs", "fs")
    }
    .build(device);
    let target = common::target(device, 1);
    let view = target.create_view(&Default::default());
    let mut encoder = encoder(device);
    {
        let mut pass = pass(&mut encoder, &view, gpu::Color::BLACK);
        pass.set_pipeline(&pipeline);
        pass.set_vertex_buffer(0, buffer.slice(..));
        pass.draw(0..3, 0..1);
    }
    common::read(device, queue, encoder, &target, 0)
}

/// A 4 x 4 grid of quads: one indexed quad (16-bit indices, a base vertex), drawn 16 times with
/// a per-instance offset and colour.
fn instanced_quads(device: &gpu::Device, queue: &gpu::Queue) -> Vec<u8> {
    let module = module(
        device,
        "
struct Out { @builtin(position) at: vec4<f32>, @location(0) colour: vec3<f32> }
@vertex fn vs(@location(0) corner: vec2<f32>, @location(1) offset: vec2<f32>,
              @location(2) colour: vec4<f32>) -> Out {
    return Out(vec4<f32>(corner * 0.2 + offset, 0.0, 1.0), colour.rgb);
}
@fragment fn fs(in: Out) -> @location(0) vec4<f32> { return vec4<f32>(in.colour, 1.0); }
",
    );
    // Two unused corners first: the draw's base vertex skips them.
    #[rustfmt::skip]
    let corners: [f32; 12] = [9.0, 9.0, 9.0, 9.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0];
    let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
    let mut instances = Vec::new();
    for at in 0..16u32 {
        let (column, row) = (at % 4, at / 4);
        instances.extend_from_slice(&[-0.75 + 0.5 * column as f32, -0.75 + 0.5 * row as f32]);
        let colour = [
            (column * 85) as u8,
            (row * 85) as u8,
            255 - (at * 16) as u8,
            255,
        ];
        instances.push(f32::from_bits(u32::from_le_bytes(colour)));
    }
    let make = |contents: &[u8], usage| {
        device.create_buffer_init(&BufferInitDescriptor {
            label: None,
            contents,
            usage,
        })
    };
    let corner_buffer = make(bytes(&corners), gpu::BufferUsages::VERTEX);
    let instance_buffer = make(bytes(&instances), gpu::BufferUsages::VERTEX);
    let index_buffer = make(bytes(&indices), gpu::BufferUsages::INDEX);
    let corner = [gpu::VertexAttribute {
        format: gpu::VertexFormat::Float32x2,
        offset: 0,
        shader_location: 0,
    }];
    let instance = [
        gpu::VertexAttribute {
            format: gpu::VertexFormat::Float32x2,
            offset: 0,
            shader_location: 1,
        },
        gpu::VertexAttribute {
            format: gpu::VertexFormat::Unorm8x4,
            offset: 8,
            shader_location: 2,
        },
    ];
    let layouts = [
        gpu::VertexBufferLayout {
            array_stride: 8,
            step_mode: gpu::VertexStepMode::Vertex,
            attributes: &corner,
        },
        gpu::VertexBufferLayout {
            array_stride: 12,
            step_mode: gpu::VertexStepMode::Instance,
            attributes: &instance,
        },
    ];
    let pipeline = Pipeline {
        buffers: &layouts,
        ..Pipeline::new(&module, "vs", "fs")
    }
    .build(device);
    let target = common::target(device, 1);
    let view = target.create_view(&Default::default());
    let mut encoder = encoder(device);
    {
        let mut pass = pass(&mut encoder, &view, gpu::Color::BLACK);
        pass.set_pipeline(&pipeline);
        pass.set_vertex_buffer(0, corner_buffer.slice(..));
        pass.set_vertex_buffer(1, instance_buffer.slice(..));
        pass.set_index_buffer(index_buffer.slice(..), gpu::IndexFormat::Uint16);
        pass.draw_indexed(0..6, 2, 0..16);
    }
    common::read(device, queue, encoder, &target, 0)
}

/// A 4 x 4 checker texture with a second mip level of one colour, written by `write_texture`:
/// the top half sampled at level 0, nearest on the left and linear on the right; the bottom half
/// at level 1.
fn texture_sampling(device: &gpu::Device, queue: &gpu::Queue) -> Vec<u8> {
    let module = module(
        device,
        "
struct Out { @builtin(position) at: vec4<f32>, @location(0) uv: vec2<f32> }
@group(0) @binding(0) var picture: texture_2d<f32>;
@group(0) @binding(1) var nearest: sampler;
@group(0) @binding(2) var linear: sampler;
@vertex fn vs(@builtin(vertex_index) i: u32) -> Out {
    let at = rect(i, -1.0, -1.0, 1.0, 1.0);
    return Out(vec4<f32>(at, 0.0, 1.0), vec2<f32>(at.x * 0.5 + 0.5, 0.5 - at.y * 0.5));
}
@fragment fn fs(in: Out) -> @location(0) vec4<f32> {
    let uv = fract(in.uv * 2.0);
    let level = select(0.0, 1.0, in.uv.y >= 0.5);
    let by_nearest = textureSampleLevel(picture, nearest, uv, level);
    let by_linear = textureSampleLevel(picture, linear, uv, level);
    return select(by_nearest, by_linear, in.uv.x >= 0.5);
}
",
    );
    let texture = device.create_texture(&gpu::TextureDescriptor {
        label: Some("checker"),
        size: gpu::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
        mip_level_count: 2,
        sample_count: 1,
        dimension: gpu::TextureDimension::D2,
        format: FORMAT,
        usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut checker = Vec::new();
    for at in 0..16u32 {
        let on = (at % 4 + at / 4) % 2 == 0;
        checker.extend_from_slice(if on {
            &[255, 200, 0, 255]
        } else {
            &[20, 40, 120, 255]
        });
    }
    let level_one = [0u8, 160, 80, 255].repeat(4);
    for (level, data, side) in [(0, &checker, 4), (1, &level_one, 2)] {
        queue.write_texture(
            gpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: level,
                origin: gpu::Origin3d::ZERO,
                aspect: gpu::TextureAspect::All,
            },
            data,
            gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(side * 4),
                rows_per_image: Some(side),
            },
            gpu::Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: 1,
            },
        );
    }
    let sampler = |filter| {
        device.create_sampler(&gpu::SamplerDescriptor {
            mag_filter: filter,
            min_filter: filter,
            ..Default::default()
        })
    };
    let (nearest, linear) = (
        sampler(gpu::FilterMode::Nearest),
        sampler(gpu::FilterMode::Linear),
    );
    let pipeline = Pipeline::new(&module, "vs", "fs").build(device);
    let texture_view = texture.create_view(&Default::default());
    let group = device.create_bind_group(&gpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            gpu::BindGroupEntry {
                binding: 0,
                resource: gpu::BindingResource::TextureView(&texture_view),
            },
            gpu::BindGroupEntry {
                binding: 1,
                resource: gpu::BindingResource::Sampler(&nearest),
            },
            gpu::BindGroupEntry {
                binding: 2,
                resource: gpu::BindingResource::Sampler(&linear),
            },
        ],
    });
    let target = common::target(device, 1);
    let view = target.create_view(&Default::default());
    let mut encoder = encoder(device);
    {
        let mut pass = pass(&mut encoder, &view, gpu::Color::BLACK);
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..6, 0..1);
    }
    common::read(device, queue, encoder, &target, 0)
}

/// Depth and stencil in one pass: the left half marked in the stencil without colour, a near red
/// square, then a far green rectangle tested against both: green on the left half around the
/// square.
fn depth_stencil(device: &gpu::Device, queue: &gpu::Queue) -> Vec<u8> {
    const DEPTH: gpu::TextureFormat = gpu::TextureFormat::Depth24PlusStencil8;
    let module = module(
        device,
        "
@vertex fn left(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(rect(i, -1.0, -1.0, 0.0, 1.0), 0.5, 1.0);
}
@vertex fn square(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(rect(i, -0.5, -0.5, 0.5, 0.5), 0.2, 1.0);
}
@vertex fn far(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(rect(i, -0.9, -0.9, 0.9, 0.9), 0.6, 1.0);
}
@fragment fn red() -> @location(0) vec4<f32> { return vec4<f32>(1.0, 0.0, 0.0, 1.0); }
@fragment fn green() -> @location(0) vec4<f32> { return vec4<f32>(0.0, 1.0, 0.0, 1.0); }
",
    );
    let state = |compare, pass_op, depth_compare, depth_write| {
        let face = gpu::StencilFaceState {
            compare,
            fail_op: gpu::StencilOperation::Keep,
            depth_fail_op: gpu::StencilOperation::Keep,
            pass_op,
        };
        Some(gpu::DepthStencilState {
            format: DEPTH,
            depth_write_enabled: Some(depth_write),
            depth_compare: Some(depth_compare),
            stencil: gpu::StencilState {
                front: face,
                back: face,
                read_mask: 0xff,
                write_mask: 0xff,
            },
            bias: Default::default(),
        })
    };
    use gpu::{CompareFunction as C, StencilOperation as S};
    let mark = Pipeline {
        writes: gpu::ColorWrites::empty(),
        depth_stencil: state(C::Always, S::Replace, C::Always, false),
        ..Pipeline::new(&module, "left", "red")
    }
    .build(device);
    let near = Pipeline {
        depth_stencil: state(C::Always, S::Keep, C::Less, true),
        ..Pipeline::new(&module, "square", "red")
    }
    .build(device);
    let far = Pipeline {
        depth_stencil: state(C::Equal, S::Keep, C::Less, true),
        ..Pipeline::new(&module, "far", "green")
    }
    .build(device);
    let target = common::target(device, 1);
    let view = target.create_view(&Default::default());
    let depth = device.create_texture(&gpu::TextureDescriptor {
        label: Some("depth"),
        size: gpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: gpu::TextureDimension::D2,
        format: DEPTH,
        usage: gpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let depth_view = depth.create_view(&Default::default());
    let mut encoder = encoder(device);
    {
        let color = [Some(gpu::ColorTarget::new(
            &view,
            gpu::LoadOp::Clear(gpu::Color::BLACK),
            gpu::StoreOp::Store,
        ))];
        let depth =
            gpu::DepthTarget::new(&depth_view, gpu::LoadOp::Clear(1.0), gpu::StoreOp::Discard)
                .with_stencil(gpu::LoadOp::Clear(0), gpu::StoreOp::Discard);
        let mut pass = encoder.begin_render(&gpu::RenderTargets {
            label: None,
            color: &color,
            depth: Some(depth),
            timestamps: None,
        });
        pass.set_stencil_reference(1);
        for pipeline in [&mark, &near, &far] {
            pass.set_pipeline(pipeline);
            pass.draw(0..6, 0..1);
        }
    }
    common::read(device, queue, encoder, &target, 0)
}

/// A triangle drawn at 4 samples and resolved: its edges blend with the clear colour.
fn msaa_resolve(device: &gpu::Device, queue: &gpu::Queue) -> Vec<u8> {
    let module = module(
        device,
        "
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var x = array<f32, 3>(-0.9, 0.7, -0.3);
    var y = array<f32, 3>(-0.6, -0.9, 0.9);
    return vec4<f32>(x[i], y[i], 0.0, 1.0);
}
@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0, 0.9, 0.2, 1.0); }
",
    );
    let pipeline = Pipeline {
        samples: 4,
        ..Pipeline::new(&module, "vs", "fs")
    }
    .build(device);
    let samples = device.create_texture(&gpu::TextureDescriptor {
        label: Some("samples"),
        size: gpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 4,
        dimension: gpu::TextureDimension::D2,
        format: FORMAT,
        usage: gpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let target = common::target(device, 1);
    let (samples_view, view) = (
        samples.create_view(&Default::default()),
        target.create_view(&Default::default()),
    );
    let mut encoder = encoder(device);
    {
        let color = [Some(
            gpu::ColorTarget::new(
                &samples_view,
                gpu::LoadOp::Clear(GREY),
                gpu::StoreOp::Discard,
            )
            .with_resolve_target(&view),
        )];
        let mut pass = encoder.begin_render(&gpu::RenderTargets {
            label: None,
            color: &color,
            depth: None,
            timestamps: None,
        });
        pass.set_pipeline(&pipeline);
        pass.draw(0..3, 0..1);
    }
    common::read(device, queue, encoder, &target, 0)
}

/// Three overlapping rectangles over grey, by instance: alpha blending, additive, and the blend
/// constant.
fn blending(device: &gpu::Device, queue: &gpu::Queue) -> Vec<u8> {
    let module = module(
        device,
        "
struct Out { @builtin(position) at: vec4<f32>, @location(0) @interpolate(flat) which: u32 }
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) which: u32) -> Out {
    let x0 = -0.9 + 0.5 * f32(which);
    let y0 = -0.8 + 0.4 * f32(which);
    return Out(vec4<f32>(rect(i, x0, y0, x0 + 1.0, y0 + 1.0), 0.0, 1.0), which);
}
@fragment fn fs(in: Out) -> @location(0) vec4<f32> {
    var colours = array<vec4<f32>, 3>(
        vec4<f32>(1.0, 0.0, 0.0, 0.5),
        vec4<f32>(0.0, 0.5, 0.0, 1.0),
        vec4<f32>(0.2, 0.4, 1.0, 1.0),
    );
    return colours[in.which];
}
",
    );
    let add = gpu::BlendComponent {
        src_factor: gpu::BlendFactor::One,
        dst_factor: gpu::BlendFactor::One,
        operation: gpu::BlendOperation::Add,
    };
    let constant = gpu::BlendComponent {
        src_factor: gpu::BlendFactor::Constant,
        dst_factor: gpu::BlendFactor::OneMinusConstant,
        operation: gpu::BlendOperation::Add,
    };
    let blends = [
        gpu::BlendState::ALPHA_BLENDING,
        gpu::BlendState {
            color: add,
            alpha: add,
        },
        gpu::BlendState {
            color: constant,
            alpha: constant,
        },
    ];
    let pipelines: Vec<_> = blends
        .iter()
        .map(|blend| {
            Pipeline {
                blend: Some(*blend),
                ..Pipeline::new(&module, "vs", "fs")
            }
            .build(device)
        })
        .collect();
    let target = common::target(device, 1);
    let view = target.create_view(&Default::default());
    let mut encoder = encoder(device);
    {
        let mut pass = pass(&mut encoder, &view, GREY);
        pass.set_blend_constant(gpu::Color {
            r: 0.25,
            g: 0.5,
            b: 0.75,
            a: 1.0,
        });
        for (which, pipeline) in pipelines.iter().enumerate() {
            let which = which as u32;
            pass.set_pipeline(pipeline);
            pass.draw(0..6, which..which + 1);
        }
    }
    common::read(device, queue, encoder, &target, 0)
}

/// A compute pass writes a pattern into a storage texture; a draw then reads it texel by texel.
fn compute_storage(device: &gpu::Device, queue: &gpu::Queue) -> Vec<u8> {
    let module = module(
        device,
        "
@group(0) @binding(0) var written: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(8, 8) fn pattern(@builtin(global_invocation_id) id: vec3<u32>) {
    let rings = f32((id.x / 4u + id.y / 4u) % 3u) * 0.5;
    let c = vec4<f32>(f32(id.x) / 63.0, rings, f32(id.y) / 63.0, 1.0);
    textureStore(written, vec2<i32>(id.xy), c);
}
",
    );
    let reader = module(
        device,
        "
@group(0) @binding(0) var read_from: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(rect(i, -1.0, -1.0, 1.0, 1.0), 0.0, 1.0);
}
@fragment fn fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    return textureLoad(read_from, vec2<i32>(at.xy), 0);
}
",
    );
    let storage = device.create_texture(&gpu::TextureDescriptor {
        label: Some("storage"),
        size: gpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: gpu::TextureDimension::D2,
        format: FORMAT,
        usage: gpu::TextureUsages::STORAGE_BINDING | gpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let storage_view = storage.create_view(&Default::default());
    let compute = device.create_compute_pipeline(&gpu::ComputePipelineDescriptor {
        label: Some("pattern"),
        layout: None,
        module: &module,
        entry_point: Some("pattern"),
        compilation_options: Default::default(),
        cache: None,
    });
    let group = |layout: &gpu::BindGroupLayout| {
        device.create_bind_group(&gpu::BindGroupDescriptor {
            label: None,
            layout,
            entries: &[gpu::BindGroupEntry {
                binding: 0,
                resource: gpu::BindingResource::TextureView(&storage_view),
            }],
        })
    };
    let write_group = group(&compute.get_bind_group_layout(0));
    let draw = Pipeline::new(&reader, "vs", "fs").build(device);
    let read_group = group(&draw.get_bind_group_layout(0));
    let target = common::target(device, 1);
    let view = target.create_view(&Default::default());
    let mut encoder = encoder(device);
    {
        let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
            label: Some("pattern"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&compute);
        pass.set_bind_group(0, &write_group, &[]);
        pass.dispatch_workgroups(SIZE / 8, SIZE / 8, 1);
    }
    {
        let mut pass = pass(&mut encoder, &view, gpu::Color::BLACK);
        pass.set_pipeline(&draw);
        pass.set_bind_group(0, &read_group, &[]);
        pass.draw(0..6, 0..1);
    }
    common::read(device, queue, encoder, &target, 0)
}

/// A draw into layer 1 of a two-layer target, through a view of that layer alone; layer 0 is
/// cleared to red first and must stay so.
fn array_layer(device: &gpu::Device, queue: &gpu::Queue) -> Vec<u8> {
    let module = module(
        device,
        "
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(rect(i, -0.6, -0.3, 0.6, 0.9), 0.0, 1.0);
}
@fragment fn fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(0.1, at.y / 64.0, 1.0 - at.x / 64.0, 1.0);
}
",
    );
    let pipeline = Pipeline::new(&module, "vs", "fs").build(device);
    let target = common::target(device, 2);
    let layer = |base_array_layer| {
        target.create_view(&gpu::TextureViewDescriptor {
            dimension: Some(gpu::TextureViewDimension::D2),
            base_array_layer,
            array_layer_count: Some(1),
            ..Default::default()
        })
    };
    let (zero, one) = (layer(0), layer(1));
    let mut encoder = encoder(device);
    drop(pass(&mut encoder, &zero, gpu::Color::RED));
    {
        let mut pass = pass(&mut encoder, &one, GREY);
        pass.set_pipeline(&pipeline);
        pass.draw(0..6, 0..1);
    }
    let layer_one = common::read(device, queue, encoder, &target, 1);
    let layer_zero = common::read(device, queue, self::encoder(device), &target, 0);
    assert!(
        layer_zero
            .chunks_exact(4)
            .all(|texel| texel == [255, 0, 0, 255]),
        "array layer: the draw into layer 1 changed layer 0"
    );
    layer_one
}

/// A gradient in a buffer, copied into a texture, then two of its quarters copied, swapped,
/// into the target.
fn copies(device: &gpu::Device, queue: &gpu::Queue) -> Vec<u8> {
    let row = (SIZE * 4).next_multiple_of(gpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let mut gradient = vec![0u8; (row * SIZE) as usize];
    for y in 0..SIZE {
        for x in 0..SIZE {
            let at = (y * row + x * 4) as usize;
            gradient[at..at + 4].copy_from_slice(&[(x * 4) as u8, (y * 4) as u8, 128, 255]);
        }
    }
    let buffer = device.create_buffer_init(&BufferInitDescriptor {
        label: Some("gradient"),
        contents: &gradient,
        usage: gpu::BufferUsages::COPY_SRC,
    });
    let source = device.create_texture(&gpu::TextureDescriptor {
        label: Some("source"),
        size: gpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: gpu::TextureDimension::D2,
        format: FORMAT,
        usage: gpu::TextureUsages::COPY_DST | gpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target = common::target(device, 1);
    let mut encoder = encoder(device);
    let whole = gpu::Extent3d {
        width: SIZE,
        height: SIZE,
        depth_or_array_layers: 1,
    };
    encoder.copy_buffer_to_texture(
        gpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(SIZE),
            },
        },
        source.as_image_copy(),
        whole,
    );
    let at = |texture, x, y| gpu::TexelCopyTextureInfo {
        texture,
        mip_level: 0,
        origin: gpu::Origin3d { x, y, z: 0 },
        aspect: gpu::TextureAspect::All,
    };
    encoder.copy_texture_to_texture(source.as_image_copy(), target.as_image_copy(), whole);
    let half = SIZE / 2;
    let quarter = gpu::Extent3d {
        width: half,
        height: half,
        depth_or_array_layers: 1,
    };
    encoder.copy_texture_to_texture(at(&source, 0, 0), at(&target, half, half), quarter);
    encoder.copy_texture_to_texture(at(&source, half, half), at(&target, 0, 0), quarter);
    common::read(device, queue, encoder, &target, 0)
}

/// The bytes of plain numbers.
fn bytes<T: Copy>(values: &[T]) -> &[u8] {
    // SAFETY: f32 and u16 have no padding and every byte of them is initialised.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

/// The PNG codec of the goldens: what it writes it reads back the same, across several stored
/// blocks, and a damaged file is refused, not misread.
#[test]
fn the_png_codec_round_trips() {
    let (width, height) = (70, 300);
    let rgba: Vec<u8> = (0..width * height * 4)
        .map(|at| (at * 7 % 251) as u8)
        .collect();
    let png = common::png::encode(width, height, &rgba);
    assert!(png.len() > 65535, "more than one stored block");
    assert_eq!(common::png::decode(&png), Ok((width, height, rgba)));
    let mut damaged = png.clone();
    let middle = damaged.len() / 2;
    damaged[middle] ^= 1;
    assert!(
        common::png::decode(&damaged).is_err(),
        "a damaged PNG is refused"
    );
}

/// The tolerance rule's arithmetic: the mean over every channel, and channels more than 32 apart.
#[test]
fn the_tolerance_rule_counts_as_written() {
    let expected = [0u8; 16];
    let mut actual = [0u8; 16];
    actual[0] = 33;
    actual[1] = 32;
    let (mean, outliers) = common::difference(&expected, &actual);
    assert_eq!(mean, 65.0 / 16.0);
    assert_eq!(outliers, 1.0 / 16.0);
    assert!(common::MEAN_TOLERANCE == 2.0 && common::OUTLIER_FRACTION == 0.01);
}
