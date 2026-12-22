//! The shadow of an alpha-cut mesh is cut by the levels in place, not by those it was cached with.
//! On the GPU; skipped without BC textures.

use super::draws_tests::{model, renderer, square, texture, MODEL};
use crate::gpu;
use crate::renderer::quality_readback::ReadbackKind;
use crate::renderer::Renderer;

/// 1.0 and 0.5 as half floats.
const ONE: u16 = 0x3c00;
const HALF: u16 = 0x3800;

/// What the cached mesh's shadow bind group holds: the red of its texture's sharpest level, the
/// cutoff, the coverage flag and the texture transform's first number.
fn bound(r: &Renderer) -> [u16; 4] {
    const SIZE: u32 = 64; // (rows of 512 bytes need no padding)
    let shader = r.device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("shadow_cutout_probe"),
        source: gpu::ShaderSource::Wgsl(
            "@group(0) @binding(0) var base: texture_2d<f32>;
             @group(0) @binding(2) var<uniform> cut: array<vec4<f32>, 3>;
             @vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
                 let corner = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
                 return vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);
             }
             @fragment fn fs_main() -> @location(0) vec4<f32> {
                 let red = textureLoad(base, vec2<i32>(0, 0), 0).r;
                 return vec4<f32>(red, cut[0].x, cut[0].y, cut[1].x);
             }"
            .into(),
        ),
    });
    let layout = r
        .device
        .create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("shadow_cutout_probe"),
            bind_group_layouts: &[Some(&r.shadow_map.cutout_tex_layout)],
            immediate_size: 0,
        });
    let format = gpu::TextureFormat::Rgba16Float;
    let pipeline = r
        .device
        .create_render_pipeline(&gpu::RenderPipelineDescriptor {
            label: Some("shadow_cutout_probe"),
            layout: Some(&layout),
            vertex: gpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(gpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(format.into())],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
    let target = r.device.create_texture(&gpu::TextureDescriptor {
        label: Some("shadow_cutout_probe"),
        size: gpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: gpu::TextureDimension::D2,
        format,
        usage: gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let mut encoder = r.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render(&gpu::RenderTargets {
            label: Some("shadow_cutout_probe"),
            color: &[Some(gpu::ColorTarget::new(
                &view,
                gpu::LoadOp::Clear(gpu::Color::BLACK),
                gpu::StoreOp::Store,
            ))],
            depth: None,
            timestamps: None,
        });
        let mesh = &r.model_gpu_cache[&MODEL].as_ref().unwrap()[0];
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, mesh.shadow_cutout_bg.as_ref().unwrap(), &[]);
        pass.draw(0..3, 0..1);
    }
    let read = r.record_quality_texture(
        &mut encoder,
        &target,
        "shadow_cutout",
        ReadbackKind::Hdr,
        gpu::TextureAspect::All,
        8,
    );
    r.queue.submit([encoder.finish()]);
    let slice = read.buffer.slice(..);
    slice.map_async(gpu::MapMode::Read, |result| result.unwrap());
    let _ = r.device.poll(gpu::PollType::wait_indefinitely());
    let pixels: Vec<[u16; 4]> = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
    pixels[0]
}

#[test]
fn a_cut_shadow_shows_the_raised_texture_and_keeps_its_cut() {
    let Some(mut r) = renderer() else { return };
    r.set_texture_streaming(256.0);
    // the full size is black, the smaller levels white
    let t = texture(&mut r, "shadow_cutout");
    let mut mesh = square(t.slot, false);
    mesh.alpha_mode = crate::models::MaterialAlphaMode::Mask;
    mesh.alpha_cutoff = 0.5;
    mesh.alpha_coverage_mips = true;
    assert!(r.cache_model_data(MODEL, &model(mesh)));
    assert_eq!(bound(&r), [ONE, HALF, ONE, ONE], "the small levels");
    assert!(r.set_texture_resident_level(t.slot, 0));
    assert_eq!(bound(&r), [0, HALF, ONE, ONE], "the full size");
    assert!(r.set_texture_resident_level(t.slot, 1));
    assert_eq!(bound(&r), [ONE, HALF, ONE, ONE], "and back");
}
