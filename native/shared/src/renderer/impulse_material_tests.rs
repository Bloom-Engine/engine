//! Read vertex samples and compare card silhouettes in the main and sun passes.
use super::tests::{make_fullscreen_tri, make_joint_buffer, try_create_device};
use super::*;
use crate::renderer::{
    formats,
    impulse_field::ImpulseField,
    material_shadow::{CasterStage, ShadowCast},
    skin_scattering, MeshDrawRef, VertexLayout, IDENTITY_MAT4,
};

const GRASS: &str = r#"
// bloom: reads_impulse
#include "material_abi.wgsl"
struct Out {
    @builtin(position) clip: vec4<f32>,
    @location(0) samples: vec3<f32>,
}
@vertex fn vs_main(@location(0) pos: vec3<f32>, @location(7) root: vec3<f32>) -> Out {
    let v = impulse_at(root.xz);
    let shift = 0.25 * (impulse_push(root.xz).x + v);
    let x = select(-0.5, 0.5, root.x > 8.0) + shift;
    var o: Out;
    o.clip = view.view_proj * vec4<f32>(x + pos.x * 0.0625, pos.y, 0.5, 1.0);
    o.samples = vec3<f32>(v, impulse_prev_at(root.xz), impulse_at(vec2<f32>(0.5, 0.25)));
    return o;
}
@fragment fn fs_main(i: Out) -> OpaqueOut {
    var o: OpaqueOut;
    let edge = view.impulse_rect.x + 1.0 / view.impulse_rect.z;
    o.hdr = vec4<f32>(i.samples, impulse_at(vec2<f32>(edge + 0.01, 0.25)));
    o.albedo = vec4<f32>(1.0);
    return o;
}
"#;

const WATER: &str = r#"
// ABI-VERSION: 3
#include "material_abi.wgsl"
@vertex fn vs_main(in: VertexInput) -> @builtin(position) vec4<f32> {
    return vec4<f32>(in.position, 1.0);
}
@fragment fn fs_main() -> TranslucentOut {
    let a = textureLoad(impulse_tex, vec2<i32>(128,128), 0).r;
    let b = textureSampleLevel(impulse_tex, impulse_samp, vec2<f32>(128.5 / 256.0), 0.0).r;
    return TranslucentOut(vec4<f32>(a,b,0.0,1.0));
}
"#;

const SIZE: gpu::Extent3d = gpu::Extent3d {
    width: 64,
    height: 1,
    depth_or_array_layers: 1,
};

fn target(device: &gpu::Device, format: gpu::TextureFormat, height: u32) -> gpu::Texture {
    device.create_texture(&gpu::TextureDescriptor {
        label: Some("impulse_test"),
        size: gpu::Extent3d { height, ..SIZE },
        mip_level_count: 1,
        sample_count: 1,
        dimension: gpu::TextureDimension::D2,
        format,
        usage: gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

fn read(device: &gpu::Device, queue: &gpu::Queue, texture: &gpu::Texture, depth: bool) -> Vec<u8> {
    let mut enc = device.create_command_encoder(&Default::default());
    let bytes = if depth { 256 } else { 512 };
    let buffer = device.create_buffer(&gpu::BufferDescriptor {
        label: None,
        size: u64::from(bytes * texture.size().height),
        usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut src = texture.as_image_copy();
    if depth {
        src.aspect = gpu::TextureAspect::DepthOnly;
    }
    enc.copy_texture_to_buffer(
        src,
        gpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes),
                rows_per_image: Some(texture.size().height),
            },
        },
        texture.size(),
    );
    queue.submit([enc.finish()]);
    buffer
        .slice(..)
        .map_async(gpu::MapMode::Read, |r| r.unwrap());
    let _ = device.poll(gpu::PollType::wait_indefinitely());
    let data = buffer.slice(..).get_mapped_range();
    data.to_vec()
}

fn draw_opaque(
    device: &gpu::Device,
    queue: &gpu::Queue,
    sys: &mut MaterialSystem,
    field: &mut ImpulseField,
    shadows: bool,
    height: u32,
) -> (Vec<u8>, Vec<u8>) {
    let id = IDENTITY_MAT4;
    let (vb, ib, count) = make_fullscreen_tri(device, queue);
    let colors: Vec<_> = skin_scattering::main_pass_targets(None)
        .iter()
        .map(|t| target(device, t.as_ref().unwrap().format, height))
        .collect();
    let views: Vec<_> = colors
        .iter()
        .map(|t| t.create_view(&Default::default()))
        .collect();
    let attachments: Vec<_> = views
        .iter()
        .map(|v| {
            Some(gpu::ColorTarget::new(
                v,
                gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                gpu::StoreOp::Store,
            ))
        })
        .collect();
    let depth = target(device, formats::DEPTH_FORMAT, height);
    let depth_view = depth.create_view(&Default::default());
    let mut view: PerViewUniforms = bytemuck::Zeroable::zeroed();
    view.view_proj = id;
    view.impulse_rect = field.rect;
    view.impulse_prev_rect = field.prev_rect;
    sys.update_frame_uniforms(device, queue, &bytemuck::Zeroable::zeroed(), &view);
    let mut enc = device.create_command_encoder(&Default::default());
    field.advance(queue, &mut enc, 0.0, None);
    for shadow in [false, true] {
        if shadow && !shadows {
            break;
        }
        let mut pass = enc.begin_render(&gpu::RenderTargets {
            label: Some("impulse_test"),
            color: if shadow { &[] } else { &attachments },
            depth: Some(gpu::DepthTarget::new(
                &depth_view,
                gpu::LoadOp::Clear(1.),
                gpu::StoreOp::Store,
            )),
            timestamps: None,
        });
        let mesh = |_, _| {
            Some((
                MeshDrawRef {
                    vertex: &vb,
                    index: &ib,
                    first_index: 0,
                    index_count: count,
                    base_vertex: 0,
                    layout: VertexLayout::Full96,
                },
                [-1.; 3],
                [1.; 3],
            ))
        };
        if shadow {
            sys.draw_shadow_casters(queue, &mut pass, (1, CasterStage::Moving), id, mesh);
        } else {
            sys.dispatch(&mut pass, None, None, mesh);
        }
    }
    queue.submit([enc.finish()]);
    let hdr = read(device, queue, &colors[0], false);
    let shadow = if shadows {
        read(device, queue, &depth, true)
    } else {
        Vec::new()
    };
    (hdr, shadow)
}

fn compile_instanced(
    sys: &mut MaterialSystem,
    device: &gpu::Device,
    source: &str,
) -> MaterialHandle {
    sys.compile(
        device,
        source,
        FragmentProfile::Opaque,
        Bucket::Opaque,
        false,
        true,
        formats::HDR_FORMAT,
        formats::MATERIAL_FORMAT,
        formats::VELOCITY_FORMAT,
        gpu::TextureFormat::Rgba8Unorm,
        formats::DEPTH_FORMAT,
    )
    .unwrap()
}

#[test]
fn impulse_push_points_away_from_a_single_splat() {
    let Some((device, queue)) = try_create_device() else {
        return;
    };
    let joint = make_joint_buffer(&device);
    let mut sys = MaterialSystem::new(&device, &queue, &joint);
    let mut field = ImpulseField::new(&device);
    sys.set_impulse_views(&device, &field);
    // Each instance writes its vertex result to one pixel of the 64-wide target.
    let handle = compile_instanced(
        &mut sys,
        &device,
        r#"
// bloom: reads_impulse
#include "material_abi.wgsl"
struct Out {
    @builtin(position) clip: vec4<f32>,
    @location(0) push: vec2<f32>,
    @location(1) strength: f32,
}
@vertex fn vs_main(@location(0) pos: vec3<f32>, @location(7) root: vec3<f32>,
                   @builtin(instance_index) index: u32) -> Out {
    let x = -1.0 + (pos.x + 1.0 + 2.0 * f32(index)) / 64.0;
    return Out(vec4<f32>(x, pos.y, 0.5, 1.0), impulse_push(root.xz), impulse_at(root.xz));
}
@fragment fn fs_main(i: Out) -> OpaqueOut {
    var o: OpaqueOut;
    o.hdr = vec4<f32>(i.push, i.strength, 1.0);
    return o;
}
"#,
    );
    // Offset the peak from texel centres and leave a live edge at x = 64.
    let (cx, cz) = (62.65, 0.1);
    field.submit_splat(cx, cz, 2.0, 1.0);
    let mut roots = Vec::new();
    let mut add = |x, z| roots.extend([x, 0., z, 0., 1., 1., 1., 1., 1.]);
    for radius in [0.5, 1.0, 3.0] {
        for i in 0..8 {
            let (z, x) = (i as f32 * std::f32::consts::FRAC_PI_4).sin_cos();
            add(cx + radius * x, cz + radius * z);
        }
    }
    add(64.0, cz);
    add(64.01, cz);
    // At this off-grid centre the peak clamps to 1, but the left neighbour
    // is just below 1. Normalizing that tiny slope used to give a unit push.
    let plateau = (0.3375, 0.25);
    for _ in 0..2 {
        field.submit_splat(plateau.0, plateau.1, 2.0, 1.0);
    }
    add(plateau.0, plateau.1);
    let count = (roots.len() / 9) as u32;
    let instances = sys.create_instance_buffer(&device, &queue, &roots, count);
    let id = IDENTITY_MAT4;
    sys.submit_draw_instanced(
        &device,
        &joint,
        handle,
        1,
        0,
        instances,
        count,
        id,
        id,
        id,
        [1.; 4],
        [0; 4],
        1.,
        ([0.; 3], None),
    );
    sys.flush_per_draw(&queue);
    let (hdr, _) = draw_opaque(&device, &queue, &mut sys, &mut field, false, 1);
    let pixels: &[u16] = bytemuck::cast_slice(&hdr);
    for (i, root) in roots.chunks_exact(9).enumerate() {
        let sample = |c: usize| half::f16::from_bits(pixels[4 * i + c]).to_f32();
        assert_eq!(sample(3), 1.0, "missing pixel {i}");
        let (x, z) = (sample(0), sample(1));
        let (dx, dz) = (root[0] - cx, root[2] - cz);
        let magnitude = x.hypot(z);
        if (root[0], root[2]) == plateau {
            assert_eq!(sample(2), 1.0, "missing plateau");
            assert!(magnitude < 0.002, "plateau centre push ({x}, {z})");
        } else if dx.hypot(dz) > 2.0 || root[0] >= 64.0 {
            assert_eq!(magnitude, 0.0, "outside sample {i}");
        } else {
            let cosine = (dx * x + dz * z) / (dx.hypot(dz) * magnitude);
            assert!(
                cosine >= 10f32.to_radians().cos(),
                "sample {i}: push ({x}, {z}), cosine {cosine}"
            );
        }
    }
}

#[test]
fn impulse_bends_only_nearby_instances_and_shadows_and_tracks_both_windows() {
    let Some((device, queue)) = try_create_device() else {
        return;
    };
    let joint = make_joint_buffer(&device);
    let mut sys = MaterialSystem::new(&device, &queue, &joint);
    let mut field = ImpulseField::new(&device);
    field.follow = true;
    let handle = compile_instanced(&mut sys, &device, GRASS);
    assert!(sys.set_shadow_cast(&device, handle, ShadowCast::new(2, 1.0, false)));
    // Replace the initial views after building the caster, as a resize would.
    sys.set_impulse_views(&device, &field);
    sys.set_user_params(&device, &queue, handle, &[0; 16])
        .unwrap();
    let instances = sys.create_instance_buffer(
        &device,
        &queue,
        &[
            0.75, 0., 0.25, 0., 1., 1., 1., 1., 1., 16.75, 0., 0.25, 0., 1., 1., 1., 1., 1.,
        ],
        2,
    );
    let id = IDENTITY_MAT4;
    sys.submit_draw_instanced(
        &device,
        &joint,
        handle,
        1,
        0,
        instances,
        2,
        id,
        id,
        id,
        [1.; 4],
        [0; 4],
        1.,
        ([0.; 3], None),
    );
    // A single mesh also needs its own vertex shader in the cascade.
    let single = GRASS
        .replace(", @location(7) root: vec3<f32>", "")
        .replace("root.xz", "vec2<f32>(0.75,0.25)")
        .replace(
            "select(-0.5, 0.5, root.x > 8.0) + shift",
            "-0.875 + shift * 0.5",
        );
    let single = sys
        .compile(
            &device,
            &single,
            FragmentProfile::Opaque,
            Bucket::Opaque,
            false,
            false,
            formats::HDR_FORMAT,
            formats::MATERIAL_FORMAT,
            formats::VELOCITY_FORMAT,
            gpu::TextureFormat::Rgba8Unorm,
            formats::DEPTH_FORMAT,
        )
        .unwrap();
    sys.submit_draw(&device, &joint, single, 1, 0, id, id, id, [1.; 4], [0; 4]);
    sys.flush_per_draw(&queue);
    let mut original = None;
    for frame in 0..3 {
        if frame == 1 {
            field.submit_splat(0.25, 0.25, 2., 1.);
            // A nonzero edge must not bleed outside the window.
            field.submit_splat(63.75, 0.25, 1., 1.);
        }
        field.prepare([if frame == 2 { 10.1 } else { 0. }, 0., 0.]);
        let (hdr, shadow) = draw_opaque(&device, &queue, &mut sys, &mut field, true, 1);
        let mask: Vec<_> = shadow
            .chunks_exact(4)
            .map(|p| f32::from_le_bytes(p.try_into().unwrap()) < 1.0)
            .collect();
        let pixels: &[u16] = bytemuck::cast_slice(&hdr);
        let sample = |x: usize, c: usize| half::f16::from_bits(pixels[4 * x + c]).to_f32();
        assert!(mask[48]);
        if frame == 0 {
            assert!(mask[4] && !mask[8] && mask[16] && !mask[25]);
            original = Some(mask);
        } else {
            assert!(!mask[4] && mask[8] && !mask[16] && mask[25]);
            assert_eq!(sample(8, 0), 0.5625);
            assert_eq!(mask[32..], original.as_ref().unwrap()[32..]);
            assert_eq!(sample(16, 0), 0.);
            assert_eq!(sample(25, 0), 0.5625);
            assert_eq!(sample(25, 1), if frame == 1 { 0. } else { 0.5625 });
            assert_eq!(sample(25, 2), 0.78125);
            assert_eq!(sample(25, 3), 0.);
            assert_eq!(sample(48, 0), 0.);
            assert_eq!(sample(48, 2), 0.78125);
        }
    }
}

#[test]
fn impulse_abi3_scene_names_render_the_current_texel() {
    let Some((device, queue)) = try_create_device() else {
        return;
    };
    let joint = make_joint_buffer(&device);
    let mut sys = MaterialSystem::new(&device, &queue, &joint);
    let mut field = ImpulseField::new(&device);
    sys.set_impulse_views(&device, &field);
    let h = sys
        .compile(
            &device,
            WATER,
            FragmentProfile::Translucent,
            Bucket::Refractive,
            true,
            false,
            formats::HDR_FORMAT,
            formats::MATERIAL_FORMAT,
            formats::VELOCITY_FORMAT,
            gpu::TextureFormat::Rgba8Unorm,
            formats::DEPTH_FORMAT,
        )
        .unwrap();
    let id = IDENTITY_MAT4;
    sys.submit_draw(&device, &joint, h, 1, 0, id, id, id, [1.; 4], [0; 4]);
    sys.flush_per_draw(&queue);
    let (vb, ib, count) = make_fullscreen_tri(&device, &queue);
    let color = target(&device, formats::HDR_FORMAT, 1);
    let view = color.create_view(&Default::default());
    let depth = target(&device, formats::DEPTH_FORMAT, 1).create_view(&Default::default());
    for strength in [0.25f32, 0.75] {
        let mut enc = device.create_command_encoder(&Default::default());
        field.submit_splat(0.25, 0.25, 1., strength);
        field.advance(&queue, &mut enc, 0., None);
        {
            let mut pass = enc.begin_render(&gpu::RenderTargets {
                label: None,
                color: &[Some(gpu::ColorTarget::new(
                    &view,
                    gpu::LoadOp::Clear(gpu::Color::BLACK),
                    gpu::StoreOp::Store,
                ))],
                depth: Some(gpu::DepthTarget::new(
                    &depth,
                    gpu::LoadOp::Clear(1.),
                    gpu::StoreOp::Store,
                )),
                timestamps: None,
            });
            sys.dispatch_translucent(&mut pass, |_, _| {
                Some(MeshDrawRef {
                    vertex: &vb,
                    index: &ib,
                    first_index: 0,
                    index_count: count,
                    base_vertex: 0,
                    layout: VertexLayout::Full96,
                })
            });
        }
        queue.submit([enc.finish()]);
        let pixels = read(&device, &queue, &color, false);
        let expected = if strength == 0.25 { 0x3400u16 } else { 0x3c00 };
        assert!(bytemuck::cast_slice::<u8, u16>(&pixels)
            .chunks_exact(4)
            .all(|p| p == [expected, expected, 0, 0x3c00]));
    }
}

// Four triangular blades, each rooted at the centre of a different texel.
// A 64 x 64 render target lets us verify positions independently of the HDR values.
const TERRAIN: &str = r#"
#include "material_abi.wgsl"
struct Blade {
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(flat) uv: vec2<f32>,
    @location(1) @interpolate(flat) height: f32,
}
@vertex fn vs_main(@location(0) pos: vec3<f32>, @location(7) root: vec3<f32>) -> Blade {
    let uv = vec2<f32>((root.x + 1.75) / 16.0, 0.5);
    let h = textureSampleLevel(albedo_array, albedo_array_samp, uv, 0, 0.0).r;
    let t = (pos.y + 1.0) * 0.25;
    let bend = 0.0;
    let x = uv.x * 64.0 + pos.x - 1.0 + t * (2.0 + bend);
    let y = h * 64.0 + 16.0 * t;
    return Blade(vec4<f32>(vec2<f32>(x, y) / 32.0 - 1.0, 0.5, 1.0), uv, h);
}
@fragment fn fs_main(i: Blade) -> OpaqueOut {
    var o: OpaqueOut;
    let h = textureSampleLevel(albedo_array, albedo_array_samp, i.uv, 0, 0.0).r;
    o.hdr = vec4<f32>(i.height, h, 0.0, 1.0);
    return o;
}
"#;

const HEIGHTS: [u8; 4] = [32, 80, 128, 176];

fn terrain_blades(impulse: bool) {
    let Some((device, queue)) = try_create_device() else {
        return;
    };
    let joint = make_joint_buffer(&device);
    let mut sys = MaterialSystem::new(&device, &queue, &joint);
    let mut field = ImpulseField::new(&device);
    sys.set_impulse_views(&device, &field);
    let trampled = format!(
        "// bloom: reads_impulse\n{}",
        TERRAIN.replace("let bend = 0.0;", "let bend = 8.0 * impulse_at(root.xz);")
    );
    let handle = compile_instanced(&mut sys, &device, if impulse { &trampled } else { TERRAIN });
    let roots: Vec<_> = (0..4)
        .flat_map(|i| [4.0 * i as f32 + 0.25, 0., 0.25, 0., 1., 1., 1., 1., 1.])
        .collect();
    let instances = sys.create_instance_buffer(&device, &queue, &roots, 4);
    let id = IDENTITY_MAT4;
    sys.submit_draw_instanced(
        &device,
        &joint,
        handle,
        1,
        0,
        instances,
        4,
        id,
        id,
        id,
        [1.; 4],
        [0; 4],
        1.,
        ([0.; 3], None),
    );
    sys.flush_per_draw(&queue);
    let render = |sys: &mut MaterialSystem, field: &mut ImpulseField| {
        let (hdr, _) = draw_opaque(&device, &queue, sys, field, false, 64);
        bytemuck::cast_slice::<u8, [u16; 4]>(&hdr).to_vec()
    };
    // Index pixels from the bottom of the screen.
    let at = |x: usize, y: usize| (63 - y) * 64 + x;
    let one = half::f16::ONE.to_bits();
    let stub = render(&mut sys, &mut field);
    assert_eq!(stub[at(8, 0)], [0, 0, 0, one]);

    let rgba = HEIGHTS.map(|h| [h, 0, 0, 255]);
    let array = sys.create_texture_array_ex(
        &device,
        &queue,
        &[(bytemuck::cast_slice(&rgba), 4, 1)],
        TEX_ARRAY_FORMAT_LINEAR,
        1,
    );
    assert_ne!(array, 0);
    let probe = sys.default_black_view.clone();
    sys.set_material_texture_array(&device, handle, 0, array, &probe);
    let upright = render(&mut sys, &mut field);
    for (i, h) in HEIGHTS.into_iter().enumerate() {
        let x = 8 + 16 * i;
        let y = (64 * h as usize + 127) / 255;
        let expected = half::f16::from_f32(h as f32 / 255.).to_bits();
        assert_eq!(
            (0..64).find(|&row| upright[at(x, row)][3] == one),
            Some(y),
            "blade {i} root"
        );
        let [vertex, fragment, _, _] = upright[at(x, y)];
        assert!(
            vertex.abs_diff(fragment) <= 1 && fragment.abs_diff(expected) <= 1,
            "blade {i}: vertex {vertex}, fragment {fragment}, expected {expected} (f16 bits)"
        );
    }
    if impulse {
        // The splat is centred on blade 1. Its tip bends right, its root stays put.
        field.submit_splat(4.25, 0.25, 2., 1.);
        let bent = render(&mut sys, &mut field);
        assert_eq!(bent[at(24, 20)], upright[at(24, 20)]);
        assert_eq!(upright[at(24, 30)][3], one);
        assert_eq!(bent[at(24, 30)][3], 0);
        assert_eq!(upright[at(29, 30)][3], 0);
        assert_eq!(bent[at(29, 30)][3], one);
        for x in (0..16).chain(32..64) {
            for y in 0..64 {
                assert_eq!(
                    bent[at(x, y)],
                    upright[at(x, y)],
                    "unaffected blade at {x},{y}"
                );
            }
        }
        sys.set_material_texture_array(&device, handle, 0, 0, &probe);
        assert_eq!(render(&mut sys, &mut field)[at(8, 0)], [0, 0, 0, one]);
    }
}

#[test]
fn vertex_terrain_height_matches_fragment_and_displaces_instances() {
    terrain_blades(false);
}

#[test]
fn impulse_terrain_blades_follow_slope_and_bend_at_splat() {
    terrain_blades(true);
}

/// What `interactor_push_one` should give for a capsule from `a` to `b` of radius `r`.
fn expected_push(p: [f32; 3], a: [f32; 3], b: [f32; 3], r: f32) -> [f32; 3] {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let len2 = ab.iter().map(|v| v * v).sum::<f32>();
    let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let t = if len2 > 0.0 {
        ((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let away: [f32; 3] = std::array::from_fn(|i| p[i] - (a[i] + t * ab[i]));
    let d = away.iter().map(|v| v * v).sum::<f32>().sqrt();
    if d >= r || d < 1e-5 {
        return [0.0; 3];
    }
    away.map(|v| v * (r - d) / d)
}

#[test]
fn interactor_push_points_out_of_the_body_and_is_zero_outside_it() {
    let Some((device, queue)) = try_create_device() else {
        return;
    };
    let joint = make_joint_buffer(&device);
    let mut sys = MaterialSystem::new(&device, &queue, &joint);
    let mut field = ImpulseField::new(&device);
    sys.set_impulse_views(&device, &field);
    // Each instance writes its vertex result to one pixel of the 64-wide target.
    let material = |call: &str| {
        format!(
            r#"
// bloom: reads_impulse
#include "material_abi.wgsl"
struct Out {{
    @builtin(position) clip: vec4<f32>,
    @location(0) push: vec3<f32>,
}}
@vertex fn vs_main(@location(0) pos: vec3<f32>, @location(7) root: vec3<f32>,
                   @builtin(instance_index) index: u32) -> Out {{
    let x = -1.0 + (pos.x + 1.0 + 2.0 * f32(index)) / 64.0;
    return Out(vec4<f32>(x, pos.y, 0.5, 1.0), {call}(root));
}}
@fragment fn fs_main(i: Out) -> OpaqueOut {{
    var o: OpaqueOut;
    o.hdr = vec4<f32>(i.push, 1.0);
    return o;
}}
"#
        )
    };
    let current = compile_instanced(&mut sys, &device, &material("interactor_push"));
    let previous = compile_instanced(&mut sys, &device, &material("interactor_prev_push"));
    // A standing body (a vertical capsule) and roots at its middle height, around it.
    let (a, b, r) = ([10.0, 0.0, 0.25], [10.0, 2.0, 0.25], 1.0);
    let mut roots = Vec::new();
    let mut points = Vec::new();
    for distance in [0.0, 0.25, 0.6, 0.95, 1.05, 2.0] {
        for i in 0..8 {
            let (z, x) = (i as f32 * std::f32::consts::FRAC_PI_4 + 0.3).sin_cos();
            points.push([a[0] + distance * x, 1.0, a[2] + distance * z]);
        }
    }
    // Over the top end the push is upward; a second body far away adds nothing here.
    points.push([10.0, 2.4, 0.25]);
    points.push([10.3, 2.3, 0.25]);
    // Just past the edge of the 4 m tile at x = 12, for the body once it has moved.
    points.push([12.05, 1.0, 0.25]);
    points.push([12.4, 1.0, 0.6]);
    // A third body stands outside the field's window, where every body is tested.
    let outside = ([70.0, 0.0, 0.25], [70.0, 2.0, 0.25], 1.0);
    points.push([70.5, 1.0, 0.25]);
    for p in &points {
        roots.extend([p[0], p[1], p[2], 0., 1., 1., 1., 1., 1.]);
    }
    let count = points.len() as u32;
    assert!(count <= 64);
    let instances = sys.create_instance_buffer(&device, &queue, &roots, count);
    let id = IDENTITY_MAT4;
    sys.submit_draw_instanced(
        &device,
        &joint,
        current,
        1,
        0,
        instances,
        count,
        id,
        id,
        id,
        [1.; 4],
        [0; 4],
        1.,
        ([0.; 3], None),
    );
    sys.flush_per_draw(&queue);
    let body = |field: &mut ImpulseField, dx: f32| {
        let shift = |p: [f32; 3]| [p[0] + dx, p[1], p[2]];
        assert!(field.interactors.set(0, shift(a), shift(b), r, 0.0));
        assert!(field
            .interactors
            .set(1, [40.0, 0.0, 0.0], [40.0, 2.0, 0.0], 0.5, 0.0));
        assert!(field
            .interactors
            .set(2, outside.0, outside.1, outside.2, 0.0));
        assert!(field.interactors.set_count(3));
    };
    let render = |sys: &mut MaterialSystem, field: &mut ImpulseField, handle| {
        sys.commands[0].material = handle;
        let (hdr, _) = draw_opaque(&device, &queue, sys, field, false, 1);
        let pixels: Vec<[f32; 3]> = bytemuck::cast_slice::<u8, [u16; 4]>(&hdr)
            .iter()
            .take(count as usize)
            .map(|p| {
                assert_eq!(p[3], half::f16::ONE.to_bits(), "missing pixel");
                std::array::from_fn(|c| half::f16::from_bits(p[c]).to_f32())
            })
            .collect();
        pixels
    };
    let check = |pixels: &[[f32; 3]], dx: f32, what: &str| {
        let (a, b) = ([a[0] + dx, a[1], a[2]], [b[0] + dx, b[1], b[2]]);
        for (i, (p, got)) in points.iter().zip(pixels).enumerate() {
            let near = expected_push(*p, a, b, r);
            let far = expected_push(*p, outside.0, outside.1, outside.2);
            let want: [f32; 3] = std::array::from_fn(|c| near[c] + far[c]);
            for c in 0..3 {
                assert!(
                    (got[c] - want[c]).abs() < 2e-3,
                    "{what} sample {i} at {p:?}: {got:?}, expected {want:?}"
                );
            }
            if want == [0.0; 3] {
                assert_eq!(*got, [0.0; 3], "{what} sample {i}: outside or on the axis");
            }
        }
    };
    body(&mut field, 0.0);
    let first = render(&mut sys, &mut field, current);
    check(&first, 0.0, "current");
    assert!(first[9][0].abs() > 0.1, "inside samples moved");
    let top = first[points.iter().position(|p| *p == [10.0, 2.4, 0.25]).unwrap()];
    assert!(
        top[0] == 0.0 && (top[1] - 0.6).abs() < 2e-3,
        "pushed up over the top: {top:?}"
    );
    assert!(
        (first[points.len() - 1][0] - 0.5).abs() < 2e-3,
        "outside the window"
    );
    // The body steps 1.7 m east, across the edge of a 4 m tile at x = 12: last frame's list
    // gives last frame's push exactly, and the new push reaches the samples past the edge.
    body(&mut field, 1.7);
    let previous_push = render(&mut sys, &mut field, previous);
    assert_eq!(previous_push, first, "the previous list is last frame's");
    let moved = render(&mut sys, &mut field, current);
    check(&moved, 1.7, "moved");
    let past: Vec<_> = (0..points.len())
        .filter(|&i| (12.0..13.0).contains(&points[i][0]))
        .collect();
    assert_eq!(past.len(), 2);
    for i in past {
        assert_eq!(first[i], [0.0; 3]);
        assert!(
            moved[i][0] > 0.1,
            "sample {i} past the tile edge is pushed: {:?}",
            moved[i]
        );
    }
}
