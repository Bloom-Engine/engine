//! Tests for material_system: headless-GPU dispatch tests + the
//! translucent sort. Child module of material_system via #[path] —
//! the glob below re-exposes the parent's items to the inner mods.

#[allow(unused_imports)]
use super::*;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu;
    use crate::renderer::formats;
    use crate::renderer::types::Vertex3D;

    #[test]
    fn base_material_factors_reuse_reserved_lanes_without_growing() {
        assert_eq!(std::mem::size_of::<MaterialFactorsUniforms>(), 80);
        let mut factors = MaterialFactorsUniforms::default();
        assert_eq!(
            factors.layered_pbr_version(),
            crate::renderer::layered_pbr::MATERIAL_RECORD_VERSION
        );
        assert!(factors.layered_pbr_lobe_mask().is_empty());
        let metadata_bits = [
            factors.foliage_params[2].to_bits(),
            factors.foliage_params[3].to_bits(),
        ];
        factors.foliage_params[0] = 0.9;
        factors.foliage_params[1] = 0.1;
        assert_eq!(
            [
                factors.foliage_params[2].to_bits(),
                factors.foliage_params[3].to_bits(),
            ],
            metadata_bits,
        );
    }

    /// Headless wgpu device. See sibling helpers in `transient.rs` /
    /// `impulse_field.rs` — same fallback adapter pattern. Returns None
    /// (test skips gracefully) when no GPU is available.
    pub(super) fn try_create_device() -> Option<(gpu::Device, gpu::Queue)> {
        crate::test_device::found(
            "material_system_tests.rs: no device from try_create_device",
            try_create_device_or_none(),
        )
    }

    fn try_create_device_or_none() -> Option<(gpu::Device, gpu::Queue)> {
        let instance = gpu::Instance::new(gpu::InstanceDescriptor {
            backends: gpu::Backends::all(),
            ..crate::gpu_env::descriptor()
        });
        let adapter = pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions {
            power_preference: gpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: true,
        }))
        .ok()?;
        // The material ABI uses 5 bind groups (PerFrame, PerView,
        // PerMaterial, PerDraw, SceneInputs). downlevel_defaults caps
        // max_bind_groups at 4, which is fine on Metal (it silently
        // accepts more) but DX12 enforces it strictly — bump to 5 so
        // the user-material pipeline validates on every backend.
        // Also bump max_uniform_buffer_binding_size from 16KB to 64KB
        // for the JointMatrices UBO (1024 × mat4x4 = 64KB).
        let mut required_limits = gpu::Limits::downlevel_defaults();
        required_limits.max_bind_groups = 5;
        required_limits.max_uniform_buffer_binding_size = 64 << 10;
        // The scene and impulse render tests need more than the downlevel
        // 16 textures when local shadows are present. Limit tests inject 16.
        required_limits.max_sampled_textures_per_shader_stage =
            adapter.limits().max_sampled_textures_per_shader_stage;
        let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
            label: Some("material-test-device"),
            required_features: gpu::Features::empty(),
            required_limits,
            ..Default::default()
        }))
        .ok()?;
        Some((device, queue))
    }

    /// Minimal translucent (Bucket::Refractive) WGSL material. Writes
    /// a constant red+0.5α colour through the alpha-blended HDR target.
    /// Uses #include "material_abi.wgsl" so the same pipeline-layout
    /// / per-frame / per-view bindings are validated as production
    /// materials. Vertex stage transforms via `draw.mvp` so we can
    /// emit a fullscreen-ish triangle from any geometry.
    const TRANSLUCENT_WGSL: &str = r#"
#include "material_abi.wgsl"

struct VsOut {
  @builtin(position) clip_position: vec4<f32>,
};

@vertex
fn vs_main(in: VertexInput) -> VsOut {
  var out: VsOut;
  out.clip_position = draw.mvp * vec4<f32>(in.position, 1.0);
  return out;
}

@fragment
fn fs_main(_in: VsOut) -> TranslucentOut {
  var out: TranslucentOut;
  // Red, half alpha — alpha-blended onto whatever the load-op set.
  out.hdr = vec4<f32>(1.0, 0.0, 0.0, 0.5);
  return out;
}
"#;

    const REACTIVE_TRANSLUCENT_WGSL: &str = r#"
#include "material_abi.wgsl"

struct VsOut {
  @builtin(position) clip_position: vec4<f32>,
};

@vertex
fn vs_main(in: VertexInput) -> VsOut {
  var out: VsOut;
  out.clip_position = draw.mvp * vec4<f32>(in.position, 1.0);
  return out;
}

fn shade() -> vec4<f32> {
  return vec4<f32>(1.0, 0.0, 0.0, 0.5);
}

@fragment
fn fs_main(_in: VsOut) -> TranslucentOut {
  var out: TranslucentOut;
  out.hdr = shade();
  return out;
}

@fragment
fn fs_reactive(_in: VsOut) -> ReactiveTranslucentOut {
  var out: ReactiveTranslucentOut;
  out.hdr = shade();
  out.reactive = 0.5;
  return out;
}
"#;

    /// Create a tiny joint buffer so MaterialSystem::new is happy. The
    /// per_draw layout binds it at @binding(1); the test material
    /// doesn't read it but the bind group still has to validate.
    pub(super) fn make_joint_buffer(device: &gpu::Device) -> gpu::Buffer {
        device.create_buffer(&gpu::BufferDescriptor {
            label: Some("test_joint_buffer"),
            // 1024 mat4s × 64 B = 64 KiB. Same size as production.
            size: 65536,
            usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Build a single fullscreen triangle covering NDC: three vertices
    /// at (-1,-1), (3,-1), (-1,3). The pipeline's MVP starts as
    /// identity (we override it below) so the triangle covers the
    /// whole viewport.
    pub(super) fn make_fullscreen_tri(
        device: &gpu::Device,
        queue: &gpu::Queue,
    ) -> (gpu::Buffer, crate::renderer::IndexBuffer, u32) {
        let mut verts: [Vertex3D; 3] = [Vertex3D::default(); 3];
        verts[0].position = [-1.0, -1.0, 0.5];
        verts[1].position = [3.0, -1.0, 0.5];
        verts[2].position = [-1.0, 3.0, 0.5];
        // The MaterialPipeline's depth-stencil uses Less; the load-op
        // for a translucent pass clears to 1.0 (far) by default in
        // production but in this test we use a depth attachment with
        // the CLEAR op and clear value 1.0, so anything < 1.0 passes.
        let vb = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("test_tri_vb"),
            size: std::mem::size_of_val(&verts) as u64,
            usage: gpu::BufferUsages::VERTEX | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&vb, 0, bytemuck::cast_slice(&verts));
        let indices: [u32; 3] = [0, 1, 2];
        let ib = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("test_tri_ib"),
            size: std::mem::size_of_val(&indices) as u64,
            usage: gpu::BufferUsages::INDEX | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&ib, 0, bytemuck::cast_slice(&indices));
        (vb, crate::renderer::IndexBuffer::wide(ib), 3)
    }

    /// More draws than the per-draw pool starts with: every draw still reads
    /// its own uniforms. Draw `i` covers the pixels from column `i` on in its
    /// own tint, so column `i` ends up in the tint of draw `i`.
    #[test]
    fn every_draw_reads_its_own_slot_of_the_pool() {
        const DRAWS: u32 = 100;
        let Some((device, queue)) = try_create_device() else {
            return;
        };
        let joint_buf = make_joint_buffer(&device);
        let mut sys = MaterialSystem::new(&device, &queue, &joint_buf);
        let handle = sys
            .compile(
                &device,
                &TRANSLUCENT_WGSL.replace("vec4<f32>(1.0, 0.0, 0.0, 0.5)", "draw.model_tint"),
                FragmentProfile::Translucent,
                Bucket::Transparent,
                false,
                false,
                gpu::TextureFormat::Rgba16Float,
                gpu::TextureFormat::Rg8Unorm,
                gpu::TextureFormat::Rg16Float,
                gpu::TextureFormat::Rgba8Unorm,
                formats::DEPTH_FORMAT,
            )
            .expect("material compiles");
        sys.update_frame_uniforms(
            &device,
            &queue,
            &bytemuck::Zeroable::zeroed(),
            &bytemuck::Zeroable::zeroed(),
        );
        let (vb, ib, icount) = make_fullscreen_tri(&device, &queue);

        let size = gpu::Extent3d {
            width: DRAWS,
            height: 1,
            depth_or_array_layers: 1,
        };
        let target = |format, usage| {
            device.create_texture(&gpu::TextureDescriptor {
                label: Some("per_draw_pool_target"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: gpu::TextureDimension::D2,
                format,
                usage: gpu::TextureUsages::RENDER_ATTACHMENT | usage,
                view_formats: &[],
            })
        };
        let hdr = target(
            gpu::TextureFormat::Rgba16Float,
            gpu::TextureUsages::COPY_SRC,
        );
        let depth = target(formats::DEPTH_FORMAT, gpu::TextureUsages::empty());

        // The second frame reuses the slots with other values.
        for frame in 0..2u32 {
            sys.reset_draw_slot(crate::renderer::IDENTITY_MAT4);
            sys.commands.clear();
            sys.translucent_commands.clear();
            let tint = |i: u32| (1 + i + frame * DRAWS) as f32 / 256.0;
            for i in 0..DRAWS {
                let mut mvp = crate::renderer::IDENTITY_MAT4;
                mvp[3][0] = 2.0 * i as f32 / DRAWS as f32;
                sys.submit_draw(
                    &device,
                    &joint_buf,
                    handle,
                    1,
                    0,
                    mvp,
                    mvp,
                    mvp,
                    [tint(i), 0.0, 0.0, 1.0],
                    [0; 4],
                );
            }
            sys.flush_per_draw(&queue);

            let mut encoder = device.create_command_encoder(&Default::default());
            let hdr_view = hdr.create_view(&Default::default());
            let depth_view = depth.create_view(&Default::default());
            {
                let mut pass = encoder.begin_render(&gpu::RenderTargets {
                    label: Some("per_draw_pool_pass"),
                    color: &[Some(gpu::ColorTarget::new(
                        &hdr_view,
                        gpu::LoadOp::Clear(gpu::Color::BLACK),
                        gpu::StoreOp::Store,
                    ))],
                    depth: Some(gpu::DepthTarget::new(
                        &depth_view,
                        gpu::LoadOp::Clear(1.0),
                        gpu::StoreOp::Store,
                    )),
                    timestamps: None,
                });
                sys.dispatch_translucent(&mut pass, |_, _| {
                    Some(crate::renderer::MeshDrawRef {
                        vertex: &vb,
                        index: &ib,
                        first_index: 0,
                        index_count: icount,
                        base_vertex: 0,
                        layout: crate::renderer::VertexLayout::Full96,
                    })
                });
            }
            let staging = device.create_buffer(&gpu::BufferDescriptor {
                label: Some("per_draw_pool_readback"),
                size: 1024,
                usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            encoder.copy_texture_to_buffer(
                hdr.as_image_copy(),
                gpu::TexelCopyBufferInfo {
                    buffer: &staging,
                    layout: gpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(1024),
                        rows_per_image: Some(1),
                    },
                },
                size,
            );
            queue.submit(std::iter::once(encoder.finish()));
            staging.slice(..).map_async(gpu::MapMode::Read, |_| {});
            let _ = device.poll(gpu::PollType::wait_indefinitely());
            let data = staging.slice(..).get_mapped_range();
            let texels: &[u16] = bytemuck::cast_slice(&data);
            for i in 0..DRAWS {
                let red = f16_to_f32(texels[i as usize * 4]);
                assert_eq!(red, tint(i), "frame {frame}, draw {i}");
            }
        }
        let pool = sys.per_draw_pool.as_ref().unwrap().size();
        assert_eq!(pool, 128 * 256, "the pool grew once, from 64 slots");
    }

    /// EN-006 — translucent dispatch path. Compiles a refractive
    /// material via `MaterialSystem::compile`, submits one draw,
    /// dispatches into a 64×64 Rgba16Float HDR render target via
    /// `dispatch_translucent`, then reads back the HDR and verifies
    /// the alpha-blended red shows through the cyan background.
    ///
    /// This is the scoped-down version of the acceptance scenario:
    /// it exercises the dispatch site and pipeline-layout / blend-state
    /// wiring without standing up the full `Renderer` (which requires
    /// a surface and ~30 other resources). What this DOES cover:
    ///   - MaterialSystem::compile against a refractive WGSL source
    ///   - dispatch_translucent's pipeline / bind-group binding loop
    ///   - alpha blending via the translucent target's BlendState
    ///   - the per-draw / per-view / per-frame UBO writes
    /// What it does NOT cover:
    ///   - The scene-color snapshot (test material has reads_scene=false
    ///     so group 4 doesn't bind; the e2e copy_texture_to_texture
    ///     before this dispatch is exercised by the depth-snapshot test
    ///     in transient.rs).
    ///   - Sort order across multiple translucent draws (single-draw test).
    /// Skipped on adapters where `try_create_device` returns None.
    #[test]
    fn dispatch_translucent_alpha_blends_into_hdr() {
        let Some((device, queue)) = try_create_device() else {
            return;
        };
        let joint_buf = make_joint_buffer(&device);
        let mut sys = MaterialSystem::new(&device, &queue, &joint_buf);

        // Compile a refractive (translucent) material. Use the engine's
        // production format constants so the pipeline matches what
        // Renderer::new would have produced.
        let handle = sys
            .compile(
                &device,
                TRANSLUCENT_WGSL,
                FragmentProfile::Translucent,
                Bucket::Transparent,
                false,                           // reads_scene
                false,                           // wants_instancing
                gpu::TextureFormat::Rgba16Float, // hdr_format
                gpu::TextureFormat::Rg8Unorm,    // material_format (unused in translucent)
                gpu::TextureFormat::Rg16Float,   // velocity_format (unused)
                gpu::TextureFormat::Rgba8Unorm,  // albedo_format (unused)
                formats::DEPTH_FORMAT,
            )
            .expect("translucent material compiles");
        assert!(handle != 0, "compile returns a 1-based handle");

        // Frame uniforms — zeros are fine for a constant-colour shader.
        let pf = PerFrameUniforms {
            time: 0.0,
            delta_time: 0.0,
            frame_index: 0,
            _pad0: 0,
            screen_resolution: [64.0, 64.0],
            render_resolution: [64.0, 64.0],
            taa_jitter: [0.0; 2],
            weather: [-1.0, 0.0],
            wind: [0.0; 4],
            cloud: [0.0; 4],
        };
        let pv = bytemuck::Zeroable::zeroed();
        sys.update_frame_uniforms(&device, &queue, &pf, &pv);
        sys.reset_draw_slot(crate::renderer::IDENTITY_MAT4);

        // MVP = identity so the fullscreen tri stays in NDC.
        let identity = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let (vb, ib, icount) = make_fullscreen_tri(&device, &queue);

        sys.submit_draw(
            &device, &joint_buf, handle, /* mesh_handle */ 1, /* mesh_idx */ 0, identity,
            identity, identity, [1.0; 4], [0; 4],
        );
        sys.flush_per_draw(&queue);
        assert_eq!(
            sys.translucent_commands.len(),
            1,
            "draw queued in translucent bucket"
        );

        // Build the HDR + depth render targets for the dispatch.
        let (rt_w, rt_h) = (64u32, 64u32);
        let hdr_rt = device.create_texture(&gpu::TextureDescriptor {
            label: Some("test_hdr_rt"),
            size: gpu::Extent3d {
                width: rt_w,
                height: rt_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: gpu::TextureFormat::Rgba16Float,
            usage: gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let hdr_view = hdr_rt.create_view(&Default::default());
        let depth_rt = device.create_texture(&gpu::TextureDescriptor {
            label: Some("test_depth_rt"),
            size: gpu::Extent3d {
                width: rt_w,
                height: rt_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: formats::DEPTH_FORMAT,
            usage: gpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_rt.create_view(&Default::default());

        // Pre-clear HDR to opaque cyan so we can detect alpha-blended red:
        // (1, 0, 0, 0.5) over (0, 1, 1, 1) → (0.5, 0.5, 0.5, 1.0).
        let bg_color = gpu::Color {
            r: 0.0,
            g: 1.0,
            b: 1.0,
            a: 1.0,
        };
        let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor {
            label: Some("test_translucent_encoder"),
        });
        {
            // Clear HDR + depth in one pass.
            let _clear = encoder.begin_render(&gpu::RenderTargets {
                label: Some("test_clear_pass"),
                color: &[Some(gpu::ColorTarget::new(
                    &hdr_view,
                    gpu::LoadOp::Clear(bg_color),
                    gpu::StoreOp::Store,
                ))],
                depth: Some(gpu::DepthTarget::new(
                    &depth_view,
                    gpu::LoadOp::Clear(1.0),
                    gpu::StoreOp::Store,
                )),
                timestamps: None,
            });
        }
        // Translucent dispatch — Load (don't clear) HDR; depth read-only.
        {
            let mut pass = encoder.begin_render(&gpu::RenderTargets {
                label: Some("test_translucent_pass"),
                color: &[Some(gpu::ColorTarget::new(
                    &hdr_view,
                    gpu::LoadOp::Load,
                    gpu::StoreOp::Store,
                ))],
                depth: Some(gpu::DepthTarget::new(
                    &depth_view,
                    gpu::LoadOp::Load,
                    gpu::StoreOp::Store,
                )),
                timestamps: None,
            });
            sys.dispatch_translucent(&mut pass, |mh, _idx| {
                if mh == 1 {
                    Some(crate::renderer::MeshDrawRef {
                        vertex: &vb,
                        index: &ib,
                        first_index: 0,
                        index_count: icount,
                        base_vertex: 0,
                        layout: crate::renderer::VertexLayout::Full96,
                    })
                } else {
                    None
                }
            });
        }

        // Read back the HDR target (Rgba16Float = 8 B / texel).
        let bpr_unpadded = rt_w * 8;
        let bpr = (bpr_unpadded + 255) & !255;
        let buf_size = (bpr * rt_h) as u64;
        let staging = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("test_hdr_staging"),
            size: buf_size,
            usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            gpu::TexelCopyTextureInfo {
                texture: &hdr_rt,
                mip_level: 0,
                origin: gpu::Origin3d::ZERO,
                aspect: gpu::TextureAspect::All,
            },
            gpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: gpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bpr),
                    rows_per_image: Some(rt_h),
                },
            },
            gpu::Extent3d {
                width: rt_w,
                height: rt_h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(std::iter::once(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(gpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(gpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv().expect("map sender").expect("map failed");
        let data = slice.get_mapped_range();

        // Sample the centre texel. Rgba16Float = 4 × half = 8 bytes.
        // Use half::f16 via bytemuck cast through u16 then manual decode.
        let cx = rt_w / 2;
        let cy = rt_h / 2;
        let row_start = (cy * bpr) as usize;
        let texel_start = row_start + (cx as usize) * 8;
        let halfs: [u16; 4] = [
            u16::from_le_bytes([data[texel_start], data[texel_start + 1]]),
            u16::from_le_bytes([data[texel_start + 2], data[texel_start + 3]]),
            u16::from_le_bytes([data[texel_start + 4], data[texel_start + 5]]),
            u16::from_le_bytes([data[texel_start + 6], data[texel_start + 7]]),
        ];
        drop(data);
        staging.unmap();

        let r = f16_to_f32(halfs[0]);
        let g = f16_to_f32(halfs[1]);
        let b = f16_to_f32(halfs[2]);
        let _a = f16_to_f32(halfs[3]);

        // Expected SrcAlpha/OneMinusSrcAlpha blend:
        //   src = (1, 0, 0, 0.5)
        //   dst = (0, 1, 1, 1)
        //   out.rgb = src.rgb * src.a + dst.rgb * (1 - src.a)
        //           = (0.5, 0.5, 0.5)
        // Allow 1/256 tolerance for half-precision round-trip.
        let eps = 0.02;
        assert!((r - 0.5).abs() < eps, "red channel = {} (expected ~0.5)", r);
        assert!(
            (g - 0.5).abs() < eps,
            "green channel = {} (expected ~0.5)",
            g
        );
        assert!(
            (b - 0.5).abs() < eps,
            "blue channel = {} (expected ~0.5)",
            b
        );
    }

    #[test]
    fn reactive_custom_siblings_are_lazy_and_only_opt_in_writes_coverage() {
        let Some((device, queue)) = try_create_device() else {
            return;
        };
        let joint_buf = make_joint_buffer(&device);
        let mut sys = MaterialSystem::new(&device, &queue, &joint_buf);
        let handle = sys
            .compile(
                &device,
                TRANSLUCENT_WGSL,
                FragmentProfile::Translucent,
                Bucket::Transparent,
                false,
                false,
                gpu::TextureFormat::Rgba16Float,
                gpu::TextureFormat::Rg8Unorm,
                gpu::TextureFormat::Rg16Float,
                gpu::TextureFormat::Rgba8Unorm,
                formats::DEPTH_FORMAT,
            )
            .expect("translucent material compiles");
        let reactive_handle = sys
            .compile(
                &device,
                REACTIVE_TRANSLUCENT_WGSL,
                FragmentProfile::Translucent,
                Bucket::Transparent,
                false,
                false,
                gpu::TextureFormat::Rgba16Float,
                gpu::TextureFormat::Rg8Unorm,
                gpu::TextureFormat::Rg16Float,
                gpu::TextureFormat::Rgba8Unorm,
                formats::DEPTH_FORMAT,
            )
            .expect("reactive translucent material compiles");
        assert_eq!(
            sys.reactive_translucent_pipeline_count(),
            0,
            "ordinary material compilation must not eagerly create the sibling"
        );
        assert_eq!(sys.pipeline_creation_count, 2);

        let pf = PerFrameUniforms {
            time: 0.0,
            delta_time: 0.0,
            frame_index: 0,
            _pad0: 0,
            screen_resolution: [8.0, 8.0],
            render_resolution: [8.0, 8.0],
            taa_jitter: [0.0; 2],
            weather: [-1.0, 0.0],
            wind: [0.0; 4],
            cloud: [0.0; 4],
        };
        let pv = bytemuck::Zeroable::zeroed();
        sys.update_frame_uniforms(&device, &queue, &pf, &pv);
        sys.reset_draw_slot(crate::renderer::IDENTITY_MAT4);
        let identity = crate::renderer::IDENTITY_MAT4;
        let (vertex, index, index_count) = make_fullscreen_tri(&device, &queue);
        sys.submit_draw(
            &device, &joint_buf, handle, 1, 0, identity, identity, identity, [1.0; 4], [0; 4],
        );
        sys.submit_draw(
            &device,
            &joint_buf,
            reactive_handle,
            1,
            0,
            identity,
            identity,
            identity,
            [1.0; 4],
            [0; 4],
        );
        sys.flush_per_draw(&queue);
        assert!(sys.has_temporal_reactive_commands());

        let validation_scope = device.push_error_scope(gpu::ErrorFilter::Validation);
        sys.ensure_translucent_reactive_pipelines();
        assert_eq!(sys.reactive_translucent_pipeline_count(), 2);
        assert_eq!(sys.pipeline_creation_count, 4);
        sys.ensure_translucent_reactive_pipelines();
        assert_eq!(
            sys.pipeline_creation_count, 4,
            "cached reactive material pipeline must not count twice"
        );

        let extent = gpu::Extent3d {
            width: 8,
            height: 8,
            depth_or_array_layers: 1,
        };
        let hdr = device.create_texture(&gpu::TextureDescriptor {
            label: Some("reactive_custom_hdr"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: gpu::TextureFormat::Rgba16Float,
            usage: gpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let coverage = device.create_texture(&gpu::TextureDescriptor {
            label: Some("reactive_custom_coverage"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: gpu::TextureFormat::R8Unorm,
            usage: gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let depth = device.create_texture(&gpu::TextureDescriptor {
            label: Some("reactive_custom_depth"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: formats::DEPTH_FORMAT,
            usage: gpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let hdr_view = hdr.create_view(&Default::default());
        let coverage_view = coverage.create_view(&Default::default());
        let depth_view = depth.create_view(&Default::default());
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render(&gpu::RenderTargets {
                label: Some("reactive_custom_two_attachment_pass"),
                color: &[
                    Some(gpu::ColorTarget::new(
                        &hdr_view,
                        gpu::LoadOp::Clear(gpu::Color::BLACK),
                        gpu::StoreOp::Store,
                    )),
                    Some(gpu::ColorTarget::new(
                        &coverage_view,
                        gpu::LoadOp::Clear(gpu::Color {
                            r: 0.25,
                            g: 0.0,
                            b: 0.0,
                            a: 0.0,
                        }),
                        gpu::StoreOp::Store,
                    )),
                ],
                depth: Some(gpu::DepthTarget::new(
                    &depth_view,
                    gpu::LoadOp::Clear(1.0),
                    gpu::StoreOp::Store,
                )),
                timestamps: None,
            });
            for command in &sys.translucent_commands {
                assert!(sys.dispatch_translucent_command(
                    &mut pass,
                    command,
                    crate::renderer::MeshDrawRef {
                        vertex: &vertex,
                        index: &index,
                        first_index: 0,
                        index_count,
                        base_vertex: 0,
                        layout: crate::renderer::VertexLayout::Full96,
                    },
                    true,
                    true,
                ));
            }
        }
        let readback = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("reactive_custom_coverage_readback"),
            size: 256 * 8,
            usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            gpu::TexelCopyTextureInfo {
                texture: &coverage,
                mip_level: 0,
                origin: gpu::Origin3d::ZERO,
                aspect: gpu::TextureAspect::All,
            },
            gpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: gpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: Some(8),
                },
            },
            extent,
        );
        queue.submit(std::iter::once(encoder.finish()));
        let validation = pollster::block_on(validation_scope.pop());
        assert!(
            validation.is_none(),
            "attachment-compatible sibling failed validation: {validation:?}"
        );

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(gpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        let _ = device.poll(gpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv().expect("map sender").expect("map failed");
        let bytes = slice.get_mapped_range();
        let coverage_byte = bytes[4 * 256 + 4];
        drop(bytes);
        readback.unmap();
        assert!(
            (158..=160).contains(&coverage_byte),
            "ordinary coverage must stay untouched and opt-in 0.5 coverage must union over 0.25: \
             {coverage_byte}"
        );
    }

    /// What the prewarm threads get, and that a draw after them makes nothing.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn reactive_custom_siblings_are_made_ahead_once() {
        // Past libtest, which keeps the prints of a test that passes.
        let say = |line: &str| {
            use std::io::Write;
            let _ = writeln!(std::io::stderr(), "siblings made ahead: {line}");
        };
        let Some((device, queue)) = try_create_device() else {
            say("skipped, no GPU device");
            return;
        };
        let joint_buf = make_joint_buffer(&device);
        let mut sys = MaterialSystem::new(&device, &queue, &joint_buf);
        let compile = |sys: &mut MaterialSystem, source: &str| {
            sys.compile(
                &device,
                source,
                FragmentProfile::Translucent,
                Bucket::Transparent,
                false,
                false,
                gpu::TextureFormat::Rgba16Float,
                gpu::TextureFormat::Rg8Unorm,
                gpu::TextureFormat::Rg16Float,
                gpu::TextureFormat::Rgba8Unorm,
                formats::DEPTH_FORMAT,
            )
        };
        let submit = |sys: &mut MaterialSystem, handle: MaterialHandle| {
            let m = crate::renderer::IDENTITY_MAT4;
            sys.submit_draw(&device, &joint_buf, handle, 1, 0, m, m, m, [1.0; 4], [0; 4]);
        };
        let on_a_thread = |handles: Vec<crate::renderer::lazy_pipeline::WarmHandle>| {
            std::thread::spawn(move || {
                for handle in &handles {
                    handle.build();
                    assert!(handle.is_built());
                }
            })
            .join()
            .expect("the siblings compile");
        };

        let plain = compile(&mut sys, TRANSLUCENT_WGSL).expect("the plain material");
        assert!(
            sys.reactive_to_warm().is_empty(),
            "no reactive frame is to be expected yet"
        );
        let glow = compile(&mut sys, REACTIVE_TRANSLUCENT_WGSL).expect("the reactive material");
        let handles = sys.reactive_to_warm();
        assert_eq!(handles.len(), 2, "the plain one shares its frames");
        assert!(sys.reactive_to_warm().is_empty(), "each is handed out once");
        on_a_thread(handles);
        assert_eq!(sys.reactive_translucent_pipeline_count(), 2);

        sys.reset_draw_slot(crate::renderer::IDENTITY_MAT4);
        submit(&mut sys, plain);
        submit(&mut sys, glow);
        let before = sys.pipeline_creation_count;
        sys.ensure_translucent_reactive_pipelines();
        assert_eq!(sys.pipeline_creation_count, before, "the draws make none");

        // Off and on again: a new sibling each time, for the threads as well.
        for muted in [true, false] {
            let index = glow as usize - 1;
            let material = sys.pipelines[index].as_mut().expect("the reactive one");
            material.set_reactive_muted(muted);
            assert_eq!(material.writes_coverage(), !muted);
            assert!(!material.reactive_pipeline_built());
            // (as after a reactive frame: a muted one alone is no reason to expect any)
            sys.reactive_frame_seen = true;
            let handles = sys.reactive_to_warm();
            assert_eq!(handles.len(), 1, "muted {muted}");
            if muted {
                // A draw that comes first makes it, and is counted.
                sys.ensure_translucent_reactive_pipelines();
                assert_eq!(sys.pipeline_creation_count, before + 1);
            }
            on_a_thread(handles);
            sys.ensure_translucent_reactive_pipelines();
            assert_eq!(sys.pipeline_creation_count, before + 1);
        }

        // A material that poses its mesh: also what skinned meshes are drawn with.
        sys.centers_enabled = true;
        let posed = REACTIVE_TRANSLUCENT_WGSL.replace(
            "draw.mvp * vec4<f32>(in.position, 1.0)",
            "view.view_proj * world_position_from_skinned(in.position, in, true)",
        );
        assert_ne!(posed, REACTIVE_TRANSLUCENT_WGSL);
        match compile(&mut sys, &posed) {
            Ok(posed) => {
                let handles = sys.reactive_to_warm();
                assert_eq!(handles.len(), 1);
                on_a_thread(handles);
                let material = sys.pipelines[posed as usize - 1].as_ref();
                let pair = material.and_then(|m| m.reactive_pipeline());
                assert!(pair.expect("made").skinned_built(true));
                say("ran, with a material that poses its mesh");
            }
            Err(MaterialCompileError::ResourceLimit(why)) => {
                say(&format!("ran, but not for a posed mesh: {why}"));
            }
            Err(other) => panic!("the posed material: {other:?}"),
        }
    }

    /// IEEE-754 binary16 → binary32. We don't pull in the `half` crate
    /// for a single readback; the manual decode is short and exact for
    /// the values this test produces (no NaN / Inf / subnormal cases).
    fn f16_to_f32(bits: u16) -> f32 {
        let sign = (bits >> 15) & 0x1;
        let exp = (bits >> 10) & 0x1f;
        let frac = bits & 0x3ff;
        if exp == 0 {
            if frac == 0 {
                return if sign == 1 { -0.0 } else { 0.0 };
            }
            // Subnormal — not expected in this test; decode for completeness.
            let f = (frac as f32) / 1024.0 * (2.0f32).powi(-14);
            return if sign == 1 { -f } else { f };
        }
        if exp == 0x1f {
            return f32::NAN; // Inf or NaN — unexpected in this test.
        }
        let f = (1.0 + (frac as f32) / 1024.0) * (2.0f32).powi(exp as i32 - 15);
        if sign == 1 {
            -f
        } else {
            f
        }
    }

    /// Samples layer 0 of the albedo texture array and writes it straight out.
    /// If the array is bound, this is the array's colour; if the stub is bound,
    /// it is the stub's.
    const ARRAY_SAMPLING_WGSL: &str = r#"
#include "material_abi.wgsl"

struct VsOut {
  @builtin(position) clip_position: vec4<f32>,
};

@vertex
fn vs_main(in: VertexInput) -> VsOut {
  var out: VsOut;
  out.clip_position = draw.mvp * vec4<f32>(in.position, 1.0);
  return out;
}

@fragment
fn fs_main(_in: VsOut) -> TranslucentOut {
  var out: TranslucentOut;
  let c = textureSampleLevel(albedo_array, albedo_array_samp, vec2<f32>(0.5, 0.5), 0, 0.0);
  out.hdr = vec4<f32>(c.rgb, 1.0);
  return out;
}
"#;

    #[test]
    fn a_texture_array_keeps_its_first_sixteen_layers() {
        let Some((device, queue)) = try_create_device() else {
            return;
        };
        let joint_buf = make_joint_buffer(&device);
        let mut sys = MaterialSystem::new(&device, &queue, &joint_buf);
        let texel = [255u8; 4];
        for (passed, kept) in [(16, 16), (17, 16)] {
            let layers = vec![(&texel[..], 1, 1); passed];
            let array = sys.create_texture_array_ex(&device, &queue, &layers, 1, 1);
            assert!(array != 0, "{passed} layers");
            let array = sys.texture_arrays[array as usize - 1].as_ref().unwrap();
            assert_eq!(array.layer_count, kept, "{passed} layers");
        }
    }

    /// EN-014 regression, end-to-end.
    ///
    /// `set_user_params` used to rebuild the per-material bind group with the
    /// 1×1 stub array HARDCODED on bindings 14/15/16, so this sequence —
    ///
    ///     set_material_texture_array(m, ALBEDO, arr);   // link the art
    ///     set_material_params(m, [...]);                // ...and silently lose it
    ///
    /// — left the material sampling the stub. Nothing errored, no validation
    /// complained; the pixels just never appeared. It cost an afternoon in the
    /// VFX round, with particles and decals both simulating perfectly and
    /// rendering nothing.
    ///
    /// Asserting the *link* survives is not enough (it always did — it was the
    /// bind group that lost it), so this renders a quad that samples the array
    /// and reads the pixel back. Green means the array is bound; the stub is
    /// not green.
    #[test]
    fn set_user_params_preserves_a_linked_texture_array() {
        let Some((device, queue)) = try_create_device() else {
            return;
        };
        let joint_buf = make_joint_buffer(&device);
        let mut sys = MaterialSystem::new(&device, &queue, &joint_buf);

        let handle = sys
            .compile(
                &device,
                ARRAY_SAMPLING_WGSL,
                FragmentProfile::Translucent,
                Bucket::Transparent,
                false,
                false,
                gpu::TextureFormat::Rgba16Float,
                gpu::TextureFormat::Rg8Unorm,
                gpu::TextureFormat::Rg16Float,
                gpu::TextureFormat::Rgba8Unorm,
                formats::DEPTH_FORMAT,
            )
            .expect("array-sampling material compiles");

        // One 2×2 layer of pure green (linear Rgba8 → format code 1).
        let px: [u8; 2 * 2 * 4] = [
            0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255,
        ];
        let arr = sys.create_texture_array_ex(&device, &queue, &[(&px[..], 2, 2)], 1, 1);
        assert!(arr != 0, "texture array allocates");

        // Link the array, THEN set params — the order that used to break.
        // (Clone the stub probe view: set_material_texture_array borrows `sys`
        // mutably and would otherwise conflict with holding a & into it.)
        let probe_view = sys.default_black_view.clone();
        sys.set_material_texture_array(&device, handle, 0, arr, &probe_view);
        sys.set_user_params(&device, &queue, handle, &[0u8; 16])
            .expect("params set");

        // Render it.
        let pf = PerFrameUniforms {
            time: 0.0,
            delta_time: 0.0,
            frame_index: 0,
            _pad0: 0,
            screen_resolution: [64.0, 64.0],
            render_resolution: [64.0, 64.0],
            taa_jitter: [0.0; 2],
            weather: [-1.0, 0.0],
            wind: [0.0; 4],
            cloud: [0.0; 4],
        };
        let pv = bytemuck::Zeroable::zeroed();
        sys.update_frame_uniforms(&device, &queue, &pf, &pv);
        sys.reset_draw_slot(crate::renderer::IDENTITY_MAT4);

        let identity = crate::renderer::IDENTITY_MAT4;
        let (vb, ib, icount) = make_fullscreen_tri(&device, &queue);
        sys.submit_draw(
            &device, &joint_buf, handle, 1, 0, identity, identity, identity, [1.0; 4], [0; 4],
        );
        sys.flush_per_draw(&queue);

        let (rt_w, rt_h) = (64u32, 64u32);
        let hdr_rt = device.create_texture(&gpu::TextureDescriptor {
            label: Some("test_arr_hdr"),
            size: gpu::Extent3d {
                width: rt_w,
                height: rt_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: gpu::TextureFormat::Rgba16Float,
            usage: gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let hdr_view = hdr_rt.create_view(&Default::default());
        let depth_rt = device.create_texture(&gpu::TextureDescriptor {
            label: Some("test_arr_depth"),
            size: gpu::Extent3d {
                width: rt_w,
                height: rt_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: formats::DEPTH_FORMAT,
            usage: gpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_rt.create_view(&Default::default());

        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render(&gpu::RenderTargets {
                label: Some("test_arr_pass"),
                color: &[Some(gpu::ColorTarget::new(
                    &hdr_view,
                    // Clear to RED: if the draw never lands, or the stub
                    // (white/black) is sampled, the assert below fails loudly
                    // instead of accidentally passing.
                    gpu::LoadOp::Clear(gpu::Color {
                        r: 1.0,
                        g: 0.0,
                        b: 0.0,
                        a: 1.0,
                    }),
                    gpu::StoreOp::Store,
                ))],
                depth: Some(gpu::DepthTarget::new(
                    &depth_view,
                    gpu::LoadOp::Clear(1.0),
                    gpu::StoreOp::Store,
                )),
                timestamps: None,
            });
            sys.dispatch_translucent(&mut pass, |mh, _idx| {
                if mh == 1 {
                    Some(crate::renderer::MeshDrawRef {
                        vertex: &vb,
                        index: &ib,
                        first_index: 0,
                        index_count: icount,
                        base_vertex: 0,
                        layout: crate::renderer::VertexLayout::Full96,
                    })
                } else {
                    None
                }
            });
        }

        let bpr = ((rt_w * 8) + 255) & !255;
        let staging = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("test_arr_staging"),
            size: (bpr * rt_h) as u64,
            usage: gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            gpu::TexelCopyTextureInfo {
                texture: &hdr_rt,
                mip_level: 0,
                origin: gpu::Origin3d::ZERO,
                aspect: gpu::TextureAspect::All,
            },
            gpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: gpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bpr),
                    rows_per_image: Some(rt_h),
                },
            },
            gpu::Extent3d {
                width: rt_w,
                height: rt_h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(std::iter::once(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(gpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(gpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv().expect("map sender").expect("map failed");
        let data = slice.get_mapped_range();

        let texel = ((rt_h / 2) * bpr) as usize + ((rt_w / 2) as usize) * 8;
        let r = f16_to_f32(u16::from_le_bytes([data[texel], data[texel + 1]]));
        let g = f16_to_f32(u16::from_le_bytes([data[texel + 2], data[texel + 3]]));
        drop(data);
        staging.unmap();

        assert!(
            g > 0.9 && r < 0.1,
            "material sampled the stub array, not the linked one \
             (expected green, got r={r:.2} g={g:.2}) — set_user_params clobbered \
             the texture-array binding",
        );
    }
}

#[cfg(test)]
#[path = "impulse_material_tests.rs"]
mod impulse_material_tests;

#[cfg(test)]
mod translucent_sort_tests {
    use super::*;

    fn cmd(material: MaterialHandle, view_depth: f32) -> MaterialDrawCommand {
        MaterialDrawCommand {
            skin: None,
            material,
            mesh_handle: 0,
            mesh_idx: 0,
            draw_slot: 0,
            view_depth,
            instance: None,
            // Identity — the sort under test only reads view_depth.
            model: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            local_cast: true,
        }
    }

    #[test]
    fn sorts_back_to_front_keeping_equal_depth_submission_order() {
        let mut ms_cmds = vec![
            cmd(1, 5.0),
            cmd(2, 20.0),
            cmd(3, 10.0),
            cmd(4, 10.0), // same depth as material 3 — must stay after it
            cmd(5, 1.0),
        ];
        // exercise the same comparator sort_translucent uses
        ms_cmds.sort_by(|a, b| b.view_depth.total_cmp(&a.view_depth));
        let order: Vec<MaterialHandle> = ms_cmds.iter().map(|c| c.material).collect();
        assert_eq!(order, vec![2, 3, 4, 1, 5]);
    }
}
