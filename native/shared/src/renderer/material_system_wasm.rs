//! wasm32-only material bind-group helpers, split out of
//! `material_system.rs` to keep that file under the 2000-line policy (the
//! same reason `material_system_tests.rs` is a `#[path]` child). The whole
//! module is gated `#[cfg(fold_scene_inputs)]` at its declaration in
//! `renderer/mod.rs`, so nothing here compiles on native.

use crate::gpu;

/// EN-063 — wasm32-only per_frame bind group builder: the PerFrame UBO
/// at binding 0 plus the seven folded SceneInputs resources at
/// `WASM_SCENE_INPUTS_BASE..+6` (order and types mirror
/// `update_scene_inputs` / `create_scene_inputs_layout` exactly). The
/// single creation path for every bind group made against the wasm32
/// `abi_per_frame` layout — that layout requires all eight entries.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_per_frame_bg_wasm(
    device: &gpu::Device,
    layout: &gpu::BindGroupLayout,
    per_frame_buffer: &gpu::FrameBuffer<super::material_system::PerFrameUniforms>,
    scene_color_view: &gpu::TextureView,
    scene_color_samp: &gpu::Sampler,
    scene_depth_view: &gpu::TextureView,
    scene_depth_samp: &gpu::Sampler,
    impulse_view: &gpu::TextureView,
    impulse_samp: &gpu::Sampler,
    motion_vectors_view: &gpu::TextureView,
) -> gpu::BindGroup {
    use super::material_pipeline::WASM_SCENE_INPUTS_BASE as B;
    device.create_bind_group(&gpu::BindGroupDescriptor {
        label: Some("material_per_frame_bg"),
        layout,
        entries: &[
            gpu::BindGroupEntry {
                binding: 0,
                resource: per_frame_buffer.as_entire_binding(),
            },
            gpu::BindGroupEntry {
                binding: B,
                resource: gpu::BindingResource::TextureView(scene_color_view),
            },
            gpu::BindGroupEntry {
                binding: B + 1,
                resource: gpu::BindingResource::Sampler(scene_color_samp),
            },
            gpu::BindGroupEntry {
                binding: B + 2,
                resource: gpu::BindingResource::TextureView(scene_depth_view),
            },
            gpu::BindGroupEntry {
                binding: B + 3,
                resource: gpu::BindingResource::Sampler(scene_depth_samp),
            },
            gpu::BindGroupEntry {
                binding: B + 4,
                resource: gpu::BindingResource::TextureView(impulse_view),
            },
            gpu::BindGroupEntry {
                binding: B + 5,
                resource: gpu::BindingResource::Sampler(impulse_samp),
            },
            gpu::BindGroupEntry {
                binding: B + 6,
                resource: gpu::BindingResource::TextureView(motion_vectors_view),
            },
        ],
    })
}
