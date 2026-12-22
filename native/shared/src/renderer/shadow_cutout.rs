//! The bind group an alpha-cut mesh casts its shadow with: its base colour, whose alpha cuts the
//! shadow, and the numbers of the cut.

use super::Renderer;
use crate::gpu;
use crate::gpu::util::DeviceExt;
use crate::models::MaterialTextureAffineTransform;

impl Renderer {
    /// Alpha-tested shadow-caster bind group (base colour + sampler +
    /// cutoff) for the shadow pass's cutout pipeline. Same construction the
    /// cached-model path uses; exposed so scene-graph nodes with MASK
    /// materials cast dappled shadows instead of solid card silhouettes.
    /// The cutoff uniform buffer stays alive via the bind group.
    pub fn create_shadow_cutout_bg(
        &self,
        base_color_idx: u32,
        cutoff: f32,
        alpha_coverage_mips: bool,
        uv_transform: MaterialTextureAffineTransform,
    ) -> gpu::BindGroup {
        let uniform = self.shadow_cutout_uniform(cutoff, alpha_coverage_mips, uv_transform);
        self.shadow_cutout_bind_group(base_color_idx, &uniform)
    }

    /// The numbers of the cut. They stay when the texture is replaced.
    pub(super) fn shadow_cutout_uniform(
        &self,
        cutoff: f32,
        alpha_coverage_mips: bool,
        uv_transform: MaterialTextureAffineTransform,
    ) -> gpu::Buffer {
        self.device
            .create_buffer_init(&gpu::util::BufferInitDescriptor {
                label: Some("shadow_cutout_cutoff"),
                contents: bytemuck::cast_slice(&[
                    [
                        cutoff,
                        if alpha_coverage_mips { 1.0 } else { 0.0 },
                        0.0,
                        0.0,
                    ],
                    uv_transform.row_0,
                    uv_transform.row_1,
                ]),
                usage: gpu::BufferUsages::UNIFORM,
            })
    }

    /// The bind group of the texture in slot `base_color_idx` as it is now.
    pub(super) fn shadow_cutout_bind_group(
        &self,
        base_color_idx: u32,
        uniform: &gpu::Buffer,
    ) -> gpu::BindGroup {
        let base_tex = self
            .textures
            .get(base_color_idx as usize)
            .unwrap_or(&self.textures[0]);
        let base_view = base_tex.create_view(&gpu::TextureViewDescriptor::default());
        self.device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("shadow_cutout_bg"),
            layout: &self.shadow_map.cutout_tex_layout,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu::BindingResource::TextureView(&base_view),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu::BindingResource::Sampler(&self.sampler),
                },
                gpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform.as_entire_binding(),
                },
            ],
        })
    }
}
