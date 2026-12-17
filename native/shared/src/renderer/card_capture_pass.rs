//! The render pass and atlas copies of one frame's mesh-card captures.

use super::types::{card_normal_transform, CardSlotMetaCpu};
use super::{
    vertex_formats, IndexBuffer, Renderer, VertexLayout, CARD_SLOTS_PER_ROW, CARD_SLOT_SIZE,
};
use crate::gpu;

/// What a card's emission is divided by to fit its 8-bit texture, and multiplied by where the texture
/// is read: the largest channel, and 1 for anything that fits. It also marks a captured card in
/// `InstanceGiDataCpu::card_slot`, so it is never below 1.
pub(super) fn emission_scale(emissive: [f32; 3]) -> f32 {
    let largest = emissive[0].max(emissive[1]).max(emissive[2]);
    if largest.is_finite() {
        largest.max(1.0)
    } else {
        1.0
    }
}

/// The emission that `CARD_CAPTURE_WGSL` writes: divided here, so that the shader needs no scale.
pub(super) fn stored_emission(emissive: [f32; 3]) -> [f32; 3] {
    let scale = emission_scale(emissive);
    emissive.map(|channel| channel / scale)
}

/// A card face as the card-lighting pass needs it. `axis`: 0 to 5 for +X, -X, +Y, -Y, +Z, -Z.
pub(super) fn card_slot_meta(
    axis: u32,
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
    transform: &[[f32; 4]; 4],
    emissive: [f32; 3],
) -> CardSlotMetaCpu {
    // The face's normal is a signed axis of the mesh: that column of the transform, in world space.
    let column = transform[(axis / 2) as usize];
    let sign = if axis % 2 == 0 { 1.0 } else { -1.0 };
    let n = [column[0] * sign, column[1] * sign, column[2] * sign];
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-4);
    let [x0, y0, z0] = bounds_min;
    let [x1, y1, z1] = bounds_max;
    CardSlotMetaCpu {
        normal_ws: [n[0] / len, n[1] / len, n[2] / len, axis as f32],
        aabb_min: [x0, y0, z0, emission_scale(emissive)],
        aabb_max: [x1, y1, z1, 0.0],
        transform: *transform,
        normal_transform: card_normal_transform(transform),
    }
}

/// One axis of one mesh: what to draw, the scratch-grid cell it draws into
/// and the atlas slot that cell is copied to.
pub(super) struct CardCaptureDraw {
    pub uniform_offset: u32,
    pub texture_bg: gpu::BindGroup,
    pub vertex_buffer: gpu::Buffer,
    pub vertex_layout: VertexLayout,
    pub index_buffer: IndexBuffer,
    pub index_count: u32,
    pub cell_x: u32,
    pub cell_y: u32,
    pub slot: u32,
}

impl Renderer {
    pub(super) fn record_card_capture_draws(
        &self,
        encoder: &mut gpu::CommandEncoder,
        uniform_bg: &gpu::BindGroup,
        draws: &[CardCaptureDraw],
        profiler: Option<&mut crate::profiler::Profiler>,
    ) {
        if draws.is_empty() {
            return;
        }
        {
            let mut pass = encoder.begin_render(&gpu::RenderTargets {
                label: Some("card_capture_pass"),
                color: &[
                    Some(gpu::ColorTarget::new(
                        &self.card_capture_albedo_scratch_view,
                        gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                        gpu::StoreOp::Store,
                    )),
                    Some(gpu::ColorTarget::new(
                        &self.card_capture_emissive_scratch_view,
                        gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                        gpu::StoreOp::Store,
                    )),
                ],
                depth: Some(gpu::DepthTarget::new(
                    &self.card_capture_depth_scratch_view,
                    gpu::LoadOp::Clear(1.0),
                    gpu::StoreOp::Discard,
                )),
                timestamps: profiler.and_then(|p| p.pass_timestamp_writes("card_capture")),
            });
            let mut current_layout = None;
            for draw in draws {
                if current_layout != Some(draw.vertex_layout) {
                    pass.set_pipeline(self.card_capture_pipeline.get(draw.vertex_layout));
                    current_layout = Some(draw.vertex_layout);
                }
                // The viewport maps the capture's clip space onto its cell;
                // the scissor keeps geometry outside the card bounds from
                // spilling into a neighbouring cell.
                pass.set_viewport(
                    draw.cell_x as f32,
                    draw.cell_y as f32,
                    CARD_SLOT_SIZE as f32,
                    CARD_SLOT_SIZE as f32,
                    0.0,
                    1.0,
                );
                pass.set_scissor_rect(draw.cell_x, draw.cell_y, CARD_SLOT_SIZE, CARD_SLOT_SIZE);
                pass.set_bind_group(0, uniform_bg, &[draw.uniform_offset]);
                pass.set_bind_group(1, &draw.texture_bg, &[]);
                pass.set_vertex_buffer(0, draw.vertex_buffer.slice(..));
                vertex_formats::bind_skin_zero(
                    &mut pass,
                    draw.vertex_layout,
                    1,
                    self.gpu_driven.skin_zero(),
                );
                pass.set_index_buffer(draw.index_buffer.slice(..), draw.index_buffer.format());
                pass.draw_indexed(0..draw.index_count, 0, 0..1);
            }
        }

        let copy_extent = gpu::Extent3d {
            width: CARD_SLOT_SIZE,
            height: CARD_SLOT_SIZE,
            depth_or_array_layers: 1,
        };
        for draw in draws {
            let cell_origin = gpu::Origin3d {
                x: draw.cell_x,
                y: draw.cell_y,
                z: 0,
            };
            let atlas_origin = gpu::Origin3d {
                x: (draw.slot % CARD_SLOTS_PER_ROW) * CARD_SLOT_SIZE,
                y: (draw.slot / CARD_SLOTS_PER_ROW) * CARD_SLOT_SIZE,
                z: 0,
            };
            for (scratch, atlas) in [
                (&self.card_capture_albedo_scratch, &self.mesh_card_atlas),
                (
                    &self.card_capture_emissive_scratch,
                    &self.mesh_card_emissive_tex,
                ),
            ] {
                encoder.copy_texture_to_texture(
                    gpu::TexelCopyTextureInfo {
                        texture: scratch,
                        mip_level: 0,
                        origin: cell_origin,
                        aspect: gpu::TextureAspect::All,
                    },
                    gpu::TexelCopyTextureInfo {
                        texture: atlas,
                        mip_level: 0,
                        origin: atlas_origin,
                        aspect: gpu::TextureAspect::All,
                    },
                    copy_extent,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{card_slot_meta, emission_scale, stored_emission};

    #[test]
    fn card_capture_axes_own_distinct_aligned_uniform_slices() {
        use super::super::{
            card_capture_uniform_offset, CARD_AXES_PER_MESH, CARD_CAPTURE_MAX_PER_FRAME,
            CARD_CAPTURE_UNIFORM_STRIDE,
        };
        let mut offsets = std::collections::BTreeSet::new();
        for capture in 0..CARD_CAPTURE_MAX_PER_FRAME as u32 {
            for axis in 0..CARD_AXES_PER_MESH {
                let offset = card_capture_uniform_offset(capture, axis);
                assert_eq!(offset % CARD_CAPTURE_UNIFORM_STRIDE, 0);
                assert!(offsets.insert(offset), "card capture uniform slice aliased");
            }
        }
        assert_eq!(offsets.len(), CARD_CAPTURE_MAX_PER_FRAME * 6);
    }

    #[test]
    fn only_emission_above_one_is_scaled() {
        assert_eq!(emission_scale([0.0; 3]), 1.0);
        assert_eq!(emission_scale([0.0, 1.0, 0.5]), 1.0);
        assert_eq!(emission_scale([2.0, 10.0, 0.5]), 10.0);
        assert_eq!(emission_scale([f32::INFINITY, 1.0, 1.0]), 1.0);
        assert_eq!(emission_scale([f32::NAN, 1.0, 1.0]), 1.0);
        assert_eq!(stored_emission([0.0, 1.0, 0.5]), [0.0, 1.0, 0.5]);
        assert_eq!(stored_emission([2.0, 8.0, 0.5]), [0.25, 1.0, 0.0625]);
    }

    #[test]
    fn a_face_looks_along_its_signed_axis() {
        // a quarter turn about y, twice the size: the mesh's x is the world's -z
        let turned = [
            [0.0, 0.0, -2.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [2.0, 0.0, 0.0, 0.0],
            [5.0, 6.0, 7.0, 1.0],
        ];
        let face = |axis| card_slot_meta(axis, [0.0; 3], [1.0; 3], &turned, [4.0; 3]);
        assert_eq!(face(0).normal_ws, [0.0, 0.0, -1.0, 0.0]);
        assert_eq!(face(1).normal_ws, [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(face(3).normal_ws, [0.0, -1.0, 0.0, 3.0]);
        assert_eq!(face(4).normal_ws, [1.0, 0.0, 0.0, 4.0]);
        assert_eq!(face(4).aabb_min[3], 4.0);
    }
}
