//! The render pass and atlas copies of one frame's mesh-card captures.

use super::{vertex_formats, Renderer, VertexLayout, CARD_SLOTS_PER_ROW, CARD_SLOT_SIZE};
use crate::gpu;

/// One axis of one mesh: what to draw, the scratch-grid cell it draws into
/// and the atlas slot that cell is copied to.
pub(super) struct CardCaptureDraw {
    pub uniform_offset: u32,
    pub texture_bg: gpu::BindGroup,
    pub vertex_buffer: gpu::Buffer,
    pub vertex_layout: VertexLayout,
    pub index_buffer: gpu::Buffer,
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
    ) {
        if draws.is_empty() {
            return;
        }
        {
            let mut pass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
                label: Some("card_capture_pass"),
                color_attachments: &[
                    Some(gpu::RenderPassColorAttachment {
                        view: &self.card_capture_albedo_scratch_view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: gpu::Operations {
                            load: gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                            store: gpu::StoreOp::Store,
                        },
                    }),
                    Some(gpu::RenderPassColorAttachment {
                        view: &self.card_capture_emissive_scratch_view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: gpu::Operations {
                            load: gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                            store: gpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(gpu::RenderPassDepthStencilAttachment {
                    view: &self.card_capture_depth_scratch_view,
                    depth_ops: Some(gpu::Operations {
                        load: gpu::LoadOp::Clear(1.0),
                        store: gpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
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
                pass.set_index_buffer(draw.index_buffer.slice(..), gpu::IndexFormat::Uint32);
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
