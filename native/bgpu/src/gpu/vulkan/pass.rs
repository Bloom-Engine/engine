//! Render pass objects and framebuffers, made once and kept.
//!
//! The baseline on every device is `VkRenderPass` with the backend's own
//! framebuffer cache (decided; dynamic rendering later). A render pass object
//! depends on the targets' formats, their load and store actions and the
//! sample count; a framebuffer on the render pass, the views and the extent.
//!
//! An attachment enters and leaves a pass in its attachment layout. The
//! transitions around a pass are the graph's (`renderer/graph/steps.rs`), so
//! no pass object carries a layout change of its own.

use super::convert::is_depth;
use ash::vk;
use std::collections::HashMap;

/// Framebuffers made since the program began: a test asks whether a steady scene makes any.
pub static FRAMEBUFFERS_MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub const MAX_COLOR_TARGETS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Load {
    Clear,
    Load,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Attachment {
    pub format: vk::Format,
    pub load: Load,
    /// `false`: the contents may be thrown away after the pass.
    pub store: bool,
    /// Of a format with stencil: the stencil's load and store. `None`: no stencil, not used.
    pub stencil: Option<(Load, bool)>,
    /// Of a depth target read in the pass and not written, or written in one aspect only: its
    /// layout. `None`: DEPTH_STENCIL_ATTACHMENT_OPTIMAL.
    pub depth_layout: Option<vk::ImageLayout>,
}

/// What a render pass object is made from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PassShape {
    pub colors: [Option<Attachment>; MAX_COLOR_TARGETS],
    pub depth: Option<Attachment>,
    pub samples: u32,
}

/// What a framebuffer is made from. Views not used are null.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FramebufferShape {
    pub pass: vk::RenderPass,
    /// The colour views in the order of the pass's attachments, then the depth view.
    pub views: [vk::ImageView; MAX_COLOR_TARGETS + 1],
    pub width: u32,
    pub height: u32,
    pub layers: u32,
}

pub struct Passes {
    device: ash::Device,
    passes: HashMap<PassShape, vk::RenderPass>,
    framebuffers: HashMap<FramebufferShape, vk::Framebuffer>,
}

impl Passes {
    pub fn new(device: ash::Device) -> Self {
        Self {
            device,
            passes: HashMap::new(),
            framebuffers: HashMap::new(),
        }
    }

    /// The render pass object of this shape. Attachment numbers are the positions of the
    /// colour targets that are present, in order, and the depth target after them.
    pub fn render_pass(&mut self, shape: &PassShape) -> vk::RenderPass {
        if let Some(pass) = self.passes.get(shape) {
            return *pass;
        }
        let describe = |attachment: &Attachment| {
            let layout = if is_depth(attachment.format) {
                attachment
                    .depth_layout
                    .unwrap_or(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            } else {
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
            };
            vk::AttachmentDescription::default()
                .format(attachment.format)
                .samples(vk::SampleCountFlags::from_raw(shape.samples))
                .load_op(match attachment.load {
                    Load::Clear => vk::AttachmentLoadOp::CLEAR,
                    Load::Load => vk::AttachmentLoadOp::LOAD,
                })
                .store_op(if attachment.store {
                    vk::AttachmentStoreOp::STORE
                } else {
                    vk::AttachmentStoreOp::DONT_CARE
                })
                .stencil_load_op(match attachment.stencil {
                    Some((Load::Clear, _)) => vk::AttachmentLoadOp::CLEAR,
                    Some((Load::Load, _)) => vk::AttachmentLoadOp::LOAD,
                    None => vk::AttachmentLoadOp::DONT_CARE,
                })
                .stencil_store_op(match attachment.stencil {
                    Some((_, true)) => vk::AttachmentStoreOp::STORE,
                    _ => vk::AttachmentStoreOp::DONT_CARE,
                })
                .initial_layout(layout)
                .final_layout(layout)
        };
        let mut attachments = Vec::with_capacity(MAX_COLOR_TARGETS + 1);
        // A colour target left out keeps its place in the shader's outputs.
        let mut color_refs = Vec::with_capacity(MAX_COLOR_TARGETS);
        let last = shape
            .colors
            .iter()
            .rposition(Option::is_some)
            .map_or(0, |i| i + 1);
        for color in &shape.colors[..last] {
            color_refs.push(match color {
                Some(color) => {
                    attachments.push(describe(color));
                    vk::AttachmentReference::default()
                        .attachment(attachments.len() as u32 - 1)
                        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                }
                None => vk::AttachmentReference::default().attachment(vk::ATTACHMENT_UNUSED),
            });
        }
        let depth_ref = shape.depth.as_ref().map(|depth| {
            attachments.push(describe(depth));
            vk::AttachmentReference::default()
                .attachment(attachments.len() as u32 - 1)
                .layout(
                    depth
                        .depth_layout
                        .unwrap_or(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
                )
        });
        let mut subpass = vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_refs);
        if let Some(depth_ref) = &depth_ref {
            subpass = subpass.depth_stencil_attachment(depth_ref);
        }
        let subpasses = [subpass];
        let info = vk::RenderPassCreateInfo::default()
            .attachments(&attachments)
            .subpasses(&subpasses);
        let pass =
            unsafe { self.device.create_render_pass(&info, None) }.expect("gpu: a render pass");
        self.passes.insert(*shape, pass);
        pass
    }

    pub fn framebuffer(&mut self, shape: &FramebufferShape) -> vk::Framebuffer {
        if let Some(framebuffer) = self.framebuffers.get(shape) {
            return *framebuffer;
        }
        let views: Vec<_> = shape
            .views
            .iter()
            .copied()
            .filter(|view| *view != vk::ImageView::null())
            .collect();
        let info = vk::FramebufferCreateInfo::default()
            .render_pass(shape.pass)
            .attachments(&views)
            .width(shape.width)
            .height(shape.height)
            .layers(shape.layers);
        let framebuffer =
            unsafe { self.device.create_framebuffer(&info, None) }.expect("gpu: a framebuffer");
        FRAMEBUFFERS_MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.framebuffers.insert(*shape, framebuffer);
        framebuffer
    }

    /// A view is about to be destroyed: the framebuffers made with it go first.
    pub fn forget_view(&mut self, view: vk::ImageView) {
        let device = &self.device;
        self.framebuffers.retain(|shape, framebuffer| {
            let uses = shape.views.contains(&view);
            if uses {
                unsafe { device.destroy_framebuffer(*framebuffer, None) };
            }
            !uses
        });
    }

    pub fn counts(&self) -> (usize, usize) {
        (self.passes.len(), self.framebuffers.len())
    }

    /// Destroys everything. Nothing made here may still be in a command buffer that runs.
    pub fn destroy(&mut self) {
        for (_, framebuffer) in self.framebuffers.drain() {
            unsafe { self.device.destroy_framebuffer(framebuffer, None) };
        }
        for (_, pass) in self.passes.drain() {
            unsafe { self.device.destroy_render_pass(pass, None) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::Rig;
    use super::*;

    /// Two colour targets with a gap between them and a depth target: cleared through a cached
    /// render pass and framebuffer, read back, and the caches hold one of each.
    #[test]
    fn a_cached_pass_clears_its_targets() {
        let Some(rig) = Rig::try_new() else {
            return;
        };
        let device = &rig.device;
        let (width, height) = (16, 8);
        let target = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC;
        let (first, first_memory, first_view) =
            rig.image(vk::Format::R8G8B8A8_UNORM, width, height, target);
        let (second, second_memory, second_view) =
            rig.image(vk::Format::R16G16B16A16_SFLOAT, width, height, target);
        let (depth, depth_memory, depth_view) = rig.image(
            vk::Format::D32_SFLOAT,
            width,
            height,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        );
        let bytes = u64::from(width * height * 4);
        let (out, out_memory) = rig.buffer(bytes, vk::BufferUsageFlags::TRANSFER_DST);

        let mut passes = Passes::new(device.clone());
        let attachment = |format| {
            Some(Attachment {
                format,
                load: Load::Clear,
                store: true,
                stencil: None,
                depth_layout: None,
            })
        };
        let mut shape = PassShape {
            colors: [None; MAX_COLOR_TARGETS],
            depth: attachment(vk::Format::D32_SFLOAT),
            samples: 1,
        };
        shape.colors[0] = attachment(vk::Format::R8G8B8A8_UNORM);
        shape.colors[2] = attachment(vk::Format::R16G16B16A16_SFLOAT);
        let pass = passes.render_pass(&shape);
        assert_eq!(
            pass,
            passes.render_pass(&shape),
            "the same shape gives the same object"
        );
        let mut views = [vk::ImageView::null(); MAX_COLOR_TARGETS + 1];
        views[0] = first_view;
        views[2] = second_view;
        views[MAX_COLOR_TARGETS] = depth_view;
        let frame_shape = FramebufferShape {
            pass,
            views,
            width,
            height,
            layers: 1,
        };
        let framebuffer = passes.framebuffer(&frame_shape);
        assert_eq!(framebuffer, passes.framebuffer(&frame_shape));
        assert_eq!(passes.counts(), (1, 1));

        let color = vk::ImageAspectFlags::COLOR;
        rig.run(|commands| unsafe {
            use vk::ImageLayout as L;
            rig.turn(
                commands,
                first,
                color,
                L::UNDEFINED,
                L::COLOR_ATTACHMENT_OPTIMAL,
            );
            rig.turn(
                commands,
                second,
                color,
                L::UNDEFINED,
                L::COLOR_ATTACHMENT_OPTIMAL,
            );
            let depth_aspect = vk::ImageAspectFlags::DEPTH;
            rig.turn(
                commands,
                depth,
                depth_aspect,
                L::UNDEFINED,
                L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            );
            let clears = [
                vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [1.0, 0.5, 0.0, 1.0],
                    },
                },
                vk::ClearValue {
                    color: vk::ClearColorValue { float32: [0.25; 4] },
                },
                vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: 1.0,
                        stencil: 0,
                    },
                },
            ];
            let area = vk::Rect2D::default().extent(vk::Extent2D { width, height });
            device.cmd_begin_render_pass(
                commands,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(pass)
                    .framebuffer(framebuffer)
                    .render_area(area)
                    .clear_values(&clears),
                vk::SubpassContents::INLINE,
            );
            device.cmd_end_render_pass(commands);
            rig.turn(
                commands,
                first,
                color,
                L::COLOR_ATTACHMENT_OPTIMAL,
                L::TRANSFER_SRC_OPTIMAL,
            );
            let region = [vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(color)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })];
            device.cmd_copy_image_to_buffer(commands, first, L::TRANSFER_SRC_OPTIMAL, out, &region);
        });
        let texels = rig.read(out_memory, bytes as usize);
        assert!(
            texels.chunks(4).all(|texel| texel == [255, 128, 0, 255]),
            "the first target holds its clear colour, got {:?}",
            &texels[..4]
        );

        passes.forget_view(second_view);
        assert_eq!(
            passes.counts(),
            (1, 0),
            "a forgotten view takes its framebuffers with it"
        );
        passes.destroy();
        unsafe {
            for view in [first_view, second_view, depth_view] {
                device.destroy_image_view(view, None);
            }
            for image in [first, second, depth] {
                device.destroy_image(image, None);
            }
            device.destroy_buffer(out, None);
            for memory in [first_memory, second_memory, depth_memory, out_memory] {
                device.free_memory(memory, None);
            }
        }
        rig.finish();
    }
}
