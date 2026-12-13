//! Recording passes into a Vulkan command buffer.
//!
//! The calls are the interface's (`wgpu_commands.rs`), on this backend's
//! objects. A bind group may be set before the pipeline, as the interface
//! allows and Vulkan does not: it waits in its slot and is bound, with the
//! pipeline's layout, by the next draw or dispatch. A set that was bound stays
//! bound across a change of pipeline, as Vulkan keeps it for compatible
//! layouts; the engine's pipelines of one pass share their lower groups.
//!
//! Image layouts are not this file's: the caller has every image in the layout
//! its use here needs (`renderer/graph/steps.rs` says which).

use super::group::BindGroup;
use super::pass::{Attachment, FramebufferShape, Load, PassShape, Passes, MAX_COLOR_TARGETS};
use super::pipeline::{ComputePipeline, RenderPipeline};
use ash::vk;
use std::ops::Range;

pub const MAX_GROUPS: usize = 8;
/// More dynamic offsets than any bind group of the engine has.
const MAX_OFFSETS: usize = 8;

#[derive(Clone, Copy)]
pub struct Target {
    pub view: vk::ImageView,
    pub format: vk::Format,
    /// `None` loads what the target holds. In the member the format reads (`convert::clear_color`).
    pub clear: Option<vk::ClearColorValue>,
    pub store: bool,
}

/// The groups set and not yet bound.
struct Groups {
    bind_point: vk::PipelineBindPoint,
    sets: [vk::DescriptorSet; MAX_GROUPS],
    offsets: [[u32; MAX_OFFSETS]; MAX_GROUPS],
    offset_counts: [u8; MAX_GROUPS],
    /// One bit per slot that waits.
    waiting: u32,
    layout: vk::PipelineLayout,
}

impl Groups {
    fn new(bind_point: vk::PipelineBindPoint) -> Self {
        Self {
            bind_point,
            sets: [vk::DescriptorSet::null(); MAX_GROUPS],
            offsets: [[0; MAX_OFFSETS]; MAX_GROUPS],
            offset_counts: [0; MAX_GROUPS],
            waiting: 0,
            layout: vk::PipelineLayout::null(),
        }
    }

    #[inline(always)]
    fn set(&mut self, index: u32, group: &BindGroup, offsets: &[u32]) {
        let slot = index as usize;
        debug_assert_eq!(offsets.len() as u32, group.dynamic_offsets);
        self.sets[slot] = group.raw;
        self.offsets[slot][..offsets.len()].copy_from_slice(offsets);
        self.offset_counts[slot] = offsets.len() as u8;
        self.waiting |= 1 << slot;
    }

    #[inline(always)]
    fn flush(&mut self, device: &ash::Device, commands: vk::CommandBuffer) {
        let mut waiting = self.waiting;
        self.waiting = 0;
        while waiting != 0 {
            let slot = waiting.trailing_zeros() as usize;
            waiting &= waiting - 1;
            let sets = [self.sets[slot]];
            let offsets = &self.offsets[slot][..self.offset_counts[slot] as usize];
            unsafe {
                device.cmd_bind_descriptor_sets(
                    commands,
                    self.bind_point,
                    self.layout,
                    slot as u32,
                    &sets,
                    offsets,
                );
            }
        }
    }
}

pub struct RenderPass<'a> {
    device: &'a ash::Device,
    commands: vk::CommandBuffer,
    groups: Groups,
}

impl<'a> RenderPass<'a> {
    /// Begins a pass on `colors` (by position, as the shader numbers its outputs) and `depth`.
    /// The viewport and the scissor start as the whole extent.
    pub fn begin(
        device: &'a ash::Device,
        commands: vk::CommandBuffer,
        passes: &mut Passes,
        colors: &[Option<Target>],
        depth: Option<(Target, f32)>,
        (width, height, layers): (u32, u32, u32),
        samples: u32,
    ) -> Self {
        let attachment = |target: &Target| Attachment {
            format: target.format,
            load: if target.clear.is_some() {
                Load::Clear
            } else {
                Load::Load
            },
            store: target.store,
        };
        let mut shape = PassShape {
            colors: [None; MAX_COLOR_TARGETS],
            depth: depth.as_ref().map(|(target, _)| attachment(target)),
            samples,
        };
        let mut views = [vk::ImageView::null(); MAX_COLOR_TARGETS + 1];
        // One clear value per attachment of the pass object, in its order.
        let mut clears = [vk::ClearValue::default(); MAX_COLOR_TARGETS + 1];
        let mut attachments = 0;
        for (slot, target) in colors.iter().enumerate() {
            if let Some(target) = target {
                shape.colors[slot] = Some(attachment(target));
                views[slot] = target.view;
                clears[attachments].color = target.clear.unwrap_or_default();
                attachments += 1;
            }
        }
        if let Some((target, value)) = &depth {
            views[MAX_COLOR_TARGETS] = target.view;
            clears[attachments].depth_stencil = vk::ClearDepthStencilValue {
                depth: *value,
                stencil: 0,
            };
            attachments += 1;
        }
        let pass = passes.render_pass(&shape);
        let framebuffer = passes.framebuffer(&FramebufferShape {
            pass,
            views,
            width,
            height,
            layers,
        });
        let area = vk::Rect2D::default().extent(vk::Extent2D { width, height });
        let info = vk::RenderPassBeginInfo::default()
            .render_pass(pass)
            .framebuffer(framebuffer)
            .render_area(area)
            .clear_values(&clears[..attachments]);
        unsafe { device.cmd_begin_render_pass(commands, &info, vk::SubpassContents::INLINE) };
        let mut pass = Self {
            device,
            commands,
            groups: Groups::new(vk::PipelineBindPoint::GRAPHICS),
        };
        pass.set_viewport(0.0, 0.0, width as f32, height as f32, 0.0, 1.0);
        pass.set_scissor_rect(0, 0, width, height);
        pass
    }

    #[inline(always)]
    pub fn set_pipeline(&mut self, pipeline: &RenderPipeline) {
        self.groups.layout = pipeline.layout.raw;
        unsafe {
            self.device.cmd_bind_pipeline(
                self.commands,
                vk::PipelineBindPoint::GRAPHICS,
                pipeline.raw,
            )
        };
    }

    #[inline(always)]
    pub fn set_bind_group(&mut self, index: u32, group: &BindGroup, offsets: &[u32]) {
        self.groups.set(index, group, offsets);
    }

    #[inline(always)]
    pub fn set_vertex_buffer(&mut self, slot: u32, buffer: vk::Buffer, offset: u64) {
        unsafe {
            self.device
                .cmd_bind_vertex_buffers(self.commands, slot, &[buffer], &[offset])
        };
    }

    #[inline(always)]
    pub fn set_index_buffer(&mut self, buffer: vk::Buffer, offset: u64, wide: bool) {
        let ty = if wide {
            vk::IndexType::UINT32
        } else {
            vk::IndexType::UINT16
        };
        unsafe {
            self.device
                .cmd_bind_index_buffer(self.commands, buffer, offset, ty)
        };
    }

    /// y grows upward in clip space, as in the WGSL: the height goes in negated, as wgpu does.
    #[inline(always)]
    pub fn set_viewport(&mut self, x: f32, y: f32, w: f32, h: f32, near: f32, far: f32) {
        let viewport = [vk::Viewport {
            x,
            y: y + h,
            width: w,
            height: -h,
            min_depth: near,
            max_depth: far,
        }];
        unsafe { self.device.cmd_set_viewport(self.commands, 0, &viewport) };
    }

    #[inline(always)]
    pub fn set_scissor_rect(&mut self, x: u32, y: u32, w: u32, h: u32) {
        let scissor = [vk::Rect2D {
            offset: vk::Offset2D {
                x: x as i32,
                y: y as i32,
            },
            extent: vk::Extent2D {
                width: w,
                height: h,
            },
        }];
        unsafe { self.device.cmd_set_scissor(self.commands, 0, &scissor) };
    }

    #[inline(always)]
    pub fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        self.groups.flush(self.device, self.commands);
        unsafe {
            self.device.cmd_draw(
                self.commands,
                vertices.end - vertices.start,
                instances.end - instances.start,
                vertices.start,
                instances.start,
            )
        };
    }

    #[inline(always)]
    pub fn draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>) {
        self.groups.flush(self.device, self.commands);
        unsafe {
            self.device.cmd_draw_indexed(
                self.commands,
                indices.end - indices.start,
                instances.end - instances.start,
                indices.start,
                base_vertex,
                instances.start,
            )
        };
    }

    /// `count` draws from `arguments`, `stride` bytes apart.
    #[inline(always)]
    pub fn draw_indirect(&mut self, arguments: vk::Buffer, at: u64, count: u32, stride: u32) {
        self.groups.flush(self.device, self.commands);
        unsafe {
            self.device
                .cmd_draw_indirect(self.commands, arguments, at, count, stride)
        };
    }

    #[inline(always)]
    pub fn draw_indexed_indirect(
        &mut self,
        arguments: vk::Buffer,
        at: u64,
        count: u32,
        stride: u32,
    ) {
        self.groups.flush(self.device, self.commands);
        unsafe {
            self.device
                .cmd_draw_indexed_indirect(self.commands, arguments, at, count, stride)
        };
    }

    /// As many draws from `arguments` as the number at `counter_at` in `counter` says, `max`
    /// at most (`VK_KHR_draw_indirect_count`, whose calls are `calls`).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn draw_indirect_count(
        &mut self,
        calls: &ash::khr::draw_indirect_count::Device,
        indexed: bool,
        arguments: vk::Buffer,
        at: u64,
        counter: vk::Buffer,
        counter_at: u64,
        max: u32,
    ) {
        self.groups.flush(self.device, self.commands);
        let commands = self.commands;
        unsafe {
            match indexed {
                true => calls.cmd_draw_indexed_indirect_count(
                    commands, arguments, at, counter, counter_at, max, 20,
                ),
                false => calls
                    .cmd_draw_indirect_count(commands, arguments, at, counter, counter_at, max, 16),
            }
        };
    }
}

impl Drop for RenderPass<'_> {
    fn drop(&mut self) {
        unsafe { self.device.cmd_end_render_pass(self.commands) };
    }
}

pub struct ComputePass<'a> {
    device: &'a ash::Device,
    commands: vk::CommandBuffer,
    groups: Groups,
}

impl<'a> ComputePass<'a> {
    pub fn begin(device: &'a ash::Device, commands: vk::CommandBuffer) -> Self {
        Self {
            device,
            commands,
            groups: Groups::new(vk::PipelineBindPoint::COMPUTE),
        }
    }

    #[inline(always)]
    pub fn set_pipeline(&mut self, pipeline: &ComputePipeline) {
        self.groups.layout = pipeline.layout.raw;
        unsafe {
            self.device.cmd_bind_pipeline(
                self.commands,
                vk::PipelineBindPoint::COMPUTE,
                pipeline.raw,
            )
        };
    }

    #[inline(always)]
    pub fn set_bind_group(&mut self, index: u32, group: &BindGroup, offsets: &[u32]) {
        self.groups.set(index, group, offsets);
    }

    #[inline(always)]
    pub fn dispatch_workgroups(&mut self, x: u32, y: u32, z: u32) {
        self.groups.flush(self.device, self.commands);
        unsafe { self.device.cmd_dispatch(self.commands, x, y, z) };
    }

    #[inline(always)]
    pub fn dispatch_workgroups_indirect(&mut self, arguments: vk::Buffer, at: u64) {
        self.groups.flush(self.device, self.commands);
        unsafe {
            self.device
                .cmd_dispatch_indirect(self.commands, arguments, at)
        };
    }
}
