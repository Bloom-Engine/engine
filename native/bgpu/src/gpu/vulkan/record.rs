//! Recording passes into a Vulkan command buffer.
//!
//! The calls are the interface's (`wgpu_commands.rs`), on this backend's
//! objects. A bind group may be set before the pipeline, as the interface
//! allows and Vulkan does not: it waits in its slot and is bound, with the
//! pipeline's layout, by the next draw or dispatch. A group stays set across a
//! change of pipeline, as the interface keeps it. Vulkan keeps a bound set valid
//! for a pipeline whose layout matches, up to that set, the layout it was bound
//! with; the next draw or dispatch binds again, with its pipeline's layout, every
//! set from the first slot where the two differ (`Groups::due`).
//!
//! Image layouts are not this file's: the caller has every image in the layout
//! its use here needs (`renderer/graph/steps.rs` says which).

use super::group::BindGroup;
use super::pass::{Attachment, FramebufferShape, Load, PassShape, Passes, MAX_COLOR_TARGETS};
use super::pipeline::{ComputePipeline, PipelineLayout, RenderPipeline};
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

/// The stencil of a depth target whose format has one.
#[derive(Clone, Copy)]
pub struct Stencil {
    /// `None` loads it.
    pub clear: Option<u32>,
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
    /// One bit per slot that has a group.
    held: u32,
    /// The pipeline's layout, and its set layouts (the first `count`).
    layout: vk::PipelineLayout,
    layouts: [vk::DescriptorSetLayout; MAX_GROUPS],
    count: usize,
    /// The same, of the layout the last sets were bound with. Every held set below
    /// `bound_count` was bound with a layout that matches it up to that set.
    bound: vk::PipelineLayout,
    bound_layouts: [vk::DescriptorSetLayout; MAX_GROUPS],
    bound_count: usize,
}

impl Groups {
    fn new(bind_point: vk::PipelineBindPoint) -> Self {
        Self {
            bind_point,
            sets: [vk::DescriptorSet::null(); MAX_GROUPS],
            offsets: [[0; MAX_OFFSETS]; MAX_GROUPS],
            offset_counts: [0; MAX_GROUPS],
            waiting: 0,
            held: 0,
            layout: vk::PipelineLayout::null(),
            layouts: [vk::DescriptorSetLayout::null(); MAX_GROUPS],
            count: 0,
            bound: vk::PipelineLayout::null(),
            bound_layouts: [vk::DescriptorSetLayout::null(); MAX_GROUPS],
            bound_count: 0,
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
        self.held |= 1 << slot;
    }

    /// The layout of a pipeline just set. Binding a pipeline disturbs no set.
    #[inline(always)]
    fn use_layout(&mut self, layout: &PipelineLayout) {
        if layout.raw != self.layout {
            self.layout = layout.raw;
            self.count = 0;
            for (slot, group) in layout.groups.iter().take(MAX_GROUPS).enumerate() {
                self.layouts[slot] = group.raw;
                self.count = slot + 1;
            }
        }
    }

    /// The slots to bind now, with `layout`, and the state after binding them. A held set from
    /// the first slot where `layout` and the layout it was bound with differ is not valid for this
    /// pipeline (Vulkan's compatibility, compared by handle: two equal layouts made apart count as
    /// different, which only binds again). A slot past the layout's sets waits for a pipeline
    /// that has it; binding with a layout that has no such set disturbs it, so it waits anyway.
    fn due(&mut self) -> u32 {
        let mut stale = 0;
        if self.layout != self.bound {
            let mut same = 0;
            while same < self.count.min(self.bound_count)
                && self.layouts[same] == self.bound_layouts[same]
            {
                same += 1;
            }
            stale = self.held & !((1u32 << same) - 1);
        }
        let usable = (1u32 << self.count) - 1;
        let due = (self.waiting | stale) & usable;
        if due != 0 {
            // Binding with this layout disturbs every set past its own.
            self.waiting = (self.waiting | self.held) & !usable;
            self.bound = self.layout;
            self.bound_layouts = self.layouts;
            self.bound_count = self.count;
        }
        due
    }

    #[inline(always)]
    fn flush(&mut self, device: &ash::Device, commands: vk::CommandBuffer) {
        let mut waiting = self.due();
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
    /// The blend constant has been set in the pass. It is dynamic in every pipeline, so it holds
    /// across them.
    blend_constant: bool,
}

impl<'a> RenderPass<'a> {
    /// Begins a pass on `colors` (by position, as the shader numbers its outputs) and `depth`.
    /// The viewport and the scissor start as the whole extent.
    pub fn begin(
        device: &'a ash::Device,
        commands: vk::CommandBuffer,
        passes: &mut Passes,
        colors: &[Option<Target>],
        depth: Option<(Target, f32, Option<Stencil>, Option<vk::ImageLayout>)>,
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
            stencil: None,
            depth_layout: None,
        };
        let mut shape = PassShape {
            colors: [None; MAX_COLOR_TARGETS],
            depth: depth
                .as_ref()
                .map(|(target, _, stencil, layout)| Attachment {
                    depth_layout: *layout,
                    stencil: stencil.map(|stencil| {
                        let load = if stencil.clear.is_some() {
                            Load::Clear
                        } else {
                            Load::Load
                        };
                        (load, stencil.store)
                    }),
                    ..attachment(target)
                }),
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
        if let Some((target, value, stencil, _)) = &depth {
            views[MAX_COLOR_TARGETS] = target.view;
            clears[attachments].depth_stencil = vk::ClearDepthStencilValue {
                depth: *value,
                stencil: stencil.and_then(|stencil| stencil.clear).unwrap_or(0),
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
            blend_constant: false,
        };
        pass.set_viewport(0.0, 0.0, width as f32, height as f32, 0.0, 1.0);
        pass.set_scissor_rect(0, 0, width, height);
        // Dynamic in every pipeline, so it holds across them; 0 at first, as WebGPU's.
        if let Some((_, _, Some(_), _)) = depth {
            pass.set_stencil_reference(0);
        }
        pass
    }

    #[inline(always)]
    pub fn begin_query(&mut self, pool: vk::QueryPool, index: u32) {
        let flags = vk::QueryControlFlags::empty();
        unsafe {
            self.device
                .cmd_begin_query(self.commands, pool, index, flags)
        };
    }

    #[inline(always)]
    pub fn end_query(&mut self, pool: vk::QueryPool, index: u32) {
        unsafe { self.device.cmd_end_query(self.commands, pool, index) };
    }

    #[inline(always)]
    pub fn set_stencil_reference(&mut self, reference: u32) {
        let faces = vk::StencilFaceFlags::FRONT_AND_BACK;
        unsafe {
            self.device
                .cmd_set_stencil_reference(self.commands, faces, reference)
        };
    }

    #[inline(always)]
    pub fn set_pipeline(&mut self, pipeline: &RenderPipeline) {
        self.groups.use_layout(&pipeline.layout);
        unsafe {
            self.device.cmd_bind_pipeline(
                self.commands,
                vk::PipelineBindPoint::GRAPHICS,
                pipeline.raw,
            )
        };
        // Unset until now: WebGPU's 0 at the start of a pass.
        if pipeline.blend_constant && !self.blend_constant {
            self.set_blend_constant([0.0; 4]);
        }
    }

    #[inline(always)]
    pub fn set_blend_constant(&mut self, constant: [f32; 4]) {
        self.blend_constant = true;
        unsafe {
            self.device
                .cmd_set_blend_constants(self.commands, &constant)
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
        self.groups.use_layout(&pipeline.layout);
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

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    /// A pipeline with these set layouts, as `use_layout` takes it.
    fn pipeline(state: &mut Groups, raw: u64, layouts: &[u64]) {
        state.layout = vk::PipelineLayout::from_raw(raw);
        state.count = layouts.len();
        for (slot, &layout) in layouts.iter().enumerate() {
            state.layouts[slot] = vk::DescriptorSetLayout::from_raw(layout);
        }
    }

    fn set(state: &mut Groups, slots: &[usize]) {
        for &slot in slots {
            state.sets[slot] = vk::DescriptorSet::from_raw(100 + slot as u64);
            state.waiting |= 1 << slot;
            state.held |= 1 << slot;
        }
    }

    /// What the validation layer found on a real GPU (issue 329, B5: "statically uses descriptor
    /// set 3, but all sets 0 to 3 are not compatible"): group 3 set once, then a pipeline whose
    /// lower set layouts differ, and draws with only groups 0 to 2 set again.
    #[test]
    fn a_pipeline_with_other_lower_sets_binds_the_higher_ones_again() {
        let mut state = Groups::new(vk::PipelineBindPoint::GRAPHICS);
        pipeline(&mut state, 1, &[10, 11, 12, 13]);
        set(&mut state, &[0, 1, 2, 3]);
        assert_eq!(state.due(), 0b1111);
        pipeline(&mut state, 2, &[10, 21, 12, 13]);
        set(&mut state, &[1]);
        // 0 stays valid; from 1 up they were bound with a layout that differs at 1
        assert_eq!(state.due(), 0b1110);
        assert_eq!(state.due(), 0);
    }

    #[test]
    fn equal_lower_sets_keep_what_was_bound() {
        let mut state = Groups::new(vk::PipelineBindPoint::GRAPHICS);
        pipeline(&mut state, 1, &[10, 11, 12]);
        set(&mut state, &[0, 1, 2]);
        assert_eq!(state.due(), 0b111);
        pipeline(&mut state, 2, &[10, 11, 12, 13]);
        set(&mut state, &[3]);
        assert_eq!(state.due(), 0b1000);
        // a shorter layout binding nothing disturbs nothing
        pipeline(&mut state, 3, &[10]);
        assert_eq!(state.due(), 0);
        pipeline(&mut state, 2, &[10, 11, 12, 13]);
        assert_eq!(state.due(), 0);
    }

    #[test]
    fn a_slot_past_the_layout_waits_for_a_pipeline_that_has_it() {
        let mut state = Groups::new(vk::PipelineBindPoint::GRAPHICS);
        pipeline(&mut state, 1, &[10, 11, 12]);
        set(&mut state, &[0, 1, 2]);
        assert_eq!(state.due(), 0b111);
        // a one-set layout that binds its set: 1 and 2 are disturbed (it has no such sets)
        pipeline(&mut state, 3, &[10]);
        set(&mut state, &[0]);
        assert_eq!(state.due(), 0b1);
        pipeline(&mut state, 1, &[10, 11, 12]);
        assert_eq!(state.due(), 0b110);
    }
}
