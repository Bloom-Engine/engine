//! Split screen (split_views.rs): the material system's per-view re-bake.

use crate::gpu;

impl super::MaterialSystem {
    /// Split screen: re-derive every submitted draw's clip matrices (and the
    /// translucent sort depth) for another view's `vp`. `mvp` and `prev_mvp`
    /// are the first and third matrix of `PerDrawUniforms`; zero velocity.
    pub fn split_rebake(&mut self, queue: &gpu::Queue, vp: [[f32; 4]; 4]) {
        const MAT: u64 = 64;
        for list in [&mut self.commands, &mut self.translucent_commands] {
            for cmd in list.iter_mut() {
                let Some(buf) = self.per_draw_buffers.get(cmd.draw_slot) else {
                    continue;
                };
                let mvp = super::super::mat4_multiply(vp, cmd.model);
                queue.write_buffer(buf, 0, bytemuck::bytes_of(&mvp));
                queue.write_buffer(buf, 2 * MAT, bytemuck::bytes_of(&mvp));
                cmd.view_depth = mvp[3][3];
            }
        }
    }
}
