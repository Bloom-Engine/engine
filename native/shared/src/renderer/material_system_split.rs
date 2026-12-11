//! Split screen (split_views.rs): the material system's per-view re-bake.

impl super::MaterialSystem {
    /// Split screen: re-derive every submitted draw's clip matrices (and the
    /// translucent sort depth) for another view's `vp`; zero velocity. The
    /// view's `flush_per_draw` uploads them.
    pub fn split_rebake(&mut self, vp: [[f32; 4]; 4]) {
        for list in [&mut self.commands, &mut self.translucent_commands] {
            for cmd in list.iter_mut() {
                let Some(draw) = self.per_draw_scratch.get_mut(cmd.draw_slot) else {
                    continue;
                };
                let mvp = super::super::mat4_multiply(vp, cmd.model);
                draw.uniforms.mvp = mvp;
                draw.uniforms.prev_mvp = mvp;
                cmd.view_depth = mvp[3][3];
            }
        }
    }
}
