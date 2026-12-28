//! Terminal composite, game post-pass stack, and 2D overlay recording.
//!
//! Kept in one module so the compiled frame graph can execute the complete
//! visible frame without growing `renderer/mod.rs`.

use super::{platform_upscale::AoWeight, CompositeParams, Renderer};
use crate::gpu;

impl Renderer {
    pub(super) fn record_final_composite_pass(
        &mut self,
        encoder: &mut gpu::CommandEncoder,
        profiler: &mut crate::profiler::Profiler,
        output_view: &gpu::TextureView,
        exposure_dst_idx: usize,
    ) {
        profiler.begin("post_fx");
        let overlay_joins = self.overlay_2d_joins_output_pass();
        self.overlay_2d_drawn = overlay_joins;
        let composite_source = self.composite_source();
        let composite_cache_index = composite_source.bind_group_cache_index(exposure_dst_idx);
        // The first four TAA frames are deliberately current-frame seeds
        // (alpha = 1). A resize/cut changes the projection matrices, but it
        // must not select the motion filter until compatible temporal history
        // exists; doing so made the first returned-size frame differ from an
        // otherwise-identical fresh render.
        let camera_moving = self.taa_frame_index >= 4
            && super::postfx_chain::taa_camera_moving(
                &self.current_view_matrix,
                &self.prev_view_matrix,
                &self.current_proj_matrix_unjittered,
                &self.prev_proj_matrix_unjittered,
            );
        // Keep one depth-free presentation throughout a path-tracing session.
        // Progressive PT initially leaves raster on screen, so keying this to
        // ownership would visibly switch filters when the traced image takes
        // over; raster depth is also not authoritative after that handoff.
        let path_tracing_active = self.pt_active();
        let weight_from_scene = f32::from(u8::from(self.ao_weight() == AoWeight::Scene));
        let params = CompositeParams {
            params: [
                self.tonemap_kind as f32,
                if self.auto_exposure && self.exposure_history_valid {
                    1.0
                } else {
                    0.0
                },
                self.manual_exposure,
                self.auto_exposure_key,
            ],
            filmic: [
                self.chromatic_aberration,
                self.vignette_strength,
                self.vignette_softness,
                self.grain_strength,
            ],
            misc: [
                self.taa_frame_index as f32,
                self.sharpen_strength,
                if camera_moving { 1.0 } else { 0.0 },
                if path_tracing_active { 1.0 } else { 0.0 },
            ],
            color: [
                self.color_saturation,
                self.color_grade.strength,
                self.color_grade.size as f32,
                self.lighting_uniforms.irradiance_contact(),
            ],
            night: [
                self.night_vision[0],
                self.night_vision[1],
                self.night_vision[2],
                0.0,
            ],
            white_balance: self.white_balance,
            // (a perspective projection only: orthographic depth is linear and needs none)
            depth: if self.current_proj_matrix[2][3] == -1.0 {
                [
                    self.current_proj_matrix[2][2],
                    self.current_proj_matrix[3][2],
                    weight_from_scene,
                    0.0,
                ]
            } else {
                [0.0, 0.0, weight_from_scene, 0.0]
            },
        };
        self.composite_uniform_buffer.write(&self.queue, &params);

        if self.composite_bind_group_cache[composite_cache_index].is_none() {
            self.frame_resource_stats.created_bind_group(
                super::frame_resource_stats::BindGroupCreationSite::FinalComposite,
            );
            let composite_src_view = self.composite_source_view_for(composite_source);
            let composite_bg = self.device.create_bind_group(&gpu::BindGroupDescriptor {
                label: Some("composite_bg"),
                layout: &self.composite_layout,
                entries: &[
                    gpu::BindGroupEntry {
                        binding: 0,
                        resource: gpu::BindingResource::TextureView(composite_src_view),
                    },
                    gpu::BindGroupEntry {
                        binding: 1,
                        resource: gpu::BindingResource::Sampler(&self.composite_sampler),
                    },
                    gpu::BindGroupEntry {
                        binding: 2,
                        resource: self.composite_uniform_buffer.as_entire_binding(),
                    },
                    gpu::BindGroupEntry {
                        binding: 3,
                        resource: gpu::BindingResource::TextureView(
                            &self.exposure_views[exposure_dst_idx],
                        ),
                    },
                    gpu::BindGroupEntry {
                        binding: 4,
                        resource: gpu::BindingResource::Sampler(&self.composite_sampler),
                    },
                    gpu::BindGroupEntry {
                        binding: 5,
                        resource: gpu::BindingResource::TextureView(&self.ssao_blur_rt_view),
                    },
                    gpu::BindGroupEntry {
                        binding: 6,
                        resource: gpu::BindingResource::Sampler(&self.composite_sampler),
                    },
                    gpu::BindGroupEntry {
                        binding: 7,
                        resource: gpu::BindingResource::TextureView(&self.depth_view),
                    },
                    gpu::BindGroupEntry {
                        binding: 8,
                        resource: gpu::BindingResource::TextureView(&self.tonemap_lut.view),
                    },
                    gpu::BindGroupEntry {
                        binding: 9,
                        resource: gpu::BindingResource::TextureView(&self.color_grade.view),
                    },
                    gpu::BindGroupEntry {
                        binding: 10,
                        resource: gpu::BindingResource::TextureView(&self.albedo_rt_view),
                    },
                    // Read only for AoWeight::Scene, but always bound: the cache is keyed by the
                    // source alone.
                    gpu::BindGroupEntry {
                        binding: 11,
                        resource: gpu::BindingResource::TextureView(&self.composed_rt_view),
                    },
                ],
            });
            self.composite_bind_group_cache[composite_cache_index] = Some(composite_bg);
        }
        let composite_target_view = if self.post_passes.is_empty() {
            output_view
        } else {
            self.composite_ldr_rt_a_view.as_ref().unwrap_or(output_view)
        };
        {
            let timestamp_writes = profiler.pass_timestamp_writes("final_composite_pass");
            let mut pass = encoder.begin_render(&gpu::RenderTargets {
                label: Some("bloom_composite_pass"),
                color: &[Some(gpu::ColorTarget::new(
                    composite_target_view,
                    if self.post_passes.is_empty() {
                        self.split_output_load()
                    } else {
                        gpu::LoadOp::Clear(gpu::Color::TRANSPARENT)
                    },
                    gpu::StoreOp::Store,
                ))],
                depth: None,
                timestamps: timestamp_writes,
            });
            if self.post_passes.is_empty() {
                self.split_output_viewport(&mut pass);
            }
            pass.set_pipeline(&self.composite_pipeline);
            pass.set_bind_group(
                0,
                self.composite_bind_group_cache[composite_cache_index]
                    .as_ref()
                    .expect("final composite bind group was initialized"),
                &[],
            );
            pass.draw(0..3, 0..1);
            if self.post_passes.is_empty() && overlay_joins {
                self.draw_overlay_2d(&mut pass);
            }
        }

        let pass_count = self.post_passes.len();
        let post_frame = super::post_pass::PostFrameUniforms::new(
            self.lighting_uniforms.wind[3],
            self.lighting_uniforms.frame_misc[0],
            self.post_frame_index,
            self.surface_config.width,
            self.surface_config.height,
        );
        if pass_count > 0 {
            self.post_frame_index = self.post_frame_index.wrapping_add(1);
        }
        for index in 0..pass_count {
            let input_view = if index % 2 == 0 {
                self.composite_ldr_rt_a_view.as_ref().unwrap_or(output_view)
            } else {
                self.composite_ldr_rt_b_view.as_ref().unwrap_or(output_view)
            };
            let is_last = index == pass_count - 1;
            let target_view = if is_last {
                output_view
            } else if index % 2 == 0 {
                self.composite_ldr_rt_b_view.as_ref().unwrap_or(output_view)
            } else {
                self.composite_ldr_rt_a_view.as_ref().unwrap_or(output_view)
            };
            let input_slot = index % 2;
            if self.post_passes[index].bind_group_cache[input_slot].is_none() {
                self.frame_resource_stats.created_bind_group(
                    super::frame_resource_stats::BindGroupCreationSite::CustomPostPass,
                );
                let bind_group = self.device.create_bind_group(&gpu::BindGroupDescriptor {
                    label: Some("post_pass_bg"),
                    layout: &self.post_passes[index].bind_group_layout,
                    entries: &[
                        gpu::BindGroupEntry {
                            binding: 0,
                            resource: gpu::BindingResource::TextureView(input_view),
                        },
                        gpu::BindGroupEntry {
                            binding: 1,
                            resource: gpu::BindingResource::Sampler(&self.composite_sampler),
                        },
                        gpu::BindGroupEntry {
                            binding: 2,
                            resource: gpu::BindingResource::TextureView(&self.depth_view),
                        },
                        gpu::BindGroupEntry {
                            binding: 3,
                            resource: gpu::BindingResource::Sampler(&self.post_pass_depth_sampler),
                        },
                        gpu::BindGroupEntry {
                            binding: 4,
                            resource: self.post_passes[index].frame_buffer.as_entire_binding(),
                        },
                    ],
                });
                self.post_passes[index].bind_group_cache[input_slot] = Some(bind_group);
            }
            let post_pass = &self.post_passes[index];
            post_pass.frame_buffer.write(&self.queue, &post_frame);
            let timestamp_writes = profiler.pass_timestamp_writes("post_pass");
            let mut pass = encoder.begin_render(&gpu::RenderTargets {
                label: Some("bloom_post_pass"),
                color: &[Some(gpu::ColorTarget::new(
                    target_view,
                    if is_last {
                        self.split_output_load()
                    } else {
                        gpu::LoadOp::Clear(gpu::Color::TRANSPARENT)
                    },
                    gpu::StoreOp::Store,
                ))],
                depth: None,
                timestamps: timestamp_writes,
            });
            if is_last {
                self.split_output_viewport(&mut pass);
            }
            pass.set_pipeline(&post_pass.pipeline);
            pass.set_bind_group(
                0,
                post_pass.bind_group_cache[input_slot]
                    .as_ref()
                    .expect("custom post-pass bind group was initialized"),
                &[],
            );
            pass.draw(0..3, 0..1);
            if is_last && overlay_joins {
                self.draw_overlay_2d(&mut pass);
            }
        }
        // A debug view replaces the picture; the 2D overlay then comes after it.
        if self.debug_view.on() {
            self.record_debug_view(encoder, output_view);
        }
        profiler.end("post_fx");
    }

    pub(super) fn record_overlay_2d_pass(
        &mut self,
        encoder: &mut gpu::CommandEncoder,
        profiler: &mut crate::profiler::Profiler,
        output_view: &gpu::TextureView,
    ) {
        profiler.begin("overlay_2d");
        if self.screen_scale.pending() {
            let timestamps = profiler.pass_timestamp_writes("screen_scale_pass");
            self.record_screen_scale(encoder, timestamps);
            profiler.end("overlay_2d");
            return;
        }
        if self.vertices_2d.is_empty() || self.overlay_2d_drawn {
            profiler.end("overlay_2d");
            return;
        }
        {
            let mut pass = encoder.begin_render(&gpu::RenderTargets {
                label: Some("bloom_2d_pass"),
                color: &[Some(gpu::ColorTarget::new(
                    output_view,
                    gpu::LoadOp::Load,
                    gpu::StoreOp::Store,
                ))],
                depth: None,
                timestamps: profiler.pass_timestamp_writes("overlay_2d_pass"),
            });
            self.draw_overlay_2d(&mut pass);
        }
        profiler.end("overlay_2d");
    }

    /// The frame's 2D draws, into a pass that targets the output.
    pub(super) fn draw_overlay_2d(&self, pass: &mut gpu::RenderPass<'_>) {
        pass.set_pipeline(&self.pipeline_2d);
        pass.set_vertex_buffer(0, self.persistent_vb_2d.slice(..));
        pass.set_index_buffer(self.persistent_ib_2d.slice(..), gpu::IndexFormat::Uint32);

        let index_count = self.indices_2d.len() as u32;
        let mut current = 0;
        for (index, call) in self.draw_calls_2d.iter().enumerate() {
            let next_start = self
                .draw_calls_2d
                .get(index + 1)
                .map_or(index_count, |next| next.index_start);
            if next_start == call.index_start {
                continue;
            }
            if call.scissor != current {
                let (w, h) = self.screen_size();
                let [x, y, right, bottom] = if call.scissor == 0 {
                    [0, 0, w, h]
                } else {
                    self.scissors_2d[call.scissor - 1]
                };
                let (right, bottom) = (right.min(w), bottom.min(h));
                if x >= right || y >= bottom {
                    continue;
                }
                pass.set_scissor_rect(x, y, right - x, bottom - y);
                current = call.scissor;
            }
            pass.set_bind_group(0, &self.uniform_bind_groups[call.uniform_idx as usize], &[]);
            if let Some(texture) = self.texture_bind_groups.get(call.texture_idx as usize) {
                pass.set_bind_group(1, texture, &[]);
            }
            pass.draw_indexed(call.index_start..next_start, 0, 0..1);
        }
    }

    /// Whether the 2D overlay is drawn at the end of the pass that writes the
    /// output (the composite, or the last game post-pass) instead of in a pass
    /// of its own. The draws, their order and their target are the same; a
    /// tile-based GPU is spared storing the whole output and loading it back.
    /// Split screen keeps the separate pass: its composite is confined to one
    /// view's rectangle and the overlay spans the window.
    fn overlay_2d_joins_output_pass(&self) -> bool {
        !self.split.active
            && !self.screen_scale.pending()
            && !self.vertices_2d.is_empty()
            && !self.debug_view.on()
            && super::perf_ab::enabled("overlay")
    }
}
