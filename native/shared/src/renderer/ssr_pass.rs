//! Screen-space reflections: stochastic ray march + temporal denoiser.
//! Split from end_frame_with_scene (2000-line file policy + render-graph
//! migration prep). Both entry points no-op when `ssr_enabled` is false.

use super::{Renderer, SsrParams, SsrTemporalParams};
use crate::gpu;

fn ssr_temporal_alpha(history_valid: bool) -> f32 {
    if history_valid {
        0.1
    } else {
        1.0
    }
}

impl Renderer {
    /// Toggle SSR on/off. SSR contributes nothing in scenes with
    /// no on-screen geometry to reflect (e.g., single object
    /// against sky) — turning it off there saves a fullscreen pass.
    pub fn set_ssr_enabled(&mut self, enabled: bool) {
        if self.ssr_enabled != enabled {
            self.ssr_enabled = enabled;
            self.ssr_history_idx = 0;
            self.ssr_history_valid = false;
        }
    }

    /// SSR strength multiplier (0 = off, 0.5 = default, 1+ = strong).
    /// Changing the radiance multiplier invalidates incompatible history.
    pub fn set_ssr_strength(&mut self, strength: f32) {
        let strength = strength.max(0.0);
        if self.ssr_strength != strength {
            self.ssr_strength = strength;
            self.ssr_history_idx = 0;
            self.ssr_history_valid = false;
        }
    }

    /// Opt-in: reconstruct SSR's view-space positions from the true inverse
    /// projection. `current_inv_proj_matrix` holds `mat4_invert`'s result,
    /// which is the transpose of the inverse (the temporal pass and SSGI
    /// transpose it back); the march multiplied it as it was, so every pixel
    /// reconstructed to about one metre in front of the camera, the
    /// derivative normals faced the camera and the rays all took the
    /// environment fallback. Off (the default) keeps that picture unchanged.
    pub fn set_ssr_view_fix(&mut self, on: bool) {
        if self.ssr_view_fix != on {
            self.ssr_view_fix = on;
            self.ssr_history_idx = 0;
            self.ssr_history_valid = false;
        }
    }

    /// How far SSR rays reach. The default (8 m in 8 even steps) suits rooms;
    /// an open scene with a wet road wants a few hundred metres, more steps
    /// and `curve` around 2 so near reflections keep their short steps.
    pub fn set_ssr_range(&mut self, max_distance: f32, steps: f32, curve: f32) {
        let range = [
            max_distance.clamp(1.0, 2000.0),
            steps.round().clamp(4.0, 64.0),
            curve.clamp(1.0, 4.0),
        ];
        if self.ssr_range != range {
            self.ssr_range = range;
            self.ssr_history_idx = 0;
            self.ssr_history_valid = false;
        }
    }

    fn create_ssr_bind_group(
        &self,
        label: &str,
        layout: &gpu::BindGroupLayout,
        iridescence_metadata: Option<&gpu::TextureView>,
    ) -> gpu::BindGroup {
        // EN-021 — SSR misses must sample the same environment that owns the
        // scene's split-sum IBL. Procedural-sky mode previously kept binding
        // `sky_texture` (the last panorama loaded), so hit/miss ownership
        // changes during camera motion also changed the reflected world and
        // appeared as a moving bright patch on rough floors.
        let panorama_or_default_view;
        let env_view = if self.lighting_bg_is_procedural {
            &self.procedural_sky_equirect_full_view
        } else {
            panorama_or_default_view = self
                .sky_texture
                .as_ref()
                .map(|texture| texture.create_view(&gpu::TextureViewDescriptor::default()))
                .unwrap_or_else(|| {
                    self._scene_env_default_texture
                        .create_view(&gpu::TextureViewDescriptor::default())
                });
            &panorama_or_default_view
        };
        let mut entries = vec![
            gpu::BindGroupEntry {
                binding: 0,
                resource: self.ssr_uniform_buffer.as_entire_binding(),
            },
            gpu::BindGroupEntry {
                binding: 1,
                resource: gpu::BindingResource::TextureView(&self.depth_view),
            },
            gpu::BindGroupEntry {
                binding: 2,
                resource: gpu::BindingResource::Sampler(&self.ssao_depth_sampler),
            },
            gpu::BindGroupEntry {
                binding: 3,
                resource: gpu::BindingResource::TextureView(&self.hdr_rt_view),
            },
            gpu::BindGroupEntry {
                binding: 4,
                resource: gpu::BindingResource::Sampler(&self.composite_sampler),
            },
            gpu::BindGroupEntry {
                binding: 5,
                resource: gpu::BindingResource::TextureView(&self.material_rt_view),
            },
            gpu::BindGroupEntry {
                binding: 6,
                resource: gpu::BindingResource::Sampler(&self.composite_sampler),
            },
            gpu::BindGroupEntry {
                binding: 7,
                resource: gpu::BindingResource::TextureView(&self.albedo_rt_view),
            },
            gpu::BindGroupEntry {
                binding: 8,
                resource: gpu::BindingResource::Sampler(&self.composite_sampler),
            },
            gpu::BindGroupEntry {
                binding: 9,
                resource: gpu::BindingResource::TextureView(env_view),
            },
            gpu::BindGroupEntry {
                binding: 10,
                resource: gpu::BindingResource::Sampler(&self.composite_sampler),
            },
        ];
        if let Some(metadata) = iridescence_metadata {
            entries.push(gpu::BindGroupEntry {
                binding: 11,
                resource: gpu::BindingResource::TextureView(metadata),
            });
        }
        entries.push(gpu::BindGroupEntry {
            binding: 12,
            resource: gpu::BindingResource::TextureView(&self.ssao_blur_rt_view),
        });
        self.device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &entries,
        })
    }

    /// Quarter-res stochastic SSR ray march (GGX-sampled directions,
    /// jittered starts; temporal accumulation makes it converge).
    pub(super) fn record_ssr_march(
        &mut self,
        encoder: &mut gpu::CommandEncoder,
        profiler: &mut crate::profiler::Profiler,
    ) {
        // ============================================================
        // SSR: view-space ray march of the depth buffer + HDR sample.
        // ============================================================
        // PT-1: skipped while the path tracer owns the frame — it marches
        // the raster-lit HDR, which PT has already overwritten.
        if self.ssr_enabled && !self.pt_owns_frame() {
            let inv_proj = if self.ssr_view_fix {
                super::mat4_transpose(self.current_inv_proj_matrix)
            } else {
                self.current_inv_proj_matrix
            };
            // EN-021 — view→world rotation for the env-miss fallback: the
            // transpose of the view matrix's 3×3 (rigid view ⇒ inverse
            // rotation = transpose). Column j of the inverse is row j of
            // the view rotation.
            let v = self.current_view_matrix;
            let inv_view_rot = [
                [v[0][0], v[1][0], v[2][0], 0.0],
                [v[0][1], v[1][1], v[2][1], 0.0],
                [v[0][2], v[1][2], v[2][2], 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ];
            // (a room's box, as the room light has it: a miss inside takes no sky)
            let l = &self.lighting_uniforms;
            let room_n = (l.room_count[0] as usize).min(super::types::MAX_ROOM_LIGHTS);
            let mut rooms = [[0.0f32; 4]; super::types::MAX_ROOM_LIGHTS * 2];
            for i in 0..room_n {
                rooms[i * 2] = l.room_lights[i * super::types::ROOM_LIGHT_WORDS];
                rooms[i * 2 + 1] = l.room_lights[i * super::types::ROOM_LIGHT_WORDS + 1];
            }
            let cam = l.camera_pos;
            let sp = SsrParams {
                inv_proj,
                proj: self.current_proj_matrix,
                // n_steps lowered from 32 → 8 for stochastic SSR: the
                // GGX-sampled ray direction + jittered start offset +
                // temporal accumulation over 4–8 frames fills in the
                // gaps that any single-frame coarse march leaves behind.
                // Thickness tolerance grows proportionally with
                // step_size so the relative-error reject heuristic
                // still works with the larger strides.
                params: [
                    self.ssr_strength,
                    self.ssr_range[0],
                    self.ssr_range[1],
                    self.taa_frame_index as f32,
                ],
                inv_view_rot,
                // Env max LOD 6.0 matches the material path's roughness×6
                // mip ramp; intensity rides lighting camera_pos.w exactly
                // like sample_env does.
                // z = step curve (set_ssr_range); 1 keeps the even march.
                params2: [
                    6.0,
                    self.lighting_uniforms.camera_pos[3],
                    self.ssr_range[2],
                    // w = weather cloud cover (negative = unset): the miss
                    // fallback greys the sky as the scene shader does.
                    self.weather_params[0],
                ],
                cam_rooms: [cam[0], cam[1], cam[2], room_n as f32],
                rooms,
                specular_ao: [
                    self.specular_ao_enabled() as u8 as f32,
                    l.irradiance_contact(),
                    0.0,
                    0.0,
                ],
            };
            self.ssr_uniform_buffer.write(&self.queue, &sp);

            if self.iridescence_ssr_active {
                if self.ssr_layered_bg_cache.is_none() {
                    let resources = self
                        .scene_iridescence_ssr_resources
                        .as_ref()
                        .expect("active iridescence SSR has lazy resources");
                    self.ssr_layered_bg_cache = Some(self.create_ssr_bind_group(
                        "iridescence_ssr_bg",
                        &resources.ssr_layout,
                        Some(&resources.metadata_view),
                    ));
                }
            } else if self.ssr_bg_cache.is_none() {
                self.ssr_bg_cache =
                    Some(self.create_ssr_bind_group("ssr_bg", &self.ssr_layout, None));
            }
            let (pipeline, bg) = if self.iridescence_ssr_active {
                let resources = self
                    .scene_iridescence_ssr_resources
                    .as_ref()
                    .expect("active iridescence SSR has lazy resources");
                (
                    &resources.ssr_pipeline,
                    self.ssr_layered_bg_cache
                        .as_ref()
                        .expect("layered SSR bind group initialized"),
                )
            } else {
                (
                    self.ssr_pipeline.get(),
                    self.ssr_bg_cache
                        .as_ref()
                        .expect("base SSR bind group initialized"),
                )
            };
            let ssr_ts = profiler.pass_timestamp_writes("ssr_pass");
            let mut pass = encoder.begin_render(&gpu::RenderTargets {
                label: Some("ssr_pass"),
                color: &[Some(gpu::ColorTarget::new(
                    &self.ssr_rt_view,
                    gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                    gpu::StoreOp::Store,
                ))],
                depth: None,
                timestamps: ssr_ts,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.draw(0..3, 0..1);
        } else {
            // SSR disabled — clear the RT so TAA's read returns 0
            // (transparent black). One-time clear is cheaper than a
            // full clear+pipeline switch every frame.
            let pass = encoder.begin_render(&gpu::RenderTargets {
                label: Some("ssr_clear"),
                color: &[Some(gpu::ColorTarget::new(
                    &self.ssr_rt_view,
                    gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                    gpu::StoreOp::Store,
                ))],
                depth: None,
                timestamps: profiler.pass_timestamp_writes("ssr_temporal_pass"),
            });
            drop(pass);
        }
    }

    /// SSR temporal denoiser: 3x3 pre-filter + neighborhood-clamped
    /// history blend; compose reads ssr_history[cur].
    pub(super) fn record_ssr_temporal(
        &mut self,
        encoder: &mut gpu::CommandEncoder,
        profiler: &mut crate::profiler::Profiler,
    ) {
        // ============================================================
        // SSR temporal denoiser: blend the noisy single-ray SSR with
        // the reprojected previous history so 4–8 frames of GGX-sampled
        // rays converge to a smooth reflection. 3×3 pre-filter of the
        // noisy current frame + neighborhood clamp of reprojected
        // history. Compose then reads ssr_history[cur] instead of
        // ssr_rt.
        // ============================================================
        // PT-1: same gate as the march — no fresh rays, nothing to blend.
        if self.ssr_enabled && !self.pt_owns_frame() {
            let prev_idx = 1 - self.ssr_history_idx;
            let cur_idx = self.ssr_history_idx;

            // Explicit validity owns initialization. TAA's frame counter is
            // unrelated to SSR lifetime: SSR can be toggled, resized, or
            // suspended by PT long after TAA frame zero.
            let alpha = ssr_temporal_alpha(self.ssr_history_valid);
            let tp = SsrTemporalParams {
                params: [
                    alpha,
                    if self.current_proj_matrix[3][3].abs() < 0.5 {
                        1.0
                    } else {
                        0.0
                    },
                    0.0,
                    0.0,
                ],
                inv_vp: super::mat4_transpose(self.current_inv_vp_matrix),
                prev_vp: self.ssr_prev_vp(),
            };
            self.ssr_temporal_uniform_buffer.write(&self.queue, &tp);

            if self.ssr_temporal_bind_group_cache[prev_idx].is_none() {
                self.frame_resource_stats.created_bind_group(
                    super::frame_resource_stats::BindGroupCreationSite::SsrTemporal,
                );
                self.ssr_temporal_bind_group_cache[prev_idx] =
                    Some(self.device.create_bind_group(&gpu::BindGroupDescriptor {
                        label: Some("ssr_temporal_bg"),
                        layout: &self.ssr_temporal_layout,
                        entries: &[
                            gpu::BindGroupEntry {
                                binding: 0,
                                resource: self.ssr_temporal_uniform_buffer.as_entire_binding(),
                            },
                            gpu::BindGroupEntry {
                                binding: 1,
                                resource: gpu::BindingResource::TextureView(&self.ssr_rt_view),
                            },
                            gpu::BindGroupEntry {
                                binding: 2,
                                resource: gpu::BindingResource::Sampler(&self.composite_sampler),
                            },
                            gpu::BindGroupEntry {
                                binding: 3,
                                resource: gpu::BindingResource::TextureView(
                                    &self.ssr_history_views[prev_idx],
                                ),
                            },
                            gpu::BindGroupEntry {
                                binding: 4,
                                resource: gpu::BindingResource::Sampler(&self.composite_sampler),
                            },
                            gpu::BindGroupEntry {
                                binding: 5,
                                resource: gpu::BindingResource::TextureView(&self.velocity_rt_view),
                            },
                            gpu::BindGroupEntry {
                                binding: 6,
                                resource: gpu::BindingResource::Sampler(&self.composite_sampler),
                            },
                            gpu::BindGroupEntry {
                                binding: 7,
                                resource: gpu::BindingResource::TextureView(&self.depth_view),
                            },
                        ],
                    }));
            }
            let mut pass = encoder.begin_render(&gpu::RenderTargets {
                label: Some("ssr_temporal_pass"),
                color: &[Some(gpu::ColorTarget::new(
                    &self.ssr_history_views[cur_idx],
                    gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                    gpu::StoreOp::Store,
                ))],
                depth: None,
                timestamps: profiler.pass_timestamp_writes("ssr_resolve_pass"),
            });
            pass.set_pipeline(&self.ssr_temporal_pipeline);
            pass.set_bind_group(
                0,
                self.ssr_temporal_bind_group_cache[prev_idx]
                    .as_ref()
                    .expect("SSR temporal bind group was initialized"),
                &[],
            );
            pass.draw(0..3, 0..1);
            drop(pass);
            #[cfg(any(not(target_arch = "wasm32"), feature = "web-goldens"))]
            if self.pending_quality_capture_dir.is_some() {
                let diagnostic_bg = self.ssr_temporal_bind_group_cache[prev_idx]
                    .as_ref()
                    .expect("SSR temporal bind group was initialized")
                    .clone();
                self.record_ssr_temporal_diagnostics(encoder, &diagnostic_bg);
            }
            self.ssr_history_valid = true;
        }
    }
}

impl Renderer {
    /// The previous frame's view-projection that SSR's history test projects a pixel through to
    /// find the depth its history should hold. While TAA runs: TAA's previous (jittered) one,
    /// which advances with TAA's history. Without TAA: the previous projection and view, which
    /// advance every frame. (TAA's own stops when TAA does, and SSR then tested its history
    /// against the depth of whatever view TAA last saw: rejected or kept by the wrong surface
    /// while the camera moved.)
    pub(super) fn ssr_prev_vp(&self) -> [[f32; 4]; 4] {
        if self.taa_enabled {
            self.prev_vp_matrix
        } else {
            super::mat4_multiply(self.prev_proj_matrix_unjittered, self.prev_view_matrix)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ssr_temporal_alpha;

    #[test]
    fn invalid_ssr_history_is_replaced_before_temporal_blending() {
        assert_eq!(ssr_temporal_alpha(false), 1.0);
        assert_eq!(ssr_temporal_alpha(true), 0.1);
    }

    /// With TAA off the camera moving, SSR's history test projects through the previous
    /// frame's view-projection, not a matrix TAA stopped updating.
    #[test]
    fn ssr_projects_its_history_through_the_previous_frame_without_taa() {
        let Some(r) = renderer() else {
            return;
        };
        // (through the engine: its frame ends with the scene, where the matrices roll over)
        let mut eng = crate::engine::EngineState::new(r);
        eng.set_quality_fixed_timestep(Some(1.0 / 60.0));
        eng.renderer.set_taa_enabled(false);
        let mut vps = Vec::new();
        for x in [0.0f32, 1.0, 2.5] {
            eng.begin_frame();
            let r = &mut eng.renderer;
            r.begin_mode_3d(x, 2.0, 6.0, x, 0.5, 0.0, 0.0, 1.0, 0.0, 50.0, 0.0);
            r.draw_cube(0.0, 0.5, 0.0, 1.0, 1.0, 1.0, 200.0, 200.0, 200.0, 255.0);
            if let Some(previous) = vps.last() {
                let got = r.ssr_prev_vp();
                let worst = (0..16)
                    .map(|i| (got[i / 4][i % 4] - previous_at(previous, i)).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    worst < 1e-5,
                    "SSR's previous view-projection is off by {worst}"
                );
            }
            vps.push(r.current_vp_matrix);
            eng.end_frame();
        }
    }

    fn renderer() -> Option<crate::renderer::Renderer> {
        use crate::gpu;
        let instance = gpu::Instance::new(gpu::InstanceDescriptor {
            backends: gpu::Backends::all(),
            ..crate::gpu_env::descriptor()
        });
        let adapter = crate::test_device::found(
            "ssr: no adapter",
            pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
                .ok(),
        )?;
        let (device, queue) = crate::test_device::found(
            "ssr: no device",
            pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
                required_limits: adapter.limits(),
                ..Default::default()
            }))
            .ok(),
        )?;
        Some(crate::renderer::Renderer::new_headless(
            device, queue, 160, 90,
        ))
    }

    fn previous_at(m: &[[f32; 4]; 4], i: usize) -> f32 {
        m[i / 4][i % 4]
    }
}
