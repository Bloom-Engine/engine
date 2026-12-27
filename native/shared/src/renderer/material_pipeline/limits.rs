//! Count explicit layout entries, including stubs and bindings unused by a shader.
use super::{gpu, MaterialCompileError, ViewKind};
use std::collections::HashSet;
use std::sync::{LazyLock, Mutex};

#[derive(Clone, Copy)]
pub(super) struct Shadows {
    pub vsm: bool,
    pub local: bool,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Stage {
    textures: u32,
    samplers: u32,
    uniforms: u32,
    storage: u32,
}

impl Stage {
    fn fits(self, limit: Self) -> bool {
        self.textures <= limit.textures
            && self.samplers <= limit.samplers
            && self.uniforms <= limit.uniforms
            && self.storage <= limit.storage
    }

    fn report(self, limit: Self) -> String {
        format!(
            "sampled textures {}/{}, samplers {}/{}, uniform buffers {}/{}, storage buffers {}/{}",
            self.textures,
            limit.textures,
            self.samplers,
            limit.samplers,
            self.uniforms,
            limit.uniforms,
            self.storage,
            limit.storage,
        )
    }
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(super) struct Counts {
    vertex: Stage,
    fragment: Stage,
}

impl Counts {
    pub(super) fn from_groups(groups: &[&[gpu::BindGroupLayoutEntry]]) -> Self {
        let mut counts = Self::default();
        for group in groups {
            counts.add(group);
        }
        counts
    }

    pub(super) fn add(&mut self, entries: &[gpu::BindGroupLayoutEntry]) {
        use gpu::{BindingType, BufferBindingType, ShaderStages};
        for entry in entries {
            for (stage, counts) in [
                (ShaderStages::VERTEX, &mut self.vertex),
                (ShaderStages::FRAGMENT, &mut self.fragment),
            ] {
                if !entry.visibility.contains(stage) {
                    continue;
                }
                // A D2Array texture is one binding regardless of layer count.
                let n = entry.count.map_or(1, |count| count.get());
                match entry.ty {
                    BindingType::Texture { .. } => counts.textures += n,
                    BindingType::Sampler(_) => counts.samplers += n,
                    BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        ..
                    } => counts.uniforms += n,
                    BindingType::Buffer {
                        ty: BufferBindingType::Storage { .. },
                        ..
                    } => counts.storage += n,
                    _ => {}
                }
            }
        }
    }

    pub(super) fn check(
        self,
        limits: &gpu::Limits,
        shadows: Shadows,
        kind: ViewKind,
        scene: bool,
        cor: bool,
    ) -> Result<(), MaterialCompileError> {
        let impulse = kind.impulse;
        let limit = Stage {
            textures: limits.max_sampled_textures_per_shader_stage,
            samplers: limits.max_samplers_per_shader_stage,
            uniforms: limits.max_uniform_buffers_per_shader_stage,
            storage: limits.max_storage_buffers_per_shader_stage,
        };
        let fits = self.vertex.fits(limit) && self.fragment.fits(limit);
        let log = crate::device_class::quality_log_enabled();
        if fits && !log {
            return Ok(());
        }

        let mut variant = if impulse {
            "readsImpulse"
        } else if scene {
            "readsScene"
        } else {
            "ordinary"
        }
        .to_owned();
        if cfg!(fold_scene_inputs) && !impulse {
            variant.push_str(" + folded scene inputs");
        }
        if shadows.vsm {
            variant.push_str(" + VSM");
        }
        if shadows.local {
            variant.push_str(" + local shadows");
        }
        if kind.indirect {
            variant.push_str(" + indirect light");
        }
        if cor {
            variant.push_str(" + CoR");
        }
        let report = || {
            format!(
                "{variant} — vertex [{}], fragment [{}]",
                self.vertex.report(limit),
                self.fragment.report(limit)
            )
        };
        if log {
            static SEEN: LazyLock<Mutex<HashSet<String>>> = LazyLock::new(Default::default);
            if SEEN.lock().unwrap().insert(variant.clone()) {
                crate::ffi::log_error(&format!("[material] {}", report()));
            }
        }
        if !fits {
            return Err(MaterialCompileError::ResourceLimit(format!(
                "material exceeds device limits: {}",
                report()
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer::{formats, material_pipeline::*, Vertex3D};

    #[test]
    fn material_stage_counts_include_only_selected_bindings() {
        let frame = [entry_ubo(
            0,
            gpu::ShaderStages::VERTEX | gpu::ShaderStages::FRAGMENT,
        )];
        for impulse in [false, true] {
            let mut material = material_entries().to_vec();
            if impulse {
                material.retain(|entry| impulse_material_binding(entry.binding));
                assert_eq!(
                    material.iter().map(|e| e.binding).collect::<Vec<_>>(),
                    (0..=11).chain(14..=17).collect::<Vec<_>>()
                );
            }
            for (vsm, local, extra) in [
                (false, false, 0),
                (false, true, 1),
                (true, false, 2),
                (true, true, 3),
            ] {
                let shadows = Shadows { vsm, local };
                let view = view_entries(impulse, shadows);
                let mut counts = Counts::from_groups(&[&frame, &view, &material, &draw_entries()]);
                assert_eq!(
                    counts.vertex,
                    Stage {
                        textures: if impulse { 6 } else { 3 },
                        samplers: 1,
                        uniforms: if impulse { 7 } else { 6 },
                        storage: 0
                    }
                );
                let uniforms = 5 + u32::from(vsm) + u32::from(local);
                assert_eq!(
                    counts.fragment,
                    Stage {
                        textures: if impulse { 16 } else { 15 } + extra,
                        samplers: if impulse { 9 } else { 10 },
                        uniforms,
                        storage: 0
                    }
                );
                if !impulse {
                    let mut folded = counts;
                    folded.add(&scene_entries(1));
                    counts.add(&scene_entries(0));
                    assert_eq!(folded, counts);
                    assert_eq!(
                        counts.fragment,
                        Stage {
                            textures: 19 + extra,
                            samplers: 13,
                            uniforms,
                            storage: 0
                        }
                    );
                }
                counts.add(&cor_entries());
                assert_eq!(counts.vertex.storage, 2);
                let kind = ViewKind {
                    impulse,
                    indirect: false,
                };
                let mut limits = gpu::Limits::default();
                limits.max_sampled_textures_per_shader_stage = 22;
                counts
                    .check(&limits, shadows, kind, !impulse, true)
                    .unwrap();
                for lower in [
                    |l: &mut gpu::Limits| l.max_samplers_per_shader_stage = 8,
                    |l: &mut gpu::Limits| l.max_uniform_buffers_per_shader_stage = 5,
                    |l: &mut gpu::Limits| l.max_storage_buffers_per_shader_stage = 1,
                ] {
                    let mut low = limits.clone();
                    lower(&mut low);
                    assert!(matches!(
                        counts.check(&low, shadows, kind, !impulse, true),
                        Err(MaterialCompileError::ResourceLimit(_))
                    ));
                }
            }
        }
    }

    #[test]
    fn material_compile_enforces_sixteen_texture_limit() {
        let instance = gpu::Instance::new(crate::gpu_env::descriptor());
        let Some(adapter) = crate::test_device::found(
            "material limits: no adapter",
            pollster::block_on(instance.request_adapter(&Default::default())).ok(),
        ) else {
            return;
        };
        let Some((device, _queue)) = crate::test_device::found(
            "material limits: no device",
            pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
                required_limits: adapter.limits(),
                ..Default::default()
            }))
            .ok(),
        ) else {
            return;
        };
        let mut limits = device.limits();
        limits.max_sampled_textures_per_shader_stage = 16;
        let compile = |local, impulse| {
            let layouts = MaterialAbiLayouts::with_shadows(&device, Shadows { vsm: false, local });
            let desc = MaterialCompileDesc {
                label: "material_limits",
                entry_path: "materials/test_minimal.wgsl",
                extra_sources: &[],
                lazy_reactive_source: None,
                profile: FragmentProfile::Opaque,
                bucket: Bucket::Opaque,
                reads_impulse: impulse,
                reads_scene: !impulse,
                hdr_format: formats::HDR_FORMAT,
                material_format: formats::MATERIAL_FORMAT,
                velocity_format: formats::VELOCITY_FORMAT,
                albedo_format: gpu::TextureFormat::Rgba8Unorm,
                depth_format: formats::DEPTH_FORMAT,
                vertex_buffers: &[Vertex3D::desc()],
                wants_instancing: true,
            };
            compile_with_limits(&device, &layouts, &desc, false, &limits).map(|_| ())
        };
        compile(false, true).unwrap();
        for (local, impulse, name, count) in [
            (true, true, "readsImpulse + local shadows", 17),
            (false, false, "readsScene", 19),
        ] {
            let MaterialCompileError::ResourceLimit(error) = compile(local, impulse).unwrap_err()
            else {
                panic!("expected a layout limit error for {name}");
            };
            assert!(
                error.contains(name)
                    && error.contains(&format!("fragment [sampled textures {count}/16")),
                "{error}"
            );
        }
    }
}
