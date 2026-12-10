//! Bounded reflection-source routing for imported physical transmission.
//!
//! The first production tier is a fragment-local screen-space march against
//! the immutable opaque color/depth snapshots already required by native
//! refraction. It creates no graph pass or image allocation, and the shader,
//! layout, uniform, and per-frame work remain absent until a physical
//! transmission draw is actually submitted.

#![cfg_attr(target_arch = "wasm32", allow(dead_code))]

#[cfg(not(fold_scene_inputs))]
use super::recent_bind_groups::RecentBindGroups;
use super::Renderer;
use crate::gpu;

pub(super) const REFRACTIVE_REFLECTION_MAX_DISTANCE: f32 = 8.0;
pub(super) const REFRACTIVE_REFLECTION_STEPS: f32 = 8.0;
pub(super) const REFRACTIVE_REFLECTION_MAX_ROUGHNESS: f32 = 0.45;
pub(super) const REFRACTIVE_REFLECTION_PERSISTENT_BYTES: u64 =
    std::mem::size_of::<RefractiveReflectionParams>() as u64;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct RefractiveReflectionParams {
    /// Current jittered world-to-view and view-to-clip transforms. Keeping the
    /// two stages explicit mirrors the established opaque SSR math and avoids
    /// accumulating a world-space ray over large scene coordinates.
    view: [[f32; 4]; 4],
    proj: [[f32; 4]; 4],
    /// x = screen-space tier active, y = maximum world-space distance,
    /// z = fixed march steps, w = maximum participating roughness.
    params: [f32; 4],
    /// xyz = explicit planar-probe normal, w = plane equation d.
    /// A zero normal is the no-probe sentinel.
    planar_plane: [f32; 4],
}

fn enabled_from(value: Option<&str>) -> bool {
    !matches!(
        value.unwrap_or("on").trim().to_ascii_lowercase().as_str(),
        "0" | "off" | "false" | "disabled"
    )
}

/// Startup-selected exact A/B gate. When disabled, the refractive pipeline is
/// compiled with the established environment-only reflection expression and
/// does not allocate this module's layout, uniform, or bind group.
pub(super) fn refractive_reflection_hierarchy_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        enabled_from(
            std::env::var("BLOOM_REFRACTIVE_REFLECTIONS")
                .ok()
                .as_deref(),
        )
    })
}

#[cfg(not(fold_scene_inputs))]
pub(super) fn create_inputs_layout(device: &gpu::Device) -> gpu::BindGroupLayout {
    device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
        label: Some("scene_refractive_inputs_layout"),
        entries: &[
            gpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: gpu::ShaderStages::FRAGMENT,
                ty: gpu::BindingType::Texture {
                    sample_type: gpu::TextureSampleType::Float { filterable: true },
                    view_dimension: gpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            gpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: gpu::ShaderStages::FRAGMENT,
                ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
                count: None,
            },
            gpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: gpu::ShaderStages::FRAGMENT,
                ty: gpu::BindingType::Texture {
                    sample_type: gpu::TextureSampleType::Depth,
                    view_dimension: gpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            gpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: gpu::ShaderStages::FRAGMENT,
                ty: gpu::BindingType::Buffer {
                    ty: gpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: Some(
                        std::num::NonZeroU64::new(REFRACTIVE_REFLECTION_PERSISTENT_BYTES)
                            .expect("reflection params are non-empty"),
                    ),
                },
                count: None,
            },
            gpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: gpu::ShaderStages::FRAGMENT,
                ty: gpu::BindingType::Texture {
                    sample_type: gpu::TextureSampleType::Float { filterable: true },
                    view_dimension: gpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
        ],
    })
}

#[cfg(not(fold_scene_inputs))]
pub(super) fn create_params_buffer(device: &gpu::Device) -> gpu::Buffer {
    device.create_buffer(&gpu::BufferDescriptor {
        label: Some("scene_refractive_reflection_params"),
        size: REFRACTIVE_REFLECTION_PERSISTENT_BYTES,
        usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

#[cfg(not(fold_scene_inputs))]
pub(super) struct RefractiveInputs<'a> {
    pub(super) layout: &'a gpu::BindGroupLayout,
    pub(super) params_buffer: &'a gpu::Buffer,
    pub(super) scene_color: &'a gpu::TextureView,
    pub(super) scene_color_sampler: &'a gpu::Sampler,
    pub(super) scene_depth: &'a gpu::TextureView,
    pub(super) planar_reflection: &'a gpu::TextureView,
}

#[cfg(not(fold_scene_inputs))]
pub(super) fn materialize_inputs(
    cache: &mut RecentBindGroups<3>,
    device: &gpu::Device,
    queue: &gpu::Queue,
    inputs: RefractiveInputs<'_>,
    view: [[f32; 4]; 4],
    proj: [[f32; 4]; 4],
    screen_space_active: bool,
    planar_plane: Option<([f32; 3], f32)>,
) -> gpu::BindGroup {
    let planar_plane = planar_plane.map_or([0.0; 4], |(normal, plane_y)| {
        [normal[0], normal[1], normal[2], normal[1] * plane_y]
    });
    let params = RefractiveReflectionParams {
        view,
        proj,
        params: [
            if screen_space_active { 1.0 } else { 0.0 },
            REFRACTIVE_REFLECTION_MAX_DISTANCE,
            REFRACTIVE_REFLECTION_STEPS,
            REFRACTIVE_REFLECTION_MAX_ROUGHNESS,
        ],
        planar_plane,
    };
    queue.write_buffer(inputs.params_buffer, 0, bytemuck::bytes_of(&params));
    let views = [
        inputs.scene_color,
        inputs.scene_depth,
        inputs.planar_reflection,
    ];
    cache.get(views, || {
        device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("scene_refractive_inputs_bg"),
            layout: inputs.layout,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu::BindingResource::TextureView(inputs.scene_color),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu::BindingResource::Sampler(inputs.scene_color_sampler),
                },
                gpu::BindGroupEntry {
                    binding: 2,
                    resource: gpu::BindingResource::TextureView(inputs.scene_depth),
                },
                gpu::BindGroupEntry {
                    binding: 3,
                    resource: inputs.params_buffer.as_entire_binding(),
                },
                gpu::BindGroupEntry {
                    binding: 4,
                    resource: gpu::BindingResource::TextureView(inputs.planar_reflection),
                },
            ],
        })
    })
}

impl Renderer {
    pub(super) fn refractive_reflection_source_name(&self) -> &'static str {
        #[cfg(fold_scene_inputs)]
        {
            return "environment";
        }
        #[cfg(not(fold_scene_inputs))]
        if self.scene_refractive_inputs_layout.is_some() {
            if self.planar_probes.iter().any(Option::is_some) {
                "planar-then-screen-space-then-environment"
            } else if self.ssr_enabled {
                "screen-space-then-environment"
            } else {
                "environment-runtime-fallback"
            }
        } else {
            "environment"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startup_gate_defaults_on_and_accepts_documented_false_values() {
        assert!(enabled_from(None));
        assert!(enabled_from(Some("yes")));
        for value in ["0", "off", " false ", "DISABLED"] {
            assert!(!enabled_from(Some(value)), "{value}");
        }
    }

    #[test]
    fn reflection_uniform_abi_is_exactly_one_hundred_sixty_bytes() {
        assert_eq!(REFRACTIVE_REFLECTION_PERSISTENT_BYTES, 160);
    }
}
