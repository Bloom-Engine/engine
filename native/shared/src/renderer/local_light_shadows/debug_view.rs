//! The local-light shadow debug view (issue #874): the lamps' shadow term on
//! screen in place of the picture, all lamps together, one lamp, or the cube
//! face each pixel falls in. Chosen with `Renderer::set_debug_view` or
//! `BLOOM_DEBUG_VIEW` (`renderer/debug_view.rs`).
//!
//! One full-screen pass after the final composite and the game's post-passes,
//! before the 2D overlay, so a screenshot or a quality capture holds it. It
//! reads the depth buffer and this frame's shadow maps and parameters, and
//! runs `local_light_shadow_slot` from `material_helper.wgsl`, the lookup the
//! lit passes make. Nothing is built before the view is first switched on, and
//! with it off no pass runs.

use super::super::debug_view::DebugViewMode;
use super::super::Renderer;
use super::{LocalLightShadows, MATERIAL_HELPER, MAX_LIGHTS};
use crate::gpu;

const SHADER: &str = include_str!("../../../shaders/local_shadows/debug_view.wgsl");
/// Swatch size of the face view's legend, in pixels.
const LEGEND_SWATCH: u32 = 24;

/// The source the pass compiles: the sampling helper, then the view.
pub(crate) fn shader_source() -> String {
    format!("{MATERIAL_HELPER}\n{SHADER}")
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    inv_vp: [[f32; 4]; 4],
    camera: [f32; 4],
    words: [u32; 4],
    slots: [u32; MAX_LIGHTS],
    viewport: [f32; 4],
}

/// The slots the view reads this frame, and what to tell about them.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Selection {
    pub slots: Vec<u32>,
    /// For one lamp: its index among the lamps asked for a shadow this
    /// frame, its index among the frame's point lights, and its place; None
    /// when there is no such lamp.
    pub lamp: Option<(u16, [f32; 3])>,
    pub asked: usize,
}

impl LocalLightShadows {
    /// The slots sampled this frame for the lamps asked for a shadow: all of
    /// them (`index` None, each cube once), or the one of the `index`-th lamp
    /// (in the order the game asked, from 0). A lamp left without a cube this
    /// frame, or an index past the last lamp, has none.
    pub(crate) fn debug_selection(&self, index: Option<usize>) -> Selection {
        let entry = |light: u16| {
            self.uploaded
                .as_ref()
                .map_or(0, |params| params.light_slot[light as usize][0])
        };
        let mut selection = Selection {
            asked: self.requests.len(),
            ..Selection::default()
        };
        match index {
            None => {
                for request in &self.requests {
                    let slot = entry(request.light_index);
                    if slot != 0 && !selection.slots.contains(&(slot - 1)) {
                        selection.slots.push(slot - 1);
                    }
                }
            }
            Some(index) => {
                if let Some(request) = self.requests.get(index) {
                    selection.lamp = Some((request.light_index, request.position));
                    let slot = entry(request.light_index);
                    if slot != 0 {
                        selection.slots.push(slot - 1);
                    }
                }
            }
        }
        selection.slots.truncate(MAX_LIGHTS);
        selection
    }
}

pub(crate) struct Pass {
    pipeline: gpu::RenderPipeline,
    view_layout: gpu::BindGroupLayout,
    maps_layout: gpu::BindGroupLayout,
    params: gpu::Buffer,
    srgb: bool,
    /// What was last told on stderr, so a change is told once.
    told: Option<(DebugViewMode, Selection)>,
}

impl Pass {
    fn new(device: &gpu::Device, format: gpu::TextureFormat) -> Self {
        let fragment = gpu::ShaderStages::FRAGMENT;
        let view_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("local_shadow_debug_view"),
            entries: &[
                gpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: fragment,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Depth,
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: fragment,
                    ty: gpu::BindingType::Buffer {
                        ty: gpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                gpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: fragment,
                    ty: gpu::BindingType::Sampler(gpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        let maps_layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("local_shadow_debug_view_maps"),
            entries: &super::material_layout_entries(),
        });
        let shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("local_shadow_debug_view"),
            source: gpu::ShaderSource::Wgsl(shader_source().into()),
        });
        let layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: Some("local_shadow_debug_view"),
            bind_group_layouts: &[Some(&view_layout), Some(&maps_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
            label: Some("local_shadow_debug_view"),
            layout: Some(&layout),
            vertex: gpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(gpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(gpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: gpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: gpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: gpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let params = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("local_shadow_debug_view"),
            size: std::mem::size_of::<Params>() as u64,
            usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            pipeline,
            view_layout,
            maps_layout,
            params,
            srgb: matches!(
                format,
                gpu::TextureFormat::Bgra8UnormSrgb | gpu::TextureFormat::Rgba8UnormSrgb
            ),
            told: None,
        }
    }
}

/// One line on stderr when what the view shows changes.
fn tell(mode: DebugViewMode, selection: &Selection) {
    let what = match mode {
        DebugViewMode::LocalShadows { index: None } => {
            "local_shadows (all lamps, the product of their terms)".to_owned()
        }
        DebugViewMode::LocalShadows { index: Some(i) } => format!("local_shadows lamp {i}"),
        DebugViewMode::LocalShadowFaces { index } => format!("local_shadow_faces lamp {index}"),
        DebugViewMode::Off | DebugViewMode::ContactOcclusion => return,
    };
    let lamp = match (mode, selection.lamp) {
        (DebugViewMode::LocalShadows { index: None }, _) => String::new(),
        (_, Some((light, p))) => format!(
            ", point light {light} at ({:.2}, {:.2}, {:.2})",
            p[0], p[1], p[2]
        ),
        (_, None) => format!(", no such lamp ({} asked for a shadow)", selection.asked),
    };
    eprintln!(
        "bloom: debug view {what}{lamp}: {} cube(s) {:?}, {} lamp(s) asked for a shadow",
        selection.slots.len(),
        selection.slots,
        selection.asked
    );
}

impl Renderer {
    /// Draw the local-light shadow view over `output_view`. Does nothing
    /// where this build or device carries no local-light shadows.
    pub(in crate::renderer) fn record_local_shadow_debug_view(
        &mut self,
        encoder: &mut gpu::CommandEncoder,
        output_view: &gpu::TextureView,
        mode: DebugViewMode,
    ) {
        let index = match mode {
            DebugViewMode::Off | DebugViewMode::ContactOcclusion => return,
            DebugViewMode::LocalShadows { index } => index,
            DebugViewMode::LocalShadowFaces { index } => Some(index),
        };
        // split screen: this view's rectangle
        let rect = self
            .split
            .active
            .then(|| self.split_view_rect_px(self.split.index));
        let (width, height) = rect.map_or(
            (self.surface_config.width, self.surface_config.height),
            |(_, _, w, h)| (w, h),
        );
        let lights = &self.shadow_map.local_lights;
        let Some((maps, sampling)) = lights.material_resources() else {
            return;
        };
        let selection = lights.debug_selection(index.map(|i| i as usize));
        let pass = self
            .debug_view
            .local_shadows
            .get_or_insert_with(|| Pass::new(&self.device, self.output_format));
        if pass.told.as_ref() != Some(&(mode, selection.clone())) {
            tell(mode, &selection);
            pass.told = Some((mode, selection.clone()));
        }
        let mut slots = [0u32; MAX_LIGHTS];
        slots[..selection.slots.len()].copy_from_slice(&selection.slots);
        let camera = self.current_camera_pos;
        let params = Params {
            inv_vp: super::super::util::mat4_transpose(self.current_inv_vp_matrix),
            camera: [camera[0], camera[1], camera[2], 1.0],
            words: [
                match mode {
                    DebugViewMode::LocalShadowFaces { .. } => 2,
                    _ => 1,
                },
                selection.slots.len() as u32,
                u32::from(pass.srgb),
                LEGEND_SWATCH,
            ],
            slots,
            viewport: [width as f32, height as f32, 0.0, 0.0],
        };
        self.queue
            .write_buffer(&pass.params, 0, bytemuck::bytes_of(&params));
        // (made each frame the view is on: the maps are reallocated when a game
        // changes the lamps' resolution, and this costs nothing with the view off)
        let view_group = self.device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("local_shadow_debug_view"),
            layout: &pass.view_layout,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: gpu::BindingResource::TextureView(&self.depth_view),
                },
                gpu::BindGroupEntry {
                    binding: 1,
                    resource: pass.params.as_entire_binding(),
                },
                gpu::BindGroupEntry {
                    binding: 2,
                    resource: gpu::BindingResource::Sampler(&self.shadow_map.sampler),
                },
            ],
        });
        let maps_group = self.device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("local_shadow_debug_view_maps"),
            layout: &pass.maps_layout,
            entries: &[
                gpu::BindGroupEntry {
                    binding: super::MATERIAL_TEXTURE_BINDING,
                    resource: gpu::BindingResource::TextureView(maps),
                },
                gpu::BindGroupEntry {
                    binding: super::MATERIAL_PARAMS_BINDING,
                    resource: sampling.as_entire_binding(),
                },
            ],
        });
        let mut render = encoder.begin_render(&gpu::RenderTargets {
            label: Some("local_shadow_debug_view"),
            color: &[Some(gpu::ColorTarget::new(
                output_view,
                gpu::LoadOp::Load,
                gpu::StoreOp::Store,
            ))],
            depth: None,
            timestamps: None,
        });
        if let Some((x, y, w, h)) = rect {
            render.set_viewport(x as f32, y as f32, w as f32, h as f32, 0.0, 1.0);
            render.set_scissor_rect(x, y, w, h);
        }
        render.set_pipeline(&pass.pipeline);
        render.set_bind_group(0, &view_group, &[]);
        render.set_bind_group(1, &maps_group, &[]);
        render.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_debug_view_shader_parses() {
        gpu::naga::front::wgsl::parse_str(&shader_source())
            .unwrap_or_else(|error| panic!("local shadow debug view WGSL failed: {error}"));
    }

    #[test]
    fn the_parameter_block_matches_the_shader() {
        // mat4 + vec4 + vec4<u32> + array<vec4<u32>, 2> + vec4
        assert_eq!(std::mem::size_of::<Params>(), 64 + 16 + 16 + 32 + 16);
        assert_eq!(MAX_LIGHTS, 8);
    }
}
