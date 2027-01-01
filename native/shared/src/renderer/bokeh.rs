//! Variable-resolution depth of field. Keep the two layers separate until the full-size resolve.
use super::{postfx_chain::PostFxSource, Renderer, HDR_FORMAT};
use crate::{device_class::DeviceClass, gpu, profiler::Profiler};
use std::cell::OnceCell;

const SHADER: &str = include_str!("shaders/bokeh.wgsl");

// Visit every texel under the aperture. Keep the work bounded at large radii
// by halving the grid again when the disc would outgrow the kernel.
const MAX_RADIUS: i32 = 8;
const QUADRANT: usize = 56;

// On the half grid a full disc is up to 225 texels for every cell, several milliseconds on a large
// window. Past this radius (69 texels) the gather reads only the 6x6 texels round the cell one by
// one, where outlines and small discs need them. Farther out it reads 2x2 blocks (`reduce_block`).
const EVERY_TEXEL_RADIUS: f32 = 4.;
/// The most blocks for a radius of `MAX_RADIUS`, and so the length of the shader's table.
const BLOCKS: usize = 60;
/// How far outside the radius the centre of a block may lie: its nearest texel is half a diagonal
/// nearer, and reaches another half.
const BLOCK_REACH: f32 = 1.21;

fn limits_taps(scale: u32, radius: f32) -> bool {
    scale == 2 && radius > EVERY_TEXEL_RADIUS
}

fn grid_scale(class: DeviceClass, radius: f32) -> u32 {
    let limit = if class == DeviceClass::MobileMid {
        5.
    } else {
        MAX_RADIUS as f32
    };
    let mut scale = 2;
    while radius > limit * scale as f32 {
        scale *= 2;
    }
    scale
}

pub(super) struct Bokeh {
    enabled: bool,
    class: DeviceClass,
    warned: bool,
    lens: Option<[f32; 3]>,
    /// Gather every texel at any radius, the reference of the tests. `BLOOM_PERF_OFF=bokeh_taps`
    /// does the same in a game.
    every_texel: bool,
    targets: Targets,
    passes: OnceCell<Passes>,
    bindings: [OnceCell<Bindings>; PostFxSource::COUNT],
}

impl Bokeh {
    pub(super) fn new(device: &gpu::Device) -> Self {
        Self {
            enabled: false,
            class: crate::device_class::device_class(),
            warned: false,
            lens: None,
            every_texel: false,
            targets: Targets::new(device, (1, 1), 2, false),
            passes: OnceCell::new(),
            bindings: Default::default(),
        }
    }

    pub(super) fn invalidate(&mut self) {
        self.bindings = Default::default();
    }

    fn scale(&self, focus: f32, aperture: f32) -> f32 {
        match self.lens {
            Some([f, n, h]) if focus > f => f * f / (n * (focus - f) * h),
            _ => aperture,
        }
    }
}

impl Renderer {
    /// Select bokeh without changing the game's DoF switch or aperture.
    pub fn set_dof_bokeh(&mut self, enabled: bool) {
        self.bokeh.enabled = enabled;
        if enabled && self.bokeh.class == DeviceClass::MobileLow && !self.bokeh.warned {
            crate::ffi::log_error("bloom: MobileLow uses the original depth of field gather");
            self.bokeh.warned = true;
        }
    }

    /// Convert the lens to metres once. Recompute the scale when focus changes.
    pub fn set_dof_lens(&mut self, focal_mm: f32, f_number: f32, sensor_height_mm: f32) {
        self.bokeh.lens = (f_number > 0.0 && focal_mm > 0.0 && sensor_height_mm > 0.0).then_some([
            focal_mm * 0.001,
            f_number,
            sensor_height_mm * 0.001,
        ]);
    }

    pub(super) fn bokeh_active(&self) -> bool {
        self.bokeh.enabled && self.dof_on() && self.bokeh.class != DeviceClass::MobileLow
    }

    pub(super) fn ensure_bokeh_targets(&mut self, w: u32, h: u32) {
        let size =
            super::target_demand::demand_size(self.bokeh_active(), w.div_ceil(2), h.div_ceil(2));
        let radius = h as f32 * self.dof_max_blur.min(0.05);
        let scale = if self.bokeh_active() {
            grid_scale(self.bokeh.class, radius)
        } else {
            2
        };
        let blocks = self.bokeh_active() && limits_taps(scale, radius / scale as f32);
        let t = &self.bokeh.targets;
        if t.size() != size || t.scale != scale || t.blocks.is_some() != blocks {
            self.bokeh.invalidate();
            self.bokeh.targets = Targets::new(&self.device, size, scale, blocks);
        }
    }

    pub(super) fn record_bokeh(
        &self,
        encoder: &mut gpu::CommandEncoder,
        profiler: &mut Profiler,
        source: PostFxSource,
        color: &gpu::TextureView,
        dst: usize,
    ) {
        let b = &self.bokeh;
        let t = &b.targets;
        let p = b.passes.get_or_init(|| Passes::new(&self.device));
        let g = b.bindings[source as usize].get_or_init(|| {
            p.bind(
                &self.device,
                t,
                color,
                &self.depth_view,
                &self.taa_depth_history_views[dst],
            )
        });
        let proj = self.current_proj_matrix;
        let key = matches!(source, PostFxSource::Taa0 | PostFxSource::Taa1);
        let focus = self.dof_focus_distance;
        let height = self.dof_rt_texture.height() as f32 / t.scale as f32;
        let radius = height * self.dof_max_blur.min(0.05);
        let blocks = g
            .blocks
            .as_ref()
            .zip(t.blocks.as_ref())
            .filter(|_| !b.every_texel && super::perf_ab::enabled("bokeh_taps"));
        let mut taps = [[0.; 4]; BLOCKS];
        let count = if blocks.is_some() {
            taps = *block_kernel();
            block_count(radius)
        } else {
            let kernel = kernel();
            taps[..QUADRANT].copy_from_slice(kernel);
            kernel.partition_point(|tap| tap[2] < radius + 0.5)
        };
        let lens = b.lens.is_some_and(|[f, _, _]| focus > f);
        p.params.write(
            &self.queue,
            &Params {
                circle: [
                    focus,
                    b.scale(focus, self.dof_aperture),
                    self.dof_max_blur.min(0.05),
                    height,
                ],
                band: [
                    self.dof_sharp_range[0],
                    self.dof_sharp_range[1],
                    if lens { 0.00001 } else { 0.1 },
                    count as f32,
                ],
                projection: [proj[2][2], proj[3][2], proj[3][3], key as u8 as f32],
                // Same composed-UV offset as TAA. The Y axis flips after projection.
                jitter: [
                    -0.5 * self.current_jitter_ndc[0],
                    0.5 * self.current_jitter_ndc[1],
                    1. / t.scale as f32,
                    0.,
                ],
                kernel: taps,
            },
        );
        let mut draw = |stage: &Stage,
                        group: &gpu::BindGroup,
                        a: &gpu::TextureView,
                        second: Option<&gpu::TextureView>| {
            let attachment = |v| {
                Some(gpu::ColorTarget::new(
                    v,
                    gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                    gpu::StoreOp::Store,
                ))
            };
            let outputs = [attachment(a), second.and_then(attachment)];
            let mut pass = encoder.begin_render(&gpu::RenderTargets {
                label: Some(stage.label),
                color: &outputs[..if second.is_some() { 2 } else { 1 }],
                depth: None,
                timestamps: profiler.pass_timestamp_writes(stage.label),
            });
            pass.set_pipeline(&stage.pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.draw(0..3, 0..1);
        };
        draw(&p.prefilter, &g.prefilter, &t.levels[0].view, None);
        for (binding, output) in g.mips.iter().zip(&t.levels[1..]) {
            draw(&p.mip, binding, &output.view, None);
        }
        if let Some((groups, output)) = blocks {
            draw(&p.blocks, &groups.reduce, &output.view, None);
            draw(
                &p.gather_blocks,
                &groups.gather,
                &t.far.view,
                Some(&t.near.view),
            );
        } else {
            draw(&p.gather, &g.gather, &t.far.view, Some(&t.near.view));
        }
        draw(&p.composite, &g.composite, &self.dof_rt_view, None);
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    circle: [f32; 4],
    band: [f32; 4],
    projection: [f32; 4],
    jitter: [f32; 4],
    kernel: [[f32; 4]; BLOCKS],
}

// A regular grid integrates constant areas exactly, including the centre.
// Only cells crossing the boundary of the circle get fractional weight.
// Store one quadrant excluding the origin. Rotating it four ways in WGSL
// lets the GPU issue four independent loads per loop iteration.
fn kernel() -> &'static [[f32; 4]; QUADRANT] {
    use std::sync::OnceLock;
    static GRID: OnceLock<[[f32; 4]; QUADRANT]> = OnceLock::new();
    GRID.get_or_init(|| {
        let mut result = [[0.; 4]; QUADRANT];
        let mut i = 0;
        for y in 0..=MAX_RADIUS {
            for x in 1..=MAX_RADIUS {
                let d = ((x * x + y * y) as f32).sqrt();
                if d < MAX_RADIUS as f32 + 0.5 {
                    result[i] = [x as f32, y as f32, d, 0.];
                    i += 1;
                }
            }
        }
        assert_eq!(i, QUADRANT);
        result.sort_by(|a, b| a[2].total_cmp(&b[2]));
        result
    })
}

// The 2x2 blocks beyond the 3x3 round the cell, by the distance of their centres, for a cell that
// is the first texel of its own block. The shader mirrors them for the other three. Offsets are in
// blocks, distances in texels.
fn block_kernel() -> &'static [[f32; 4]; BLOCKS] {
    use std::sync::OnceLock;
    static TABLE: OnceLock<[[f32; 4]; BLOCKS]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut all = Vec::new();
        for y in -6i32..=6 {
            for x in -6i32..=6 {
                if x.abs().max(y.abs()) > 1 {
                    let d = (2. * x as f32 + 0.5).hypot(2. * y as f32 + 0.5);
                    all.push([x as f32, y as f32, d, 0.]);
                }
            }
        }
        all.sort_by(|a, b| a[2].total_cmp(&b[2]));
        std::array::from_fn(|i| all[i])
    })
}

/// How many blocks a radius needs. The shader reads four in a turn.
fn block_count(radius: f32) -> usize {
    block_kernel()
        .partition_point(|block| block[2] < radius + BLOCK_REACH)
        .next_multiple_of(4)
}

struct Target {
    texture: gpu::Texture,
    view: gpu::TextureView,
}

struct Targets {
    scale: u32,
    levels: Vec<Target>,
    /// The 2x2 blocks of the limited gather and a border of one, if the radius needs them.
    blocks: Option<Target>,
    far: Target,
    near: Target,
}

impl Targets {
    fn size(&self) -> (u32, u32) {
        let pre = &self.levels[0].texture;
        (pre.width(), pre.height())
    }

    fn new(device: &gpu::Device, size: (u32, u32), scale: u32, blocks: bool) -> Self {
        let make = |name, (width, height)| {
            let texture = device.create_texture(&gpu::TextureDescriptor {
                label: Some(name),
                size: gpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: gpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage: gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&Default::default());
            Target { texture, view }
        };
        // Round up each level so odd edges survive the 2x2 reductions.
        let mut grid = size;
        let mut levels = vec![make("bokeh color and circle", size)];
        for _ in 1..scale.ilog2() {
            grid = (grid.0.div_ceil(2), grid.1.div_ceil(2));
            levels.push(make("bokeh downsample", grid));
        }
        Self {
            scale,
            levels,
            blocks: blocks.then(|| {
                make(
                    "bokeh blocks",
                    (grid.0.div_ceil(2) + 2, grid.1.div_ceil(2) + 2),
                )
            }),
            far: make("far gather", grid),
            near: make("near gather", grid),
        }
    }
}

struct Stage {
    label: &'static str,
    layout: gpu::BindGroupLayout,
    pipeline: gpu::RenderPipeline,
    slots: &'static [u32],
}

struct Passes {
    params: gpu::FrameBuffer<Params>,
    sampler: gpu::Sampler,
    prefilter: Stage,
    mip: Stage,
    gather: Stage,
    blocks: Stage,
    gather_blocks: Stage,
    composite: Stage,
}

struct Bindings {
    prefilter: gpu::BindGroup,
    mips: Vec<gpu::BindGroup>,
    gather: gpu::BindGroup,
    blocks: Option<BlockBindings>,
    composite: gpu::BindGroup,
}

struct BlockBindings {
    reduce: gpu::BindGroup,
    gather: gpu::BindGroup,
}

impl Passes {
    fn new(device: &gpu::Device) -> Self {
        let shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("bokeh"),
            source: gpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let stage = |label, entry, slots: &'static [u32], formats: &[gpu::TextureFormat]| {
            let entries: Vec<_> = slots
                .iter()
                .map(|&binding| gpu::BindGroupLayoutEntry {
                    binding,
                    visibility: gpu::ShaderStages::FRAGMENT,
                    ty: match binding {
                        0 => gpu::BindingType::Buffer {
                            ty: gpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        2 => gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
                        _ => gpu::BindingType::Texture {
                            sample_type: if binding == 3 {
                                gpu::TextureSampleType::Depth
                            } else {
                                gpu::TextureSampleType::Float { filterable: true }
                            },
                            view_dimension: gpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                    },
                    count: None,
                })
                .collect();
            let layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
                label: Some(entry),
                entries: &entries,
            });
            let pl = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
                label: Some(entry),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            let targets: Vec<_> = formats
                .iter()
                .map(|&format| {
                    Some(gpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: gpu::ColorWrites::ALL,
                    })
                })
                .collect();
            let pipeline = device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                vertex: gpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(gpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry),
                    targets: &targets,
                    compilation_options: Default::default(),
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            });
            Stage {
                label,
                layout,
                pipeline,
                slots,
            }
        };
        Self {
            params: device.create_frame_buffer("bokeh"),
            sampler: device.create_sampler(&gpu::SamplerDescriptor {
                label: Some("bokeh bilinear"),
                mag_filter: gpu::FilterMode::Linear,
                min_filter: gpu::FilterMode::Linear,
                ..Default::default()
            }),
            prefilter: stage("dof_prefilter", "prefilter", &[0, 1, 3, 4], &[HDR_FORMAT]),
            mip: stage("dof_prefilter", "downsample", &[1], &[HDR_FORMAT]),
            gather: stage("dof_gather", "gather", &[0, 1], &[HDR_FORMAT, HDR_FORMAT]),
            // Named like the gather, so that the row of `dof_gather` is the whole cost of either.
            blocks: stage("dof_gather", "reduce_block", &[1], &[HDR_FORMAT]),
            gather_blocks: stage(
                "dof_gather",
                "gather_blocks",
                &[0, 1, 5],
                &[HDR_FORMAT, HDR_FORMAT],
            ),
            composite: stage(
                "dof_composite",
                "composite",
                &[0, 1, 2, 3, 4, 5, 6],
                &[HDR_FORMAT],
            ),
        }
    }

    fn bind(
        &self,
        device: &gpu::Device,
        t: &Targets,
        color: &gpu::TextureView,
        depth: &gpu::TextureView,
        key: &gpu::TextureView,
    ) -> Bindings {
        let group = |stage: &Stage, input: &gpu::TextureView, extra: &[&gpu::TextureView]| {
            let entries: Vec<_> = stage
                .slots
                .iter()
                .map(|&binding| gpu::BindGroupEntry {
                    binding,
                    resource: match binding {
                        0 => self.params.as_entire_binding(),
                        1 => gpu::BindingResource::TextureView(input),
                        2 => gpu::BindingResource::Sampler(&self.sampler),
                        3 => gpu::BindingResource::TextureView(depth),
                        4 => gpu::BindingResource::TextureView(key),
                        i => gpu::BindingResource::TextureView(extra[i as usize - 5]),
                    },
                })
                .collect();
            device.create_bind_group(&gpu::BindGroupDescriptor {
                label: Some(stage.label),
                layout: &stage.layout,
                entries: &entries,
            })
        };
        let source = &t.levels.last().unwrap().view;
        Bindings {
            prefilter: group(&self.prefilter, color, &[]),
            mips: t
                .levels
                .iter()
                .take(t.levels.len() - 1)
                .map(|level| group(&self.mip, &level.view, &[]))
                .collect(),
            gather: group(&self.gather, source, &[]),
            blocks: t.blocks.as_ref().map(|blocks| BlockBindings {
                reduce: group(&self.blocks, source, &[]),
                gather: group(&self.gather_blocks, source, &[&blocks.view]),
            }),
            composite: group(&self.composite, color, &[&t.far.view, &t.near.view]),
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "bokeh_tests.rs"]
mod tests;
