use super::*;
use crate::compressed_texture::{BlockFormat, CompressedArray};
use std::borrow::Cow;

type Arrays<'a> = [(gpu::TextureFormat, Cow<'a, [u8]>); 3];

/// Validate the complete package before creating any GPU resources. Keep
/// authored levels even on the software path: all arrays must agree on mip.
pub(super) fn arrays(spec: Spec, bytes: &[u8], features: gpu::Features) -> Option<Arrays<'_>> {
    let n = spec.texels();
    let mut data = &bytes[HEADER..];
    let mut result: Arrays = [
        (gpu::TextureFormat::Rgba8UnormSrgb, Cow::default()),
        (gpu::TextureFormat::Rgba8Unorm, Cow::default()),
        (gpu::TextureFormat::R16Float, Cow::default()),
    ];
    let mut family = None;
    for (i, (format, payload)) in result[..2].iter_mut().enumerate() {
        if bytes.starts_with(MAGIC) {
            *payload = Cow::Borrowed(&data[..4 * n]);
            data = &data[4 * n..];
            continue;
        }
        let len = u32::from_le_bytes(data.get(..4)?.try_into().ok()?) as usize;
        let (file, rest) = data[4..].split_at_checked(len)?;
        data = rest;
        let array = CompressedArray::from_ktx2(file)?;
        if array.width != spec.size
            || array.height != spec.size
            || array.layers != spec.grid.pow(2)
            || array.srgb != (i == 0)
            || array.levels.len() != spec.size.ilog2() as usize + 1
            || !matches!(
                array.format,
                BlockFormat::Bc7
                    | BlockFormat::Astc {
                        width: 4,
                        height: 4
                    }
            )
            || family
                .replace(array.format)
                .is_some_and(|f| f != array.format)
        {
            return None;
        }
        let direct = texture_store::block_format_supported(features, array.format);
        if direct {
            *format = array.format.array_texture_format(array.srgb)?;
        }
        let mut chain = Vec::with_capacity(if direct { n } else { 4 * n });
        for layer in 0..array.layers {
            for level in 0..array.levels.len() {
                if direct {
                    chain.extend_from_slice(array.layer(level, layer)?);
                } else {
                    #[cfg(any(feature = "image-extras", feature = "models3d"))]
                    chain.extend(array.decode_rgba8(level, layer)?);
                    #[cfg(not(any(feature = "image-extras", feature = "models3d")))]
                    return None;
                }
            }
        }
        *payload = Cow::Owned(chain);
    }
    result[2].1 = Cow::Borrowed(data);
    (data.len() == 2 * n).then_some(result)
}

impl System {
    pub(super) fn new(r: &Renderer) -> Self {
        let device = &r.device;
        let entries: [_; 5] = from_fn(|i| gpu::BindGroupLayoutEntry {
            binding: i as u32,
            visibility: if i == 0 {
                gpu::ShaderStages::VERTEX_FRAGMENT
            } else {
                gpu::ShaderStages::FRAGMENT
            },
            count: None,
            ty: match i {
                0 => gpu::BindingType::Buffer {
                    ty: gpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                4 => gpu::BindingType::Sampler(gpu::SamplerBindingType::Filtering),
                _ => gpu::BindingType::Texture {
                    sample_type: gpu::TextureSampleType::Float { filterable: true },
                    view_dimension: gpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
            },
        });
        let layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("imposter"),
            entries: &entries,
        });
        let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("imposter"),
            source: gpu::ShaderSource::Wgsl(shader(r.shadow_map.virtual_map.requested()).into()),
        });
        Self {
            camera: Cameras::new(r, &layout, &module),
            atmosphere: None,
            atmosphere_error: String::new(),
            caster: make(r, &layout, &module, true, false),
            split_caster: make(r, &layout, &module, true, true),
            layout,
            assets: HashMap::new(),
            next: 1,
            time: 0.,
        }
    }
    fn cameras(&self) -> &Cameras {
        self.atmosphere.as_ref().unwrap_or(&self.camera)
    }

    pub(in crate::renderer) fn split_draw<'a>(
        &'a self,
        pass: &mut gpu::RenderPass<'a>,
        cull: &'a instance_cull::InstanceCull,
        view: usize,
        lighting: Option<&'a gpu::BindGroup>,
    ) {
        let Some(index) = cull.quad() else { return };
        let mut bound = false;
        for batch in cull.batches().filter(|b| b.cascades >= view) {
            let asset = &self.assets[&batch.asset];
            if !bound {
                if let Some(group) = lighting {
                    pass.set_pipeline(&self.cameras().split);
                    pass.set_bind_group(1, group, &[]);
                } else {
                    pass.set_pipeline(&self.split_caster);
                }
                pass.set_index_buffer(index.slice(..), gpu::IndexFormat::Uint16);
                bound = true;
            }
            pass.set_bind_group(0, &asset.groups[view].1, &[]);
            batch.draw_quad(pass, view);
        }
    }
    pub(in crate::renderer) fn split_shadow<'a>(
        &'a self,
        pass: &mut gpu::RenderPass<'a>,
        cull: &'a instance_cull::InstanceCull,
        queue: &gpu::Queue,
        cascade: usize,
        vp: Matrix,
    ) {
        let light = crate::character_shadows::light_dir_of(&vp);
        for b in cull.batches().filter(|b| b.cascades > cascade) {
            self.assets[&b.asset].write(queue, cascade + 1, vp, vp, light, true, 0, light);
        }
        self.split_draw(pass, cull, cascade + 1, None);
    }
    pub(in crate::renderer) fn draw<'a>(
        &'a self,
        pass: &mut gpu::RenderPass<'a>,
        lighting: &'a gpu::BindGroup,
    ) {
        if !self.active() {
            return;
        }
        pass.set_pipeline(&self.cameras().manual);
        pass.set_bind_group(1, lighting, &[]);
        for a in self.assets.values() {
            a.draw(pass, 0)
        }
    }
    pub(in crate::renderer) fn shadow<'a>(
        &'a self,
        pass: &mut gpu::RenderPass<'a>,
        queue: &gpu::Queue,
        cascade: usize,
        vp: Matrix,
    ) {
        pass.set_pipeline(&self.caster);
        for a in self.assets.values() {
            if a.instances.is_empty() {
                continue;
            }
            a.write(
                queue,
                cascade + 1,
                vp,
                vp,
                crate::character_shadows::light_dir_of(&vp),
                true,
                0,
                crate::character_shadows::light_dir_of(&vp),
            );
            a.draw(pass, cascade + 1);
        }
    }
}

impl Asset {
    pub(super) fn new(
        device: &gpu::Device,
        queue: &gpu::Queue,
        spec_layout: &gpu::BindGroupLayout,
        spec: Spec,
        arrays: Arrays<'_>,
    ) -> Self {
        let views = arrays.map(|(format, data)| {
            let tex = device.create_texture_with_data(
                queue,
                &gpu::TextureDescriptor {
                    label: Some("imposter array"),
                    size: gpu::Extent3d {
                        width: spec.size,
                        height: spec.size,
                        depth_or_array_layers: spec.grid * spec.grid,
                    },
                    mip_level_count: spec.size.ilog2() + 1,
                    sample_count: 1,
                    dimension: gpu::TextureDimension::D2,
                    format,
                    usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                },
                gpu::util::TextureDataOrder::LayerMajor,
                &data,
            );
            tex.create_view(&gpu::TextureViewDescriptor {
                dimension: Some(gpu::TextureViewDimension::D2Array),
                ..Default::default()
            })
        });
        let sampler = device.create_sampler(&gpu::SamplerDescriptor {
            min_filter: gpu::FilterMode::Linear,
            mag_filter: gpu::FilterMode::Linear,
            ..Default::default()
        });
        let groups = from_fn(|_| {
            let buf = device.create_buffer(&gpu::BufferDescriptor {
                label: Some("imposter view"),
                size: 192,
                usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let entries: [_; 5] = from_fn(|i| gpu::BindGroupEntry {
                binding: i as u32,
                resource: match i {
                    0 => buf.as_entire_binding(),
                    4 => gpu::BindingResource::Sampler(&sampler),
                    _ => gpu::BindingResource::TextureView(&views[i - 1]),
                },
            });
            let group = device.create_bind_group(&gpu::BindGroupDescriptor {
                label: Some("imposter view"),
                layout: spec_layout,
                entries: &entries,
            });
            (buf, group)
        });
        Self {
            spec,
            groups,
            views,
            instances: Vec::new(),
            directions: spec.directions(),
            keys: Vec::new(),
            buffer: None,
            history: HashMap::new(),
            levels: HashMap::new(),
        }
    }
    pub(super) fn write(
        &self,
        queue: &gpu::Queue,
        i: usize,
        vp: Matrix,
        prev: Matrix,
        eye: V,
        ortho: bool,
        frame_index: u32,
        light: V,
    ) {
        let mut params = [[0.; 4]; 10];
        params[..4].copy_from_slice(&vp);
        params[4..8].copy_from_slice(&prev);
        params[8] = [
            self.spec.grid as f32,
            self.spec.hemi as u8 as f32,
            self.spec.cutoff,
            ortho as u8 as f32,
        ];
        params[9][..3].copy_from_slice(&eye);
        params[9][3] = (frame_index % 64) as f32;
        let [x, y, z] = self.spec.center;
        let mut data = [[0.; 4]; 12];
        data[0] = [x, y, z, 2. * self.spec.r];
        data[1][..3].copy_from_slice(&light);
        data[2..].copy_from_slice(&params);
        queue.write_buffer(&self.groups[i].0, 0, bytemuck::cast_slice(&data));
    }
    fn draw<'a>(&'a self, pass: &mut gpu::RenderPass<'a>, i: usize) {
        if self.instances.is_empty() {
            return;
        }
        pass.set_bind_group(0, &self.groups[i].1, &[]);
        pass.set_vertex_buffer(0, self.buffer.as_ref().unwrap().0.slice(..));
        pass.draw(0..6, 0..self.instances.len() as u32);
    }
}

pub(super) struct Cameras {
    pub(super) manual: gpu::RenderPipeline,
    pub(super) split: gpu::RenderPipeline,
}
impl Cameras {
    pub(super) fn new(
        r: &Renderer,
        layout: &gpu::BindGroupLayout,
        module: &gpu::ShaderModule,
    ) -> Self {
        Self {
            manual: make(r, layout, module, false, false),
            split: make(r, layout, module, false, true),
        }
    }
}

fn make(
    r: &Renderer,
    layout: &gpu::BindGroupLayout,
    module: &gpu::ShaderModule,
    shadow: bool,
    split: bool,
) -> gpu::RenderPipeline {
    let device = &r.device;
    let groups = [Some(layout), Some(&r.lighting_layout)];
    let pl = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
        label: Some("imposter"),
        bind_group_layouts: &groups[..if shadow { 1 } else { 2 }],
        immediate_size: 0,
    });
    let attrs: [_; 6] = from_fn(|i| gpu::VertexAttribute {
        format: gpu::VertexFormat::Float32x4,
        offset: i as u64 * 16,
        shader_location: i as u32,
    });
    let mut targets = skin_scattering::main_pass_targets(None);
    if cfg!(lean_mrt) {
        targets[1] = None;
        targets[3] = None;
    }
    let manual = [gpu::VertexBufferLayout {
        array_stride: 96,
        step_mode: gpu::VertexStepMode::Instance,
        attributes: &attrs,
    }];
    let instances = [InstanceData3D::desc(), instance_cull::fade_layout()];
    device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
        label: Some(if shadow {
            "imposter shadow"
        } else {
            "imposter camera"
        }),
        layout: Some(&pl),
        vertex: gpu::VertexState {
            module,
            entry_point: Some(if split { "split_vs" } else { "vs" }),
            compilation_options: Default::default(),
            buffers: if split { &instances } else { &manual },
        },
        fragment: Some(gpu::FragmentState {
            module,
            entry_point: Some(if shadow { "caster" } else { "camera" }),
            targets: if shadow { &[] } else { &targets },
            compilation_options: Default::default(),
        }),
        primitive: Default::default(),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
        depth_stencil: Some(gpu::DepthStencilState {
            format: if shadow {
                gpu::TextureFormat::Depth32Float
            } else {
                DEPTH_FORMAT
            },
            depth_write_enabled: Some(true),
            depth_compare: Some(gpu::CompareFunction::Less),
            stencil: Default::default(),
            bias: Default::default(),
        }),
    })
}
