use crate::shader;
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::*;
use std::ops::Deref;
use wgpu::hal::api::Metal;

pub const SIZE: u32 = 512;
pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const ENGINE: &str = include_str!("../../../native/shared/src/renderer/shaders/post_upscale.rs");

pub fn rcas() -> &'static str {
    let from = ENGINE
        .find("RCAS_SHADER_WGSL: &str = \"")
        .expect("RCAS shader")
        + 26;
    &ENGINE[from..from + ENGINE[from..].find("\";").unwrap()]
}

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub pipeline: wgpu::RenderPipeline,
    pub layout: wgpu::BindGroupLayout,
    pub uniform: wgpu::Buffer,
    pub sampler: wgpu::Sampler,
}

impl Gpu {
    pub fn new() -> Self {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::METAL,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter =
            pollster::block_on(instance.request_adapter(&Default::default())).expect("adapter");
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).expect("device");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(rcas().into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(FORMAT.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&uniform, 0, bytemuck::bytes_of(&[0.8f32, 0.0, 0.0, 0.0]));
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            layout: pipeline.get_bind_group_layout(0),
            device,
            queue,
            pipeline,
            uniform,
            sampler,
        }
    }

    pub fn texture(&self) -> wgpu::Texture {
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::all()
                & !wgpu::TextureUsages::TRANSIENT
                & !wgpu::TextureUsages::STORAGE_ATOMIC,
            view_formats: &[],
        })
    }

    /// Noise over a gradient, above and below 1.
    pub fn picture(&self) -> wgpu::Texture {
        let texture = self.texture();
        let mut state = 1u32;
        let texels: Vec<u16> = (0..SIZE * SIZE * 4)
            .map(|i| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                0x3000 + ((i / 4 % SIZE) * 6) as u16 + (state >> 21) as u16 * 2
            })
            .collect();
        self.queue.write_texture(
            texture.as_image_copy(),
            bytemuck::cast_slice(&texels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(SIZE * 8),
                rows_per_image: None,
            },
            texture.size(),
        );
        texture
    }

    pub fn bind(&self, input: &wgpu::Texture) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(
                        &input.create_view(&Default::default()),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        })
    }

    pub fn encoder(&self) -> wgpu::CommandEncoder {
        self.device.create_command_encoder(&Default::default())
    }

    pub fn draw(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        from: &wgpu::Texture,
        to: &wgpu::Texture,
    ) {
        let (bind, view) = (self.bind(from), to.create_view(&Default::default()));
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.draw(0..3, 0..1);
    }

    fn read(&self, texture: &wgpu::Texture) -> Vec<u16> {
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (SIZE * SIZE * 8) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.encoder();
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(SIZE * 8),
                    rows_per_image: None,
                },
            },
            texture.size(),
        );
        self.queue.submit([encoder.finish()]);
        buffer.map_async(wgpu::MapMode::Read, .., |r| r.unwrap());
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let data = buffer.slice(..).get_mapped_range();
        bytemuck::cast_slice(&data).to_vec()
    }
}

/// The same pass from the same WGSL, in Metal.
pub struct Native {
    pub device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub pipeline: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    fragment: Retained<ProtocolObject<dyn MTLFunction>>,
    uniform: Retained<ProtocolObject<dyn MTLBuffer>>,
    sampler: Retained<ProtocolObject<dyn MTLSamplerState>>,
}

/// An argument buffer and what it refers to.
pub struct Group {
    pub arguments: Retained<ProtocolObject<dyn MTLBuffer>>,
    texture: Retained<ProtocolObject<dyn MTLTexture>>,
    uniform: Retained<ProtocolObject<dyn MTLBuffer>>,
}

pub fn raw(texture: &wgpu::Texture) -> Retained<ProtocolObject<dyn MTLTexture>> {
    let hal = unsafe { texture.as_hal::<Metal>() }.expect("a Metal texture");
    let hal: &wgpu::hal::metal::Texture = hal.deref();
    use objc2::Message;
    hal.raw_handle().retain()
}

pub fn compile(
    device: &ProtocolObject<dyn MTLDevice>,
    entry: &shader::Entry,
) -> Result<Retained<ProtocolObject<dyn MTLFunction>>, String> {
    let options = MTLCompileOptions::new();
    options.setLanguageVersion(MTLLanguageVersion::Version3_0);
    options.setPreserveInvariance(true);
    device
        .newLibraryWithSource_options_error(&NSString::from_str(&entry.source), Some(&options))
        .map_err(|e| e.localizedDescription().to_string())?
        .newFunctionWithName(&NSString::from_str(&entry.name))
        .ok_or_else(|| format!("no function {}", entry.name))
}

impl Native {
    pub fn new(gpu: &Gpu) -> Self {
        let device = unsafe { gpu.device.as_hal::<Metal>() }
            .unwrap()
            .raw_device()
            .clone();
        let entries = shader::translate(rcas(), true).expect("translation");
        let function = |name: &str| {
            let entry = entries
                .iter()
                .find(|e| e.name == name)
                .expect("entry point");
            compile(&device, entry).unwrap_or_else(|e| panic!("{e}\n{}", entry.source))
        };
        let (vertex, fragment) = (function("vs_main"), function("fs_main"));
        let descriptor = MTLRenderPipelineDescriptor::new();
        descriptor.setVertexFunction(Some(&vertex));
        descriptor.setFragmentFunction(Some(&fragment));
        unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) }
            .setPixelFormat(MTLPixelFormat::RGBA16Float);
        let pipeline = device
            .newRenderPipelineStateWithDescriptor_error(&descriptor)
            .expect("pipeline");
        let uniform = device
            .newBufferWithLength_options(16, MTLResourceOptions::StorageModeShared)
            .unwrap();
        unsafe {
            uniform
                .contents()
                .cast::<[f32; 4]>()
                .write([0.8, 0.0, 0.0, 0.0])
        };
        let sampler = MTLSamplerDescriptor::new();
        sampler.setMinFilter(MTLSamplerMinMagFilter::Linear);
        sampler.setMagFilter(MTLSamplerMinMagFilter::Linear);
        sampler.setSupportArgumentBuffers(true);
        Self {
            sampler: device.newSamplerStateWithDescriptor(&sampler).unwrap(),
            device,
            pipeline,
            fragment,
            uniform,
        }
    }

    pub fn group(&self, input: &wgpu::Texture) -> Group {
        let texture = raw(input);
        unsafe {
            let encoder = self.fragment.newArgumentEncoderWithBufferIndex(0);
            let arguments = self
                .device
                .newBufferWithLength_options(
                    encoder.encodedLength(),
                    MTLResourceOptions::StorageModeShared,
                )
                .unwrap();
            encoder.setArgumentBuffer_offset(Some(&arguments), 0);
            encoder.setBuffer_offset_atIndex(Some(&self.uniform), 0, 0);
            encoder.setTexture_atIndex(Some(&texture), 1);
            encoder.setSamplerState_atIndex(Some(&self.sampler), 2);
            Group {
                arguments,
                texture,
                uniform: self.uniform.clone(),
            }
        }
    }

    pub fn begin(
        &self,
        commands: &ProtocolObject<dyn MTLCommandBuffer>,
        to: &ProtocolObject<dyn MTLTexture>,
    ) -> Retained<ProtocolObject<dyn MTLRenderCommandEncoder>> {
        let descriptor = MTLRenderPassDescriptor::new();
        let target = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
        target.setTexture(Some(to));
        target.setLoadAction(MTLLoadAction::Clear);
        target.setStoreAction(MTLStoreAction::Store);
        commands
            .renderCommandEncoderWithDescriptor(&descriptor)
            .expect("encoder")
    }

    pub fn make_resident(&self, pass: &ProtocolObject<dyn MTLRenderCommandEncoder>, group: &Group) {
        let read = MTLResourceUsage::Read;
        pass.useResource_usage_stages(
            ProtocolObject::from_ref(&*group.texture),
            read,
            MTLRenderStages::Fragment,
        );
        pass.useResource_usage_stages(
            ProtocolObject::from_ref(&*group.uniform),
            read,
            MTLRenderStages::Fragment,
        );
    }

    fn draw(
        &self,
        commands: &ProtocolObject<dyn MTLCommandBuffer>,
        group: &Group,
        to: &ProtocolObject<dyn MTLTexture>,
    ) {
        let pass = self.begin(commands, to);
        pass.setRenderPipelineState(&self.pipeline);
        self.make_resident(&pass, group);
        unsafe {
            pass.setFragmentBuffer_offset_atIndex(Some(&group.arguments), 0, 0);
            pass.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
        }
        pass.endEncoding();
    }
}

pub fn compare(what: &str, a: &[u16], b: &[u16]) -> bool {
    let differ = a.iter().zip(b).filter(|(a, b)| a != b).count();
    let most = a.iter().zip(b).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
    println!(
        "{what}: {differ} of {} channels differ, by at most {most} steps",
        a.len()
    );
    differ == 0
}

pub fn run() {
    let gpu = Gpu::new();
    let native = Native::new(&gpu);
    for entry in shader::translate(rcas(), true).unwrap() {
        let at = entry.source.find("struct BloomGroup").unwrap_or(0);
        let end = entry.source[at..]
            .find("metal::float4 center")
            .map_or(0, |i| at + i);
        if end > at {
            println!("--- {}\n{}...\n", entry.name, &entry.source[at..end]);
        }
    }
    let source = gpu.picture();

    // Three passes, each reading the one before: all wgpu, then the middle one native.
    let frame = |middle_native: bool, known_to_wgpu: bool| {
        let (first, second, third) = (gpu.texture(), gpu.texture(), gpu.texture());
        let mut a = gpu.encoder();
        if known_to_wgpu {
            // wgpu clears a texture it has not seen written; it does not see the native pass.
            gpu.draw(&mut a, &source, &second);
        }
        gpu.draw(&mut a, &source, &first);
        let mut b = gpu.encoder();
        if middle_native {
            let group = native.group(&first);
            let target = raw(&second);
            unsafe {
                b.as_hal_mut::<Metal, _, _>(|encoder| {
                    let commands = encoder.expect("a Metal encoder").raw_command_buffer();
                    native.draw(commands.expect("an open command buffer"), &group, &target);
                });
            }
            gpu.device.poll(wgpu::PollType::Poll).unwrap();
            std::mem::forget(group); // wgpu does not know the GPU still reads it
        } else {
            gpu.draw(&mut b, &first, &second);
        }
        let mut c = gpu.encoder();
        gpu.draw(&mut c, &second, &third);
        gpu.queue.submit([a.finish(), b.finish(), c.finish()]);
        (gpu.read(&second), gpu.read(&third))
    };
    let (second, third) = frame(false, true);
    let picture = gpu.read(&source);
    let mut sane = !compare(
        "  (check: the input and the first result must differ)",
        &picture,
        &second,
    );
    let (native_second, native_third) = frame(true, true);
    sane &= compare("native pass against wgpu's", &second, &native_second);
    sane &= compare(
        "wgpu pass reading the native one's result",
        &third,
        &native_third,
    );
    let (unseen, _) = frame(true, false);
    compare(
        "the same, target never written by wgpu before",
        &second,
        &unseen,
    );
    println!("{}", if sane { "PASS" } else { "FAIL" });
}
