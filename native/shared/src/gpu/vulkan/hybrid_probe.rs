//! Can one pass be recorded with Vulkan itself inside a frame that wgpu owns?
//!
//! Metal has no image layouts, so `metal-hybrid` only had to split the frame's
//! commands. On Vulkan a native pass must also know the layout wgpu left each
//! image in, and hand the image back in the layout wgpu believes it has.
//!
//! The test: wgpu uploads a texture and draws a pass that samples it. The same
//! pass is then drawn by Vulkan calls on wgpu's device and queue, in a command
//! buffer of its own, into a second target. wgpu then reads both targets back.
//!
//! - The layouts come from wgpu's tracker (`bloom_dump::last_states`, a test
//!   build's view of it), not from a guess.
//! - The validation layer is on. Any message from it fails the test.
//! - The two targets must be equal bit for bit.
//!
//! `BLOOM_PROBE_WRONG_LAYOUT=1` hands the source over with a layout it is not
//! in. The layer must then object: that is the proof it is listening.
//!
//! Run on a Mac, over MoltenVK:
//! `cargo test --release --features vulkan-native,vulkan-reference,graph-check --lib hybrid_probe`
//! with `VK_ICD_FILENAMES`, `VK_LAYER_PATH` and `DYLD_FALLBACK_LIBRARY_PATH`
//! pointing at the Homebrew MoltenVK and validation layer.

use ::wgpu::hal::api::Vulkan;
use ::wgpu::wgc::bloom_dump;
use ash::vk;
use std::sync::Mutex;

const SIZE: u32 = 64;
const FORMAT: ::wgpu::TextureFormat = ::wgpu::TextureFormat::Rgba16Float;
const SPIRV: &[u8] = include_bytes!("probe/probe.spv");
const WGSL: &str = include_str!("probe/probe.wgsl");

// wgt::TextureUses, as `wgpu_graph_check::texture_uses` has them.
const UNINITIALIZED: u32 = 1 << 0;
const COPY_SRC: u32 = 1 << 2;
const COPY_DST: u32 = 1 << 3;
const RESOURCE: u32 = 1 << 4;
const COLOR_TARGET: u32 = 1 << 5;

/// wgpu-hal's `derive_image_layout`, for a colour image.
fn layout_of(uses: u32) -> vk::ImageLayout {
    match uses {
        UNINITIALIZED => vk::ImageLayout::UNDEFINED,
        COPY_SRC => vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        COPY_DST => vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        RESOURCE => vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        COLOR_TARGET => vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        _ => vk::ImageLayout::GENERAL,
    }
}

/// What the validation layer and wgpu say, at warning level and above.
struct Messages;
static MESSAGES: Mutex<Vec<String>> = Mutex::new(Vec::new());

impl log::Log for Messages {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.level() <= log::Level::Warn
    }
    fn log(&self, record: &log::Record<'_>) {
        if self.enabled(record.metadata()) {
            let line = format!("{}: {}", record.level(), record.args());
            MESSAGES.lock().unwrap().push(line);
        }
    }
    fn flush(&self) {}
}

fn texture(device: &::wgpu::Device, label: &str) -> (::wgpu::Texture, ::wgpu::TextureView) {
    let texture = device.create_texture(&::wgpu::TextureDescriptor {
        label: Some(label),
        size: ::wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: ::wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: ::wgpu::TextureUsages::RENDER_ATTACHMENT
            | ::wgpu::TextureUsages::TEXTURE_BINDING
            | ::wgpu::TextureUsages::COPY_SRC
            | ::wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = texture.create_view(&::wgpu::TextureViewDescriptor::default());
    (texture, view)
}

/// The state wgpu's tracker holds for a texture after the last submit.
fn tracked(texture: &::wgpu::Texture) -> u32 {
    let hal = unsafe { texture.as_hal::<Vulkan>() }.expect("a Vulkan texture");
    let id = &*hal as *const _ as *const () as usize;
    let states = bloom_dump::last_states();
    let mut of_it = states.iter().filter(|state| state.id == id);
    let state = of_it.next().expect("the tracker knows the texture");
    assert!(of_it.next().is_none(), "one state for the one subresource");
    state.uses
}

fn read_back(device: &::wgpu::Device, queue: &::wgpu::Queue, of: &::wgpu::Texture) -> Vec<u8> {
    let bytes = u64::from(SIZE * SIZE * 8);
    let buffer = device.create_buffer(&::wgpu::BufferDescriptor {
        label: Some("probe_read_back"),
        size: bytes,
        usage: ::wgpu::BufferUsages::COPY_DST | ::wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        of.as_image_copy(),
        ::wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: ::wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(SIZE * 8),
                rows_per_image: None,
            },
        },
        ::wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);
    buffer
        .slice(..)
        .map_async(::wgpu::MapMode::Read, |result| result.expect("mapped"));
    device
        .poll(::wgpu::PollType::wait_indefinitely())
        .expect("polled");
    let data = buffer.slice(..).get_mapped_range().to_vec();
    data
}

/// The pass, by Vulkan calls on wgpu's device. Everything it creates is destroyed again.
#[allow(clippy::too_many_arguments)]
unsafe fn native_pass(
    device: &ash::Device,
    queue: vk::Queue,
    family: u32,
    source: vk::Image,
    source_view: vk::ImageView,
    source_layout: vk::ImageLayout,
    target_view: vk::ImageView,
) {
    let code = ash::util::read_spv(&mut std::io::Cursor::new(SPIRV)).expect("SPIR-V words");
    let module = device
        .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)
        .expect("shader module");

    // as wgpu-hal makes the sampler of the wgpu pass
    let sampler = device
        .create_sampler(
            &vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .min_lod(0.0)
                .max_lod(32.0),
            None,
        )
        .expect("sampler");

    let bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
    ];
    let set_layout = device
        .create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
            None,
        )
        .expect("set layout");
    let set_layouts = [set_layout];
    let layout = device
        .create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts),
            None,
        )
        .expect("pipeline layout");
    let pool_sizes = [
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(1),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::SAMPLER)
            .descriptor_count(1),
    ];
    let descriptor_pool = device
        .create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .max_sets(1)
                .pool_sizes(&pool_sizes),
            None,
        )
        .expect("descriptor pool");
    let set = device
        .allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(descriptor_pool)
                .set_layouts(&set_layouts),
        )
        .expect("descriptor set")[0];
    let image_info = [vk::DescriptorImageInfo::default()
        .image_view(source_view)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let sampler_info = [vk::DescriptorImageInfo::default().sampler(sampler)];
    device.update_descriptor_sets(
        &[
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&image_info),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(&sampler_info),
        ],
        &[],
    );

    // The target is handed over as wgpu's last pass left it, and handed back the same.
    let attachments = [vk::AttachmentDescription::default()
        .format(vk::Format::R16G16B16A16_SFLOAT)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::STORE)
        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
        .initial_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
        .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
    let color = [vk::AttachmentReference::default()
        .attachment(0)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
    let subpasses = [vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&color)];
    let render_pass = device
        .create_render_pass(
            &vk::RenderPassCreateInfo::default()
                .attachments(&attachments)
                .subpasses(&subpasses),
            None,
        )
        .expect("render pass");
    let views = [target_view];
    let framebuffer = device
        .create_framebuffer(
            &vk::FramebufferCreateInfo::default()
                .render_pass(render_pass)
                .attachments(&views)
                .width(SIZE)
                .height(SIZE)
                .layers(1),
            None,
        )
        .expect("framebuffer");

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(module)
            .name(c"vs_main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(module)
            .name(c"fs_main"),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewports = [vk::Viewport::default()
        .width(SIZE as f32)
        .height(SIZE as f32)
        .max_depth(1.0)];
    let area = vk::Rect2D::default().extent(vk::Extent2D {
        width: SIZE,
        height: SIZE,
    });
    let scissors = [area];
    let viewport = vk::PipelineViewportStateCreateInfo::default()
        .viewports(&viewports)
        .scissors(&scissors);
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let blend_attachments = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)];
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
    let pipeline_info = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&assembly)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .multisample_state(&multisample)
        .color_blend_state(&blend)
        .layout(layout)
        .render_pass(render_pass)];
    let pipeline = device
        .create_graphics_pipelines(vk::PipelineCache::null(), &pipeline_info, None)
        .expect("pipeline")[0];

    let pool = device
        .create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(family),
            None,
        )
        .expect("command pool");
    let commands = device
        .allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        )
        .expect("command buffer")[0];
    device
        .begin_command_buffer(
            commands,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )
        .expect("begun");

    let whole = vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1);
    let sampled = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
    // The source: from where wgpu left it to where the pass samples it, and back after.
    let turn = |from: vk::ImageLayout, to: vk::ImageLayout| {
        if from == to {
            return;
        }
        let barrier = [vk::ImageMemoryBarrier::default()
            .image(source)
            .subresource_range(whole)
            .src_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .old_layout(from)
            .new_layout(to)];
        device.cmd_pipeline_barrier(
            commands,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &barrier,
        );
    };
    turn(source_layout, sampled);
    let clear = [vk::ClearValue {
        color: vk::ClearColorValue { float32: [0.0; 4] },
    }];
    device.cmd_begin_render_pass(
        commands,
        &vk::RenderPassBeginInfo::default()
            .render_pass(render_pass)
            .framebuffer(framebuffer)
            .render_area(area)
            .clear_values(&clear),
        vk::SubpassContents::INLINE,
    );
    device.cmd_bind_pipeline(commands, vk::PipelineBindPoint::GRAPHICS, pipeline);
    device.cmd_bind_descriptor_sets(
        commands,
        vk::PipelineBindPoint::GRAPHICS,
        layout,
        0,
        &[set],
        &[],
    );
    device.cmd_draw(commands, 3, 1, 0, 0);
    device.cmd_end_render_pass(commands);
    turn(sampled, source_layout);
    device.end_command_buffer(commands).expect("ended");

    let fence = device
        .create_fence(&vk::FenceCreateInfo::default(), None)
        .expect("fence");
    let command_buffers = [commands];
    let submit = [vk::SubmitInfo::default().command_buffers(&command_buffers)];
    device
        .queue_submit(queue, &submit, fence)
        .expect("submitted");
    device
        .wait_for_fences(&[fence], true, u64::MAX)
        .expect("finished");

    device.destroy_fence(fence, None);
    device.destroy_command_pool(pool, None);
    device.destroy_pipeline(pipeline, None);
    device.destroy_framebuffer(framebuffer, None);
    device.destroy_render_pass(render_pass, None);
    device.destroy_descriptor_pool(descriptor_pool, None);
    device.destroy_pipeline_layout(layout, None);
    device.destroy_descriptor_set_layout(set_layout, None);
    device.destroy_sampler(sampler, None);
    device.destroy_shader_module(module, None);
}

#[test]
fn a_native_pass_inside_a_wgpu_frame_draws_what_wgpu_draws() {
    log::set_logger(&Messages).expect("no other logger");
    log::set_max_level(log::LevelFilter::Warn);
    let wrong_layout = std::env::var_os("BLOOM_PROBE_WRONG_LAYOUT").is_some();

    // Without the layer "no message" would say nothing.
    let entry = unsafe { ash::Entry::load() }.expect("the Vulkan loader");
    let layers = unsafe { entry.enumerate_instance_layer_properties() }.expect("layers");
    let listening = layers
        .iter()
        .any(|layer| layer.layer_name_as_c_str() == Ok(c"VK_LAYER_KHRONOS_validation"));
    assert!(
        listening,
        "VK_LAYER_KHRONOS_validation is not installed where the loader looks"
    );

    let instance = ::wgpu::Instance::new(::wgpu::InstanceDescriptor {
        backends: ::wgpu::Backends::VULKAN,
        flags: ::wgpu::InstanceFlags::VALIDATION | ::wgpu::InstanceFlags::DEBUG,
        ..::wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
        .expect("a Vulkan adapter: on a Mac, MoltenVK and the feature vulkan-reference");
    let (device, queue) =
        pollster::block_on(adapter.request_device(&Default::default())).expect("a device");
    eprintln!("probe adapter: {:?}", adapter.get_info());
    bloom_dump::watch_states();

    let (source, source_view) = texture(&device, "probe_source");
    let (by_wgpu, by_wgpu_view) = texture(&device, "probe_by_wgpu");
    let (by_vulkan, by_vulkan_view) = texture(&device, "probe_by_vulkan");

    // A source with no two texels alike, as half floats between 0 and about 2.
    let mut texels = Vec::with_capacity((SIZE * SIZE * 8) as usize);
    for i in 0..SIZE * SIZE {
        for channel in 0..4u32 {
            let bits = 0x3000 + ((i * 7 + channel * 1237) % 0x1000) as u16;
            texels.extend_from_slice(&bits.to_le_bytes());
        }
    }
    queue.write_texture(
        source.as_image_copy(),
        &texels,
        ::wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(SIZE * 8),
            rows_per_image: None,
        },
        ::wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
    );

    let module = device.create_shader_module(::wgpu::ShaderModuleDescriptor {
        label: Some("probe"),
        source: ::wgpu::ShaderSource::Wgsl(WGSL.into()),
    });
    let pipeline = device.create_render_pipeline(&::wgpu::RenderPipelineDescriptor {
        label: Some("probe_pipeline"),
        layout: None,
        vertex: ::wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(::wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(FORMAT.into())],
        }),
        multiview_mask: None,
        cache: None,
    });
    let sampler = device.create_sampler(&::wgpu::SamplerDescriptor {
        mag_filter: ::wgpu::FilterMode::Linear,
        min_filter: ::wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let group = device.create_bind_group(&::wgpu::BindGroupDescriptor {
        label: Some("probe_group"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            ::wgpu::BindGroupEntry {
                binding: 0,
                resource: ::wgpu::BindingResource::TextureView(&source_view),
            },
            ::wgpu::BindGroupEntry {
                binding: 1,
                resource: ::wgpu::BindingResource::Sampler(&sampler),
            },
        ],
    });
    let draw = |encoder: &mut ::wgpu::CommandEncoder, view: &::wgpu::TextureView, drawn: bool| {
        let mut pass = encoder.begin_render_pass(&::wgpu::RenderPassDescriptor {
            label: Some("probe_pass"),
            color_attachments: &[Some(::wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: ::wgpu::Operations {
                    load: ::wgpu::LoadOp::Clear(::wgpu::Color::TRANSPARENT),
                    store: ::wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        if drawn {
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
        }
    };

    // wgpu's part of the frame before the native pass. It clears the native pass's target, so
    // that wgpu takes it as written and knows a layout for it: the hybrid's "touch".
    let mut encoder = device.create_command_encoder(&Default::default());
    draw(&mut encoder, &by_wgpu_view, true);
    draw(&mut encoder, &by_vulkan_view, false);
    queue.submit([encoder.finish()]);

    let (source_state, target_state) = (tracked(&source), tracked(&by_vulkan));
    eprintln!("probe: wgpu left the source in {source_state:#x}, the target in {target_state:#x}");
    assert_eq!(
        target_state, COLOR_TARGET,
        "the target rests as wgpu's pass left it"
    );
    let source_layout = if wrong_layout {
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL
    } else {
        layout_of(source_state)
    };
    unsafe {
        let hal = device.as_hal::<Vulkan>().expect("a Vulkan device");
        let image = source
            .as_hal::<Vulkan>()
            .expect("a Vulkan texture")
            .raw_handle();
        let view = source_view
            .as_hal::<Vulkan>()
            .expect("a Vulkan view")
            .raw_handle();
        let target = by_vulkan_view
            .as_hal::<Vulkan>()
            .expect("a Vulkan view")
            .raw_handle();
        native_pass(
            hal.raw_device(),
            hal.raw_queue(),
            hal.queue_family_index(),
            image,
            view,
            source_layout,
            target,
        );
    }

    // wgpu's part after it: it samples the source again and reads both targets, each from the
    // layout it believes them in.
    let (again, again_view) = texture(&device, "probe_again");
    let mut encoder = device.create_command_encoder(&Default::default());
    draw(&mut encoder, &again_view, true);
    queue.submit([encoder.finish()]);
    let reference = read_back(&device, &queue, &by_wgpu);
    let native = read_back(&device, &queue, &by_vulkan);
    let after = read_back(&device, &queue, &again);

    let messages = MESSAGES.lock().unwrap().clone();
    for message in &messages {
        eprintln!("probe message: {message}");
    }
    if wrong_layout {
        assert!(
            !messages.is_empty(),
            "the validation layer did not object to a wrong layout"
        );
        return;
    }
    assert!(
        messages.is_empty(),
        "{} messages from wgpu or the validation layer",
        messages.len()
    );
    assert!(
        reference.iter().any(|byte| *byte != 0),
        "the pass drew something"
    );
    let differing = reference
        .chunks(8)
        .zip(native.chunks(8))
        .filter(|(a, b)| a != b)
        .count();
    assert_eq!(
        differing, 0,
        "texels differing between wgpu's pass and the native one"
    );
    assert_eq!(
        reference, after,
        "wgpu's pass after the native one draws as before it"
    );
}
