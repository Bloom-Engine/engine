//! The `metal-hybrid` feature: wgpu with chosen passes recorded by `metal`, to
//! bring that backend up one pass at a time. A test build, never a shipping one.
//!
//! wgpu owns the device, memory, submission and the rest of the frame. Every
//! object a draw needs exists twice, and the Metal half of a pipeline or bind
//! group is built when a native pass first uses it.
//!
//! - `BLOOM_NATIVE_PASSES`: labels of the passes to record natively, separated by commas; a
//!   label may end in `*`.
//! - `BLOOM_SPLIT_PASSES`: the same, but recorded by wgpu, with everything else the hybrid does
//!   around a native pass. The two compared give the cost of the recording alone.
//! - `BLOOM_PASS_STATS`: a file that gets the passes and draws per label when the process ends.
//!
//! Three habits of wgpu cost something here that no real backend pays:
//!
//! - One encoder cannot record both ways. So a native pass gets an encoder of its own, and
//!   `CommandBuffer` is a list.
//! - wgpu clears a texture it has not seen written, over what a native pass wrote. So before a
//!   native pass an empty wgpu pass loads and stores its targets.
//!
//! - wgpu clears a texture nobody wrote when a pass it records first reads it. So the hybrid
//!   clears every texture that passes write when it is created.
//!
//! Not recorded natively: timestamps. A native pass has none.

use super::metal::{self, Kept};
pub use super::wgpu_commands::ComputePass;
use super::{wgpu_commands, BindGroup, Buffer, BufferSlice, Device, RenderPipeline};
use super::{ColorTarget, DepthTarget, LoadOp, RenderTargets, StoreOp};
use ::wgpu::hal::api::Metal;
use ::wgpu::{
    BlasBuildEntry, CommandEncoderDescriptor, ComputePassDescriptor, Extent3d, IndexFormat,
    QuerySet, TexelCopyBufferInfo, TexelCopyTextureInfo, Tlas,
};
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::{Arc, Mutex, OnceLock};

// ------------------------------------------------------------ the Metal half of objects

pub type ShaderModule = Arc<metal::ShaderSource>;
pub type BindGroupLayout = Arc<metal::GroupLayout>;
pub type PipelineLayout = Arc<[Option<BindGroupLayout>]>;

pub fn device(device: &::wgpu::Device) -> metal::Device {
    let hal = unsafe { device.as_hal::<Metal>() }.expect("metal-hybrid: a Metal device");
    hal.raw_device().clone().into()
}

pub fn buffer(buffer: &::wgpu::Buffer) -> Kept<metal::Buffer> {
    let hal = unsafe { buffer.as_hal::<Metal>() }.expect("metal-hybrid: a Metal buffer");
    Kept::new(hal.raw_handle().clone().into())
}

pub fn texture(view: &::wgpu::TextureView) -> metal::Texture {
    let hal = unsafe { view.as_hal::<Metal>() }.expect("metal-hybrid: a Metal texture");
    hal.raw_handle().clone().into()
}

impl Device {
    /// wgpu's, then zeros if passes write it. wgpu would clear it when a pass it records first
    /// reads it, which a native pass is not.
    pub fn create_texture(&self, desc: &::wgpu::TextureDescriptor<'_>) -> ::wgpu::Texture {
        use ::wgpu::TextureUsages as U;
        let out = self.wgpu().create_texture(desc);
        let written = desc
            .usage
            .intersects(U::RENDER_ATTACHMENT | U::STORAGE_BINDING);
        if let (true, 1, Some(bytes)) = (
            written,
            desc.sample_count,
            desc.format.block_copy_size(None),
        ) {
            let raw = {
                let hal = unsafe { out.as_hal::<Metal>() }.expect("metal-hybrid: a Metal texture");
                objc2::Message::retain(hal.raw_handle())
            };
            metal::fill_with_zeros(&raw.into(), bytes as usize);
        }
        out
    }
}

pub fn shader(desc: &::wgpu::ShaderModuleDescriptor<'_>) -> ShaderModule {
    match &desc.source {
        ::wgpu::ShaderSource::Wgsl(text) => Arc::new(metal::ShaderSource::new(text)),
        _ => panic!("metal-hybrid: only WGSL"),
    }
}

/// For a layout only wgpu knows.
pub fn unknown_layout() -> BindGroupLayout {
    let device = objc2_metal::MTLCreateSystemDefaultDevice().expect("a Metal device");
    Arc::new(metal::GroupLayout::new(device.into(), &[]))
}

pub fn bind_group(
    layout: &BindGroupLayout,
    entries: &[super::BindGroupEntry<'_>],
) -> Kept<metal::BindGroup> {
    use super::BindingResource as R;
    let entries = entries.iter().map(|entry| {
        let resource = match &entry.resource {
            R::Buffer(binding) => metal::Resource::Buffer {
                buffer: (*binding.buffer.1).clone(),
                offset: binding.offset,
                size: binding
                    .size
                    .map_or(binding.buffer.size() - binding.offset, |size| size.get()),
            },
            R::Sampler(sampler) => metal::Resource::Sampler(sampler.1.clone()),
            R::TextureView(view) => metal::Resource::Texture(texture(view)),
            R::TextureViewArray(views) => {
                metal::Resource::TextureArray(views.iter().map(|view| texture(view)).collect())
            }
            R::SamplerArray(samplers) => {
                metal::Resource::SamplerArray(samplers.iter().map(|s| s.1.clone()).collect())
            }
            R::AccelerationStructure(_) => metal::Resource::Missing,
        };
        (entry.binding, resource)
    });
    Kept::new(metal::BindGroup::new(layout.clone(), entries.collect()))
}

pub fn render_pipeline(
    on: &::wgpu::Device,
    desc: &super::RenderPipelineDescriptor<'_>,
) -> Kept<metal::RenderPipeline> {
    let stage = |module: &super::ShaderModule,
                 entry: Option<&str>,
                 options: &::wgpu::PipelineCompilationOptions<'_>| metal::Stage {
        shader: module.1.clone(),
        entry: entry.map(str::to_owned),
        constants: options
            .constants
            .iter()
            .map(|(name, value)| (name.to_string(), *value))
            .collect(),
    };
    let source = metal::RenderPipelineSource {
        label: desc.label.unwrap_or("(unlabeled)").to_owned(),
        layouts: desc.layout.map_or(Vec::new(), |layout| layout.1.to_vec()),
        vertex: stage(
            desc.vertex.module,
            desc.vertex.entry_point,
            &desc.vertex.compilation_options,
        ),
        buffers: desc
            .vertex
            .buffers
            .iter()
            .map(|b| (b.array_stride, b.step_mode, b.attributes.to_vec()))
            .collect(),
        primitive: desc.primitive,
        depth: desc.depth_stencil.clone(),
        samples: desc.multisample.count,
        fragment: desc.fragment.as_ref().map(|fragment| {
            (
                stage(
                    fragment.module,
                    fragment.entry_point,
                    &fragment.compilation_options,
                ),
                fragment.targets.to_vec(),
            )
        }),
    };
    Kept::new(metal::RenderPipeline::new(device(on), source))
}

// ------------------------------------------------------------ which passes

#[derive(Clone, Copy, PartialEq, Eq)]
enum Way {
    Wgpu,
    Split,
    Native,
}

fn way(label: &str) -> Way {
    static CHOSEN: OnceLock<[Vec<String>; 2]> = OnceLock::new();
    let [native, split] = CHOSEN.get_or_init(|| {
        ["BLOOM_NATIVE_PASSES", "BLOOM_SPLIT_PASSES"].map(|name| {
            let list = std::env::var(name).unwrap_or_default();
            let labels = list.split(',').map(str::trim).filter(|l| !l.is_empty());
            labels.map(str::to_owned).collect()
        })
    });
    let names = |list: &[String]| {
        list.iter().any(|pattern| match pattern.strip_suffix('*') {
            Some(start) => label.starts_with(start),
            None => label == pattern,
        })
    };
    if names(native) {
        Way::Native
    } else if names(split) {
        Way::Split
    } else {
        Way::Wgpu
    }
}

#[derive(Default)]
struct Count {
    native: u64,
    passes: u64,
    draws: u64,
}

static COUNTS: Mutex<BTreeMap<String, Count>> = Mutex::new(BTreeMap::new());

fn stats_file() -> Option<&'static str> {
    static FILE: OnceLock<Option<String>> = OnceLock::new();
    FILE.get_or_init(|| {
        extern "C" fn write() {
            let counts = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
            let lines = counts.iter().map(|(label, count)| {
                format!(
                    "{label}\tpasses {}\tnative {}\tdraws {}\n",
                    count.passes, count.native, count.draws
                )
            });
            if let Some(file) = stats_file() {
                let _ = std::fs::write(file, lines.collect::<String>());
            }
        }
        let file = std::env::var("BLOOM_PASS_STATS").ok();
        if file.is_some() {
            unsafe { libc::atexit(write) };
        }
        file
    })
    .as_deref()
}

// ------------------------------------------------------------ recording

/// What was recorded, in order.
#[derive(Debug)]
pub struct CommandBuffer(pub(super) Vec<wgpu_commands::CommandBuffer>);

#[derive(Debug)]
pub struct CommandEncoder {
    device: Device,
    label: Option<String>,
    done: Vec<wgpu_commands::CommandBuffer>,
    open: Option<wgpu_commands::CommandEncoder>,
    /// `open` holds a native pass, or one that stands for it.
    apart: bool,
}

impl Device {
    pub fn create_command_encoder(&self, desc: &CommandEncoderDescriptor<'_>) -> CommandEncoder {
        CommandEncoder {
            device: self.clone(),
            label: desc.label.map(str::to_owned),
            done: Vec::new(),
            open: None,
            apart: false,
        }
    }
}

macro_rules! forward {
    ($(fn $name:ident($($arg:ident: $ty:ty),* $(,)?);)*) => {
        $(pub fn $name(&mut self, $($arg: $ty),*) {
            self.wgpu().$name($($arg),*);
        })*
    };
}

impl CommandEncoder {
    /// The encoder for what wgpu records.
    fn wgpu(&mut self) -> &mut wgpu_commands::CommandEncoder {
        if self.apart {
            self.close();
        }
        self.opened()
    }

    fn opened(&mut self) -> &mut wgpu_commands::CommandEncoder {
        self.open.get_or_insert_with(|| {
            let label = self.label.as_deref();
            let desc = CommandEncoderDescriptor { label };
            wgpu_commands::CommandEncoder::new(&self.device, &desc)
        })
    }

    fn close(&mut self) {
        self.done.extend(self.open.take().map(|open| open.finish()));
        self.apart = false;
    }

    pub fn finish(mut self) -> CommandBuffer {
        self.close();
        CommandBuffer(std::mem::take(&mut self.done))
    }

    pub fn begin_render(&mut self, targets: &RenderTargets<'_>) -> RenderPass<'_> {
        let label = targets.label.unwrap_or("");
        let way = way(label);
        let counted = stats_file().map(|_| Counted {
            label: label.to_owned(),
            native: way == Way::Native,
            draws: 0,
        });
        if way != Way::Wgpu {
            self.touch(targets);
            self.close();
            self.apart = true;
        }
        let kind = match way {
            Way::Wgpu => Kind::Wgpu(self.wgpu().begin_render(targets)),
            Way::Split => {
                let pass = self.opened();
                Kind::Wgpu(pass.begin_render(targets))
            }
            Way::Native => Kind::Native(Box::new(self.begin_native(targets))),
        };
        RenderPass { kind, counted }
    }

    /// Marks the targets as written, in wgpu's books.
    fn touch(&mut self, targets: &RenderTargets<'_>) {
        let color: Vec<_> = targets
            .color
            .iter()
            .map(|target| {
                target
                    .as_ref()
                    .map(|t| ColorTarget::new(t.view, LoadOp::Load, StoreOp::Store))
            })
            .collect();
        let depth = targets
            .depth
            .as_ref()
            .map(|t| DepthTarget::new(t.view, LoadOp::Load, StoreOp::Store));
        drop(self.wgpu().begin_render(&RenderTargets {
            label: Some("metal-hybrid touch"),
            color: &color,
            depth,
            timestamps: None,
        }));
    }

    fn begin_native(&mut self, targets: &RenderTargets<'_>) -> metal::RenderPass {
        let commands: metal::CommandBuffer = {
            let commands = self.opened().raw_metal();
            commands.into()
        };
        metal::frame_uses(commands.clone());
        let color: Vec<_> = targets
            .color
            .iter()
            .map(|target| {
                target.as_ref().map(|target| metal::Target {
                    texture: texture(target.view),
                    load: target.load,
                    store: target.store,
                })
            })
            .collect();
        let depth = targets.depth.as_ref().map(|target| metal::Target {
            texture: texture(target.view),
            load: target.load,
            store: target.store,
        });
        metal::RenderPass::begin(&commands, targets.label, &color, depth)
    }

    pub fn begin_compute_pass(&mut self, desc: &ComputePassDescriptor<'_>) -> ComputePass<'_> {
        self.wgpu().begin_compute_pass(desc)
    }

    pub fn build_acceleration_structures<'a>(
        &mut self,
        blas: impl IntoIterator<Item = &'a BlasBuildEntry<'a>>,
        tlas: impl IntoIterator<Item = &'a Tlas>,
    ) {
        self.wgpu().build_acceleration_structures(blas, tlas);
    }

    forward! {
        fn copy_buffer_to_buffer(from: &Buffer, from_at: u64, to: &Buffer, to_at: u64, size: u64);
        fn copy_buffer_to_texture(
            from: TexelCopyBufferInfo<'_>,
            to: TexelCopyTextureInfo<'_>,
            size: Extent3d,
        );
        fn copy_texture_to_buffer(
            from: TexelCopyTextureInfo<'_>,
            to: TexelCopyBufferInfo<'_>,
            size: Extent3d,
        );
        fn copy_texture_to_texture(
            from: TexelCopyTextureInfo<'_>,
            to: TexelCopyTextureInfo<'_>,
            size: Extent3d,
        );
        fn clear_buffer(buffer: &Buffer, at: u64, size: Option<u64>);
        fn resolve_query_set(set: &QuerySet, queries: Range<u32>, to: &Buffer, to_at: u64);
    }

    // A group may not span command buffers, and these only name things in captures.
    pub fn push_debug_group(&mut self, _label: &str) {}
    pub fn pop_debug_group(&mut self) {}
}

#[derive(Debug)]
pub struct RenderPass<'encoder> {
    kind: Kind<'encoder>,
    counted: Option<Counted>,
}

#[derive(Debug)]
enum Kind<'encoder> {
    Wgpu(wgpu_commands::RenderPass<'encoder>),
    Native(Box<metal::RenderPass>),
}

#[derive(Debug)]
struct Counted {
    label: String,
    native: bool,
    draws: u64,
}

impl Drop for Counted {
    fn drop(&mut self) {
        let mut counts = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
        let count = counts.entry(std::mem::take(&mut self.label)).or_default();
        count.passes += 1;
        count.native += u64::from(self.native);
        count.draws += self.draws;
    }
}

macro_rules! both {
    ($self:ident, $pass:ident => $wgpu:expr, $native:expr) => {
        match &mut $self.kind {
            Kind::Wgpu($pass) => $wgpu,
            Kind::Native($pass) => $native,
        }
    };
}

impl<'encoder> RenderPass<'encoder> {
    #[inline(always)]
    fn count(&mut self, draws: u32) {
        if let Some(counted) = &mut self.counted {
            counted.draws += u64::from(draws);
        }
    }

    pub fn set_bind_group<'a>(
        &mut self,
        index: u32,
        group: impl Into<Option<&'a BindGroup>>,
        offsets: &[u32],
    ) {
        let group = group.into();
        both!(self, pass => pass.set_bind_group(index, group, offsets), {
            if let Some(group) = group {
                pass.set_bind_group(index, &group.1, offsets);
            }
        });
    }

    pub fn set_pipeline(&mut self, pipeline: &RenderPipeline) {
        both!(self, pass => pass.set_pipeline(pipeline), pass.set_pipeline(&pipeline.1));
    }

    pub fn set_vertex_buffer(&mut self, slot: u32, buffer: BufferSlice<'_>) {
        both!(self, pass => pass.set_vertex_buffer(slot, buffer),
            pass.set_vertex_buffer(slot, &buffer.1.1, buffer.0.offset()));
    }

    pub fn set_index_buffer(&mut self, buffer: BufferSlice<'_>, format: IndexFormat) {
        both!(self, pass => pass.set_index_buffer(buffer, format),
            pass.set_index_buffer(&buffer.1.1, buffer.0.offset(), format));
    }

    pub fn set_viewport(&mut self, x: f32, y: f32, w: f32, h: f32, near: f32, far: f32) {
        both!(self, pass => pass.set_viewport(x, y, w, h, near, far),
            pass.set_viewport(x, y, w, h, near, far));
    }

    pub fn set_scissor_rect(&mut self, x: u32, y: u32, w: u32, h: u32) {
        both!(self, pass => pass.set_scissor_rect(x, y, w, h), pass.set_scissor_rect(x, y, w, h));
    }

    pub fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        self.count(1);
        both!(self, pass => pass.draw(vertices, instances), pass.draw(vertices, instances));
    }

    pub fn draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>) {
        self.count(1);
        both!(self, pass => pass.draw_indexed(indices, base_vertex, instances),
            pass.draw_indexed(indices, base_vertex, instances));
    }

    pub fn draw_indirect(&mut self, arguments: &Buffer, at: u64) {
        self.count(1);
        both!(self, pass => pass.draw_indirect(arguments, at), pass.draw_indirect(&arguments.1, at));
    }

    pub fn draw_indexed_indirect(&mut self, arguments: &Buffer, at: u64) {
        self.count(1);
        both!(self, pass => pass.draw_indexed_indirect(arguments, at),
            pass.draw_indexed_indirect(&arguments.1, at));
    }

    pub fn multi_draw_indirect(&mut self, arguments: &Buffer, at: u64, count: u32) {
        self.count(count);
        both!(self, pass => pass.multi_draw_indirect(arguments, at, count), {
            for n in 0..u64::from(count) {
                pass.draw_indirect(&arguments.1, at + n * 16);
            }
        });
    }

    pub fn multi_draw_indexed_indirect(&mut self, arguments: &Buffer, at: u64, count: u32) {
        self.count(count);
        both!(self, pass => pass.multi_draw_indexed_indirect(arguments, at, count), {
            for n in 0..u64::from(count) {
                pass.draw_indexed_indirect(&arguments.1, at + n * 20);
            }
        });
    }

    pub fn multi_draw_indirect_count(
        &mut self,
        arguments: &Buffer,
        at: u64,
        counter: &Buffer,
        counter_at: u64,
        max: u32,
    ) {
        both!(self, pass => pass.multi_draw_indirect_count(arguments, at, counter, counter_at, max), {
            let _ = pass;
            unimplemented!("Metal has no draw count from a buffer; wgpu does not offer it there")
        });
    }

    pub fn multi_draw_indexed_indirect_count(
        &mut self,
        arguments: &Buffer,
        at: u64,
        counter: &Buffer,
        counter_at: u64,
        max: u32,
    ) {
        both!(self,
            pass => pass.multi_draw_indexed_indirect_count(arguments, at, counter, counter_at, max),
            {
                let _ = pass;
                unimplemented!("Metal has no draw count from a buffer; wgpu does not offer it there")
            }
        );
    }
}
