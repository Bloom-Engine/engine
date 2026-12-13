//! Indirect draws with naga's first vertex and first instance (#269).
//!
//! naga's HLSL reads `@builtin(instance_index)` as `SV_InstanceID` plus a root constant, the
//! draw's first instance: Direct3D's `SV_InstanceID` starts at 0 whatever the draw's first
//! instance is. A direct draw sets that constant. An indirect draw's arguments are on the GPU,
//! and wgpu sets 0 there, so the GPU-driven path, which finds each draw's record by its
//! instance index, reads record 0 for every draw (#269).
//!
//! Here a command signature sets the constants per draw: each draw's record is three
//! constants (naga's first vertex, first instance, 0), then the draw's own arguments. The
//! engine's arguments are wgpu's, without the constants, so a small compute shader copies
//! them into records of that shape first. It runs in the list before the render pass, the
//! one that the pass's barriers go to the end of (`recorder.rs`), so a barrier for all
//! memory comes between it and the draws.
//!
//! The shader is WGSL, made like any other pipeline: it is cooked into the pack with the
//! engine's shaders.
//!
//! Only where shaders are of a model below 6.8. In 6.8 a vertex shader reads the first vertex
//! and instance from the system (`cook::start_locations`), which takes them from the draw's
//! arguments: indirect draws are then as they are, which on `bloom-render-perf`'s
//! visibility-layered-overdraw is 0.48 ms a frame less on an AMD Radeon 760M than with the
//! constants. `BLOOM_D3D12_SHADER_MODEL=6.0` takes this way on any device.

use super::core::Com;
use super::Device;
use crate::gpu::{
    BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingType, BufferBindingType,
    PipelineCompilationOptions, ShaderModuleDescriptor, ShaderSource, ShaderStages,
};
use crate::gpu::{ComputePipelineDescriptor, PipelineLayoutDescriptor};
use windows::Win32::Graphics::Direct3D12::*;

/// naga's three constants are the dispatch's `num_workgroups` in a compute shader: here
/// they are not the dispatch's but (draws, the first word, words a draw has).
const WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> written: array<u32>;
@group(0) @binding(1) var<storage, read_write> records: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) asked: vec3<u32>) {
    let draw = id.x;
    if draw >= asked.x {
        return;
    }
    let words = asked.z;
    let source = asked.y + draw * words;
    let record = draw * (words + 3u);
    // The last two words are the first vertex (the base vertex of an indexed draw) and the
    // first instance, in both kinds of draw.
    records[record] = written[source + words - 2u];
    records[record + 1u] = written[source + words - 1u];
    records[record + 2u] = 0u;
    for (var word = 0u; word < words; word++) {
        records[record + 3u + word] = written[source + word];
    }
}
"#;

/// Threads in a workgroup of the shader.
const WORKGROUP: u32 = 64;

/// The compute pipeline that writes the records. Made where shaders are below 6.8 only.
pub struct Fixup {
    pub pso: Com<ID3D12PipelineState>,
    pub signature: Com<ID3D12RootSignature>,
    /// The root parameters of the arguments and the records.
    pub written: u32,
    pub records: u32,
}

impl Fixup {
    /// None if the pipeline could not be made: the error scope was told.
    pub fn new(device: &Device) -> Option<Self> {
        let label = Some("bloom d3d12 indirect records");
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label,
            source: ShaderSource::Wgsl(WGSL.into()),
        });
        let entry = |binding, read_only| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::COMPUTE,
            // A dynamic offset makes it a root descriptor, set without a bind group.
            ty: BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only },
                has_dynamic_offset: true,
                min_binding_size: None,
            },
            count: None,
        };
        let group = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label,
            entries: &[entry(0, true), entry(1, false)],
        });
        let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label,
            bind_group_layouts: &[Some(&group)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label,
            layout: Some(&layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: PipelineCompilationOptions::default(),
            cache: None,
        });
        let raw = pipeline.0.as_ref()?;
        let roots = &raw.signature.groups[0].roots;
        Some(Self {
            pso: raw.raw.clone(),
            signature: raw.signature.raw.clone(),
            written: roots[0],
            records: roots[1],
        })
    }

    /// Records into `list`: the arguments of `count` draws at `written` (an address) as
    /// records at `records`. `words` a draw has: 5 indexed, 4 not.
    pub fn record(
        &self,
        list: &ID3D12GraphicsCommandList7,
        written: u64,
        records: u64,
        count: u32,
        words: u32,
    ) {
        let constants = [count, 0, words];
        unsafe {
            list.SetComputeRootSignature(&self.signature.0);
            list.SetPipelineState(&self.pso.0);
            list.SetComputeRoot32BitConstants(
                super::objects::SPECIAL,
                3,
                constants.as_ptr().cast(),
                0,
            );
            list.SetComputeRootShaderResourceView(self.written, written);
            list.SetComputeRootUnorderedAccessView(self.records, records);
            list.Dispatch(count.div_ceil(WORKGROUP), 1, 1);
        }
    }
}

/// Bytes of one record: the three constants and the draw's arguments.
pub fn stride(indexed: bool) -> u32 {
    (words(indexed) + 3) * 4
}

/// Words of a draw's arguments.
pub fn words(indexed: bool) -> u32 {
    match indexed {
        true => 5,
        false => 4,
    }
}

/// The command signature of draws whose records set naga's constants first, for pipelines
/// with the root signature `root`.
pub fn signature(
    device: &ID3D12Device10,
    root: &ID3D12RootSignature,
    indexed: bool,
) -> Com<ID3D12CommandSignature> {
    let arguments = [
        D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
            Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                Constant: D3D12_INDIRECT_ARGUMENT_DESC_0_1 {
                    RootParameterIndex: super::objects::SPECIAL,
                    DestOffsetIn32BitValues: 0,
                    Num32BitValuesToSet: 3,
                },
            },
        },
        D3D12_INDIRECT_ARGUMENT_DESC {
            Type: match indexed {
                true => D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED,
                false => D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
            },
            ..Default::default()
        },
    ];
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride(indexed),
        NumArgumentDescs: arguments.len() as u32,
        pArgumentDescs: arguments.as_ptr(),
        NodeMask: 0,
    };
    let mut made: Option<ID3D12CommandSignature> = None;
    super::core::must(
        unsafe { device.CreateCommandSignature(&desc, root, &mut made) },
        "a command signature with constants",
    );
    Com(made.expect("made"))
}
