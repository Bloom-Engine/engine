//! Compute pipelines, and recording a compute pass straight into Metal's encoder.

use super::group::BindGroup;
use super::pass::{sample, Timestamps};
use super::pipeline::{function, BuildError, Stage};
use super::shader::{direct_buffer, direct_texture, DIRECT_SAMPLERS};
use super::shader::{ARRAYS, DYNAMIC, GROUPS, SCENE, SIZES, TEXTURES};
use super::{Buffer, CommandBuffer, ComputeState, Device, GroupLayout, Kept};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::*;
use std::ptr::NonNull;
use std::sync::{Arc, OnceLock};

/// Built when first set, as a render pipeline is.
#[derive(Debug)]
pub struct ComputePipeline {
    device: Device,
    label: String,
    layouts: Vec<Option<Arc<GroupLayout>>>,
    /// Until it is built now.
    stage: Option<Stage>,
    built: OnceLock<Built>,
}

#[derive(Debug)]
pub struct Built {
    state: ComputeState,
    /// The bindings whose sizes the shader wants.
    sizes: Vec<(u32, u32)>,
    threads: MTLSize,
    /// Bytes of each workgroup variable.
    memory: Vec<usize>,
}

impl ComputePipeline {
    pub fn new(
        device: Device,
        label: &str,
        layouts: Vec<Option<Arc<GroupLayout>>>,
        stage: Stage,
    ) -> Self {
        Self {
            device,
            label: label.to_owned(),
            layouts,
            stage: Some(stage),
            built: OnceLock::new(),
        }
    }

    #[inline(always)]
    fn built(&self) -> &Built {
        self.built.get_or_init(|| {
            objc2::rc::autoreleasepool(|_| self.build())
                .unwrap_or_else(|error| panic!("gpu: Metal pipeline {:?}: {error}", self.label))
        })
    }

    /// Builds it now.
    #[cfg(feature = "metal-native")]
    pub fn build_now(&mut self) -> Result<(), BuildError> {
        let built = objc2::rc::autoreleasepool(|_| self.build());
        self.stage = None;
        let built = built?;
        let _ = self.built.set(built);
        Ok(())
    }

    fn build(&self) -> Result<Built, BuildError> {
        let stage = self.stage.as_ref();
        let stage = stage.ok_or_else(|| BuildError::Shader("could not be built".into()))?;
        let (function, translated) = function(
            &self.device,
            stage,
            naga::ShaderStage::Compute,
            &self.layouts,
            false,
        )?;
        let out = MTLComputePipelineDescriptor::new();
        out.setLabel(Some(&NSString::from_str(&self.label)));
        out.setComputeFunction(Some(&function));
        super::pipeline::set_constant(&out.buffers(), translated.constant);
        let state = self
            .device
            .newComputePipelineStateWithDescriptor_options_reflection_error(
                &out,
                MTLPipelineOption::None,
                None,
            )
            .map_err(|error| BuildError::Metal(error.localizedDescription().to_string()))?;
        let [width, height, depth] = translated.threads.map(|n| n as usize);
        Ok(Built {
            state: state.into(),
            sizes: translated.sizes,
            threads: MTLSize {
                width,
                height,
                depth,
            },
            memory: translated
                .memory
                .iter()
                .map(|bytes| bytes.next_multiple_of(16) as usize)
                .collect(),
        })
    }
}

/// Dispatches until it is dropped, each seeing what those before it wrote.
#[derive(Debug)]
pub struct ComputePass {
    encoder: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    id: u64,
    // Kept for the frame, as in a render pass.
    pipeline: Option<NonNull<Built>>,
    groups: [Option<NonNull<BindGroup>>; GROUPS],
    sizes_changed: bool,
}

// One thread at a time records a pass, and Metal lets that thread change.
unsafe impl Send for ComputePass {}

impl ComputePass {
    pub fn begin(
        commands: &CommandBuffer,
        label: Option<&str>,
        timestamps: Option<Timestamps<'_>>,
    ) -> Self {
        let encoder = objc2::rc::autoreleasepool(|_| {
            let encoder = match timestamps {
                None => commands.computeCommandEncoderWithDispatchType(MTLDispatchType::Serial),
                Some(times) => {
                    let out = MTLComputePassDescriptor::new();
                    out.setDispatchType(MTLDispatchType::Serial);
                    let to = out.sampleBufferAttachments();
                    unsafe {
                        let to = to.objectAtIndexedSubscript(0);
                        to.setSampleBuffer(Some(times.samples));
                        to.setStartOfEncoderSampleIndex(sample(times.begin));
                        to.setEndOfEncoderSampleIndex(sample(times.end));
                    }
                    commands.computeCommandEncoderWithDescriptor(&out)
                }
            }
            .expect("gpu: a compute encoder");
            if let Some(label) = label {
                encoder.setLabel(Some(&NSString::from_str(label)));
            }
            encoder
        });
        Self {
            encoder,
            id: super::next_pass(),
            pipeline: None,
            groups: [None; GROUPS],
            sizes_changed: false,
        }
    }

    #[inline]
    pub fn set_pipeline(&mut self, pipeline: &Kept<ComputePipeline>) {
        let built = pipeline.built();
        if self.pipeline == Some(NonNull::from(built)) {
            return;
        }
        self.pipeline = Some(NonNull::from(built));
        self.sizes_changed = true;
        self.encoder.setComputePipelineState(&built.state);
        for (index, bytes) in built.memory.iter().enumerate() {
            unsafe {
                self.encoder
                    .setThreadgroupMemoryLength_atIndex(*bytes, index)
            };
        }
    }

    #[inline]
    pub fn set_bind_group(&mut self, index: u32, group: &Kept<BindGroup>, offsets: &[u32]) {
        let at = index as usize;
        let pointer = NonNull::<BindGroup>::from(&**group);
        let encoded = group.encoded(at);
        if !encoded.compute {
            return;
        }
        let encoder = &self.encoder;
        let same = self.groups[at] == Some(pointer);
        if !same {
            self.groups[at] = Some(pointer);
            self.sizes_changed = true;
            group.reside_compute(encoded, self.id, encoder);
            unsafe {
                if let Some(arguments) = &encoded.arguments {
                    encoder.setBuffer_offset_atIndex(Some(arguments), 0, at);
                }
                for (n, (buffer, offset, _)) in encoded.buffers.iter().enumerate() {
                    encoder.setBuffer_offset_atIndex(Some(buffer), *offset, direct_buffer(at, n));
                }
                for (n, (texture, _)) in encoded.sampled.iter().enumerate() {
                    encoder.setTexture_atIndex(Some(texture), direct_texture(at, n));
                }
                for (n, (sampler, _)) in encoded.samplers.iter().enumerate() {
                    encoder.setSamplerState_atIndex(Some(sampler), DIRECT_SAMPLERS[at] + n);
                }
                for (n, handles) in encoded.arrays.iter().enumerate() {
                    encoder.setBuffer_offset_atIndex(Some(handles), 0, ARRAYS + 2 * at + n);
                }
                if let Some(scene) = &encoded.scene {
                    encoder.setAccelerationStructure_atBufferIndex(Some(&scene.all), SCENE + at);
                    scene.reside(encoder);
                }
                for (n, texture) in encoded.textures.iter().enumerate() {
                    encoder.setTexture_atIndex(Some(texture), at * TEXTURES + n);
                }
            }
        }
        if let Some((buffer, offset)) = &encoded.dynamic {
            let offset = offset + offsets[0] as usize;
            unsafe {
                if same {
                    encoder.setBufferOffset_atIndex(offset, DYNAMIC + at);
                } else {
                    encoder.setBuffer_offset_atIndex(Some(buffer), offset, DYNAMIC + at);
                }
            }
        }
    }

    /// The size of a workgroup, with everything a dispatch needs set.
    #[inline(always)]
    fn ready(&mut self) -> MTLSize {
        let built = unsafe {
            self.pipeline
                .expect("gpu: a dispatch without a pipeline")
                .as_ref()
        };
        if self.sizes_changed {
            self.sizes_changed = false;
            if !built.sizes.is_empty() {
                let mut sizes = [0u32; 32];
                for (size, (group, binding)) in sizes.iter_mut().zip(&built.sizes) {
                    *size = self.groups[*group as usize]
                        .map_or(0, |group| unsafe { group.as_ref() }.size(*binding));
                }
                unsafe {
                    self.encoder.setBytes_length_atIndex(
                        NonNull::from(&sizes).cast(),
                        built.sizes.len().min(32) * 4,
                        SIZES,
                    )
                };
            }
        }
        built.threads
    }

    #[inline]
    pub fn dispatch_workgroups(&mut self, x: u32, y: u32, z: u32) {
        if x == 0 || y == 0 || z == 0 {
            return;
        }
        let threads = self.ready();
        let groups = MTLSize {
            width: x as usize,
            height: y as usize,
            depth: z as usize,
        };
        self.encoder
            .dispatchThreadgroups_threadsPerThreadgroup(groups, threads);
    }

    #[inline]
    pub fn dispatch_workgroups_indirect(&mut self, arguments: &Kept<Buffer>, at: u64) {
        let threads = self.ready();
        unsafe {
            self.encoder
                .dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                    arguments,
                    at as usize,
                    threads,
                )
        };
    }
}

impl Drop for ComputePass {
    fn drop(&mut self) {
        self.encoder.endEncoding();
    }
}
