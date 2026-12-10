//! Render pipelines.

use super::shader::{translate, ShaderSource, Translated, VERTEX};
use super::{convert, DepthState, Device, GroupLayout, PipelineState};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::*;
use std::sync::{Arc, OnceLock};

/// A descriptor with nothing borrowed.
#[derive(Debug)]
pub struct RenderPipelineSource {
    pub label: String,
    pub layouts: Vec<Option<Arc<GroupLayout>>>,
    pub vertex: Stage,
    pub buffers: Vec<(u64, wgpu::VertexStepMode, Vec<wgpu::VertexAttribute>)>,
    pub primitive: wgpu::PrimitiveState,
    pub depth: Option<wgpu::DepthStencilState>,
    pub samples: u32,
    pub fragment: Option<(Stage, Vec<Option<wgpu::ColorTargetState>>)>,
}

#[derive(Debug)]
pub enum BuildError {
    /// The shader, or how it is used, is wrong.
    Shader(String),
    /// Metal's compiler failed. It may not the next time.
    Metal(String),
}

impl std::fmt::Display for BuildError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (Self::Shader(error) | Self::Metal(error)) = self;
        f.write_str(error)
    }
}

#[derive(Debug)]
pub struct Stage {
    pub shader: Arc<ShaderSource>,
    pub entry: Option<String>,
    pub constants: Vec<(String, f64)>,
}

/// Built when a native pass first sets it, because in the hybrid most never
/// are. A build without wgpu would do it at creation.
#[derive(Debug)]
pub struct RenderPipeline {
    device: Device,
    /// Until it is built now.
    source: Option<RenderPipelineSource>,
    built: OnceLock<Built>,
}

#[derive(Debug)]
pub struct Built {
    pub state: PipelineState,
    pub depth: Option<(DepthState, wgpu::DepthBiasState)>,
    pub primitive: MTLPrimitiveType,
    pub cull: MTLCullMode,
    pub winding: MTLWinding,
    pub fill: MTLTriangleFillMode,
    pub clip: MTLDepthClipMode,
    /// The bindings whose sizes each stage wants.
    pub vertex_sizes: Vec<(u32, u32)>,
    pub fragment_sizes: Vec<(u32, u32)>,
}

impl RenderPipeline {
    pub fn new(device: Device, source: RenderPipelineSource) -> Self {
        Self {
            device,
            source: Some(source),
            built: OnceLock::new(),
        }
    }

    #[inline(always)]
    pub fn built(&self) -> &Built {
        self.built.get_or_init(|| {
            objc2::rc::autoreleasepool(|_| self.build()).unwrap_or_else(|error| {
                let label = self.source.as_ref().map(|source| &source.label);
                panic!("gpu: Metal pipeline {label:?}: {error}")
            })
        })
    }

    /// Builds it now.
    #[cfg(feature = "metal-native")]
    pub fn build_now(&mut self) -> Result<(), BuildError> {
        let built = objc2::rc::autoreleasepool(|_| self.build());
        self.source = None;
        let built = built?;
        let _ = self.built.set(built);
        Ok(())
    }

    fn build(&self) -> Result<Built, BuildError> {
        let source = self.source.as_ref();
        let source = source.ok_or_else(|| BuildError::Shader("could not be built".into()))?;
        let points = source.primitive.topology == wgpu::PrimitiveTopology::PointList;
        let out = MTLRenderPipelineDescriptor::new();
        out.setLabel(Some(&NSString::from_str(&source.label)));

        let function = |stage, kind| function(&self.device, stage, kind, &source.layouts, points);
        let (vertex, translated) = function(&source.vertex, naga::ShaderStage::Vertex)?;
        let vertex_sizes = translated.sizes;
        set_constant(&out.vertexBuffers(), translated.constant);
        out.setVertexFunction(Some(&vertex));
        if !source.buffers.is_empty() {
            let vertices = MTLVertexDescriptor::new();
            for (slot, (stride, step, attributes)) in source.buffers.iter().enumerate() {
                let index = VERTEX - slot;
                unsafe {
                    let layout = vertices.layouts().objectAtIndexedSubscript(index);
                    if *stride == 0 {
                        // Every vertex reads the same: the attributes are the stride.
                        let end = attributes.iter().map(|a| a.offset + a.format.size()).max();
                        layout.setStride(end.unwrap_or(4).next_multiple_of(4) as usize);
                        layout.setStepFunction(MTLVertexStepFunction::Constant);
                        layout.setStepRate(0);
                    } else {
                        layout.setStride(*stride as usize);
                        layout.setStepFunction(match step {
                            wgpu::VertexStepMode::Vertex => MTLVertexStepFunction::PerVertex,
                            wgpu::VertexStepMode::Instance => MTLVertexStepFunction::PerInstance,
                        });
                    }
                    for attribute in attributes {
                        let to = vertices
                            .attributes()
                            .objectAtIndexedSubscript(attribute.shader_location as usize);
                        to.setFormat(convert::vertex_format(attribute.format));
                        to.setOffset(attribute.offset as usize);
                        to.setBufferIndex(index);
                    }
                }
            }
            out.setVertexDescriptor(Some(&vertices));
        }

        let mut fragment_sizes = Vec::new();
        if let Some((stage, targets)) = &source.fragment {
            let (fragment, translated) = function(stage, naga::ShaderStage::Fragment)?;
            fragment_sizes = translated.sizes;
            set_constant(&out.fragmentBuffers(), translated.constant);
            out.setFragmentFunction(Some(&fragment));
            for (index, target) in targets.iter().enumerate() {
                let Some(target) = target else { continue };
                let to = unsafe { out.colorAttachments().objectAtIndexedSubscript(index) };
                to.setPixelFormat(convert::format(target.format));
                to.setWriteMask(convert::write_mask(target.write_mask));
                if let Some(blend) = &target.blend {
                    to.setBlendingEnabled(true);
                    to.setRgbBlendOperation(convert::blend_operation(blend.color.operation));
                    to.setSourceRGBBlendFactor(convert::blend_factor(blend.color.src_factor));
                    to.setDestinationRGBBlendFactor(convert::blend_factor(blend.color.dst_factor));
                    to.setAlphaBlendOperation(convert::blend_operation(blend.alpha.operation));
                    to.setSourceAlphaBlendFactor(convert::blend_factor(blend.alpha.src_factor));
                    to.setDestinationAlphaBlendFactor(convert::blend_factor(
                        blend.alpha.dst_factor,
                    ));
                }
            }
        }
        if source.samples != 1 {
            out.setRasterSampleCount(source.samples as usize);
        }

        let depth = source.depth.as_ref().map(|depth| {
            assert!(
                !depth.stencil.is_enabled() && !depth.format.has_stencil_aspect(),
                "gpu: no native stencil yet"
            );
            out.setDepthAttachmentPixelFormat(convert::format(depth.format));
            let state = MTLDepthStencilDescriptor::new();
            state
                .setDepthCompareFunction(convert::compare(depth.depth_compare.unwrap_or_default()));
            state.setDepthWriteEnabled(depth.depth_write_enabled.unwrap_or_default());
            let state = self.device.newDepthStencilStateWithDescriptor(&state);
            (state.expect("gpu: a depth state").into(), depth.bias)
        });

        Ok(Built {
            state: self
                .device
                .newRenderPipelineStateWithDescriptor_error(&out)
                .map_err(|error| BuildError::Metal(error.localizedDescription().to_string()))?
                .into(),
            depth,
            primitive: convert::primitive(source.primitive.topology),
            cull: convert::cull(source.primitive.cull_mode),
            winding: convert::winding(source.primitive.front_face),
            fill: match source.primitive.polygon_mode {
                wgpu::PolygonMode::Line => MTLTriangleFillMode::Lines,
                _ => MTLTriangleFillMode::Fill,
            },
            clip: if source.primitive.unclipped_depth {
                MTLDepthClipMode::Clamp
            } else {
                MTLDepthClipMode::Clip
            },
            vertex_sizes,
            fragment_sizes,
        })
    }
}

/// Tells the compiler which buffers do not change while a pass runs, so that a shader
/// can have their contents before it starts.
pub fn set_constant(buffers: &MTLPipelineBufferDescriptorArray, slots: u32) {
    for slot in (0..31).filter(|slot| slots & 1 << slot != 0) {
        unsafe { buffers.objectAtIndexedSubscript(slot) }.setMutability(MTLMutability::Immutable);
    }
}

/// The stage as Metal's function, and what the pass has to set for it.
pub fn function(
    device: &Device,
    stage: &Stage,
    kind: naga::ShaderStage,
    layouts: &[Option<Arc<GroupLayout>>],
    points: bool,
) -> Result<(Retained<ProtocolObject<dyn MTLFunction>>, Translated), BuildError> {
    if super::shader::samplers_meet(layouts) {
        let error = "groups 0 and 2 have more than 10 samplers together".to_owned();
        return Err(BuildError::Shader(error));
    }
    let constants = stage.constants.iter().cloned().collect();
    let entry = stage.entry.as_deref();
    let translated = translate(&stage.shader, kind, entry, &constants, layouts, points)
        .map_err(BuildError::Shader)?;
    let options = MTLCompileOptions::new();
    options.setLanguageVersion(match super::shader::language() {
        (3, 2) => MTLLanguageVersion::Version3_2,
        (3, 1) => MTLLanguageVersion::Version3_1,
        _ => MTLLanguageVersion::Version3_0,
    });
    options.setPreserveInvariance(true);
    let library = device
        .newLibraryWithSource_options_error(&NSString::from_str(&translated.source), Some(&options))
        .map_err(|error| {
            let error = error.localizedDescription();
            BuildError::Metal(format!("{error}\n{}", translated.source))
        })?;
    let function = library
        .newFunctionWithName(&NSString::from_str(&translated.function))
        .ok_or_else(|| BuildError::Metal("the library lacks the function".into()))?;
    Ok((function, translated))
}
