//! The two GPU vertex formats of a mesh, and the pipeline pairs that draw them.
//!
//! `Vertex3D` is 96 bytes: position, normal, colour, uv, joints, weights and
//! tangent, all floats. A static (unskinned) mesh's vertex buffer holds
//! `StaticVertex3D` instead, 40 bytes: no joints and weights, and the fields
//! whose values have a known range in fewer bits:
//!
//! | Field | Stored as | Bytes | Step |
//! |---|---|---|---|
//! | position | 3 x f32, first in the vertex (BLAS builds read it) | 12 | as it was |
//! | normal | 4 x snorm16, the last 0 | 8 | 1/32767, 0.002 degrees |
//! | tangent, its sign in w | 4 x snorm8 | 4 | 1/127, 0.45 degrees; the sign is exact |
//! | colour | 4 x unorm16 | 8 | 1/65535: 8 bits band in dark baked occlusion |
//! | uv | 2 x f32: halves step a texel of a 2048 picture near 1 | 8 | as it was |
//!
//! The vertex fetch gives a shader floats in either format, so no shader
//! knows of it. Shaders keep declaring `@location(4) joints` and
//! `@location(5) weights` (the material ABI publishes locations 0..6): a
//! pipeline that draws a static mesh reads them from a second vertex stream
//! with `array_stride` 0 over one shared 32-byte buffer of zeros.
//!
//! A mesh keeps the 96-byte layout if any vertex has a joint or weight that
//! is not exactly +0.0 (a skinned mesh, or one whose skin data a game shader
//! could read), or a value the packed fields can't hold: a colour outside
//! 0..1, or a normal or tangent component outside -1..1 (`packs`).
//! A pass that can draw both kinds holds a pipeline for each
//! (`ByLayout`) and picks one per draw from the mesh's `VertexLayout`, which
//! is stored next to its vertex buffer. The zero stream goes in the slot after
//! the pipeline's other vertex buffers (`zero_slot`): slot 1, or slot 2 where
//! slot 1 carries instances or the second texture coordinates.
//!
//! One shader reads the packed vertices as words:
//! `shaders/visibility_buffer/geometry.wgsl`.
//!
//! OpenGL keeps 96 bytes everywhere: GL reads a vertex-attribute stride of 0
//! as "tightly packed", not "the same vertex for every vertex".

use super::lazy_pipeline::{LazyRenderPipeline, WarmHandle};
use super::Vertex3D;
use crate::gpu;
use std::sync::atomic::{AtomicBool, Ordering};

/// A static mesh's vertex: `Vertex3D` without joints and weights, packed (see above).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct StaticVertex3D {
    pub position: [f32; 3],
    /// snorm16; the last is 0.
    pub normal: [i16; 4],
    /// snorm8.
    pub tangent: [i8; 4],
    /// unorm16.
    pub color: [u16; 4],
    pub uv: [f32; 2],
}

impl StaticVertex3D {
    pub fn from_vertex(v: &Vertex3D) -> Self {
        let snorm16 = |value: f32| (value.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        let [x, y, z] = v.normal.map(snorm16);
        Self {
            position: v.position,
            normal: [x, y, z, 0],
            tangent: v
                .tangent
                .map(|value| (value.clamp(-1.0, 1.0) * 127.0).round() as i8),
            color: v
                .color
                .map(|value| (value.clamp(0.0, 1.0) * 65535.0).round() as u16),
            uv: v.uv,
        }
    }

    /// Whether the packed fields can hold the vertex. What is past a range by rounding alone is cut.
    fn packs(v: &Vertex3D) -> bool {
        let signed = |values: &[f32]| values.iter().all(|value| value.abs() <= 1.0001);
        signed(&v.normal)
            && signed(&v.tangent)
            && v.color
                .iter()
                .all(|value| (-0.0001..=1.0001).contains(value))
    }

    /// Locations 0, 1, 2, 3 and 6, as in `Vertex3D::desc()`.
    pub fn static_desc() -> gpu::VertexBufferLayout<'static> {
        const ATTRIBUTES: [gpu::VertexAttribute; 5] = [
            gpu::VertexAttribute {
                offset: 0,
                shader_location: 0,
                format: gpu::VertexFormat::Float32x3,
            },
            gpu::VertexAttribute {
                offset: 12,
                shader_location: 1,
                format: gpu::VertexFormat::Snorm16x4,
            },
            gpu::VertexAttribute {
                offset: 24,
                shader_location: 2,
                format: gpu::VertexFormat::Unorm16x4,
            },
            gpu::VertexAttribute {
                offset: 32,
                shader_location: 3,
                format: gpu::VertexFormat::Float32x2,
            },
            gpu::VertexAttribute {
                offset: 20,
                shader_location: 6,
                format: gpu::VertexFormat::Snorm8x4,
            },
        ];
        gpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as gpu::BufferAddress,
            step_mode: gpu::VertexStepMode::Vertex,
            attributes: &ATTRIBUTES,
        }
    }
}

/// Bytes of the shared zero buffer: one `vec4` of joints and one of weights.
pub(crate) const SKIN_ZERO_BYTES: u64 = 32;

/// Locations 4 (joints) and 5 (weights) from the zero buffer, the same 32
/// bytes for every vertex.
pub(crate) fn skin_zero_desc() -> gpu::VertexBufferLayout<'static> {
    const ATTRIBUTES: [gpu::VertexAttribute; 2] = [
        gpu::VertexAttribute {
            offset: 0,
            shader_location: 4,
            format: gpu::VertexFormat::Float32x4,
        },
        gpu::VertexAttribute {
            offset: 16,
            shader_location: 5,
            format: gpu::VertexFormat::Float32x4,
        },
    ];
    gpu::VertexBufferLayout {
        array_stride: 0,
        step_mode: gpu::VertexStepMode::Vertex,
        attributes: &ATTRIBUTES,
    }
}

/// The shared zero joints and weights every static draw binds.
pub(crate) fn create_skin_zero_buffer(device: &gpu::Device) -> gpu::Buffer {
    use crate::gpu::util::DeviceExt;
    device.create_buffer_init(&gpu::util::BufferInitDescriptor {
        label: Some("static_vertex_skin_zero"),
        contents: &[0u8; SKIN_ZERO_BYTES as usize],
        usage: gpu::BufferUsages::VERTEX,
    })
}

/// Set once a renderer is made on a backend that cannot use the static format.
static STATIC_LAYOUT_OFF: AtomicBool = AtomicBool::new(false);

/// Called when a renderer is made: OpenGL keeps every mesh at 96 bytes.
pub(crate) fn configure_for_backend(backend: gpu::Backend) {
    if backend == gpu::Backend::Gl {
        STATIC_LAYOUT_OFF.store(true, Ordering::Relaxed);
    }
}

fn static_layout_enabled() -> bool {
    !STATIC_LAYOUT_OFF.load(Ordering::Relaxed)
}

/// True when a vertex's joints and weights are all exactly +0.0: the zero
/// stream then gives a shader exactly what the vertex holds.
fn skin_is_zero(joints: [f32; 4], weights: [f32; 4]) -> bool {
    joints
        .iter()
        .chain(weights.iter())
        .all(|v| v.to_bits() == 0)
}

/// Which of the two formats a mesh's vertex buffer holds.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum VertexLayout {
    /// `Vertex3D`, 96 bytes: skinned meshes, immediate-mode geometry, OpenGL.
    #[default]
    Full96,
    /// `StaticVertex3D`, 40 bytes, joints and weights from the zero stream.
    Static,
}

impl VertexLayout {
    pub const fn stride(self) -> u64 {
        match self {
            VertexLayout::Full96 => 96,
            VertexLayout::Static => std::mem::size_of::<StaticVertex3D>() as u64,
        }
    }

    /// 32-bit words a vertex takes (storage readers of vertex buffers).
    pub const fn words(self) -> u32 {
        (self.stride() / 4) as u32
    }

    /// The layout of the mesh's own vertex stream (slot 0).
    pub fn primary_desc(self) -> gpu::VertexBufferLayout<'static> {
        match self {
            VertexLayout::Full96 => Vertex3D::desc(),
            VertexLayout::Static => StaticVertex3D::static_desc(),
        }
    }

    /// The format these vertices go to the GPU in: the static one when every
    /// joint and weight is exactly zero and the packed fields hold the rest.
    pub fn for_vertices(vertices: &[Vertex3D]) -> Self {
        if !static_layout_enabled() || !vertices.iter().all(Self::is_static) {
            VertexLayout::Full96
        } else {
            VertexLayout::Static
        }
    }

    /// As `for_vertices`, for a shared model primitive's compact store.
    pub fn for_store(store: &crate::models::VertexStore) -> Self {
        if let Some(geometry) = store.gpu_only() {
            return geometry.layout;
        }
        if !static_layout_enabled() || !(0..store.len()).all(|i| Self::is_static(&store.get(i))) {
            VertexLayout::Full96
        } else {
            VertexLayout::Static
        }
    }

    fn is_static(v: &Vertex3D) -> bool {
        skin_is_zero(v.joints, v.weights) && StaticVertex3D::packs(v)
    }

    /// Whether `vertices` can be stored in this format.
    pub(crate) fn holds(self, vertices: &[Vertex3D]) -> bool {
        self == VertexLayout::Full96 || vertices.iter().all(StaticVertex3D::packs)
    }

    /// The format of the shared static-geometry arena, which holds only
    /// unskinned meshes.
    pub fn arena() -> Self {
        if static_layout_enabled() {
            VertexLayout::Static
        } else {
            VertexLayout::Full96
        }
    }

    /// The bytes of `vertices` in this format.
    pub fn encode(self, vertices: &[Vertex3D]) -> std::borrow::Cow<'_, [u8]> {
        match self {
            VertexLayout::Full96 => std::borrow::Cow::Borrowed(bytemuck::cast_slice(vertices)),
            VertexLayout::Static => {
                let mut bytes = Vec::with_capacity(vertices.len() * self.stride() as usize);
                for v in vertices {
                    bytes.extend_from_slice(bytemuck::bytes_of(&StaticVertex3D::from_vertex(v)));
                }
                std::borrow::Cow::Owned(bytes)
            }
        }
    }
}

/// The vertex buffers of a pipeline drawing this layout, from the 96-byte
/// list `full` (`Vertex3D::desc()` first, then the pipeline's other
/// streams): the primary stream swapped and the zero stream appended.
pub(crate) fn layout_buffers<'a>(
    layout: VertexLayout,
    full: &[gpu::VertexBufferLayout<'a>],
) -> Vec<gpu::VertexBufferLayout<'a>> {
    debug_assert_eq!(
        full.first().map(|b| b.array_stride),
        Some(std::mem::size_of::<Vertex3D>() as u64)
    );
    let mut buffers = full.to_vec();
    if layout == VertexLayout::Static {
        buffers[0] = StaticVertex3D::static_desc();
        buffers.push(skin_zero_desc());
    }
    buffers
}

/// The slot of the zero stream in a pipeline with `streams` vertex buffers
/// besides the mesh's own (0, or 1 with instances or texture coordinates 1).
pub(crate) const fn zero_slot(streams: u32) -> u32 {
    1 + streams
}

/// Binds the zero joints and weights for a static draw (nothing for a
/// 96-byte one).
pub(crate) fn bind_skin_zero<'a>(
    pass: &mut gpu::RenderPass<'a>,
    layout: VertexLayout,
    slot: u32,
    zero: &'a gpu::Buffer,
) {
    if layout == VertexLayout::Static {
        pass.set_vertex_buffer(slot, zero.slice(..));
    }
}

/// One of something for each vertex layout: typically a pipeline.
pub struct ByLayout<T> {
    pub(crate) full: T,
    pub(crate) compact: T,
}

impl<T> ByLayout<T> {
    pub(crate) fn new(mut make: impl FnMut(VertexLayout) -> T) -> Self {
        Self {
            full: make(VertexLayout::Full96),
            compact: make(VertexLayout::Static),
        }
    }

    pub fn get(&self, layout: VertexLayout) -> &T {
        match layout {
            VertexLayout::Full96 => &self.full,
            VertexLayout::Static => &self.compact,
        }
    }
}

impl<T: Clone> Clone for ByLayout<T> {
    fn clone(&self) -> Self {
        Self {
            full: self.full.clone(),
            compact: self.compact.clone(),
        }
    }
}

/// A lazy pipeline for each layout of the same descriptor.
pub type MeshPipelines = ByLayout<LazyRenderPipeline>;

impl MeshPipelines {
    pub(crate) fn skinnable(
        device: &gpu::Device,
        shader: &super::cor_pipeline::Shader,
        layout: &super::cor_pipeline::Layout,
        desc: &gpu::RenderPipelineDescriptor<'_>,
    ) -> Self {
        Self::variants(device, desc, Some((shader, layout)))
    }

    /// Both layouts of `desc`, whose vertex buffers are the 96-byte list
    /// (see `layout_buffers`). The static one is labelled `<label>_static`.
    pub(crate) fn lazy(device: &gpu::Device, desc: &gpu::RenderPipelineDescriptor<'_>) -> Self {
        Self::variants(device, desc, None)
    }

    fn variants(
        device: &gpu::Device,
        desc: &gpu::RenderPipelineDescriptor<'_>,
        skin: Option<(&super::cor_pipeline::Shader, &super::cor_pipeline::Layout)>,
    ) -> Self {
        ByLayout::new(|layout| {
            let buffers = layout_buffers(layout, desc.vertex.buffers);
            let label = match layout {
                VertexLayout::Full96 => desc.label.map(str::to_owned),
                VertexLayout::Static => desc.label.map(|l| format!("{l}_static")),
            };
            let mut variant = desc.clone();
            variant.label = label.as_deref();
            variant.vertex.buffers = &buffers;
            match skin {
                Some((shader, groups)) if layout == VertexLayout::Full96 => {
                    LazyRenderPipeline::skinnable(device, shader, groups, &variant)
                }
                _ => LazyRenderPipeline::new(device, &variant),
            }
        })
    }

    /// Prewarm handles: both pipelines, or only the 96-byte one where the
    /// static format is off.
    pub(crate) fn warm_handles(&self) -> Vec<WarmHandle> {
        let mut handles = vec![self.full.warm_handle()];
        if static_layout_enabled() {
            handles.push(self.compact.warm_handle());
        }
        handles
    }
}

/// A scene-shader pipeline set and its twin with a leaf's diffuse transmission compiled in
/// (`override BLOOM_LEAF`, renderer/shaders/core.rs). The terms cost a fifth of the main pass on
/// pixels that are no leaf, so only a cut-out material's draws take the twin (`get_leaf`). It
/// derefs to the plain set: everything else draws as before.
pub struct LeafPipelines {
    plain: MeshPipelines,
    leaf: MeshPipelines,
}

impl LeafPipelines {
    /// Both sets of `desc`, whose fragment stage is the scene shader (it must declare
    /// `BLOOM_LEAF`), its constants none or the lean surface's only.
    pub(crate) fn skinnable(
        device: &gpu::Device,
        shader: &super::cor_pipeline::Shader,
        layout: &super::cor_pipeline::Layout,
        desc: &gpu::RenderPipelineDescriptor<'_>,
    ) -> Self {
        const LEAF: &[(&str, f64)] = &[("BLOOM_LEAF", 1.0)];
        const LEAN_LEAF: &[(&str, f64)] = &[("BLOOM_DETAILED_SURFACE", 0.0), ("BLOOM_LEAF", 1.0)];
        let mut leaf = desc.clone();
        let fragment = leaf
            .fragment
            .as_mut()
            .expect("a scene pipeline's fragment stage");
        fragment.compilation_options.constants = match fragment.compilation_options.constants {
            [] => LEAF,
            [("BLOOM_DETAILED_SURFACE", _)] => LEAN_LEAF,
            other => unreachable!("constants a leaf twin does not know: {other:?}"),
        };
        Self {
            plain: MeshPipelines::skinnable(device, shader, layout, desc),
            leaf: MeshPipelines::skinnable(device, shader, layout, &leaf),
        }
    }

    /// The pipeline for `layout`: the leaf twin for a cut-out material's draw.
    pub fn get_leaf(&self, layout: VertexLayout, leaf: bool) -> &LazyRenderPipeline {
        if leaf {
            self.leaf.get(layout)
        } else {
            self.plain.get(layout)
        }
    }

    /// Prewarm handles of both sets: a tree's first frame does not wait for its pipeline.
    pub(crate) fn warm_handles(&self) -> Vec<WarmHandle> {
        let mut handles = self.plain.warm_handles();
        handles.extend(self.leaf.warm_handles());
        handles
    }
}

impl std::ops::Deref for LeafPipelines {
    type Target = MeshPipelines;
    fn deref(&self) -> &MeshPipelines {
        &self.plain
    }
}

/// A pipeline for each layout of a descriptor that is created now, in the
/// caller's error scope (a game material's, whose errors the caller reports),
/// for the layout most meshes take (`VertexLayout::arena()`), and on first
/// use for the other. The two differ only in their vertex buffers, so the
/// second validates whenever the first does.
pub struct MeshPipelinePair {
    eager_layout: VertexLayout,
    eager: gpu::RenderPipeline,
    lazy: LazyRenderPipeline,
}

impl MeshPipelinePair {
    /// `desc`'s vertex buffers are the 96-byte list (see `layout_buffers`).
    pub(crate) fn new(
        device: &gpu::Device,
        shader: &super::cor_pipeline::Shader,
        layout: &super::cor_pipeline::Layout,
        desc: &gpu::RenderPipelineDescriptor<'_>,
    ) -> Self {
        let eager_layout = VertexLayout::arena();
        let lazy_layout = match eager_layout {
            VertexLayout::Full96 => VertexLayout::Static,
            VertexLayout::Static => VertexLayout::Full96,
        };
        let variant = |layout: VertexLayout| {
            let buffers = layout_buffers(layout, desc.vertex.buffers);
            let label = match layout {
                VertexLayout::Full96 => desc.label.map(str::to_owned),
                VertexLayout::Static => desc.label.map(|l| format!("{l}_static")),
            };
            (buffers, label)
        };
        let (eager_buffers, eager_label) = variant(eager_layout);
        let mut eager_desc = desc.clone();
        eager_desc.label = eager_label.as_deref();
        eager_desc.vertex.buffers = &eager_buffers;
        let eager = device.create_render_pipeline(&eager_desc);
        let (lazy_buffers, lazy_label) = variant(lazy_layout);
        let mut lazy_desc = desc.clone();
        lazy_desc.label = lazy_label.as_deref();
        lazy_desc.vertex.buffers = &lazy_buffers;
        let lazy = if shader.vertex.is_none() {
            LazyRenderPipeline::new(device, &lazy_desc)
        } else {
            LazyRenderPipeline::skinnable(device, shader, layout, &lazy_desc)
        };
        Self {
            eager_layout,
            eager,
            lazy,
        }
    }

    pub(crate) fn draw(
        &self,
        layout: VertexLayout,
        shader: Option<&gpu::ShaderModule>,
    ) -> &gpu::RenderPipeline {
        if let Some(module) = shader {
            self.lazy.specialized(&self.eager, Some(module))
        } else {
            self.get(layout)
        }
    }

    /// Makes what skinned meshes are drawn with, on this thread: the 96-byte pipeline, and with
    /// `shader` its twin for meshes skinned round their own centres.
    pub(super) fn build_skinned(&self, shader: Option<&gpu::ShaderModule>) {
        let _ = self.get(VertexLayout::Full96);
        if shader.is_some() {
            let _ = self.draw(VertexLayout::Full96, shader);
        }
    }

    /// Whether `build_skinned` has nothing left to make.
    pub(super) fn skinned_built(&self, centred: bool) -> bool {
        let plain = self.eager_layout == VertexLayout::Full96 || self.lazy.is_built();
        plain && (!centred || self.lazy.cor_built())
    }

    #[cfg(test)]
    pub(super) fn has_skin_recipe(&self) -> bool {
        self.lazy.has_skin_recipe()
    }

    pub fn get(&self, layout: VertexLayout) -> &gpu::RenderPipeline {
        if layout == self.eager_layout {
            &self.eager
        } else {
            &self.lazy
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vertex(i: usize) -> Vertex3D {
        let f = i as f32;
        Vertex3D {
            position: [f + 0.1, f + 0.2, f + 0.3],
            normal: [0.0, 1.0, -0.0],
            color: [0.25, 0.5, 0.75, 1.0],
            uv: [f * 0.5, -f],
            joints: [0.0; 4],
            weights: [0.0; 4],
            tangent: [1.0, 0.0, 0.0, -1.0],
        }
    }

    #[test]
    fn static_vertices_hold_the_vertex_within_a_step() {
        assert_eq!(std::mem::size_of::<StaticVertex3D>(), 40);
        for i in 0..2000 {
            let angle = i as f32 * 0.37;
            let v = Vertex3D {
                normal: [angle.sin() * 0.8, 0.6, angle.cos() * 0.8],
                color: [i as f32 / 1999.0, 0.0, 1.0, 0.013],
                tangent: [angle.cos(), 0.0, -angle.sin(), -1.0],
                ..vertex(i)
            };
            let packed = StaticVertex3D::from_vertex(&v);
            assert_eq!(packed.position, v.position);
            assert_eq!(packed.uv, v.uv);
            for axis in 0..3 {
                let normal = packed.normal[axis] as f32 / 32767.0;
                assert!((normal - v.normal[axis]).abs() <= 0.51 / 32767.0);
                let tangent = packed.tangent[axis] as f32 / 127.0;
                assert!((tangent - v.tangent[axis]).abs() <= 0.51 / 127.0);
            }
            assert_eq!(packed.normal[3], 0);
            assert_eq!(packed.tangent[3], -127, "the sign is exactly -1");
            for (stored, color) in packed.color.iter().zip(v.color) {
                assert!((*stored as f32 / 65535.0 - color).abs() <= 0.51 / 65535.0);
            }
        }
    }

    #[test]
    fn static_layout_describes_the_struct_and_all_locations() {
        let layout = StaticVertex3D::static_desc();
        assert_eq!(layout.array_stride, 40);
        let offset = |location: u32| {
            let found = layout
                .attributes
                .iter()
                .find(|a| a.shader_location == location);
            found.unwrap().offset as usize
        };
        assert_eq!(offset(0), std::mem::offset_of!(StaticVertex3D, position));
        assert_eq!(offset(1), std::mem::offset_of!(StaticVertex3D, normal));
        assert_eq!(offset(2), std::mem::offset_of!(StaticVertex3D, color));
        assert_eq!(offset(3), std::mem::offset_of!(StaticVertex3D, uv));
        assert_eq!(offset(6), std::mem::offset_of!(StaticVertex3D, tangent));
        let mut locations: Vec<u32> = layout
            .attributes
            .iter()
            .chain(skin_zero_desc().attributes)
            .map(|a| a.shader_location)
            .collect();
        locations.sort();
        assert_eq!(locations, vec![0, 1, 2, 3, 4, 5, 6]);
        for a in skin_zero_desc().attributes {
            assert!(a.offset + a.format.size() <= SKIN_ZERO_BYTES);
        }
    }

    #[test]
    fn a_value_the_packed_fields_cannot_hold_keeps_96_bytes() {
        let base: Vec<Vertex3D> = (0..3).map(vertex).collect();
        let changes: [fn(&mut Vertex3D); 5] = [
            |v| v.color[1] = 1.5,
            |v| v.color[3] = -0.1,
            |v| v.color[0] = f32::NAN,
            |v| v.normal = [0.0, 2.0, 0.0],
            |v| v.tangent[0] = -3.0,
        ];
        for change in changes {
            let mut vertices = base.clone();
            change(&mut vertices[1]);
            assert_eq!(VertexLayout::for_vertices(&vertices), VertexLayout::Full96);
            assert!(!VertexLayout::Static.holds(&vertices));
            assert!(VertexLayout::Full96.holds(&vertices));
            let store = crate::models::VertexStore::from_vertices(&vertices);
            assert_eq!(VertexLayout::for_store(&store), VertexLayout::Full96);
        }
        assert!(VertexLayout::Static.holds(&base));
        // past 1 by a conversion's rounding: cut to 1
        let mut rounded = base.clone();
        rounded[1].color = [1.0000001, -0.00001, 1.0, 1.0];
        rounded[1].normal = [0.0, 1.0000001, 0.0];
        assert_eq!(VertexLayout::for_vertices(&rounded), VertexLayout::arena());
        let packed = StaticVertex3D::from_vertex(&rounded[1]);
        assert_eq!(packed.color, [65535, 0, 65535, 65535]);
        assert_eq!(packed.normal, [0, 32767, 0, 0]);
    }

    #[test]
    fn skinned_vertices_keep_96_bytes() {
        let mut vertices: Vec<Vertex3D> = (0..3).map(vertex).collect();
        assert_eq!(VertexLayout::for_vertices(&vertices), VertexLayout::arena());
        vertices[1].weights = [0.5, 0.5, 0.0, 0.0];
        assert_eq!(VertexLayout::for_vertices(&vertices), VertexLayout::Full96);
        assert_eq!(
            VertexLayout::Full96.encode(&vertices).len(),
            vertices.len() * 96
        );
        let store = crate::models::VertexStore::from_vertices(&vertices);
        assert_eq!(VertexLayout::for_store(&store), VertexLayout::Full96);
    }

    #[test]
    fn any_skin_data_a_shader_could_read_keeps_96_bytes() {
        let base: Vec<Vertex3D> = (0..3).map(vertex).collect();
        for (joints, weights) in [
            ([7.0, 0.0, 0.0, 0.0], [0.0; 4]),   // joints, no weights
            ([0.0; 4], [0.005, 0.0, 0.0, 0.0]), // under the shaders' skin test
            ([-0.0, 0.0, 0.0, 0.0], [0.0; 4]),  // negative zero is not +0.0
        ] {
            let mut vertices = base.clone();
            vertices[2].joints = joints;
            vertices[2].weights = weights;
            assert_eq!(VertexLayout::for_vertices(&vertices), VertexLayout::Full96);
            let store = crate::models::VertexStore::from_vertices(&vertices);
            assert_eq!(VertexLayout::for_store(&store), VertexLayout::Full96);
        }
    }

    #[test]
    fn layouts_put_the_zero_stream_after_the_other_streams() {
        let full = [Vertex3D::desc(), super::super::types::secondary_uv_desc()];
        let compact = layout_buffers(VertexLayout::Static, &full);
        assert_eq!(compact.len(), 3);
        assert_eq!(compact[0].array_stride, 40);
        assert_eq!(compact[1].array_stride, full[1].array_stride);
        assert_eq!(compact[2].array_stride, 0);
        assert_eq!(zero_slot(1), 2);
        assert_eq!(layout_buffers(VertexLayout::Full96, &full).len(), 2);
        assert_eq!(VertexLayout::Static.words(), 10);
        assert_eq!(VertexLayout::Full96.words(), 24);
    }
}
