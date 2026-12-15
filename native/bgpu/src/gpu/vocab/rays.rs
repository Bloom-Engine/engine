//! Query sets, and what acceleration structures are made from (slice 2). Shapes as wgpu-types 29.

use super::super::types::flags;
use super::super::Label;
use super::pipeline::{IndexFormat, VertexFormat};

flags! {
    /// What a pipeline-statistics query counts.
    PipelineStatisticsTypes:
    VERTEX_SHADER_INVOCATIONS = 0;
    CLIPPER_INVOCATIONS = 1;
    CLIPPER_PRIMITIVES_OUT = 2;
    FRAGMENT_SHADER_INVOCATIONS = 3;
    COMPUTE_SHADER_INVOCATIONS = 4;
}

impl Default for PipelineStatisticsTypes {
    fn default() -> Self {
        Self::empty()
    }
}

impl std::fmt::Display for PipelineStatisticsTypes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(self, f)
    }
}

/// What a query set's queries measure.
#[derive(Copy, Clone, Debug)]
pub enum QueryType {
    Occlusion,
    Timestamp,
    PipelineStatistics(PipelineStatisticsTypes),
}

/// What a query set is made from.
#[derive(Clone, Debug)]
pub struct QuerySetDescriptor<'a> {
    pub label: Label<'a>,
    pub ty: QueryType,
    pub count: u32,
}

flags! {
    /// How an acceleration structure is built and may be changed.
    AccelerationStructureFlags:
    ALLOW_UPDATE = 0;
    ALLOW_COMPACTION = 1;
    PREFER_FAST_TRACE = 2;
    PREFER_FAST_BUILD = 3;
    LOW_MEMORY = 4;
    USE_TRANSFORM = 5;
    ALLOW_RAY_HIT_VERTEX_RETURN = 6;
}

impl Default for AccelerationStructureFlags {
    fn default() -> Self {
        Self::empty()
    }
}

flags! {
    /// How one geometry of a bottom-level structure is hit.
    AccelerationStructureGeometryFlags:
    OPAQUE = 0;
    NO_DUPLICATE_ANY_HIT_INVOCATION = 1;
}

impl Default for AccelerationStructureGeometryFlags {
    fn default() -> Self {
        Self::empty()
    }
}

/// Whether a build may update a structure in place.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AccelerationStructureUpdateMode {
    #[default]
    Build,
    PreferUpdate,
}

/// What a bottom-level acceleration structure is made from.
#[derive(Clone, Debug)]
pub struct CreateBlasDescriptor<'a> {
    pub label: Label<'a>,
    pub flags: AccelerationStructureFlags,
    pub update_mode: AccelerationStructureUpdateMode,
}

/// What a top-level acceleration structure is made from.
#[derive(Clone, Debug)]
pub struct CreateTlasDescriptor<'a> {
    pub label: Label<'a>,
    pub max_instances: u32,
    pub flags: AccelerationStructureFlags,
    pub update_mode: AccelerationStructureUpdateMode,
}

/// The size of one triangle geometry of a bottom-level structure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlasTriangleGeometrySizeDescriptor {
    pub vertex_format: VertexFormat,
    pub vertex_count: u32,
    pub index_format: Option<IndexFormat>,
    pub index_count: Option<u32>,
    pub flags: AccelerationStructureGeometryFlags,
}

/// The sizes of a bottom-level structure's geometries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlasGeometrySizeDescriptors {
    Triangles {
        descriptors: Vec<BlasTriangleGeometrySizeDescriptor>,
    },
}

/// The geometries of one bottom-level structure, for a build.
pub enum BlasGeometries<'a> {
    TriangleGeometries(Vec<BlasTriangleGeometry<'a>>),
}

/// One triangle geometry and the buffers it is read from.
pub struct BlasTriangleGeometry<'a> {
    pub size: &'a BlasTriangleGeometrySizeDescriptor,
    pub vertex_buffer: &'a super::super::Buffer,
    pub first_vertex: u32,
    pub vertex_stride: u64,
    pub index_buffer: Option<&'a super::super::Buffer>,
    pub first_index: Option<u32>,
    /// Nothing has one.
    pub transform_buffer: Option<&'a super::super::Buffer>,
    pub transform_buffer_offset: Option<u64>,
}
