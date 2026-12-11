//! Acceleration structures for ray queries. Not on Direct3D 12: Bloom's Vulkan backend has
//! none, and the ticket asks for DXR only where Vulkan has it. Ray queries are only on wgpu.
//! The adapter reports none, so nothing here is reached.

use super::{Buffer, CommandEncoder, Device};
use ::wgpu::{BlasGeometrySizeDescriptors, BlasTriangleGeometrySizeDescriptor};

/// The triangles of one mesh.
#[derive(Clone, Debug)]
pub struct Blas(());

/// The scene: instances of meshes.
#[derive(Clone, Debug)]
pub struct Tlas(());

#[derive(Clone, Debug)]
pub struct TlasInstance(());

impl TlasInstance {
    pub fn new(_: &Blas, _transform: [f32; 12], _custom_data: u32, _mask: u8) -> Self {
        Self(())
    }
}

impl Tlas {
    pub fn set(&mut self, _index: usize, _instance: Option<TlasInstance>) {}

    pub fn is_set(&self, _index: usize) -> bool {
        false
    }
}

pub struct BlasBuildEntry<'a> {
    pub blas: &'a Blas,
    pub geometry: BlasGeometries<'a>,
}

pub enum BlasGeometries<'a> {
    TriangleGeometries(Vec<BlasTriangleGeometry<'a>>),
}

pub struct BlasTriangleGeometry<'a> {
    pub size: &'a BlasTriangleGeometrySizeDescriptor,
    pub vertex_buffer: &'a Buffer,
    pub first_vertex: u32,
    pub vertex_stride: u64,
    pub index_buffer: Option<&'a Buffer>,
    pub first_index: Option<u32>,
    pub transform_buffer: Option<&'a Buffer>,
    pub transform_buffer_offset: Option<u64>,
}

impl Device {
    pub fn create_blas(
        &self,
        _: &::wgpu::CreateBlasDescriptor<'_>,
        _: BlasGeometrySizeDescriptors,
    ) -> Blas {
        panic!("gpu: no ray queries on Direct3D 12 yet")
    }

    pub fn create_tlas(&self, _: &::wgpu::CreateTlasDescriptor<'_>) -> Tlas {
        panic!("gpu: no ray queries on Direct3D 12 yet")
    }
}

impl CommandEncoder {
    pub fn build_acceleration_structures<'a>(
        &mut self,
        _: impl IntoIterator<Item = BlasBuildEntry<'a>>,
        _: &Tlas,
    ) {
        panic!("gpu: no ray queries on Direct3D 12 yet")
    }
}
