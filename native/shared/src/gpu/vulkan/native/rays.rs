//! Acceleration structures for ray queries. Not yet on Vulkan: the adapter reports no ray
//! queries, so nothing here is reached.

use super::{CommandEncoder, Device};
use crate::gpu::{BlasGeometries, BlasGeometrySizeDescriptors};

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

impl Device {
    pub fn create_blas(
        &self,
        _: &crate::gpu::CreateBlasDescriptor<'_>,
        _: BlasGeometrySizeDescriptors,
    ) -> Blas {
        panic!("gpu: no ray queries on Vulkan yet")
    }

    pub fn create_tlas(&self, _: &crate::gpu::CreateTlasDescriptor<'_>) -> Tlas {
        panic!("gpu: no ray queries on Vulkan yet")
    }
}

impl CommandEncoder {
    pub fn build_acceleration_structures<'a>(
        &mut self,
        _: impl IntoIterator<Item = BlasBuildEntry<'a>>,
        _: &Tlas,
    ) {
        panic!("gpu: no ray queries on Vulkan yet")
    }
}
