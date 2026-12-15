//! Acceleration structures for ray queries.
#![allow(unused_variables)]

use super::commands::CommandEncoder;
use super::device::Device;
use crate::gpu::{
    BlasGeometries, BlasGeometrySizeDescriptors, CreateBlasDescriptor, CreateTlasDescriptor,
};

#[derive(Clone, Debug)]
pub struct Blas {}

#[derive(Debug)]
pub struct Tlas {}

#[derive(Clone, Debug)]
pub struct TlasInstance {}

/// What a mesh is built from.
pub struct BlasBuildEntry<'a> {
    pub blas: &'a Blas,
    pub geometry: BlasGeometries<'a>,
}

impl TlasInstance {
    /// `transform` is 3 rows of 4. A query sees the instance if its mask shares a bit with `mask`.
    pub fn new(blas: &Blas, transform: [f32; 12], custom_data: u32, mask: u8) -> Self {
        todo!()
    }
}

impl Tlas {
    pub fn set(&mut self, index: usize, instance: Option<TlasInstance>) {
        todo!()
    }
    pub fn is_set(&self, index: usize) -> bool {
        todo!()
    }
}

impl Device {
    pub fn create_blas(
        &self,
        desc: &CreateBlasDescriptor<'_>,
        sizes: BlasGeometrySizeDescriptors,
    ) -> Blas {
        todo!()
    }
    pub fn create_tlas(&self, desc: &CreateTlasDescriptor<'_>) -> Tlas {
        todo!()
    }
}

impl CommandEncoder {
    pub fn build_acceleration_structures<'a>(
        &mut self,
        meshes: impl IntoIterator<Item = BlasBuildEntry<'a>>,
        scene: &Tlas,
    ) {
        todo!()
    }
}
