//! Ray queries: WebGPU has none. The names exist because the renderer's code for them is
//! compiled everywhere; the adapter offers no ray feature, so nothing here is reached.

use super::{BlasGeometries, BlasGeometrySizeDescriptors};
use super::{CommandEncoder, CreateBlasDescriptor, CreateTlasDescriptor, Device};

#[derive(Clone, Debug)]
pub struct Blas(());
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
        _: &CreateBlasDescriptor<'_>,
        _: BlasGeometrySizeDescriptors,
    ) -> Blas {
        unreachable!("the browser's device offers no ray queries")
    }

    pub fn create_tlas(&self, _: &CreateTlasDescriptor<'_>) -> Tlas {
        unreachable!("the browser's device offers no ray queries")
    }
}

impl CommandEncoder {
    pub fn build_acceleration_structures<'a>(
        &mut self,
        _: impl IntoIterator<Item = BlasBuildEntry<'a>>,
        _: &Tlas,
    ) {
        unreachable!("the browser's device offers no ray queries")
    }
}
