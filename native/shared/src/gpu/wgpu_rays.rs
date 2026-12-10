//! Acceleration structures for ray queries. Each is wgpu's and nothing else;
//! with `metal-hybrid` a Metal half beside it.

use super::Device;
#[cfg(feature = "metal-hybrid")]
use super::{
    hybrid,
    metal::{self, Kept},
};

/// The triangles of one mesh.
#[derive(Clone, Debug)]
pub struct Blas(
    ::wgpu::Blas,
    #[cfg(feature = "metal-hybrid")] Kept<metal::AccelerationStructure>,
);

/// The scene: instances of meshes.
#[derive(Clone, Debug)]
pub struct Tlas(
    pub(super) ::wgpu::Tlas,
    #[cfg(feature = "metal-hybrid")] pub(super) std::sync::Arc<metal::Scene>,
);

#[derive(Clone, Debug)]
pub struct TlasInstance(
    ::wgpu::TlasInstance,
    #[cfg(feature = "metal-hybrid")] Kept<metal::AccelerationStructure>,
);

impl TlasInstance {
    /// `transform` is 3 rows of 4. A query sees the instance if its mask shares a bit with `mask`.
    pub fn new(blas: &Blas, transform: [f32; 12], custom_data: u32, mask: u8) -> Self {
        Self(
            ::wgpu::TlasInstance::new(&blas.0, transform, custom_data, mask),
            #[cfg(feature = "metal-hybrid")]
            blas.1.clone(),
        )
    }
}

impl Tlas {
    /// What the next build puts at `index`.
    pub fn set(&mut self, index: usize, instance: Option<TlasInstance>) {
        #[cfg(feature = "metal-hybrid")]
        self.1.set(index, instance.as_ref().map(|i| i.1.clone()));
        self.0[index] = instance.map(|instance| instance.0);
    }

    pub fn is_set(&self, index: usize) -> bool {
        self.0.get()[index].is_some()
    }
}

/// What a mesh is built from.
pub struct BlasBuildEntry<'a> {
    pub blas: &'a Blas,
    pub geometry: ::wgpu::BlasGeometries<'a>,
}

impl<'a> BlasBuildEntry<'a> {
    pub(super) fn wgpu(self) -> ::wgpu::BlasBuildEntry<'a> {
        ::wgpu::BlasBuildEntry {
            blas: &self.blas.0,
            geometry: self.geometry,
        }
    }
}

impl Device {
    pub fn create_blas(
        &self,
        desc: &::wgpu::CreateBlasDescriptor<'_>,
        sizes: ::wgpu::BlasGeometrySizeDescriptors,
    ) -> Blas {
        let blas = self.wgpu().create_blas(desc, sizes);
        #[cfg(feature = "metal-hybrid")]
        let metal = hybrid::blas(&blas);
        Blas(
            blas,
            #[cfg(feature = "metal-hybrid")]
            metal,
        )
    }

    pub fn create_tlas(&self, desc: &::wgpu::CreateTlasDescriptor<'_>) -> Tlas {
        let tlas = self.wgpu().create_tlas(desc);
        #[cfg(feature = "metal-hybrid")]
        let metal = hybrid::tlas(&tlas);
        Tlas(
            tlas,
            #[cfg(feature = "metal-hybrid")]
            metal,
        )
    }
}
