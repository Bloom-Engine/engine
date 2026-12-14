//! Acceleration structures for ray queries. Each is wgpu's and nothing else;
//! with `vulkan-hybrid` a Vulkan half beside it.

#[cfg(bloom_hybrid)]
use super::{
    hybrid,
    metal::{self, Kept},
};
use super::{wgpu_vocab, BlasGeometries, Device};
use super::{BlasGeometrySizeDescriptors, CreateBlasDescriptor, CreateTlasDescriptor};

/// The triangles of one mesh.
#[derive(Clone, Debug)]
pub struct Blas(
    ::wgpu::Blas,
    #[cfg(bloom_hybrid)] Kept<metal::AccelerationStructure>,
);

/// The scene: instances of meshes.
#[derive(Clone, Debug)]
pub struct Tlas(
    pub(super) ::wgpu::Tlas,
    #[cfg(bloom_hybrid)] pub(super) std::sync::Arc<metal::Scene>,
);

#[derive(Clone, Debug)]
pub struct TlasInstance(
    ::wgpu::TlasInstance,
    #[cfg(bloom_hybrid)] Kept<metal::AccelerationStructure>,
);

impl TlasInstance {
    /// `transform` is 3 rows of 4. A query sees the instance if its mask shares a bit with `mask`.
    pub fn new(blas: &Blas, transform: [f32; 12], custom_data: u32, mask: u8) -> Self {
        Self(
            ::wgpu::TlasInstance::new(&blas.0, transform, custom_data, mask),
            #[cfg(bloom_hybrid)]
            blas.1.clone(),
        )
    }
}

impl Tlas {
    /// What the next build puts at `index`.
    pub fn set(&mut self, index: usize, instance: Option<TlasInstance>) {
        #[cfg(bloom_hybrid)]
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
    pub geometry: BlasGeometries<'a>,
}

impl<'a> BlasBuildEntry<'a> {
    /// The sizes of the geometries in wgpu's terms, which wgpu's entry borrows.
    pub(super) fn wgpu_sizes(&self) -> Vec<::wgpu::BlasTriangleGeometrySizeDescriptor> {
        let BlasGeometries::TriangleGeometries(geometries) = &self.geometry;
        geometries
            .iter()
            .map(|geometry| wgpu_vocab::geometry_size(geometry.size))
            .collect()
    }

    pub(super) fn wgpu<'b>(
        &'b self,
        sizes: &'b [::wgpu::BlasTriangleGeometrySizeDescriptor],
    ) -> ::wgpu::BlasBuildEntry<'b> {
        let BlasGeometries::TriangleGeometries(geometries) = &self.geometry;
        let geometries = geometries.iter().zip(sizes);
        ::wgpu::BlasBuildEntry {
            blas: &self.blas.0,
            geometry: ::wgpu::BlasGeometries::TriangleGeometries(
                geometries
                    .map(|(geometry, size)| ::wgpu::BlasTriangleGeometry {
                        size,
                        vertex_buffer: geometry.vertex_buffer,
                        first_vertex: geometry.first_vertex,
                        vertex_stride: geometry.vertex_stride,
                        index_buffer: geometry.index_buffer.map(|buffer| &**buffer),
                        first_index: geometry.first_index,
                        transform_buffer: geometry.transform_buffer.map(|buffer| &**buffer),
                        transform_buffer_offset: geometry.transform_buffer_offset,
                    })
                    .collect(),
            ),
        }
    }
}

impl Device {
    pub fn create_blas(
        &self,
        desc: &CreateBlasDescriptor<'_>,
        sizes: BlasGeometrySizeDescriptors,
    ) -> Blas {
        let blas = self
            .wgpu()
            .create_blas(&wgpu_vocab::blas(desc), wgpu_vocab::geometry_sizes(sizes));
        #[cfg(bloom_hybrid)]
        let metal = hybrid::blas(&blas);
        Blas(
            blas,
            #[cfg(bloom_hybrid)]
            metal,
        )
    }

    pub fn create_tlas(&self, desc: &CreateTlasDescriptor<'_>) -> Tlas {
        let tlas = self.wgpu().create_tlas(&wgpu_vocab::tlas(desc));
        #[cfg(bloom_hybrid)]
        let metal = hybrid::tlas(&tlas);
        Tlas(
            tlas,
            #[cfg(bloom_hybrid)]
            metal,
        )
    }
}
