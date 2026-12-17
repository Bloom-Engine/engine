//! Whether the scene's meshes have their BLASes, the ray scene's part of each mesh's memory.
//!
//! A BLAS takes its memory when it is created, before it is built, and only the hardware traces
//! read it (SSGI on a ray-query device, traced GI, the path tracer). The renderer says each frame
//! whether one of them runs (`Renderer::ray_scene_wanted`). While none does, no mesh gets a BLAS
//! and those it had are freed. When one starts, every mesh gets its BLAS again and they are built
//! a few a frame, as after a load; the traces take their fallback until the TLAS is there.

use super::{IndexBuffer, SceneGraph, SceneNode};
use crate::gpu;

/// A new, unbuilt BLAS for `node`'s uploaded geometry.
pub(super) fn node_blas(device: &gpu::Device, node: &SceneNode) -> gpu::Blas {
    let size = gpu::BlasTriangleGeometrySizeDescriptor {
        vertex_format: gpu::VertexFormat::Float32x3,
        vertex_count: node.gpu_vertex_count,
        index_format: node.gpu_ib.as_ref().map(IndexBuffer::format),
        index_count: Some(node.gpu_index_count),
        flags: gpu::AccelerationStructureGeometryFlags::OPAQUE,
    };
    device.create_blas(
        &gpu::CreateBlasDescriptor {
            label: Some("scene_node_blas"),
            flags: gpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: gpu::AccelerationStructureUpdateMode::Build,
        },
        gpu::BlasGeometrySizeDescriptors::Triangles {
            descriptors: vec![size],
        },
    )
}

impl SceneGraph {
    /// Builds the ray scene or frees it, as `wanted`. True when that changed it.
    pub(crate) fn set_ray_scene(&mut self, device: &gpu::Device, wanted: bool) -> bool {
        let wanted = wanted && self.hw_rt_enabled;
        if wanted == self.ray_scene {
            return false;
        }
        self.ray_scene = wanted;
        self.tlas_version = self.tlas_version.wrapping_add(1);
        if !wanted {
            self.pending_blas_builds.clear();
            for resources in self.shared_gpu_resources.values_mut() {
                resources.blas = None;
                resources.blas_ready = false;
            }
            for (_, node) in self.nodes.iter_mut() {
                node.blas = None;
                node.blas_ready = false;
            }
            return true;
        }
        // Every uploaded mesh, as `prepare` would have given it one; meshes that share their
        // geometry share the BLAS.
        let shared = &mut self.shared_gpu_resources;
        let pending = &mut self.pending_blas_builds;
        for (handle, node) in self.nodes.iter_mut() {
            if node.blas.is_some()
                || node.render_layer != 0
                || node.no_ray_scene
                || node.gpu_index_count == 0
                || node.gpu_vb.is_none()
                || node.gpu_ib.is_none()
            {
                continue;
            }
            let cached = node.gpu_resource_key.and_then(|key| shared.get_mut(&key));
            if let Some(resources) = cached.as_ref().filter(|r| r.blas.is_some()) {
                node.blas = resources.blas.clone();
                node.blas_ready = resources.blas_ready;
                continue;
            }
            let blas = node_blas(device, node);
            if let Some(resources) = cached {
                resources.blas = Some(blas.clone());
                resources.blas_ready = false;
            }
            node.blas = Some(blas);
            node.blas_ready = false;
            pending.push(handle);
        }
        true
    }
}
