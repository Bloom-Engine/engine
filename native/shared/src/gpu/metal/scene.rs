//! The scene rays are traced through.

use super::{AccelerationStructure, Kept};
use objc2::runtime::ProtocolObject;
use objc2_metal::*;
use std::sync::Mutex;

/// The structure over all instances, and the meshes they refer to. Metal does
/// not find those by itself: a pass has to name each one.
#[derive(Debug)]
pub struct Scene {
    pub all: AccelerationStructure,
    meshes: Mutex<Vec<Option<Kept<AccelerationStructure>>>>,
    /// `all`'s bytes in `gpu::memory`, until the scene is freed.
    _memory: crate::gpu::memory::Held,
}

impl Scene {
    pub fn new(all: AccelerationStructure) -> Self {
        let bytes = MTLAllocation::allocatedSize(&*all);
        Self {
            all,
            meshes: Mutex::default(),
            _memory: crate::gpu::memory::Held::new(crate::gpu::memory::Kind::Tlas, bytes),
        }
    }

    pub fn set(&self, index: usize, mesh: Option<Kept<AccelerationStructure>>) {
        let mut meshes = self.meshes.lock().unwrap_or_else(|e| e.into_inner());
        if index >= meshes.len() {
            meshes.resize(index + 1, None);
        }
        meshes[index] = mesh;
    }

    pub fn reside(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        let reads = MTLResourceUsage::Read;
        encoder.useResource_usage(ProtocolObject::from_ref(&*self.all), reads);
        let meshes = self.meshes.lock().unwrap_or_else(|e| e.into_inner());
        // Once for each mesh, however many instances it has and wherever they are.
        let mut told = std::collections::HashSet::new();
        for mesh in meshes.iter().flatten() {
            let pointer: *const AccelerationStructure = &**mesh;
            if told.insert(pointer) {
                encoder.useResource_usage(ProtocolObject::from_ref(&***mesh), reads);
                crate::gpu::totals::count_builds(|b| b.residency_calls += 1);
            }
        }
    }
}
