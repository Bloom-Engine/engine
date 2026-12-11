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
}

impl Scene {
    pub fn new(all: AccelerationStructure) -> Self {
        Self {
            all,
            meshes: Mutex::default(),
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
        let mut before = None;
        for mesh in meshes.iter().flatten() {
            let pointer: *const AccelerationStructure = &**mesh;
            if before != Some(pointer) {
                encoder.useResource_usage(ProtocolObject::from_ref(&***mesh), reads);
            }
            before = Some(pointer);
        }
    }
}
