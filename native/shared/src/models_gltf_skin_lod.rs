//! A glTF node can give its figure progressively coarser meshes in `extras.skin_lod`.
//! The array starts at level 1. Each mesh has its own scene node with the figure's skin.
//!
//! ```json
//! {"extras":{"skin_lod":[
//!   {"mesh":2,"from_m":8,"picture_px":1080,"vfov_deg":60,"triangles":9000,"replaces":[[0,1],[1,0]]},
//!   {"mesh":3,"from_m":16,"picture_px":1080,"vfov_deg":60,"triangles":3000,"replaces":[[0,1],[1,0]]}
//! ]}}
//! ```
//!
//! At picture height `picture_px` and vertical field of view `vfov_deg` in degrees,
//! the level starts at `from_m` metres. `triangles` is informative. Level 0 excludes
//! every level mesh. Level k adds its own placements and drops all placements of
//! the union of `replaces` pairs [glTF mesh index, primitive index] on this node.
//! When omitted, the replaced primitives are those with material `extras.cloth`.
//! Other placements stay visible at every level.

use super::{report, ModelPrimitiveSource, SkinLod, SkinLodPlacement};
use serde_json::Value;
use std::collections::{HashMap, HashSet};

#[derive(Default)]
pub(super) struct Levels {
    thresholds: Vec<f32>,
    meshes: HashMap<u32, usize>,
    replaces: HashSet<(u32, u32)>,
    cloth: bool,
}

fn index(value: &Value) -> Option<u32> {
    u32::try_from(value.as_u64()?).ok()
}

impl Levels {
    fn read(&mut self, node: gltf::Node<'_>, count: usize) -> Option<()> {
        if let Some(raw) = node.extras() {
            if let Some(levels) = serde_json::from_str::<Value>(raw.get())
                .ok()
                .as_ref()
                .and_then(|extras| extras.get("skin_lod"))
            {
                self.add(levels.as_array()?, count)?;
            }
        }
        for child in node.children() {
            self.read(child, count)?;
        }
        Some(())
    }

    fn add(&mut self, levels: &[Value], count: usize) -> Option<()> {
        let mut explicit = false;
        let mut thresholds = Vec::new();
        for (i, level) in levels.iter().enumerate() {
            let mesh = index(&level["mesh"])?;
            let distance = level["from_m"].as_f64()?;
            let height = level["picture_px"].as_f64()?;
            let fov = level["vfov_deg"].as_f64()?;
            if mesh as usize >= count
                || distance <= 0.0
                || height <= 0.0
                || fov <= 0.0
                || fov >= 180.0
            {
                return None;
            }
            let ppm = (height / (2.0 * distance * (0.5 * fov.to_radians()).tan())) as f32;
            if !ppm.is_finite()
                || ppm <= 0.0
                || thresholds.last().is_some_and(|&last| ppm >= last)
                || self.meshes.insert(mesh, i + 1).is_some_and(|k| k != i + 1)
            {
                return None;
            }
            thresholds.push(ppm);
            if let Some(pairs) = level.get("replaces") {
                explicit = true;
                for pair in pairs.as_array()? {
                    let [mesh, primitive] = pair.as_array()?.as_slice() else {
                        return None;
                    };
                    self.replaces.insert((index(mesh)?, index(primitive)?));
                }
            }
        }
        // All parts of one figure switch together.
        if !levels.is_empty() {
            if !self.thresholds.is_empty() && self.thresholds != thresholds {
                return None;
            }
            self.thresholds = thresholds;
            self.cloth |= !explicit;
        }
        Some(())
    }
}

pub(super) fn levels(gltf: &gltf::Gltf, label: Option<&str>) -> Option<Levels> {
    let mut levels = Levels::default();
    let count = gltf.meshes().count();
    if let Some(scene) = gltf.default_scene().or_else(|| gltf.scenes().next()) {
        for node in scene.nodes() {
            if levels.read(node, count).is_none() {
                report::refused(label, &"invalid or conflicting extras.skin_lod levels");
                return None;
            }
        }
    }
    Some(levels)
}

impl Levels {
    pub(super) fn mesh_level(&self, mesh: usize) -> usize {
        self.meshes.get(&(mesh as u32)).copied().unwrap_or(0)
    }
}

pub(super) fn placements(
    mut levels: Levels,
    gltf: &gltf::Gltf,
    sources: &[Option<ModelPrimitiveSource>],
    label: Option<&str>,
) -> Option<SkinLod> {
    if levels.thresholds.is_empty() {
        return Some(SkinLod::default());
    }

    // The importer skips lines and other primitives without triangles.
    let mut missing: HashSet<_> = levels.meshes.keys().copied().collect();
    let mut base = HashSet::new();
    for source in sources.iter().flatten() {
        if levels.meshes.contains_key(&source.mesh_index) {
            missing.remove(&source.mesh_index);
        } else {
            base.insert((source.mesh_index, source.primitive_index));
        }
    }
    if !missing.is_empty() || base.is_empty() || !levels.replaces.is_subset(&base) {
        report::refused(
            label,
            &"extras.skin_lod needs drawable level meshes and base primitives",
        );
        return None;
    }

    if levels.cloth {
        // Cloth may lack the second UV set needed to draw the fabric detail.
        for mesh in gltf.meshes() {
            for primitive in mesh.primitives() {
                let pair = (mesh.index() as u32, primitive.index() as u32);
                if base.contains(&pair)
                    && primitive
                        .material()
                        .extras()
                        .as_ref()
                        .and_then(|raw| serde_json::from_str::<Value>(raw.get()).ok())
                        .is_some_and(|extras| extras.get("cloth").is_some())
                {
                    levels.replaces.insert(pair);
                }
            }
        }
    }
    let placements = sources
        .iter()
        .map(|source| {
            let Some(s) = source else {
                return SkinLodPlacement::Always;
            };
            if let Some(&k) = levels.meshes.get(&s.mesh_index) {
                SkinLodPlacement::Only(k)
            } else if levels.replaces.contains(&(s.mesh_index, s.primitive_index)) {
                SkinLodPlacement::Only(0)
            } else {
                SkinLodPlacement::Always
            }
        })
        .collect();
    Some(SkinLod {
        placements,
        thresholds: levels.thresholds,
    })
}
