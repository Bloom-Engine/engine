//! One skeleton for a whole glTF file: every skin's joints, and the moving nodes that are not joints.
//!
//! - The first skin's joints come first, in its order, so every joint number a game uses keeps its
//!   meaning. Then the other skins' joints that are not joints already.
//! - A node that is a joint of two skins with different inverse binds gets a second entry: same
//!   parent and rest pose, its own inverse bind, a copy of the node's movement, no children.
//! - Then the "rigid joints": every node on the path from a mesh without a skin up to the scene
//!   root (or up to a joint), where a node on that path moves in some animation and is no joint. A
//!   rigid joint's inverse bind is the identity, so its world matrix is the node's own: the matrix
//!   a mesh on it is drawn with (`ModelData::mesh_joints`).
//! - Each skinned primitive's vertex joint numbers are its skin's: `vertex_joints` turns them into
//!   the skeleton's at load.
//!
//! A file whose meshes do not move and that has one skin or none has the same skeleton as before.

use super::*;
use std::collections::{HashMap, HashSet};

pub(super) struct Layout {
    /// One entry a joint: the glTF node, its inverse bind.
    pub(super) joints: Vec<(usize, [[f32; 4]; 4])>,
    /// Per skin: its joint list's entries in `joints`.
    pub(super) skins: Vec<Vec<usize>>,
    /// Every entry of a node; the first is the one its children hang on.
    pub(super) node_joints: HashMap<usize, Vec<usize>>,
    /// The skin each mesh is drawn with: that of the first node that carries it with one.
    pub(super) mesh_skins: Vec<Option<usize>>,
    /// Entries before this are skins' joints, from it on rigid joints.
    pub(super) skin_entries: usize,
}

impl Layout {
    /// A skinned vertex's joints, from its skin's numbering to the skeleton's.
    pub(super) fn vertex_joints(&self, mesh: usize, joints: [u16; 4]) -> [f32; 4] {
        let table = self
            .mesh_skins
            .get(mesh)
            .copied()
            .flatten()
            .and_then(|skin| self.skins.get(skin));
        joints.map(|joint| {
            table
                .and_then(|table| table.get(joint as usize))
                .map_or(joint as usize, |&entry| entry) as f32
        })
    }

    /// The rigid joint a mesh on `node` moves with, if it moves.
    pub(super) fn rigid_joint(&self, node: usize) -> Option<usize> {
        let first = *self.node_joints.get(&node)?.first()?;
        (first >= self.skin_entries).then_some(first)
    }
}

/// The rigid joint of each placement (`ModelData::mesh_joints`): empty when no mesh moves.
pub(super) fn mesh_joints(
    gltf: &gltf::Gltf,
    buffer_data: &[Cow<[u8]>],
    sources: &[Option<ModelPrimitiveSource>],
) -> Vec<Option<u32>> {
    let layout = layout(gltf, buffer_data);
    if layout.joints.len() == layout.skin_entries {
        return Vec::new();
    }
    let instances = super::bake::selected_scene_instances(gltf);
    sources
        .iter()
        .map(|source| {
            let source = source.as_ref()?;
            let placement = instances
                .get(source.mesh_index as usize)?
                .get(source.placement_index as usize)?;
            layout.rigid_joint(placement.node).map(|joint| joint as u32)
        })
        .collect()
}

fn inverse_binds(
    gltf: &gltf::Gltf,
    buffer_data: &[Cow<[u8]>],
    skin: &gltf::Skin<'_>,
) -> Vec<[[f32; 4]; 4]> {
    let count = skin.joints().count();
    let data = skin
        .inverse_bind_matrices()
        .map(|accessor| read_accessor_f32(gltf, buffer_data, &accessor))
        .unwrap_or_default();
    (0..count)
        .map(|joint| {
            let base = joint * 16;
            if base + 16 > data.len() {
                return mat4_identity();
            }
            // column-major in glTF and here
            let mut matrix = [[0.0f32; 4]; 4];
            for column in 0..4 {
                for row in 0..4 {
                    matrix[column][row] = data[base + column * 4 + row];
                }
            }
            matrix
        })
        .collect()
}

fn same_matrix(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]) -> bool {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .all(|(x, y)| (x - y).abs() <= 1e-5 * (1.0 + x.abs().max(y.abs())))
}

/// Nodes some animation moves (translation, rotation or scale).
fn moving_nodes(gltf: &gltf::Gltf) -> HashSet<usize> {
    gltf.animations()
        .flat_map(|animation| animation.channels())
        .filter(|channel| {
            channel.target().property() != gltf::animation::Property::MorphTargetWeights
        })
        .map(|channel| channel.target().node().index())
        .collect()
}

pub(super) fn layout(gltf: &gltf::Gltf, buffer_data: &[Cow<[u8]>]) -> Layout {
    let mut joints: Vec<(usize, [[f32; 4]; 4])> = Vec::new();
    let mut node_joints: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut skins = Vec::new();
    for skin in gltf.skins() {
        let binds = inverse_binds(gltf, buffer_data, &skin);
        let mut table = Vec::with_capacity(binds.len());
        for (node, bind) in skin.joints().zip(binds) {
            let node = node.index();
            let entries = node_joints.entry(node).or_default();
            let entry = match entries
                .iter()
                .find(|&&entry| same_matrix(&joints[entry].1, &bind))
            {
                Some(&entry) => entry,
                None => {
                    joints.push((node, bind));
                    entries.push(joints.len() - 1);
                    joints.len() - 1
                }
            };
            table.push(entry);
        }
        skins.push(table);
    }

    let mut parent_of: HashMap<usize, usize> = HashMap::new();
    for node in gltf.nodes() {
        for child in node.children() {
            parent_of.insert(child.index(), node.index());
        }
    }
    let skin_entries = joints.len();
    let moving = moving_nodes(gltf);
    for node in gltf.nodes() {
        if node.mesh().is_none() || node.skin().is_some() {
            continue;
        }
        // The path up to the root or the first joint, and whether a node on it moves.
        let mut path = Vec::new();
        let mut at = Some(node.index());
        while let Some(index) = at {
            if node_joints.contains_key(&index) {
                break;
            }
            path.push(index);
            at = parent_of.get(&index).copied();
        }
        if !path.iter().any(|index| moving.contains(index)) {
            continue;
        }
        // from the top down, so a parent comes before its children
        for &index in path.iter().rev() {
            node_joints.entry(index).or_insert_with(|| {
                joints.push((index, mat4_identity()));
                vec![joints.len() - 1]
            });
        }
    }

    let mut mesh_skins = vec![None; gltf.meshes().count()];
    for node in gltf.nodes() {
        if let (Some(mesh), Some(skin)) = (node.mesh(), node.skin()) {
            let slot = &mut mesh_skins[mesh.index()];
            if slot.is_none() {
                *slot = Some(skin.index());
            }
        }
    }
    Layout {
        joints,
        skins,
        node_joints,
        mesh_skins,
        skin_entries,
    }
}

/// The skeleton for `layout`; None for a file without skins or moving meshes.
pub(super) fn skeleton(gltf: &gltf::Gltf, layout: &Layout) -> Option<SkeletonData> {
    if layout.joints.is_empty() {
        return None;
    }
    let nodes: Vec<gltf::Node<'_>> = gltf.nodes().collect();
    let mut joints: Vec<JointData> = layout
        .joints
        .iter()
        .map(|&(node, inverse_bind)| {
            let (t, r, s) = nodes[node].transform().decomposed();
            JointData {
                inverse_bind,
                children: Vec::new(),
                name: nodes[node].name().unwrap_or("").to_string(),
                rest_translation: t,
                rest_rotation: r,
                rest_scale: s,
            }
        })
        .collect();
    // A joint's children in its node's order, all entries of each. A skin's joint never hangs on a
    // rigid joint: its pose stays what it was (relative to the skin's roots).
    let mut has_parent = vec![false; joints.len()];
    for (entry, &(node, _)) in layout.joints.iter().enumerate() {
        if layout.node_joints[&node].first() != Some(&entry) {
            continue; // a second entry has no children
        }
        for child in nodes[node].children() {
            for &child_entry in layout.node_joints.get(&child.index()).into_iter().flatten() {
                if entry >= layout.skin_entries && child_entry < layout.skin_entries {
                    continue;
                }
                joints[entry].children.push(child_entry);
                has_parent[child_entry] = true;
            }
        }
    }
    let root_joints = (0..joints.len()).filter(|&j| !has_parent[j]).collect();
    Some(SkeletonData {
        joints,
        root_joints,
        rigid_from: layout.skin_entries,
    })
}
