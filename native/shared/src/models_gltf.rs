//! glTF/GLB loading — everything that touches the optional `gltf` /
//! `image_dds` dependencies (the EN-014 `models3d` feature). Split out
//! of `models.rs` (EN-052 line ratchet) by EN-063, which re-gated the
//! loaders: this whole module compiles only with `models3d`, so pure-2D
//! and web-without-3D builds drop the parsers and their deps entirely.
//! The always-compiled half of the model system (structs, mixer-driven
//! animation update, procedural mesh gen) stays in `models.rs`.

use super::*;
use std::borrow::Cow;

#[path = "models_gltf_layered_pbr.rs"]
mod layered_pbr_import;
use layered_pbr_import::{
    layered_pbr_from_material, retain_layered_normal_image_indices, retain_material_tex_coords_1,
    texture_binding_from_info,
};
#[path = "models_gltf_material.rs"]
mod material_import;
#[cfg(test)]
use material_import::unsupported_material_extension_diagnostics;
use material_import::{
    apply_transmission_hack, emit_unsupported_material_extension_diagnostics,
    transmission_from_material,
};
#[path = "models_gltf_anim_file.rs"]
mod anim_file;
#[path = "models_gltf_bake.rs"]
mod bake;
#[path = "models_gltf_morph.rs"]
mod morph;
#[path = "models_gltf_parse.rs"]
mod parse;
pub use bake::require_source_geometry_hash;
#[path = "models_gltf_texture_io.rs"]
mod texture_io;
#[path = "models_gltf_texture_semantics.rs"]
mod texture_semantics;
#[path = "models_gltf_transform.rs"]
mod transform;
use bake::{
    complete_geometry_source_hash, model_bounds, share_scene_mesh_instances,
    shared_or_owned_instance,
};
use texture_io::{
    base64_decode, decode_texture_bytes, register_compressed_image, stage_texture_bytes,
    swap_extension,
};
use texture_semantics::srgb_material_image_indices;

/// Walk the scene graph and collect EVERY world-space transform that
/// references each mesh. Unlike `walk_scene_for_mesh_transforms` which
/// records only the first occurrence, this version captures every
/// instance — so glTF scenes with heavy mesh reuse (Bistro: 5910 nodes
/// referencing 551 unique meshes) render every chair / bollard / chain
/// / bush instead of collapsing to a single copy each.
#[derive(Clone, Copy, Debug, PartialEq)]
struct MeshInstance {
    transform: [[f32; 4]; 4],
    cast_shadow: bool,
}

fn node_casts_shadow(node: &gltf::Node<'_>) -> bool {
    node.extras()
        .as_ref()
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(raw.get()).ok())
        .and_then(|extras| {
            extras
                .get("BLOOM_cast_shadow")
                .and_then(|value| value.as_bool())
        })
        .unwrap_or(true)
}

fn walk_scene_collect_instances(
    node: &gltf::Node,
    parent: &[[f32; 4]; 4],
    out: &mut [Vec<MeshInstance>],
) {
    let local = node.transform().matrix();
    let world = mat4_mul(parent, &local);
    if let Some(mesh) = node.mesh() {
        let idx = mesh.index();
        if idx < out.len() {
            out[idx].push(MeshInstance {
                transform: world,
                cast_shadow: node_casts_shadow(node),
            });
        }
    }
    for child in node.children() {
        walk_scene_collect_instances(&child, &world, out);
    }
}

// ============================================================
// glTF animation loader
// ============================================================

fn read_accessor_f32(
    _gltf: &gltf::Gltf,
    buffer_data: &[Cow<[u8]>],
    accessor: &gltf::Accessor,
) -> Vec<f32> {
    let view = match accessor.view() {
        Some(v) => v,
        None => return Vec::new(),
    };
    let buf_idx = view.buffer().index();
    if buf_idx >= buffer_data.len() {
        return Vec::new();
    }
    let buf = &buffer_data[buf_idx];
    let offset = view.offset() + accessor.offset();
    let count = accessor.count();
    let stride = view.stride().unwrap_or(accessor.size());
    let component_count = match accessor.dimensions() {
        gltf::accessor::Dimensions::Scalar => 1,
        gltf::accessor::Dimensions::Vec2 => 2,
        gltf::accessor::Dimensions::Vec3 => 3,
        gltf::accessor::Dimensions::Vec4 => 4,
        gltf::accessor::Dimensions::Mat4 => 16,
        _ => 1,
    };

    let mut result = Vec::with_capacity(count * component_count);
    for i in 0..count {
        let base = offset + i * stride;
        for c in 0..component_count {
            let byte_offset = base + c * 4;
            if byte_offset + 4 <= buf.len() {
                let val = f32::from_le_bytes([
                    buf[byte_offset],
                    buf[byte_offset + 1],
                    buf[byte_offset + 2],
                    buf[byte_offset + 3],
                ]);
                result.push(val);
            } else {
                result.push(0.0);
            }
        }
    }
    result
}

/// The glTF's buffers, in order. The GLB binary chunk is moved out of the
/// parsed file, not cloned (a clone was a third copy of the file at the peak
/// of a load). Inline base64 buffers are decoded; an external `.bin` next to
/// the file is read from `base_dir` (with `strict`, a missing one fails the
/// load; otherwise it is an empty buffer).
fn take_buffers<'a>(
    gltf: &mut gltf::Gltf,
    glb_bin: Option<&'a [u8]>,
    base_dir: Option<&std::path::Path>,
    strict: bool,
) -> Option<Vec<Cow<'a, [u8]>>> {
    let mut bin: Option<Cow<'a, [u8]>> = match glb_bin {
        Some(b) => Some(Cow::Borrowed(b)),
        None => gltf.blob.take().map(Cow::Owned),
    };
    let mut buffer_data: Vec<Cow<'a, [u8]>> = Vec::new();
    for buffer in gltf.buffers() {
        let bytes: Cow<'a, [u8]> = match buffer.source() {
            gltf::buffer::Source::Bin => bin.take().unwrap_or_default(),
            gltf::buffer::Source::Uri(uri) => Cow::Owned({
                if let Some(encoded) = uri.strip_prefix("data:application/octet-stream;base64,") {
                    let mut decoded = Vec::new();
                    let _ = base64_decode(encoded, &mut decoded);
                    decoded
                } else if let Some(dir) = base_dir {
                    match std::fs::read(dir.join(uri)) {
                        Ok(bytes) => bytes,
                        Err(_) if strict => return None,
                        Err(_) => Vec::new(),
                    }
                } else {
                    Vec::new()
                }
            }),
        };
        buffer_data.push(bytes);
    }
    Some(buffer_data)
}

pub fn load_gltf_animation(data: &[u8]) -> Option<ModelAnimation> {
    let (mut gltf, glb_bin) = parse::parse_borrowed(data)?;
    let buffer_data = take_buffers(&mut gltf, glb_bin, None, false)?;
    animation_from(&gltf, &buffer_data)
}

/// A GLB's skeleton and clips read from the file itself: the JSON and only the
/// byte ranges the skin and the animations use (models_gltf_anim_file.rs).
/// Anything that does not handle falls back to reading the whole file.
pub fn load_gltf_animation_file(path: &std::path::Path) -> Option<ModelAnimation> {
    if let Some(anim) = anim_file::load(path) {
        return anim;
    }
    load_gltf_animation(&std::fs::read(path).ok()?)
}

fn animation_from(gltf: &gltf::Gltf, buffer_data: &[Cow<[u8]>]) -> Option<ModelAnimation> {
    // Parse skeleton from the first skin
    let skeleton = if let Some(skin) = gltf.skins().next() {
        let joints_nodes: Vec<_> = skin.joints().collect();
        let joint_count = joints_nodes.len();

        // Build a mapping from node index to joint index
        let mut node_to_joint = std::collections::HashMap::new();
        for (ji, node) in joints_nodes.iter().enumerate() {
            node_to_joint.insert(node.index(), ji);
        }

        // Read inverse bind matrices
        let ibm_data = if let Some(accessor) = skin.inverse_bind_matrices() {
            read_accessor_f32(&gltf, &buffer_data, &accessor)
        } else {
            let mut default_ibm = Vec::with_capacity(joint_count * 16);
            for _ in 0..joint_count {
                default_ibm.extend_from_slice(&[
                    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
                ]);
            }
            default_ibm
        };

        let mut joints = Vec::with_capacity(joint_count);
        let mut root_joints = Vec::new();

        for (ji, node) in joints_nodes.iter().enumerate() {
            let mut ibm = [[0.0f32; 4]; 4];
            let base = ji * 16;
            if base + 16 <= ibm_data.len() {
                // glTF stores column-major; read directly (we also use column-major)
                for a in 0..4 {
                    for b in 0..4 {
                        ibm[a][b] = ibm_data[base + a * 4 + b];
                    }
                }
            } else {
                ibm = mat4_identity();
            }

            // Blender FBX export bakes 100x scale into IBMs (converts m→cm for bone space).
            // This is NEEDED because Blender also pre-scales vertex positions to meters.
            // The 100x in IBMs converts meter-space vertices to cm-space bone transforms.
            // DO NOT normalize — the scale is intentional and required.

            let children: Vec<usize> = node
                .children()
                .filter_map(|child| node_to_joint.get(&child.index()).copied())
                .collect();

            let name = node.name().unwrap_or("").to_string();
            let (t, r, s) = node.transform().decomposed();

            joints.push(JointData {
                inverse_bind: ibm,
                children,
                name,
                rest_translation: t,
                rest_rotation: r,
                rest_scale: s,
            });
        }

        // Find root joints (joints that are not children of any other joint)
        let mut is_child = vec![false; joint_count];
        for joint in &joints {
            for &child in &joint.children {
                if child < joint_count {
                    is_child[child] = true;
                }
            }
        }
        for i in 0..joint_count {
            if !is_child[i] {
                root_joints.push(i);
            }
        }

        #[cfg(debug_assertions)]
        {
            eprintln!(
                "[anim] Skeleton: {} joints, {} roots",
                joints.len(),
                root_joints.len()
            );
            for (i, j) in joints.iter().enumerate() {
                if i < 5 || i == joints.len() - 1 {
                    eprintln!(
                        "[anim]   joint {}: '{}' children={:?}",
                        i, j.name, j.children
                    );
                }
            }
        }

        Some(SkeletonData {
            joints,
            root_joints,
        })
    } else {
        #[cfg(debug_assertions)]
        eprintln!("[anim] No skin found in glTF!");
        None
    };

    // Parse animations
    let mut animations = Vec::new();
    let morph_slots = morph::morph_slots(&gltf);
    for anim in gltf.animations() {
        let mut channels = Vec::new();
        let mut morph_tracks = Vec::new();
        let mut duration: f32 = 0.0;

        // Build node-to-joint mapping for channel resolution
        let node_to_joint: std::collections::HashMap<usize, usize> =
            if let Some(skin) = gltf.skins().next() {
                skin.joints()
                    .enumerate()
                    .map(|(ji, node)| (node.index(), ji))
                    .collect()
            } else {
                std::collections::HashMap::new()
            };

        // Group channels by target node: (trans_ts, translations, rot_ts, rotations, scale_ts, scales)
        let mut node_channels: std::collections::HashMap<
            usize,
            (
                Vec<f32>,
                Vec<[f32; 3]>,
                Vec<f32>,
                Vec<[f32; 4]>,
                Vec<f32>,
                Vec<[f32; 3]>,
            ),
        > = std::collections::HashMap::new();

        #[cfg(debug_assertions)]
        let mut skipped_channels = 0usize;
        #[cfg(debug_assertions)]
        let mut mapped_channels = 0usize;
        #[cfg(debug_assertions)]
        {
            eprintln!(
                "[anim] Animation '{}' has {} channels, node_to_joint map has {} entries",
                anim.name().unwrap_or("?"),
                anim.channels().count(),
                node_to_joint.len()
            );
            for (ci, ch) in anim.channels().enumerate() {
                if ci < 5 {
                    let tn = ch.target().node();
                    eprintln!(
                        "[anim]   channel {} targets node {} '{}'  mapped={}",
                        ci,
                        tn.index(),
                        tn.name().unwrap_or("?"),
                        node_to_joint.contains_key(&tn.index())
                    );
                }
            }
        }
        for channel in anim.channels() {
            let buffers = |b: gltf::Buffer| buffer_data.get(b.index()).map(|d| d.as_ref());
            if let Some(track) = morph::read_weight_channel(&channel, buffers, &morph_slots) {
                duration = duration.max(track.times.last().copied().unwrap_or(0.0));
                morph_tracks.push(track);
                continue;
            }
            let target_node = channel.target().node().index();
            let joint_index = match node_to_joint.get(&target_node) {
                Some(&ji) => {
                    #[cfg(debug_assertions)]
                    {
                        mapped_channels += 1;
                    }
                    ji
                }
                None => {
                    #[cfg(debug_assertions)]
                    {
                        skipped_channels += 1;
                    }
                    continue;
                }
            };

            let sampler = channel.sampler();
            let input_accessor = sampler.input();
            let output_accessor = sampler.output();

            let timestamps = read_accessor_f32(&gltf, &buffer_data, &input_accessor);
            let values = read_accessor_f32(&gltf, &buffer_data, &output_accessor);

            if let Some(&last) = timestamps.last() {
                if last > duration {
                    duration = last;
                }
            }

            let entry = node_channels.entry(joint_index).or_insert_with(|| {
                (
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                )
            });

            match channel.target().property() {
                gltf::animation::Property::Translation => {
                    entry.0 = timestamps;
                    entry.1 = values.chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
                }
                gltf::animation::Property::Rotation => {
                    entry.2 = timestamps;
                    entry.3 = values.chunks(4).map(|c| [c[0], c[1], c[2], c[3]]).collect();
                }
                gltf::animation::Property::Scale => {
                    entry.4 = timestamps;
                    entry.5 = values.chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
                }
                _ => {}
            }
        }

        for (joint_index, (trans_ts, translations, rot_ts, rotations, scale_ts, scales)) in
            node_channels
        {
            // Use the longest timestamp array as the primary (for backward compat)
            let timestamps = if rot_ts.len() >= trans_ts.len() && rot_ts.len() >= scale_ts.len() {
                rot_ts.clone()
            } else if trans_ts.len() >= scale_ts.len() {
                trans_ts.clone()
            } else {
                scale_ts.clone()
            };
            channels.push(AnimationChannel {
                joint_index,
                timestamps,
                translations,
                rotation_timestamps: rot_ts,
                rotations,
                scale_timestamps: scale_ts,
                scales,
            });
        }

        let name = anim.name().unwrap_or("").to_string();
        #[cfg(debug_assertions)]
        {
            let total_kf: usize = channels.iter().map(|c| c.timestamps.len()).sum();
            let avg_kf = if !channels.is_empty() {
                total_kf / channels.len()
            } else {
                0
            };
            eprintln!("[anim] Animation '{}': {} channels mapped, {} skipped, duration={:.2}s, avg {}/ch keyframes",
                name, mapped_channels, skipped_channels, duration, avg_kf);
        }
        animations.push(AnimationData {
            channels,
            duration,
            name,
            morph_tracks,
        });
    }

    let joint_count = skeleton.as_ref().map(|s| s.joints.len()).unwrap_or(0);
    // Build reference rest rotations from the first animation at t=0
    let ref_rest_rotations = if animations.len() > 1 {
        if let Some(ref skel) = skeleton {
            let joint_count_s = skel.joints.len();
            let mut rest_rots = vec![[0.0f32, 0.0, 0.0, 1.0]; joint_count_s];
            // Sample first animation at t=0 to get reference rest rotations
            let anim0 = &animations[0];
            for ch in &anim0.channels {
                if ch.joint_index < joint_count_s && !ch.rotations.is_empty() {
                    rest_rots[ch.joint_index] = if ch.rotations.len() > 0 {
                        ch.rotations[0]
                    } else {
                        [0.0, 0.0, 0.0, 1.0]
                    };
                }
            }
            #[cfg(debug_assertions)]
            eprintln!(
                "[retarget] Built reference rest rotations from anim 0 for {} joints",
                joint_count_s
            );
            Some(rest_rots)
        } else {
            None
        }
    } else {
        None
    };

    Some(ModelAnimation {
        skeleton: skeleton.map(Arc::new),
        animations: Arc::new(animations),
        joint_matrices: vec![mat4_identity(); joint_count],
        ref_rest_rotations: ref_rest_rotations.map(Arc::new),
        mixer: AnimMixer::default(),
        joint_world: vec![mat4_identity(); joint_count],
        mask_weights: vec![0.0; joint_count],
        mask_cached_root: -1,
    })
}

pub(super) fn load_gltf_with_textures(
    data: &[u8],
    renderer: &mut crate::renderer::Renderer,
    base_dir: Option<&std::path::Path>,
    source_label: Option<&str>,
) -> Option<ModelData> {
    // a load that fails after taking shared textures lets them go again
    renderer.shared_import_begin();
    let model = import_gltf_with_textures(data, renderer, base_dir, source_label);
    renderer.shared_import_end(model.is_some());
    model
}

fn import_gltf_with_textures(
    data: &[u8],
    renderer: &mut crate::renderer::Renderer,
    base_dir: Option<&std::path::Path>,
    source_label: Option<&str>,
) -> Option<ModelData> {
    let (mut gltf, glb_bin) = parse::parse_borrowed(data)?;
    emit_unsupported_material_extension_diagnostics(&gltf, source_label.unwrap_or("<memory glTF>"));

    // Get buffer data
    let buffer_data = take_buffers(&mut gltf, glb_bin, base_dir, false)?;
    let source_geometry_sha256 = complete_geometry_source_hash(data, &gltf, &buffer_data);

    // Pre-walk materials to identify which image indices are normal
    // maps. They need LEADR-style vector-space mip generation and per-
    // mip variance baked into alpha; see register_texture_kind.
    let mut normal_image_set: std::collections::HashSet<usize> = Default::default();
    for mat in gltf.materials() {
        if let Some(nt) = mat.normal_texture() {
            normal_image_set.insert(nt.texture().source().index());
        }
    }
    retain_layered_normal_image_indices(&gltf, &mut normal_image_set);
    let srgb_image_set = srgb_material_image_indices(&gltf);
    let mask_coverage_references = target_mask_texture_coverage_references(&gltf);
    let mask_only_images =
        mask_only_texture_images(&gltf, mask_coverage_references.keys().copied());
    let mut mask_texture_indices: std::collections::HashMap<MaskTextureVariantKey, u32> =
        Default::default();

    // Extract and register textures
    let mut texture_indices: Vec<u32> = Vec::new(); // maps glTF image index -> renderer texture index
                                                    // textures shared by content with other models (renderer/shared_textures.rs), held once by this one
    let mut shares = crate::renderer::shared_textures::ModelShares::default();
    for (image_idx, image) in gltf.images().enumerate() {
        let is_normal = normal_image_set.contains(&image_idx);
        let is_srgb = !is_normal && srgb_image_set.contains(&image_idx);
        let mask = mask_coverage_references.contains_key(&image_idx);
        let shared_key = crate::renderer::shared_textures::image_key(
            image.extras().as_ref().map(|raw| raw.get()),
            is_normal,
            is_srgb,
            mask,
        );
        if let Some(slot) = renderer.shared_texture_hold(&mut shares, shared_key) {
            texture_indices.push(slot);
            continue;
        }
        match image.source() {
            gltf::image::Source::View { view, .. } => {
                let buf_idx = view.buffer().index();
                if buf_idx < buffer_data.len() {
                    let offset = view.offset();
                    let length = view.length();
                    if offset + length <= buffer_data[buf_idx].len() {
                        let img_data = &buffer_data[buf_idx][offset..offset + length];
                        // KTX2 blocks upload as they are; PNG/JPEG decode.
                        if let Some(index) = register_compressed_image(
                            renderer,
                            img_data,
                            is_normal,
                            is_srgb,
                            mask_coverage_references.contains_key(&image_idx),
                            crate::renderer::texture_streaming::glb_view_file_range(
                                data, offset, length,
                            ),
                        ) {
                            renderer.shared_texture_register(&mut shares, shared_key, index);
                            texture_indices.push(index);
                        } else if let Some((rgba, w, h)) =
                            decode_texture_bytes(img_data, "embedded-image")
                        {
                            texture_indices.push(register_gltf_image_with_mask_variants(
                                renderer,
                                image_idx,
                                w,
                                h,
                                &rgba,
                                is_normal,
                                is_srgb,
                                mask_coverage_references.get(&image_idx).map(Vec::as_slice),
                                mask_only_images.contains(&image_idx),
                                &mut mask_texture_indices,
                            ));
                        } else {
                            texture_indices.push(0); // fallback to white
                        }
                    } else {
                        texture_indices.push(0);
                    }
                } else {
                    texture_indices.push(0);
                }
            }
            gltf::image::Source::Uri { uri, .. } => {
                // External image file (loose glTF). Resolve relative to
                // the .gltf file's directory.
                let (bytes, effective_uri): (Option<Vec<u8>>, String) =
                    if let Some(encoded) = uri.strip_prefix("data:") {
                        let decoded = encoded.find(";base64,").map(|pos| {
                            let b64 = &encoded[pos + 8..];
                            let mut out = Vec::new();
                            let _ = base64_decode(b64, &mut out);
                            out
                        });
                        (decoded, uri.to_string())
                    } else if let Some(dir) = base_dir {
                        let primary = dir.join(uri);
                        if let Ok(b) = std::fs::read(&primary) {
                            (Some(b), uri.to_string())
                        } else {
                            // Asset packs sometimes ship DDS-only while the
                            // glTF still references a .png URI (Lumberyard
                            // Bistro does this). Retry with a .dds
                            // sibling before giving up.
                            let swapped = swap_extension(uri, "dds");
                            let alt = dir.join(&swapped);
                            match std::fs::read(&alt) {
                                Ok(b) => (Some(b), swapped),
                                Err(_) => (None, uri.to_string()),
                            }
                        }
                    } else {
                        (None, uri.to_string())
                    };
                let direct = bytes.as_deref().and_then(|b| {
                    let masked = mask_coverage_references.contains_key(&image_idx);
                    register_compressed_image(renderer, b, is_normal, is_srgb, masked, None)
                });
                let decoded = match direct {
                    Some(_) => None,
                    None => bytes.and_then(|b| decode_texture_bytes(&b, &effective_uri)),
                };
                match decoded {
                    Some((rgba, w, h)) => {
                        texture_indices.push(register_gltf_image_with_mask_variants(
                            renderer,
                            image_idx,
                            w,
                            h,
                            &rgba,
                            is_normal,
                            is_srgb,
                            mask_coverage_references.get(&image_idx).map(Vec::as_slice),
                            mask_only_images.contains(&image_idx),
                            &mut mask_texture_indices,
                        ));
                    }
                    None => texture_indices.push(direct.unwrap_or(0)),
                }
            }
        }
        // Imports complete before Bloom's first frame submission. Flush each
        // completed image so wgpu can retire its queue-owned upload staging
        // before the next decoded image is produced. The resident texture is
        // bit-identical; this only bounds transient CPU memory.
        renderer.flush_import_uploads();
    }

    // Detect armature scale for skinned meshes.
    // Blender FBX imports set armature scale to 0.01 (cm→m conversion).
    // Vertex positions inherit this scale but bone transforms don't,
    // creating a unit mismatch. We apply the inverse to vertex positions.
    let skin_vertex_scale: f32 = {
        let mut scale = 1.0f32;
        for node in gltf.nodes() {
            if node.mesh().is_some() && node.skin().is_some() {
                // Found a skinned mesh node — look for parent with scale
                for parent in gltf.nodes() {
                    for child in parent.children() {
                        if child.index() == node.index() {
                            let (_, _, s) = parent.transform().decomposed();
                            let avg_scale = (s[0] + s[1] + s[2]) / 3.0;
                            if avg_scale > 0.001 && (avg_scale - 1.0).abs() > 0.01 {
                                scale = 1.0 / avg_scale;
                            }
                        }
                    }
                }
            }
        }
        // Fallback: check IBMs for large scale (Blender FBX baked 100x)
        if (scale - 1.0).abs() < 0.01 {
            if let Some(skin) = gltf.skins().next() {
                if let Some(accessor) = skin.inverse_bind_matrices() {
                    let view = accessor.view().unwrap();
                    let buf_idx = view.buffer().index();
                    if buf_idx < buffer_data.len() {
                        let offset = view.offset() + accessor.offset();
                        let data = &buffer_data[buf_idx];
                        if offset + 12 <= data.len() {
                            // Read first 3 floats (first column of first IBM)
                            let f0 = f32::from_le_bytes([
                                data[offset],
                                data[offset + 1],
                                data[offset + 2],
                                data[offset + 3],
                            ]);
                            let f1 = f32::from_le_bytes([
                                data[offset + 4],
                                data[offset + 5],
                                data[offset + 6],
                                data[offset + 7],
                            ]);
                            let f2 = f32::from_le_bytes([
                                data[offset + 8],
                                data[offset + 9],
                                data[offset + 10],
                                data[offset + 11],
                            ]);
                            let diag = (f0 * f0 + f1 * f1 + f2 * f2).sqrt();
                            if diag > 10.0 {
                                scale = diag;
                                #[cfg(debug_assertions)]
                                eprintln!(
                                    "[skin] IBM col0 len={:.1}, applying {:.0}x vertex scale",
                                    diag, scale
                                );
                            }
                        }
                    }
                }
            }
        }
        if (scale - 1.0).abs() > 0.01 {
            #[cfg(debug_assertions)]
            eprintln!(
                "[skin] Applying {:.0}x vertex scale to compensate armature transform",
                scale
            );
        }
        scale
    };

    let mut meshes: Vec<Arc<MeshData>> = Vec::new();
    let mut mesh_transforms = Vec::new();
    let mut mesh_cast_shadows = Vec::new();
    let mut mesh_sources = Vec::new();

    // Walk the scene node tree to collect world-space transforms for
    // each mesh-referencing node. glTF supports instancing by having
    // multiple nodes reference the same mesh at different transforms
    // — Bistro uses this heavily (5910 nodes, 551 meshes: chairs,
    // bollards, chains, foliage repeated everywhere). We emit one
    // placement entry per (mesh, transform) pair so every instance actually
    // shows up in the scene. Static entries share one immutable primitive
    // payload; only their compact transforms scale with node count. Animated
    // / skinned meshes retain their owned compatibility path.
    let mesh_count = gltf.meshes().count();
    let mut mesh_instances: Vec<Vec<MeshInstance>> = vec![Vec::new(); mesh_count];
    let identity = [
        [1.0f32, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    if let Some(scene) = gltf.default_scene().or_else(|| gltf.scenes().next()) {
        for node in scene.nodes() {
            walk_scene_collect_instances(&node, &identity, &mut mesh_instances);
        }
    }

    let morph_slots = morph::morph_slots(&gltf);
    for mesh in gltf.meshes() {
        let instances = mesh_instances[mesh.index()].clone();
        // Meshes reachable from no scene node would have no instances;
        // fall back to a single identity transform so orphan meshes
        // still render (matches prior behaviour for simple models).
        let placements: Vec<MeshInstance> = if instances.is_empty() {
            vec![MeshInstance {
                transform: identity,
                cast_shadow: true,
            }]
        } else {
            instances
        };

        let mut primitive_cache: Vec<Option<Arc<MeshData>>> =
            (0..mesh.primitives().count()).map(|_| None).collect();
        for (placement_index, placement) in placements.iter().enumerate() {
            let instance_transform = placement.transform;
            for (primitive_index, primitive) in mesh.primitives().enumerate() {
                if let Some(source) = primitive_cache[primitive_index].as_ref() {
                    let (instance, transform) =
                        shared_or_owned_instance(source, instance_transform);
                    meshes.push(instance);
                    mesh_transforms.push(transform);
                    mesh_cast_shadows.push(placement.cast_shadow);
                    mesh_sources.push(Some(ModelPrimitiveSource {
                        mesh_index: mesh.index() as u32,
                        primitive_index: primitive_index as u32,
                        placement_index: placement_index as u32,
                    }));
                    continue;
                }
                let reader =
                    primitive.reader(|buf| buffer_data.get(buf.index()).map(|d| d.as_ref()));
                let positions: Vec<[f32; 3]> = match reader.read_positions() {
                    Some(iter) => iter.collect(),
                    None => continue,
                };
                let normals: Vec<[f32; 3]> = reader
                    .read_normals()
                    .map(|iter| iter.collect())
                    .unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; positions.len()]);
                let tex_coords: Vec<[f32; 2]> = reader
                    .read_tex_coords(0)
                    .map(|iter| iter.into_f32().collect())
                    .unwrap_or_else(|| vec![[0.0, 0.0]; positions.len()]);
                // Tangents (vec4: xyz = tangent, w = bitangent sign ±1).
                // If absent, we leave them as zero so the shader knows to
                // skip normal-map perturbation for this mesh.
                let tangents: Vec<[f32; 4]> = reader
                    .read_tangents()
                    .map(|iter| iter.map(sanitize_imported_tangent).collect())
                    .unwrap_or_else(|| vec![[0.0; 4]; positions.len()]);
                let joint_vals: Option<Vec<[u16; 4]>> =
                    reader.read_joints(0).map(|iter| iter.into_u16().collect());
                let weight_vals: Option<Vec<[f32; 4]>> =
                    reader.read_weights(0).map(|iter| iter.into_f32().collect());
                // Get vertex colors if available
                let vert_colors: Option<Vec<[f32; 4]>> = reader
                    .read_colors(0)
                    .map(|iter| iter.into_rgba_f32().collect());

                let mat = primitive.material();
                let pbr = mat.pbr_metallic_roughness();
                let emissive_factor = mat.emissive_factor();
                let transmission =
                    match transmission_from_material(&mat, Some(texture_indices.as_slice())) {
                        Ok(value) => value,
                        Err(error) => {
                            log::error!("{error}");
                            return None;
                        }
                    };
                let layered_pbr = match layered_pbr_from_material(
                    &gltf,
                    &mat,
                    Some(texture_indices.as_slice()),
                ) {
                    Ok(value) => value,
                    Err(error) => {
                        log::error!("{error}");
                        return None;
                    }
                };
                let secondary_tex_coords = retain_material_tex_coords_1(
                    transmission,
                    layered_pbr,
                    positions.len(),
                    || {
                        reader
                            .read_tex_coords(1)
                            .map(|iter| iter.into_f32().collect())
                    },
                );

                let tex_idx_of =
                    |img_idx: usize| -> Option<u32> { texture_indices.get(img_idx).copied() };
                let (base_color_tex_idx, alpha_coverage_mips) =
                    base_color_texture_selection(&mat, &texture_indices, &mask_texture_indices);

                let normal_tex_idx = mat
                    .normal_texture()
                    .and_then(|info| tex_idx_of(info.texture().source().index()));
                let emissive_tex_idx = mat
                    .emissive_texture()
                    .and_then(|info| tex_idx_of(info.texture().source().index()));
                let occlusion_tex_idx = mat
                    .occlusion_texture()
                    .and_then(|info| tex_idx_of(info.texture().source().index()));

                // Metallic-roughness first; fall back to
                // KHR_materials_pbrSpecularGlossiness when only that's
                // authored (Lumberyard Bistro + many FBX exports).
                // Conversion matches the load_gltf_staged path — see
                // specgloss_to_metalrough for the algorithm.
                let (
                    mut base_color,
                    mut metallic_factor,
                    mut roughness_factor,
                    tex_idx,
                    mr_tex_idx,
                    specular_glossiness_factor,
                ) = if pbr.base_color_texture().is_none() {
                    if let Some(sg) = mat.pbr_specular_glossiness() {
                        let diffuse = sg.diffuse_factor();
                        let spec = sg.specular_factor();
                        let glossiness = sg.glossiness_factor();
                        if let Some((spec_gloss_tex_idx, factors)) =
                            specular_glossiness_texture_selection(&sg, &texture_indices)
                        {
                            // Preserve the authored RGB specular + A glossiness
                            // map. The shader converts diffuse/spec-gloss to
                            // metallic-roughness per pixel; doing that here with
                            // scalar factors discarded most of Bistro's surface
                            // variation.
                            (
                                diffuse,
                                0.0,
                                1.0,
                                base_color_tex_idx,
                                Some(spec_gloss_tex_idx),
                                Some(factors),
                            )
                        } else {
                            let (base_color, metallic) = specgloss_to_metalrough(diffuse, spec);
                            let roughness = 1.0 - glossiness;
                            (
                                base_color,
                                metallic,
                                roughness,
                                base_color_tex_idx,
                                None,
                                None,
                            )
                        }
                    } else {
                        (
                            pbr.base_color_factor(),
                            pbr.metallic_factor(),
                            pbr.roughness_factor(),
                            None,
                            None,
                            None,
                        )
                    }
                } else {
                    let mr = pbr
                        .metallic_roughness_texture()
                        .and_then(|info| tex_idx_of(info.texture().source().index()));
                    (
                        pbr.base_color_factor(),
                        pbr.metallic_factor(),
                        pbr.roughness_factor(),
                        base_color_tex_idx,
                        mr,
                        None,
                    )
                };

                if !crate::models::physical_transmission_requested() {
                    if let Some(t) = mat.transmission() {
                        apply_transmission_hack(
                            t.transmission_factor(),
                            &mut base_color,
                            &mut metallic_factor,
                            &mut roughness_factor,
                        );
                    }
                }

                let mut vertices = Vec::with_capacity(positions.len());
                for i in 0..positions.len() {
                    let p = positions[i];
                    let color = vert_colors
                        .as_ref()
                        .map(|colors| multiply_rgba(colors[i], base_color))
                        .unwrap_or(base_color);

                    let jv = if let Some(ref j) = joint_vals {
                        [
                            j[i][0] as f32,
                            j[i][1] as f32,
                            j[i][2] as f32,
                            j[i][3] as f32,
                        ]
                    } else {
                        [0.0; 4]
                    };
                    let wv = if let Some(ref w) = weight_vals {
                        w[i]
                    } else {
                        [0.0; 4]
                    };
                    // Apply inverse armature scale to skinned vertex positions
                    let is_skinned = wv[0] + wv[1] + wv[2] + wv[3] > 0.01;
                    let base_pos = if is_skinned && (skin_vertex_scale - 1.0).abs() > 0.01 {
                        [
                            p[0] * skin_vertex_scale,
                            p[1] * skin_vertex_scale,
                            p[2] * skin_vertex_scale,
                        ]
                    } else {
                        p
                    };
                    vertices.push(Vertex3D {
                        position: base_pos,
                        normal: normals[i],
                        color,
                        uv: tex_coords[i],
                        joints: jv,
                        weights: wv,
                        tangent: tangents[i],
                    });
                }
                let indices: Vec<u32> = match reader.read_indices() {
                    Some(iter) => iter.into_u32().collect(),
                    None => (0..positions.len() as u32).collect(),
                };
                let morph = morph_slots.read(&reader, &vertices, skin_vertex_scale, mesh.index());
                let source = Arc::new(MeshData {
                    material_name: mat.name().map(std::sync::Arc::from),
                    vertices: vertices.into(),
                    secondary_tex_coords,
                    indices,
                    texture_idx: tex_idx,
                    normal_texture_idx: normal_tex_idx,
                    metallic_roughness_texture_idx: mr_tex_idx,
                    specular_glossiness_factor,
                    emissive_texture_idx: emissive_tex_idx,
                    occlusion_texture_idx: occlusion_tex_idx,
                    metallic_factor,
                    roughness_factor,
                    emissive_factor,
                    alpha_mode: alpha_mode_from_material(&mat),
                    alpha_cutoff: alpha_cutoff_from_material(&mat),
                    alpha_coverage_mips,
                    double_sided: mat.double_sided(),
                    transmission,
                    layered_pbr,
                    morph,
                });
                primitive_cache[primitive_index] = Some(Arc::clone(&source));
                let (instance, transform) = shared_or_owned_instance(&source, instance_transform);
                meshes.push(instance);
                mesh_transforms.push(transform);
                mesh_cast_shadows.push(placement.cast_shadow);
                mesh_sources.push(Some(ModelPrimitiveSource {
                    mesh_index: mesh.index() as u32,
                    primitive_index: primitive_index as u32,
                    placement_index: placement_index as u32,
                }));
            }
        } // end instance loop
    }

    if meshes.is_empty() {
        return None;
    }
    let (bbox_min, bbox_max) = model_bounds(&meshes, &mesh_transforms);
    Some(ModelData {
        meshes,
        mesh_transforms,
        mesh_cast_shadows,
        mesh_sources,
        source_geometry_sha256,
        bbox_min,
        bbox_max,
    })
}

/// Like load_gltf_with_textures but decodes textures to RGBA without GPU registration.
/// Returns a StagedModel with decoded textures that can later be committed on the main thread.
/// Decode an image file's bytes (PNG, JPEG, DDS, ...) to RGBA8, capped to
/// the model texture size, as the model loaders do. For the world streamer's
/// workers.
pub(crate) fn decode_image_rgba(bytes: &[u8], name: &str) -> Option<(Vec<u8>, u32, u32)> {
    decode_texture_bytes(bytes, name)
}

pub fn load_gltf_staged(data: &[u8]) -> Option<crate::staging::StagedModel> {
    load_gltf_staged_impl(data, None, "<staged glTF>", None)
}

/// As [`load_gltf_staged_from_source_path`], but the images that live in a
/// file (inside this GLB, or beside it by URI) are not read: each staged
/// texture names its byte range (`StagedTexture::source`). For the world
/// streamer, which shares textures between tiles and reads only the levels
/// it will show.
pub fn load_gltf_staged_referenced(
    data: &[u8],
    source_path: &std::path::Path,
) -> Option<crate::staging::StagedModel> {
    let base_dir = source_path
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."));
    load_gltf_staged_impl(
        data,
        Some(base_dir),
        &source_path.display().to_string(),
        Some(source_path),
    )
}

/// Path-aware staged import for the offline cooker. External buffers/images
/// resolve relative to the source document, including Bistro's DDS siblings.
pub fn load_gltf_staged_from_source_path(
    data: &[u8],
    source_path: &std::path::Path,
) -> Option<crate::staging::StagedModel> {
    let base_dir = source_path
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."));
    load_gltf_staged_impl(
        data,
        Some(base_dir),
        &source_path.display().to_string(),
        None,
    )
}

fn load_gltf_staged_impl(
    data: &[u8],
    base_dir: Option<&std::path::Path>,
    source_label: &str,
    reference_images_of: Option<&std::path::Path>,
) -> Option<crate::staging::StagedModel> {
    use crate::staging::{StagedModel, StagedTexture};

    let (mut gltf, glb_bin) = parse::parse_borrowed(data)?;
    emit_unsupported_material_extension_diagnostics(&gltf, source_label);

    let buffer_data = take_buffers(&mut gltf, glb_bin, base_dir, true)?;
    let source_geometry_sha256 = complete_geometry_source_hash(data, &gltf, &buffer_data);

    // Pre-walk materials for the image indices used as normal maps — they
    // must be registered via register_texture_kind's linear/LEADR path at
    // commit time (same pre-walk as load_gltf_with_textures).
    let mut normal_image_set: std::collections::HashSet<usize> = Default::default();
    for mat in gltf.materials() {
        if let Some(nt) = mat.normal_texture() {
            normal_image_set.insert(nt.texture().source().index());
        }
    }
    retain_layered_normal_image_indices(&gltf, &mut normal_image_set);
    let srgb_image_set = srgb_material_image_indices(&gltf);
    let mask_coverage_references = target_mask_texture_coverage_references(&gltf);
    let mask_only_images =
        mask_only_texture_images(&gltf, mask_coverage_references.keys().copied());
    let mut mask_texture_indices: std::collections::HashMap<MaskTextureVariantKey, u32> =
        Default::default();

    // Decode textures to RGBA without GPU registration.
    // staged_textures[i] corresponds to glTF image index i.
    // texture_indices maps glTF image index -> 1-based index into staged_textures (0 = no texture).
    let mut staged_textures: Vec<StagedTexture> = Vec::new();
    let mut texture_indices: Vec<u32> = Vec::new();
    for (image_idx, image) in gltf.images().enumerate() {
        let masked = mask_coverage_references.contains_key(&image_idx);
        // Reference mode: leave the image where it is and say where that is.
        let referenced = reference_images_of.and_then(|file| {
            let content_hash = crate::renderer::shared_textures::content_hash(
                image.extras().as_ref().map(|raw| raw.get()),
            );
            match image.source() {
                gltf::image::Source::View { view, .. } => {
                    crate::renderer::texture_streaming::glb_view_file_range(
                        data,
                        view.offset(),
                        view.length(),
                    )
                    .map(|(offset, length)| {
                        crate::staging::StagedImageSource {
                            path: file.to_path_buf(),
                            offset,
                            length,
                            content_hash,
                        }
                    })
                }
                gltf::image::Source::Uri { uri, .. } => {
                    if uri.starts_with("data:") {
                        return None;
                    }
                    let path = base_dir?.join(uri);
                    let length = std::fs::metadata(&path).ok()?.len();
                    Some(crate::staging::StagedImageSource {
                        path,
                        offset: 0,
                        length,
                        content_hash,
                    })
                }
            }
        });
        if let Some(source) = referenced {
            let first = staged_textures.len();
            let index = stage_image_variants(
                image_idx,
                (Vec::new(), None),
                0,
                0,
                normal_image_set.contains(&image_idx),
                srgb_image_set.contains(&image_idx),
                mask_only_images.contains(&image_idx),
                mask_coverage_references.get(&image_idx).map(Vec::as_slice),
                &mut staged_textures,
                &mut mask_texture_indices,
            );
            for staged in &mut staged_textures[first..] {
                staged.source = Some(source.clone());
            }
            texture_indices.push(index);
            continue;
        }
        let decoded = match image.source() {
            gltf::image::Source::View { view, .. } => {
                let buf_idx = view.buffer().index();
                if let Some(buffer) = buffer_data.get(buf_idx) {
                    let offset = view.offset();
                    let length = view.length();
                    if offset + length <= buffer.len() {
                        stage_texture_bytes(
                            &buffer[offset..offset + length],
                            "embedded-image",
                            masked,
                        )
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            gltf::image::Source::Uri { uri, .. } => {
                let (bytes, effective_uri) = if let Some(encoded) = uri.strip_prefix("data:") {
                    let decoded = encoded.find(";base64,").map(|position| {
                        let mut output = Vec::new();
                        let _ = base64_decode(&encoded[position + 8..], &mut output);
                        output
                    });
                    (decoded, uri.to_string())
                } else if let Some(dir) = base_dir {
                    match std::fs::read(dir.join(uri)) {
                        Ok(bytes) => (Some(bytes), uri.to_string()),
                        Err(_) => {
                            let swapped = swap_extension(uri, "dds");
                            (std::fs::read(dir.join(&swapped)).ok(), swapped)
                        }
                    }
                } else {
                    (None, uri.to_string())
                };
                bytes.and_then(|bytes| stage_texture_bytes(&bytes, &effective_uri, masked))
            }
        };
        texture_indices.push(decoded.map_or(0, |(rgba, width, height, compressed)| {
            stage_image_variants(
                image_idx,
                (rgba, compressed),
                width,
                height,
                normal_image_set.contains(&image_idx),
                srgb_image_set.contains(&image_idx),
                mask_only_images.contains(&image_idx),
                mask_coverage_references.get(&image_idx).map(Vec::as_slice),
                &mut staged_textures,
                &mut mask_texture_indices,
            )
        }));
    }

    // Detect armature scale (same logic as load_gltf_with_textures)
    let skin_vertex_scale: f32 = {
        let mut scale = 1.0f32;
        for node in gltf.nodes() {
            if node.mesh().is_some() && node.skin().is_some() {
                for parent in gltf.nodes() {
                    for child in parent.children() {
                        if child.index() == node.index() {
                            let (_, _, s) = parent.transform().decomposed();
                            let avg_scale = (s[0] + s[1] + s[2]) / 3.0;
                            if avg_scale > 0.001 && (avg_scale - 1.0).abs() > 0.01 {
                                scale = 1.0 / avg_scale;
                            }
                        }
                    }
                }
            }
        }
        if (scale - 1.0).abs() < 0.01 {
            if let Some(skin) = gltf.skins().next() {
                if let Some(accessor) = skin.inverse_bind_matrices() {
                    let view = accessor.view().unwrap();
                    let buf_idx = view.buffer().index();
                    if buf_idx < buffer_data.len() {
                        let offset = view.offset() + accessor.offset();
                        let data = &buffer_data[buf_idx];
                        if offset + 12 <= data.len() {
                            let f0 = f32::from_le_bytes([
                                data[offset],
                                data[offset + 1],
                                data[offset + 2],
                                data[offset + 3],
                            ]);
                            let f1 = f32::from_le_bytes([
                                data[offset + 4],
                                data[offset + 5],
                                data[offset + 6],
                                data[offset + 7],
                            ]);
                            let f2 = f32::from_le_bytes([
                                data[offset + 8],
                                data[offset + 9],
                                data[offset + 10],
                                data[offset + 11],
                            ]);
                            let diag = (f0 * f0 + f1 * f1 + f2 * f2).sqrt();
                            if diag > 10.0 {
                                scale = diag;
                            }
                        }
                    }
                }
            }
        }
        scale
    };

    let mut source_meshes: Vec<Vec<(u32, MeshData)>> =
        (0..gltf.meshes().count()).map(|_| Vec::new()).collect();

    let morph_slots = morph::morph_slots(&gltf);
    for mesh in gltf.meshes() {
        for primitive in mesh.primitives() {
            let reader = primitive.reader(|buf| buffer_data.get(buf.index()).map(|d| d.as_ref()));
            let positions: Vec<[f32; 3]> = match reader.read_positions() {
                Some(iter) => iter.collect(),
                None => continue,
            };
            let normals: Vec<[f32; 3]> = reader
                .read_normals()
                .map(|iter| iter.collect())
                .unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; positions.len()]);
            let tex_coords: Vec<[f32; 2]> = reader
                .read_tex_coords(0)
                .map(|iter| iter.into_f32().collect())
                .unwrap_or_else(|| vec![[0.0, 0.0]; positions.len()]);
            let tangents: Vec<[f32; 4]> = reader
                .read_tangents()
                .map(|iter| iter.map(sanitize_imported_tangent).collect())
                .unwrap_or_else(|| vec![[0.0; 4]; positions.len()]);
            let joint_vals: Option<Vec<[u16; 4]>> =
                reader.read_joints(0).map(|iter| iter.into_u16().collect());
            let weight_vals: Option<Vec<[f32; 4]>> =
                reader.read_weights(0).map(|iter| iter.into_f32().collect());
            let vert_colors: Option<Vec<[f32; 4]>> = reader
                .read_colors(0)
                .map(|iter| iter.into_rgba_f32().collect());

            let mat = primitive.material();
            let pbr = mat.pbr_metallic_roughness();
            let emissive_factor = mat.emissive_factor();
            let transmission =
                match transmission_from_material(&mat, Some(texture_indices.as_slice())) {
                    Ok(value) => value,
                    Err(error) => {
                        log::error!("{error}");
                        return None;
                    }
                };
            let layered_pbr =
                match layered_pbr_from_material(&gltf, &mat, Some(texture_indices.as_slice())) {
                    Ok(value) => value,
                    Err(error) => {
                        log::error!("{error}");
                        return None;
                    }
                };
            let secondary_tex_coords =
                retain_material_tex_coords_1(transmission, layered_pbr, positions.len(), || {
                    reader
                        .read_tex_coords(1)
                        .map(|iter| iter.into_f32().collect())
                });

            let tex_idx_of =
                |img_idx: usize| -> Option<u32> { texture_indices.get(img_idx).copied() };
            let (base_color_tex_idx, alpha_coverage_mips) =
                base_color_texture_selection(&mat, &texture_indices, &mask_texture_indices);

            let normal_tex_idx = mat
                .normal_texture()
                .and_then(|info| tex_idx_of(info.texture().source().index()));
            let emissive_tex_idx = mat
                .emissive_texture()
                .and_then(|info| tex_idx_of(info.texture().source().index()));
            let occlusion_tex_idx = mat
                .occlusion_texture()
                .and_then(|info| tex_idx_of(info.texture().source().index()));

            // Prefer the glTF 2.0 metallic-roughness model. Fall back
            // to KHR_materials_pbrSpecularGlossiness when the material
            // only ships the legacy spec-gloss extension (Lumberyard
            // Bistro and many FBX-exported scenes do). Conversion
            // follows the reference Khronos algorithm: pick metallic
            // that best explains the diffuse/specular split under the
            // assumption of a 0.04 dielectric baseline, then blend
            // base_color between diffuse and specular weighted by
            // metallic² (metals tint their reflection, dielectrics
            // show their diffuse).
            let (
                mut base_color,
                mut metallic_factor,
                mut roughness_factor,
                tex_idx,
                mr_tex_idx,
                specular_glossiness_factor,
            ) = if pbr.base_color_texture().is_none() {
                if let Some(sg) = mat.pbr_specular_glossiness() {
                    let diffuse = sg.diffuse_factor();
                    let spec = sg.specular_factor();
                    let glossiness = sg.glossiness_factor();
                    if let Some((spec_gloss_tex_idx, factors)) =
                        specular_glossiness_texture_selection(&sg, &texture_indices)
                    {
                        (
                            diffuse,
                            0.0,
                            1.0,
                            base_color_tex_idx,
                            Some(spec_gloss_tex_idx),
                            Some(factors),
                        )
                    } else {
                        let (base_color, metallic) = specgloss_to_metalrough(diffuse, spec);
                        let roughness = 1.0 - glossiness;
                        (
                            base_color,
                            metallic,
                            roughness,
                            base_color_tex_idx,
                            None,
                            None,
                        )
                    }
                } else {
                    (
                        pbr.base_color_factor(),
                        pbr.metallic_factor(),
                        pbr.roughness_factor(),
                        None,
                        None,
                        None,
                    )
                }
            } else {
                let mr = pbr
                    .metallic_roughness_texture()
                    .and_then(|info| tex_idx_of(info.texture().source().index()));
                (
                    pbr.base_color_factor(),
                    pbr.metallic_factor(),
                    pbr.roughness_factor(),
                    base_color_tex_idx,
                    mr,
                    None,
                )
            };

            if !crate::models::physical_transmission_requested() {
                if let Some(t) = mat.transmission() {
                    apply_transmission_hack(
                        t.transmission_factor(),
                        &mut base_color,
                        &mut metallic_factor,
                        &mut roughness_factor,
                    );
                }
            }

            let mut vertices = Vec::with_capacity(positions.len());
            for i in 0..positions.len() {
                let p = positions[i];
                let color = vert_colors
                    .as_ref()
                    .map(|colors| multiply_rgba(colors[i], base_color))
                    .unwrap_or(base_color);
                let jv = if let Some(ref j) = joint_vals {
                    [
                        j[i][0] as f32,
                        j[i][1] as f32,
                        j[i][2] as f32,
                        j[i][3] as f32,
                    ]
                } else {
                    [0.0; 4]
                };
                let wv = if let Some(ref w) = weight_vals {
                    w[i]
                } else {
                    [0.0; 4]
                };
                let is_skinned = wv[0] + wv[1] + wv[2] + wv[3] > 0.01;
                let final_pos = if is_skinned && (skin_vertex_scale - 1.0).abs() > 0.01 {
                    [
                        p[0] * skin_vertex_scale,
                        p[1] * skin_vertex_scale,
                        p[2] * skin_vertex_scale,
                    ]
                } else {
                    p
                };
                vertices.push(Vertex3D {
                    position: final_pos,
                    normal: normals[i],
                    color,
                    uv: tex_coords[i],
                    joints: jv,
                    weights: wv,
                    tangent: tangents[i],
                });
            }
            let indices: Vec<u32> = match reader.read_indices() {
                Some(iter) => iter.into_u32().collect(),
                None => (0..positions.len() as u32).collect(),
            };
            let morph = morph_slots.read(&reader, &vertices, skin_vertex_scale, mesh.index());
            source_meshes[mesh.index()].push((
                primitive.index() as u32,
                MeshData {
                    material_name: mat.name().map(std::sync::Arc::from),
                    vertices: vertices.into(),
                    secondary_tex_coords,
                    indices,
                    texture_idx: tex_idx,
                    normal_texture_idx: normal_tex_idx,
                    metallic_roughness_texture_idx: mr_tex_idx,
                    specular_glossiness_factor,
                    emissive_texture_idx: emissive_tex_idx,
                    occlusion_texture_idx: occlusion_tex_idx,
                    metallic_factor,
                    roughness_factor,
                    emissive_factor,
                    alpha_mode: alpha_mode_from_material(&mat),
                    alpha_cutoff: alpha_cutoff_from_material(&mat),
                    alpha_coverage_mips,
                    double_sided: mat.double_sided(),
                    transmission,
                    layered_pbr,
                    morph,
                },
            ));
        }
    }

    let (meshes, mesh_transforms, mesh_cast_shadows, mesh_sources) =
        share_scene_mesh_instances(&gltf, source_meshes);
    if meshes.is_empty() {
        return None;
    }
    let (bbox_min, bbox_max) = model_bounds(&meshes, &mesh_transforms);
    Some(StagedModel {
        model: ModelData {
            meshes,
            mesh_transforms,
            mesh_cast_shadows,
            mesh_sources,
            source_geometry_sha256,
            bbox_min,
            bbox_max,
        },
        textures: staged_textures,
    })
}

#[allow(clippy::too_many_arguments)]
fn stage_image_variants(
    image_index: usize,
    (rgba, compressed): (Vec<u8>, Option<crate::compressed_texture::CompressedImage>),
    width: u32,
    height: u32,
    is_normal: bool,
    is_srgb: bool,
    mask_only: bool,
    coverage_references: Option<&[f32]>,
    staged: &mut Vec<crate::staging::StagedTexture>,
    mask_indices: &mut std::collections::HashMap<MaskTextureVariantKey, u32>,
) -> u32 {
    use crate::staging::StagedTexture;
    let mut primary = None;
    if !mask_only {
        staged.push(StagedTexture {
            data: rgba.clone(),
            width,
            height,
            is_normal,
            is_srgb: !is_normal && is_srgb,
            alpha_coverage_reference: None,
            compressed,
            source: None,
        });
        primary = Some(staged.len() as u32);
    }
    if let Some(references) = coverage_references {
        for reference in references {
            staged.push(StagedTexture {
                data: rgba.clone(),
                width,
                height,
                is_normal: false,
                is_srgb: true,
                alpha_coverage_reference: Some(*reference),
                compressed: None,
                source: None,
            });
            mask_indices.insert((image_index, reference.to_bits()), staged.len() as u32);
            primary.get_or_insert(staged.len() as u32);
        }
    }
    primary.unwrap_or(0)
}

pub(super) fn load_gltf(data: &[u8]) -> Option<ModelData> {
    let (mut gltf, glb_bin) = parse::parse_borrowed(data)?;
    emit_unsupported_material_extension_diagnostics(&gltf, "<memory glTF>");

    // Get buffer data (for .glb, embedded; for .gltf, inline base64)
    let buffer_data = take_buffers(&mut gltf, glb_bin, None, false)?;
    let source_geometry_sha256 = complete_geometry_source_hash(data, &gltf, &buffer_data);

    let mut source_meshes: Vec<Vec<(u32, MeshData)>> =
        (0..gltf.meshes().count()).map(|_| Vec::new()).collect();

    let morph_slots = morph::morph_slots(&gltf);
    for mesh in gltf.meshes() {
        for primitive in mesh.primitives() {
            let reader = primitive.reader(|buf| buffer_data.get(buf.index()).map(|d| d.as_ref()));

            let positions: Vec<[f32; 3]> = match reader.read_positions() {
                Some(iter) => iter.collect(),
                None => continue,
            };

            let normals: Vec<[f32; 3]> = reader
                .read_normals()
                .map(|iter| iter.collect())
                .unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; positions.len()]);

            let tex_coords: Vec<[f32; 2]> = reader
                .read_tex_coords(0)
                .map(|iter| iter.into_f32().collect())
                .unwrap_or_else(|| vec![[0.0, 0.0]; positions.len()]);
            let tangents: Vec<[f32; 4]> = reader
                .read_tangents()
                .map(|iter| iter.map(sanitize_imported_tangent).collect())
                .unwrap_or_else(|| vec![[0.0; 4]; positions.len()]);
            let joint_vals: Option<Vec<[u16; 4]>> =
                reader.read_joints(0).map(|iter| iter.into_u16().collect());
            let weight_vals: Option<Vec<[f32; 4]>> =
                reader.read_weights(0).map(|iter| iter.into_f32().collect());

            // Material base color. The plain CPU-only loader intentionally
            // leaves texture runtime IDs empty, but it must still preserve
            // authored bucket and physical-extension metadata.
            let mat = primitive.material();
            let base_color = mat.pbr_metallic_roughness().base_color_factor();
            let transmission = match transmission_from_material(&mat, None) {
                Ok(value) => value,
                Err(error) => {
                    log::error!("{error}");
                    return None;
                }
            };
            let layered_pbr = match layered_pbr_from_material(&gltf, &mat, None) {
                Ok(value) => value,
                Err(error) => {
                    log::error!("{error}");
                    return None;
                }
            };
            let secondary_tex_coords =
                retain_material_tex_coords_1(transmission, layered_pbr, positions.len(), || {
                    reader
                        .read_tex_coords(1)
                        .map(|iter| iter.into_f32().collect())
                });
            let color = [base_color[0], base_color[1], base_color[2], base_color[3]];

            let mut vertices = Vec::with_capacity(positions.len());
            for i in 0..positions.len() {
                let p = positions[i];
                let jv = if let Some(ref j) = joint_vals {
                    [
                        j[i][0] as f32,
                        j[i][1] as f32,
                        j[i][2] as f32,
                        j[i][3] as f32,
                    ]
                } else {
                    [0.0; 4]
                };
                let wv = if let Some(ref w) = weight_vals {
                    w[i]
                } else {
                    [0.0; 4]
                };

                vertices.push(Vertex3D {
                    position: p,
                    normal: normals[i],
                    color,
                    uv: tex_coords[i],
                    joints: jv,
                    weights: wv,
                    tangent: tangents[i],
                });
            }

            let indices: Vec<u32> = match reader.read_indices() {
                Some(iter) => iter.into_u32().collect(),
                None => (0..positions.len() as u32).collect(),
            };

            let morph = morph_slots.read(&reader, &vertices, 1.0, mesh.index());
            source_meshes[mesh.index()].push((
                primitive.index() as u32,
                MeshData {
                    material_name: mat.name().map(std::sync::Arc::from),
                    vertices: vertices.into(),
                    secondary_tex_coords,
                    indices,
                    texture_idx: None,
                    normal_texture_idx: None,
                    metallic_roughness_texture_idx: None,
                    specular_glossiness_factor: None,
                    emissive_texture_idx: None,
                    occlusion_texture_idx: None,
                    metallic_factor: 0.0,
                    roughness_factor: 1.0,
                    emissive_factor: [0.0; 3],
                    alpha_mode: alpha_mode_from_material(&mat),
                    alpha_cutoff: alpha_cutoff_from_material(&mat),
                    alpha_coverage_mips: false,
                    double_sided: mat.double_sided(),
                    transmission,
                    layered_pbr,
                    morph,
                },
            ));
        }
    }

    let (meshes, mesh_transforms, mesh_cast_shadows, mesh_sources) =
        share_scene_mesh_instances(&gltf, source_meshes);
    if meshes.is_empty() {
        return None;
    }
    let (bbox_min, bbox_max) = model_bounds(&meshes, &mesh_transforms);
    Some(ModelData {
        meshes,
        mesh_transforms,
        mesh_cast_shadows,
        mesh_sources,
        source_geometry_sha256,
        bbox_min,
        bbox_max,
    })
}

/// Convert a KHR_materials_pbrSpecularGlossiness (diffuse + specular
/// + glossiness) material to the metallic-roughness model. Uses the
/// reference Khronos two-path formula so materials authored in
/// Substance/3ds Max/FBX pipelines (Lumberyard Bistro, many ORCA
/// assets) render correctly on a metal-rough pipeline.
///
/// High-level idea: assume a 0.04 dielectric reflectance baseline,
/// solve for the metallic factor that best reconciles the authored
/// diffuse and specular colors, then blend base_color between the
/// two weighted by metallic². Metals have specular ≈ albedo, so the
/// specular color becomes their base_color; dielectrics carry their
/// diffuse color through at metallic ≈ 0.
///
fn alpha_mode_from_material(mat: &gltf::Material) -> crate::models::MaterialAlphaMode {
    match mat.alpha_mode() {
        gltf::material::AlphaMode::Opaque => crate::models::MaterialAlphaMode::Opaque,
        gltf::material::AlphaMode::Mask => crate::models::MaterialAlphaMode::Mask,
        gltf::material::AlphaMode::Blend => crate::models::MaterialAlphaMode::Blend,
    }
}

/// MASK keeps its authored cutoff (0.5 by spec default). OPAQUE and
/// BLEND do not use binary coverage and therefore carry no cutoff.
fn alpha_cutoff_from_material(mat: &gltf::Material) -> f32 {
    match mat.alpha_mode() {
        gltf::material::AlphaMode::Opaque => 0.0,
        gltf::material::AlphaMode::Mask => mat.alpha_cutoff().unwrap_or(0.5),
        gltf::material::AlphaMode::Blend => 0.0,
    }
}

fn multiply_rgba(lhs: [f32; 4], rhs: [f32; 4]) -> [f32; 4] {
    [
        lhs[0] * rhs[0],
        lhs[1] * rhs[1],
        lhs[2] * rhs[2],
        lhs[3] * rhs[3],
    ]
}

fn sanitize_imported_tangent(tangent: [f32; 4]) -> [f32; 4] {
    if tangent.iter().all(|component| component.is_finite()) {
        tangent
    } else {
        // Tangents are optional in glTF. Treat a malformed optional tangent
        // as missing so every renderer path receives the same finite sentinel
        // instead of relying on backend-specific NaN behavior.
        [0.0; 4]
    }
}

type MaskTextureVariantKey = (usize, u32);

fn register_gltf_image_with_mask_variants(
    renderer: &mut crate::renderer::Renderer,
    image_index: usize,
    width: u32,
    height: u32,
    rgba: &[u8],
    is_normal: bool,
    is_srgb: bool,
    coverage_references: Option<&[f32]>,
    mask_only: bool,
    variants: &mut std::collections::HashMap<MaskTextureVariantKey, u32>,
) -> u32 {
    let mut primary =
        if mask_only {
            None
        } else {
            Some(renderer.register_texture_kind_with_color_space(
                width, height, rgba, is_normal, is_srgb, None,
            ))
        };
    if let Some(references) = coverage_references {
        for reference in references {
            let variant = renderer.register_texture_kind_with_alpha_coverage(
                width,
                height,
                rgba,
                false,
                Some(*reference),
            );
            variants.insert((image_index, reference.to_bits()), variant);
            primary.get_or_insert(variant);
        }
    }
    primary.unwrap_or(0)
}

/// Texture-space alpha reference for a MASK material. The shader compares
/// `texture alpha * base factor alpha` against the authored cutoff, so the
/// mip generator must bake coverage at `cutoff / factor`. Values above one
/// intentionally mean that no source texel can survive.
fn mask_base_color_coverage_reference(mat: &gltf::Material<'_>) -> Option<(usize, f32)> {
    if mat.alpha_mode() != gltf::material::AlphaMode::Mask {
        return None;
    }
    let pbr = mat.pbr_metallic_roughness();
    let (image_index, factor_alpha) = if let Some(info) = pbr.base_color_texture() {
        (info.texture().source().index(), pbr.base_color_factor()[3])
    } else {
        let spec_gloss = mat.pbr_specular_glossiness()?;
        let info = spec_gloss.diffuse_texture()?;
        (
            info.texture().source().index(),
            spec_gloss.diffuse_factor()[3],
        )
    };
    let cutoff = alpha_cutoff_from_material(mat).max(0.0);
    if cutoff <= 0.0 {
        return None;
    }
    let reference = if factor_alpha > 0.0 {
        cutoff / factor_alpha
    } else {
        2.0
    };
    Some((image_index, reference))
}

#[cfg(any(not(target_os = "android"), test))]
fn mask_texture_coverage_references(
    gltf: &gltf::Gltf,
) -> std::collections::BTreeMap<usize, Vec<f32>> {
    let mut by_image: std::collections::BTreeMap<usize, std::collections::BTreeMap<u32, f32>> =
        Default::default();
    for material in gltf.materials() {
        if let Some((image_index, reference)) = mask_base_color_coverage_reference(&material) {
            by_image
                .entry(image_index)
                .or_default()
                .insert(reference.to_bits(), reference);
        }
    }
    // An image whose coverage mips were built offline for the one reference it
    // is used with (bloom-cook glb-compress --mask-astc marks it) is not a
    // coverage image to the loader: its blocks upload as they are.
    let cooked: Vec<Option<f32>> = gltf
        .images()
        .map(|image| cooked_coverage_reference(image.extras().as_ref().map(|raw| raw.get())))
        .collect();
    by_image
        .into_iter()
        .map(|(image, references)| {
            let references: Vec<f32> = references.into_values().collect();
            (image, references)
        })
        .filter(|(image, references)| {
            let baked = cooked.get(*image).copied().flatten();
            !(references.len() == 1
                && baked.is_some_and(|baked| (baked - references[0]).abs() <= 1e-4))
        })
        .collect()
}

/// `extras.bloomCoverageReference` of an image: the coverage reference its
/// compressed mips were built for offline, if any.
#[cfg(any(not(target_os = "android"), test))]
fn cooked_coverage_reference(extras: Option<&str>) -> Option<f32> {
    let text = extras?;
    let at = text.find("\"bloomCoverageReference\"")? + "\"bloomCoverageReference\"".len();
    let rest = text[at..].trim_start().strip_prefix(':')?.trim_start();
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E')))
        .unwrap_or(rest.len());
    rest[..end]
        .parse::<f32>()
        .ok()
        .filter(|value| value.is_finite() && *value > 0.0)
}

fn target_mask_texture_coverage_references(
    gltf: &gltf::Gltf,
) -> std::collections::BTreeMap<usize, Vec<f32>> {
    // Android retains the established one-mip safety path until current wgpu
    // multi-level uploads are qualified on hardware. Do not mark authored
    // level-zero alpha as coverage data when no lower mip can exist.
    #[cfg(target_os = "android")]
    {
        let _ = gltf;
        Default::default()
    }
    #[cfg(not(target_os = "android"))]
    {
        if mask_coverage_setting_enabled(std::env::var("BLOOM_MASK_COVERAGE").ok().as_deref()) {
            mask_texture_coverage_references(gltf)
        } else {
            Default::default()
        }
    }
}

#[cfg(any(not(target_os = "android"), test))]
fn mask_coverage_setting_enabled(value: Option<&str>) -> bool {
    !value
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "0" | "off" | "false" | "disabled"
            )
        })
        .unwrap_or(false)
}

/// Images referenced exclusively as the base color of one or more MASK
/// materials can let their first coverage chain stand in for the otherwise
/// unreachable ordinary chain. Shared material inputs retain both semantics.
fn mask_only_texture_images(
    gltf: &gltf::Gltf,
    coverage_images: impl IntoIterator<Item = usize>,
) -> std::collections::HashSet<usize> {
    let mut mask_only: std::collections::HashSet<usize> = coverage_images.into_iter().collect();
    for mat in gltf.materials() {
        let pbr = mat.pbr_metallic_roughness();
        if mask_base_color_coverage_reference(&mat).is_none() {
            if let Some(info) = pbr.base_color_texture() {
                mask_only.remove(&info.texture().source().index());
            } else if let Some(info) = mat
                .pbr_specular_glossiness()
                .and_then(|spec_gloss| spec_gloss.diffuse_texture())
            {
                mask_only.remove(&info.texture().source().index());
            }
        }
        if let Some(info) = pbr.metallic_roughness_texture() {
            mask_only.remove(&info.texture().source().index());
        }
        if let Some(info) = mat.normal_texture() {
            mask_only.remove(&info.texture().source().index());
        }
        if let Some(info) = mat.emissive_texture() {
            mask_only.remove(&info.texture().source().index());
        }
        if let Some(info) = mat.occlusion_texture() {
            mask_only.remove(&info.texture().source().index());
        }
        if let Some(info) = mat
            .transmission()
            .and_then(|transmission| transmission.transmission_texture())
        {
            mask_only.remove(&info.texture().source().index());
        }
        if let Some(info) = mat.volume().and_then(|volume| volume.thickness_texture()) {
            mask_only.remove(&info.texture().source().index());
        }
    }
    mask_only
}

fn base_color_texture_selection(
    mat: &gltf::Material<'_>,
    ordinary: &[u32],
    mask_variants: &std::collections::HashMap<MaskTextureVariantKey, u32>,
) -> (Option<u32>, bool) {
    let pbr = mat.pbr_metallic_roughness();
    let image_index = pbr
        .base_color_texture()
        .map(|info| info.texture().source().index())
        .or_else(|| {
            mat.pbr_specular_glossiness()
                .and_then(|spec_gloss| spec_gloss.diffuse_texture())
                .map(|info| info.texture().source().index())
        });
    let Some(image_index) = image_index else {
        return (None, false);
    };
    if let Some((_, reference)) = mask_base_color_coverage_reference(mat) {
        if let Some(index) = mask_variants.get(&(image_index, reference.to_bits())) {
            return (Some(*index), true);
        }
    }
    (ordinary.get(image_index).copied(), false)
}

fn specular_glossiness_texture_selection(
    spec_gloss: &gltf::material::PbrSpecularGlossiness<'_>,
    runtime_texture_indices: &[u32],
) -> Option<(u32, [f32; 4])> {
    let info = spec_gloss.specular_glossiness_texture()?;
    let runtime_texture_idx = runtime_texture_indices
        .get(info.texture().source().index())
        .copied()?;
    let specular = spec_gloss.specular_factor();
    Some((
        runtime_texture_idx,
        [
            specular[0],
            specular[1],
            specular[2],
            spec_gloss.glossiness_factor(),
        ],
    ))
}

#[cfg(test)]
#[path = "models_gltf_tests.rs"]
mod alpha_mode_tests;

/// Reference: Khronos glTF sample specGloss→metallicRoughness
/// converter (https://github.com/KhronosGroup/glTF/pull/1355).
fn specgloss_to_metalrough(diffuse: [f32; 4], specular: [f32; 3]) -> ([f32; 4], f32) {
    let dielectric_specular = 0.04_f32;
    let epsilon = 1e-6_f32;

    let one_minus_dielectric = 1.0 - dielectric_specular;
    let diffuse_max = diffuse[0].max(diffuse[1]).max(diffuse[2]);
    let specular_max = specular[0].max(specular[1]).max(specular[2]);

    // Solve a quadratic for metallic. Coefficients from the Khronos
    // reference: mapping perceived brightness split between diffuse
    // and specular back to a single metallic parameter.
    let a = dielectric_specular;
    let b = diffuse_max * one_minus_dielectric / dielectric_specular.max(epsilon) + specular_max
        - 2.0 * dielectric_specular;
    let c = dielectric_specular - specular_max;
    let discriminant = (b * b - 4.0 * a * c).max(0.0);
    let metallic = if specular_max < dielectric_specular {
        0.0
    } else {
        (((-b + discriminant.sqrt()) / (2.0 * a)).clamp(0.0, 1.0)).min(1.0)
    };

    // base_color = mix(diffuse, specular, metallic²) with the diffuse
    // branch scaled to undo the dielectric energy split.
    let diffuse_branch_scale =
        one_minus_dielectric / (1.0 - metallic * dielectric_specular).max(epsilon);
    let metal_weight = metallic * metallic;
    let lerp = |a: f32, b: f32, t: f32| a * (1.0 - t) + b * t;
    let r = lerp(diffuse[0] * diffuse_branch_scale, specular[0], metal_weight);
    let g = lerp(diffuse[1] * diffuse_branch_scale, specular[1], metal_weight);
    let bl = lerp(diffuse[2] * diffuse_branch_scale, specular[2], metal_weight);
    (
        [
            r.clamp(0.0, 1.0),
            g.clamp(0.0, 1.0),
            bl.clamp(0.0, 1.0),
            diffuse[3],
        ],
        metallic,
    )
}
