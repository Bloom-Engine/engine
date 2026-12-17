//! A model's animation from glTF: skeleton, clips and channels. Split from models_gltf.rs (the
//! 2000-line limit).

use super::*;

pub(super) fn animation_from(
    gltf: &gltf::Gltf,
    buffer_data: &[Cow<[u8]>],
) -> Option<ModelAnimation> {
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

            if !keys::readable(&channel) {
                continue; // said in models_gltf_report.rs
            }
            let timestamps = read_accessor_f32(&gltf, &buffer_data, &input_accessor);
            let values = if output_accessor.data_type() == gltf::accessor::DataType::F32 {
                read_accessor_f32(&gltf, &buffer_data, &output_accessor)
            } else {
                keys::integer_rotations(&channel, buffers)
            };
            let interpolation = sampler.interpolation();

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
                    (entry.0, entry.1) = keys::straight(timestamps, &values, interpolation, false);
                }
                gltf::animation::Property::Rotation => {
                    (entry.2, entry.3) = keys::straight(timestamps, &values, interpolation, true);
                }
                gltf::animation::Property::Scale => {
                    (entry.4, entry.5) = keys::straight(timestamps, &values, interpolation, false);
                }
                _ => {}
            }
        }

        for (joint_index, (trans_ts, translations, rot_ts, rotations, scale_ts, scales)) in
            node_channels
        {
            // The player reads the movement's keys at `timestamps`. (A bone that does not move keeps
            // the longest of its other times there.)
            let timestamps = if !translations.is_empty() {
                trans_ts.clone()
            } else if rot_ts.len() >= trans_ts.len() && rot_ts.len() >= scale_ts.len() {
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
