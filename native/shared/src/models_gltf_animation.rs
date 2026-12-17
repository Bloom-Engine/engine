//! A model's animation from glTF: skeleton, clips and channels. Split from models_gltf.rs (the
//! 2000-line limit).

use super::*;

pub(super) fn animation_from(
    gltf: &gltf::Gltf,
    buffer_data: &[Cow<[u8]>],
) -> Option<ModelAnimation> {
    // One skeleton for the file: every skin, and the moving nodes that carry meshes
    // (models_gltf_skeleton.rs).
    let layout = super::skeleton::layout(gltf, buffer_data);
    let skeleton = super::skeleton::skeleton(gltf, &layout);

    // Parse animations
    let mut animations = Vec::new();
    let morph_slots = morph::morph_slots(&gltf);
    for anim in gltf.animations() {
        let mut channels = Vec::new();
        let mut morph_tracks = Vec::new();
        let mut duration: f32 = 0.0;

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
                "[anim] Animation '{}' has {} channels, joint map has {} nodes",
                anim.name().unwrap_or("?"),
                anim.channels().count(),
                layout.node_joints.len()
            );
            for (ci, ch) in anim.channels().enumerate() {
                if ci < 5 {
                    let tn = ch.target().node();
                    eprintln!(
                        "[anim]   channel {} targets node {} '{}'  mapped={}",
                        ci,
                        tn.index(),
                        tn.name().unwrap_or("?"),
                        layout.node_joints.contains_key(&tn.index())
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
            // every entry of the node: a joint of two skins moves in both
            let Some(entries) = layout.node_joints.get(&target_node) else {
                #[cfg(debug_assertions)]
                {
                    skipped_channels += 1;
                }
                continue;
            };
            #[cfg(debug_assertions)]
            {
                mapped_channels += 1;
            }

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

            for &joint_index in entries {
                let entry = node_channels.entry(joint_index).or_default();
                match channel.target().property() {
                    gltf::animation::Property::Translation => {
                        (entry.0, entry.1) =
                            keys::straight(timestamps.clone(), &values, interpolation, false);
                    }
                    gltf::animation::Property::Rotation => {
                        (entry.2, entry.3) =
                            keys::straight(timestamps.clone(), &values, interpolation, true);
                    }
                    gltf::animation::Property::Scale => {
                        (entry.4, entry.5) =
                            keys::straight(timestamps.clone(), &values, interpolation, false);
                    }
                    _ => {}
                }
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
