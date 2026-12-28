//! A change in the scene redraws the cached sun shadows of the cascades it reaches and no others,
//! and what a cache then holds is what drawing it anew gives.

use super::empty_cascade_tests::engine;
use crate::engine::EngineState;
use crate::gpu;
use crate::models::{
    MaterialAlphaMode, MaterialTextureAffineTransform, StandardMaterialTextureSlot,
};
use crate::renderer::{Vertex3D, IDENTITY_MAT4};
use crate::shadows::NUM_CASCADES;

/// Frames until a caster that changed is back among the static ones and drawn with them
/// (it takes two: over the cache first, then into it).
const SETTLED: usize = 4;

/// Frames with a camera and a sun that hold still: only the scene can make a cascade stale.
fn frames(eng: &mut EngineState, count: usize) {
    for _ in 0..count {
        eng.begin_frame();
        let r = &mut eng.renderer;
        r.begin_mode_3d(4.0, 3.0, 6.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
        r.set_directional_light(0.3, 1.0, 0.2, 255.0, 250.0, 240.0, 1.0);
        eng.end_frame();
    }
}

/// A level square of `half` metres to each side, the texture once over it.
fn square(half: f32) -> (Vec<Vertex3D>, Vec<u32>) {
    let vertex = |u: f32, v: f32| Vertex3D {
        position: [(u * 2.0 - 1.0) * half, 0.0, (v * 2.0 - 1.0) * half],
        normal: [0.0, 1.0, 0.0],
        color: [1.0; 4],
        uv: [u, v],
        ..Default::default()
    };
    (
        vec![
            vertex(0.0, 0.0),
            vertex(1.0, 0.0),
            vertex(1.0, 1.0),
            vertex(0.0, 1.0),
        ],
        vec![0, 2, 1, 0, 3, 2],
    )
}

fn place(eng: &mut EngineState, node: f64, [x, y, z]: [f32; 3]) {
    let mut to = IDENTITY_MAT4;
    to[3] = [x, y, z, 1.0];
    eng.scene.set_transform(node, to);
}

fn card(eng: &mut EngineState, half: f32, at: [f32; 3]) -> f64 {
    let node = eng.scene.create_node();
    let (vertices, indices) = square(half);
    eng.scene.update_geometry(node, vertices, indices);
    place(eng, node, at);
    node
}

/// A wide floor and a card high above it. They hold the scene's bounds, and so the cascades'
/// projections, whatever the tests do between them.
fn world() -> Option<EngineState> {
    let mut eng = engine()?;
    card(&mut eng, 1000.0, [0.0; 3]);
    card(&mut eng, 1.0, [0.0, 20.0, 0.0]);
    frames(&mut eng, SETTLED);
    Some(eng)
}

/// The cascades that a card of `half` metres at `at` reaches.
fn reached(eng: &EngineState, half: f32, [x, y, z]: [f32; 3]) -> [bool; NUM_CASCADES] {
    std::array::from_fn(|c| {
        let planes = crate::scene::extract_frustum_planes(&eng.renderer.shadow_map.light_vps[c]);
        !crate::scene::aabb_outside_frustum(
            &planes,
            [x - half, y, z - half],
            [x + half, y, z + half],
        )
    })
}

/// A place whose surroundings (3 m) reach `count` cascades, always the same ones.
fn spot(eng: &EngineState, count: usize) -> ([f32; 3], [bool; NUM_CASCADES]) {
    for distance in 1..900 {
        for turn in 0..8 {
            let angle = turn as f32 * std::f32::consts::FRAC_PI_4;
            let at = [
                angle.cos() * distance as f32,
                1.0,
                angle.sin() * distance as f32,
            ];
            let cascades = reached(eng, 0.5, at);
            if cascades.iter().filter(|c| **c).count() == count && cascades == reached(eng, 3.0, at)
            {
                return (at, cascades);
            }
        }
    }
    panic!("no place on the floor reaches {count} cascades");
}

/// The static depths drawn by `run`, per cascade.
fn cost(eng: &mut EngineState, run: impl FnOnce(&mut EngineState)) -> [u64; NUM_CASCADES] {
    let before = eng.renderer.shadow_map.static_redraws;
    let projections = eng.renderer.shadow_map.rendered_light_vps;
    run(eng);
    assert_eq!(
        eng.renderer.shadow_map.rendered_light_vps, projections,
        "the projections must hold still for a cost to be the scene's"
    );
    let after = eng.renderer.shadow_map.static_redraws;
    std::array::from_fn(|c| after[c] - before[c])
}

const NOTHING: [u64; NUM_CASCADES] = [0; NUM_CASCADES];

#[test]
fn a_moving_node_redraws_the_cascade_it_is_in_once_and_no_other() {
    let Some(mut eng) = world() else { return };
    let (at, cascades) = spot(&eng, 1);
    let once = cascades.map(u64::from);
    let node = card(&mut eng, 0.5, at);
    frames(&mut eng, SETTLED);
    assert_eq!(cost(&mut eng, |eng| frames(eng, 3)), NOTHING, "at rest");

    // out of the cached depth on the first step, and drawn over it from then on
    let moving = cost(&mut eng, |eng| {
        for step in 1..=10 {
            place(eng, node, [at[0] + step as f32 * 0.1, at[1], at[2]]);
            frames(eng, 1);
        }
    });
    assert_eq!(moving, once, "ten steps");
    // and back into it
    let stopped = cost(&mut eng, |eng| frames(eng, SETTLED));
    assert_eq!(stopped, once, "at rest again");
}

#[test]
fn a_node_that_reaches_no_cascade_redraws_none() {
    let Some(mut eng) = world() else { return };
    let (at, _) = spot(&eng, 0);
    let spent = cost(&mut eng, |eng| {
        let node = card(eng, 0.5, at);
        frames(eng, SETTLED);
        for step in 1..=5 {
            place(eng, node, [at[0] + step as f32 * 0.1, at[1], at[2]]);
            frames(eng, 1);
        }
        frames(eng, SETTLED);
        eng.scene.set_visible(node, false);
        frames(eng, SETTLED);
        eng.scene.destroy_node(node);
        frames(eng, SETTLED);
    });
    assert_eq!(spent, NOTHING);
}

/// The nodes after one that goes, or that comes into its slot, keep their identity.
#[test]
fn a_freed_slot_and_a_node_made_in_it_rename_no_other_caster() {
    let Some(mut eng) = world() else { return };
    let (at, cascades) = spot(&eng, 1);
    let once = cascades.map(u64::from);
    let first = card(&mut eng, 0.5, at);
    card(&mut eng, 0.5, [0.0, 1.0, 0.0]);
    card(&mut eng, 0.5, [0.5, 1.5, 0.0]);
    frames(&mut eng, SETTLED);

    let gone = cost(&mut eng, |eng| {
        eng.scene.destroy_node(first);
        frames(eng, SETTLED);
    });
    assert_eq!(gone, once, "destroyed");

    let mut second = 0.0;
    let new = cost(&mut eng, |eng| {
        second = card(eng, 0.5, at);
        frames(eng, 1);
    });
    let slot = |handle: f64| handle as u64 & 0xFFFF_FFFF;
    assert_eq!(slot(second), slot(first), "the test needs the slot reused");
    assert_ne!(second, first);
    assert_eq!(new, NOTHING, "a new caster is drawn over the cache first");
    let settled = cost(&mut eng, |eng| frames(eng, SETTLED));
    assert_eq!(settled, once, "then into it");
}

/// The cached static depth of every cascade.
fn cached(eng: &EngineState) -> Vec<Vec<u8>> {
    let r = &eng.renderer;
    let depths = r.shadow_map.static_depth_textures.iter();
    depths
        .map(|texture| {
            let (w, h) = (texture.width(), texture.height());
            let row = (w * 4).div_ceil(256) * 256;
            let buffer = r.device.create_buffer(&gpu::BufferDescriptor {
                label: Some("shadow_signature_readback"),
                size: u64::from(row) * u64::from(h),
                usage: gpu::BufferUsages::MAP_READ | gpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut encoder = r
                .device
                .create_command_encoder(&gpu::CommandEncoderDescriptor { label: None });
            encoder.copy_texture_to_buffer(
                gpu::TexelCopyTextureInfo {
                    aspect: gpu::TextureAspect::DepthOnly,
                    ..texture.as_image_copy()
                },
                gpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: gpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(row),
                        rows_per_image: Some(h),
                    },
                },
                gpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
            r.queue.submit([encoder.finish()]);
            let slice = buffer.slice(..);
            let (sender, receiver) = std::sync::mpsc::channel();
            slice.map_async(gpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
            let _ = r.device.poll(gpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
            receiver.recv().unwrap().unwrap();
            let bytes = slice.get_mapped_range().to_vec();
            buffer.unmap();
            bytes
        })
        .collect()
}

/// 16 x 16 texels, the left half with alpha `left`, the right half with `right`.
fn halves(left: u8, right: u8) -> Vec<u8> {
    (0..16 * 16)
        .flat_map(|i| [255, 255, 255, if i % 16 < 8 { left } else { right }])
        .collect()
}

/// Every kind of change that a node's shadow shows, one after another. After each, the cached
/// depths are compared, bit for bit, with the same scene drawn anew into the same projections.
/// (`always_fresh` also fits the projections anew, so its depths are not comparable.)
#[test]
fn after_any_change_the_cache_holds_what_drawing_anew_gives() {
    let Some(mut eng) = world() else { return };
    let texture = eng.renderer.register_texture(16, 16, &halves(64, 255));
    let other = eng.renderer.register_texture(16, 16, &halves(255, 64));
    let at = [0.0, 1.0, 0.0];
    let node = card(&mut eng, 1.0, at);
    eng.scene.set_material_texture(node, texture);
    eng.scene.set_material_alpha_cutoff(node, 0.5);
    frames(&mut eng, SETTLED);
    let mut last = cached(&eng);

    let mut check = |eng: &mut EngineState, what: &str, change: &dyn Fn(&mut EngineState)| {
        change(eng);
        frames(eng, SETTLED);
        let kept = cached(eng);
        eng.renderer.shadow_map.dirty = true;
        frames(eng, 1);
        let fresh = cached(eng);
        // (not assert_eq: it would print the maps)
        for c in 0..NUM_CASCADES {
            assert!(kept[c] == fresh[c], "{what}: cascade {c} is stale");
        }
        assert!(last != fresh, "{what}: no shadow changed, nothing proven");
        last = fresh;
    };

    // How the texture cuts it.
    check(&mut eng, "a lower cutoff", &|eng| {
        eng.scene.set_material_alpha_cutoff(node, 0.1);
    });
    check(&mut eng, "the cutoff back", &|eng| {
        eng.scene.set_material_alpha_cutoff(node, 0.5);
    });
    check(&mut eng, "another texture", &|eng| {
        eng.scene.set_material_texture(node, other);
    });
    check(&mut eng, "the texture's texels", &|eng| {
        let texels = halves(64, 255);
        assert!(eng
            .renderer
            .update_texture_rgba8(other, 16, 16, &texels, false, true));
    });
    check(&mut eng, "the texture moved over it", &|eng| {
        let moved = MaterialTextureAffineTransform {
            row_0: [1.0, 0.0, 0.5, 0.0],
            ..Default::default()
        };
        let slot = StandardMaterialTextureSlot::BaseColor;
        eng.scene.set_material_texture_transform(node, slot, moved);
    });
    check(&mut eng, "solid", &|eng| {
        eng.scene.set_material_alpha_cutoff(node, 0.0);
    });

    // Its geometry: every shape has as many indices as the one before.
    check(&mut eng, "other geometry", &|eng| {
        let (vertices, indices) = square(0.5);
        eng.scene.update_geometry(node, vertices, indices);
    });
    check(&mut eng, "a level of detail", &|eng| {
        let (vertices, indices) = square(0.8);
        eng.scene.set_lod_geometry(node, 0, vertices, indices, 2.0);
    });
    let level = eng.scene.nodes.get(node).unwrap().active_lod();
    assert_eq!(level, 0, "the test needs the level drawn");
    check(&mut eng, "another level of detail", &|eng| {
        let (vertices, indices) = square(1.2);
        eng.scene.set_lod_geometry(node, 0, vertices, indices, 2.0);
    });
    check(&mut eng, "no level of detail", &|eng| {
        eng.scene
            .set_lod_geometry(node, 0, Vec::new(), Vec::new(), 0.0);
    });

    // Where it is, and whether it casts.
    check(&mut eng, "moved", &|eng| place(eng, node, [0.3, 1.0, 0.2]));
    check(&mut eng, "cast off", &|eng| {
        eng.scene.set_cast_shadow(node, false)
    });
    check(&mut eng, "cast on", &|eng| {
        eng.scene.set_cast_shadow(node, true)
    });
    check(&mut eng, "hidden", &|eng| {
        eng.scene.set_visible(node, false)
    });
    check(&mut eng, "shown", &|eng| eng.scene.set_visible(node, true));
    check(&mut eng, "blended", &|eng| {
        let blend = MaterialAlphaMode::Blend;
        eng.scene.set_material_gltf_alpha(node, blend, 0.0, false);
    });
    check(&mut eng, "opaque", &|eng| {
        let opaque = MaterialAlphaMode::Opaque;
        eng.scene.set_material_gltf_alpha(node, opaque, 0.0, false);
    });
    check(&mut eng, "for the bounce light only", &|eng| {
        eng.scene.set_gi_only(node, true)
    });
    check(&mut eng, "drawn again", &|eng| {
        eng.scene.set_gi_only(node, false)
    });

    // Another node in its slot, at its place, with other geometry of the same size.
    check(&mut eng, "replaced within a frame", &|eng| {
        eng.scene.destroy_node(node);
        let next = card(eng, 0.7, [0.3, 1.0, 0.2]);
        assert_ne!(next, node);
    });
}
