//! The streamer's calls as the FFI layer makes them: plain numbers and
//! strings in, numbers out (`ffi_core/world_stream.rs`). Kept here, in the
//! shared crate, so that what depends on `models3d` is decided once.

use std::path::PathBuf;

use super::{Config, WorldStream};
use crate::engine::EngineState;

pub fn open(
    eng: &mut EngineState,
    near_load: f64,
    near_drop: f64,
    far_load: f64,
    far_drop: f64,
) -> f64 {
    let mut config = Config::default();
    if near_load > 0.0 {
        config.near_load = near_load as f32;
        config.near_drop = (near_drop as f32).max(config.near_load);
    }
    if far_load > 0.0 {
        config.far_load = far_load as f32;
        config.far_drop = (far_drop as f32).max(config.far_load);
    }
    let EngineState {
        ref mut world_stream,
        ref mut renderer,
        ref mut scene,
        ref mut models,
        ..
    } = *eng;
    world_stream.open_world(renderer, scene, models, config);
    1.0
}

pub fn close(eng: &mut EngineState) -> f64 {
    let EngineState {
        ref mut world_stream,
        ref mut renderer,
        ref mut scene,
        ref mut models,
        ..
    } = *eng;
    world_stream.close_world(renderer, scene, models);
    1.0
}

/// 0 commit milliseconds a frame, 1 warm bytes a frame, 2 worker threads
/// (before the first update), 3 levels read at once, 4 lead seconds,
/// 5 texture linger in updates, 6 entity wake radius, 7 entity sleep radius,
/// 8 triangles of ray-tracing geometry built a frame, 9 batched draws (1 on),
/// 10 seconds of cross-fade between a tile's levels (0: a one-frame switch),
/// 11 and 12 the near level's load and drop radius (they may change while the
/// world is open: a quality governor's distance), 13 seconds a streamed texture
/// may hold more detail than anything on screen asks for before it is lowered
/// (0: only when the budget is full), 14 the largest side a streamed texture
/// is raised to, in texels (0: its full size), 15 far stand-ins cast the sun's
/// shadow (1 on; for levels registered afterwards), 16 a tile's far stand-in
/// stays resident under its near level (1, the default; 0: it is dropped while
/// the near level is shown and the focus is well inside the near radius, and
/// read again before the tile can change back: memory follows what is near),
/// 17 bytes of streamed texture data handed to the GPU in one frame (0: each
/// level chain whole on the frame its read comes back).
pub fn configure(eng: &mut EngineState, key: f64, value: f64) -> f64 {
    let EngineState {
        world_stream: ref mut stream,
        ..
    } = *eng;
    let stream: &mut WorldStream = stream;
    match key as i32 {
        0 => stream.config.commit_ms = value as f32,
        1 => stream.config.warm_bytes = value.max(1.0) as usize,
        2 => stream.config.readers = value.clamp(1.0, 8.0) as usize,
        3 => stream.config.in_flight = value.clamp(1.0, 16.0) as usize,
        4 => stream.config.lead_seconds = value as f32,
        5 => stream.config.texture_linger = value.max(0.0) as u64,
        8 => {
            stream.config.blas_triangles = value.max(0.0) as u32;
            if stream.open {
                let game = eng.renderer.blas_budget_game;
                let budget = Some(stream.config.blas_triangles);
                eng.renderer.set_blas_build_triangle_budget(game, budget);
            }
        }
        9 => stream.config.batch = value != 0.0,
        10 => stream.config.fade_seconds = (value as f32).clamp(0.0, 10.0),
        11 => {
            stream.config.near_load = (value as f32).max(0.0);
            stream.config.near_drop = stream.config.near_drop.max(stream.config.near_load);
        }
        12 => stream.config.near_drop = (value as f32).max(stream.config.near_load),
        13 => eng
            .renderer
            .set_texture_streaming_trim((value.max(0.0) * 60.0) as u32),
        14 => eng
            .renderer
            .set_texture_streaming_ceiling(value.max(0.0) as u32),
        15 => stream.config.far_shadows = value != 0.0,
        16 => stream.config.far_under_near = value != 0.0,
        18 => stream.config.heap_return_seconds = (value as f32).max(0.0),
        17 => eng
            .renderer
            .set_texture_streaming_upload_bytes(value.max(0.0) as usize),
        6 => stream.entities.wake_radius = value as f32,
        7 => stream.entities.sleep_radius = value as f32,
        _ => return 0.0,
    }
    1.0
}

pub fn add_tile(eng: &mut EngineState, min: [f64; 3], max: [f64; 3]) -> f64 {
    f64::from(eng.world_stream.add_tile(
        [min[0] as f32, min[1] as f32, min[2] as f32],
        [max[0] as f32, max[1] as f32, max[2] as f32],
    ))
}

pub fn tile_part(eng: &mut EngineState, tile: f64, level: f64, class: f64, path: &str) -> f64 {
    let added = eng.world_stream.add_part(
        tile as u32,
        level as usize,
        class.max(0.0) as u32,
        PathBuf::from(path),
    );
    if added {
        1.0
    } else {
        0.0
    }
}

pub fn tile_instances(eng: &mut EngineState, tile: f64, level: f64, class: f64, path: &str) -> f64 {
    let added = eng.world_stream.add_instances(
        tile as u32,
        level as usize,
        class.max(0.0) as u32,
        PathBuf::from(path),
    );
    if added {
        1.0
    } else {
        0.0
    }
}

pub fn class_lod(eng: &mut EngineState, class: f64, lod: [f64; 5]) -> f64 {
    eng.world_stream
        .set_class_lod(class.max(0.0) as u32, lod.map(|v| v as f32));
    1.0
}

pub fn draw_instances(
    eng: &mut EngineState,
    class: f64,
    material: f64,
    mesh_handle: f64,
    mesh_index: f64,
    keep: f64,
) -> f64 {
    let EngineState {
        ref world_stream,
        ref mut renderer,
        ref models,
        ..
    } = *eng;
    let handle_bits = mesh_handle.to_bits();
    if let Some(model) = models.get(mesh_handle) {
        renderer.cache_model_if_static_with_transforms(
            handle_bits,
            &model.meshes,
            &model.mesh_transforms,
        );
    }
    f64::from(world_stream.draw_instances(
        renderer,
        class.max(0.0) as u32,
        material as u32,
        handle_bits,
        mesh_index.max(0.0) as usize,
        keep as f32,
    ))
}

pub fn tile_collision(eng: &mut EngineState, tile: f64, path: &str) -> f64 {
    if eng
        .world_stream
        .set_tile_collision(tile as u32, PathBuf::from(path))
    {
        1.0
    } else {
        0.0
    }
}

pub fn update(eng: &mut EngineState, x: f64, y: f64, z: f64, dt: f64) -> f64 {
    let EngineState {
        ref mut world_stream,
        ref mut renderer,
        ref mut scene,
        ref mut models,
        ..
    } = *eng;
    f64::from(world_stream.update(
        renderer,
        scene,
        models,
        [x as f32, y as f32, z as f32],
        dt as f32,
    ))
}

pub fn draw_class(eng: &mut EngineState, class: f64, material: f64, fade_material: f64) -> f64 {
    let EngineState {
        ref world_stream,
        ref mut renderer,
        ref models,
        ..
    } = *eng;
    f64::from(world_stream.draw_class(
        renderer,
        models,
        class as u32,
        material as u32,
        fade_material.max(0.0) as u32,
    ))
}

pub fn stat(eng: &mut EngineState, index: f64) -> f64 {
    eng.world_stream.stat(index as u32)
}

pub fn tile_shown(eng: &mut EngineState, tile: f64) -> f64 {
    f64::from(eng.world_stream.tile_shown(tile as u32))
}
