//! The streamer's tile calls in a build without `models3d`: there are no
//! models to stream, so each does nothing and says so with 0. Collision,
//! entities and the save work in every build.

use crate::engine::EngineState;

pub fn open(_: &mut EngineState, _: f64, _: f64, _: f64, _: f64) -> f64 {
    0.0
}
pub fn close(_: &mut EngineState) -> f64 {
    0.0
}
pub fn configure(eng: &mut EngineState, key: f64, value: f64) -> f64 {
    match key as i32 {
        6 => eng.world_stream.entities.wake_radius = value as f32,
        7 => eng.world_stream.entities.sleep_radius = value as f32,
        _ => return 0.0,
    }
    1.0
}
pub fn add_tile(_: &mut EngineState, _: [f64; 3], _: [f64; 3]) -> f64 {
    0.0
}
pub fn tile_part(_: &mut EngineState, _: f64, _: f64, _: f64, _: &str) -> f64 {
    0.0
}
pub fn tile_collision(_: &mut EngineState, _: f64, _: &str) -> f64 {
    0.0
}
pub fn tile_instances(_: &mut EngineState, _: f64, _: f64, _: f64, _: &str) -> f64 {
    0.0
}
pub fn class_lod(_: &mut EngineState, _: f64, _: [f64; 5]) -> f64 {
    0.0
}
pub fn draw_instances(_: &mut EngineState, _: f64, _: f64, _: f64, _: f64, _: f64) -> f64 {
    0.0
}
pub fn update(eng: &mut EngineState, x: f64, y: f64, z: f64, dt: f64) -> f64 {
    let stream = &mut eng.world_stream;
    let collision = &stream.collision;
    stream
        .entities
        .tick(dt.max(0.0), [x as f32, y as f32, z as f32], |x, z| {
            collision.ground_coarse(x, z)
        });
    0.0
}
pub fn draw_class(_: &mut EngineState, _: f64, _: f64, _: f64) -> f64 {
    0.0
}
pub fn stat(_: &mut EngineState, _: f64) -> f64 {
    0.0
}
pub fn tile_shown(_: &mut EngineState, _: f64) -> f64 {
    -1.0
}
