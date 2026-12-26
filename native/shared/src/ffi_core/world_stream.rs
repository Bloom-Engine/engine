//! The world streamer: tiles round a focus, collision that streams with
//! them, the entities of the world and its save (`world_stream/`).
//!
//! Section of [`define_core_ffi!`](crate::define_core_ffi) — see
//! `ffi_core/mod.rs` for the architecture and the invoking-crate contract.
//! Internal: platform crates must invoke `define_core_ffi!()`, never the
//! section macros directly.
//!
//! Every call is a no-op returning 0 until `bloom_ws_open`, so a game that
//! never opens a streamed world is untouched.

#[doc(hidden)]
#[macro_export]
macro_rules! __bloom_ffi_world_stream {
    () => {
        // Start a streamed world (closing the one before): the radii, in
        // metres, at which a tile's near and far levels load and are dropped.
        #[no_mangle]
        pub extern "C" fn bloom_ws_open(
            near_load: f64,
            near_drop: f64,
            far_load: f64,
            far_drop: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_ws_open", move || {
                $crate::world_stream::api::open(engine(), near_load, near_drop, far_load, far_drop)
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_ws_close() -> f64 {
            $crate::ffi::guard("bloom_ws_close", move || {
                $crate::world_stream::api::close(engine())
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_ws_config(key: f64, value: f64) -> f64 {
            $crate::ffi::guard("bloom_ws_config", move || {
                $crate::world_stream::api::configure(engine(), key, value)
            })
        }

        // A tile's box. Returns its number (from 1), 0 when no world is open.
        #[no_mangle]
        pub extern "C" fn bloom_ws_add_tile(
            min_x: f64,
            min_y: f64,
            min_z: f64,
            max_x: f64,
            max_y: f64,
            max_z: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_ws_add_tile", move || {
                $crate::world_stream::api::add_tile(
                    engine(),
                    [min_x, min_y, min_z],
                    [max_x, max_y, max_z],
                )
            })
        }

        // A file of a tile's level (0 near, 1 far). class 0: its meshes
        // become scene nodes; any other class: the game draws it
        // (bloom_ws_draw_class).
        #[no_mangle]
        pub extern "C" fn bloom_ws_tile_part(
            tile: f64,
            level: f64,
            class: f64,
            path_ptr: *const u8,
        ) -> f64 {
            $crate::ffi::guard("bloom_ws_tile_part", move || {
                let path = $crate::string_header::str_from_header(path_ptr);
                let path: &str = &bloom_resolve_asset_path(path);
                $crate::world_stream::api::tile_part(engine(), tile, level, class, path)
            })
        }

        // A file of instances of a tile's level (BINS: nine floats an
        // instance), drawn by the game with bloom_ws_draw_instances(class).
        #[no_mangle]
        pub extern "C" fn bloom_ws_tile_instances(
            tile: f64,
            level: f64,
            class: f64,
            path_ptr: *const u8,
        ) -> f64 {
            $crate::ffi::guard("bloom_ws_tile_instances", move || {
                let path = $crate::string_header::str_from_header(path_ptr);
                let path: &str = &bloom_resolve_asset_path(path);
                $crate::world_stream::api::tile_instances(engine(), tile, level, class, path)
            })
        }

        // The distance thinning of an instance class (as
        // bloom_create_instance_buffer_lod_scratch takes it).
        #[no_mangle]
        pub extern "C" fn bloom_ws_class_lod(
            class: f64,
            start: f64,
            end: f64,
            min_fraction: f64,
            band: f64,
            min_density: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_ws_class_lod", move || {
                $crate::world_stream::api::class_lod(
                    engine(),
                    class,
                    [start, end, min_fraction, band, min_density],
                )
            })
        }

        // The shown tiles' instances of a class, with the game's instanced
        // material and mesh; `keep` the share of them drawn.
        #[no_mangle]
        pub extern "C" fn bloom_ws_draw_instances(
            class: f64,
            material: f64,
            mesh_handle: f64,
            mesh_index: f64,
            keep: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_ws_draw_instances", move || {
                $crate::world_stream::api::draw_instances(
                    engine(),
                    class,
                    material,
                    mesh_handle,
                    mesh_index,
                    keep,
                )
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_ws_tile_collision(tile: f64, path_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_ws_tile_collision", move || {
                let path = $crate::string_header::str_from_header(path_ptr);
                let path: &str = &bloom_resolve_asset_path(path);
                $crate::world_stream::api::tile_collision(engine(), tile, path)
            })
        }

        // The coarse ground of the whole world (a .bcol file), read now.
        #[no_mangle]
        pub extern "C" fn bloom_ws_coarse_ground(path_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_ws_coarse_ground", move || {
                let path = $crate::string_header::str_from_header(path_ptr);
                let path: &str = &bloom_resolve_asset_path(path);
                match $crate::world_stream::collision::TileCollision::read(std::path::Path::new(
                    path,
                )) {
                    Some(collision) if collision.field.is_some() => {
                        engine().world_stream.collision.coarse = collision.field;
                        1.0
                    }
                    _ => 0.0,
                }
            })
        }

        // Once a frame: where the player is and the frame's seconds.
        // Returns how many wanted levels are not ready yet.
        #[no_mangle]
        pub extern "C" fn bloom_ws_update(x: f64, y: f64, z: f64, dt: f64) -> f64 {
            $crate::ffi::guard("bloom_ws_update", move || {
                $crate::world_stream::api::update(engine(), x, y, z, dt)
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_ws_draw_class(class: f64, material: f64) -> f64 {
            $crate::ffi::guard("bloom_ws_draw_class", move || {
                $crate::world_stream::api::draw_class(engine(), class, material, 0.0)
            })
        }

        // As bloom_ws_draw_class, and a tile cross-fading between its levels
        // draws both with `fade_material` (a material that discards by
        // `draw_dissolved`, material_abi.wgsl).
        #[no_mangle]
        pub extern "C" fn bloom_ws_draw_class_fade(
            class: f64,
            material: f64,
            fade_material: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_ws_draw_class_fade", move || {
                $crate::world_stream::api::draw_class(engine(), class, material, fade_material)
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_ws_stat(index: f64) -> f64 {
            $crate::ffi::guard("bloom_ws_stat", move || {
                $crate::world_stream::api::stat(engine(), index)
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_ws_tile_shown(tile: f64) -> f64 {
            $crate::ffi::guard("bloom_ws_tile_shown", move || {
                $crate::world_stream::api::tile_shown(engine(), tile)
            })
        }

        // ---- collision
        #[no_mangle]
        pub extern "C" fn bloom_ws_ground(x: f64, z: f64) -> f64 {
            $crate::ffi::guard("bloom_ws_ground", move || {
                f64::from(engine().world_stream.collision.ground(x as f32, z as f32))
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_ws_ground_fine(x: f64, z: f64) -> f64 {
            $crate::ffi::guard("bloom_ws_ground_fine", move || {
                if engine().world_stream.collision.fine_at(x as f32, z as f32) {
                    1.0
                } else {
                    0.0
                }
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_ws_blocked(
            x: f64,
            z: f64,
            radius: f64,
            y_from: f64,
            step: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_ws_blocked", move || {
                let blocked = engine().world_stream.collision.blocked(
                    x as f32,
                    z as f32,
                    radius as f32,
                    y_from as f32,
                    step as f32,
                );
                if blocked {
                    1.0
                } else {
                    0.0
                }
            })
        }

        // Where a walker going from (ox, oz) to (nx, nz) ends up; read the
        // place with bloom_ws_slide_x / _z. 1 when he moved.
        #[no_mangle]
        pub extern "C" fn bloom_ws_slide(
            ox: f64,
            oz: f64,
            nx: f64,
            nz: f64,
            radius: f64,
            y_from: f64,
            step: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_ws_slide", move || {
                let moved = engine().world_stream.collision.slide(
                    [ox as f32, oz as f32],
                    [nx as f32, nz as f32],
                    radius as f32,
                    y_from as f32,
                    step as f32,
                );
                if moved {
                    1.0
                } else {
                    0.0
                }
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_ws_slide_x() -> f64 {
            $crate::ffi::guard("bloom_ws_slide_x", move || {
                f64::from(engine().world_stream.collision.slide[0])
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_ws_slide_z() -> f64 {
            $crate::ffi::guard("bloom_ws_slide_z", move || {
                f64::from(engine().world_stream.collision.slide[1])
            })
        }

        // ---- entities
        #[no_mangle]
        pub extern "C" fn bloom_ws_entity_create(
            kind: f64,
            x: f64,
            y: f64,
            z: f64,
            yaw: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_ws_entity_create", move || {
                f64::from(engine().world_stream.entities.create(
                    kind.max(0.0) as u32,
                    [x as f32, y as f32, z as f32],
                    yaw as f32,
                ))
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_ws_entity_remove(id: f64) -> f64 {
            $crate::ffi::guard("bloom_ws_entity_remove", move || {
                engine().world_stream.entities.remove(id as u32);
                1.0
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_ws_entity_set(id: f64, x: f64, y: f64, z: f64, yaw: f64) -> f64 {
            $crate::ffi::guard("bloom_ws_entity_set", move || {
                match engine().world_stream.entities.get_mut(id as u32) {
                    Some(entity) => {
                        entity.pos = [x as f32, y as f32, z as f32];
                        entity.yaw = yaw as f32;
                        1.0
                    }
                    None => 0.0,
                }
            })
        }

        // field: 0 x, 1 y, 2 z, 3 yaw, 4 kind, 5 awake, 6 alive, 7 seconds
        // dormant, 8 has a course, 9 course x, 10 course z, 11 course speed.
        #[no_mangle]
        pub extern "C" fn bloom_ws_entity_get(id: f64, field: f64) -> f64 {
            $crate::ffi::guard("bloom_ws_entity_get", move || {
                let entities = &engine().world_stream.entities;
                let Some(entity) = entities.get(id as u32) else {
                    return 0.0;
                };
                match field as i32 {
                    0 => f64::from(entity.pos[0]),
                    1 => f64::from(entity.pos[1]),
                    2 => f64::from(entity.pos[2]),
                    3 => f64::from(entity.yaw),
                    4 => f64::from(entity.kind),
                    5 => {
                        if entity.awake {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    6 => 1.0,
                    7 => {
                        if entity.awake {
                            0.0
                        } else {
                            entities.time - entity.slept_at
                        }
                    }
                    8 => {
                        if entity.course.is_some() {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    9 => entity.course.map_or(0.0, |c| f64::from(c[0])),
                    10 => entity.course.map_or(0.0, |c| f64::from(c[1])),
                    11 => entity.course.map_or(0.0, |c| f64::from(c[2])),
                    _ => 0.0,
                }
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_ws_entity_slot(id: f64, slot: f64) -> f64 {
            $crate::ffi::guard("bloom_ws_entity_slot", move || {
                engine()
                    .world_stream
                    .entities
                    .get(id as u32)
                    .and_then(|entity| entity.slots.get(slot.max(0.0) as usize).copied())
                    .unwrap_or(0.0)
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_ws_entity_set_slot(id: f64, slot: f64, value: f64) -> f64 {
            $crate::ffi::guard("bloom_ws_entity_set_slot", move || {
                match engine()
                    .world_stream
                    .entities
                    .get_mut(id as u32)
                    .and_then(|entity| entity.slots.get_mut(slot.max(0.0) as usize))
                {
                    Some(place) => {
                        *place = value;
                        1.0
                    }
                    None => 0.0,
                }
            })
        }

        // A dormant entity's course (speed 0: stand) and the seconds until
        // its next thought (negative: none). The answer to event 3.
        #[no_mangle]
        pub extern "C" fn bloom_ws_entity_course(
            id: f64,
            x: f64,
            z: f64,
            speed: f64,
            think_in: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_ws_entity_course", move || {
                engine().world_stream.entities.set_course(
                    id as u32,
                    (speed > 0.0).then_some([x as f32, z as f32]),
                    speed as f32,
                    think_in,
                );
                1.0
            })
        }

        // The next live entity after `after` (0 to begin) of `kind` (any when
        // negative), awake (1), dormant (0) or either (negative). 0: no more.
        #[no_mangle]
        pub extern "C" fn bloom_ws_entity_next(after: f64, kind: f64, awake: f64) -> f64 {
            $crate::ffi::guard("bloom_ws_entity_next", move || {
                f64::from(engine().world_stream.entities.next(
                    after.max(0.0) as u32,
                    kind as i64,
                    awake as i32,
                ))
            })
        }

        // The next event: 0 none, 1 an entity woke, 2 went dormant, 3 wants
        // a thought. Which entity: bloom_ws_event_entity.
        #[no_mangle]
        pub extern "C" fn bloom_ws_poll_event() -> f64 {
            $crate::ffi::guard("bloom_ws_poll_event", move || {
                f64::from(engine().world_stream.entities.poll())
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_ws_event_entity() -> f64 {
            $crate::ffi::guard("bloom_ws_event_entity", move || {
                f64::from(engine().world_stream.entities.last_event_entity)
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_ws_time() -> f64 {
            $crate::ffi::guard("bloom_ws_time", move || engine().world_stream.entities.time)
        }

        #[no_mangle]
        pub extern "C" fn bloom_ws_set_time(time: f64) -> f64 {
            $crate::ffi::guard("bloom_ws_set_time", move || {
                engine().world_stream.entities.time = time;
                1.0
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_ws_set_fact(key_ptr: *const u8, value: f64) -> f64 {
            $crate::ffi::guard("bloom_ws_set_fact", move || {
                let key = $crate::string_header::str_from_header(key_ptr);
                if key.is_empty() {
                    return 0.0;
                }
                engine().world_stream.entities.set_fact(key, value);
                1.0
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_ws_fact(key_ptr: *const u8, fallback: f64) -> f64 {
            $crate::ffi::guard("bloom_ws_fact", move || {
                let key = $crate::string_header::str_from_header(key_ptr);
                engine().world_stream.entities.fact(key).unwrap_or(fallback)
            })
        }

        // Write the world (clock, entities, facts). A bare name goes to the
        // app's own writable folder. 1 when it is on disk.
        #[no_mangle]
        pub extern "C" fn bloom_ws_save(path_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_ws_save", move || {
                let name = $crate::string_header::str_from_header(path_ptr);
                if name.is_empty() {
                    return 0.0;
                }
                // (its temporary file is made beside it, so in the save folder too)
                let path = $crate::world_stream::save_path(name);
                let path = path.to_string_lossy();
                let path = $crate::install_paths::for_writing(&path, path.as_ref().into());
                let path = std::path::Path::new(path.as_ref());
                match engine().world_stream.entities.save(path) {
                    Ok(()) => 1.0,
                    Err(error) => {
                        eprintln!("bloom: world save to {} failed: {error}", path.display());
                        0.0
                    }
                }
            })
        }

        // Read a save back. Returns the entities read, -1 when there is no
        // whole save there (the world is then as it was).
        #[no_mangle]
        pub extern "C" fn bloom_ws_load(path_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_ws_load", move || {
                let name = $crate::string_header::str_from_header(path_ptr);
                let path = $crate::world_stream::save_path(name);
                let path = path.to_string_lossy();
                let path = $crate::install_paths::for_reading(&path);
                let path = std::path::Path::new(path.as_ref());
                match engine().world_stream.entities.load(path) {
                    Some(count) => count as f64,
                    None => -1.0,
                }
            })
        }
    };
}
