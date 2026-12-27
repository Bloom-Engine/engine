// `static mut` is intentional in this engine — single-threaded FFI
// surface, no contention to worry about. Suppress the 2024 lint at
// the crate root rather than leaving 16+ warnings in every build.
#![allow(static_mut_refs)]

/// The clock. In a browser std's own panics ("time not implemented on this
/// platform"), so code the web build runs names this one, not `std::time::Instant`.
#[cfg(not(feature = "web"))]
pub(crate) use std::time::Instant;
#[cfg(feature = "web")]
pub(crate) use web_time::Instant;

/// The runtime UI's screen-reader snapshot and its platform hand-over.
pub mod accessibility;
#[cfg(any(feature = "image-extras", feature = "models3d"))]
mod adapter_profile;
/// Rumble, lights and motion of Android's pads (no I/O).
pub mod android_pad_extras;
pub mod app_services;
/// VoiceOver for the runtime UI in a UIKit game view.
#[cfg(any(target_os = "ios", target_os = "tvos", target_os = "visionos"))]
pub mod apple_accessibility;
/// Lights, trigger effects, motion and touchpad of GameController pads.
#[cfg(target_vendor = "apple")]
pub mod apple_pad_extras;
/// Rumble on GameController pads' own haptics.
#[cfg(target_vendor = "apple")]
pub mod apple_pad_haptics;
/// Every pad from GameController.
#[cfg(target_vendor = "apple")]
pub mod apple_pads;
/// UIKit types and main-thread view geometry shared by the UIKit crates.
#[cfg(any(target_os = "ios", target_os = "tvos", target_os = "visionos"))]
pub mod apple_ui;
pub mod text_file;
// Built on macOS too, where nothing calls it, so that its tests run there.
#[cfg(target_vendor = "apple")]
pub mod apple_keyboard_mouse;
pub mod audio;
pub mod capture_files;
pub mod compressed_texture;
#[cfg(all(feature = "models3d", not(target_arch = "wasm32")))]
pub mod cooked_scene_store;
#[cfg(all(feature = "image-extras", not(target_arch = "wasm32")))]
pub mod cooked_texture_store;
pub mod device_class;
pub mod device_verdict;
pub mod display;
pub mod emoji;
pub mod ffi;
#[cfg(not(target_arch = "wasm32"))]
pub mod ffi_core;
pub mod file_map;
pub mod gpu_env;
#[cfg(not(target_arch = "wasm32"))]
pub mod install_paths;
// Bloom's GPU layer, its own crate since RFC 0004 step 1 and its own repository since step 6 (Bloom-Engine/bgpu): the same `crate::gpu` paths.
pub use bgpu::gpu;
pub use bgpu::vertex_attr_array;
// What the renderer calls on bgpu, compiled against every backend and never called: a backend
// without one of them fails there, under its name (the engine's subset of bgpu's API).
mod gpu_interface;
pub mod handles;
/// PlayStation pads from raw HID reports (parsing only, no I/O).
pub mod hid_pads;
/// Their output reports, written on a thread of their own (no I/O).
pub mod hid_writer;
pub mod input;
pub mod input_events;
/// Linux evdev nodes: which are pads, and what their events mean (no I/O).
pub mod linux_pads;
pub mod locale;
pub mod logging;
pub mod minimum;
#[cfg(feature = "models3d")]
pub mod models_cooked_scene;
pub mod quality_governor;
pub mod quality_pins;
pub mod renderer;
pub mod string_header;
pub mod ui;
/// A UIKit view's geometry, published on the main thread for the frame loop.
pub mod view_metrics;
#[cfg(test)]
use bgpu::test_device;
pub mod text_breaks;
pub mod text_renderer;
pub mod text_shaping;
#[cfg(feature = "thai-words")]
pub mod text_thai;
pub mod text_wrap;
pub mod textures;
pub mod upload_gate;
#[cfg(feature = "models3d")]
pub mod virtual_geometry;
#[cfg(all(target_arch = "wasm32", feature = "web-goldens"))]
pub mod web_goldens;
pub mod world_stream;
// Not gated on models3d: the mixer is pure per-instance state embedded in
// ModelAnimation (always compiled); only the gltf/image_dds LOADERS are
// behind the feature, in models_gltf.rs (EN-063).
pub mod anim_mixer;
pub mod anim_morph;
pub mod anim_rig;
pub mod character_shadows;
pub mod custom_shaders;
pub mod decals;
pub mod far_shadow;
pub mod frame_callbacks;
pub mod geometry;
pub mod models;
#[cfg(feature = "models3d")]
pub mod models_async;
#[cfg(feature = "models3d")]
pub mod models_cor;
pub mod morph_targets;
/// What pads have beyond sticks and buttons, for every platform (no I/O).
pub mod pad_extras;
pub mod pad_hid_match;
/// Each platform's raw pad values as the one `PadFrame` (mapping only, no I/O).
pub mod pad_maps;
pub mod pad_maps_hid;
pub mod particles;
pub mod picking;
pub mod postfx;
pub mod profiler;
#[cfg(all(feature = "models3d", feature = "jolt"))]
pub mod ragdoll;
pub mod scene;
mod scene_gi_soup;
pub mod sdf_cache;
pub(crate) mod shadow_bend;
pub mod shadows;
pub mod staging;
pub mod texture_array_detail;
pub(crate) mod virtual_shadows;
// Jolt C ABI + Rust wrapper live on native only. On wasm32 the web crate
// routes bloom_physics_* calls through wasm_bindgen to JoltPhysics.js;
// no Rust-side Jolt integration is needed.
pub mod crash;
pub mod drs;
pub mod engine;
#[cfg(all(feature = "jolt", not(target_arch = "wasm32")))]
pub mod jolt_sys;
#[cfg(all(feature = "jolt", not(target_arch = "wasm32")))]
pub mod physics_jolt;
#[cfg(all(feature = "jolt", not(target_arch = "wasm32")))]
mod physics_jolt_links;
// Host-surface attach path (PerryTS/perry#5519). Pulls in wgpu's
// raw-surface API; web builds its surface from a canvas id instead, so
// this is native-only.
#[cfg(not(target_arch = "wasm32"))]
pub mod attach;

#[cfg(feature = "mp3")]
pub use audio::parse_mp3;
pub use audio::{parse_ogg, parse_wav, AudioMixer, SoundData};
pub use engine::EngineState;
pub use frame_callbacks::FrameCallbackSystem;
#[cfg(feature = "models3d")]
pub use models::ModelManager;
pub use renderer::Renderer;
pub use scene::SceneGraph;
pub use string_header::str_from_header;
pub use textures::TextureManager;
