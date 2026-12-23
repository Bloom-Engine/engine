//! `loadModelAsync` against `loadModel`: the same model, textures made over
//! frames within the budget, and a load stopped halfway leaving nothing.
//!
//! Each needs a non-CPU GPU adapter and skips without one, as the golden suite.

use super::*;
use crate::compressed_texture::{BlockFormat, CompressedImage};
use crate::engine::EngineState;
use crate::gpu;

#[path = "models_ktx2_cap_tests.rs"]
mod ktx2_cap;

fn try_engine() -> Option<EngineState> {
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::from_env().unwrap_or(gpu::Backends::all()),
        ..crate::gpu_env::descriptor()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions::default()))
            .ok()?;
    if adapter.get_info().device_type == gpu::DeviceType::Cpu {
        return None;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        required_features: adapter.features(),
        ..Default::default()
    }))
    .ok()?;
    Some(EngineState::new(Renderer::new_headless(
        device, queue, 64, 64,
    )))
}

/// A BC7 image of `size` with every level down to 1x1, its blocks numbered
/// from `seed`.
fn bc7(size: u32, seed: u8) -> Vec<u8> {
    let levels = (0..=size.ilog2())
        .map(|level| {
            let dim = (size >> level).max(1);
            let bytes = BlockFormat::Bc7.level_bytes(dim, dim);
            (0..bytes)
                .map(|i| (i as u8).wrapping_mul(31) ^ seed ^ level as u8)
                .collect()
        })
        .collect();
    CompressedImage {
        format: BlockFormat::Bc7,
        width: size,
        height: size,
        srgb: true,
        levels,
    }
    .to_ktx2()
    .unwrap()
}

fn png(size: u32) -> Vec<u8> {
    let image = image::RgbaImage::from_fn(size, size, |x, y| {
        image::Rgba([(x * 4) as u8, (y * 4) as u8, 128, ((x + y) * 2) as u8])
    });
    let mut out = std::io::Cursor::new(Vec::new());
    image.write_to(&mut out, image::ImageFormat::Png).unwrap();
    out.into_inner()
}

fn glb(json: &str, bin: &[u8]) -> Vec<u8> {
    let mut json = json.as_bytes().to_vec();
    while json.len() % 4 != 0 {
        json.push(b' ');
    }
    let mut bin = bin.to_vec();
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let total = 12 + 8 + json.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin);
    out
}

/// A model of one triangle in `materials.len()` primitives, with the images
/// `images` (embedded: `Ok(bytes, extras)`; beside the file: `Err(uri, extras)`),
/// written to `dir/name` with the files beside it. Returns its path.
fn write_model(
    dir: &Path,
    name: &str,
    images: &[(Result<Vec<u8>, (&str, Vec<u8>)>, &str, &str)],
    materials: &[&str],
) -> PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    let mut bin = Vec::new();
    for v in [[0f32, 0., 0.], [1., 0., 0.], [0., 1., 0.]] {
        v.iter()
            .for_each(|c| bin.extend_from_slice(&c.to_le_bytes()));
    }
    for _ in 0..3 {
        [0f32, 0., 1.]
            .iter()
            .for_each(|c| bin.extend_from_slice(&c.to_le_bytes()));
    }
    for uv in [[0f32, 0.], [1., 0.], [0., 1.]] {
        uv.iter()
            .for_each(|c| bin.extend_from_slice(&c.to_le_bytes()));
    }
    for i in 0u32..3 {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    let mut views = vec![
        r#"{"buffer":0,"byteOffset":0,"byteLength":36}"#.to_string(),
        r#"{"buffer":0,"byteOffset":36,"byteLength":36}"#.to_string(),
        r#"{"buffer":0,"byteOffset":72,"byteLength":24}"#.to_string(),
        r#"{"buffer":0,"byteOffset":96,"byteLength":12}"#.to_string(),
    ];
    let mut image_json = Vec::new();
    for (source, mime, extras) in images {
        let extras = if extras.is_empty() {
            String::new()
        } else {
            format!(r#","extras":{{"bloomContentHash":"{extras}"}}"#)
        };
        match source {
            Ok(bytes) => {
                while bin.len() % 4 != 0 {
                    bin.push(0);
                }
                views.push(format!(
                    r#"{{"buffer":0,"byteOffset":{},"byteLength":{}}}"#,
                    bin.len(),
                    bytes.len()
                ));
                bin.extend_from_slice(bytes);
                image_json.push(format!(
                    r#"{{"bufferView":{},"mimeType":"{mime}"{extras}}}"#,
                    views.len() - 1
                ));
            }
            Err((uri, bytes)) => {
                std::fs::write(dir.join(uri), bytes).unwrap();
                image_json.push(format!(r#"{{"uri":"{uri}"{extras}}}"#));
            }
        }
    }
    let textures: Vec<String> = (0..images.len())
        .map(|i| format!(r#"{{"source":{i}}}"#))
        .collect();
    let primitives: Vec<String> = (0..materials.len())
        .map(|m| {
            format!(
                r#"{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2}},"indices":3,"material":{m}}}"#
            )
        })
        .collect();
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},
        "buffers":[{{"byteLength":{}}}],
        "bufferViews":[{}],
        "accessors":[
          {{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}},
          {{"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"}},
          {{"bufferView":2,"componentType":5126,"count":3,"type":"VEC2"}},
          {{"bufferView":3,"componentType":5125,"count":3,"type":"SCALAR"}}],
        "images":[{}],
        "textures":[{}],
        "materials":[{}],
        "meshes":[{{"primitives":[{}]}}],
        "nodes":[{{"mesh":0}}],
        "scenes":[{{"nodes":[0]}}],"scene":0}}"#,
        bin.len().div_ceil(4) * 4,
        views.join(","),
        image_json.join(","),
        textures.join(","),
        materials.join(","),
        primitives.join(",")
    );
    let path = dir.join(name);
    std::fs::write(&path, glb(&json, &bin)).unwrap();
    path
}

const H0: &str = "000102030405060708090a0b0c0d0e0f";
const H1: &str = "101112131415161718191a1b1c1d1e1f";
const H3: &str = "303132333435363738393a3b3c3d3e3f";

/// Every kind of image `loadModel` handles: shared KTX2 colour and normal maps
/// in the file, a PNG feeding an alpha mask, a KTX2 beside the file, and one
/// with no hash.
fn every_kind(dir: &Path) -> PathBuf {
    write_model(
        dir,
        "model.glb",
        &[
            (Ok(bc7(1024, 1)), "image/ktx2", H0),
            (Ok(bc7(256, 2)), "image/ktx2", H1),
            (Ok(png(64)), "image/png", ""),
            (Err(("side.ktx2", bc7(128, 3))), "image/ktx2", H3),
            (Ok(bc7(64, 4)), "image/ktx2", ""),
        ],
        &[
            r#"{"pbrMetallicRoughness":{"baseColorTexture":{"index":0}},"normalTexture":{"index":1}}"#,
            r#"{"alphaMode":"MASK","alphaCutoff":0.5,"pbrMetallicRoughness":{"baseColorTexture":{"index":2}}}"#,
            r#"{"emissiveTexture":{"index":3},"occlusionTexture":{"index":4},"emissiveFactor":[1,1,1]}"#,
        ],
    )
}

fn scratch(test: &str) -> PathBuf {
    std::env::temp_dir().join(format!("bloom_models_async_{test}_{}", std::process::id()))
}

/// Load `path` with `loadModelAsync`, running frames until it is in. Returns the
/// handle and the frames it took.
fn load_async(eng: &mut EngineState, path: &Path) -> (f64, u32) {
    let handle = {
        let EngineState {
            ref mut async_models,
            ref mut models,
            ref mut renderer,
            ..
        } = *eng;
        async_models.request(path, models, renderer)
    };
    assert!(handle != 0.0, "the file is read");
    let mut frames = 0;
    while !eng.async_models.is_ready(&eng.models, handle) {
        assert!(
            eng.async_models.progress(&eng.models, handle) >= 0.0,
            "the load does not fail"
        );
        assert!(
            eng.models.get(handle).is_none(),
            "nothing reads it before it is in"
        );
        pump(eng);
        frames += 1;
        assert!(frames < 10_000, "the load ends");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    (handle, frames)
}

fn pump(eng: &mut EngineState) {
    // held nodes are prepared by a whole frame's scene prepare
    if !eng.async_models.holding.is_empty() {
        eng.begin_frame();
        eng.end_frame();
        return;
    }
    let EngineState {
        ref mut async_models,
        ref mut models,
        ref mut renderer,
        ref mut scene,
        ..
    } = *eng;
    async_models.pump(models, renderer, scene);
}

fn load_sync(eng: &mut EngineState, path: &Path) -> f64 {
    let data = std::fs::read(path).unwrap();
    let EngineState {
        ref mut models,
        ref mut renderer,
        ..
    } = *eng;
    models.load_model_with_textures_from_source_path(&data, path, renderer)
}

fn request(eng: &mut EngineState, path: &Path) -> f64 {
    let EngineState {
        ref mut async_models,
        ref mut models,
        ref mut renderer,
        ..
    } = *eng;
    async_models.request(path, models, renderer)
}

fn defer_attach(eng: &mut EngineState, handle: f64, node: f64, mesh: usize) {
    let EngineState {
        ref mut async_models,
        ref mut scene,
        ..
    } = *eng;
    assert!(async_models.defer_attach(handle, scene, node, mesh));
}

/// Run frames until `handle` is in.
fn wait(eng: &mut EngineState, handle: f64) {
    let started = std::time::Instant::now();
    while !eng.async_models.is_ready(&eng.models, handle) {
        assert!(started.elapsed().as_secs() < 30, "the load ends");
        pump(eng);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

fn attached(eng: &EngineState, node: f64) -> Option<Arc<crate::models::MeshData>> {
    let node = eng.scene.nodes.get(node).unwrap();
    node.shared_model_mesh().cloned()
}

type TextureLevels = (gpu::TextureFormat, u32, u32, Vec<Vec<u8>>);

/// What a model is, its texture slots replaced by the textures' contents.
fn describe(eng: &EngineState, handle: f64) -> Vec<String> {
    let model = eng.models.get(handle).expect("loaded");
    let texture = |slot: Option<u32>| -> Option<TextureLevels> {
        slot.map(|slot| eng.renderer.texture_levels_for_test(slot))
    };
    model
        .meshes
        .iter()
        .map(|m| {
            format!(
                "{:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} | {:?} {:?} {:?} {:?} {:?}",
                m.material_name,
                bytemuck::cast_slice::<_, u8>(&m.vertices.to_vertices()),
                m.indices,
                m.metallic_factor,
                m.roughness_factor,
                m.emissive_factor,
                m.alpha_mode,
                m.alpha_cutoff,
                m.alpha_coverage_mips,
                m.double_sided,
                m.transmission,
                m.layered_pbr,
                m.specular_glossiness_factor,
                texture(m.texture_idx),
                texture(m.normal_texture_idx),
                texture(m.metallic_roughness_texture_idx),
                texture(m.emissive_texture_idx),
                texture(m.occlusion_texture_idx),
            )
        })
        .collect()
}

#[test]
fn an_async_load_makes_what_load_model_makes() {
    for streaming in [false, true] {
        let (Some(mut sync), Some(mut asynchronous)) = (try_engine(), try_engine()) else {
            eprintln!("skipped: no non-CPU GPU adapter");
            return;
        };
        let dir = scratch(&format!("parity_{streaming}"));
        let path = every_kind(&dir);
        for eng in [&mut sync, &mut asynchronous] {
            eng.renderer
                .set_texture_streaming(if streaming { 256.0 } else { 0.0 });
        }
        let count = |eng: &mut EngineState| {
            let [blocks, texels, .., images, _] = eng.renderer.texture_memory().owners;
            (blocks, texels, images)
        };
        let images = [count(&mut sync).2, count(&mut asynchronous).2];
        let a = load_sync(&mut sync, &path);
        let (b, _) = load_async(&mut asynchronous, &path);
        // both note whose the textures are (`getTextureMemory`): the 64 texel KTX2 never streams
        for (eng, images) in [&mut sync, &mut asynchronous].into_iter().zip(images) {
            let (blocks, texels, now) = count(eng);
            assert_eq!(now, images, "none is an image of the game's");
            assert!(texels > 0, "the mask's PNG");
            let bc = gpu::Features::TEXTURE_COMPRESSION_BC;
            assert!(blocks > 0 || !eng.renderer.device_features().contains(bc));
        }
        assert_eq!(
            describe(&sync, a),
            describe(&asynchronous, b),
            "streaming {streaming}"
        );
        assert_eq!(
            sync.renderer.texture_streaming_bytes(),
            asynchronous.renderer.texture_streaming_bytes(),
            "the same textures stream (streaming {streaming})"
        );
        // without BC7 the images are decoded, and those do not stream
        let bc = gpu::Features::TEXTURE_COMPRESSION_BC;
        if streaming && sync.renderer.device_features().contains(bc) {
            assert!(
                sync.renderer.texture_streaming_bytes().1 > 0,
                "something streams"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn an_async_load_shares_textures_and_the_import_as_load_model_does() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skipped: no non-CPU GPU adapter");
        return;
    };
    let dir = scratch("share");
    let path = every_kind(&dir);
    let copy = dir.join("copy.glb");
    std::fs::copy(&path, &copy).unwrap();
    let a = load_sync(&mut eng, &path);
    // another file with the same images: the hashed ones in it are shared
    let (b, _) = load_async(&mut eng, &copy);
    let (ma, mb) = (
        &eng.models.get(a).unwrap().meshes,
        &eng.models.get(b).unwrap().meshes,
    );
    assert_eq!(
        ma[0].texture_idx, mb[0].texture_idx,
        "the colour map is shared"
    );
    assert_eq!(
        ma[0].normal_texture_idx, mb[0].normal_texture_idx,
        "the normal map is shared"
    );
    assert_ne!(
        ma[2].occlusion_texture_idx, mb[2].occlusion_texture_idx,
        "no hash, no sharing"
    );
    // the same file again: the import itself is shared, at once
    let (c, frames) = load_async(&mut eng, &path);
    assert_eq!(frames, 0, "a file loaded before is in at once");
    assert!(Arc::ptr_eq(
        &eng.models.get(a).unwrap().meshes[0],
        &eng.models.get(c).unwrap().meshes[0]
    ));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn textures_are_made_within_the_budget_over_frames() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skipped: no non-CPU GPU adapter");
        return;
    };
    let dir = scratch("budget");
    const N: usize = 8;
    let images: Vec<_> = (0..N)
        .map(|i| (Ok(bc7(1024, 10 + i as u8)), "image/ktx2", ""))
        .collect();
    let materials: Vec<String> = (0..N)
        .map(|i| format!(r#"{{"pbrMetallicRoughness":{{"baseColorTexture":{{"index":{i}}}}}}}"#))
        .collect();
    let materials: Vec<&str> = materials.iter().map(String::as_str).collect();
    let path = write_model(&dir, "big.glb", &images, &materials);
    let one = BlockFormat::Bc7.level_bytes(1024, 1024) * 4 / 3; // about a chain's bytes
                                                                // two textures a frame: a third would pass the budget
    eng.async_models.set_upload_budget(2 * one + one / 2);
    // no time limit here: the bytes alone end a frame, however slow the machine is
    eng.scene.set_load_hold_budget_ms(f64::INFINITY);
    let handle = {
        let EngineState {
            ref mut async_models,
            ref mut models,
            ref mut renderer,
            ..
        } = eng;
        async_models.request(&path, models, renderer)
    };
    if !eng
        .renderer
        .device_features()
        .contains(gpu::Features::TEXTURE_COMPRESSION_BC)
    {
        eprintln!("skipped: without BC7 the textures are larger than counted here");
        return;
    }
    // the threads' half, up to the first frame that makes textures (progress says
    // 0.5 a moment before the thread hands the images over)
    let started = std::time::Instant::now();
    let none = eng.renderer.texture_count();
    while eng.renderer.texture_count() == none {
        assert!(started.elapsed().as_secs() < 30, "the threads finish");
        std::thread::sleep(std::time::Duration::from_millis(2));
        pump(&mut eng);
    }
    assert_eq!(eng.renderer.texture_count() - none, 2, "two in the first");
    let mut frames = 1;
    let mut last = eng.async_models.progress(&eng.models, handle);
    while !eng.async_models.is_ready(&eng.models, handle) {
        let before = eng.renderer.texture_count();
        pump(&mut eng);
        frames += 1;
        let progress = eng.async_models.progress(&eng.models, handle);
        assert!(progress >= last, "progress only grows");
        last = progress;
        if !eng.async_models.is_ready(&eng.models, handle) {
            assert_eq!(
                eng.renderer.texture_count() - before,
                2,
                "two textures a frame"
            );
        }
        assert!(frames <= N as u32, "the load ends");
    }
    assert_eq!(frames, N as u32 / 2, "N textures, two a frame");
    assert_eq!(eng.async_models.progress(&eng.models, handle), 1.0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_frame_time_limit_alone_ends_a_frame_after_one_texture() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skipped: no non-CPU GPU adapter");
        return;
    };
    let dir = scratch("timelimit");
    const N: usize = 4;
    let images: Vec<_> = (0..N)
        .map(|i| (Ok(bc7(1024, 30 + i as u8)), "image/ktx2", ""))
        .collect();
    let materials: Vec<String> = (0..N)
        .map(|i| format!(r#"{{"pbrMetallicRoughness":{{"baseColorTexture":{{"index":{i}}}}}}}"#))
        .collect();
    let materials: Vec<&str> = materials.iter().map(String::as_str).collect();
    let path = write_model(&dir, "timed.glb", &images, &materials);
    // bytes for every texture at once, and a 0 ms frame: the first texture of a
    // frame always goes, the clock is out for the next
    eng.async_models.set_upload_budget(usize::MAX / 2);
    eng.scene.set_load_hold_budget_ms(0.0);
    let handle = request(&mut eng, &path);
    let started = std::time::Instant::now();
    let none = eng.renderer.texture_count();
    while eng.renderer.texture_count() == none {
        assert!(started.elapsed().as_secs() < 30, "the threads finish");
        std::thread::sleep(std::time::Duration::from_millis(2));
        pump(&mut eng);
    }
    assert_eq!(eng.renderer.texture_count() - none, 1, "one in the first");
    let mut frames = 1;
    while !eng.async_models.is_ready(&eng.models, handle) {
        let before = eng.renderer.texture_count();
        pump(&mut eng);
        frames += 1;
        if !eng.async_models.is_ready(&eng.models, handle) {
            assert_eq!(
                eng.renderer.texture_count() - before,
                1,
                "one texture a frame"
            );
        }
        assert!(frames <= N as u32 + 1, "the load ends");
    }
    assert!(frames >= N as u32, "a frame a texture, not all at once");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn unloading_a_loading_model_stops_it_and_leaves_nothing() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skipped: no non-CPU GPU adapter");
        return;
    };
    let dir = scratch("cancel");
    let path = every_kind(&dir);
    // the slots made after `from` that still hold a texture (an unloaded one is 0x0);
    // the process's GPU memory count is no measure here, the tests run side by side
    let held = |eng: &EngineState, from: usize| {
        eng.renderer.texture_sizes_debug()[from..]
            .iter()
            .filter(|&&size| size != (0, 0))
            .count()
    };
    let settle = |eng: &mut EngineState| {
        for _ in 0..3 {
            eng.begin_frame();
            eng.end_frame();
        }
    };
    settle(&mut eng);
    let baseline = eng.renderer.texture_count();
    let request = |eng: &mut EngineState| {
        let EngineState {
            ref mut async_models,
            ref mut models,
            ref mut renderer,
            ..
        } = *eng;
        async_models.request(&path, models, renderer)
    };
    let cancel = |eng: &mut EngineState, handle: f64| {
        let EngineState {
            ref mut async_models,
            ref mut models,
            ref mut renderer,
            ..
        } = *eng;
        async_models.cancel(handle, models, renderer)
    };
    // while the threads read it
    let first = request(&mut eng);
    assert!(cancel(&mut eng, first));
    assert!(!cancel(&mut eng, first), "once");
    assert_eq!(eng.async_models.progress(&eng.models, first), -1.0);
    assert!(!eng.async_models.is_ready(&eng.models, first));
    // halfway through making its textures, one a frame
    eng.async_models.set_upload_budget(1);
    let second = request(&mut eng);
    assert_ne!(second, first, "a stale handle stays stale");
    let started = std::time::Instant::now();
    while eng.async_models.progress(&eng.models, second) <= 0.5 {
        assert!(started.elapsed().as_secs() < 30, "the threads finish");
        pump(&mut eng);
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    pump(&mut eng);
    assert!(!eng.async_models.is_ready(&eng.models, second));
    assert!(held(&eng, baseline) > 0, "some textures were made");
    assert!(cancel(&mut eng, second));
    // the threads' late results for the first go nowhere
    std::thread::sleep(std::time::Duration::from_millis(200));
    for _ in 0..3 {
        pump(&mut eng);
    }
    settle(&mut eng);
    assert_eq!(held(&eng, baseline), 0, "every texture it made is gone");
    assert!(eng.models.get(first).is_none() && eng.models.get(second).is_none());
    // and a load after them is whole
    eng.async_models.set_upload_budget(DEFAULT_UPLOAD_BUDGET);
    let (third, _) = load_async(&mut eng, &path);
    assert_eq!(eng.models.get(third).unwrap().meshes.len(), 3);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_scene_attach_asked_while_loading_is_done_and_keeps_what_the_game_set_since() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skipped: no non-CPU GPU adapter");
        return;
    };
    let dir = scratch("attach");
    let path = every_kind(&dir);
    let node = eng.scene.create_node();
    let other = eng.scene.create_node();
    let handle = {
        let EngineState {
            ref mut async_models,
            ref mut models,
            ref mut renderer,
            ..
        } = eng;
        async_models.request(&path, models, renderer)
    };
    assert!(
        eng.async_models.read_while_loading(handle, "test"),
        "it reads as loading"
    );
    defer_attach(&mut eng, handle, node, 0);
    defer_attach(&mut eng, handle, other, 2);
    // an attach of a mesh the model turns out not to have replaces nothing
    defer_attach(&mut eng, handle, node, 99);
    // the game tints the node and turns its shadow off after asking
    eng.scene.set_material_color(node, 1.0, 0.0, 0.0, 1.0);
    eng.scene.set_cast_shadow(node, false);
    // and sets the roughness the node has already: set is set
    let (roughness, metalness) = (0.8, 0.0);
    eng.scene.set_material_pbr(node, roughness, metalness);
    // and attaches something else to the other node now: that one wins
    eng.async_models.attached_now(other, None);
    while !eng.async_models.is_ready(&eng.models, handle) {
        pump(&mut eng);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let model = eng.models.get(handle).unwrap();
    let n = eng.scene.nodes.get(node).unwrap();
    assert!(Arc::ptr_eq(
        n.shared_model_mesh().unwrap(),
        &model.meshes[0]
    ));
    assert_eq!(
        n.material.color,
        [1.0, 0.0, 0.0],
        "the tint set since is kept"
    );
    assert!(!n.cast_shadow, "so is the shadow flag");
    assert_ne!(model.meshes[0].roughness_factor, roughness);
    assert_eq!(
        (n.material.roughness, n.material.metalness),
        (roughness, metalness),
        "so is a value set to what it was"
    );
    assert_eq!(
        n.material.texture_idx,
        model.meshes[0].texture_idx.unwrap(),
        "the rest is the mesh's"
    );
    assert!(eng
        .scene
        .nodes
        .get(other)
        .unwrap()
        .shared_model_mesh()
        .is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_latest_attach_that_can_be_done_wins_whichever_model_is_in_first() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skipped: no non-CPU GPU adapter");
        return;
    };
    let dir = scratch("latest");
    let one = every_kind(&dir);
    let two = dir.join("two.glb");
    std::fs::copy(&one, &two).unwrap();
    let broken = dir.join("broken.glb");
    std::fs::write(&broken, b"not a model").unwrap();
    for later_first in [false, true] {
        let node = eng.scene.create_node();
        let (a, b, c) = (
            request(&mut eng, &one),
            request(&mut eng, &two),
            request(&mut eng, &broken),
        );
        // asked in this order, whatever order they come in
        let (first, second) = if later_first { (b, a) } else { (a, b) };
        defer_attach(&mut eng, first, node, 0);
        defer_attach(&mut eng, second, node, 1);
        defer_attach(&mut eng, c, node, 0);
        wait(&mut eng, a);
        wait(&mut eng, b);
        let want = eng.models.get(second).unwrap().meshes[1].clone();
        assert!(
            attached(&eng, node).is_some_and(|mesh| Arc::ptr_eq(&mesh, &want)),
            "the later attach is the one seen (later model first: {later_first})"
        );
        let started = std::time::Instant::now();
        while eng.async_models.progress(&eng.models, c) >= 0.0 {
            assert!(started.elapsed().as_secs() < 30, "the broken file fails");
            pump(&mut eng);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(
            attached(&eng, node).is_some_and(|mesh| Arc::ptr_eq(&mesh, &want)),
            "a load that fails undoes nothing"
        );
        eng.models.unload_model(a);
        eng.models.unload_model(b);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_shared_texture_unloaded_before_the_commit_is_read_again_within_the_budget() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skipped: no non-CPU GPU adapter");
        return;
    };
    let dir = scratch("reread");
    let path = every_kind(&dir);
    let copy = dir.join("copy.glb");
    std::fs::copy(&path, &copy).unwrap();
    let first = load_sync(&mut eng, &path);
    let want = describe(&eng, first);
    let slots: HashSet<u32> = eng
        .models
        .get(first)
        .unwrap()
        .meshes
        .iter()
        .flat_map(|m| [m.texture_idx, m.normal_texture_idx])
        .flatten()
        .collect();
    // asked while the textures are shared, and they go before the load commits
    let handle = request(&mut eng, &copy);
    eng.models.unload_model(first);
    for slot in slots {
        eng.renderer.release_model_texture(slot);
    }
    eng.async_models.set_upload_budget(1);
    let started = std::time::Instant::now();
    while !eng.async_models.is_ready(&eng.models, handle) {
        assert!(started.elapsed().as_secs() < 30, "the load ends");
        let before = eng.renderer.texture_count();
        pump(&mut eng);
        assert!(
            eng.renderer.texture_count() - before <= 1,
            "one texture a frame, the ones read again too"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert_eq!(describe(&eng, handle), want);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_file_changed_while_it_loads_is_not_joined() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skipped: no non-CPU GPU adapter");
        return;
    };
    let dir = scratch("changed");
    let path = every_kind(&dir);
    let old = request(&mut eng, &path);
    let same = request(&mut eng, &path);
    // replaced as an exporter does: a new file moved over the old one
    let other = write_model(&dir, "new.glb", &[], &["{}"]);
    std::fs::rename(&other, &path).unwrap();
    let new = request(&mut eng, &path);
    for handle in [old, same, new] {
        wait(&mut eng, handle);
    }
    let meshes = |handle: f64| eng.models.get(handle).unwrap().meshes.clone();
    assert!(Arc::ptr_eq(&meshes(old)[0], &meshes(same)[0]), "joined");
    assert_eq!(meshes(new).len(), 1, "the new file");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_primitive_placed_many_times_stays_one() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skipped: no non-CPU GPU adapter");
        return;
    };
    let dir = scratch("placed");
    let path = every_kind(&dir);
    let handle = load_sync(&mut eng, &path);
    let mut model = eng.models.models.free(handle).unwrap();
    let mut mesh = (*model.meshes[0]).clone();
    mesh.texture_idx = Some(2);
    let mesh = Arc::new(mesh);
    model.meshes = vec![mesh.clone(), model.meshes[1].clone(), mesh];
    remap_textures(&mut model, &[70, 80]);
    assert!(Arc::ptr_eq(&model.meshes[0], &model.meshes[2]));
    assert!(!Arc::ptr_eq(&model.meshes[0], &model.meshes[1]));
    assert_eq!(model.meshes[0].texture_idx, Some(80), "mapped once");
    let _ = std::fs::remove_dir_all(&dir);
}

/// `raiseModelTextures`: in place without anything drawn, held, let go again, and within the budget.
#[test]
fn a_models_textures_come_in_when_asked_for_and_stay_until_released() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skipped: no non-CPU GPU adapter");
        return;
    };
    let bc = gpu::Features::TEXTURE_COMPRESSION_BC;
    if !eng.renderer.device_features().contains(bc) {
        eprintln!("skipped: without BC7 the textures do not stream");
        return;
    }
    let dir = scratch("raise");
    let images = [1u8, 2].map(|seed| (Ok(bc7(1024, seed)), "image/ktx2", ""));
    let materials = [0, 1]
        .map(|i| format!(r#"{{"pbrMetallicRoughness":{{"baseColorTexture":{{"index":{i}}}}}}}"#));
    let materials = materials.each_ref().map(String::as_str);
    let path = write_model(&dir, "faces.glb", &images, &materials);
    eng.renderer.set_texture_streaming(256.0);
    let handle = load_sync(&mut eng, &path);
    let bits = handle.to_bits();
    let slots = crate::renderer::texture_raise::streamed_slots_of(eng.models.get(handle).unwrap());
    assert_eq!(slots.len(), 2);

    /// Ticks until the raise is in place.
    fn ready(eng: &mut EngineState, bits: u64) {
        let started = std::time::Instant::now();
        while !eng.renderer.model_textures_ready(bits) {
            assert!(started.elapsed().as_secs() < 30, "the raise ends");
            eng.renderer.texture_streaming_tick();
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    let ticks = |eng: &mut EngineState, count: u32| {
        for _ in 0..count {
            eng.renderer.texture_streaming_tick();
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    };

    let (small, whole) = eng.renderer.texture_streaming_bytes();
    assert!(small * 4 < whole, "{small} of {whole} at the start");
    assert!(eng.renderer.model_textures_ready(bits), "nothing asked for");

    eng.renderer.raise_model_textures(bits, slots.clone(), 0);
    assert!(!eng.renderer.model_textures_ready(bits));
    ready(&mut eng, bits);
    assert_eq!(eng.renderer.texture_streaming_bytes(), (whole, whole));

    // Room for them and no more: held, they stay though nothing shows them.
    let megabytes = |bytes: u64| bytes as f32 / (1024.0 * 1024.0);
    eng.renderer.set_texture_streaming(megabytes(whole));
    ticks(&mut eng, 60);
    assert_eq!(eng.renderer.texture_streaming_bytes().0, whole);
    // Room for one and a half: still held, as sharp as fits.
    let little = megabytes(whole / 2 + small);
    eng.renderer.set_texture_streaming(little);
    ticks(&mut eng, 60);
    let held = eng.renderer.texture_streaming_bytes().0;
    assert!(
        held > small && held <= whole / 2 + small,
        "{held} of {whole} held with room for less"
    );
    // With room again they are whole again.
    eng.renderer.set_texture_streaming(256.0);
    eng.renderer.raise_model_textures(bits, slots.clone(), 0);
    ready(&mut eng, bits);
    assert_eq!(eng.renderer.texture_streaming_bytes().0, whole);
    // Released, they go when there is less.
    eng.renderer.release_model_textures(bits);
    eng.renderer.set_texture_streaming(little);
    ticks(&mut eng, 60);
    let after = eng.renderer.texture_streaming_bytes().0;
    assert!(
        after <= whole / 2 + small,
        "{after} of {whole} after the release"
    );

    // Asked for again with that budget: done, with what fits.
    eng.renderer.raise_model_textures(bits, slots, 0);
    ready(&mut eng, bits);
    let fitted = eng.renderer.texture_streaming_bytes().0;
    assert!(
        fitted > small && fitted <= whole / 2 + small,
        "{fitted} of {whole}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cor_sync_and_staged_keep_the_same_lod_centers() {
    let bytes = crate::models::edit_skin_lod_glb(Some(true), |doc| {
        doc["skins"][0]["extras"] = serde_json::json!({"bloomCenterOfRotation":true});
        doc["materials"][2]["name"] = "_ray_proxy".into();
        doc["nodes"][0]["scale"] = serde_json::json!([0.5, 0.5, 0.5]);
        // Use the existing position accessor as a known valid centre stream.
        let p = &mut doc["meshes"][0]["primitives"][0]["attributes"];
        p["_BLOOM_COR_CENTER"] = p["POSITION"].clone();
    });
    let staged = crate::models::load_gltf_staged(&bytes).unwrap().model;
    assert_eq!(staged.meshes.len(), 9);
    for (i, a) in staged.meshes.iter().enumerate() {
        if i >= 6 {
            assert!(a.vertices.cor.is_none());
        } else {
            let c = a.vertices.cor.as_ref().unwrap();
            assert_eq!(c.positions, a.vertices.positions());
            assert_eq!(c.linear, [true; 3]);
        }
    }
    assert_eq!(
        staged.meshes[0].vertices.cor.as_ref().unwrap().positions[1][0],
        2.0
    );

    let Some(mut engine) = try_engine() else {
        eprintln!("skipped synchronous comparison: no non-CPU GPU adapter");
        return;
    };
    let handle = engine
        .models
        .load_model_with_textures(&bytes, &mut engine.renderer);
    let sync = engine.models.get(handle).unwrap();
    assert_eq!(sync.meshes.len(), staged.meshes.len());
    for (a, b) in sync.meshes.iter().zip(&staged.meshes) {
        assert_eq!(a.vertices.cor, b.vertices.cor);
    }
}

#[test]
fn cor_followers_and_repeated_load_share_one_import() {
    let Some(mut eng) = try_engine() else {
        eprintln!("no GPU for CoR async test");
        return;
    };
    let bytes = crate::models::edit_skin_lod_glb(Some(true), |doc| {
        doc["skins"][0]["extras"] = serde_json::json!({"bloomCenterOfRotation":true});
    });
    let path = std::env::temp_dir().join(format!("cor-follow-{}.glb", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let a = request(&mut eng, &path);
    let b = request(&mut eng, &path);
    wait(&mut eng, a);
    assert!(eng.async_models.is_ready(&eng.models, b));
    let c = request(&mut eng, &path);
    let first = &eng.models.get(a).unwrap().meshes[0];
    assert!(first.vertices.cor.is_some());
    for id in [b, c] {
        assert!(Arc::ptr_eq(first, &eng.models.get(id).unwrap().meshes[0]));
    }
    std::fs::remove_file(path).unwrap();
}

#[test]
fn cor_external_cache_and_late_follower_verify_on_loader() {
    let Some(mut eng) = try_engine() else { return };
    let dir = scratch("cor-external");
    std::fs::create_dir_all(&dir).unwrap();
    let bytes = crate::models::edit_skin_lod_glb(None, |doc| {
        doc["skins"][0]["extras"] = serde_json::json!({"bloomCenterOfRotation":true});
        let p = &mut doc["meshes"][0]["primitives"][0]["attributes"];
        p["_BLOOM_COR_CENTER"] = p["POSITION"].clone();
    });
    let glb = gltf::Glb::from_slice(&bytes).unwrap();
    let mut doc: serde_json::Value = serde_json::from_slice(&glb.json).unwrap();
    doc["buffers"][0]["uri"] = "mesh.bin".into();
    let path = dir.join("hero.gltf");
    let bin = dir.join("mesh.bin");
    std::fs::write(&path, serde_json::to_vec(&doc).unwrap()).unwrap();
    let mut data = glb.bin.unwrap().into_owned();
    std::fs::write(&bin, &data).unwrap();
    let first = request(&mut eng, &path);
    // Pause after the worker finishes, before committing its result.
    let done = eng
        .async_models
        .loader
        .as_ref()
        .unwrap()
        .done
        .recv_timeout(std::time::Duration::from_secs(10))
        .unwrap();
    let Loaded::Model(Some((source, model, textures, geometry))) = done.result else {
        panic!()
    };
    assert!(textures.is_empty());
    eng.async_models
        .pending
        .get_mut(&first.to_bits())
        .unwrap()
        .state = State::Committing {
        model,
        textures,
        slots: vec![],
        shares: Default::default(),
        total: 0,
        made: 0,
        waiting: false,
        geometry,
        built: 0,
    };
    let view = doc["accessors"][3]["bufferView"].as_u64().unwrap() as usize;
    let offset = doc["bufferViews"][view]["byteOffset"].as_u64().unwrap() as usize + 12;
    data[offset..offset + 4].copy_from_slice(&7f32.to_le_bytes());
    std::fs::write(&bin, data).unwrap();
    let late = request(&mut eng, &path);
    assert_eq!(eng.async_models.pending[&late.to_bits()].source, source);
    wait(&mut eng, first);
    wait(&mut eng, late);
    let mesh = |eng: &EngineState, h| eng.models.get(h).unwrap().meshes[0].clone();
    assert_ne!(
        mesh(&eng, first).vertices.cor,
        mesh(&eng, late).vertices.cor
    );
    // With BLOOM_MODEL_LOADS_AT_ONCE=1, both a cache hit behind another
    // file and the second follower behind the first must wait to verify.
    let other = dir.join("other.gltf");
    std::fs::copy(&path, &other).unwrap();
    let blocker = request(&mut eng, &other);
    let hit = request(&mut eng, &path);
    let followers = [request(&mut eng, &path), request(&mut eng, &path)];
    assert_eq!(eng.async_models.in_flight(), loads_at_once().min(2));
    assert!(
        eng.async_models.is_pending(hit),
        "even a hit must verify on a worker"
    );
    wait(&mut eng, hit);
    assert!(eng.async_models.in_flight() <= loads_at_once());
    assert!(Arc::ptr_eq(&mesh(&eng, hit), &mesh(&eng, late)));
    for follower in followers {
        wait(&mut eng, follower);
        assert!(Arc::ptr_eq(&mesh(&eng, follower), &mesh(&eng, hit)));
    }
    wait(&mut eng, blocker);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn held_nodes_go_up_within_the_build_budget_and_show_together() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skipped: no non-CPU GPU adapter");
        return;
    };
    let dir = scratch("hold");
    const N: usize = 4;
    let materials: Vec<String> = (0..N)
        .map(|i| {
            format!(
                r#"{{"pbrMetallicRoughness":{{"baseColorFactor":[{}, 0.5, 0.5, 1]}}}}"#,
                i as f32 / N as f32
            )
        })
        .collect();
    let materials: Vec<&str> = materials.iter().map(String::as_str).collect();
    let path = write_model(&dir, "held.glb", &[], &materials);
    // 0 ms: one mesh a frame, the first of a frame always goes
    eng.scene.set_load_hold_budget_ms(0.0);
    let handle = request(&mut eng, &path);
    let nodes: Vec<f64> = (0..N).map(|_| eng.scene.create_node()).collect();
    for (mesh, &node) in nodes.iter().enumerate() {
        defer_attach(&mut eng, handle, node, mesh);
    }
    // the game hides one while it loads: kept for when the hold ends
    eng.scene.set_visible(nodes[1], false);
    let started = std::time::Instant::now();
    while !eng.async_models.is_holding(handle) {
        assert!(started.elapsed().as_secs() < 30, "the textures come in");
        assert!(!eng.async_models.is_ready(&eng.models, handle));
        eng.begin_frame();
        eng.end_frame();
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let prepared = |eng: &EngineState| {
        nodes
            .iter()
            .filter(|&&n| eng.scene.nodes.get(n).unwrap().gpu_vb.is_some())
            .count()
    };
    assert!(
        prepared(&eng) <= 1,
        "one mesh at most in the frame the model comes in"
    );
    for &n in &nodes {
        let node = eng.scene.nodes.get(n).unwrap();
        assert!(node.load_hold.is_some() && !node.visible, "held hidden");
    }
    eng.scene.set_visible(nodes[2], false);
    eng.scene.set_visible(nodes[2], true);
    let mut frames = 0;
    while !eng.async_models.is_ready(&eng.models, handle) {
        let before = prepared(&eng);
        eng.begin_frame();
        if !eng.async_models.is_ready(&eng.models, handle) {
            for &n in &nodes {
                assert!(
                    !eng.scene.nodes.get(n).unwrap().visible,
                    "no node shows before the rest"
                );
            }
        }
        eng.end_frame();
        assert!(
            prepared(&eng) - before <= 1,
            "one mesh a frame within a 0 ms budget"
        );
        frames += 1;
        assert!(frames < 100, "the holds end");
    }
    assert!(frames >= N, "{frames} frames for {N} meshes, one a frame");
    for (i, &n) in nodes.iter().enumerate() {
        let node = eng.scene.nodes.get(n).unwrap();
        assert!(node.load_hold.is_none());
        assert_eq!(node.visible, i != 1, "what the game set meanwhile holds");
        assert!(!node.warm);
    }
    assert_eq!(eng.async_models.progress(&eng.models, handle), 1.0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_loader_takes_the_lowest_priority_first_and_a_cancelled_job_at_once() {
    let jobs = Jobs::default();
    let job = |priority: f64| {
        let progress = Arc::new(Progress::default());
        progress
            .priority
            .store(priority.to_bits(), Ordering::Relaxed);
        Job {
            handle: priority.to_bits(),
            path: PathBuf::new(),
            streaming: None,
            cap: 0,
            features: gpu::Features::empty(),
            ray_queries: false,
            progress,
            work: Work::Model {
                shared: Arc::new(HashSet::new()),
            },
        }
    };
    let progresses: Vec<Arc<Progress>> = [5.0, 1.0, 3.0, 1.0, 9.0]
        .into_iter()
        .map(|p| {
            let j = job(p);
            let progress = j.progress.clone();
            jobs.push(j);
            progress
        })
        .collect();
    // changed while queued: 9 becomes 2
    progresses[4]
        .priority
        .store(2.0f64.to_bits(), Ordering::Relaxed);
    // cancelled: taken first, so it ends at once
    progresses[0].cancelled.store(true, Ordering::Relaxed);
    let order: Vec<f64> = (0..5)
        .map(|_| jobs.take().unwrap().progress.priority())
        .collect();
    assert_eq!(order, [5.0, 1.0, 1.0, 2.0, 3.0]);
    jobs.close();
    assert!(jobs.take().is_none(), "a closed loader ends its threads");
}

#[test]
fn loads_go_by_priority_then_in_the_order_asked() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skipped: no non-CPU GPU adapter");
        return;
    };
    let dir = scratch("priority");
    let paths: Vec<PathBuf> = (0..4)
        .map(|i| write_model(&dir, &format!("p{i}.glb"), &[], &[r#"{}"#]))
        .collect();
    let handles: Vec<f64> = paths.iter().map(|p| request(&mut eng, p)).collect();
    assert!(eng.async_models.set_priority(handles[2], -1.0));
    assert!(eng.async_models.set_priority(handles[0], 10.0));
    assert!(!eng.async_models.set_priority(12345.0, 1.0), "not loading");
    let bits: Vec<u64> = [2, 1, 3, 0].iter().map(|&i| handles[i].to_bits()).collect();
    assert_eq!(eng.async_models.by_priority(), bits);
    for &h in &handles {
        wait(&mut eng, h);
    }
    assert!(
        !eng.async_models.set_priority(handles[0], 1.0),
        "in: nothing to order"
    );
}

/// `set_streaming_budget`: over it, hidden nodes give their geometry back, the
/// longest hidden first, until it fits; visible and warm nodes never do.
#[test]
fn the_streaming_budget_evicts_hidden_nodes_only() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skipped: no non-CPU GPU adapter");
        return;
    };
    use crate::renderer::Vertex3D;
    // a distinct grid a node: no node shares another's buffers
    let grid = |seed: f32| {
        let mut vertices = Vec::new();
        for i in 0..32 * 32 {
            vertices.push(Vertex3D {
                position: [(i % 32) as f32 * 0.1, seed, (i / 32) as f32 * 0.1],
                normal: [0.0, 1.0, 0.0],
                ..Default::default()
            });
        }
        let indices: Vec<u32> = (0..31u32)
            .flat_map(|r| {
                (0..31u32).flat_map(move |c| {
                    let a = r * 32 + c;
                    [a, a + 32, a + 1, a + 1, a + 32, a + 33]
                })
            })
            .collect();
        (vertices, indices)
    };
    let nodes: Vec<f64> = (0..6)
        .map(|i| {
            let node = eng.scene.create_node();
            let (v, ix) = grid(i as f32 * 0.01);
            eng.scene.update_geometry(node, v, ix);
            node
        })
        .collect();
    let frame = |eng: &mut EngineState| {
        eng.begin_frame();
        eng.renderer
            .begin_mode_3d(0.0, 4.0, 5.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 50.0, 0.0);
        eng.end_frame();
    };
    frame(&mut eng);
    let on_gpu = |eng: &EngineState| -> Vec<bool> {
        nodes
            .iter()
            .map(|&n| eng.scene.nodes.get(n).unwrap().gpu_vb.is_some())
            .collect()
    };
    assert_eq!(on_gpu(&eng), [true; 6], "all uploaded while shown");
    eng.scene.set_streaming_budget(u64::MAX);
    // 2, 1, 0 hidden in that order (2 longest), 3 warm and hidden, 4 and 5 shown
    eng.scene.set_visible(nodes[2], false);
    frame(&mut eng);
    eng.scene.set_visible(nodes[1], false);
    frame(&mut eng);
    eng.scene.set_visible(nodes[0], false);
    eng.scene.set_visible(nodes[3], false);
    eng.scene.set_warm(nodes[3], true);
    frame(&mut eng);
    frame(&mut eng);
    let all = eng.scene.streaming_resident_bytes();
    assert!(all > 0);
    assert_eq!(on_gpu(&eng), [true; 6], "under the budget nothing goes");
    // room for five of six: the longest hidden goes
    eng.scene.set_streaming_budget(all * 5 / 6 + 1);
    frame(&mut eng);
    assert_eq!(on_gpu(&eng), [true, true, false, true, true, true]);
    // room for one: every hidden node goes, the warm and shown ones stay
    eng.scene.set_streaming_budget(1);
    frame(&mut eng);
    assert_eq!(on_gpu(&eng), [false, false, false, true, true, true]);
    assert!(eng.scene.streaming_resident_bytes() < all);
    // shown again: uploaded before the frame draws it
    eng.scene.set_visible(nodes[0], true);
    frame(&mut eng);
    assert!(
        on_gpu(&eng)[0],
        "a shown node is never left without geometry"
    );
    eng.scene.set_streaming_budget(0);
}
