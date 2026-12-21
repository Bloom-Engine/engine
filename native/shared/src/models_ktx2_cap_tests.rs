//! `setMaxTextureSize` on a model's KTX2 textures: the levels above the cap are
//! neither copied nor uploaded, on every way a model is loaded.
//!
//! Each needs a non-CPU GPU adapter with BC7 or ASTC and skips without one.

use super::*;
use crate::models::set_max_model_texture_size;

const COLOUR: &str =
    r#"{"pbrMetallicRoughness":{"baseColorTexture":{"index":0}},"normalTexture":{"index":1}}"#;
const ONE: &str = r#"{"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}"#;
const ASTC_4X4: BlockFormat = BlockFormat::Astc {
    width: 4,
    height: 4,
};
const ASTC_6X6: BlockFormat = BlockFormat::Astc {
    width: 6,
    height: 6,
};

/// Valid blocks that differ from one another and from level to level.
fn blocks(format: BlockFormat, width: u32, height: u32, levels: u32, seed: u64) -> CompressedImage {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let levels = (0..levels)
        .map(|level| {
            let bytes = format.level_bytes((width >> level).max(1), (height >> level).max(1));
            let mut out = Vec::with_capacity(bytes);
            while out.len() < bytes {
                let (a, b) = (next(), next());
                // BC7: mode 6, the rest as it comes. ASTC: one colour for the block.
                let low = match format {
                    BlockFormat::Bc7 => a & !0x7f | 0x40,
                    _ => 0xFFFF_FFFF_FFFF_FDFC,
                };
                out.extend_from_slice(&low.to_le_bytes());
                out.extend_from_slice(&b.to_le_bytes());
            }
            out
        })
        .collect();
    CompressedImage {
        format,
        width,
        height,
        srgb: true,
        levels,
    }
}

/// A block format of 4x4 texels the device samples.
fn four_by_four(eng: &EngineState) -> Option<BlockFormat> {
    let found = [BlockFormat::Bc7, ASTC_4X4]
        .into_iter()
        .find(|format| block_format_supported(eng.renderer.device_features(), *format));
    if found.is_none() {
        eprintln!("skipped: the device samples neither BC7 nor ASTC");
    }
    found
}

/// The contents of a model's colour map (`normal`: its normal map).
fn map_of(eng: &EngineState, handle: f64, normal: bool) -> TextureLevels {
    let mesh = &eng.models.get(handle).expect("loaded").meshes[0];
    let slot = if normal {
        mesh.normal_texture_idx
    } else {
        mesh.texture_idx
    };
    eng.renderer
        .texture_levels_for_test(slot.expect("has the map"))
}

fn assert_from_level(found: &TextureLevels, image: &CompressedImage, level: u32, what: &str) {
    let (_, width, height, levels) = found;
    assert_eq!(
        (*width, *height, levels.len()),
        (
            (image.width >> level).max(1),
            (image.height >> level).max(1),
            image.levels.len() - level as usize
        ),
        "{what}: size and level count"
    );
    assert!(
        levels[..] == image.levels[level as usize..],
        "{what}: the file's own blocks"
    );
}

/// `loadModel`, `loadModelAsync`, and `stageModel` with `commitModel`.
#[derive(Clone, Copy, Debug)]
enum Way {
    Sync,
    Async,
    Staged,
}

fn load(eng: &mut EngineState, way: Way, path: &Path) -> f64 {
    match way {
        Way::Sync => load_sync(eng, path),
        Way::Async => load_async(eng, path).0,
        Way::Staged => {
            let data = std::fs::read(path).unwrap();
            let staged = crate::models::load_gltf_staged_from_source_path(&data, path).unwrap();
            let slots: Vec<u32> = (staged.textures.iter())
                .map(|texture| texture.register(&mut eng.renderer))
                .collect();
            let mut model = staged.model;
            remap_textures(&mut model, &slots);
            eng.models.models.alloc(model)
        }
    }
}

#[test]
fn a_cap_drops_the_top_levels_of_a_models_blocks_however_it_is_loaded() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skipped: no non-CPU GPU adapter");
        return;
    };
    let Some(format) = four_by_four(&eng) else {
        return;
    };
    let dir = scratch("ktx2_cap");
    let colour = blocks(format, 1024, 512, 11, 1);
    let normal = blocks(format, 256, 256, 9, 2);
    let images = [&colour, &normal].map(|i| (Ok(i.to_ktx2().unwrap()), "image/ktx2", ""));
    let path = write_model(&dir, "model.glb", &images, &[COLOUR]);
    // cap, the colour map's first level, the normal map's
    for (cap, first, second) in [(0, 0, 0), (4096, 0, 0), (256, 2, 0), (128, 3, 1)] {
        set_max_model_texture_size(cap);
        for way in [Way::Sync, Way::Async, Way::Staged] {
            let handle = load(&mut eng, way, &path);
            let what = format!("{way:?}, cap {cap}");
            assert_from_level(&map_of(&eng, handle, false), &colour, first, &what);
            assert_from_level(&map_of(&eng, handle, true), &normal, second, &what);
            // the next load reads the file again
            eng.models.unload_model(handle);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_short_chain_keeps_its_last_level_and_a_base_stays_whole_blocks() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skipped: no non-CPU GPU adapter");
        return;
    };
    let Some(format) = four_by_four(&eng) else {
        return;
    };
    let dir = scratch("ktx2_cap_edges");
    // (image, cap, the level kept)
    let mut cases = vec![
        (blocks(format, 512, 512, 2, 3), 64, 1),
        (blocks(format, 512, 512, 1, 4), 64, 0),
        // 600x360, 300x180, 150x90: the last is not whole blocks
        (blocks(format, 600, 360, 10, 5), 200, 1),
        (blocks(format, 64, 16, 7, 6), 8, 2),
        (blocks(format, 64, 64, 7, 7), 1, 4),
    ];
    if block_format_supported(eng.renderer.device_features(), ASTC_6X6) {
        cases.push((blocks(ASTC_6X6, 768, 768, 10, 8), 192, 2));
    }
    for (index, (image, cap, level)) in cases.iter().enumerate() {
        let images = [(Ok(image.to_ktx2().unwrap()), "image/ktx2", "")];
        let path = write_model(&dir, &format!("{index}.glb"), &images, &[ONE]);
        set_max_model_texture_size(*cap);
        for way in [Way::Sync, Way::Async, Way::Staged] {
            let handle = load(&mut eng, way, &path);
            let what = format!("{way:?}, {}x{} cap {cap}", image.width, image.height);
            assert_from_level(&map_of(&eng, handle, false), image, *level, &what);
            eng.models.unload_model(handle);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_shared_texture_is_shared_under_the_same_cap_only() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skipped: no non-CPU GPU adapter");
        return;
    };
    let Some(format) = four_by_four(&eng) else {
        return;
    };
    let dir = scratch("ktx2_cap_shared");
    let image = blocks(format, 512, 512, 10, 9);
    let paths = ["a", "b", "c", "d", "e"].map(|name| {
        let images = [(Ok(image.to_ktx2().unwrap()), "image/ktx2", H0)];
        write_model(&dir, &format!("{name}.glb"), &images, &[ONE])
    });
    let slot =
        |eng: &EngineState, handle: f64| eng.models.get(handle).unwrap().meshes[0].texture_idx;
    set_max_model_texture_size(128);
    let a = load(&mut eng, Way::Sync, &paths[0]);
    let b = load(&mut eng, Way::Async, &paths[1]);
    assert_eq!(slot(&eng, a), slot(&eng, b), "one cap, one texture");
    set_max_model_texture_size(0);
    let c = load(&mut eng, Way::Async, &paths[2]);
    let d = load(&mut eng, Way::Sync, &paths[3]);
    assert_eq!(slot(&eng, c), slot(&eng, d));
    assert_from_level(&map_of(&eng, a, false), &image, 2, "loaded under the cap");
    assert_from_level(&map_of(&eng, c, false), &image, 0, "loaded after it");
    // the cap that counts is the one in force when the load is asked
    set_max_model_texture_size(256);
    let e = request(&mut eng, &paths[4]);
    set_max_model_texture_size(0);
    wait(&mut eng, e);
    assert_from_level(
        &map_of(&eng, e, false),
        &image,
        1,
        "asked under a cap of 256",
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn streaming_never_brings_in_a_level_above_the_cap() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skipped: no non-CPU GPU adapter");
        return;
    };
    let Some(format) = four_by_four(&eng) else {
        return;
    };
    let dir = scratch("ktx2_cap_stream");
    let image = blocks(format, 2048, 1024, 12, 10);
    let images = [(Ok(image.to_ktx2().unwrap()), "image/ktx2", "")];
    let path = write_model(&dir, "model.glb", &images, &[ONE]);
    eng.renderer.set_texture_streaming(256.0);
    let from = |level: usize| -> u64 { image.levels[level..].iter().map(|l| l.len() as u64).sum() };
    // cap, the first level in at once, the first level it can be raised to
    for (cap, small, whole) in [(0, 3, 0), (512, 3, 2), (128, 4, 4)] {
        set_max_model_texture_size(cap);
        for way in [Way::Sync, Way::Async] {
            let what = format!("{way:?}, cap {cap}");
            let handle = load(&mut eng, way, &path);
            let slots =
                crate::renderer::texture_raise::streamed_slots_of(eng.models.get(handle).unwrap());
            assert_from_level(&map_of(&eng, handle, false), &image, small, &what);
            if small != whole {
                let bytes = (from(small as usize), from(whole as usize));
                assert_eq!(eng.renderer.texture_streaming_bytes(), bytes, "{what}");
            }
            eng.renderer
                .raise_model_textures(handle.to_bits(), slots.clone(), 0);
            let started = std::time::Instant::now();
            while !eng.renderer.model_textures_ready(handle.to_bits()) {
                assert!(started.elapsed().as_secs() < 30, "the raise ends");
                eng.renderer.texture_streaming_tick();
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            assert_from_level(&map_of(&eng, handle, false), &image, whole, &what);
            // asked for its whole chain by name, as the test driver does
            eng.renderer.set_texture_resident_level(slots[0], 0);
            assert_from_level(&map_of(&eng, handle, false), &image, whole, &what);
            eng.renderer.release_model_textures(handle.to_bits());
            eng.models.unload_model(handle);
            eng.renderer.release_model_texture(slots[0]);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

const SAMPLES: &str = r#"
@group(0) @binding(0) var map: texture_2d<f32>;
@group(0) @binding(1) var linear_repeat: sampler;
@group(0) @binding(2) var<storage, read_write> found: array<vec4<f32>>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let uv = (vec2<f32>(id.xy) + 0.37) / 128.0 * 1.5;
  let lod = f32((id.x + id.y * 3u) % 8u) * 0.5 + FIRST;
  found[id.y * 128u + id.x] = textureSampleLevel(map, linear_repeat, uv, lod);
}
"#;

/// 128 x 128 trilinear samples of the texture in `slot`, from level `first` down.
fn sampled(eng: &EngineState, slot: u32, first: u32) -> Vec<[f32; 4]> {
    let (device, queue) = (&eng.renderer.device, &eng.renderer.queue);
    let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
        label: Some("ktx2 cap"),
        source: gpu::ShaderSource::Wgsl(SAMPLES.replace("FIRST", &format!("{first}.0")).into()),
    });
    let pipeline = device.create_compute_pipeline(&gpu::ComputePipelineDescriptor {
        label: Some("ktx2 cap"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let view = eng
        .renderer
        .get_texture_ref(slot as usize)
        .unwrap()
        .create_view(&Default::default());
    let sampler = device.create_sampler(&gpu::SamplerDescriptor {
        address_mode_u: gpu::AddressMode::Repeat,
        address_mode_v: gpu::AddressMode::Repeat,
        mag_filter: gpu::FilterMode::Linear,
        min_filter: gpu::FilterMode::Linear,
        mipmap_filter: gpu::MipmapFilterMode::Linear,
        ..Default::default()
    });
    let size = 128 * 128 * 16;
    let buffer = |usage| {
        device.create_buffer(&gpu::BufferDescriptor {
            label: Some("ktx2 cap"),
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let found = buffer(gpu::BufferUsages::STORAGE | gpu::BufferUsages::COPY_SRC);
    let readback = buffer(gpu::BufferUsages::COPY_DST | gpu::BufferUsages::MAP_READ);
    let resources = [
        gpu::BindingResource::TextureView(&view),
        gpu::BindingResource::Sampler(&sampler),
        found.as_entire_binding(),
    ];
    let entries: Vec<gpu::BindGroupEntry> = (0..)
        .zip(resources)
        .map(|(binding, resource)| gpu::BindGroupEntry { binding, resource })
        .collect();
    let group = device.create_bind_group(&gpu::BindGroupDescriptor {
        label: Some("ktx2 cap"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let mut encoder = device.create_command_encoder(&gpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = encoder.begin_compute_pass(&gpu::ComputePassDescriptor {
            label: Some("ktx2 cap"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(16, 16, 1);
    }
    encoder.copy_buffer_to_buffer(&found, 0, &readback, 0, size);
    queue.submit(Some(encoder.finish()));
    let (send, receive) = std::sync::mpsc::channel();
    readback
        .slice(..)
        .map_async(gpu::MapMode::Read, move |result| {
            let _ = send.send(result);
        });
    let _ = device.poll(gpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    receive.recv().expect("the callback").expect("mapped");
    let bytes = readback.slice(..).get_mapped_range().to_vec();
    bytemuck::pod_collect_to_vec(&bytes)
}

/// The picture: the capped texture against the same levels of the whole one.
#[test]
fn a_capped_texture_samples_like_the_lower_levels_of_the_whole_one() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skipped: no non-CPU GPU adapter");
        return;
    };
    let dir = scratch("ktx2_cap_picture");
    for format in [BlockFormat::Bc7, ASTC_4X4] {
        if !block_format_supported(eng.renderer.device_features(), format) {
            eprintln!("skipped: the device does not sample {format:?}");
            continue;
        }
        let image = blocks(format, 1024, 512, 11, 11);
        let images = [(Ok(image.to_ktx2().unwrap()), "image/ktx2", "")];
        let path = write_model(&dir, "model.glb", &images, &[ONE]);
        let mut at = |cap: u32, first: u32| {
            set_max_model_texture_size(cap);
            let handle = load_sync(&mut eng, &path);
            let slot = eng.models.get(handle).unwrap().meshes[0].texture_idx;
            let found = sampled(&eng, slot.unwrap(), first);
            eng.models.unload_model(handle);
            found
        };
        let (capped, lower, top) = (at(256, 0), at(0, 2), at(0, 0));
        let off = |a: &[[f32; 4]], b: &[[f32; 4]]| {
            (a.iter().flatten().zip(b.iter().flatten()))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max)
        };
        let (same, other) = (off(&capped, &lower), off(&capped, &top));
        println!("ktx2 cap: {format:?}: off by {same} from level 2, {other} from level 0");
        assert!(same <= 1.0 / 255.0, "{format:?}: off by {same}");
        assert!(
            other > 0.2,
            "{format:?}: the levels differ, so this can fail"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
