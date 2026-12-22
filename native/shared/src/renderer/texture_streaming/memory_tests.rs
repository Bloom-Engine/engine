//! The game's texture budget and what counts in it. On the GPU; skipped without BC textures.
//!
//! What the backend counts is the whole process's, so here the tests say what it is
//! (`count_textures`), and `texture_memory` goes by what the engine has names for.

use super::draws_tests::{at, model, renderer, settle, square, texture, MODEL};
use super::memory::{Live, TextureMemory};
use crate::renderer::fabric_layer::{FabricDesc, FabricMaps};
use crate::renderer::Renderer;

const MIB: u64 = 1 << 20;
/// 2048 texels of BC7, whole and from the 256 and the 128 texel level down (draws_tests.rs).
const WHOLE: u64 = 5_592_432;
const FROM_256: u64 = 87_408;
const FROM_128: u64 = 21_872;
/// `n` x `n` texels of RGBA8 with every level, for a power of two.
const fn rgba8(n: u64) -> u64 {
    (4 * n * n - 1) / 3 * 4
}

const BLOCKS: usize = 0;
const UNCOMPRESSED: usize = 1;
const ARRAYS: usize = 2;
const FABRICS: usize = 3;
const IMPOSTERS: usize = 4;
const IMAGES: usize = 5;
const ENVIRONMENT: usize = 6;

/// An image of the game's, without content.
fn image(r: &mut Renderer, n: u32) -> u32 {
    r.register_texture(n, n, &vec![128; (n * n * 4) as usize])
}

/// The smallest imposter there is: 3x3 views of 8 texels, 9 x (64 + 16 + 4 + 1) texels of 10 bytes.
const IMPOSTER: u64 = 7650;
fn imposter(r: &mut Renderer) -> u32 {
    let mut bytes = b"BIMP\x01Y+XZ\x00s8r8d2".to_vec();
    for word in [3u32, 8, 0] {
        bytes.extend(word.to_le_bytes());
    }
    // cutoff, centre, radius
    for value in [0.5f32, 0.0, 0.0, 0.0, 1.0] {
        bytes.extend(value.to_le_bytes());
    }
    bytes.resize(80 + IMPOSTER as usize, 0);
    let id = r.load_imposter(&bytes);
    assert_ne!(id, 0, "the imposter is made");
    id
}

fn fabric(r: &mut Renderer) {
    let desc = FabricDesc {
        tile_m: 0.04,
        yarns: [8, 8],
        weave_repeat: [2, 2],
        range: [1.0; 3],
        sheen: [0.5; 3],
        sheen_roughness: 0.5,
        sheen_fit: Some([[0.5; 3]; 8]),
    };
    let texels = vec![128u8; 64 * 64 * 4];
    let maps = FabricMaps {
        size: 64,
        colour: &texels,
        packed: &texels,
        normal: &texels,
    };
    assert_eq!(r.register_fabric("counted", &desc, &maps), Ok(()));
}

/// The budget that leaves `share` bytes to stream in, with what can't stream now.
fn budget_for(r: &mut Renderer, share: u64) -> f64 {
    let fixed = r.texture_memory().fixed;
    (fixed + 32 * MIB + share) as f64 / MIB as f64
}

#[test]
fn each_texture_counts_for_what_it_is() {
    let Some(mut r) = renderer() else { return };
    let start = r.texture_memory();
    assert!(start.owners[ENVIRONMENT] > 0, "the sky's tables");
    assert_eq!(start.total, start.fixed + start.streamed);
    assert_eq!(start.budget, 0);

    // what `make` adds: to one owner only, and to what can't stream
    let mut last = start;
    let mut adds = |r: &mut Renderer, owner: usize, bytes: u64, what: &str| {
        let now = r.texture_memory();
        let mut expected = last.owners;
        expected[owner] += bytes;
        assert_eq!(now.owners, expected, "{what}");
        assert_eq!(now.fixed, last.fixed + bytes, "{what}");
        assert_eq!(now.streamed, last.streamed, "{what}");
        last = now;
    };
    image(&mut r, 64);
    adds(&mut r, IMAGES, rgba8(64), "an image");
    let slot = image(&mut r, 32);
    r.note_model_textures(&[slot]);
    adds(&mut r, UNCOMPRESSED, rgba8(32), "a model's PNG");
    r.set_texture_streaming(0.0);
    let whole = texture(&mut r, "owner_blocks");
    r.note_model_textures(&[whole.slot]);
    adds(&mut r, BLOCKS, WHOLE, "a model's whole KTX2");
    let layer = [200u8; 64];
    let array = r.create_texture_array(&[(&layer, 4, 4), (&layer, 4, 4)]);
    assert_ne!(array, 0);
    adds(&mut r, ARRAYS, 2 * 64, "an array of two layers");
    fabric(&mut r);
    adds(&mut r, FABRICS, 3 * rgba8(64), "a fabric's three maps");
    let id = imposter(&mut r);
    adds(&mut r, IMPOSTERS, IMPOSTER, "an imposter");

    // beside the budget
    r.create_render_texture(64, 64);
    adds(&mut r, IMAGES, 0, "a render texture");

    // and streamed ones by their levels in place
    r.set_texture_streaming(256.0);
    let streamed = texture(&mut r, "owner_streamed");
    let now = r.texture_memory();
    assert_eq!((now.streamed, now.whole), (FROM_256, WHOLE));
    assert_eq!(now.fixed, last.fixed);

    r.unload_imposter(id);
    r.unload_texture(whole.slot);
    r.unload_texture(streamed.slot);
    let after = r.texture_memory();
    assert_eq!(after.owners[IMPOSTERS], 0);
    assert_eq!(after.owners[BLOCKS], 0);
    assert_eq!(after.streamed, 0);
}

#[test]
fn what_is_loaded_and_unloaded_leaves_nothing() {
    let Some(mut r) = renderer() else { return };
    r.set_texture_budget(1024.0);
    let before = r.texture_memory();
    for _ in 0..50 {
        let plain = image(&mut r, 16);
        let streamed = texture(&mut r, "fifty");
        r.note_model_textures(&[plain, streamed.slot]);
        let id = imposter(&mut r);
        assert!(r.texture_memory().total > before.total);
        r.unload_texture(plain);
        r.unload_texture(streamed.slot);
        r.unload_imposter(id);
    }
    assert_eq!(r.texture_memory(), before);
}

/// What the backend counts above the named is `other`; the levels being exchanged are not, and the
/// render targets are beside it.
#[test]
fn the_bytes_without_a_name_do_not_follow_a_swap() {
    let Some(mut r) = renderer() else { return };
    let count = |r: &mut Renderer, pictures: u64| -> TextureMemory {
        let live = Live {
            pictures,
            targets: 500 * MIB,
        };
        r.count_textures(Some(live));
        r.texture_streaming.memory_figures()
    };
    let named = r.texture_memory().fixed;
    let first = count(&mut r, named + 100 * MIB);
    let other = first.other.expect("the backend counts");
    // (of the named, those a pass drew into are among the backend's targets)
    assert!(other >= 100 * MIB, "{other}");
    assert_eq!(first.fixed, named + other);
    let targets = first.render_targets.expect("the backend counts");
    assert_eq!(500 * MIB - targets, other - 100 * MIB);
    let swap = count(&mut r, named + 164 * MIB);
    assert_eq!(swap.other, Some(other), "one count higher");
    for _ in 0..4 {
        count(&mut r, named + 164 * MIB);
    }
    let stays = count(&mut r, named + 164 * MIB);
    assert_eq!(stays.other, Some(other + 64 * MIB), "it stays higher");
}

#[test]
fn a_texture_that_can_not_stream_takes_from_those_that_do() {
    let Some(mut r) = renderer() else { return };
    // 2.4 texels a pixel at 0.3 m: level 0 is wanted
    let mut near = |r: &mut Renderer| r.draw_model_cached(MODEL, [0., 0., -0.3], 1.0, [1.0; 4]);
    let budget = budget_for(&mut r, 6 * MIB);
    assert!(r.set_texture_budget(budget));
    assert!(r.texture_streaming_on(), "the budget turns streaming on");
    let t = texture(&mut r, "share");
    assert_eq!(r.texture_streaming_bytes().0, FROM_128, "a small budget");
    assert!(r.cache_model_data(MODEL, &model(square(t.slot, false))));
    assert_eq!(settle(&mut r, t.slot, &mut near), 0, "it fits whole");
    let alone = r.texture_memory();
    assert_eq!((alone.over, alone.short, alone.blur_scene), (0, 0, 0));
    assert!(alone.total <= alone.budget);

    // 5.3 MB that can't stream leave 0.7 of the 6: room for level 2
    let plain = image(&mut r, 1024);
    assert_eq!(settle(&mut r, t.slot, &mut near), 2, "beside the image");
    let beside = r.texture_memory();
    assert_eq!(beside.share, alone.share - rgba8(1024));
    assert!(beside.streamed <= beside.share);
    assert!(beside.total <= beside.budget);
    assert_eq!(beside.wanted, WHOLE);
    assert_eq!(beside.short, WHOLE - beside.streamed);
    assert_eq!((beside.short_textures, beside.blur_scene), (1, 2));

    r.unload_texture(plain);
    let sharp = (0..200).any(|_| settle(&mut r, t.slot, &mut near) == 0);
    assert!(sharp, "the room is used again");
}

#[test]
fn a_budget_that_can_not_be_met_leaves_the_small_levels() {
    let Some(mut r) = renderer() else { return };
    image(&mut r, 1024);
    assert!(r.set_texture_budget(1.0));
    let t = texture(&mut r, "over");
    assert!(r.cache_model_data(MODEL, &model(square(t.slot, false))));
    let level = settle(&mut r, t.slot, &mut |r| {
        r.draw_model_cached(MODEL, [0., 0., -0.3], 1.0, [1.0; 4])
    });
    assert_eq!(level, 4, "its 128 texel level");
    let now = r.texture_memory();
    assert_eq!((now.streamed, now.share), (FROM_128, FROM_128));
    assert_eq!(now.over, now.fixed + FROM_128 - MIB);
    // 4 levels off already puts the one texture at its floor: the ladder needs no further step
    assert_eq!(now.blur_scene, 4);
}

/// Without a budget, and with one taken away again, everything is as it was before there was one.
#[test]
fn without_a_budget_what_can_not_stream_changes_nothing() {
    let Some(mut r) = renderer() else { return };
    let mut near = |r: &mut Renderer| r.draw_model_cached(MODEL, [0., 0., -0.3], 1.0, [1.0; 4]);
    r.set_texture_streaming(8.0);
    assert_eq!(r.streamed_texture_limit(), 8 * MIB);
    let t = texture(&mut r, "unsaid");
    assert_eq!(r.texture_streaming_bytes().0, FROM_256, "the floor it had");
    assert!(r.cache_model_data(MODEL, &model(square(t.slot, false))));
    image(&mut r, 2048);
    assert_eq!(settle(&mut r, t.slot, &mut near), 0);
    assert_eq!(r.streamed_texture_limit(), 8 * MIB);
    let now = r.texture_memory();
    assert_eq!((now.budget, now.share, now.over), (0, 0, 0));
    assert_eq!(now.streamed, WHOLE);

    for not_one in [-2.0, -0.5, f64::NAN] {
        assert!(!r.set_texture_budget(not_one));
    }
    assert_eq!(r.streamed_texture_limit(), 8 * MIB);
    // the smaller of the two counts
    assert!(r.set_texture_budget(4096.0));
    assert_eq!(r.streamed_texture_limit(), 8 * MIB);
    assert!(r.set_texture_budget(0.0));
    assert_eq!(r.streamed_texture_limit(), 8 * MIB);
}

#[test]
fn a_game_that_turned_streaming_off_keeps_it_off() {
    let Some(mut r) = renderer() else { return };
    r.set_texture_streaming(0.0);
    assert!(r.set_texture_budget(1024.0));
    assert!(!r.texture_streaming_on());
    let t = texture(&mut r, "off");
    r.note_model_textures(&[t.slot]);
    let now = r.texture_memory();
    assert_eq!((now.streamed, now.owners[BLOCKS]), (0, WHOLE));
}

/// The numbers `getTextureMemory` reads are those of the last count, which 0 makes.
#[test]
fn the_figures_are_read_by_number() {
    let Some(mut r) = renderer() else { return };
    r.set_texture_budget(1024.0);
    assert_eq!(r.texture_memory_figure(0), 1024.0);
    let images = r.texture_memory_figure(6 + IMAGES as u32);
    image(&mut r, 1024);
    assert_eq!(r.texture_memory_figure(6 + IMAGES as u32), images);
    r.texture_memory_figure(0);
    let more = r.texture_memory_figure(6 + IMAGES as u32) - images;
    assert_eq!(more, rgba8(1024) as f64 / MIB as f64);
    assert_eq!(r.texture_memory_figure(13), -1.0, "not counted here");
    assert!((0..24).all(|what| r.texture_memory_figure(what).is_finite()));
    assert_eq!(r.texture_memory_figure(24), -1.0);
}

/// The log names the largest texture that can't stream.
#[test]
fn the_line_names_the_largest() {
    let Some(mut r) = renderer() else { return };
    let slot = image(&mut r, 2048);
    r.note_model_texture(slot, Some(std::path::Path::new("some/where/rock.glb")));
    let line = r.texture_memory_line();
    let largest =
        "largest that don't stream: 21 2048x2048 Rgba8Unorm (model uncompressed of rock.glb)";
    assert!(line.contains(largest), "{line}");
    assert!(line.contains("no budget"), "{line}");
}

/// A budget for the whole texture: memory short halves the streamed part within the frames it takes
/// to read a level, and when it is over the texture is whole again.
#[test]
fn short_memory_takes_from_the_streamed_textures_and_gives_it_back() {
    use crate::app_services::memory_warning::MemoryPressure::{Critical, Normal};
    let Some(mut r) = renderer() else { return };
    let share = 7 * MIB;
    let budget = budget_for(&mut r, share);
    assert!(r.set_texture_budget(budget));
    let t = texture(&mut r, "pressure");
    assert!(r.cache_model_data(MODEL, &model(square(t.slot, false))));
    let mut near = |r: &mut Renderer| r.draw_model_cached_transform(MODEL, at(-0.1), [1.0; 4]);
    assert_eq!(settle(&mut r, t.slot, &mut near), 0);
    assert_eq!(r.texture_memory().share, share);

    r.texture_streaming.note_pressure(Critical, 0.0, false);
    assert_eq!(settle(&mut r, t.slot, &mut near), 1);
    let now = r.texture_memory();
    assert_eq!(now.share, share / 2);
    assert!(now.streamed <= share / 2);
    assert_eq!(now.over, 0, "the budget itself is met");

    for second in 1..=30 {
        let streaming = &mut r.texture_streaming;
        streaming.note_pressure(Normal, f64::from(second), false);
        assert_eq!(streaming.memory.pressed(), second < 30);
    }
    // a sharper step is taken after 60 calm ticks
    let whole = (0..20).any(|_| settle(&mut r, t.slot, &mut near) == 0);
    assert!(whole && r.textures_settled());
    assert_eq!(r.texture_memory().share, share);
}

/// The cut is of what is in use, taken as 128 MB when it is less, and not of a far larger share.
#[test]
fn short_memory_cuts_from_what_is_in_use_and_not_from_an_unused_share() {
    use crate::app_services::memory_warning::MemoryPressure::{Critical, Normal, Warning};
    let Some(mut r) = renderer() else { return };
    let budget = budget_for(&mut r, 1024 * MIB);
    assert!(r.set_texture_budget(budget));
    texture(&mut r, "unused");
    assert_eq!(r.texture_memory().share, 1024 * MIB);
    r.texture_streaming.note_pressure(Warning, 0.0, false);
    assert_eq!(r.streamed_texture_limit(), 96 * MIB);
    r.texture_streaming.note_pressure(Critical, 1.0, false);
    assert_eq!(r.streamed_texture_limit(), 64 * MIB);
    for second in 2..60 {
        let now = f64::from(second);
        r.texture_streaming.note_pressure(Normal, now, false);
    }
    assert!(!r.texture_streaming.memory.pressed());
    assert_eq!(r.streamed_texture_limit(), 1024 * MIB);
}

/// Without a budget a warning changes nothing.
#[test]
fn short_memory_leaves_a_game_without_a_budget_alone() {
    use crate::app_services::memory_warning::MemoryPressure::Critical;
    let Some(mut r) = renderer() else { return };
    r.set_texture_streaming(7.0);
    r.texture_streaming.note_pressure(Critical, 0.0, false);
    assert_eq!(r.streamed_texture_limit(), 7 * MIB);
}

/// The device's budget is in the table; the tests' systems all are.
#[test]
fn the_devices_own_budget_can_be_asked_for() {
    let Some(mut r) = renderer() else { return };
    let auto = crate::device_class::auto_texture_budget().expect("a number for this system");
    assert!(r.set_texture_budget(-1.0));
    assert_eq!(r.texture_memory_figure(0), f64::from(auto));
    assert!(!r.set_texture_budget(-2.0));
    assert_eq!(r.texture_memory_figure(0), f64::from(auto));
}
