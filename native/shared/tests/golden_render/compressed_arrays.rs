//! A cooked texture array against the same colours as RGBA8, sampled by a material: every layer, every
//! mip and every block in its place, in both block families, as sRGB colour and as linear data.
//!
//! The blocks are written by hand, each of one colour that its format holds exactly, so the two
//! pictures are the same up to the decoder's rounding. What an encoder loses on a real map is
//! `bloom-cook texture-array`'s report.
use super::*;
use bloom_shared::compressed_texture::{BlockFormat, CompressedArray};
use bloom_shared::renderer::material_pipeline::{Bucket, FragmentProfile};
#[cfg(target_arch = "wasm32")]
use bloom_web_test_macro::test;

/// What the golden tests' device has of these, it is asked for (`tools/web_goldens.py` asks the
/// browser for the same two).
pub const BLOCK_FEATURES: gpu::Features =
    gpu::Features::TEXTURE_COMPRESSION_BC.union(gpu::Features::TEXTURE_COMPRESSION_ASTC);

const WIDTH: u32 = 16;
const HEIGHT: u32 = 8;
const LAYERS: u32 = 3;
const LEVELS: u32 = 5;
const HANDLE: u64 = 0x7AA5_5005;

/// A row of cells per layer and a column per level. The first array is the cooked one, the second
/// has an RGBA8 layer for every layer of every level; the draw's tint says which to show. An array
/// that was decoded lacks the largest level: its first column shows the next one, in both pictures.
const CELLS: &str = r#"
#include "material_abi.wgsl"
struct Corner {
  @builtin(position) clip: vec4<f32>,
  @location(0) at: vec2<f32>,
};
@vertex
fn vs_main(in: VertexInput) -> Corner {
  var out: Corner;
  let side = sign(in.position.xy);
  out.clip = vec4<f32>(side, 0.5, 1.0);
  out.at = side * 0.5 + 0.5;
  return out;
}
@fragment
fn fs_main(in: Corner) -> TranslucentOut {
  let cell = in.at * vec2<f32>(5.0, 3.0);
  let layer = min(i32(cell.y), 2);
  let dropped = 5 - i32(textureNumLevels(albedo_array));
  let level = max(min(i32(cell.x), 4), dropped);
  // The middles of the largest level's 4x2 blocks.
  let uv = (floor(fract(cell) * vec2<f32>(4.0, 2.0)) + 0.5) / vec2<f32>(4.0, 2.0);
  let cooked = textureSampleLevel(albedo_array, albedo_array_samp, uv, layer, f32(level - dropped));
  let plain = textureSampleLevel(normal_array, albedo_array_samp, uv, level * 3 + layer, 0.0);
  var out: TranslucentOut;
  out.hdr = vec4<f32>(select(cooked.rgb, plain.rgb, draw.model_tint.x > 0.5), 1.0);
  return out;
}
"#;

/// The colour of one block. Odd, because that is what BC7 holds exactly beside an alpha of 255.
fn color(level: u32, layer: u32, x: u32, y: u32) -> [u8; 4] {
    let odd = |value: u32| (value % 256) as u8 | 1;
    [
        odd(40 + level * 45),
        odd(30 + layer * 90),
        odd(20 + x * 55 + y * 25),
        255,
    ]
}

fn block(format: BlockFormat, color: [u8; 4]) -> Vec<u8> {
    match format {
        // Mode 6: two equal endpoints, 7 bits a channel, with a lowest bit of 1 that all share.
        BlockFormat::Bc7 => {
            let mut bits = 1u128 << 6;
            for (channel, value) in color.into_iter().enumerate() {
                for end in 0..2 {
                    bits |= u128::from(value >> 1) << (7 + channel * 14 + end * 7);
                }
            }
            bits |= 0b11u128 << 63;
            bits.to_le_bytes().to_vec()
        }
        // A void extent: one colour, 16 bits a channel.
        BlockFormat::Astc { .. } => {
            let head = [0xFC, 0xFD, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF];
            let colour = color.into_iter().flat_map(|value| [value, value]);
            head.into_iter().chain(colour).collect()
        }
    }
}

fn cooked(format: BlockFormat, srgb: bool) -> Vec<u8> {
    let blocks_of = |level: u32| {
        let columns = (WIDTH >> level).max(1).div_ceil(4);
        let rows = (HEIGHT >> level).max(1).div_ceil(4);
        (0..LAYERS * rows * columns)
            .flat_map(|at| {
                let (layer, at) = (at / (rows * columns), at % (rows * columns));
                block(format, color(level, layer, at % columns, at / columns))
            })
            .collect()
    };
    CompressedArray {
        format,
        width: WIDTH,
        height: HEIGHT,
        srgb,
        layers: LAYERS,
        levels: (0..LEVELS).map(blocks_of).collect(),
    }
    .to_ktx2()
    .expect("serialises")
}

/// Every layer of every level, enlarged to the largest level's size, as a layer of its own.
fn plain() -> Vec<Vec<u8>> {
    (0..LEVELS * LAYERS)
        .map(|index| {
            let (level, layer) = (index / LAYERS, index % LAYERS);
            (0..WIDTH * HEIGHT)
                .flat_map(|at| {
                    let (x, y) = (at % WIDTH, at / WIDTH);
                    color(level, layer, (x >> level) / 4, (y >> level) / 4)
                })
                .collect()
        })
        .collect()
}

#[test]
fn a_cooked_texture_array_draws_as_the_rgba8_one() {
    let Some(mut eng) = try_engine() else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    // One exposure for every picture, or the later ones would differ by the adaptation.
    eng.renderer.set_manual_exposure(1.0);
    let cube = eng.models.gen_mesh_cube(1.0, 1.0, 1.0);
    let mesh = (*eng.models.get(cube).unwrap().meshes[0]).clone();
    assert!(eng.renderer.cache_model_if_static(HANDLE, &[mesh]));
    let material = eng
        .renderer
        .compile_material_with_options(
            CELLS,
            FragmentProfile::Translucent,
            Bucket::Transparent,
            false,
            false,
        )
        .expect("material compiles");
    let plain = self::plain();
    let layers: Vec<(&[u8], u32, u32)> = plain
        .iter()
        .map(|texels| (&texels[..], WIDTH, HEIGHT))
        .collect();
    let astc = BlockFormat::Astc {
        width: 4,
        height: 4,
    };
    for (family, format) in [("bc7", BlockFormat::Bc7), ("astc 4x4", astc)] {
        for srgb in [true, false] {
            let file = cooked(format, srgb);
            let (array, note) = eng.renderer.load_texture_array("cells", &file);
            assert_ne!(array, 0, "{note:?}");
            let code = if srgb { 0 } else { 1 };
            let reference = eng.renderer.create_texture_array_ex(&layers, code, 1);
            assert_ne!(reference, 0);
            eng.renderer.set_material_texture_array(material, 0, array);
            eng.renderer
                .set_material_texture_array(material, 1, reference);
            let mut picture = |show_plain: f32| {
                render(&mut eng, 2, |eng| {
                    let r = &mut eng.renderer;
                    r.set_clear_color(0.0, 0.0, 0.0, 255.0);
                    r.begin_mode_3d(0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 45.0, 0.0);
                    let tint = [show_plain, 0.0, 0.0, 1.0];
                    r.submit_material_draw(material, HANDLE, 0, [0.0; 3], 1.0, tint);
                })
                .2
            };
            let (from_blocks, from_plain) = (picture(0.0), picture(1.0));
            let how = if note.is_some() { "decoded" } else { "sampled" };
            let worst = from_blocks
                .iter()
                .zip(&from_plain)
                .map(|(a, b)| a.abs_diff(*b))
                .max()
                .unwrap_or(0);
            let colors: std::collections::HashSet<&[u8]> = from_plain.chunks_exact(4).collect();
            println!(
                "cooked array {family}, srgb {srgb}: {how}, off by {worst} at most, {} colours",
                colors.len()
            );
            assert!(colors.len() >= 20, "too little to see: {}", colors.len());
            assert!(worst <= 2, "{family}, srgb {srgb}: off by {worst}");
        }
    }
}
