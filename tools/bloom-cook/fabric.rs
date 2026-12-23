//! `fabric`: a tiling fabric (`registerFabric`'s six images) cooked for `registerCookedFabric`, one
//! file per block family: `<out>.bc.fabric` and `<out>.astc.fabric`.
//!
//! The levels are the engine's own: `build_fabric` is what `registerFabric` runs at start, called
//! here on the same decoded images. Every level is compressed from its RGBA8 texels, none from
//! blocks. The file also holds what the engine works out of the whole maps, so that a start reads
//! it and uploads.

use crate::geometry_cook::write_atomically;
use crate::texture_array::{decode, encode_square, Quality, ASTC, BC7};
use bloom_shared::compressed_texture::BlockFormat;
use bloom_shared::renderer::fabric_layer::{
    build_fabric, BuiltFabric, CookedFabric, CookedMap, FabricDesc, FabricFiles, MapFormat,
};
use std::borrow::Cow;
use std::path::PathBuf;

/// The maps by the names `--raw` takes, in the file's order.
const MAPS: [&str; 3] = ["colour", "packed", "normal"];

/// What stays RGBA8 unless `--raw` says otherwise: the normals. Two slopes and two spreads that
/// have little to do with each other share a block badly: at 0.78 m under a raking light the weave
/// lost up to an eighth of its contrast, and pixels moved by up to 54 of 255 (BC7 and ASTC 4x4
/// alike). Colour and packed blocks move no pixel visibly (docs/cooked-asset-store.md).
const RAW_BY_DEFAULT: [bool; 3] = [false, false, true];

struct Options {
    desc: FabricDesc,
    /// Which maps stay RGBA8.
    raw: [bool; 3],
    families: Vec<BlockFormat>,
    quality: Quality,
}

fn numbers<const N: usize>(flag: &str, text: &str) -> Result<[f64; N], String> {
    let values: Vec<f64> = text
        .split(',')
        .map(|v| v.trim().parse::<f64>())
        .collect::<Result<_, _>>()
        .map_err(|_| format!("{flag} {text:?}: not numbers"))?;
    values
        .try_into()
        .map_err(|_| format!("{flag} {text:?}: {N} numbers, comma between"))
}

fn parse(args: &[String]) -> Result<Options, String> {
    let (mut tile, mut yarns, mut repeat, mut sheen) = (None, None, None, None);
    let mut raw = RAW_BY_DEFAULT;
    let mut families = vec![BC7, ASTC];
    let mut quality = Quality::named("thorough").expect("a name of the list");
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| format!("{flag} needs a value, or is not a fabric flag"))?;
        match flag.as_str() {
            "--tile" => tile = Some(numbers::<1>(flag, value)?[0]),
            "--yarns" => yarns = Some(numbers::<2>(flag, value)?),
            "--repeat" => repeat = Some(numbers::<2>(flag, value)?),
            "--sheen" => sheen = Some(numbers::<4>(flag, value)?),
            "--raw" => {
                raw = [false; 3];
                for name in value.split(',').filter(|name| *name != "none") {
                    let map = MAPS.iter().position(|map| *map == name);
                    raw[map.ok_or_else(|| format!("--raw {name:?}: {}", MAPS.join(", ")))?] = true;
                }
            }
            "--family" => {
                families = value
                    .split(',')
                    .map(|name| match name {
                        "bc" => Ok(BC7),
                        "astc" => Ok(ASTC),
                        other => Err(format!("unknown --family {other:?}: bc, astc")),
                    })
                    .collect::<Result<_, _>>()?;
            }
            "--quality" => {
                quality =
                    Quality::named(value).ok_or_else(|| format!("unknown --quality {value:?}"))?;
            }
            _ => return Err(format!("unknown fabric flag {flag:?}")),
        }
    }
    let needed = |flag: &str| format!("a fabric needs {flag}");
    let [r, g, b, roughness] = sheen.ok_or_else(|| needed("--sheen"))?;
    Ok(Options {
        desc: FabricDesc::from_numbers(
            tile.ok_or_else(|| needed("--tile"))?,
            yarns.ok_or_else(|| needed("--yarns"))?,
            repeat.ok_or_else(|| needed("--repeat"))?,
            [r, g, b],
            roughness,
        ),
        raw,
        families,
        quality,
    })
}

pub(crate) fn fabric_command(
    prefix: &str,
    output: &str,
    args: &[String],
) -> Result<String, String> {
    if output.ends_with(".fabric") {
        return Err("the output is a name without an ending: each family's is added".to_string());
    }
    let options = parse(args)?;
    let mut files = Vec::with_capacity(6);
    for what in ["albedo", "ao", "rough", "height", "sheen", "normal"] {
        let path = format!("{prefix}_{what}.png");
        files.push(std::fs::read(&path).map_err(|error| format!("read {path}: {error}"))?);
    }
    let maps = FabricFiles {
        albedo: &files[0],
        occlusion: &files[1],
        roughness: &files[2],
        height: &files[3],
        sheen: &files[4],
        normal: &files[5],
    }
    .maps()
    .map_err(|_| format!("{prefix}: six square images of one size are needed"))?;
    let desc = FabricDesc {
        range: maps.range,
        ..options.desc
    };
    let built = build_fabric(&desc, &maps.as_maps())
        .map_err(|error| format!("{prefix}: refused: {error:?}"))?;
    let mut report = Vec::new();
    for &family in &options.families {
        let (cooked, errors) = compress(&built, family, options.raw, options.quality)?;
        let path = PathBuf::from(format!("{output}{}", suffix(family)));
        let file = cooked.to_bytes().ok_or("the maps are no full chains")?;
        write_atomically(&path, &file)?;
        report.push(format!(
            "{}: {}x{}, {} mips, {:.1} MiB on the GPU",
            path.display(),
            built.size,
            built.size,
            built.maps[0].len(),
            gpu_bytes(&cooked) as f64 / f64::from(1 << 20),
        ));
        report.extend(errors.into_iter().map(|error| format!("  {error}")));
    }
    Ok(report.join("\n"))
}

fn suffix(family: BlockFormat) -> &'static str {
    let [bc, astc] = bloom_shared::renderer::fabric_layer::COOKED_SUFFIXES;
    if family == BC7 {
        bc
    } else {
        astc
    }
}

pub(crate) fn gpu_bytes(cooked: &CookedFabric<'_>) -> usize {
    let levels = cooked.maps.iter().flat_map(|map| &map.levels);
    levels.map(|level| level.len()).sum()
}

/// `built` with the maps that are not `raw` as blocks of `family`, and a line on each map's error.
pub(crate) fn compress<'a>(
    built: &'a BuiltFabric,
    family: BlockFormat,
    raw: [bool; 3],
    quality: Quality,
) -> Result<(CookedFabric<'a>, Vec<String>), String> {
    if built.size < 4 {
        return Err(format!("maps of {0}x{0}: blocks are 4x4", built.size));
    }
    let mut maps = Vec::with_capacity(3);
    let mut errors = Vec::with_capacity(3);
    for (index, levels) in built.maps.iter().enumerate() {
        if raw[index] {
            errors.push(format!("{}: RGBA8, exact", MAPS[index]));
            maps.push(CookedMap {
                format: MapFormat::Rgba8,
                levels: levels
                    .iter()
                    .map(|level| Cow::Borrowed(&level[..]))
                    .collect(),
            });
            continue;
        }
        let mut blocks = Vec::with_capacity(levels.len());
        for (level, texels) in levels.iter().enumerate() {
            let edge = built.size >> level;
            let level = encode_square(texels, edge, index == 0, family, quality)?;
            if blocks.len() < 3 {
                let decoded = decode(&level, edge, edge, family)?;
                errors.push(format!(
                    "{} level {}: {}",
                    MAPS[index],
                    blocks.len(),
                    error(texels, &decoded)
                ));
            }
            blocks.push(Cow::Owned(level));
        }
        maps.push(CookedMap {
            format: MapFormat::Blocks(family),
            levels: blocks,
        });
    }
    let cooked = CookedFabric {
        facts: built.facts.clone(),
        size: built.size,
        maps: maps.try_into().map_err(|_| "three maps")?,
    };
    Ok((cooked, errors))
}

/// The root mean square and the largest difference of each channel, in steps of 255.
fn error(source: &[u8], decoded: &[u8]) -> String {
    let channels = [0, 1, 2, 3].map(|c| {
        let differences = || {
            let pairs = source
                .as_chunks::<4>()
                .0
                .iter()
                .zip(decoded.as_chunks::<4>().0);
            pairs.map(move |(a, b)| f64::from(a[c].abs_diff(b[c])))
        };
        let count = (source.len() / 4) as f64;
        let rms = (differences().map(|d| d * d).sum::<f64>() / count).sqrt();
        format!("{rms:.2} ({})", differences().fold(0.0, f64::max))
    });
    format!(
        "off by {} of 255, rms (largest) by channel",
        channels.join(", ")
    )
}

#[cfg(test)]
#[path = "fabric_tests.rs"]
mod tests;
