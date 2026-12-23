use super::*;

const BC: gpu::Features = gpu::Features::TEXTURE_COMPRESSION_BC;
const ASTC: gpu::Features = gpu::Features::TEXTURE_COMPRESSION_ASTC;
const WHOLE: ArrayDetail = ArrayDetail {
    drop_levels: 0,
    max_size: 0,
};

/// A 32 texel cloth of 8 by 8 yarns, built as `register_fabric` does.
fn built() -> BuiltFabric {
    let texels = |f: &dyn Fn(u32, u32) -> [u8; 4]| -> Vec<u8> {
        (0..32 * 32).flat_map(|i| f(i % 32, i / 32)).collect()
    };
    let desc = FabricDesc::from_numbers(0.04, [8.0; 2], [2.0; 2], [0.3, 0.2, 0.1], 0.5);
    let maps = FabricMaps {
        size: 32,
        colour: &texels(&|x, y| [100 + (x % 4) as u8 * 20, 120, 90 + (y % 4) as u8 * 9, 200]),
        packed: &texels(&|x, _| [180, (x % 4) as u8 * 60, 128, 255]),
        normal: &texels(&|x, y| [90 + (x % 4) as u8 * 25, 100 + (y % 4) as u8 * 18, 220, 255]),
    };
    build_fabric(&desc, &maps).unwrap()
}

/// `built` with its maps in `formats`; blocks are zeros of the right length.
fn cooked(built: &BuiltFabric, formats: [MapFormat; 3]) -> CookedFabric<'_> {
    let maps = [0, 1, 2].map(|map| CookedMap {
        format: formats[map],
        levels: built.maps[map]
            .iter()
            .enumerate()
            .map(|(level, texels)| match formats[map] {
                MapFormat::Rgba8 => Cow::Borrowed(&texels[..]),
                blocks => Cow::Owned(vec![0; blocks.level_bytes(32 >> level)]),
            })
            .collect(),
    });
    CookedFabric {
        facts: built.facts.clone(),
        size: 32,
        maps,
    }
}

const BC7: MapFormat = MapFormat::Blocks(BlockFormat::Bc7);
const ASTC_BLOCKS: MapFormat = MapFormat::Blocks(ASTC_4X4);

#[test]
fn a_file_gives_back_what_went_in() {
    let built = built();
    for formats in [
        [MapFormat::Rgba8; 3],
        [BC7, BC7, MapFormat::Rgba8],
        [ASTC_BLOCKS; 3],
    ] {
        let fabric = cooked(&built, formats);
        let file = fabric.to_bytes().unwrap();
        let read = CookedFabric::from_bytes(&file).unwrap();
        assert_eq!(read.size, 32);
        assert_eq!(fact_words(&read.facts), fact_words(&built.facts));
        assert_eq!(read.facts.desc, built.facts.desc);
        for (map, (a, b)) in fabric.maps.iter().zip(&read.maps).enumerate() {
            assert_eq!(a.format, b.format);
            assert_eq!(a.levels, b.levels, "map {map}");
        }
    }
}

#[test]
fn a_broken_file_is_refused() {
    let built = built();
    let file = cooked(&built, [BC7, BC7, MapFormat::Rgba8])
        .to_bytes()
        .unwrap();
    let refused = |file: &[u8]| CookedFabric::from_bytes(file).err();
    for length in [
        0,
        7,
        100,
        HEADER - 1,
        HEADER,
        file.len() / 2,
        file.len() - 1,
    ] {
        assert_eq!(
            refused(&file[..length]),
            Some(FabricError::Cooked),
            "{length}"
        );
    }
    // one bit anywhere: the hash, the edge, a fact, a texel
    for at in [0, 9, 20, 24, 28, 60, 400, HEADER + 5, file.len() - 1] {
        let mut changed = file.clone();
        changed[at] ^= 4;
        assert_eq!(refused(&changed), Some(FabricError::Cooked), "byte {at}");
    }
    let mut longer = file.clone();
    longer.push(0);
    assert_eq!(refused(&longer), Some(FabricError::Cooked));
    // the same with a hash that fits: every claim is checked by itself
    let signed = |at: usize, word: u32| {
        let mut changed = file.clone();
        changed[at..at + 4].copy_from_slice(&word.to_le_bytes());
        let hash = hash(&changed[16..]);
        changed[8..16].copy_from_slice(&hash.to_le_bytes());
        refused(&changed)
    };
    assert_eq!(signed(16, VERSION + 1), Some(FabricError::CookedVersion));
    for (at, word) in [
        (20, 0),
        (20, 33),
        (20, 64),
        (20, 1 << 31),
        (24, 5),
        (28, 9),
        (28, 157),
    ] {
        assert_eq!(
            signed(at, word),
            Some(FabricError::Cooked),
            "{word} at {at}"
        );
    }
    let mean_roughness = 16 + 4 * (6 + 12 + 24);
    assert_eq!(
        signed(mean_roughness, f32::NAN.to_bits()),
        Some(FabricError::Cooked)
    );
    assert_eq!(signed(40, 0), Some(FabricError::Tile));
    assert_eq!(signed(44, 7), Some(FabricError::Weave));
}

#[test]
fn a_chain_with_a_level_missing_is_not_written() {
    let built = built();
    let mut fabric = cooked(&built, [MapFormat::Rgba8; 3]);
    fabric.maps[1].levels.pop();
    assert!(fabric.to_bytes().is_none());
}

#[test]
fn the_device_picks_the_file() {
    let (bc, astc) = ("f.bc.fabric".to_string(), "f.astc.fabric".to_string());
    for (features, wanted) in [
        (BC, [bc.clone(), astc.clone()]),
        (BC | ASTC, [bc.clone(), astc.clone()]),
        (ASTC, [astc.clone(), bc.clone()]),
        (gpu::Features::empty(), [bc, astc]),
    ] {
        assert_eq!(cooked_files(features, "f"), wanted);
    }
}

#[test]
fn the_detail_leaves_out_top_levels_down_to_a_block() {
    let built = built();
    for (drop_levels, max_size, size) in [(0, 0, 32), (1, 0, 16), (0, 8, 8), (9, 0, 4)] {
        let detail = ArrayDetail {
            drop_levels,
            max_size,
        };
        let fabric = cooked(&built, [BC7, BC7, MapFormat::Rgba8]);
        let (kept, was_decoded) = fabric.for_device(BC, detail).unwrap();
        assert!(!was_decoded);
        assert_eq!(kept.size, size);
        for map in &kept.maps {
            assert_eq!(map.levels[0].len(), map.format.level_bytes(size));
            assert_eq!(map.levels.len() as u32, size.ilog2() + 1);
        }
    }
}

#[cfg(any(feature = "image-extras", feature = "models3d"))]
#[test]
fn a_device_without_the_blocks_gets_them_decoded_at_half_the_size() {
    let built = built();
    let fabric = cooked(&built, [ASTC_BLOCKS, BC7, MapFormat::Rgba8]);
    // (a device that samples one of the two still decodes: all maps start at one level)
    let (kept, was_decoded) = fabric.for_device(BC, WHOLE).unwrap();
    assert!(was_decoded);
    assert_eq!(kept.size, 16);
    for map in &kept.maps {
        assert_eq!(map.format, MapFormat::Rgba8);
        assert_eq!(map.levels[0].len(), 16 * 16 * 4);
    }
    assert_eq!(kept.maps[2].levels[0], built.maps[2][1]);
}
