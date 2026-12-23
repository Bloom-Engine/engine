//! What a fabric is built from: every level of its three maps, and what is known of the whole tile.
//! `register_fabric` builds it at start; `bloom-cook fabric` builds it with this same code and keeps
//! it in a file (fabric_cooked.rs).

use super::*;

/// What the layer knows of a fabric besides its maps.
#[derive(Clone, Debug)]
pub struct FabricFacts {
    /// As registered, with `range` worked out and `sheen_fit` always given.
    pub desc: FabricDesc,
    pub mean_roughness: f32,
    pub mean_occlusion: f32,
    /// The mean of the whole tile's normals along u and v, and their spread.
    pub mean: [f32; 2],
    pub relief: [f32; 2],
    pub seen: visible::VisibleYarns,
}

/// A fabric ready to upload or to cook.
pub struct BuiltFabric {
    pub facts: FabricFacts,
    pub size: u32,
    /// Colour (sRGB), packed and normal moments: RGBA8, every level, largest first.
    pub maps: [Vec<Vec<u8>>; 3],
}

/// The labels of the three maps.
pub(super) const LABELS: [&str; 3] = ["fabric_colour", "fabric_packed", "fabric_normal"];

/// The levels of a chain `build_rgba_mip_chain` built, largest first.
fn chain_levels(chain: &super::texture_store::RgbaMipChain) -> Vec<&[u8]> {
    (0..chain.mip_count as usize)
        .map(|level| {
            let edge = (chain.width >> level).max(1) as usize;
            let start = chain.offsets[level];
            &chain.data[start..start + edge * edge * 4]
        })
        .collect()
}

/// Build a fabric's maps and facts.
pub fn build_fabric(desc: &FabricDesc, maps: &FabricMaps<'_>) -> Result<BuiltFabric, FabricError> {
    checked(desc)?;
    let texels = (maps.size as usize).pow(2);
    if !maps.size.is_power_of_two()
        || [maps.colour, maps.packed, maps.normal]
            .iter()
            .any(|map| map.len() != texels * 4)
    {
        return Err(FabricError::Maps);
    }
    let colour = colour_mips(maps.size, maps.colour);
    let packed = crate::renderer::texture_store::build_rgba_mip_chain(
        maps.size,
        maps.size,
        &packed_with_warp(maps, desc.yarns),
        false,
        false,
        None,
    );
    let normal = normal_moment_mips(maps.size, maps.normal);
    // (the last level is the whole tile's)
    let whole = normal.last().expect("a level");
    let mean_of = |map: &[u8], channel: usize| {
        let sum = map.chunks_exact(4).map(|t| t[channel] as f64).sum::<f64>();
        sum / texels as f64 / 255.0
    };
    // (a fabric that brings no lobe of its own has the default at its roughness)
    let sheen_fit = desc
        .sheen_fit
        .unwrap_or_else(|| fuzz_fit(desc.sheen_roughness));
    let brightness = |t: usize| {
        [0.2126, 0.7152, 0.0722]
            .iter()
            .enumerate()
            .map(|(c, part)| {
                part * srgb_to_linear(maps.colour[t * 4 + c] as f32 / 255.0) * desc.range[c]
            })
            .sum::<f32>()
    };
    // (the garment's colour is not known here: cloth between wool and linen)
    let seen = visible::visible_yarns(
        maps.size as usize,
        brightness,
        maps.packed,
        maps.normal,
        0.2,
        0.2126 * desc.sheen[0] + 0.7152 * desc.sheen[1] + 0.0722 * desc.sheen[2],
        &sheen_fit,
    );
    let facts = FabricFacts {
        desc: FabricDesc {
            sheen_fit: Some(sheen_fit),
            ..desc.clone()
        },
        mean_roughness: (mean_of(maps.packed, 0) as f32).max(0.01),
        mean_occlusion: mean_of(maps.colour, 3) as f32,
        mean: [whole[0] as f32 / 127.5 - 1.0, whole[1] as f32 / 127.5 - 1.0],
        relief: [whole[2] as f32 / 255.0, whole[3] as f32 / 255.0],
        seen,
    };
    let packed = chain_levels(&packed)
        .into_iter()
        .map(<[u8]>::to_vec)
        .collect();
    Ok(BuiltFabric {
        facts,
        size: maps.size,
        maps: [colour, packed, normal],
    })
}

impl BuiltFabric {
    pub(super) fn upload(&self, device: &gpu::Device, queue: &gpu::Queue) -> [gpu::TextureView; 3] {
        [0, 1, 2].map(|map| {
            let levels: Vec<&[u8]> = self.maps[map].iter().map(Vec::as_slice).collect();
            let format = match map {
                0 => gpu::TextureFormat::Rgba8UnormSrgb,
                _ => gpu::TextureFormat::Rgba8Unorm,
            };
            upload(device, queue, LABELS[map], format, [self.size; 2], &levels)
        })
    }
}

impl Fabric {
    pub(super) fn new(
        facts: FabricFacts,
        views: [gpu::TextureView; 3],
    ) -> Result<Self, FabricError> {
        let repeats = checked(&facts.desc)?;
        let desc = facts.desc;
        let sheen_fit = desc
            .sheen_fit
            .unwrap_or_else(|| fuzz_fit(desc.sheen_roughness));
        let [r, g, b] = desc.sheen;
        Ok(Self {
            tile_m: desc.tile_m,
            yarns: desc.yarns.map(|n| n as f32),
            repeats,
            range: desc.range,
            mean_roughness: facts.mean_roughness,
            mean_occlusion: facts.mean_occlusion,
            sheen: [r, g, b, desc.sheen_roughness],
            sheen_fit,
            relief: facts.relief,
            light: tile_light(facts.mean, facts.relief, &sheen_fit),
            seen: facts.seen,
            views,
        })
    }
}
