//! A fabric registered from its files as a fabric library delivers them: six images of one
//! size (colour, occlusion, roughness, height, fuzz coverage, normal), packed here into the
//! three maps the layer reads.

use super::{encode_colour, FabricDesc, FabricError, FabricLayer, FabricMaps};
use crate::gpu;
use crate::renderer::Renderer;

/// The six images, each a whole file's bytes in any format the engine decodes (PNG, JPEG).
/// Colour is sRGB; the four grey maps are read from their first channel; the normal map is
/// tangent-space, +Y up, as glTF has it.
pub struct FabricFiles<'a> {
    pub albedo: &'a [u8],
    pub occlusion: &'a [u8],
    pub roughness: &'a [u8],
    pub height: &'a [u8],
    pub sheen: &'a [u8],
    pub normal: &'a [u8],
}

/// The three maps packed from a fabric's files, and the colour's range.
pub struct PackedFiles {
    pub size: u32,
    pub range: [f32; 3],
    pub colour: Vec<u8>,
    pub packed: Vec<u8>,
    pub normal: Vec<u8>,
}

impl PackedFiles {
    pub fn as_maps(&self) -> FabricMaps<'_> {
        FabricMaps {
            size: self.size,
            colour: &self.colour,
            packed: &self.packed,
            normal: &self.normal,
        }
    }
}

impl FabricFiles<'_> {
    /// Decode the six images and pack them.
    pub fn maps(&self) -> Result<PackedFiles, FabricError> {
        let decode = |file: &[u8]| {
            crate::textures::TextureManager::decode_rgba8(file).ok_or(FabricError::Files)
        };
        let (mut albedo, size, height_px) = decode(self.albedo)?;
        if size != height_px {
            return Err(FabricError::Files);
        }
        let same = |file: &[u8]| -> Result<Vec<u8>, FabricError> {
            let (texels, w, h) = decode(file)?;
            if (w, h) == (size, size) {
                Ok(texels)
            } else {
                Err(FabricError::Files)
            }
        };
        let occlusion: Vec<u8> = same(self.occlusion)?
            .chunks_exact(4)
            .map(|t| t[0])
            .collect();
        let (roughness, height, sheen) =
            (same(self.roughness)?, same(self.height)?, same(self.sheen)?);
        let normal = same(self.normal)?;
        for (texel, occlusion) in albedo.chunks_exact_mut(4).zip(&occlusion) {
            texel[3] = *occlusion;
        }
        let packed: Vec<u8> = (0..occlusion.len())
            .flat_map(|i| [roughness[i * 4], height[i * 4], sheen[i * 4], 255])
            .collect();
        let (range, colour) = encode_colour(&albedo, &occlusion);
        Ok(PackedFiles {
            size,
            range,
            colour,
            packed,
            normal,
        })
    }
}

impl FabricDesc {
    /// A fabric as the script calls give it, the same on every platform: counts that are not
    /// whole numbers of zero or more become 0 (and are refused at registration), the colour
    /// range is left to be worked out from the files, the fuzz takes the built-in lobe.
    #[allow(clippy::too_many_arguments)]
    pub fn from_numbers(
        tile_m: f64,
        yarns: [f64; 2],
        weave_repeat: [f64; 2],
        sheen: [f64; 3],
        sheen_roughness: f64,
    ) -> Self {
        let whole = |v: f64| {
            if v.is_finite() && v >= 0.0 {
                v as u32
            } else {
                0
            }
        };
        Self {
            tile_m: tile_m as f32,
            yarns: yarns.map(whole),
            weave_repeat: weave_repeat.map(whole),
            range: [1.0; 3],
            sheen: sheen.map(|v| v as f32),
            sheen_roughness: sheen_roughness as f32,
            sheen_fit: None,
        }
    }
}

impl FabricLayer {
    /// The registered fabrics' maps (`getTextureMemory`).
    pub(in crate::renderer) fn textures(&self) -> impl Iterator<Item = &gpu::Texture> + '_ {
        let views = self.fabrics.values().flat_map(|fabric| &fabric.views);
        views.map(|view| view.texture())
    }
}

impl Renderer {
    /// `register_fabric` from a fabric's files. `desc.range` is worked out from the colour and
    /// need not be given.
    pub fn register_fabric_files(
        &mut self,
        name: &str,
        desc: &FabricDesc,
        files: &FabricFiles<'_>,
    ) -> Result<(), FabricError> {
        let maps = files.maps()?;
        let desc = FabricDesc {
            range: maps.range,
            ..desc.clone()
        };
        self.register_fabric(name, &desc, &maps.as_maps())
    }

    /// `register_fabric_files` from `<prefix>_albedo.png`, `_ao.png`, `_rough.png`,
    /// `_height.png`, `_sheen.png` and `_normal.png`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn register_fabric_prefix(
        &mut self,
        name: &str,
        desc: &FabricDesc,
        prefix: &str,
    ) -> Result<(), FabricError> {
        self.register_fabric_prefix_with(name, desc, prefix, |file| std::fs::read(file))
    }

    /// `register_fabric_prefix` with the caller's way to read a file, which is given each
    /// file's whole name.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn register_fabric_prefix_with(
        &mut self,
        name: &str,
        desc: &FabricDesc,
        prefix: &str,
        read: impl Fn(&str) -> std::io::Result<Vec<u8>>,
    ) -> Result<(), FabricError> {
        let read =
            |what: &str| read(&format!("{prefix}_{what}.png")).map_err(|_| FabricError::Files);
        let (albedo, occlusion, roughness, height, sheen, normal) = (
            read("albedo")?,
            read("ao")?,
            read("rough")?,
            read("height")?,
            read("sheen")?,
            read("normal")?,
        );
        self.register_fabric_files(
            name,
            desc,
            &FabricFiles {
                albedo: &albedo,
                occlusion: &occlusion,
                roughness: &roughness,
                height: &height,
                sheen: &sheen,
                normal: &normal,
            },
        )
    }
}
