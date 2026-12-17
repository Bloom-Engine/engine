//! What a surface's glow gives a ray that has only the instance's record to go by: the hits without a
//! mesh card, and every hit of the path tracer's kernel (traced room light, path tracing).

use super::texture_store::RgbaMipChain;
use super::types::PT_MAX_TEXTURES;
use super::Renderer;

/// The most texels read for a picture's mean.
const MEAN_TEXELS: usize = 4096;

/// The mean colour of an sRGB picture in linear light.
fn linear_mean(rgba: &[u8]) -> Option<[f32; 3]> {
    let texels = rgba.len() / 4;
    let step = texels.div_ceil(MEAN_TEXELS).max(1);
    let (mut sum, mut count) = ([0.0f32; 3], 0.0f32);
    for texel in rgba.chunks_exact(4).step_by(step) {
        for (sum, value) in sum.iter_mut().zip(texel) {
            let value = f32::from(*value) / 255.0;
            *sum += if value <= 0.04045 {
                value / 12.92
            } else {
                ((value + 0.055) / 1.055).powf(2.4)
            };
        }
        count += 1.0;
    }
    (count > 0.0).then(|| sum.map(|sum| sum / count))
}

/// The first level of at most 64 texels a side, or the last: its number and size.
fn mean_level(width: u32, height: u32, levels: usize) -> (usize, u32, u32) {
    let size = |level: usize| ((width >> level).max(1), (height >> level).max(1));
    let level = (0..levels)
        .find(|&level| size(level).0.max(size(level).1) <= 64)
        .unwrap_or(levels.saturating_sub(1));
    (level, size(level).0, size(level).1)
}

pub(super) fn chain_mean(chain: &RgbaMipChain) -> Option<[f32; 3]> {
    let (level, width, height) = mean_level(chain.width, chain.height, chain.offsets.len());
    let start = *chain.offsets.get(level)?;
    linear_mean(
        chain
            .data
            .get(start..start + (width * height * 4) as usize)?,
    )
}

/// `None` without the decoders (`image-extras`), or when the levels are not there.
pub(super) fn compressed_mean(
    image: &crate::compressed_texture::CompressedImage,
) -> Option<[f32; 3]> {
    #[cfg(feature = "image-extras")]
    {
        let (level, width, height) = mean_level(image.width, image.height, image.levels.len());
        let blocks = image
            .levels
            .get(level)
            .filter(|blocks| !blocks.is_empty())?;
        let small = crate::compressed_texture::CompressedImage {
            format: image.format,
            width,
            height,
            srgb: image.srgb,
            levels: vec![blocks.clone()],
        };
        linear_mean(&small.decode_rgba8()?)
    }
    #[cfg(not(feature = "image-extras"))]
    {
        let _ = image;
        None
    }
}

/// An instance's colour for a hit. `color` is the material's factor, `flat` the same times the mesh's
/// mean vertex colour. Where the kernel reads the vertex colours at the hit (`readable`), and the
/// picture too, they must not be in here.
fn hit_color(
    color: [f32; 3],
    flat: [f32; 3],
    mean: [f32; 3],
    picture: u32,
    readable: bool,
) -> [f32; 3] {
    let own = if readable { color } else { flat };
    if readable && (picture as usize) < PT_MAX_TEXTURES {
        return own;
    }
    std::array::from_fn(|i| own[i] * mean[i])
}

/// A material's roughness and metalness for the path tracer's kernel. One given by specular and
/// glossiness has its mean F0 in the metalness's place, as -(1 + F0) (`pt_f0`), unless a picture or
/// a layer has more to say than the factors.
pub(super) fn kernel_surface(material: &crate::scene::PbrMaterial) -> [f32; 2] {
    match material.specular_glossiness_factor {
        Some([r, g, b, glossiness])
            if material.metallic_roughness_texture_idx == 0
                && !material.layered_pbr.is_active() =>
        {
            let f0 = ((r + g + b) / 3.0).clamp(0.0, 1.0);
            [(1.0 - glossiness).clamp(0.0, 1.0), -1.0 - f0]
        }
        _ => [material.roughness, material.metalness],
    }
}

/// The instance's `geo.w`: the base colour picture in the low half, the emission picture in the high
/// half, 0 for none. A picture past the kernel's table counts as none (white).
pub(super) fn packed_pictures(base: u32, emission: u32) -> u32 {
    let known = |picture: u32| {
        if (picture as usize) < PT_MAX_TEXTURES {
            picture
        } else {
            0
        }
    };
    known(base) | known(emission) << 16
}

impl Renderer {
    pub(super) fn note_texture_mean(&mut self, picture: u32, mean: Option<[f32; 3]>) {
        if let Some(mean) = mean {
            self.texture_means.insert(picture, mean);
        }
    }

    fn texture_mean(&self, picture: u32) -> [f32; 3] {
        self.texture_means
            .get(&picture)
            .copied()
            .unwrap_or([1.0; 3])
    }

    /// An instance's one colour (linear) for the hits that read no picture of it (`hit_color`).
    pub(super) fn instance_albedo(
        &self,
        node: &crate::scene::SceneNode,
        readable: bool,
    ) -> [f32; 3] {
        let picture = node.material.texture_idx;
        let mean = self.texture_mean(picture);
        hit_color(
            node.material.color,
            node.flat_albedo,
            mean,
            picture,
            readable,
        )
    }

    /// An instance's emission (linear, not limited) and the emission picture the kernel multiplies it
    /// by at a hit. Where the kernel cannot read the picture (`readable` false: no geometry to take
    /// the texture coordinates from, or no texture table) the colour holds the picture's mean, and the
    /// picture is 0.
    pub(super) fn instance_emission(
        &self,
        factor: [f32; 3],
        picture: u32,
        readable: bool,
    ) -> ([f32; 3], u32) {
        if picture == 0 || (readable && (picture as usize) < PT_MAX_TEXTURES) {
            return (factor, picture);
        }
        let mean = self.texture_mean(picture);
        (std::array::from_fn(|i| factor[i] * mean[i]), 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mean_is_taken_in_linear_light() {
        let half = linear_mean(&[0, 0, 0, 255, 255, 188, 0, 255]).unwrap();
        assert!((half[0] - 0.5).abs() < 1e-6, "{half:?}");
        // 188 is the sRGB code of about one half
        assert!((half[1] - 0.25).abs() < 0.005, "{half:?}");
        assert_eq!(half[2], 0.0);
        assert!(linear_mean(&[]).is_none());
    }

    #[test]
    fn the_mean_reads_a_small_level() {
        assert_eq!(mean_level(1024, 256, 11), (4, 64, 16));
        assert_eq!(mean_level(1024, 1024, 1), (0, 1024, 1024));
        assert_eq!(mean_level(8, 8, 4), (0, 8, 8));
        let white = super::super::texture_store::build_rgba_mip_chain(
            128,
            128,
            &[255; 128 * 128 * 4],
            false,
            true,
            None,
        );
        let mean = chain_mean(&white).unwrap();
        assert!(
            mean.iter().all(|value| (value - 1.0).abs() < 1e-4),
            "{mean:?}"
        );
    }

    #[test]
    fn a_hit_counts_vertex_colour_and_picture_once() {
        let (color, flat, mean) = ([0.5; 3], [0.25; 3], [0.5; 3]);
        assert_eq!(hit_color(color, flat, mean, 3, true), color);
        assert_eq!(hit_color(color, flat, mean, 3, false), [0.125; 3]);
        // past the kernel's table: the vertex colour is read, the picture is not
        let past = PT_MAX_TEXTURES as u32;
        assert_eq!(hit_color(color, flat, mean, past, true), [0.25; 3]);
    }

    #[test]
    fn specular_and_glossiness_reach_the_kernel() {
        let mut material = crate::scene::PbrMaterial::default();
        assert_eq!(kernel_surface(&material), [0.8, 0.0]);
        material.specular_glossiness_factor = Some([0.0, 0.0, 0.0, 0.0]);
        assert_eq!(kernel_surface(&material), [1.0, -1.0]);
        material.specular_glossiness_factor = Some([0.25, 0.25, 0.25, 0.75]);
        assert_eq!(kernel_surface(&material), [0.25, -1.25]);
        material.metallic_roughness_texture_idx = 3;
        assert_eq!(kernel_surface(&material), [0.8, 0.0]);
        // Never with an active layer: the layered shader mixes by the plain metalness.
        material.metallic_roughness_texture_idx = 0;
        material.metalness = 0.4;
        material.layered_pbr.clearcoat_authored = true;
        material.layered_pbr.clearcoat_factor = 1.0;
        assert!(material.layered_pbr.is_active());
        assert_eq!(kernel_surface(&material), [0.8, 0.4]);
    }

    #[test]
    fn two_pictures_share_a_number() {
        assert_eq!(packed_pictures(3, 5), 5 << 16 | 3);
        assert_eq!(packed_pictures(PT_MAX_TEXTURES as u32, 5), 5 << 16);
        assert_eq!(packed_pictures(3, PT_MAX_TEXTURES as u32), 3);
    }
}
