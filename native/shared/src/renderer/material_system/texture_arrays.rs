//! Texture-array creation lives outside `material_system.rs` so the core
//! material lifecycle and dispatch code remain reviewable.

use super::{map_texture_array_format, MaterialSystem, TextureArray, MAX_TEXTURE_ARRAY_LAYERS};
use crate::gpu;
use crate::renderer::material_indirection::{ResidentTexture, TextureColorSpace, TextureSemantic};

mod compressed;

/// What to say about a texture array that was given more layers than it can have.
fn dropped_layers(passed: u32, kept: u32) -> Option<String> {
    (passed > MAX_TEXTURE_ARRAY_LAYERS).then(|| {
        format!(
            "[texture_array] {passed} layers, and an array has at most \
             {MAX_TEXTURE_ARRAY_LAYERS}: kept the first {kept}, dropped the rest"
        )
    })
}

/// Log an error if `passed` is more layers than an array can have. For a caller that cuts its layers
/// down to `kept` itself; [`MaterialSystem::create_texture_array_ex`] calls it for those it is given.
pub fn report_dropped_layers(passed: u32, kept: u32) {
    if let Some(message) = dropped_layers(passed, kept) {
        crate::ffi::log_error(&message);
    }
}

/// The sampler of the texture arrays, trilinear, with up to `anisotropy` samples along a footprint
/// that is longer than it is wide.
pub(super) struct ArraySampler {
    pub(super) sampler: gpu::Sampler,
    anisotropy: u16,
}

impl ArraySampler {
    pub(super) fn new(device: &gpu::Device, anisotropy: u16) -> Self {
        let sampler = device.create_sampler(&gpu::SamplerDescriptor {
            label: Some("material_array_samp"),
            address_mode_u: gpu::AddressMode::Repeat,
            address_mode_v: gpu::AddressMode::Repeat,
            mag_filter: gpu::FilterMode::Linear,
            min_filter: gpu::FilterMode::Linear,
            mipmap_filter: gpu::MipmapFilterMode::Linear,
            anisotropy_clamp: anisotropy,
            ..Default::default()
        });
        Self {
            sampler,
            anisotropy,
        }
    }
}

impl MaterialSystem {
    /// Take another anisotropy for the texture arrays: 1, 2, 4, 8 or 16. Gives the materials whose
    /// arrays must be linked again for it, each with one of its links (slot and array).
    pub fn set_array_anisotropy(
        &mut self,
        device: &gpu::Device,
        anisotropy: u16,
    ) -> Vec<(u32, u32, u32)> {
        if anisotropy == self.array_sampler.anisotropy {
            return Vec::new();
        }
        self.array_sampler = ArraySampler::new(device, anisotropy);
        let links = self.material_texture_arrays.iter().enumerate();
        links
            .filter(|(index, _)| self.pipelines.get(*index).is_some_and(Option::is_some))
            .filter_map(|(index, slots)| {
                let slot = slots.iter().position(Option::is_some)?;
                Some((index as u32 + 1, slot as u32, slots[slot]?))
            })
            .collect()
    }

    /// Create a 2D texture array from RGBA8 layers using the default sRGB
    /// format and a single mip. Returns a 1-based handle, or zero on error.
    pub fn create_texture_array(
        &mut self,
        device: &gpu::Device,
        queue: &gpu::Queue,
        layers: &[(&[u8], u32, u32)],
    ) -> u32 {
        self.create_texture_array_ex(device, queue, layers, 0, 1)
    }

    /// Create a 2D texture array with explicit color-space and mip control.
    ///
    /// `format` is 0 for sRGB color and 1 for linear data. `mip_levels` is
    /// 1 for a single mip; 0 or values above 1 generate the full chain.
    ///
    /// Layers past [`MAX_TEXTURE_ARRAY_LAYERS`] are dropped, with an error in the log.
    pub fn create_texture_array_ex(
        &mut self,
        device: &gpu::Device,
        queue: &gpu::Queue,
        layers: &[(&[u8], u32, u32)],
        format: u32,
        mip_levels: u32,
    ) -> u32 {
        let layer_count = (layers.len() as u32).min(MAX_TEXTURE_ARRAY_LAYERS);
        if layer_count == 0 {
            return 0;
        }
        let (_first_bytes, width, height) = layers[0];
        if width == 0 || height == 0 {
            return 0;
        }
        for (index, (_, layer_width, layer_height)) in
            layers.iter().enumerate().take(layer_count as usize)
        {
            if *layer_width != width || *layer_height != height {
                eprintln!(
                    "[texture_array] layer {} extent {}×{} does not match layer 0 ({}×{}); aborting create",
                    index, layer_width, layer_height, width, height,
                );
                return 0;
            }
        }

        report_dropped_layers(layers.len() as u32, layer_count);

        let wgpu_format = map_texture_array_format(format);
        let max_mips = (width.max(height) as f32).log2().floor() as u32 + 1;
        let auto_generate = mip_levels == 0 || mip_levels > 1;
        let mip_level_count = if mip_levels == 1 { 1 } else { max_mips.max(1) };
        let mut usage = gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::COPY_DST;
        if auto_generate && mip_level_count > 1 {
            usage |= gpu::TextureUsages::COPY_SRC;
        }

        let bytes_per_layer = (width as usize) * (height as usize) * 4;
        let texture = device.create_texture(&gpu::TextureDescriptor {
            label: Some("material_texture_array"),
            size: gpu::Extent3d {
                width,
                height,
                depth_or_array_layers: layer_count,
            },
            mip_level_count,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: wgpu_format,
            usage,
            view_formats: &[],
        });
        for (index, (bytes, _, _)) in layers.iter().enumerate().take(layer_count as usize) {
            if bytes.len() < bytes_per_layer {
                eprintln!(
                    "[texture_array] layer {} short: {} B < {} B (skipping)",
                    index,
                    bytes.len(),
                    bytes_per_layer,
                );
                continue;
            }
            queue.write_texture(
                gpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: 0,
                    origin: gpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: index as u32,
                    },
                    aspect: gpu::TextureAspect::All,
                },
                &bytes[..bytes_per_layer],
                gpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width * 4),
                    rows_per_image: Some(height),
                },
                gpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
        }

        // Box-filtered mips, built on the CPU and uploaded per level.
        //
        // This used to be a chain of `copy_texture_to_texture` calls from the top-left
        // quarter of each level into the next ("point-copy"). That is not a downsample, it is
        // a CROP: level n held the top-left 1/2^n of the image at full texel size, so a
        // surface seen from a distance showed its texture MAGNIFIED 2^n times instead of
        // minified (a brick wall across a plaza turned into metre-long bricks, a grass scan
        // into smeared streaks). Colour is averaged in the stored encoding, which for sRGB
        // layers darkens fine high-contrast detail very slightly; correct enough for scans.
        if auto_generate && mip_level_count > 1 {
            for (index, (bytes, _, _)) in layers.iter().enumerate().take(layer_count as usize) {
                if bytes.len() < bytes_per_layer {
                    continue;
                }
                let mut prev: Vec<u8> = bytes[..bytes_per_layer].to_vec();
                let (mut pw, mut ph) = (width as usize, height as usize);
                for mip in 1..mip_level_count {
                    let (next, nw, nh) =
                        crate::texture_array_detail::halve_rgba8(&prev, pw as u32, ph as u32);
                    let (nw, nh) = (nw as usize, nh as usize);
                    queue.write_texture(
                        gpu::TexelCopyTextureInfo {
                            texture: &texture,
                            mip_level: mip,
                            origin: gpu::Origin3d {
                                x: 0,
                                y: 0,
                                z: index as u32,
                            },
                            aspect: gpu::TextureAspect::All,
                        },
                        &next,
                        gpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(nw as u32 * 4),
                            rows_per_image: Some(nh as u32),
                        },
                        gpu::Extent3d {
                            width: nw as u32,
                            height: nh as u32,
                            depth_or_array_layers: 1,
                        },
                    );
                    prev = next;
                    pw = nw;
                    ph = nh;
                }
            }
        }

        let view = texture.create_view(&gpu::TextureViewDescriptor {
            label: Some("material_texture_array_view"),
            dimension: Some(gpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let texture_id = self.indirection.register_texture(ResidentTexture {
            view: view.clone(),
            width,
            height,
            mip_count: mip_level_count,
            color_space: if wgpu_format.is_srgb() {
                TextureColorSpace::Srgb
            } else {
                TextureColorSpace::Linear
            },
            semantic: TextureSemantic::General,
            hardware_srgb_decode: wgpu_format.is_srgb(),
            global_2d: false,
        });
        self.texture_arrays.push(Some(TextureArray {
            texture,
            view,
            layer_count,
        }));
        self.texture_array_ids.push(texture_id);
        self.texture_arrays.len() as u32
    }
}

#[cfg(test)]
mod tests {
    use super::dropped_layers;

    #[test]
    fn too_many_layers_are_an_error_with_both_numbers() {
        for passed in [0, 1, 15, 16] {
            assert_eq!(dropped_layers(passed, passed), None, "{passed}");
        }
        let message = dropped_layers(23, 16).expect("a message");
        assert!(message.contains("23 layers"), "{message}");
        assert!(message.contains("at most 16"), "{message}");
        assert!(message.contains("first 16"), "{message}");
        assert!(dropped_layers(17, 16).is_some());
    }
}
