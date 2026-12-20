//! Block-compressed texture arrays: the files `bloom-cook texture-array` writes, one per block
//! family. A game names them without the ending, and the device decides which one is read.
//!
//! A device that samples none of the shipped families gets the blocks decoded on the CPU, from the
//! second level down: RGBA8 is four times the size of a block format, so half the resolution takes
//! the same memory.
//!
//! Either way the device's [`ArrayDetail`] (issue #836) leaves out the top levels its class or the
//! game asks for, from the cooked chain: whole levels, so the blocks upload as they are.

use super::super::{MaterialSystem, TextureArray, MAX_TEXTURE_ARRAY_LAYERS};
use crate::compressed_texture::{BlockFormat, CompressedArray};
use crate::gpu;
use crate::renderer::material_indirection::{ResidentTexture, TextureColorSpace, TextureSemantic};
use crate::renderer::texture_store::block_format_supported;
use crate::texture_array_detail::{levels_to_drop, ArrayDetail};
use std::borrow::Cow;

/// The families an array is cooked in. The order is the preference of a device that samples both;
/// `wantedAssets` in native/web/bloom_glue.js has the same one.
const FAMILIES: [BlockFormat; 2] = [
    BlockFormat::Bc7,
    BlockFormat::Astc {
        width: 4,
        height: 4,
    },
];

/// The files of the array `name`, in the order a device with `features` wants them: those it
/// samples, then those that would be decoded.
fn files(features: gpu::Features, name: &str) -> Vec<String> {
    let mut families = FAMILIES;
    families.sort_by_key(|family| !block_format_supported(features, *family));
    families
        .iter()
        .map(|family| format!("{name}{}", family.file_suffix()))
        .collect()
}

/// What to tell the developer when the array `name` had to be decoded.
fn decoded_note(features: gpu::Features, name: &str, width: u32, height: u32) -> String {
    let missing: Vec<String> = FAMILIES
        .iter()
        .filter(|family| block_format_supported(features, **family))
        .map(|family| format!("{name}{}", family.file_suffix()))
        .collect();
    let why = if missing.is_empty() {
        "this device samples neither BC7 nor ASTC".to_string()
    } else {
        format!(
            "{} is missing, which this device needs",
            missing.join(" or ")
        )
    };
    format!("[texture_array] {name}: {why}; decoded on the CPU at {width}x{height}")
}

/// Every level of a texture, each with all its layers one after another.
struct Texels<'a> {
    format: gpu::TextureFormat,
    width: u32,
    height: u32,
    levels: Vec<Cow<'a, [u8]>>,
}

/// `array` as RGBA8 without its largest level, if it has another, and without the levels `detail`
/// leaves out.
#[cfg(feature = "image-extras")]
fn decoded(array: &CompressedArray, detail: ArrayDetail) -> Result<Texels<'static>, String> {
    let count = array.levels.len() as u32;
    let dropped = levels_to_drop(array.width, array.height, count, (1, 1), detail);
    let first = (dropped as usize + 1).min(array.levels.len() - 1);
    let mut levels = Vec::with_capacity(array.levels.len() - first);
    for level in first..array.levels.len() {
        let mut texels = Vec::new();
        for layer in 0..array.layers {
            let layer = array
                .decode_rgba8(level, layer)
                .ok_or("its blocks cannot be decoded")?;
            texels.extend_from_slice(&layer);
        }
        levels.push(Cow::Owned(texels));
    }
    Ok(Texels {
        format: if array.srgb {
            gpu::TextureFormat::Rgba8UnormSrgb
        } else {
            gpu::TextureFormat::Rgba8Unorm
        },
        width: (array.width >> first).max(1),
        height: (array.height >> first).max(1),
        levels,
    })
}

#[cfg(not(feature = "image-extras"))]
fn decoded(_array: &CompressedArray, _detail: ArrayDetail) -> Result<Texels<'static>, String> {
    Err(
        "the device does not sample its format, and decoding needs the cargo feature image-extras"
            .to_string(),
    )
}

/// What a device with `features` is given for `array` under `detail`, and whether it was decoded.
fn texels_for(
    features: gpu::Features,
    array: &CompressedArray,
    detail: ArrayDetail,
) -> Result<(Texels<'_>, bool), String> {
    if !block_format_supported(features, array.format) {
        return Ok((decoded(array, detail)?, true));
    }
    let format = array
        .format
        .array_texture_format(array.srgb)
        .ok_or("its block size has no texture format")?;
    let (block_width, block_height) = array.format.block_size();
    if array.width % block_width != 0 || array.height % block_height != 0 {
        return Err(format!(
            "{}x{} is not a multiple of its {block_width}x{block_height} blocks",
            array.width, array.height
        ));
    }
    let count = array.levels.len() as u32;
    let block = (block_width, block_height);
    let first = levels_to_drop(array.width, array.height, count, block, detail);
    let levels = array.levels[first as usize..].iter();
    let kept = Texels {
        format,
        width: (array.width >> first).max(1),
        height: (array.height >> first).max(1),
        levels: levels.map(|level| Cow::Borrowed(&level[..])).collect(),
    };
    Ok((kept, false))
}

impl MaterialSystem {
    /// The files of the array `name`, in the order this device wants them. The first that exists is
    /// the one for [`Self::load_texture_array`].
    pub fn texture_array_files(device: &gpu::Device, name: &str) -> Vec<String> {
        files(device.features(), name)
    }

    /// Create the texture array a cooked file holds, with the levels this device keeps
    /// ([`crate::texture_array_detail::current`]). `name` is for messages. Returns a 1-based
    /// handle and, when the blocks had to be decoded, a note that says why.
    pub fn load_texture_array(
        &mut self,
        device: &gpu::Device,
        queue: &gpu::Queue,
        name: &str,
        file: &[u8],
    ) -> Result<(u32, Option<String>), String> {
        let detail = crate::texture_array_detail::current();
        self.load_texture_array_with(device, queue, name, file, detail)
    }

    /// [`Self::load_texture_array`] under a given `detail`.
    pub fn load_texture_array_with(
        &mut self,
        device: &gpu::Device,
        queue: &gpu::Queue,
        name: &str,
        file: &[u8],
        detail: ArrayDetail,
    ) -> Result<(u32, Option<String>), String> {
        let failed = |why: &str| format!("[texture_array] {name}: {why}");
        let array = CompressedArray::from_ktx2(file)
            .ok_or_else(|| failed("not a file of bloom-cook texture-array, or cut short"))?;
        if array.layers > MAX_TEXTURE_ARRAY_LAYERS {
            return Err(failed(&format!(
                "{} layers, and an array has at most {MAX_TEXTURE_ARRAY_LAYERS}",
                array.layers
            )));
        }
        let (texels, was_decoded) =
            texels_for(device.features(), &array, detail).map_err(|why| failed(&why))?;
        let (width, height) = (texels.width, texels.height);
        let limit = device.limits().max_texture_dimension_2d;
        if width.max(height) > limit {
            return Err(failed(&format!(
                "{width}x{height}, and this device's textures end at {limit}"
            )));
        }
        let texture = upload(device, queue, &texels, array.layers);
        let view = texture.create_view(&gpu::TextureViewDescriptor {
            label: Some("material_texture_array_view"),
            dimension: Some(gpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let texture_id = self.indirection.register_texture(ResidentTexture {
            view: view.clone(),
            width,
            height,
            mip_count: texels.levels.len() as u32,
            color_space: if array.srgb {
                TextureColorSpace::Srgb
            } else {
                TextureColorSpace::Linear
            },
            semantic: TextureSemantic::General,
            hardware_srgb_decode: array.srgb,
            global_2d: false,
        });
        self.texture_arrays.push(Some(TextureArray {
            texture,
            view,
            layer_count: array.layers,
        }));
        self.texture_array_ids.push(texture_id);
        let note = was_decoded.then(|| decoded_note(device.features(), name, width, height));
        Ok((self.texture_arrays.len() as u32, note))
    }
}

fn upload(
    device: &gpu::Device,
    queue: &gpu::Queue,
    texels: &Texels<'_>,
    layers: u32,
) -> gpu::Texture {
    let texture = device.create_texture(&gpu::TextureDescriptor {
        label: Some("material_texture_array"),
        size: gpu::Extent3d {
            width: texels.width,
            height: texels.height,
            depth_or_array_layers: layers,
        },
        mip_level_count: texels.levels.len() as u32,
        sample_count: 1,
        dimension: gpu::TextureDimension::D2,
        format: texels.format,
        usage: gpu::TextureUsages::TEXTURE_BINDING | gpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let (block_width, block_height) = texels.format.block_dimensions();
    let block_bytes = texels.format.block_copy_size(None).unwrap_or(4);
    for (level, bytes) in texels.levels.iter().enumerate() {
        // Copies of a compressed level are whole blocks, also where the level is smaller than one.
        let columns = (texels.width >> level).max(1).div_ceil(block_width);
        let rows = (texels.height >> level).max(1).div_ceil(block_height);
        queue.write_texture(
            gpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: level as u32,
                origin: gpu::Origin3d::ZERO,
                aspect: gpu::TextureAspect::All,
            },
            bytes,
            gpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(columns * block_bytes),
                rows_per_image: Some(rows),
            },
            gpu::Extent3d {
                width: columns * block_width,
                height: rows * block_height,
                depth_or_array_layers: layers,
            },
        );
    }
    texture
}

#[cfg(all(test, feature = "image-extras"))]
#[path = "normal_xy_tests.rs"]
mod normal_xy_tests;

#[cfg(test)]
mod tests {
    use super::*;

    const BC: gpu::Features = gpu::Features::TEXTURE_COMPRESSION_BC;
    const ASTC: gpu::Features = gpu::Features::TEXTURE_COMPRESSION_ASTC;
    const ALL: ArrayDetail = ArrayDetail {
        drop_levels: 0,
        max_size: 0,
    };
    const DROP_ONE: ArrayDetail = ArrayDetail {
        drop_levels: 1,
        max_size: 0,
    };

    /// 16x8 with every level and two layers, each level and layer of one colour.
    fn array(format: BlockFormat) -> CompressedArray {
        let levels = (0..5usize)
            .map(|level| {
                let size = format.level_bytes((16 >> level).max(1), (8 >> level).max(1));
                (0..2u8)
                    .flat_map(|layer| block(format, value(level, layer)).repeat(size / 16))
                    .collect()
            })
            .collect();
        CompressedArray {
            format,
            width: 16,
            height: 8,
            srgb: true,
            layers: 2,
            levels,
        }
    }

    fn value(level: usize, layer: u8) -> u8 {
        10 + level as u8 * 20 + layer * 100
    }

    /// A block of one grey, opaque.
    fn block(format: BlockFormat, grey: u8) -> Vec<u8> {
        match format {
            // Mode 6: both endpoints the same; 7 bits a channel, and the shared lowest bit set or not.
            BlockFormat::Bc7 => {
                let mut bits: u128 = 1 << 6;
                let mut at = 7;
                for channel in [grey, grey, grey, 255] {
                    for _ in 0..2 {
                        bits |= u128::from(channel >> 1) << at;
                        at += 7;
                    }
                }
                bits |= 0b11 << at;
                bits.to_le_bytes().to_vec()
            }
            // A void extent: one colour, 16 bits a channel.
            _ => {
                let mut out = vec![0xFC, 0xFD, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF];
                for channel in [grey, grey, grey, 255] {
                    out.extend_from_slice(&[channel, channel]);
                }
                out
            }
        }
    }

    #[test]
    fn a_device_reads_the_file_it_samples_first() {
        let (bc, astc) = ("ground.bc.ktx2", "ground.astc.ktx2");
        assert_eq!(files(BC, "ground"), [bc, astc]);
        assert_eq!(files(ASTC, "ground"), [astc, bc]);
        assert_eq!(files(BC | ASTC, "ground"), [bc, astc]);
        assert_eq!(files(gpu::Features::empty(), "ground"), [bc, astc]);
    }

    #[test]
    fn the_note_names_the_missing_file() {
        let note = decoded_note(ASTC, "ground", 1024, 1024);
        assert!(note.contains("ground.astc.ktx2 is missing"), "{note}");
        assert!(note.contains("1024x1024"), "{note}");
        let note = decoded_note(gpu::Features::empty(), "ground", 1024, 1024);
        assert!(!note.contains("missing"), "{note}");
    }

    #[cfg(feature = "image-extras")]
    #[test]
    fn a_device_without_the_format_gets_half_the_resolution() {
        for format in FAMILIES {
            let array = self::array(format);
            let (texels, was_decoded) = texels_for(gpu::Features::empty(), &array, ALL).unwrap();
            assert!(was_decoded);
            assert_eq!(texels.format, gpu::TextureFormat::Rgba8UnormSrgb);
            assert_eq!((texels.width, texels.height), (8, 4));
            assert_eq!(texels.levels.len(), 4);
            for (level, texels) in texels.levels.iter().enumerate() {
                let layer_bytes = (8usize >> level).max(1) * (4usize >> level).max(1) * 4;
                assert_eq!(texels.len(), layer_bytes * 2, "{format:?}, level {level}");
                for (layer, texels) in texels.chunks_exact(layer_bytes).enumerate() {
                    let grey = value(level + 1, layer as u8);
                    for texel in texels.chunks_exact(4) {
                        // Mode 6 stores an odd value here: its lowest bit is shared with the alpha.
                        let off = texel[..3].iter().map(|c| c.abs_diff(grey)).max();
                        assert!(off <= Some(1), "{format:?}: {texel:?}, not {grey}");
                        assert_eq!(texel[3], 255);
                    }
                }
            }
        }
    }

    #[test]
    fn a_device_with_the_format_gets_the_blocks_as_they_are() {
        for (format, features) in FAMILIES.into_iter().zip([BC, ASTC]) {
            let mut array = self::array(format);
            let (texels, was_decoded) = texels_for(features, &array, ALL).unwrap();
            assert!(!was_decoded && texels.format.is_srgb());
            assert_eq!(texels.levels, array.levels);
            array.srgb = false;
            assert!(!texels_for(features, &array, ALL)
                .unwrap()
                .0
                .format
                .is_srgb());
            array.width = 18;
            assert!(texels_for(features, &array, ALL).is_err());
        }
    }

    /// Each layer's grey at one level a device keeps, decoded. Panics if a layer is not one grey.
    #[cfg(feature = "image-extras")]
    fn greys(format: BlockFormat, texels: &Texels<'_>, level: usize) -> Vec<u8> {
        let (width, height) = (
            (texels.width >> level).max(1),
            (texels.height >> level).max(1),
        );
        let array = CompressedArray {
            format,
            width,
            height,
            srgb: true,
            layers: 2,
            levels: vec![texels.levels[level].to_vec()],
        };
        (0..2)
            .map(|layer| {
                let decoded = array.decode_rgba8(0, layer).expect("decodes");
                let grey = decoded[0];
                assert!(decoded.chunks_exact(4).all(|t| t[0] == grey), "{format:?}");
                grey
            })
            .collect()
    }

    #[cfg(feature = "image-extras")]
    #[test]
    fn a_dropped_level_is_whole_blocks_of_every_layer() {
        for (format, features) in FAMILIES.into_iter().zip([BC, ASTC]) {
            let array = self::array(format);
            let (texels, was_decoded) = texels_for(features, &array, DROP_ONE).unwrap();
            assert!(!was_decoded);
            // 16x8 without its top level: 8x4, the levels below it as cooked.
            assert_eq!((texels.width, texels.height), (8, 4));
            assert_eq!(texels.levels, array.levels[1..]);
            for level in 0..texels.levels.len() {
                let off: Vec<u8> = greys(format, &texels, level)
                    .iter()
                    .zip([value(level + 1, 0), value(level + 1, 1)])
                    .map(|(got, want)| got.abs_diff(want))
                    .collect();
                assert!(
                    off.iter().all(|off| *off <= 1),
                    "{format:?} {level}: {off:?}"
                );
            }
            // 4x2 would be no whole block: a drop of three, or a cap of 2, keeps 8x4.
            for detail in [
                ArrayDetail {
                    drop_levels: 3,
                    max_size: 0,
                },
                ArrayDetail {
                    drop_levels: 0,
                    max_size: 2,
                },
            ] {
                let (texels, _) = texels_for(features, &array, detail).unwrap();
                assert_eq!(
                    (texels.width, texels.height, texels.levels.len()),
                    (8, 4, 4)
                );
            }
            // A cap the array is within keeps it whole.
            let cap = ArrayDetail {
                drop_levels: 0,
                max_size: 16,
            };
            assert_eq!(texels_for(features, &array, cap).unwrap().0.levels.len(), 5);
            // Decoded, it loses that level and the one RGBA8 costs.
            let (texels, was_decoded) =
                texels_for(gpu::Features::empty(), &array, DROP_ONE).unwrap();
            assert!(was_decoded);
            assert_eq!(
                (texels.width, texels.height, texels.levels.len()),
                (4, 2, 3)
            );
            let layer_bytes = 4 * 2 * 4;
            for (layer, texels) in texels.levels[0].chunks_exact(layer_bytes).enumerate() {
                assert!(texels[0].abs_diff(value(2, layer as u8)) <= 1, "{format:?}");
            }
        }
    }

    /// Every family this device samples, uploaded whole, and decoded on a device that was not asked
    /// for them. The device's own validation is the check; the colours are a golden's matter.
    #[cfg(feature = "image-extras")]
    #[test]
    fn arrays_load_with_and_without_the_format() {
        let Some(adapter) =
            crate::test_device::found("texture_arrays/compressed.rs: no adapter", self::adapter())
        else {
            return;
        };
        let offered = adapter.features() & (BC | ASTC);
        for features in [offered, gpu::Features::empty()] {
            let mut required_limits = gpu::Limits::downlevel_defaults();
            required_limits.max_bind_groups = 5;
            required_limits.max_uniform_buffer_binding_size = 64 << 10;
            let (device, queue) =
                pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
                    label: Some("compressed-array-test-device"),
                    required_features: features,
                    required_limits,
                    ..Default::default()
                }))
                .expect("a device");
            let joints = device.create_buffer(&gpu::BufferDescriptor {
                label: Some("compressed_array_test_joints"),
                size: 65536,
                usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut system = MaterialSystem::new(&device, &queue, &joints);
            for (format, detail) in FAMILIES.into_iter().flat_map(|f| [(f, ALL), (f, DROP_ONE)]) {
                let sampled = block_format_supported(features, format);
                let file = array(format).to_ktx2().expect("serialises");
                let (handle, note) = system
                    .load_texture_array_with(&device, &queue, "test", &file, detail)
                    .expect("loads");
                assert_eq!(note.is_none(), sampled, "{note:?}");
                let made = system.texture_arrays[handle as usize - 1]
                    .as_ref()
                    .expect("an array");
                assert_eq!(made.layer_count, 2);
                // Decoding drops a level; the detail drops its own.
                let first = u32::from(!sampled) + detail.drop_levels;
                assert_eq!(made.texture.width(), 16 >> first);
                assert_eq!(made.texture.mip_level_count(), 5 - first);
                assert!(made.texture.format().is_srgb());
                println!("compressed array, {format:?}, {detail:?}: sampled as it is: {sampled}");
            }
            queue.submit(std::iter::empty());
            let wrong = system.load_texture_array_with(&device, &queue, "test", b"no file", ALL);
            assert!(wrong.unwrap_err().contains("test"));
        }
    }

    #[cfg(feature = "image-extras")]
    pub(super) fn adapter() -> Option<gpu::Adapter> {
        let instance = gpu::Instance::new(gpu::InstanceDescriptor {
            backends: gpu::Backends::all(),
            ..crate::gpu_env::descriptor()
        });
        pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions {
            power_preference: gpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: true,
        }))
        .ok()
    }
}
