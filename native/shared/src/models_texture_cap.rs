//! The size cap for model textures (`setMaxTextureSize`).

use crate::compressed_texture::CompressedImage;
use crate::texture_array_detail::{levels_to_drop, ArrayDetail};

/// The largest edge, in pixels, a model texture keeps. One decoded from PNG /
/// JPEG / DDS that is larger is downscaled by a power of two at load (the same
/// as dropping its top mip levels); a KTX2 block-compressed one is read and
/// uploaded from its first level that fits ([`capped_ktx2_level`]). 0 = no
/// cap, the default. Read when a load is asked, so it applies to models loaded
/// after it is set. A 4096 px RGBA texture with mips is 85 MB; at 2048 it is
/// 21 MB.
#[cfg(not(test))]
static MAX_MODEL_TEXTURE_SIZE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

// The unit tests load models side by side in one process: a cap set by one
// of them counts on its own thread only.
#[cfg(test)]
thread_local! {
    static TEST_CAP: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

pub fn set_max_model_texture_size(px: u32) {
    #[cfg(not(test))]
    MAX_MODEL_TEXTURE_SIZE.store(px, std::sync::atomic::Ordering::Relaxed);
    #[cfg(test)]
    TEST_CAP.set(px);
}

pub fn max_model_texture_size() -> u32 {
    #[cfg(not(test))]
    return MAX_MODEL_TEXTURE_SIZE.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(test)]
    TEST_CAP.get()
}

/// The size an image of `w` x `h` is decoded to under a `cap` (0 = none):
/// halved until its larger edge fits, never below 1 px.
pub fn capped_texture_size(w: u32, h: u32, cap: u32) -> (u32, u32) {
    let (mut w, mut h) = (w, h);
    if cap == 0 {
        return (w, h);
    }
    while w.max(h) > cap && (w > 1 || h > 1) {
        w = (w / 2).max(1);
        h = (h / 2).max(1);
    }
    (w, h)
}

/// How many top levels of a KTX2 image (its shape is enough: the levels may be
/// empty) a `cap` leaves out: up to the first level whose larger edge fits.
/// The file's last level always stays, so one with too few levels keeps more
/// than the cap. So does one whose level that fits is not whole blocks: a
/// compressed texture's base has to be on Direct3D 12 and WebGPU, and the
/// nearest larger level that is one is kept. An image whose own size is not
/// whole blocks has no such level to keep to and follows the cap alone.
pub fn capped_ktx2_level(image: &CompressedImage, cap: u32) -> u32 {
    let (block_width, block_height) = image.format.block_size();
    let whole = image.width % block_width == 0 && image.height % block_height == 0;
    levels_to_drop(
        image.width,
        image.height,
        image.levels.len() as u32,
        if whole {
            (block_width, block_height)
        } else {
            (1, 1)
        },
        ArrayDetail {
            drop_levels: 0,
            max_size: cap,
        },
    )
}

#[cfg(test)]
mod texture_cap_tests {
    use super::{capped_ktx2_level, capped_texture_size};
    use crate::compressed_texture::{BlockFormat, CompressedImage};

    fn level(block: u8, width: u32, height: u32, levels: usize, cap: u32) -> u32 {
        let shape = CompressedImage {
            format: BlockFormat::Astc {
                width: block,
                height: block,
            },
            width,
            height,
            srgb: false,
            levels: vec![Vec::new(); levels],
        };
        capped_ktx2_level(&shape, cap)
    }

    #[test]
    fn blocks_start_at_the_first_level_that_fits() {
        assert_eq!(level(4, 16384, 8192, 15, 0), 0, "no cap");
        assert_eq!(level(4, 16384, 8192, 15, 16384), 0);
        assert_eq!(level(4, 16384, 8192, 15, 4096), 2);
        assert_eq!(level(4, 16384, 8192, 15, 2048), 3);
        assert_eq!(level(4, 1024, 4096, 13, 2048), 1, "the larger edge counts");
        assert_eq!(level(4, 4096, 4096, 13, 3000), 1, "never above the cap");
        // the same step a decoded image of the size takes
        assert_eq!(capped_texture_size(4096, 4096, 3000), (2048, 2048));
    }

    #[test]
    fn a_level_is_always_left_and_its_base_is_whole_blocks() {
        assert_eq!(level(4, 4096, 4096, 1, 1024), 0, "one level");
        assert_eq!(
            level(4, 4096, 4096, 2, 1024),
            1,
            "the last of a short chain"
        );
        assert_eq!(level(4, 64, 64, 7, 1), 4, "4x4, not 2x2 or 1x1");
        assert_eq!(level(4, 4096, 16, 13, 256), 2, "1024x4, not 512x2");
        assert_eq!(level(4, 600, 360, 10, 200), 1, "300x180, not 150x90");
        assert_eq!(
            level(6, 6144, 6144, 13, 2048),
            2,
            "1536 is whole 6x6 blocks"
        );
        // never whole blocks at any size: the cap alone decides
        assert_eq!(level(6, 4096, 4096, 13, 2048), 1);
        assert_eq!(level(4, 1001, 999, 10, 256), 2);
    }

    #[test]
    fn halves_until_the_larger_edge_fits() {
        assert_eq!(capped_texture_size(4096, 4096, 2048), (2048, 2048));
        assert_eq!(capped_texture_size(4096, 2048, 1024), (1024, 512));
        assert_eq!(capped_texture_size(3000, 1000, 2048), (1500, 500));
        assert_eq!(capped_texture_size(4096, 1, 1024), (1024, 1));
    }

    #[test]
    fn no_cap_or_a_small_image_is_left_alone() {
        assert_eq!(capped_texture_size(4096, 4096, 0), (4096, 4096));
        assert_eq!(capped_texture_size(512, 256, 2048), (512, 256));
    }
}
