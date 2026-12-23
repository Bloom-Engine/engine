//! How much of a material's texture array a device keeps (issue #836).
//!
//! A model's textures are capped by the device class (`setMaxTextureSize`, `device_class.rs`): a
//! larger one is halved until it fits, which is the same as dropping its top mip levels. Texture
//! arrays get the same rule, plus a number of top levels dropped on the low class:
//!
//! - a cooked array (`loadTextureArray`) keeps its cooked chain from the first level kept down, so
//!   nothing is cooked twice;
//! - an array built from image files (`createTextureArrayFromFiles`) has its layers halved as many
//!   times when they are decoded;
//! - a cooked fabric (`registerCookedFabric`) loses the top levels of its three maps alike.
//!
//! Arrays a game builds from its own texels (`createTextureArrayFromTexels`, a splat map, say) are
//! left as they are: their size is the game's data.
//!
//! Unless the game set it, the cap is the one model textures have now: the class's, or the game's
//! own `setMaxTextureSize`. A game that calls `setTextureArrayDetail` pins both numbers for arrays
//! (`quality_pins::Knob::TextureArrayDetail`), and the class leaves them.

use crate::device_class::DeviceClass;
use crate::quality_pins::{self, Knob};
use std::sync::atomic::{AtomicU32, Ordering};

/// What an array loses at load.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArrayDetail {
    /// Top mip levels left out.
    pub drop_levels: u32,
    /// The largest edge kept, in texels: more levels are left out until the first one fits. 0, none.
    pub max_size: u32,
}

/// The levels the class drops (`ClassSettings::texture_array_drop_levels`); 0 until a class sets it.
static CLASS_DROP: AtomicU32 = AtomicU32::new(0);
/// The game's own (`setTextureArrayDetail`), read only once the knob is pinned.
static GAME_DROP: AtomicU32 = AtomicU32::new(0);
static GAME_MAX: AtomicU32 = AtomicU32::new(0);

/// The top levels a class drops from every texture array: one on the low class, whose memory is
/// smallest (a 2048 array of 8 BC7 layers is 43 MiB with its mips, 11 MiB without its top level);
/// none elsewhere, where the class's size cap is all.
pub const fn class_drop_levels(class: DeviceClass) -> u32 {
    match class {
        DeviceClass::MobileLow => 1,
        DeviceClass::Desktop | DeviceClass::MobileMid | DeviceClass::MobileHigh => 0,
    }
}

/// The device class's drop (called before the renderer is built, unless the game pinned the knob).
pub fn set_class_drop_levels(levels: u32) {
    CLASS_DROP.store(levels, Ordering::Relaxed);
}

/// The game's own detail (`setTextureArrayDetail`). Pins the knob: the class leaves it from now on.
pub fn set_game_detail(detail: ArrayDetail) {
    GAME_DROP.store(detail.drop_levels, Ordering::Relaxed);
    GAME_MAX.store(detail.max_size, Ordering::Relaxed);
    quality_pins::pin(Knob::TextureArrayDetail);
}

/// The detail arrays loaded now get.
pub fn current() -> ArrayDetail {
    let game = quality_pins::is_pinned(Knob::TextureArrayDetail).then(|| ArrayDetail {
        drop_levels: GAME_DROP.load(Ordering::Relaxed),
        max_size: GAME_MAX.load(Ordering::Relaxed),
    });
    resolve(
        game,
        CLASS_DROP.load(Ordering::Relaxed),
        crate::models::max_model_texture_size(),
    )
}

/// The game's detail if it set one; else the class's drop under the cap model textures have.
pub fn resolve(game: Option<ArrayDetail>, class_drop: u32, model_cap: u32) -> ArrayDetail {
    game.unwrap_or(ArrayDetail {
        drop_levels: class_drop,
        max_size: model_cap,
    })
}

/// How many top levels a `width` x `height` array of `levels` levels loses under `detail`. Never
/// its last level, and never so many that the first one kept is not whole `block`s: Direct3D 12
/// and WebGPU make no compressed texture of another size, so a block-compressed array keeps a
/// larger level than asked rather than none. `block` is (1, 1) for texels that are not blocks.
pub fn levels_to_drop(
    width: u32,
    height: u32,
    levels: u32,
    block: (u32, u32),
    detail: ArrayDetail,
) -> u32 {
    let last = levels.saturating_sub(1);
    let size = |level: u32| ((width >> level).max(1), (height >> level).max(1));
    let mut drop = detail.drop_levels.min(last);
    if detail.max_size > 0 {
        while drop < last && {
            let (w, h) = size(drop);
            w.max(h) > detail.max_size
        } {
            drop += 1;
        }
    }
    while drop > 0 && {
        let (w, h) = size(drop);
        w % block.0 != 0 || h % block.1 != 0
    } {
        drop -= 1;
    }
    drop
}

/// The full chain's length for `width` x `height`.
pub fn full_chain(width: u32, height: u32) -> u32 {
    u32::BITS - width.max(height).max(1).leading_zeros()
}

/// One RGBA8 image box-filtered to half its size (each side at least 1), averaging the stored bytes.
pub fn halve_rgba8(texels: &[u8], width: u32, height: u32) -> (Vec<u8>, u32, u32) {
    let (pw, ph) = (width as usize, height as usize);
    let (nw, nh) = ((pw / 2).max(1), (ph / 2).max(1));
    let mut next = vec![0u8; nw * nh * 4];
    for y in 0..nh {
        let y0 = (y * 2).min(ph - 1);
        let y1 = (y * 2 + 1).min(ph - 1);
        for x in 0..nw {
            let x0 = (x * 2).min(pw - 1);
            let x1 = (x * 2 + 1).min(pw - 1);
            let o = (y * nw + x) * 4;
            for c in 0..4 {
                let sum = u32::from(texels[(y0 * pw + x0) * 4 + c])
                    + u32::from(texels[(y0 * pw + x1) * 4 + c])
                    + u32::from(texels[(y1 * pw + x0) * 4 + c])
                    + u32::from(texels[(y1 * pw + x1) * 4 + c]);
                next[o + c] = ((sum + 2) / 4) as u8;
            }
        }
    }
    (next, nw as u32, nh as u32)
}

/// Decoded RGBA8 layers as `detail` keeps them: each halved as often as the first layer's size
/// asks, so layers of one size stay of one size. A layer whose bytes are not its size is left for
/// the caller to refuse. Returns how many levels were dropped.
pub fn shrink_layers(layers: &mut [(Vec<u8>, u32, u32)], detail: ArrayDetail) -> u32 {
    let Some(&(_, width, height)) = layers.first() else {
        return 0;
    };
    let drop = levels_to_drop(width, height, full_chain(width, height), (1, 1), detail);
    for (texels, w, h) in layers.iter_mut() {
        if texels.len() != *w as usize * *h as usize * 4 {
            continue;
        }
        for _ in 0..drop {
            let (next, nw, nh) = halve_rgba8(texels, *w, *h);
            (*texels, *w, *h) = (next, nw, nh);
        }
    }
    drop
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device_class::class_settings;

    const NONE: ArrayDetail = ArrayDetail {
        drop_levels: 0,
        max_size: 0,
    };

    fn detail(drop_levels: u32, max_size: u32) -> ArrayDetail {
        ArrayDetail {
            drop_levels,
            max_size,
        }
    }

    /// What each class does to an array with every level, at 4096 and at 1024, on a device with
    /// `gib` of memory. The cap is the class's model-texture cap.
    fn dropped(class: DeviceClass, gib: u64, side: u32) -> u32 {
        let (drop, cap) = match class_settings(class, Some(gib << 30)) {
            Some(settings) => (
                settings.texture_array_drop_levels,
                settings.max_texture_size.unwrap_or(0),
            ),
            None => (0, 0),
        };
        let detail = resolve(None, drop, cap);
        levels_to_drop(side, side, full_chain(side, side), (4, 4), detail)
    }

    #[test]
    fn each_class_drops_its_levels() {
        // Desktop keeps every level, whatever the size.
        assert_eq!(dropped(DeviceClass::Desktop, 64, 4096), 0);
        assert_eq!(dropped(DeviceClass::Desktop, 64, 1024), 0);
        // Low: one level, then the cap (1024 under 4.5 GiB, else 2048).
        assert_eq!(dropped(DeviceClass::MobileLow, 3, 4096), 2);
        assert_eq!(dropped(DeviceClass::MobileLow, 6, 4096), 1);
        assert_eq!(dropped(DeviceClass::MobileLow, 6, 1024), 1);
        assert_eq!(dropped(DeviceClass::MobileLow, 3, 1024), 1);
        // Mid: the 2048 cap only.
        assert_eq!(dropped(DeviceClass::MobileMid, 6, 4096), 1);
        assert_eq!(dropped(DeviceClass::MobileMid, 6, 2048), 0);
        // High: 4096 with memory, 2048 without.
        assert_eq!(dropped(DeviceClass::MobileHigh, 8, 4096), 0);
        assert_eq!(dropped(DeviceClass::MobileHigh, 4, 4096), 1);
        for class in [
            DeviceClass::Desktop,
            DeviceClass::MobileLow,
            DeviceClass::MobileMid,
            DeviceClass::MobileHigh,
        ] {
            let settings = class_settings(class, Some(6 << 30));
            let drop = settings.map_or(0, |s| s.texture_array_drop_levels);
            assert_eq!(drop, class_drop_levels(class), "{class:?}");
        }
    }

    #[test]
    fn the_games_detail_wins_over_the_class_and_the_model_cap() {
        let game = detail(0, 0);
        assert_eq!(resolve(Some(game), 1, 1024), game);
        assert_eq!(resolve(Some(detail(3, 512)), 0, 0), detail(3, 512));
        // Not pinned: the class's drop and the cap model textures have (the class's or the game's
        // own setMaxTextureSize).
        assert_eq!(resolve(None, 1, 1024), detail(1, 1024));
        assert_eq!(resolve(None, 0, 0), NONE);
        let side = 4096;
        let chain = full_chain(side, side);
        let kept = |d| side >> levels_to_drop(side, side, chain, (4, 4), d);
        assert_eq!(kept(resolve(Some(game), 1, 1024)), 4096);
        assert_eq!(kept(resolve(None, 1, 1024)), 1024);
    }

    #[test]
    fn the_pin_is_the_knob_of_texture_arrays_alone() {
        let pins = crate::quality_pins::Pins::new();
        pins.pin(Knob::TextureArrayDetail);
        assert!(!pins.is_pinned(Knob::MaxTextureSize));
        assert_eq!(pins.labels(), "texture-array-detail");
    }

    #[test]
    fn the_cap_drops_until_the_first_level_fits() {
        let chain = full_chain(4096, 1024);
        assert_eq!(chain, 13);
        assert_eq!(
            levels_to_drop(4096, 1024, chain, (4, 4), detail(0, 2048)),
            1
        );
        assert_eq!(
            levels_to_drop(4096, 1024, chain, (4, 4), detail(0, 4096)),
            0
        );
        assert_eq!(
            levels_to_drop(4096, 1024, chain, (4, 4), detail(2, 4096)),
            2
        );
        assert_eq!(
            levels_to_drop(4096, 1024, chain, (1, 1), detail(0, 3000)),
            1
        );
        assert_eq!(levels_to_drop(4096, 1024, chain, (1, 1), NONE), 0);
    }

    #[test]
    fn compressed_arrays_keep_whole_blocks_and_their_last_level() {
        // 16x8 in 4x4 blocks with every level (5): 8x4 is whole blocks, 4x2 is not.
        assert_eq!(levels_to_drop(16, 8, 5, (4, 4), detail(1, 0)), 1);
        assert_eq!(levels_to_drop(16, 8, 5, (4, 4), detail(2, 0)), 1);
        assert_eq!(levels_to_drop(16, 8, 5, (4, 4), detail(9, 0)), 1);
        assert_eq!(levels_to_drop(16, 8, 5, (4, 4), detail(0, 1)), 1);
        // Texels that are no blocks go down to the last level, never past it.
        assert_eq!(levels_to_drop(16, 8, 5, (1, 1), detail(9, 0)), 4);
        // A chain cooked without its small levels keeps its last one.
        assert_eq!(levels_to_drop(64, 64, 2, (4, 4), detail(5, 0)), 1);
        assert_eq!(levels_to_drop(64, 64, 1, (4, 4), detail(5, 0)), 0);
        // 6x6 blocks: 48, 24, 12 and 6 are whole, 3 is not, so asking for 4 stops at 6.
        assert_eq!(levels_to_drop(48, 48, 6, (6, 6), detail(2, 0)), 2);
        assert_eq!(levels_to_drop(48, 48, 6, (6, 6), detail(4, 0)), 3);
    }

    #[test]
    fn decoded_layers_are_halved_alike() {
        let grey = |value: u8, side: u32| (vec![value; (side * side * 4) as usize], side, side);
        let mut layers = vec![grey(10, 16), grey(200, 16), (vec![1; 3], 16, 16)];
        assert_eq!(shrink_layers(&mut layers, detail(1, 4)), 2);
        for (layer, value) in layers[..2].iter().zip([10, 200]) {
            assert_eq!((layer.1, layer.2), (4, 4));
            assert_eq!(layer.0, vec![value; 4 * 4 * 4]);
        }
        // The short layer is left for the caller to refuse.
        assert_eq!(layers[2], (vec![1; 3], 16, 16));
        assert_eq!(shrink_layers(&mut [], detail(1, 4)), 0);
        let mut kept = vec![grey(7, 8)];
        assert_eq!(shrink_layers(&mut kept, NONE), 0);
        assert_eq!(kept[0], grey(7, 8));
    }

    #[test]
    fn halving_averages_and_keeps_one_texel() {
        let texels = [
            0, 0, 0, 255, 255, 255, 255, 255, 100, 100, 100, 0, 101, 101, 101, 0,
        ];
        let (half, w, h) = halve_rgba8(&texels, 2, 2);
        assert_eq!((w, h), (1, 1));
        assert_eq!(half, [114, 114, 114, 128]);
        let (half, w, h) = halve_rgba8(&texels, 4, 1);
        assert_eq!((w, h), (2, 1));
        assert_eq!(half, [128, 128, 128, 255, 101, 101, 101, 0]);
    }
}
