//! When the cached shadows of alpha-cut casters are drawn again after a level swap.
//!
//! A cached shadow (a sun cascade's static depth, a lamp's cube face, a virtual page) keeps the
//! outline its casters had when it was drawn. A sharper base texture changes that outline, so
//! such a caster carries its texture's count of raises (`ShadowDrawEntry::cut`), and a cache
//! drawn with another count is stale. Only casters with a cutoff carry it: a solid one's shadow
//! does not depend on its texture. A texture that gives levels back is not counted: a shadow
//! drawn from more detail is still right. A texture whose texels a game writes anew in place
//! (`Renderer::update_texture` and the like) counts as raised.
//!
//! While a scene loads, textures are raised frame after frame. The counts therefore change
//! together, at most once in [`INTERVAL`] shadow passes; the first raise after a quiet time is
//! counted at once.

use crate::renderer::Renderer;
use std::collections::HashMap;

/// Shadow passes between two changes of the counts (as a lamp's face waits between rebuilds).
const INTERVAL: u32 = 30;

#[derive(Default)]
pub(super) struct CutShadows {
    /// Slots raised, whose scene nodes may still bind the old texture.
    raised: Vec<u32>,
    /// Slots raised and bound, not counted yet.
    bound: Vec<u32>,
    cuts: HashMap<u32, u32>,
    /// Shadow passes until the counts may change again.
    wait: u32,
}

impl CutShadows {
    pub(super) fn raised(&mut self, slot: u32) {
        // (once each: a texture may be written every frame, and without shadows no pass empties these)
        if !self.raised.contains(&slot) {
            self.raised.push(slot);
        }
    }

    /// The scene's nodes bind the new textures from here on.
    pub(super) fn rebound(&mut self) {
        for slot in self.raised.drain(..) {
            if !self.bound.contains(&slot) {
                self.bound.push(slot);
            }
        }
    }

    fn pass(&mut self) {
        self.wait = self.wait.saturating_sub(1);
        if self.wait > 0 || self.bound.is_empty() {
            return;
        }
        self.wait = INTERVAL;
        for slot in self.bound.drain(..) {
            let cut = self.cuts.entry(slot).or_insert(0);
            *cut = cut.wrapping_add(1).max(1);
        }
    }
}

impl Renderer {
    /// Once a shadow pass, before its casters are listed.
    pub(in crate::renderer) fn count_cut_shadows(&mut self) {
        self.texture_streaming.cut_shadows.pass();
    }

    /// The texels of `slot` were written anew in place: the cached shadows they cut are stale.
    pub(in crate::renderer) fn note_texels_written(&mut self, slot: u32) {
        self.texture_streaming.cut_shadows.raised(slot);
    }

    /// `ShadowDrawEntry::cut` of a caster with base texture `slot`; 0 without a cutout.
    pub(in crate::renderer) fn shadow_cut(&self, slot: u32, cutout_idx: i32) -> u32 {
        if cutout_idx < 0 {
            return 0;
        }
        let cuts = &self.texture_streaming.cut_shadows.cuts;
        cuts.get(&slot).copied().unwrap_or(0)
    }
}
