//! A texture bound to a shader and drawn to in one render pass, refused by Bloom's own backends
//! (issue 402).
//!
//! wgpu refuses such a pass (conflicting usages, RESOURCE and COLOR_TARGET); Metal, Vulkan and
//! D3D12 draw it, with the texture in whichever state was asked for last, and the driver may draw
//! anything. On the same switch as the limit checks (`limit_check::on`: debug builds, and
//! `Diagnostics::checks`), a backend keeps what a pass draws to and compares each bind group set
//! in it; a part of a texture in both panics, naming the pass, the group and the parts. With
//! `Validation::Full` on the device it is checked too, and is a validation error that makes the
//! command buffer invalid instead (`Pass::full`), as WebGPU's is. Parts that do not meet (another
//! mip of a chain, another layer) are allowed, as in wgpu. A depth target the pass only reads in
//! all its aspects is not drawn to.

use std::ops::Range;

/// A part of a texture: the address of the backend's state for the texture (the same texture
/// gives the same address in one backend), its mips and its layers.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct Part {
    pub texture: usize,
    pub mips: Range<u32>,
    pub layers: Range<u32>,
}

impl Part {
    pub fn meets(&self, other: &Part) -> bool {
        let meet = |a: &Range<u32>, b: &Range<u32>| a.start < b.end && b.start < a.end;
        self.texture == other.texture
            && meet(&self.mips, &other.mips)
            && meet(&self.layers, &other.layers)
    }
}

/// What a render pass draws to, kept while the checks are on.
#[derive(Debug)]
pub(crate) struct Pass {
    label: Option<Box<str>>,
    attached: Vec<Part>,
    /// With `Validation::Full`: a refusal is a validation error, not a panic.
    full: bool,
}

impl Pass {
    /// None when the checks are off and `full` (the device's `Validation::Full`) is false.
    pub fn new(
        label: Option<&str>,
        attached: impl IntoIterator<Item = Part>,
        full: bool,
    ) -> Option<Self> {
        (full || super::limit_check::on()).then(|| Pass {
            label: label.map(Into::into),
            attached: attached.into_iter().collect(),
            full,
        })
    }

    /// A refusal is a validation error (`Validation::Full`), not a panic (`Diagnostics::checks`).
    pub fn full(&self) -> bool {
        self.full
    }

    /// A bind group set at `index` in the pass: refused if it shows a part the pass draws to.
    pub fn bind<'a>(
        &self,
        index: u32,
        group: Option<&str>,
        bound: impl IntoIterator<Item = &'a Part>,
    ) -> Result<(), String> {
        for part in bound {
            if let Some(drawn) = self.attached.iter().find(|a| a.meets(part)) {
                return Err(format!(
                    "gpu: render pass `{}` binds in group {index} (bind group `{}`) mips {:?}, \
                     layers {:?} of a texture it draws to (mips {:?}, layers {:?}); a texture \
                     is read or drawn to in a pass, not both (gpu/usage_check.rs)",
                    self.label.as_deref().unwrap_or("(unlabeled)"),
                    group.unwrap_or("(unlabeled)"),
                    part.mips,
                    part.layers,
                    drawn.mips,
                    drawn.layers,
                ));
            }
        }
        Ok(())
    }
}

/// A bind group's label, kept while the checks are on or `full` (`Validation::Full`).
pub(crate) fn label(label: Option<&str>, full: bool) -> Option<Box<str>> {
    (full || super::limit_check::on())
        .then(|| label.map(Into::into))
        .flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(texture: usize, mips: Range<u32>, layers: Range<u32>) -> Part {
        Part {
            texture,
            mips,
            layers,
        }
    }

    #[test]
    fn a_pass_binding_the_texture_it_draws_to_is_refused_by_name() {
        let pass = Pass {
            label: Some("scene".into()),
            attached: vec![part(1, 0..1, 0..1)],
            full: false,
        };
        let err = pass
            .bind(0, Some("inputs"), &[part(1, 0..1, 0..1)])
            .unwrap_err();
        assert!(
            err.contains("render pass `scene` binds in group 0 (bind group `inputs`)"),
            "{err}"
        );
    }

    #[test]
    fn another_mip_layer_or_texture_is_allowed() {
        let pass = Pass {
            label: None,
            attached: vec![part(1, 2..3, 0..1)],
            full: false,
        };
        // A depth pyramid: mip 1 read while mip 2 is drawn.
        assert!(pass.bind(1, None, &[part(1, 1..2, 0..1)]).is_ok());
        assert!(pass.bind(1, None, &[part(1, 2..3, 1..2)]).is_ok());
        assert!(pass.bind(1, None, &[part(2, 2..3, 0..1)]).is_ok());
        // The whole chain bound meets the drawn mip.
        assert!(pass.bind(1, None, &[part(1, 0..8, 0..1)]).is_err());
    }
}
