//! A platform upscaler: reconstruction and upscale of a jittered frame by the platform (MetalFX on
//! Bloom's Metal), in place of Bloom's own TAA and upscale (docs/rfc/0003-platform-upscaler.md).
//! The names say what it does, never whose it is: a backend without one declares
//! `pub enum PlatformUpscaler {}`, so the renderer's `Option<PlatformUpscaler>` is always `None`
//! there and its branch compiles to nothing.

use super::{TextureFormat, TextureUsages};

/// A width and height in pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Extent2d {
    pub width: u32,
    pub height: u32,
}

/// What the device's platform upscaler takes. Scales are input size over output size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlatformUpscalerLimits {
    /// The smallest input/output ratio the device takes.
    pub min_scale: f32,
    /// The largest; 1.0 when it can run as an anti-aliaser at native size.
    pub max_scale: f32,
    /// Takes a per-pixel "trust the current frame" mask (0..1, 1 ignores history).
    pub reactive_mask: bool,
    /// The usages the input textures (colour, depth, motion, reactive) must have been made with.
    pub input_usage: TextureUsages,
    /// The usages the output texture must have been made with.
    pub output_usage: TextureUsages,
}

/// One upscaler: sizes and formats are fixed at creation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlatformUpscalerDescriptor {
    /// The input textures' size: the render targets' size at the largest scale used.
    pub max_input: Extent2d,
    pub output: Extent2d,
    pub color: TextureFormat,
    pub depth: TextureFormat,
    pub motion: TextureFormat,
    pub output_format: TextureFormat,
    /// The reactive mask's format, if one is given each frame.
    pub reactive: Option<TextureFormat>,
    /// The input content may vary per frame inside these scales (input/output), within
    /// `max_input`, without recreating the upscaler or losing its history.
    pub dynamic_scale: Option<(f32, f32)>,
}

/// One frame's upscale.
#[derive(Debug)]
pub struct PlatformUpscaleInputs<'a> {
    /// Jittered, linear colour at input size.
    pub color: &'a super::super::Texture,
    pub depth: &'a super::super::Texture,
    /// Per pixel, times `motion_scale`, the offset in input pixels to the pixel's place in the
    /// previous frame.
    pub motion: &'a super::super::Texture,
    pub reactive: Option<&'a super::super::Texture>,
    /// A 1x1 R16Float whose R multiplies the colour; none means 1.
    pub exposure: Option<&'a super::super::Texture>,
    /// At output size, made with `PlatformUpscalerLimits::output_usage`.
    pub output: &'a super::super::Texture,
    /// This frame's content size, inside `max_input`; `max_input` when the scale is fixed.
    pub input_size: Extent2d,
    /// The sub-pixel offset the colour was rendered with, in input pixels, in the convention
    /// MetalFX documents (`jitterOffsetX/Y`).
    pub jitter_px: [f32; 2],
    pub motion_scale: [f32; 2],
    /// Whether depth 0 is far.
    pub depth_reversed: bool,
    /// Discard the history (a cut, a resize, a scale change).
    pub reset: bool,
}
