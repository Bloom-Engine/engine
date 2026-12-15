//! Textures and views.

use super::queue::Shared;
use crate::gpu::life::Life;
use crate::gpu::metal::{self, convert, Kept};
use crate::gpu::Label;
use crate::gpu::{
    Extent3d, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages,
    TextureViewDescriptor, TextureViewDimension,
};
use objc2_foundation::{NSRange, NSString};
use objc2_metal::*;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct Texture(Kept<metal::Texture>, Arc<Info>);

#[derive(Debug)]
struct Info {
    shared: Arc<Shared>,
    size: Extent3d,
    mips: u32,
    samples: u32,
    dimension: TextureDimension,
    format: TextureFormat,
    usage: TextureUsages,
    /// Not used yet, and must read as zero (`fresh.rs`).
    fresh: AtomicBool,
    /// Destroyed (`destroy`).
    life: Life,
    /// Made by this backend (`new`), not a drawable: its memory may be emptied (`destroy`).
    ours: bool,
}

/// Part of a texture, or all of it. The same for as long as it lives.
#[derive(Clone, Debug)]
pub struct TextureView(Kept<metal::Texture>, Texture, Parts);

/// The mips and the layers of its texture a view shows.
type Parts = (std::ops::Range<u32>, std::ops::Range<u32>);

impl PartialEq for Texture {
    fn eq(&self, other: &Self) -> bool {
        self.0.same(&other.0)
    }
}
impl Eq for Texture {}

impl PartialEq for TextureView {
    fn eq(&self, other: &Self) -> bool {
        self.0.same(&other.0)
    }
}
impl Eq for TextureView {}

impl Texture {
    /// Not zeroed: that is the caller's.
    pub(super) fn new(shared: &Arc<Shared>, desc: &TextureDescriptor<'_>) -> Self {
        Self::try_new(shared, desc).unwrap_or_else(|| panic!("gpu: no texture {:?}", desc.label))
    }

    /// None where Metal makes none (`metal::try_new_texture`).
    pub(super) fn try_new(shared: &Arc<Shared>, desc: &TextureDescriptor<'_>) -> Option<Self> {
        let raw = metal::try_new_texture(&shared.raw, desc)?;
        let mut texture = Self::of(shared, raw, desc);
        Arc::get_mut(&mut texture.1)
            .expect("gpu: a new texture")
            .ours = true;
        Some(texture)
    }

    pub(super) fn of(
        shared: &Arc<Shared>,
        raw: metal::Texture,
        desc: &crate::gpu::TextureDescriptor<'_>,
    ) -> Self {
        let bytes = MTLAllocation::allocatedSize(&*raw);
        let mut with = shared.count(|c| &c.textures, Some((|c| &c.texture_memory, bytes)));
        let kind = crate::gpu::memory::Kind::Texture;
        with.push(Box::new(crate::gpu::memory::Held::new(kind, bytes)));
        Self(
            Kept::with(&shared.list, raw, with),
            Arc::new(Info {
                shared: shared.clone(),
                size: desc.size,
                mips: desc.mip_level_count,
                samples: desc.sample_count,
                dimension: desc.dimension,
                format: desc.format,
                usage: desc.usage,
                fresh: AtomicBool::new(false),
                life: Life::default(),
                ours: false,
            }),
        )
    }

    pub(crate) fn life(&self) -> &Life {
        &self.1.life
    }

    /// WebGPU's `destroy`. With `Validation::Full`, its memory is emptied once the work submitted
    /// so far is done, and a command buffer that names it is refused (`life.rs`). Without it
    /// nothing is freed early: the memory goes with the last handle. A drawable is only marked.
    pub fn destroy(&self) {
        let shared = &self.1.shared;
        if self.1.life.destroy() && self.1.ours && shared.errors.full() {
            let texture = (*self.0).clone();
            shared.list.push(Box::new(metal::Purge::Texture(texture)));
        }
    }

    pub(super) fn raw(&self) -> &metal::Texture {
        &self.0
    }

    pub(super) fn reads_as_zero(&self) {
        self.1.fresh.store(true, Relaxed);
    }

    #[inline(always)]
    pub(super) fn is_fresh(&self) -> bool {
        self.1.fresh.load(Relaxed)
    }

    pub(super) fn settled(&self) {
        self.1.fresh.store(false, Relaxed);
    }

    /// One mip, one layer.
    pub(super) fn is_one_image(&self) -> bool {
        self.1.mips == 1 && self.1.size.depth_or_array_layers == 1
    }

    pub(super) fn desc(&self) -> TextureDescriptor<'static> {
        TextureDescriptor {
            label: None,
            size: self.1.size,
            mip_level_count: self.1.mips,
            sample_count: self.1.samples,
            dimension: self.1.dimension,
            format: self.1.format,
            usage: self.1.usage,
            view_formats: &[],
        }
    }

    pub fn size(&self) -> Extent3d {
        self.1.size
    }

    pub fn width(&self) -> u32 {
        self.1.size.width
    }

    pub fn height(&self) -> u32 {
        self.1.size.height
    }

    pub fn depth_or_array_layers(&self) -> u32 {
        self.1.size.depth_or_array_layers
    }

    pub fn mip_level_count(&self) -> u32 {
        self.1.mips
    }

    pub fn sample_count(&self) -> u32 {
        self.1.samples
    }

    pub fn dimension(&self) -> TextureDimension {
        self.1.dimension
    }

    pub fn format(&self) -> TextureFormat {
        self.1.format
    }

    pub fn usage(&self) -> TextureUsages {
        self.1.usage
    }

    pub(super) fn mip_size(&self, level: u32) -> Extent3d {
        self.size().mip_level_size(level, self.dimension())
    }

    pub fn as_image_copy(&self) -> crate::gpu::TexelCopyTextureInfo<'_> {
        crate::gpu::TexelCopyTextureInfo {
            texture: self,
            mip_level: 0,
            origin: crate::gpu::Origin3d::ZERO,
            aspect: crate::gpu::TextureAspect::All,
        }
    }

    pub fn create_view(&self, desc: &TextureViewDescriptor<'_>) -> TextureView {
        let info = &*self.1;
        let all_layers = match info.dimension {
            TextureDimension::D3 => 1,
            _ => info.size.depth_or_array_layers,
        };
        let mips = desc
            .mip_level_count
            .unwrap_or(info.mips - desc.base_mip_level);
        let layers = desc
            .array_layer_count
            .unwrap_or_else(|| match desc.dimension {
                Some(TextureViewDimension::D2) => 1,
                Some(TextureViewDimension::Cube) => 6,
                _ => all_layers - desc.base_array_layer,
            });
        let dimension = desc.dimension.unwrap_or(match info.dimension {
            TextureDimension::D1 => TextureViewDimension::D1,
            TextureDimension::D2 if layers == 1 => TextureViewDimension::D2,
            TextureDimension::D2 => TextureViewDimension::D2Array,
            TextureDimension::D3 => TextureViewDimension::D3,
        });
        let ty = convert::texture_type(dimension, info.samples > 1);
        let format = desc.format.unwrap_or(info.format);
        let whole = mips == info.mips && layers == all_layers;
        let parts = (
            desc.base_mip_level..desc.base_mip_level + mips,
            desc.base_array_layer..desc.base_array_layer + layers,
        );
        if whole && format == info.format && ty == self.0.textureType() {
            return TextureView(self.0.clone(), self.clone(), parts);
        }
        let view = objc2::rc::autoreleasepool(|_| {
            let view = unsafe {
                self.0
                    .newTextureViewWithPixelFormat_textureType_levels_slices(
                        convert::format(format),
                        ty,
                        NSRange::new(desc.base_mip_level as usize, mips as usize),
                        NSRange::new(desc.base_array_layer as usize, layers as usize),
                    )
            };
            let view = view.unwrap_or_else(|| panic!("gpu: no view {desc:?} of {info:?}"));
            set_label(&view, desc.label);
            view
        });
        let with = info.shared.count(|c| &c.texture_views, None);
        let view = Kept::with(&info.shared.list, view.into(), with);
        TextureView(view, self.clone(), parts)
    }
}

fn set_label(texture: &objc2::runtime::ProtocolObject<dyn MTLTexture>, label: Label<'_>) {
    if let Some(label) = label {
        texture.setLabel(Some(&NSString::from_str(label)));
    }
}

impl TextureView {
    pub(super) fn raw(&self) -> &metal::Texture {
        &self.0
    }

    pub fn texture(&self) -> &Texture {
        &self.1
    }

    /// The part of its texture it shows (gpu/usage_check.rs); `drawn`: the one mip drawn to.
    pub(super) fn part(&self, drawn: bool) -> crate::gpu::usage_check::Part {
        let (mips, layers) = self.2.clone();
        let mips = match drawn {
            true => mips.start..mips.start + 1,
            false => mips,
        };
        let texture = Arc::as_ptr(&(self.1).1) as usize;
        crate::gpu::usage_check::Part {
            texture,
            mips,
            layers,
        }
    }
}
