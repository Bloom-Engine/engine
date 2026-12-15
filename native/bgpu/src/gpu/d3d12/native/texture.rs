//! Textures and views of them. A view holds the descriptors its texture's usages allow: a
//! shader resource view, an unordered access view, a render target or depth view. Bind groups
//! copy them into the shader-visible heap (`objects.rs`).

use super::convert;
use super::core::{lock, Core, Kept};
use super::descriptors::{Range as Views, Slot};
use super::recorder::{self, ImageState};
use super::surface::Swap;
use crate::gpu::life::Life;
use crate::gpu::{
    Extent3d, TextureAspect, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages,
    TextureViewDescriptor, TextureViewDimension,
};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex, Weak};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

#[derive(Debug)]
pub struct RawTexture {
    core: Arc<Core>,
    pub state: Arc<ImageState>,
    /// Bytes of device memory, 0 for a swap chain's.
    bytes: u64,
    /// Of a swap chain's texture: the swap chain, which lives as long as its textures are named.
    swap: Option<Arc<Swap>>,
    /// Of a swap chain's texture: its whole views by format, made once.
    views: Mutex<Vec<(TextureFormat, Kept<RawView>)>>,
}

impl Drop for RawTexture {
    fn drop(&mut self) {
        self.core.count(|c| &c.textures, -1);
        self.core
            .count(|c| &c.texture_memory, -(self.bytes as isize));
    }
}

#[derive(Debug)]
pub struct RawView {
    core: Arc<Core>,
    /// What shaders read.
    pub srv: Option<Slot>,
    /// What shaders write.
    pub uav: Option<Slot>,
    pub rtv: Option<Slot>,
    pub dsv: Option<Slot>,
    /// Of a view with `dsv`: what it shows, and its views to test against with the depth (1),
    /// the stencil (2) or both (3) read-only, each made when a pass first asks for it
    /// (`read_only_dsv`), so a view never drawn to read-only takes no more descriptors.
    read_only: Option<(Part, [std::sync::OnceLock<Slot>; 4])>,
    /// Of a view to draw to of a 32-bit integer texture: a view for unordered access, in the
    /// heap of views and its copy in the shader-visible heap, for a clear to a value a float
    /// cannot carry (`exact_clear`).
    pub clear: Option<(Slot, Views)>,
    pub mips: Range<u32>,
    /// Of a 3D texture: 0..1.
    pub layers: Range<u32>,
    pub format: TextureFormat,
    /// Of the view's first mip.
    pub width: u32,
    pub height: u32,
    _swap: Option<Arc<Swap>>,
}

impl Drop for RawView {
    fn drop(&mut self) {
        let core = &self.core;
        for (slot, heap) in [
            (self.srv, &core.views),
            (self.uav, &core.views),
            (self.rtv, &core.rtv),
            (self.dsv, &core.dsv),
        ] {
            if let Some(slot) = slot {
                heap.give_back(slot);
            }
        }
        if let Some((_, slots)) = &self.read_only {
            for slot in slots.iter().filter_map(|slot| slot.get()) {
                core.dsv.give_back(*slot);
            }
        }
        if let Some((slot, range)) = self.clear.take() {
            core.views.give_back(slot);
            core.gpu_heap.give_back(range);
        }
        core.count(|c| &c.texture_views, -1);
    }
}

#[derive(Clone, Debug)]
pub struct Texture(Kept<RawTexture>, Arc<Info>);

#[derive(Debug)]
pub(super) struct Info {
    /// False until it is cleared or written all over.
    zeroed: AtomicBool,
    size: Extent3d,
    mips: u32,
    samples: u32,
    dimension: TextureDimension,
    format: TextureFormat,
    usage: TextureUsages,
    /// Destroyed (`destroy`).
    life: Life,
}

#[derive(Clone, Debug)]
pub struct TextureView(Kept<RawView>, Texture);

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

/// Planes of the resource: every format with stencil is made with a depth plane too
/// (`Stencil8` is D24S8, `convert.rs`), and its stencil is plane 1.
pub fn planes(format: TextureFormat) -> u32 {
    match format.has_stencil_aspect() {
        true => 2,
        false => 1,
    }
}

/// A colour format of 32-bit integers (`Some(true)` when signed). `ClearRenderTargetView` takes
/// its colour as floats, so a clear to such an integer above 2^24 loses its low bits (123456789
/// reads back as 123456792; issue 329). A texture of one that is drawn to is also made for
/// unordered access, so `ClearUnorderedAccessViewUint` can clear it to the integer itself
/// (`exact_clear`). Narrower integers all fit a float exactly.
pub fn wide_integer(format: TextureFormat) -> Option<bool> {
    use TextureFormat as F;
    match format {
        F::R32Uint | F::Rg32Uint | F::Rgba32Uint => Some(false),
        F::R32Sint | F::Rg32Sint | F::Rgba32Sint => Some(true),
        _ => None,
    }
}

/// The words a render pass's clear of `view` to `color` must write, when a float clear would
/// write others; `None` when `ClearRenderTargetView` is exact (the visibility buffer's
/// u32::MAX is: 2^32 as a float saturates to it).
pub fn exact_clear(view: &RawView, color: crate::gpu::Color) -> Option<[u32; 4]> {
    let signed = wide_integer(view.format)?;
    view.clear.as_ref()?;
    let channels = [color.r, color.g, color.b, color.a];
    // `as` saturates, as the clear does.
    let word = |v: f64| match signed {
        true => v as i32 as u32,
        false => v as u32,
    };
    let words = channels.map(word);
    let float = channels.map(|v| word(v as f32 as f64));
    (float != words).then_some(words)
}

/// The resource's description.
pub fn resource_desc(desc: &TextureDescriptor<'_>) -> D3D12_RESOURCE_DESC1 {
    let mut flags = D3D12_RESOURCE_FLAG_NONE;
    let depth = desc.format.is_depth_stencil_format();
    // A depth texture is always one: it is cleared as one (`uploads.rs`).
    if desc.usage.contains(TextureUsages::RENDER_ATTACHMENT) || depth {
        flags |= match depth {
            true => D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            false => D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        };
    }
    let exact = desc.usage.contains(TextureUsages::RENDER_ATTACHMENT)
        && desc.sample_count == 1
        && wide_integer(desc.format).is_some();
    if desc.usage.contains(TextureUsages::STORAGE_BINDING) || exact {
        flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    }
    let shown = desc.usage.contains(TextureUsages::TEXTURE_BINDING);
    let cast = !desc.view_formats.is_empty();
    D3D12_RESOURCE_DESC1 {
        Dimension: match desc.dimension {
            TextureDimension::D1 => D3D12_RESOURCE_DIMENSION_TEXTURE1D,
            TextureDimension::D2 => D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            TextureDimension::D3 => D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        },
        Alignment: 0,
        Width: desc.size.width as u64,
        Height: desc.size.height,
        DepthOrArraySize: desc.size.depth_or_array_layers as u16,
        MipLevels: desc.mip_level_count as u16,
        Format: convert::resource_format(desc.format, shown, cast),
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: desc.sample_count,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: flags,
        SamplerFeedbackMipRegion: Default::default(),
    }
}

impl Texture {
    /// Not zeroed: that is the caller's.
    pub(super) fn new(core: &Arc<Core>, desc: &TextureDescriptor<'_>) -> Self {
        Self::try_new(core, desc).unwrap_or_else(|e| panic!("gpu: no texture {desc:?}: {e}"))
    }

    /// Not zeroed: that is the caller's. The error is the runtime's, for one it does not make: a
    /// size, usage or sample count the device has not, or no memory.
    pub(super) fn try_new(
        core: &Arc<Core>,
        desc: &TextureDescriptor<'_>,
    ) -> windows::core::Result<Self> {
        let resource = resource_desc(desc);
        let mut raw: Option<ID3D12Resource> = None;
        unsafe {
            core.raw.CreateCommittedResource3(
                &super::buffer::heap_properties(D3D12_HEAP_TYPE_DEFAULT),
                D3D12_HEAP_FLAG_CREATE_NOT_ZEROED,
                &resource,
                D3D12_BARRIER_LAYOUT_COMMON,
                None,
                None,
                None,
                &mut raw,
            )
        }?;
        let info = unsafe { core.raw.GetResourceAllocationInfo2(0, 1, &resource, None) };
        let raw = raw.expect("made");
        Ok(Self::of(core, raw, info.SizeInBytes, None, desc))
    }

    /// `bytes`: 0 for a texture that is not this backend's memory.
    pub(super) fn of(
        core: &Arc<Core>,
        raw: ID3D12Resource,
        bytes: u64,
        swap: Option<Arc<Swap>>,
        desc: &TextureDescriptor<'_>,
    ) -> Self {
        let layers = desc.array_layer_count();
        // A swap chain's buffer is in the layout of presenting, which is COMMON; a new texture
        // holds nothing worth keeping.
        let known = match swap {
            Some(_) => recorder::COMMON,
            None => recorder::UNDEFINED,
        };
        let planes = planes(desc.format);
        let state = ImageState::new(raw, planes, desc.mip_level_count, layers, known);
        core.count(|c| &c.textures, 1);
        core.count(|c| &c.texture_memory, bytes as isize);
        let texture = RawTexture {
            core: core.clone(),
            state,
            bytes,
            swap,
            views: Mutex::new(Vec::new()),
        };
        Self(
            Kept::new(core, texture),
            Arc::new(Info {
                zeroed: AtomicBool::new(false),
                size: desc.size,
                mips: desc.mip_level_count,
                samples: desc.sample_count,
                dimension: desc.dimension,
                format: desc.format,
                usage: desc.usage,
                life: Life::default(),
            }),
        )
    }

    pub(crate) fn life(&self) -> &Life {
        &self.1.life
    }

    /// WebGPU's `destroy`. Here it only marks the texture, with or without `Validation::Full`:
    /// writing it is an error from now on, and its memory goes with the last handle, as a
    /// committed resource's memory goes only with the resource (`life.rs`).
    pub fn destroy(&self) {
        self.1.life.destroy();
    }

    #[inline(always)]
    pub(super) fn raw(&self) -> &Kept<RawTexture> {
        &self.0
    }

    pub(super) fn resource(&self) -> &ID3D12Resource {
        &self.0.state.raw
    }

    pub(super) fn take_unzeroed(&self) -> bool {
        !self.1.zeroed.load(Relaxed) && !self.1.zeroed.swap(true, Relaxed)
    }

    pub(super) fn info(&self) -> Weak<Info> {
        Arc::downgrade(&self.1)
    }

    /// Layers of an array or a cube; 1 for a 3D texture.
    pub(super) fn layers(&self) -> u32 {
        self.0.state.layers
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
            aspect: TextureAspect::All,
        }
    }

    pub fn create_view(&self, desc: &TextureViewDescriptor<'_>) -> TextureView {
        let info = &*self.1;
        let all_layers = self.layers();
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
        let format = desc.format.unwrap_or(info.format);
        let kept = self.0.swap.is_some()
            && desc.base_mip_level == 0
            && desc.base_array_layer == 0
            && desc.mip_level_count.is_none()
            && desc.array_layer_count.is_none()
            && desc.dimension.is_none()
            && desc.usage.is_none()
            && desc.aspect == TextureAspect::All;
        if kept {
            let views = lock(&self.0.views);
            if let Some((_, view)) = views.iter().find(|(theirs, _)| *theirs == format) {
                return TextureView(view.clone(), self.clone());
            }
        }
        let core = self.0.core();
        let usage = desc.usage.unwrap_or(info.usage);
        let part = Part {
            mips: desc.base_mip_level..desc.base_mip_level + mips,
            layers: desc.base_array_layer..desc.base_array_layer + layers,
            dimension,
            format,
            aspect: desc.aspect,
            multisampled: info.samples > 1,
        };
        let resource = self.resource();
        let srv = usage
            .contains(TextureUsages::TEXTURE_BINDING)
            .then(|| part.srv(core, resource));
        let uav = usage
            .contains(TextureUsages::STORAGE_BINDING)
            .then(|| part.uav(core, resource));
        let attached = usage.contains(TextureUsages::RENDER_ATTACHMENT);
        let depth = format.is_depth_stencil_format();
        let rtv = (attached && !depth).then(|| part.rtv(core, resource));
        let dsv = (attached && depth).then(|| part.dsv(core, resource));
        // As `resource_desc` made it: one sample, a 32-bit integer format to draw to.
        let exact = rtv.is_some()
            && info.samples == 1
            && info.usage.contains(TextureUsages::RENDER_ATTACHMENT)
            && wide_integer(info.format).is_some()
            && wide_integer(format).is_some();
        let clear = exact.then(|| {
            let slot = part.uav(core, resource);
            let range = core.gpu_heap.take(1);
            unsafe {
                core.raw.CopyDescriptorsSimple(
                    1,
                    core.gpu_heap.cpu(range.start),
                    slot.handle,
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                )
            };
            (slot, range)
        });
        let size = self.mip_size(desc.base_mip_level);
        core.count(|c| &c.texture_views, 1);
        let view = RawView {
            core: core.clone(),
            srv,
            uav,
            rtv,
            read_only: dsv.is_some().then(|| (part.clone(), Default::default())),
            dsv,
            clear,
            mips: part.mips.clone(),
            layers: match info.dimension {
                TextureDimension::D3 => 0..1,
                _ => part.layers.clone(),
            },
            format,
            width: size.width,
            height: size.height,
            _swap: self.0.swap.clone().filter(|_| kept),
        };
        let view = Kept::new(core, view);
        if kept {
            lock(&self.0.views).push((format, view.clone()));
        }
        TextureView(view, self.clone())
    }
}

/// What a view shows of its texture.
#[derive(Clone, Debug)]
struct Part {
    mips: Range<u32>,
    layers: Range<u32>,
    dimension: TextureViewDimension,
    format: TextureFormat,
    aspect: TextureAspect,
    multisampled: bool,
}

impl Part {
    fn count(&self) -> (u32, u32) {
        (
            self.mips.end - self.mips.start,
            self.layers.end - self.layers.start,
        )
    }

    fn srv(&self, core: &Core, resource: &ID3D12Resource) -> Slot {
        let (mips, layers) = self.count();
        let (first_mip, first) = (self.mips.start, self.layers.start);
        let stencil = self.aspect == TextureAspect::StencilOnly;
        let mut desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: convert::shown_format(self.format, stencil),
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            ..Default::default()
        };
        // The stencil of a depth-stencil format is its second plane.
        let plane = stencil as u32 * (planes(self.format) - 1);
        use TextureViewDimension as D;
        match (self.dimension, self.multisampled) {
            (D::D1, _) => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1D;
                desc.Anonymous.Texture1D = D3D12_TEX1D_SRV {
                    MostDetailedMip: first_mip,
                    MipLevels: mips,
                    ResourceMinLODClamp: 0.0,
                };
            }
            (D::D2, false) => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
                desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV {
                    MostDetailedMip: first_mip,
                    MipLevels: mips,
                    FirstArraySlice: first,
                    ArraySize: 1,
                    PlaneSlice: plane,
                    ResourceMinLODClamp: 0.0,
                };
                // A 2D view of a texture with one layer is a 2D view, as wgpu makes it.
                if first == 0 {
                    desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
                    desc.Anonymous.Texture2D = D3D12_TEX2D_SRV {
                        MostDetailedMip: first_mip,
                        MipLevels: mips,
                        PlaneSlice: plane,
                        ResourceMinLODClamp: 0.0,
                    };
                }
            }
            (D::D2, true) => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMS;
            }
            (D::D2Array, false) => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
                desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV {
                    MostDetailedMip: first_mip,
                    MipLevels: mips,
                    FirstArraySlice: first,
                    ArraySize: layers,
                    PlaneSlice: plane,
                    ResourceMinLODClamp: 0.0,
                };
            }
            (D::D2Array, true) => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY;
                desc.Anonymous.Texture2DMSArray = D3D12_TEX2DMS_ARRAY_SRV {
                    FirstArraySlice: first,
                    ArraySize: layers,
                };
            }
            (D::Cube, _) => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
                desc.Anonymous.TextureCube = D3D12_TEXCUBE_SRV {
                    MostDetailedMip: first_mip,
                    MipLevels: mips,
                    ResourceMinLODClamp: 0.0,
                };
                if first != 0 {
                    desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBEARRAY;
                    desc.Anonymous.TextureCubeArray = D3D12_TEXCUBE_ARRAY_SRV {
                        MostDetailedMip: first_mip,
                        MipLevels: mips,
                        First2DArrayFace: first,
                        NumCubes: 1,
                        ResourceMinLODClamp: 0.0,
                    };
                }
            }
            (D::CubeArray, _) => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBEARRAY;
                desc.Anonymous.TextureCubeArray = D3D12_TEXCUBE_ARRAY_SRV {
                    MostDetailedMip: first_mip,
                    MipLevels: mips,
                    First2DArrayFace: first,
                    NumCubes: layers / 6,
                    ResourceMinLODClamp: 0.0,
                };
            }
            (D::D3, _) => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
                desc.Anonymous.Texture3D = D3D12_TEX3D_SRV {
                    MostDetailedMip: first_mip,
                    MipLevels: mips,
                    ResourceMinLODClamp: 0.0,
                };
            }
        }
        let slot = core.views.take();
        unsafe {
            core.raw
                .CreateShaderResourceView(resource, Some(&desc), slot.handle)
        };
        slot
    }

    fn uav(&self, core: &Core, resource: &ID3D12Resource) -> Slot {
        let (_, layers) = self.count();
        let (mip, first) = (self.mips.start, self.layers.start);
        let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: convert::format(self.format),
            ..Default::default()
        };
        use TextureViewDimension as D;
        match self.dimension {
            D::D1 => {
                desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
                desc.Anonymous.Texture1D = D3D12_TEX1D_UAV { MipSlice: mip };
            }
            D::D2 if first == 0 => {
                desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
                desc.Anonymous.Texture2D = D3D12_TEX2D_UAV {
                    MipSlice: mip,
                    PlaneSlice: 0,
                };
            }
            D::D2 | D::D2Array | D::Cube | D::CubeArray => {
                desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
                desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                    MipSlice: mip,
                    FirstArraySlice: first,
                    ArraySize: layers,
                    PlaneSlice: 0,
                };
            }
            D::D3 => {
                desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
                desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                    MipSlice: mip,
                    FirstWSlice: 0,
                    WSize: u32::MAX,
                };
            }
        }
        let slot = core.views.take();
        unsafe {
            core.raw
                .CreateUnorderedAccessView(resource, None, Some(&desc), slot.handle)
        };
        slot
    }

    fn rtv(&self, core: &Core, resource: &ID3D12Resource) -> Slot {
        let (_, layers) = self.count();
        let (mip, first) = (self.mips.start, self.layers.start);
        let mut desc = D3D12_RENDER_TARGET_VIEW_DESC {
            Format: convert::format(self.format),
            ..Default::default()
        };
        use TextureViewDimension as D;
        match (self.dimension, self.multisampled) {
            (D::D1, _) => {
                desc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE1D;
                desc.Anonymous.Texture1D = D3D12_TEX1D_RTV { MipSlice: mip };
            }
            (D::D2, true) if first == 0 => {
                desc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DMS;
            }
            (D::D2, false) if first == 0 => {
                desc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
                desc.Anonymous.Texture2D = D3D12_TEX2D_RTV {
                    MipSlice: mip,
                    PlaneSlice: 0,
                };
            }
            (D::D3, _) => {
                desc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE3D;
                desc.Anonymous.Texture3D = D3D12_TEX3D_RTV {
                    MipSlice: mip,
                    FirstWSlice: 0,
                    WSize: u32::MAX,
                };
            }
            (_, true) => {
                desc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY;
                desc.Anonymous.Texture2DMSArray = D3D12_TEX2DMS_ARRAY_RTV {
                    FirstArraySlice: first,
                    ArraySize: layers,
                };
            }
            (_, false) => {
                desc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
                desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_RTV {
                    MipSlice: mip,
                    FirstArraySlice: first,
                    ArraySize: layers,
                    PlaneSlice: 0,
                };
            }
        }
        let slot = core.rtv.take();
        unsafe {
            core.raw
                .CreateRenderTargetView(resource, Some(&desc), slot.handle)
        };
        slot
    }

    fn dsv(&self, core: &Core, resource: &ID3D12Resource) -> Slot {
        self.dsv_with(core, resource, D3D12_DSV_FLAG_NONE)
    }

    fn dsv_with(&self, core: &Core, resource: &ID3D12Resource, flags: D3D12_DSV_FLAGS) -> Slot {
        let (_, layers) = self.count();
        let (mip, first) = (self.mips.start, self.layers.start);
        let mut desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: convert::format(self.format),
            Flags: flags,
            ..Default::default()
        };
        use TextureViewDimension as D;
        match (self.dimension, self.multisampled) {
            (D::D2, true) if first == 0 => {
                desc.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DMS;
            }
            (D::D2, false) if first == 0 => {
                desc.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
                desc.Anonymous.Texture2D = D3D12_TEX2D_DSV { MipSlice: mip };
            }
            (_, true) => {
                desc.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY;
                desc.Anonymous.Texture2DMSArray = D3D12_TEX2DMS_ARRAY_DSV {
                    FirstArraySlice: first,
                    ArraySize: layers,
                };
            }
            (_, false) => {
                desc.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DARRAY;
                desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_DSV {
                    MipSlice: mip,
                    FirstArraySlice: first,
                    ArraySize: layers,
                };
            }
        }
        let slot = core.dsv.take();
        unsafe {
            core.raw
                .CreateDepthStencilView(resource, Some(&desc), slot.handle)
        };
        slot
    }
}

impl TextureView {
    #[inline(always)]
    pub(super) fn raw(&self) -> &Kept<RawView> {
        &self.0
    }

    pub fn texture(&self) -> &Texture {
        &self.1
    }

    pub(super) fn state(&self) -> &Arc<ImageState> {
        &self.1.raw().state
    }

    /// The view to test against with the depth, the stencil or both read-only (WebGPU's
    /// `depthReadOnly`, `stencilReadOnly`); made on first use. None if neither, or the view is not
    /// one to draw to.
    pub(super) fn read_only_dsv(
        &self,
        depth: bool,
        stencil: bool,
    ) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        let (part, slots) = self.0.read_only.as_ref()?;
        let mask = depth as usize | (stencil as usize) << 1;
        if mask == 0 {
            return None;
        }
        let slot = slots[mask].get_or_init(|| {
            let mut flags = D3D12_DSV_FLAG_NONE;
            if depth {
                flags |= D3D12_DSV_FLAG_READ_ONLY_DEPTH;
            }
            if stencil {
                flags |= D3D12_DSV_FLAG_READ_ONLY_STENCIL;
            }
            part.dsv_with(&self.0.core, self.1.resource(), flags)
        });
        Some(slot.handle)
    }
}

impl Info {
    pub(super) fn take_unzeroed(&self) -> bool {
        !self.zeroed.swap(true, Relaxed)
    }
}
