//! Textures, their views, and the surface: each is wgpu's object and nothing else, each method
//! wgpu's call. There is no `Deref`: what is listed here is all a native backend has to provide.
//! Transparent, inlined: no allocation, reference count or lock that wgpu's own type lacks.

use super::Device;
use std::mem::ManuallyDrop;

/// A texture: wgpu's.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct Texture(pub(super) ::wgpu::Texture);

/// A view of a texture: wgpu's.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct TextureView(pub(super) ::wgpu::TextureView);

/// Where a copy reads or writes a texture.
pub type TexelCopyTextureInfo<'a> = ::wgpu::wgt::TexelCopyTextureInfo<&'a Texture>;

impl Texture {
    #[inline(always)]
    pub fn create_view(&self, desc: &::wgpu::TextureViewDescriptor<'_>) -> TextureView {
        TextureView(self.0.create_view(desc))
    }

    #[inline(always)]
    pub fn destroy(&self) {
        self.0.destroy();
    }

    /// The whole texture from its origin, level 0, all aspects.
    #[inline(always)]
    pub fn as_image_copy(&self) -> TexelCopyTextureInfo<'_> {
        TexelCopyTextureInfo {
            texture: self,
            mip_level: 0,
            origin: ::wgpu::Origin3d::ZERO,
            aspect: ::wgpu::TextureAspect::All,
        }
    }

    #[inline(always)]
    pub fn size(&self) -> ::wgpu::Extent3d {
        self.0.size()
    }

    #[inline(always)]
    pub fn width(&self) -> u32 {
        self.0.width()
    }

    #[inline(always)]
    pub fn height(&self) -> u32 {
        self.0.height()
    }

    #[inline(always)]
    pub fn depth_or_array_layers(&self) -> u32 {
        self.0.depth_or_array_layers()
    }

    #[inline(always)]
    pub fn mip_level_count(&self) -> u32 {
        self.0.mip_level_count()
    }

    #[inline(always)]
    pub fn sample_count(&self) -> u32 {
        self.0.sample_count()
    }

    #[inline(always)]
    pub fn dimension(&self) -> ::wgpu::TextureDimension {
        self.0.dimension()
    }

    #[inline(always)]
    pub fn format(&self) -> ::wgpu::TextureFormat {
        self.0.format()
    }

    #[inline(always)]
    pub fn usage(&self) -> ::wgpu::TextureUsages {
        self.0.usage()
    }
}

impl TextureView {
    /// The texture this views.
    #[inline(always)]
    pub fn texture(&self) -> &Texture {
        let texture: *const ::wgpu::Texture = self.0.texture();
        // SAFETY: `Texture` is `repr(transparent)` over wgpu's: the same object, borrowed as long.
        unsafe { &*texture.cast::<Texture>() }
    }
}

/// wgpu's copy location, borrowing wgpu's texture inside ours.
#[inline(always)]
pub(super) fn copy(info: TexelCopyTextureInfo<'_>) -> ::wgpu::TexelCopyTextureInfo<'_> {
    ::wgpu::TexelCopyTextureInfo {
        texture: &info.texture.0,
        mip_level: info.mip_level,
        origin: info.origin,
        aspect: info.aspect,
    }
}

/// wgpu's views, from a list of ours: the same pointers.
#[inline(always)]
pub(super) fn views<'a>(views: &'a [&'a TextureView]) -> &'a [&'a ::wgpu::TextureView] {
    // SAFETY: `TextureView` is `repr(transparent)` over wgpu's, so `&TextureView` and
    // `&wgpu::TextureView` are the same pointer, and so are slices of them.
    unsafe { std::slice::from_raw_parts(views.as_ptr().cast(), views.len()) }
}

impl Device {
    #[inline(always)]
    pub fn create_texture(&self, desc: &::wgpu::TextureDescriptor<'_>) -> Texture {
        Texture(self.wgpu().create_texture(desc))
    }
}

/// What windows are drawn into: wgpu's.
#[derive(Debug)]
#[repr(transparent)]
pub struct Surface<'window>(pub(super) ::wgpu::Surface<'window>);

impl Surface<'_> {
    #[inline(always)]
    pub fn configure(&self, device: &Device, config: &::wgpu::SurfaceConfiguration) {
        self.0.configure(device.wgpu(), config);
    }

    #[inline(always)]
    pub fn get_capabilities(&self, adapter: &super::Adapter) -> ::wgpu::SurfaceCapabilities {
        self.0.get_capabilities(adapter)
    }

    /// What the adapter would choose for a window of this size, if it can draw to the surface.
    #[inline(always)]
    pub fn get_default_config(
        &self,
        adapter: &super::Adapter,
        width: u32,
        height: u32,
    ) -> Option<::wgpu::SurfaceConfiguration> {
        self.0.get_default_config(adapter, width, height)
    }

    #[inline(always)]
    pub fn get_current_texture(&self) -> CurrentSurfaceTexture {
        match self.0.get_current_texture() {
            ::wgpu::CurrentSurfaceTexture::Success(frame) => {
                CurrentSurfaceTexture::Success(SurfaceTexture::new(frame))
            }
            ::wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
                CurrentSurfaceTexture::Suboptimal(SurfaceTexture::new(frame))
            }
            ::wgpu::CurrentSurfaceTexture::Timeout => CurrentSurfaceTexture::Timeout,
            ::wgpu::CurrentSurfaceTexture::Occluded => CurrentSurfaceTexture::Occluded,
            ::wgpu::CurrentSurfaceTexture::Outdated => CurrentSurfaceTexture::Outdated,
            ::wgpu::CurrentSurfaceTexture::Lost => CurrentSurfaceTexture::Lost,
            ::wgpu::CurrentSurfaceTexture::Validation => CurrentSurfaceTexture::Validation,
        }
    }
}

/// What asking a surface for its next texture gave.
#[derive(Debug)]
pub enum CurrentSurfaceTexture {
    Success(SurfaceTexture),
    /// The texture can be drawn and presented, but the surface should be configured again.
    Suboptimal(SurfaceTexture),
    Timeout,
    Occluded,
    Outdated,
    Lost,
    Validation,
}

/// The surface's next texture, presented by `present` or given back when dropped.
///
/// wgpu's `SurfaceTexture` owns its texture; Bloom's shape (every backend's) has the texture as
/// a field of its own. So the texture is moved out of wgpu's (a bitwise read, no reference
/// count) and moved back before wgpu's is presented or dropped. While it is out, wgpu's copy of
/// those bits is never used.
#[derive(Debug)]
pub struct SurfaceTexture {
    pub texture: Texture,
    raw: ManuallyDrop<::wgpu::SurfaceTexture>,
}

impl SurfaceTexture {
    #[inline(always)]
    fn new(raw: ::wgpu::SurfaceTexture) -> Self {
        let raw = ManuallyDrop::new(raw);
        // SAFETY: the texture's bits are owned by `texture` from here; `raw.texture` is not read,
        // dropped or moved until `into_raw` writes them back.
        let texture = Texture(unsafe { std::ptr::read(&raw.texture) });
        Self { texture, raw }
    }

    /// wgpu's, whole again.
    #[inline(always)]
    fn into_raw(self) -> ::wgpu::SurfaceTexture {
        let this = ManuallyDrop::new(self);
        // SAFETY: `this` is never dropped, so each field is read once. The texture goes back into
        // the place it was read from in `new`; the stale bits there are overwritten, not dropped.
        unsafe {
            let texture = std::ptr::read(&this.texture);
            let mut raw = ManuallyDrop::into_inner(std::ptr::read(&this.raw));
            std::ptr::write(&mut raw.texture, texture.0);
            raw
        }
    }

    #[inline(always)]
    pub fn present(self) {
        self.into_raw().present();
    }
}

impl Drop for SurfaceTexture {
    fn drop(&mut self) {
        // SAFETY: as `into_raw`; `self` is not used after this.
        unsafe {
            let texture = std::ptr::read(&self.texture);
            let mut raw = ManuallyDrop::take(&mut self.raw);
            std::ptr::write(&mut raw.texture, texture.0);
            drop(raw);
        }
    }
}
