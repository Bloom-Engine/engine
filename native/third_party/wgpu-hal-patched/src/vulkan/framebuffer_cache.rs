//! Bloom patch (BLOOM_PATCH.md): the framebuffers of a device, kept until one of their views goes.
//!
//! Upstream keeps them in the command encoder and destroys them on every reset, so every render pass of every
//! frame paid for a `vkCreateFramebuffer` and a `vkDestroyFramebuffer`.

use alloc::vec::Vec;

use ash::vk;
use hashbrown::hash_map::Entry;

use super::{
    FastHashMap, FramebufferKey, IdentifiedTextureView, ResourceIdentity, TempTextureViewKey,
};

/// Framebuffers by what they are made of, findable by each view in them.
///
/// Both lookups go by the views' identities, not their handles: an implementation may hand out the handle of a
/// destroyed view again.
///
/// # Lifetimes
///
/// A framebuffer is only used by command buffers that also use every view in it, and wgpu-hal's caller may destroy
/// a view only once no pending command buffer uses it. So when any of its views is destroyed, the framebuffer is
/// idle too, and can be destroyed right there.
#[derive(Default)]
pub(super) struct FramebufferCache {
    framebuffers: FastHashMap<FramebufferKey, vk::Framebuffer>,
    by_view: FastHashMap<ResourceIdentity<vk::ImageView>, Vec<FramebufferKey>>,
    /// 2D views of single slices of 3D textures, which render passes draw into. They belong to the texture.
    slice_views: FastHashMap<
        ResourceIdentity<vk::Image>,
        FastHashMap<TempTextureViewKey, IdentifiedTextureView>,
    >,
    /// The views made of each image of the live swapchains, few per image. wgpu's callers make them anew every
    /// frame; here they, and so their framebuffers, are kept until the swapchain goes.
    swapchain_views:
        FastHashMap<ResourceIdentity<vk::Image>, Vec<(SwapchainViewKey, IdentifiedTextureView)>>,
}

/// What tells the views of one swapchain image apart.
#[derive(Clone, Copy, PartialEq)]
pub(super) struct SwapchainViewKey {
    pub(super) format: vk::Format,
    pub(super) view_type: vk::ImageViewType,
    pub(super) usage: wgt::TextureUses,
    pub(super) base_mip_level: u32,
    pub(super) level_count: u32,
    pub(super) base_array_layer: u32,
    pub(super) layer_count: u32,
    pub(super) aspect_mask: vk::ImageAspectFlags,
}

impl FramebufferCache {
    pub(super) fn framebuffer<E>(
        &mut self,
        key: FramebufferKey,
        create: impl FnOnce(&FramebufferKey) -> Result<vk::Framebuffer, E>,
    ) -> Result<vk::Framebuffer, E> {
        match self.framebuffers.entry(key) {
            Entry::Occupied(e) => Ok(*e.get()),
            Entry::Vacant(e) => {
                let raw = create(e.key())?;
                // counted by bloom-shared's tests/framebuffer_lifetimes.rs
                log::trace!("framebuffer created");
                for &view in &e.key().attachment_identities {
                    let keys = self.by_view.entry(view).or_default();
                    // a view can be in one framebuffer twice
                    if keys.last() != Some(e.key()) {
                        keys.push(e.key().clone());
                    }
                }
                Ok(*e.insert(raw))
            }
        }
    }

    pub(super) fn slice_view<E>(
        &mut self,
        key: TempTextureViewKey,
        create: impl FnOnce(&TempTextureViewKey) -> Result<IdentifiedTextureView, E>,
    ) -> Result<IdentifiedTextureView, E> {
        let of_texture = self.slice_views.entry(key.texture_identity).or_default();
        match of_texture.entry(key) {
            Entry::Occupied(e) => Ok(*e.get()),
            Entry::Vacant(e) => {
                let view = create(e.key())?;
                Ok(*e.insert(view))
            }
        }
    }

    /// From now until `remove_texture`, views of this image are kept.
    pub(super) fn add_swapchain_image(&mut self, image: ResourceIdentity<vk::Image>) {
        self.swapchain_views.insert(image, Vec::new());
    }

    /// The view of a swapchain's image, or `None` for any other texture, whose views belong to the caller.
    pub(super) fn swapchain_view<E>(
        &mut self,
        image: ResourceIdentity<vk::Image>,
        key: SwapchainViewKey,
        create: impl FnOnce() -> Result<IdentifiedTextureView, E>,
    ) -> Option<Result<IdentifiedTextureView, E>> {
        let views = self.swapchain_views.get_mut(&image)?;
        if let Some((_, view)) = views.iter().find(|(k, _)| *k == key) {
            return Some(Ok(*view));
        }
        Some(create().inspect(|view| views.push((key, *view))))
    }

    /// Forgets every framebuffer `view` is in. The caller destroys them, before the view.
    #[must_use]
    pub(super) fn remove_view(
        &mut self,
        view: ResourceIdentity<vk::ImageView>,
    ) -> Vec<vk::Framebuffer> {
        let Some(keys) = self.by_view.remove(&view) else {
            return Vec::new();
        };
        let mut removed = Vec::with_capacity(keys.len());
        for key in keys {
            for other in &key.attachment_identities {
                if let Entry::Occupied(mut e) = self.by_view.entry(*other) {
                    e.get_mut().retain(|k| *k != key);
                    if e.get().is_empty() {
                        e.remove();
                    }
                }
            }
            removed.extend(self.framebuffers.remove(&key));
        }
        removed
    }

    /// Forgets the views kept for `texture` (slices, or a swapchain image's) and the framebuffers they are in. The caller destroys the framebuffers,
    /// then the views, then the texture.
    #[must_use]
    pub(super) fn remove_texture(
        &mut self,
        texture: ResourceIdentity<vk::Image>,
    ) -> (Vec<vk::Framebuffer>, Vec<vk::ImageView>) {
        let mut framebuffers = Vec::new();
        let mut views = Vec::new();
        let slices = self.slice_views.remove(&texture).into_iter().flatten();
        let whole = self.swapchain_views.remove(&texture).into_iter().flatten();
        let kept: Vec<_> = slices
            .map(|(_, view)| view)
            .chain(whole.map(|(_, view)| view))
            .collect();
        for view in kept {
            framebuffers.extend(self.remove_view(view.identity));
            views.push(view.raw);
        }
        (framebuffers, views)
    }

    /// Empties the cache, for the device's end.
    #[must_use]
    pub(super) fn take_all(&mut self) -> (Vec<vk::Framebuffer>, Vec<vk::ImageView>) {
        self.by_view.clear();
        let framebuffers = self.framebuffers.drain().map(|(_, raw)| raw).collect();
        let views = self
            .slice_views
            .drain()
            .flat_map(|(_, of_texture)| of_texture)
            .map(|(_, view)| view.raw)
            .chain(
                self.swapchain_views
                    .drain()
                    .flat_map(|(_, of_image)| of_image)
                    .map(|(_, view)| view.raw),
            )
            .collect();
        (framebuffers, views)
    }
}

#[cfg(test)]
mod tests {
    use super::super::ResourceIdentityFactory;
    use super::*;
    use ash::vk::Handle;

    struct Views(ResourceIdentityFactory<vk::ImageView>);

    impl Views {
        fn next(&self, raw: u64) -> IdentifiedTextureView {
            IdentifiedTextureView {
                raw: vk::ImageView::from_raw(raw),
                identity: self.0.next(),
            }
        }
    }

    fn key(views: &[IdentifiedTextureView]) -> FramebufferKey {
        let mut key = FramebufferKey {
            raw_pass: vk::RenderPass::from_raw(7),
            attachment_views: Default::default(),
            attachment_identities: Default::default(),
            extent: wgt::Extent3d::default(),
        };
        for &view in views {
            key.push_view(view);
        }
        key
    }

    fn get(cache: &mut FramebufferCache, key: FramebufferKey, new: u64) -> u64 {
        cache
            .framebuffer(key, |_| Ok::<_, ()>(vk::Framebuffer::from_raw(new)))
            .unwrap()
            .as_raw()
    }

    #[test]
    fn a_framebuffer_lives_until_any_of_its_views_goes() {
        let views = Views(ResourceIdentityFactory::new());
        let (color, depth, other) = (views.next(1), views.next(2), views.next(3));
        let mut cache = FramebufferCache::default();
        assert_eq!(get(&mut cache, key(&[color, depth]), 10), 10);
        assert_eq!(get(&mut cache, key(&[color, depth]), 11), 10, "kept");
        assert_eq!(get(&mut cache, key(&[other, depth]), 12), 12);

        assert_eq!(
            cache.remove_view(color.identity),
            [vk::Framebuffer::from_raw(10)]
        );
        assert_eq!(cache.remove_view(color.identity), [], "once only");
        assert_eq!(get(&mut cache, key(&[other, depth]), 13), 12, "others stay");
        assert_eq!(
            cache.remove_view(depth.identity),
            [vk::Framebuffer::from_raw(12)]
        );
        assert!(
            cache.framebuffers.is_empty() && cache.by_view.is_empty(),
            "nothing left behind"
        );
    }

    #[test]
    fn a_reused_handle_is_another_view() {
        let views = Views(ResourceIdentityFactory::new());
        let (old, new) = (views.next(1), views.next(1));
        let mut cache = FramebufferCache::default();
        assert_eq!(get(&mut cache, key(&[old]), 10), 10);
        assert_eq!(get(&mut cache, key(&[new]), 11), 11);
        assert_eq!(
            cache.remove_view(old.identity),
            [vk::Framebuffer::from_raw(10)]
        );
        assert_eq!(get(&mut cache, key(&[new]), 12), 11);
    }

    #[test]
    fn a_view_attached_twice_is_removed_once() {
        let views = Views(ResourceIdentityFactory::new());
        let view = views.next(1);
        let mut cache = FramebufferCache::default();
        get(&mut cache, key(&[view, view]), 10);
        assert_eq!(
            cache.remove_view(view.identity),
            [vk::Framebuffer::from_raw(10)]
        );
        assert!(cache.framebuffers.is_empty() && cache.by_view.is_empty());
    }

    #[test]
    fn a_swapchain_image_keeps_its_views_until_it_goes() {
        let views = Views(ResourceIdentityFactory::new());
        let images = ResourceIdentityFactory::<vk::Image>::new();
        let (image, other) = (images.next(), images.next());
        let view_key = |format| SwapchainViewKey {
            format,
            view_type: vk::ImageViewType::TYPE_2D,
            usage: wgt::TextureUses::COLOR_TARGET,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
            aspect_mask: vk::ImageAspectFlags::COLOR,
        };
        let (unorm, srgb) = (
            view_key(vk::Format::R8G8B8A8_UNORM),
            view_key(vk::Format::R8G8B8A8_SRGB),
        );
        let mut cache = FramebufferCache::default();
        cache.add_swapchain_image(image);
        assert!(cache
            .swapchain_view(other, unorm, || -> Result<_, ()> {
                panic!("not a swapchain's")
            })
            .is_none());
        let mut view = |key, raw| {
            cache
                .swapchain_view(image, key, || Ok::<_, ()>(views.next(raw)))
                .unwrap()
                .unwrap()
        };
        let first = view(unorm, 1);
        assert!(view(unorm, 2).identity == first.identity, "kept");
        assert!(
            view(srgb, 3).identity != first.identity,
            "another format, another view"
        );
        get(&mut cache, key(&[first]), 10);
        assert!(cache
            .swapchain_view(image, view_key(vk::Format::UNDEFINED), || Err(()))
            .unwrap()
            .is_err());

        let (framebuffers, gone) = cache.remove_texture(image);
        assert_eq!(framebuffers, [vk::Framebuffer::from_raw(10)]);
        assert_eq!(
            gone,
            [vk::ImageView::from_raw(1), vk::ImageView::from_raw(3)]
        );
        assert!(cache.swapchain_views.is_empty() && cache.by_view.is_empty());
    }

    #[test]
    fn a_texture_takes_its_slice_views_and_their_framebuffers_along() {
        let views = Views(ResourceIdentityFactory::new());
        let images = ResourceIdentityFactory::<vk::Image>::new();
        let texture = images.next();
        let mut cache = FramebufferCache::default();
        for slice in 0..2 {
            let slice_key = || TempTextureViewKey {
                texture: vk::Image::from_raw(5),
                texture_identity: texture,
                format: vk::Format::R8_UNORM,
                mip_level: 0,
                depth_slice: slice,
            };
            let view = cache
                .slice_view(slice_key(), |_| Ok::<_, ()>(views.next(20 + slice as u64)))
                .unwrap();
            let again = cache
                .slice_view(slice_key(), |_| -> Result<_, ()> { panic!("made twice") })
                .unwrap();
            assert!(again.identity == view.identity);
            get(&mut cache, key(&[view]), 30 + slice as u64);
        }
        assert_eq!(
            cache.remove_texture(images.next()),
            (Vec::new(), Vec::new())
        );
        let (framebuffers, slices) = cache.remove_texture(texture);
        assert_eq!((framebuffers.len(), slices.len()), (2, 2));
        assert!(cache.framebuffers.is_empty() && cache.by_view.is_empty());
    }
}
