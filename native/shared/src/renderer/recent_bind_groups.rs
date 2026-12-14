//! Bind groups over resources that change from frame to frame between a few
//! known ones (ping-pong sides, snapshot targets), kept instead of rebuilt.

use crate::gpu;

/// How many lookups an unused entry survives: enough for two alternating sides
/// in each of four split-screen views. An entry keeps its textures alive, so
/// those of an old size must not stay for long.
const KEPT_FOR: u64 = 8;

struct Entry<const N: usize, T> {
    views: [gpu::TextureView; N],
    used: u64,
    value: T,
}

/// Values made from `N` texture views, found again by the same views. Anything
/// else a value is made from must stay the same for the cache's life.
pub(super) struct RecentBindGroups<const N: usize, T = gpu::BindGroup> {
    entries: Vec<Entry<N, T>>,
    lookups: u64,
}

impl<const N: usize, T> Default for RecentBindGroups<N, T> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            lookups: 0,
        }
    }
}

impl<const N: usize, T: Clone> RecentBindGroups<N, T> {
    pub(super) fn get(&mut self, views: [&gpu::TextureView; N], make: impl FnOnce() -> T) -> T {
        self.lookups += 1;
        let now = self.lookups;
        self.entries.retain(|e| now - e.used <= KEPT_FOR);
        if let Some(entry) = self
            .entries
            .iter_mut()
            .find(|e| e.views.iter().eq(views.iter().copied()))
        {
            entry.used = now;
            return entry.value.clone();
        }
        let value = make();
        self.entries.push(Entry {
            views: views.map(Clone::clone),
            used: now,
            value: value.clone(),
        });
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_views_return_the_same_value_and_unused_ones_leave() {
        let instance = gpu::Instance::new(gpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
            crate::test_device::proved_nothing("recent_bind_groups: no GPU adapter");
            return;
        };
        let Ok((device, _queue)) = pollster::block_on(adapter.request_device(&Default::default()))
        else {
            crate::test_device::proved_nothing("recent_bind_groups: no device");
            return;
        };
        let view = || {
            device
                .create_texture(&gpu::TextureDescriptor {
                    label: None,
                    size: gpu::Extent3d::default(),
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: gpu::TextureDimension::D2,
                    format: gpu::TextureFormat::Rgba8Unorm,
                    usage: gpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let (a, b, c) = (view(), view(), view());
        let mut cache = RecentBindGroups::<2, u32>::default();
        assert_eq!(cache.get([&a, &b], || 1), 1);
        assert_eq!(cache.get([&b, &a], || 2), 2, "the order counts");
        for _ in 0..2 * KEPT_FOR {
            assert_eq!(cache.get([&a, &b], || unreachable!()), 1);
            assert_eq!(cache.get([&b, &a], || unreachable!()), 2);
        }
        for _ in 0..=KEPT_FOR {
            assert_eq!(cache.get([&c, &c], || 3), 3);
        }
        assert_eq!(cache.entries.len(), 1, "the unused ones are dropped");
        assert_eq!(cache.get([&a, &b], || 4), 4);
    }
}
