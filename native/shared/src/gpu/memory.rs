//! Live GPU memory by kind, for a game's diagnostics (`getDeviceMetric` 20 to 28,
//! `app_services::device_info`). Counted by Bloom's Metal as objects are made and
//! freed: the bytes Metal gives for each (`allocatedSize`, or a buffer's length), so
//! what is freed leaves the count when the object is, after the GPU is done with it.
//! Elsewhere nothing counts, and `counted()` is false.
#![cfg_attr(not(bloom_metal), allow(dead_code))]

use crate::gpu::BufferUsages;
use std::sync::atomic::{AtomicI64, Ordering::Relaxed};

/// What a piece of GPU memory is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Kind {
    Texture,
    /// A buffer is counted once, by the first of its usages in this order.
    VertexBuffer,
    IndexBuffer,
    UniformBuffer,
    /// Storage, indirect, copy and query buffers.
    OtherBuffer,
    /// The memory writes go through to the GPU (`Queue::write_buffer` and the like).
    Staging,
    /// A mesh's acceleration structure.
    Blas,
    /// A scene's acceleration structure.
    Tlas,
}

const KINDS: usize = 8;
static LIVE: [AtomicI64; KINDS] = [const { AtomicI64::new(0) }; KINDS];

/// Whether this build's backend counts (Bloom's Metal).
pub const fn counted() -> bool {
    cfg!(bloom_metal)
}

/// Live bytes of `kind`.
pub fn live(kind: Kind) -> i64 {
    LIVE[kind as usize].load(Relaxed)
}

/// All the memory the Metal device has allocated for this process (`currentAllocatedSize`):
/// the kinds above, and what they do not count (drawables, pipelines, the driver's own). Bloom's
/// Metal takes the system's default device, which this asks too. `None` on other backends.
pub fn device_allocated() -> Option<u64> {
    #[cfg(bloom_metal)]
    {
        use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice};
        MTLCreateSystemDefaultDevice().map(|device| device.currentAllocatedSize() as u64)
    }
    #[cfg(not(bloom_metal))]
    {
        None
    }
}

pub(crate) fn add(kind: Kind, bytes: i64) {
    LIVE[kind as usize].fetch_add(bytes, Relaxed);
}

/// The kind a buffer of `usage` is counted as.
pub(crate) fn buffer_kind(usage: BufferUsages) -> Kind {
    if usage.contains(BufferUsages::VERTEX) {
        Kind::VertexBuffer
    } else if usage.contains(BufferUsages::INDEX) {
        Kind::IndexBuffer
    } else if usage.contains(BufferUsages::UNIFORM) {
        Kind::UniformBuffer
    } else {
        Kind::OtherBuffer
    }
}

/// `bytes` of `kind` until it is dropped: kept with the object it counts.
#[derive(Debug)]
pub(crate) struct Held {
    kind: Kind,
    bytes: i64,
    tag: Option<String>,
}

impl Held {
    pub fn new(kind: Kind, bytes: usize) -> Self {
        let bytes = bytes as i64;
        add(kind, bytes);
        Self {
            kind,
            bytes,
            tag: None,
        }
    }

    /// As `new`, and, with `BLOOM_GPUMEM_LABELS` set, also counted under `tag()` (the
    /// object's label and the like) for `label_report`.
    pub fn tagged(kind: Kind, bytes: usize, tag: impl FnOnce() -> String) -> Self {
        let mut held = Self::new(kind, bytes);
        if let Some(tags) = tags() {
            let tag = format!("{kind:?} {}", tag());
            let mut tags = tags.lock().unwrap_or_else(|e| e.into_inner());
            let entry = tags.entry(tag.clone()).or_insert((0, 0));
            entry.0 += 1;
            entry.1 += held.bytes;
            held.tag = Some(tag);
        }
        held
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        add(self.kind, -self.bytes);
        if let (Some(tag), Some(tags)) = (self.tag.take(), tags()) {
            let mut tags = tags.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = tags.get_mut(&tag) {
                entry.0 -= 1;
                entry.1 -= self.bytes;
            }
        }
    }
}

type Tags = std::sync::Mutex<std::collections::HashMap<String, (i64, i64)>>;

/// Live objects and bytes by tag, kept only with `BLOOM_GPUMEM_LABELS` set (a diagnostic).
fn tags() -> Option<&'static Tags> {
    static TAGS: std::sync::OnceLock<Option<Tags>> = std::sync::OnceLock::new();
    TAGS.get_or_init(|| {
        std::env::var_os("BLOOM_GPUMEM_LABELS").map(|_| Default::default())
    })
    .as_ref()
}

/// The `top` tags holding the most bytes, one per line ("MB count tag"); empty without
/// `BLOOM_GPUMEM_LABELS`.
pub fn label_report(top: usize) -> String {
    let Some(tags) = tags() else {
        return String::new();
    };
    let tags = tags.lock().unwrap_or_else(|e| e.into_inner());
    let mut rows: Vec<(&String, &(i64, i64))> = tags.iter().filter(|r| r.1 .0 > 0).collect();
    rows.sort_by_key(|r| -r.1 .1);
    rows.iter()
        .take(top)
        .map(|(tag, (n, bytes))| format!("{:8.1} {:6} {tag}\n", *bytes as f64 / 1048576.0, n))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn held_bytes_leave_when_dropped() {
        // Staging is touched by no other test of this module; other tests may make
        // objects of the other kinds on a GPU at the same time.
        let before = live(Kind::Staging);
        let held = Held::new(Kind::Staging, 4096);
        assert_eq!(live(Kind::Staging), before + 4096);
        drop(held);
        assert_eq!(live(Kind::Staging), before);
    }

    #[test]
    fn a_buffer_is_counted_by_its_first_usage() {
        let both = BufferUsages::VERTEX | BufferUsages::INDEX;
        assert_eq!(buffer_kind(both), Kind::VertexBuffer);
        assert_eq!(
            buffer_kind(BufferUsages::INDEX | BufferUsages::COPY_DST),
            Kind::IndexBuffer
        );
        assert_eq!(buffer_kind(BufferUsages::UNIFORM), Kind::UniformBuffer);
        assert_eq!(buffer_kind(BufferUsages::STORAGE), Kind::OtherBuffer);
    }
}
