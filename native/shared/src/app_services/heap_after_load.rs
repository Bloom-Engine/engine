//! Freed load-time memory goes back to the system once a load is over.
//!
//! On Apple platforms the malloc zones keep freed pages: a load's decoded files, pictures and
//! staging copies stay in the footprint, dirty, after they are freed (measured: about 0.4 GB of
//! "Malloc Large (empty)" after a level's first frames on a TV-class run). The world streamer
//! already asks for them back on a timer (`world_stream::return_free_heap`); this does it after
//! any load.
//!
//! What counts as a load: the GPU's textures, vertices and indices grow by `GROWTH` or more. Once
//! they have not grown by that for `QUIET_FRAMES` frames, the free pages are handed back, on a
//! thread of its own (a few milliseconds). Elsewhere, and where the GPU's memory is not counted,
//! nothing happens. `BLOOM_MEM_STATS` logs what came back.

use crate::gpu::memory::{self, Kind};

/// Growth of the GPU's loaded data (bytes) that marks a load.
const GROWTH: i64 = 64 << 20;
/// Frames without such growth after which the load is over.
const QUIET_FRAMES: u32 = 60;

#[derive(Default)]
pub struct HeapAfterLoad {
    /// The loaded bytes when the last load was seen (or the lowest since).
    mark: i64,
    quiet: u32,
    pending: bool,
}

impl HeapAfterLoad {
    /// Once a frame.
    pub fn frame(&mut self) {
        if !memory::counted() {
            return;
        }
        let loaded = memory::live(Kind::Texture)
            + memory::live(Kind::VertexBuffer)
            + memory::live(Kind::IndexBuffer);
        if loaded < self.mark {
            self.mark = loaded;
        } else if loaded - self.mark >= GROWTH {
            self.mark = loaded;
            self.pending = true;
            self.quiet = 0;
        } else if self.pending {
            self.quiet += 1;
            if self.quiet >= QUIET_FRAMES {
                self.pending = false;
                crate::world_stream::return_free_heap();
            }
        }
    }
}
