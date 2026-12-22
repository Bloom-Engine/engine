//! The textures of a streamed world: one per image, however many tiles show it.
//!
//! A tile's GLB names its images by file (the cooker writes each texture
//! once, beside the tiles). The first tile to need an image reads it on a
//! worker: a KTX2 image only as far as its small levels when texture
//! streaming is on (the mip streamer raises it later by what the screen
//! needs), a PNG decoded with its whole mip chain built. Every later tile
//! finds the entry and holds it. A texture nobody holds lingers a while
//! (walking back costs nothing) and is then unloaded.
//!
//! The table is shared with the workers, so that a second tile reading at the
//! same moment does not prepare the same image again: it takes a hold and the
//! commit waits for whoever is preparing it.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::renderer::texture_store::RgbaMipChain;
use crate::renderer::texture_streaming::PreparedCompressed;
use crate::renderer::Renderer;

/// What makes two images the same texture: the bytes (the cook tool's
/// content hash, else the file range) and how they are used.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(crate) struct TexKey {
    pub id: TexId,
    pub is_normal: bool,
    pub srgb: bool,
    /// The alpha cutoff a MASK material's mips keep coverage for (bits).
    pub coverage: Option<u32>,
}

impl TexKey {
    /// The file it is known by, if not by its content.
    fn path(&self) -> Option<&Path> {
        match &self.id {
            TexId::File(path, _) => Some(path),
            TexId::Hash(_) => None,
        }
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(crate) enum TexId {
    Hash(u128),
    File(PathBuf, u64),
}

pub(crate) enum TexState {
    /// A worker is reading it.
    Preparing,
    Compressed(PreparedCompressed),
    Rgba(RgbaMipChain),
    /// On the GPU, in this renderer texture slot.
    Resident(u32),
    /// It could not be read; whoever shows it gets the white texture.
    Failed,
}

pub(crate) struct TexEntry {
    pub state: TexState,
    /// Tile levels that show it or are about to.
    pub holds: u32,
    /// The streamer tick at which the last hold was let go.
    pub idle_since: u64,
}

#[derive(Default)]
pub(crate) struct TexTable {
    pub map: HashMap<TexKey, TexEntry>,
}

pub(crate) type SharedTexTable = Arc<Mutex<TexTable>>;

/// What the commit found for a key.
pub(crate) enum Resolve {
    Slot(u32),
    /// Still being read by a worker: ask again next frame.
    Wait,
}

impl TexTable {
    /// Take a hold on `key`. True when the caller has to prepare it (the
    /// entry is new, left `Preparing`).
    pub fn hold(&mut self, key: &TexKey) -> bool {
        match self.map.get_mut(key) {
            Some(entry) => {
                entry.holds += 1;
                false
            }
            None => {
                self.map.insert(
                    key.clone(),
                    TexEntry {
                        state: TexState::Preparing,
                        holds: 1,
                        idle_since: 0,
                    },
                );
                true
            }
        }
    }

    pub fn prepared(&mut self, key: &TexKey, state: TexState) {
        if let Some(entry) = self.map.get_mut(key) {
            entry.state = state;
        }
    }

    pub fn release(&mut self, key: &TexKey, tick: u64) {
        if let Some(entry) = self.map.get_mut(key) {
            entry.holds = entry.holds.saturating_sub(1);
            if entry.holds == 0 {
                entry.idle_since = tick;
            }
        }
    }

    /// The slot of `key`, registering it now if a worker left it prepared.
    /// Returns the bytes uploaded as the second value.
    pub fn resolve(&mut self, key: &TexKey, renderer: &mut Renderer) -> (Resolve, usize) {
        let Some(entry) = self.map.get_mut(key) else {
            return (Resolve::Slot(0), 0);
        };
        match std::mem::replace(&mut entry.state, TexState::Failed) {
            TexState::Preparing => {
                entry.state = TexState::Preparing;
                (Resolve::Wait, 0)
            }
            TexState::Resident(slot) => {
                entry.state = TexState::Resident(slot);
                (Resolve::Slot(slot), 0)
            }
            TexState::Failed => (Resolve::Slot(0), 0),
            TexState::Compressed(prepared) => {
                let bytes = prepared.upload_bytes();
                match renderer.register_prepared_compressed(prepared, key.is_normal, key.srgb) {
                    Some(slot) => {
                        renderer.note_model_texture(slot, key.path());
                        entry.state = TexState::Resident(slot);
                        (Resolve::Slot(slot), bytes)
                    }
                    None => (Resolve::Slot(0), 0),
                }
            }
            TexState::Rgba(chain) => {
                let slot = renderer.register_texture_mip_chain(&chain);
                renderer.note_model_texture(slot, key.path());
                entry.state = TexState::Resident(slot);
                (Resolve::Slot(slot), chain.data.len())
            }
        }
    }

    /// Unload what nobody has held for `linger` ticks. Returns how many.
    pub fn sweep(&mut self, tick: u64, linger: u64, renderer: &mut Renderer) -> usize {
        let mut gone = 0;
        self.map.retain(|_, entry| {
            if entry.holds > 0 || tick.saturating_sub(entry.idle_since) < linger {
                return true;
            }
            match entry.state {
                TexState::Preparing => true, // its worker will still write here
                TexState::Resident(slot) => {
                    renderer.unload_texture(slot);
                    gone += 1;
                    false
                }
                _ => false,
            }
        });
        gone
    }

    /// Unload everything (the world is closed).
    pub fn clear(&mut self, renderer: &mut Renderer) {
        for (_, entry) in self.map.drain() {
            if let TexState::Resident(slot) = entry.state {
                renderer.unload_texture(slot);
            }
        }
    }

    pub fn resident(&self) -> usize {
        self.map
            .values()
            .filter(|entry| matches!(entry.state, TexState::Resident(_)))
            .count()
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::gpu;

    /// A tile's texture counts as a model's in `getTextureMemory`, not as an image of the game's.
    #[test]
    fn a_tiles_texture_is_a_models() {
        let instance = gpu::Instance::new(gpu::InstanceDescriptor {
            backends: gpu::Backends::all(),
            ..crate::gpu_env::descriptor()
        });
        let options = gpu::RequestAdapterOptions::default();
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&options)) else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let Ok((device, queue)) =
            pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
                required_limits: adapter.limits(),
                required_features: adapter.features(),
                ..Default::default()
            }))
        else {
            eprintln!("skipped: no GPU device");
            return;
        };
        let mut renderer = Renderer::new_headless(device, queue, 64, 64);
        let before = renderer.texture_memory().owners;
        let key = TexKey {
            id: TexId::File("tile.glb".into(), 0),
            is_normal: false,
            srgb: true,
            coverage: None,
        };
        let chain = crate::renderer::texture_store::build_rgba_mip_chain(
            4, 4, &[128; 64], false, true, None,
        );
        let mut table = TexTable::default();
        assert!(table.hold(&key));
        table.prepared(&key, TexState::Rgba(chain));
        assert!(matches!(table.resolve(&key, &mut renderer).0, Resolve::Slot(slot) if slot != 0));
        let mut expected = before;
        expected[1] += 64 + 16 + 4; // the model's plain texels: 4x4, 2x2 and 1x1
        assert_eq!(renderer.texture_memory().owners, expected);
    }
}
