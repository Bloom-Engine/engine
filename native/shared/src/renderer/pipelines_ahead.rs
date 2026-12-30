//! What cloth (`fabric_layer.rs`) and hair (`strand_light.rs`) are drawn with, made ahead of the
//! first draw on the prewarm threads (`lazy_pipeline::prewarm`): the shaders' source, their
//! modules (parsing and checking the WGSL) and the pipelines.
//!
//! What to make follows the settings and the models that are cached or only loaded, so the work
//! starts while a game loads, before the first garment or head is in the picture.

use super::lazy_pipeline::{Init, LazyRenderPipeline, Warm, WarmHandle};
use std::sync::{Arc, Mutex, OnceLock};

/// Pipelines with the shader modules they share, made by the thread that asks first.
pub(super) struct Made<T>(Arc<Making<T>>);

struct Making<T> {
    cell: OnceLock<T>,
    make: Mutex<Option<Init<T>>>,
}

impl<T> Clone for Made<T> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<T> Made<T> {
    pub(super) fn new(make: Init<T>) -> Self {
        Self(Arc::new(Making {
            cell: OnceLock::new(),
            make: Mutex::new(Some(make)),
        }))
    }

    /// Made on this thread, unless they are made or another thread is making them.
    pub(super) fn get(&self) -> &T {
        self.0.cell.get_or_init(|| {
            let make = self
                .0
                .make
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
                .expect("made once");
            make()
        })
    }
}

/// One pipeline of `of` for the prewarm threads: the one drawn with (its bent twin once a model
/// is bent), or with `centred` its twin for meshes skinned round their own centres (`cor_skin.rs`).
struct Ahead<T, F> {
    of: Made<T>,
    which: F,
    centred: bool,
}

impl<T, F: Fn(&T) -> &LazyRenderPipeline> Warm for Ahead<T, F> {
    fn build(&self) {
        let pipeline = (self.which)(self.of.get());
        let _ = pipeline.for_skin(self.centred);
    }

    fn is_built(&self) -> bool {
        self.of.0.cell.get().is_some_and(|made| {
            let pipeline = (self.which)(made);
            if self.centred {
                pipeline.cor_built()
            } else {
                pipeline.is_built()
            }
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<T: Send + Sync + 'static> Made<T> {
    pub(super) fn warm(
        &self,
        centred: bool,
        which: impl Fn(&T) -> &LazyRenderPipeline + Send + Sync + 'static,
    ) -> WarmHandle {
        let of = self.clone();
        Arc::new(Ahead { of, which, centred })
    }
}

#[cfg(target_arch = "wasm32")]
impl<T: 'static> Made<T> {
    pub(super) fn warm(
        &self,
        centred: bool,
        which: impl Fn(&T) -> &LazyRenderPipeline + 'static,
    ) -> WarmHandle {
        let of = self.clone();
        Arc::new(Ahead { of, which, centred })
    }
}

/// What was found among the models at the last look: hair to light along its strands. They are only
/// looked at again after something changed.
#[derive(Default)]
#[cfg_attr(not(feature = "models3d"), allow(dead_code))]
pub(super) struct ModelsSeen {
    /// The loaded models then, as one number.
    loaded: u64,
    loaded_changed: bool,
    cached_changed: bool,
    /// Whether there is hair among the loaded models, and whether any of it is skinned round its
    /// own centres.
    loaded_hair: Option<bool>,
    /// The same of the cached ones.
    cached_hair: Option<bool>,
}

impl ModelsSeen {
    /// A hair mesh was cached, or left the cache.
    #[cfg_attr(not(feature = "models3d"), allow(dead_code))]
    pub(super) fn cached(&mut self) {
        self.cached_changed = true;
    }

    /// A setting changed that decides what is hair, or whether anybody looks.
    pub(super) fn changed(&mut self) {
        self.cached_changed = true;
        self.loaded_changed = true;
    }
}

impl super::Renderer {
    /// Looks for cloth and hair among the loaded models, which are cached only when they are first
    /// drawn. Free without a registered fabric and without `set_strand_light`, and next to that
    /// while the same models are loaded.
    #[cfg(feature = "models3d")]
    pub(crate) fn look_at_loaded_models(
        &mut self,
        models: &crate::handles::HandleRegistry<crate::models::ModelData>,
    ) {
        let (hair_on, cloth_on) = (self.strand_light_on(), self.fabric_layer.in_use());
        // (on the web nothing compiles ahead)
        if cfg!(target_arch = "wasm32") || !(hair_on || cloth_on) {
            return;
        }
        let loaded = models
            .iter()
            .fold(0xcbf2_9ce4_8422_2325_u64, |sum, (handle, _)| {
                (sum ^ handle.to_bits()).wrapping_mul(0x0000_0100_0000_01b3)
            });
        let seen = &mut self.models_seen;
        if !std::mem::take(&mut seen.loaded_changed) && seen.loaded == loaded {
            return;
        }
        seen.loaded = loaded;
        let (mut centred_cloth, mut hair) = (false, None::<bool>);
        for (_, model) in models.iter() {
            // (as the cache has it: a model with mesh levels is a figure without any weights too)
            let skinned = || model.is_figure();
            for mesh in &model.meshes {
                let centred = mesh.vertices.cor.is_some();
                if hair_on
                    && self.groomed_mesh(mesh)
                    && super::strand_rows::may_have(mesh)
                    && skinned()
                {
                    hair = Some(centred || hair == Some(true));
                }
                centred_cloth |= cloth_on
                    && centred
                    && mesh.fabric.is_some()
                    && super::fabric_layer::candidate(mesh, skinned()).is_some();
            }
        }
        self.models_seen.loaded_hair = hair;
        // The first draw of such a model would do this, and throw away what was compiled for it.
        if (centred_cloth || hair == Some(true)) && !self.material_system.centers_enabled {
            self.enable_center_pipelines();
        }
        if centred_cloth {
            self.fabric_layer.note_centred();
        }
    }

    /// Whether a cached or loaded model has hair for `set_strand_light`, and whether any of it is
    /// skinned round its own centres.
    pub(super) fn hair_in_use(&mut self) -> Option<bool> {
        if std::mem::take(&mut self.models_seen.cached_changed) {
            let mut hair = None::<bool>;
            for mesh in self.model_gpu_cache.values().flatten().flatten() {
                if mesh.strands.is_some() && self.groomed(mesh) {
                    hair = Some(mesh.cor.is_some() || hair == Some(true));
                }
            }
            self.models_seen.cached_hair = hair;
        }
        let seen = [self.models_seen.loaded_hair, self.models_seen.cached_hair];
        let centred = seen.into_iter().flatten().reduce(|a, b| a || b)?;
        Some(centred && self.material_system.centers_enabled)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "ready_calls_tests.rs"]
mod ready_calls_tests;
