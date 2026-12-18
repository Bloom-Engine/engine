//! One choice per figure. Raster and shadows share it, rays stay at the finest resident level.

use super::{model_cache::Box3, GpuMesh, Renderer};
use crate::models::SkinLodPlacement;
use std::{collections::HashMap, sync::Arc};

pub(super) struct CachedLod {
    thresholds: Vec<f32>,
    first: usize,
    placements: Vec<SkinLodPlacement>,
    sources: Vec<usize>,
    // Keep culling stable even when the base geometry was never uploaded.
    omitted_base: Vec<(Box3, Vec<Box3>, Box3, Vec<super::bounds::CenterBox>)>,
}

#[cfg(feature = "models3d")]
impl CachedLod {
    pub(super) fn new(lod: &crate::models::SkinLod, first: u32) -> Self {
        Self {
            thresholds: lod.thresholds.clone(),
            first: (first as usize).min(lod.thresholds.len()),
            placements: Vec::new(),
            sources: Vec::new(),
            omitted_base: Vec::new(),
        }
    }

    pub(super) fn include(
        &mut self,
        index: usize,
        tag: SkinLodPlacement,
        mesh: &crate::models::MeshData,
    ) -> bool {
        if let SkinLodPlacement::Only(k) = tag {
            if k < self.first {
                if k == 0 {
                    self.omitted_base
                        .push(super::model_cache::rest_bounds(mesh, true));
                }
                return false;
            }
        }
        self.sources.push(index);
        self.placements.push(tag);
        true
    }
}

#[derive(Default)]
pub(super) struct Selection {
    model: Option<Arc<CachedLod>>,
    level: usize,
    pub(super) rays: bool,
}

impl Selection {
    pub(super) fn raster(&self, index: usize) -> bool {
        self.model
            .as_ref()
            .is_none_or(|m| m.placements[index].visible(self.level))
    }

    pub(super) fn ray(&self, index: usize) -> bool {
        self.rays
            && self
                .model
                .as_ref()
                .is_none_or(|m| m.placements[index].visible(m.first))
    }

    pub(super) fn needed(&self, index: usize) -> bool {
        self.raster(index) || self.ray(index)
    }

    pub(super) fn base_bounds<'a>(
        &'a self,
        meshes: &'a [GpuMesh],
    ) -> impl Iterator<Item = (Box3, &'a [Box3], Box3, &'a [super::bounds::CenterBox])> {
        let uploaded = meshes
            .iter()
            .enumerate()
            .filter(|(i, mesh)| {
                mesh.cor.is_some()
                    || self
                        .model
                        .as_ref()
                        .is_none_or(|m| m.placements[*i].visible(0))
            })
            .map(|(_, m)| {
                (
                    (m.local_min, m.local_max),
                    m.joint_bounds.as_slice(),
                    m.rigid_bounds,
                    m.cor_bounds.as_slice(),
                )
            });
        let omitted = self.model.iter().flat_map(|m| &m.omitted_base).map(
            |(rest, joints, rigid, centers)| (*rest, joints.as_slice(), *rigid, centers.as_slice()),
        );
        uploaded.chain(omitted)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum PoseKey {
    Animation(u64),
    Slot(usize),
    Unstaged,
}

#[derive(Clone, Copy)]
struct History {
    level: usize,
    hold_until: f64,
    seen: f64,
}

fn choose(thresholds: &[f32], ppm: f32, now: f64, previous: Option<History>) -> usize {
    if let Some(last) = previous {
        if now < last.hold_until {
            return last.level;
        }
    }
    thresholds
        .iter()
        .enumerate()
        .rfind(|&(i, &limit)| match previous {
            None => ppm < limit,
            Some(last) if i < last.level => ppm <= 1.1 * limit,
            Some(_) => ppm < 0.9 * limit,
        })
        .map_or(0, |(i, _)| i + 1)
}

pub(super) struct SkinLods {
    // Standalone renderers have no engine clock.
    pub(super) start: crate::Instant,
    bias: f32,
    force: i32,
    pub(super) first: u32,
    pub(super) models: HashMap<u64, Arc<CachedLod>>,
    figures: HashMap<(u64, PoseKey, usize), History>,
    draws: HashMap<(u64, PoseKey), usize>,
    time: f64,
}

impl Default for SkinLods {
    fn default() -> Self {
        Self {
            start: crate::Instant::now(),
            bias: 1.0,
            force: -1,
            first: 0,
            models: HashMap::new(),
            figures: HashMap::new(),
            time: 0.0,
            draws: HashMap::new(),
        }
    }
}

impl SkinLods {
    pub(super) fn forget_model(&mut self, handle: u64) {
        if self.models.remove(&handle).is_some() {
            self.figures.retain(|&(model, _, _), _| model != handle);
            self.draws.retain(|&(model, _), _| model != handle);
        }
    }

    pub(super) fn forget_animation(&mut self, key: u64) {
        self.figures
            .retain(|&(_, pose, _), _| pose != PoseKey::Animation(key));
        self.draws
            .retain(|&(_, pose), _| pose != PoseKey::Animation(key));
    }

    // Explicit material draws still name the original placement after compaction.
    pub(super) fn cached_index(&self, handle: u64, index: usize) -> Option<usize> {
        match self.models.get(&handle) {
            Some(m) => m.sources.binary_search(&index).ok(),
            None => Some(index),
        }
    }
}

impl Renderer {
    /// Scale apparent pixels per metre. Values below one switch sooner.
    pub fn set_skin_lod_bias(&mut self, bias: f32) {
        self.skin_lod.bias = if bias.is_finite() { bias.max(0.0) } else { 1.0 };
    }

    /// Pin raster and shadows to an uploaded level. Negative restores distance selection.
    pub fn set_skin_lod_force(&mut self, force: i32) {
        self.skin_lod.force = force;
    }

    /// Omit finer geometry from subsequent cache uploads.
    pub fn set_skin_lod_first(&mut self, first: u32) {
        self.skin_lod.first = first;
    }

    pub(super) fn begin_skin_lod_frame(&mut self, now: f64) {
        let lod = &mut self.skin_lod;
        lod.draws.clear();
        lod.time = now;
        lod.figures
            .retain(|_, state| (0.0..=3.0).contains(&(now - state.seen)));
    }

    fn skin_pixels_per_metre(&self, position: [f32; 3]) -> f32 {
        let height = self.pipeline_size().1 as f32;
        let ppm = |eye: [f32; 3], proj: &[[f32; 4]; 4]| {
            let distance = if proj[3][3].abs() > 0.5 {
                1.0
            } else {
                position
                    .iter()
                    .zip(eye)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f32>()
                    .sqrt()
                    .max(f32::EPSILON)
            };
            height * proj[1][1].abs() / (2.0 * distance)
        };
        // Every view replays the same mesh commands. Texture targets ignore the split.
        let mut best = ppm(
            self.current_camera_pos,
            &self.current_proj_matrix_unjittered,
        );
        if self.rt_color_view.is_none() {
            for i in 0..self.split_view_count() {
                let camera = self.preview_split_camera(i);
                best = best.max(ppm(camera.pos, &self.camera_projection(camera)));
            }
        }
        best
    }

    pub(super) fn select_skin_lod(
        &mut self,
        handle: u64,
        position: [f32; 3],
        pose: Option<PoseKey>,
        rays: bool,
    ) -> Selection {
        let Some(model) = self.skin_lod.models.get(&handle).cloned() else {
            return Selection {
                rays,
                ..Default::default()
            };
        };
        let ppm = self.skin_pixels_per_metre(position) * self.skin_lod.bias;
        let lod = &mut self.skin_lod;
        // A walking figure keeps its order among draws sharing both handles.
        let pose = pose.unwrap_or(PoseKey::Unstaged);
        let ordinal = lod.draws.entry((handle, pose)).or_default();
        let key = (handle, pose, *ordinal);
        *ordinal += 1;
        let previous = lod.figures.get(&key).copied();
        let now = lod.time;
        let level = if lod.force >= 0 {
            (lod.force as usize).min(model.thresholds.len())
        } else {
            choose(&model.thresholds, ppm, now, previous)
        }
        .max(model.first);
        let hold_until = match previous {
            Some(last) if last.level == level => last.hold_until,
            Some(_) => now + 0.5,
            None => now,
        };
        lod.figures.insert(
            key,
            History {
                level,
                hold_until,
                seen: now,
            },
        );
        Selection {
            model: Some(model),
            level,
            rays,
        }
    }
}

#[cfg(test)]
#[test]
fn skin_lod_hysteresis_and_hold() {
    let pick = |ppm, now, level: Option<usize>| {
        choose(
            &[100., 50.],
            ppm,
            now,
            level.map(|level| History {
                level,
                hold_until: 0.5,
                seen: 0.0,
            }),
        )
    };
    assert_eq!(pick(100., 0., None), 0);
    assert_eq!(pick(99., 0., None), 1);
    assert_eq!(pick(49., 0., None), 2);
    assert_eq!(pick(90., 1., Some(0)), 0);
    assert_eq!(pick(89., 1., Some(0)), 1);
    assert_eq!(pick(110., 1., Some(1)), 1);
    assert_eq!(pick(111., 1., Some(1)), 0);
    assert_eq!(pick(44., 0.49, Some(1)), 1);
    assert_eq!(pick(44., 0.5, Some(1)), 2);
    assert_eq!(pick(55., 1., Some(2)), 2);
    assert_eq!(pick(56., 1., Some(2)), 1);
    assert_eq!(pick(120., 0.49, Some(2)), 2);
    assert_eq!(pick(120., 0.5, Some(2)), 0);
    assert_eq!(pick(10., 1., Some(0)), 2);
}

#[cfg(all(test, feature = "models3d", not(target_arch = "wasm32")))]
#[path = "skin_lod_tests.rs"]
mod tests;
