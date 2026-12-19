//! Each figure fades independently. Rays stay at the finest resident level.

use super::{model_cache::Box3, vertex_formats::LeafPipelines, GpuMesh, Renderer};
use crate::{gpu, models::SkinLodPlacement};
use std::{collections::HashMap, sync::Arc};

// The prepass shows both sides. Keep them visible when a fade writes its own depth.
pub(super) fn scene_pipelines(
    device: &gpu::Device,
    source: &str,
    shader: &super::cor_pipeline::Shader,
    layout: &super::cor_pipeline::Layout,
    desc: &gpu::RenderPipelineDescriptor<'_>,
) -> ((LeafPipelines, LeafPipelines), [LeafPipelines; 2]) {
    let variants = |desc: &gpu::RenderPipelineDescriptor<'_>| {
        super::surface_profile::variants(device, desc, |d, variant| {
            LeafPipelines::skinnable(d, shader, layout, variant)
        })
    };
    let ordinary = variants(desc);
    let mut fade = desc.clone();
    fade.label = Some("skin_fade");
    fade.primitive.cull_mode = None;
    let fade_shader;
    if super::scene_shading_reduced() && super::scene_pass::depth_prepass_draws_default() {
        fade_shader = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("skin_fade"),
            source: gpu::ShaderSource::Wgsl(super::mobile_shading::fade_shader(source).into()),
        });
        fade.fragment.as_mut().unwrap().module = &fade_shader;
    }
    let (lean, full) = variants(&fade);
    (ordinary, [lean, full])
}

pub(super) struct CachedLod {
    thresholds: Vec<f32>,
    cor_min_ppm: Option<f32>,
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
            cor_min_ppm: None,
            first: (first as usize).min(lod.thresholds.len()),
            placements: Vec::new(),
            sources: Vec::new(),
            omitted_base: Vec::new(),
        }
    }

    pub(super) fn cor_only(meshes: &[&crate::models::MeshData]) -> Self {
        // Use one switch for the whole figure, even if several skins specify a limit.
        let cor_min_ppm = meshes
            .iter()
            .filter(|m| m.vertices.cor.is_some())
            .filter_map(|m| m.vertices.cor_min_ppm)
            .reduce(f32::max);
        Self {
            thresholds: Vec::new(),
            cor_min_ppm,
            first: 0,
            placements: vec![SkinLodPlacement::Always; meshes.len()],
            sources: (0..meshes.len()).collect(),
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

impl CachedLod {
    /// Whether the model's cached mesh `index` is drawn at the finest level alone.
    pub(super) fn only_finest(&self, index: usize) -> bool {
        self.placements.get(index) == Some(&SkinLodPlacement::Only(0))
    }
}

#[derive(Clone, Default)]
pub(super) struct Selection {
    model: Option<Arc<CachedLod>>,
    level: usize,
    fade: Option<Fade>,
    pub(super) rays: bool,
}

#[derive(Clone, Copy)]
struct Fade {
    outgoing: usize,
    t: f32,
}

#[derive(Debug, PartialEq)]
pub(super) struct Raster {
    pub(super) dissolve: f32,
    pub(super) casts: bool,
}

impl Raster {
    const SOLID: Self = Self {
        dissolve: 0.0,
        casts: true,
    };
}

impl Fade {
    fn at(outgoing: usize, elapsed: f64) -> Self {
        let t = (elapsed / FADE).clamp(0.0, 1.0) as f32;
        Self { outgoing, t }
    }

    fn incoming(self) -> Raster {
        Raster {
            dissolve: 1.0 - self.t,
            casts: self.t >= 0.5,
        }
    }

    fn outgoing(self) -> Raster {
        Raster {
            dissolve: -self.t,
            casts: self.t < 0.5,
        }
    }
}

impl Selection {
    pub(super) fn cor(&self, mesh: &GpuMesh) -> bool {
        mesh.cor.as_ref().is_some_and(|c| {
            if self.model.as_ref().is_some_and(|m| m.thresholds.is_empty()) {
                self.level == 0
            } else {
                self.level < c.levels
            }
        })
    }

    pub(super) fn raster_cor(&self, index: usize, mesh: &GpuMesh) -> bool {
        // Only the outgoing replacement keeps its old method through the fade.
        if self.fade.is_some_and(|fade| {
            self.model.as_ref().unwrap().placements[index] == SkinLodPlacement::Only(fade.outgoing)
        }) {
            return mesh.cor.is_some();
        }
        self.cor(mesh)
    }

    pub(super) fn raster(&self, index: usize) -> Option<Raster> {
        let Some(model) = &self.model else {
            return Some(Raster::SOLID);
        };
        match model.placements[index] {
            SkinLodPlacement::Always => Some(Raster::SOLID),
            SkinLodPlacement::Only(k) if k == self.level => {
                Some(self.fade.map_or(Raster::SOLID, Fade::incoming))
            }
            SkinLodPlacement::Only(k) => self.fade.filter(|f| f.outgoing == k).map(Fade::outgoing),
        }
    }

    pub(super) fn ray(&self, index: usize) -> bool {
        self.rays
            && self
                .model
                .as_ref()
                .is_none_or(|m| m.placements[index].visible(m.first))
    }

    pub(super) fn needed(&self, index: usize) -> bool {
        self.raster(index).is_some() || self.ray(index)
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
    switched_at: Option<f64>,
    outgoing: Option<usize>,
    seen: f64,
}

const HOLD: f64 = 0.5;
const FADE: f64 = 0.25;

fn transition(previous: Option<History>, level: usize, now: f64) -> History {
    let (switched_at, outgoing) = match previous {
        None => (None, None),
        Some(last) if last.level == level => (last.switched_at, last.outgoing),
        // A second switch finishes the first fade before starting another.
        Some(last) => (Some(now), Some(last.level)),
    };
    History {
        level,
        switched_at,
        outgoing,
        seen: now,
    }
}

impl History {
    fn fade(self) -> Option<Fade> {
        let outgoing = self.outgoing?;
        let elapsed = self.seen - self.switched_at?;
        (elapsed < FADE).then(|| Fade::at(outgoing, elapsed))
    }
}

fn choose(thresholds: &[f32], ppm: f32, now: f64, previous: Option<History>) -> usize {
    if let Some(last) = previous {
        if last.switched_at.is_some_and(|start| now < start + HOLD) {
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

// 1080 pixels high, 60 degree vertical field of view, 8 metres away.
const DEFAULT_COR_MIN_PPM: f32 = 117.0;

pub(super) struct SkinLods {
    cor_min_ppm: f32,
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
            cor_min_ppm: DEFAULT_COR_MIN_PPM,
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
    /// Default for opted-in figures without skin levels. Zero keeps CoR at any distance.
    pub fn set_skin_cor_min_pixels_per_metre(&mut self, value: f32) {
        self.skin_lod.cor_min_ppm = if value.is_finite() && value >= 0. {
            value
        } else {
            DEFAULT_COR_MIN_PPM
        };
    }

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
        self.projected_pixels_per_metre(position, self.pipeline_size().1)
    }

    pub(super) fn projected_pixels_per_metre(&self, position: [f32; 3], height: u32) -> f32 {
        let height = height as f32;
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
        let cor_only = model.thresholds.is_empty();
        if !cor_only && lod.force >= 0 {
            // Only this figure should start fresh when automatic selection resumes.
            lod.figures.remove(&key);
            return Selection {
                level: (lod.force as usize).clamp(model.first, model.thresholds.len()),
                model: Some(model),
                fade: None,
                rays,
            };
        }
        let previous = lod.figures.get(&key).copied();
        // A figure without replacements switches methods without fading geometry.
        let limit = [model.cor_min_ppm.unwrap_or(lod.cor_min_ppm)];
        let thresholds = if cor_only {
            &limit[..]
        } else {
            &model.thresholds
        };
        let level = choose(thresholds, ppm, lod.time, previous).max(model.first);
        let state = transition(previous, level, lod.time);
        lod.figures.insert(key, state);
        Selection {
            model: Some(model),
            level,
            fade: if cor_only { None } else { state.fade() },
            rays,
        }
    }
}

#[cfg(test)]
#[test]
fn skin_lod_uniform_layout() {
    use super::{
        material_system::{PerDrawSlot, PerDrawUniforms},
        Uniforms3D, MODEL_UNIFORM_STRIDE,
    };
    use std::mem::{offset_of, size_of};
    assert_eq!(MODEL_UNIFORM_STRIDE, 256);
    assert!(size_of::<Uniforms3D>() <= MODEL_UNIFORM_STRIDE);
    assert_eq!(offset_of!(Uniforms3D, misc), 208);
    assert_eq!(offset_of!(Uniforms3D, fade), 224);
    assert_eq!(offset_of!(PerDrawUniforms, fade), 224);
    assert_eq!(size_of::<PerDrawUniforms>(), size_of::<Uniforms3D>());
    assert_eq!(size_of::<PerDrawSlot>(), MODEL_UNIFORM_STRIDE);
}

#[cfg(test)]
#[test]
fn skin_lod_fade_schedule() {
    for (elapsed, incoming, outgoing, new_shadow) in [
        (0.0, 1.0, 0.0, false),
        (0.0625, 0.75, -0.25, false),
        (0.125, 0.5, -0.5, true),
        (0.25, 0.0, -1.0, true),
    ] {
        let fade = Fade::at(0, elapsed);
        assert_eq!(
            fade.incoming(),
            Raster {
                dissolve: incoming,
                casts: new_shadow
            }
        );
        assert_eq!(
            fade.outgoing(),
            Raster {
                dissolve: outgoing,
                casts: !new_shadow
            }
        );
    }
    let first = transition(None, 0, 0.0);
    assert!(first.fade().is_none());
    let switch = transition(Some(first), 1, 1.0);
    let middle = transition(Some(switch), 1, 1.125);
    assert_eq!(middle.fade().unwrap().t, 0.5);
    assert!(transition(Some(middle), 1, 1.25).fade().is_none());
    let interrupted = transition(Some(middle), 2, 1.125);
    let fade = interrupted.fade().unwrap();
    assert_eq!((fade.outgoing, fade.t), (1, 0.0));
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
                switched_at: Some(0.0),
                outgoing: None,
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

// A rigid mesh and its last level use the same timing and shadow decision as skins.
#[derive(Default)]
pub(super) struct RigidLevel(Option<History>);
impl RigidLevel {
    pub(super) fn select(&mut self, ppm: f32, threshold: f32, now: f64) -> [Option<Raster>; 2] {
        let level = choose(&[threshold], ppm, now, self.0);
        let state = transition(self.0, level, now);
        self.0 = Some(state);
        let mut draws = [None, None];
        draws[level] = Some(Raster::SOLID);
        if let Some(f) = state.fade() {
            draws[level] = Some(f.incoming());
            if f.t > 0.0 {
                draws[f.outgoing] = Some(f.outgoing());
            } else {
                draws[f.outgoing] = Some(Raster::SOLID);
                draws[level] = None;
            }
        }
        draws
    }
}

#[test]
fn rigid_last_level_uses_the_camera_schedule() {
    let mut state = RigidLevel::default();
    let choice = |state: &mut RigidLevel, ppm, now| state.select(ppm, 10., now);
    assert!(choice(&mut state, 12., 0.)[0].is_some());
    assert!(choice(&mut state, 9.1, 1.)[1].is_none());
    assert!(choice(&mut state, 8.9, 2.)[0].is_some());
    let [Some(a), Some(b)] = choice(&mut state, 12., 2.125) else {
        panic!("missing fade pair")
    };
    assert_eq!(a.dissolve, b.dissolve - 1.);
    assert!(!a.casts && b.casts);
    assert!(choice(&mut state, 12., 2.4)[0].is_none());
    assert!(choice(&mut state, 10.9, 3.)[0].is_none());
    choice(&mut state, 11.1, 3.1);
    assert!(choice(&mut state, 11.1, 3.4)[1].is_none());
}
