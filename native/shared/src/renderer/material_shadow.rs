//! Sun shadows of custom materials with instance streams or impulse deformation.
//! Impulse readers need their own vertex shader even on single meshes. Their depth
//! changes with decay, so it belongs in the moving layer of every selected cascade.
//!
//! The renderer's own shadow shader has no instance stream and knows nothing of what a material's
//! vertex shader does, so instanced draws cast nothing unless their material asks
//! (`Renderer::set_material_casts_shadow`). One that does is drawn into the sun's cascades by a
//! depth-only pipeline made from its own shader: `vs_main` with `view.view_proj` holding the
//! cascade's matrix (a vertex shader that reads `draw.mvp` instead won't do), and, where the
//! shader discards, its fragment shader.
//! `fs_shadow`, where the shader has one, takes the place of `fs_main`: the cut-out without the
//! lighting. With no discard there is no fragment shader at all.
//!
//! Cost is held down by what is drawn and how often:
//! - each material casts into the first `cascades` cascades only (the far layer is the third);
//! - `share` of each tile's instances cast, the leading ones (see `InstanceDrawInfo::keep`);
//! - tiles are culled by the cascade's own box;
//! - the casters are part of the cascade's cached static depth, with the wind at rest. Only a
//!   material that `moves` is drawn every frame, and only into the first cascade; in the others it
//!   stands still. The receivers' blend between two cascades fades one into the other.
//!
//! In the shadow pass `view.camera_pos` is the camera's (distance thinning gives what the picture
//! shows) and the light counts are 0, so a fragment shader's own shadow lookups and light loops
//! end at once.

use super::material_system::{
    InstanceDrawInfo, MaterialDrawCommand, MaterialHandle, MaterialSystem, PerFrameUniforms,
    PerViewUniforms,
};
use super::types::{fnv1a_bytes, InstanceData3D, Vertex3D};
use super::vertex_formats::{self, MeshPipelinePair};
use super::{GpuMesh, MeshDrawRef, Renderer, IDENTITY_MAT4};
use crate::gpu;
use crate::shadows::NUM_CASCADES;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Triangles in one cascade from which on a log line says so, once.
const MANY_TRIANGLES: u64 = 1_000_000;

/// What `set_material_casts_shadow` asked for.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct ShadowCast {
    /// The first this many cascades.
    cascades: usize,
    /// The part of each tile's instances that cast.
    share: f32,
    /// Drawn every frame, in the wind, into the first cascade.
    moves: bool,
}

impl ShadowCast {
    /// `None`: casts nothing.
    pub(super) fn new(cascades: u32, share: f32, moves: bool) -> Option<Self> {
        let cascades = (cascades as usize).min(NUM_CASCADES);
        (cascades > 0 && share > 0.0).then_some(Self {
            cascades,
            share: share.min(1.0),
            moves,
        })
    }

    fn drawn_in(&self, cascade: usize, stage: CasterStage) -> bool {
        let moving = self.moves && cascade == 0;
        cascade < self.cascades && moving == (stage == CasterStage::Moving)
    }
}

/// Which of a cascade's two depths is drawn: the cached one, or what is drawn on it every frame.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum CasterStage {
    Cached,
    Moving,
}

/// What a material's depth-only pipeline is made from, kept for a material that could cast.
pub(crate) struct ShadowRecipe {
    pub(crate) module: super::cor_pipeline::Shader,
    pub(crate) layout: super::cor_pipeline::Layout,
    pub(crate) instanced: bool,
    /// `None`: nothing is cut out, depth only.
    pub(crate) fragment: Option<&'static str>,
}

impl ShadowRecipe {
    pub(super) fn entries(tokens: &[&str], cutout: bool) -> (Option<&'static str>, bool) {
        let mut fragment = cutout.then_some("fs_main");
        let mut helper = false;
        let mut previous = "";
        for &token in tokens {
            match token {
                "discard" if fragment.is_none() => fragment = Some("fs_main"),
                "fs_shadow" if previous == "fn" => fragment = Some("fs_shadow"),
                "world_position_from_skinned" if previous != "fn" => helper = true,
                _ => {}
            }
            previous = token;
        }
        (fragment, helper)
    }

    #[cfg(test)]
    fn fragment_for(tokens: &[&str], cutout: bool) -> Option<&'static str> {
        Self::entries(tokens, cutout).0
    }

    fn pipeline(&self, device: &gpu::Device) -> MeshPipelinePair {
        let buffers = [Vertex3D::desc(), InstanceData3D::desc()];
        MeshPipelinePair::new(
            device,
            &self.module,
            &self.layout,
            &gpu::RenderPipelineDescriptor {
                label: Some("material_shadow"),
                layout: Some(&self.layout),
                vertex: gpu::VertexState {
                    module: &self.module,
                    entry_point: Some("vs_main"),
                    buffers: &buffers[..1 + usize::from(self.instanced)],
                    compilation_options: Default::default(),
                },
                fragment: self.fragment.map(|entry_point| gpu::FragmentState {
                    module: &self.module,
                    entry_point: Some(entry_point),
                    targets: &[],
                    compilation_options: Default::default(),
                }),
                primitive: gpu::PrimitiveState {
                    topology: gpu::PrimitiveTopology::TriangleList,
                    front_face: gpu::FrontFace::Ccw,
                    cull_mode: None,
                    ..Default::default()
                },
                // As the renderer's own casters (shadows.rs).
                depth_stencil: Some(gpu::DepthStencilState {
                    format: gpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(gpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias: gpu::DepthBiasState {
                        constant: 1,
                        slope_scale: 1.0,
                        clamp: 0.0,
                    },
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            },
        )
    }
}

struct Caster {
    cast: ShadowCast,
    pipeline: MeshPipelinePair,
}

/// A cascade's own `PerView`, and the frame uniforms without wind and time. One buffer for each
/// cascade: every write lands before the frame's first command, so a shared one would leave all
/// cascades with the last one's matrix.
struct CascadeViews {
    buffers: [gpu::Buffer; NUM_CASCADES],
    groups: [super::material_system::ViewGroups; NUM_CASCADES],
    rest_frame: gpu::FrameBuffer<PerFrameUniforms>,
    rest_group: gpu::BindGroup,
}

/// The material system's part in the sun's shadow.
#[derive(Default)]
pub(crate) struct MaterialShadows {
    casters: HashMap<MaterialHandle, Caster>,
    views: Option<CascadeViews>,
    /// The camera's `PerView` of this frame.
    camera: Option<Box<PerViewUniforms>>,
    /// Triangles drawn into cached depth, and into moving, so far.
    cached_triangles: AtomicU64,
    moving_triangles: AtomicU64,
    warned: AtomicBool,
}

impl MaterialShadows {
    /// With the frame's uniforms; nothing to do while no material casts.
    pub(crate) fn frame(
        &mut self,
        queue: &gpu::Queue,
        per_frame: &PerFrameUniforms,
        per_view: &PerViewUniforms,
    ) {
        let Some(views) = self.views.as_ref() else {
            return;
        };
        let mut rest = *per_frame;
        rest.time = 0.0;
        rest.delta_time = 0.0;
        rest.wind[2] = 0.0;
        views.rest_frame.write(queue, &rest);
        match self.camera.as_mut() {
            Some(camera) => **camera = *per_view,
            None => self.camera = Some(Box::new(*per_view)),
        }
    }
}

/// `camera`'s view with the light's matrix in place of its own, and no lights.
fn cascade_view(camera: &PerViewUniforms, light_vp: [[f32; 4]; 4]) -> PerViewUniforms {
    let mut view = *camera;
    view.view = IDENTITY_MAT4;
    view.proj = light_vp;
    view.view_proj = light_vp;
    view.prev_view_proj = light_vp;
    // (y is the "shadows on" flag)
    view.dir_light_count = [0.0; 4];
    view.point_light_count = [0.0; 4];
    // (w is the mip bias of the camera's picture: a cascade has its own footprint and no resolve)
    view.shadow_splits[3] = 0.0;
    view
}

type MeshBounds<'a> = (MeshDrawRef<'a>, [f32; 3], [f32; 3]);

/// The renderer's cached meshes by handle and index, with their bounds.
pub(super) fn cached_meshes<'a>(
    cache: &'a HashMap<u64, Option<Vec<GpuMesh>>>,
    driven: &'a super::gpu_driven::GpuDrivenRenderer,
) -> impl Fn(u64, usize) -> Option<MeshBounds<'a>> + Copy + 'a {
    move |handle, index| {
        let mesh = cache.get(&handle)?.as_ref()?.get(index)?;
        Some((
            driven.mesh_draw(&mesh.geometry, mesh.index_count),
            mesh.local_min,
            mesh.local_max,
        ))
    }
}

impl MaterialSystem {
    /// See `Renderer::set_material_casts_shadow`.
    pub(super) fn set_shadow_cast(
        &mut self,
        device: &gpu::Device,
        material: MaterialHandle,
        cast: Option<ShadowCast>,
    ) -> bool {
        let Some(cast) = cast else {
            self.shadows.casters.remove(&material);
            return true;
        };
        if let Some(caster) = self.shadows.casters.get_mut(&material) {
            caster.cast = cast;
            return true;
        }
        let recipe = (material as usize)
            .checked_sub(1)
            .and_then(|index| self.pipelines.get(index)?.as_ref()?.shadow_recipe.as_ref());
        let Some(recipe) = recipe else {
            return false;
        };
        let pipeline = recipe.pipeline(device);
        self.shadows
            .casters
            .insert(material, Caster { cast, pipeline });
        if self.shadows.views.is_none() {
            self.shadows.views = Some(self.create_cascade_views(device));
        }
        true
    }

    pub(super) fn reload_caster(&mut self, device: &gpu::Device, material: MaterialHandle) {
        if let Some(old) = self.shadows.casters.remove(&material) {
            self.set_shadow_cast(device, material, Some(old.cast));
        }
    }

    pub(super) fn reload_impulse_caster(&mut self, old: MaterialHandle, new: MaterialHandle) {
        self.shadows.casters.remove(&old);
        if let Some(caster) = self.shadows.casters.remove(&new) {
            self.shadows.casters.insert(old, caster);
        }
    }

    pub(super) fn refresh_impulse_cascades(&mut self, device: &gpu::Device) {
        if self.shadows.views.is_some() {
            self.shadows.views = Some(self.create_cascade_views(device));
        }
    }

    fn create_cascade_views(&self, device: &gpu::Device) -> CascadeViews {
        let buffers: [gpu::Buffer; NUM_CASCADES] = std::array::from_fn(|_| {
            device.create_buffer(&gpu::BufferDescriptor {
                label: Some("material_shadow_view"),
                size: std::mem::size_of::<PerViewUniforms>() as u64,
                usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        // The stand-in textures: the real group holds the shadow maps that are being drawn.
        let groups = std::array::from_fn(|cascade| self.stand_in_view(device, &buffers[cascade]));
        let rest_frame =
            device.create_frame_buffer::<PerFrameUniforms>("material_shadow_rest_frame");
        let rest_group = self.stand_in_frame(device, &rest_frame);
        CascadeViews {
            buffers,
            groups,
            rest_frame,
            rest_group,
        }
    }

    pub(super) fn split_cascades(&self, material: MaterialHandle) -> Option<usize> {
        match self.shadows.casters.get(&material) {
            None => Some(0),
            Some(c) => (c.cast.share == 1.).then_some(c.cast.cascades),
        }
    }

    /// This frame's material draws that cast into `cascade` at `stage`.
    fn shadow_draws(
        &self,
        cascade: usize,
        stage: CasterStage,
    ) -> impl Iterator<Item = (&MaterialDrawCommand, Option<InstanceDrawInfo>, &Caster)> {
        let commands: &[MaterialDrawCommand] = if self.shadows.casters.is_empty() {
            &[]
        } else {
            self.commands.as_slice()
        };
        commands.iter().filter_map(move |command| {
            let mut instance = command.instance;
            let caster = self.shadows.casters.get(&command.material)?;
            let impulse = self.reads_impulse(command.material);
            // Ordinary single meshes use the renderer's own shadow pipeline.
            if instance.is_none() && !impulse {
                return None;
            }
            // Both a changing pose and field decay affect every selected cascade.
            let visible = if command.skin.is_some()
                || impulse
                || self.instance_cull.split(command.draw_slot).is_some()
            {
                cascade < caster.cast.cascades && stage == CasterStage::Moving
            } else {
                caster.cast.drawn_in(cascade, stage)
            };
            if !visible {
                return None;
            }
            if let Some(i) = &mut instance {
                i.keep *= caster.cast.share;
                i.range = i.range.map(|range| range.for_shadows(self.view_eye));
            }
            Some((command, instance, caster))
        })
    }

    /// Whether any instance of a draw lies in the box `planes`.
    fn draw_reaches(
        &self,
        command: &MaterialDrawCommand,
        instance: Option<InstanceDrawInfo>,
        planes: &[[f32; 4]; 6],
        (lmin, lmax): ([f32; 3], [f32; 3]),
    ) -> bool {
        let Some(instance) = instance else {
            // The pose bounds of a single mesh are already in world space.
            let (min, max) = if let Some(skin) = &command.skin {
                let Some(bounds) = skin.bounds else {
                    return true;
                };
                bounds
            } else {
                super::transform_aabb(&command.model, lmin, lmax)
            };
            return !crate::scene::aabb_outside_frustum(planes, min, max);
        };
        if let Some(runs) = self.range_runs(
            Some(&instance),
            self.view_eye,
            Some((planes, (lmin, lmax))),
            None,
        ) {
            return instance.keep > 0.0 && !runs.is_empty();
        }
        let buffer = (instance.buffer_handle as usize)
            .checked_sub(1)
            .and_then(|index| self.instance_buffers.get(index)?.as_ref());
        let Some(buffer) = buffer.filter(|_| instance.count > 0 && instance.keep > 0.0) else {
            return false;
        };
        buffer.tiles.is_empty()
            || lmin[0] > lmax[0]
            || buffer.tiles.iter().any(|tile| {
                let (bmin, bmax) = tile.placed_bounds(lmin, lmax, Some(&instance));
                !crate::scene::aabb_outside_frustum(planes, bmin, bmax)
            })
    }

    /// `signature` with the casters of `cascade`'s cached depth folded in, and how many draws
    /// they are. Not folded: a material's parameters, which many games write every frame.
    pub(super) fn cached_shadow_casters<'a>(
        &self,
        cascade: usize,
        planes: &[[f32; 4]; 6],
        mut signature: u64,
        meshes: impl Fn(u64, usize) -> Option<MeshBounds<'a>>,
    ) -> (u64, usize) {
        let mut any = 0;
        for (command, instance, _) in self.shadow_draws(cascade, CasterStage::Cached) {
            let Some((_, lmin, lmax)) = meshes(command.mesh_handle, command.mesh_idx) else {
                continue;
            };
            if !self.draw_reaches(
                command,
                instance,
                planes,
                self.instance_bounds(command, (lmin, lmax)),
            ) {
                continue;
            }
            let Some(instance) = instance else { continue };
            any += 1;
            let version = self.instance_buffers[instance.buffer_handle as usize - 1]
                .as_ref()
                .map_or(0, |buffer| buffer.version);
            for part in [
                u64::from(command.material),
                command.mesh_handle,
                command.mesh_idx as u64,
                u64::from(instance.buffer_handle),
                u64::from(version),
                u64::from(instance.count),
                u64::from(instance.keep.to_bits()),
                // #767: a ring that follows the camera moves with its origin
                u64::from(instance.origin[0].to_bits())
                    | u64::from(instance.origin[2].to_bits()) << 32,
                u64::from(instance.origin[1].to_bits()),
            ] {
                signature = fnv1a_bytes(signature, &part.to_le_bytes());
            }
            // the range's eye goes in steps (`InstanceRange::for_shadows`)
            if let Some(range) = instance.range {
                let [x, y, z] = range.eye.unwrap_or_default();
                for v in [range.near, range.far, x, y, z] {
                    signature = fnv1a_bytes(signature, &v.to_bits().to_le_bytes());
                }
            }
        }
        (signature, any)
    }

    /// Whether `cascade` has casters that are drawn every frame.
    pub(super) fn moving_shadow_casters<'a>(
        &self,
        cascade: usize,
        planes: &[[f32; 4]; 6],
        meshes: impl Fn(u64, usize) -> Option<MeshBounds<'a>>,
    ) -> bool {
        self.shadow_draws(cascade, CasterStage::Moving)
            .any(|(command, instance, _)| {
                meshes(command.mesh_handle, command.mesh_idx).is_some_and(|(_, lmin, lmax)| {
                    self.draw_reaches(
                        command,
                        instance,
                        planes,
                        self.instance_bounds(command, (lmin, lmax)),
                    )
                })
            })
    }

    /// Draws the casters of `cascade` at `stage` into the open depth-only `pass`.
    /// The meshes' lifetime is apart from the pass's (the encoder's borrow): one `meshes` serves
    /// every cascade's passes.
    pub(super) fn draw_shadow_casters<'a, 'm: 'a>(
        &'a self,
        queue: &gpu::Queue,
        pass: &mut gpu::RenderPass<'a>,
        (cascade, stage): (usize, CasterStage),
        light_vp: [[f32; 4]; 4],
        meshes: impl Fn(u64, usize) -> Option<MeshBounds<'m>>,
    ) {
        let (Some(views), Some(camera)) = (&self.shadows.views, &self.shadows.camera) else {
            return;
        };
        let planes = crate::scene::extract_frustum_planes(&light_vp);
        let eye = [
            camera.camera_pos[0],
            camera.camera_pos[1],
            camera.camera_pos[2],
        ];
        let mut triangles = 0u64;
        let mut bound = None;
        for (command, instance, caster) in self.shadow_draws(cascade, stage) {
            let Some((mesh, lmin, lmax)) = meshes(command.mesh_handle, command.mesh_idx) else {
                continue;
            };
            let bounds = self.instance_bounds(command, (lmin, lmax));
            if !self.draw_reaches(command, instance, &planes, bounds) {
                continue;
            }
            if bound.is_none() {
                let view = cascade_view(camera, light_vp);
                queue.write_buffer(&views.buffers[cascade], 0, bytemuck::bytes_of(&view));
            }
            let shader = command.skin_module();
            let key = (command.material, mesh.layout, shader.is_some());
            if bound != Some(key) {
                let frame = match stage {
                    CasterStage::Cached => &views.rest_group,
                    CasterStage::Moving => &self.per_frame_bg,
                };
                pass.set_pipeline(caster.pipeline.draw(mesh.layout, shader));
                self.bind_view(
                    pass,
                    &views.groups[cascade],
                    frame,
                    self.view_kind(command.material),
                );
                pass.set_bind_group(2, self.per_material_bg_for(command.material), &[]);
                bound = Some(key);
            }
            self.bind_per_draw(pass, command);
            pass.set_vertex_buffer(0, command.material_vertex(mesh.vertex).slice(..));
            let range = self.bind_instance_buffer(pass, &instance);
            vertex_formats::bind_skin_zero(
                pass,
                mesh.layout,
                vertex_formats::zero_slot(u32::from(instance.is_some())),
                &self.skin_zero,
            );
            pass.set_index_buffer(mesh.index.slice(..), mesh.index.format());
            if let Some(batch) = self.instance_cull.split(command.draw_slot) {
                batch.draw_mesh(pass, cascade + 1);
                continue;
            }
            let instances = self.draw_instance_tiles(
                pass,
                &mesh,
                instance.as_ref(),
                range,
                Some(&planes),
                (Some(eye), eye),
                bounds,
            );
            triangles += u64::from(instances) * u64::from(mesh.index_count / 3);
        }
        let total = match stage {
            CasterStage::Cached => &self.shadows.cached_triangles,
            CasterStage::Moving => &self.shadows.moving_triangles,
        };
        total.fetch_add(triangles, Ordering::Relaxed);
        if triangles > MANY_TRIANGLES && !self.shadows.warned.swap(true, Ordering::Relaxed) {
            eprintln!(
                "[shadow] instanced materials cast {triangles} triangles into cascade {cascade}: \
                 lower the share or the number of cascades (setMaterialCastsShadow)"
            );
        }
    }
}

impl Renderer {
    /// Let an instanced material cast into the sun's shadow: into the first `cascades` cascades
    /// (0: no longer, 3: all, the far layer included), with `share` (0 to 1) of its instances.
    /// `moves`: it sways, so the first cascade gets it every frame and the others get it at rest.
    ///
    /// False for a material that can't: not compiled as instanced, or see-through. Materials that
    /// are drawn without instances cast already.
    pub fn set_material_casts_shadow(
        &mut self,
        material: u32,
        cascades: u32,
        share: f32,
        moves: bool,
    ) -> bool {
        let cast = ShadowCast::new(cascades, share, moves);
        self.material_system
            .set_shadow_cast(&self.device, material, cast)
    }

    /// Triangles that instanced materials have cast since the start: into cached depth, and into
    /// what is drawn every frame.
    pub fn material_shadow_triangles(&self) -> (u64, u64) {
        let shadows = &self.material_system.shadows;
        (
            shadows.cached_triangles.load(Ordering::Relaxed),
            shadows.moving_triangles.load(Ordering::Relaxed),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_material_goes_into_the_cascades_it_asked_for() {
        assert_eq!(ShadowCast::new(0, 1.0, false), None);
        assert_eq!(ShadowCast::new(2, 0.0, false), None);
        assert_eq!(ShadowCast::new(2, f32::NAN, false), None);
        let still = ShadowCast::new(2, 1.0, false).unwrap();
        let drawn = |cast: &ShadowCast, stage| {
            (0..NUM_CASCADES)
                .filter(|&cascade| cast.drawn_in(cascade, stage))
                .collect::<Vec<_>>()
        };
        assert_eq!(drawn(&still, CasterStage::Cached), [0, 1]);
        assert!(drawn(&still, CasterStage::Moving).is_empty());
        let sways = ShadowCast::new(9, 4.0, true).unwrap();
        assert_eq!(sways.share, 1.0);
        assert_eq!(drawn(&sways, CasterStage::Moving), [0]);
        assert_eq!(drawn(&sways, CasterStage::Cached), [1, 2]);
    }

    /// `bloom_mip_bias()` is the camera's in the colour pass and 0 in the shadow's.
    #[test]
    fn a_cascade_has_no_mip_bias() {
        let mut camera: PerViewUniforms = bytemuck::Zeroable::zeroed();
        camera.shadow_splits = [8.0, 25.0, 80.0, -1.58];
        let view = cascade_view(&camera, IDENTITY_MAT4);
        assert_eq!(view.shadow_splits, [8.0, 25.0, 80.0, 0.0]);
    }

    #[test]
    fn a_cut_out_keeps_a_fragment_shader() {
        let plain = ["fn", "vs_main", "fn", "fs_main"];
        assert_eq!(ShadowRecipe::fragment_for(&plain, false), None);
        assert_eq!(ShadowRecipe::fragment_for(&plain, true), Some("fs_main"));
        let discards = ["fn", "fs_main", "discard"];
        assert_eq!(
            ShadowRecipe::fragment_for(&discards, false),
            Some("fs_main")
        );
        let own = ["fn", "fs_main", "discard", "fn", "fs_shadow"];
        assert_eq!(ShadowRecipe::fragment_for(&own, false), Some("fs_shadow"));
    }
}
