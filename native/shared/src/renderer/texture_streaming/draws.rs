//! What model draws ask of texture streaming. Every cached-model draw is queued through
//! [`Renderer::push_model_draw`], which asks for the drawn mesh's textures with the matrix the mesh
//! is drawn with, so a new way to draw a model asks too. A skinned figure asks once for its meshes,
//! where its pose puts them; a virtual-geometry placement for the meshes its clusters show.
//!
//! With nothing streamed each of these is one test of an empty map.

use super::super::bounds::transform_aabb;
use super::super::model_cache::Box3;
use super::super::{skin_lod, CachedModelDraw, GpuMesh, Renderer};
use super::distance_to_box;

type Matrix = [[f32; 4]; 4];

/// The most `matrix` lengthens any direction. Exact when its axes stay at right angles (rotation
/// and scale, uneven or mirrored too); above it otherwise, which asks for a level too many and
/// never one too few.
pub(in crate::renderer) fn largest_stretch(matrix: &Matrix) -> f32 {
    let dot = |a: usize, b: usize| -> f32 {
        (0..3)
            .map(|axis| matrix[a][axis] * matrix[b][axis])
            .sum::<f32>()
            .abs()
    };
    let (xy, xz, yz) = (dot(0, 1), dot(0, 2), dot(1, 2));
    (dot(0, 0) + xy + xz)
        .max(dot(1, 1) + xy + yz)
        .max(dot(2, 2) + xz + yz)
        .sqrt()
        .max(1e-4)
}

/// The box holding both; an empty one (min > max) adds nothing.
fn union(a: Option<Box3>, b: Box3) -> Option<Box3> {
    if b.0[0] > b.1[0] {
        return a;
    }
    Some(a.map_or(b, |a| {
        (
            [0, 1, 2].map(|axis| a.0[axis].min(b.0[axis])),
            [0, 1, 2].map(|axis| a.1[axis].max(b.1[axis])),
        )
    }))
}

/// The most the pose scales `mesh` by, and with `boxed` the box that holds it posed. None when the
/// mesh names a joint past the palette.
///
/// Not in it: where the blend weights change across a triangle, the joints pull its corners apart, and
/// the skin there is stretched by more than any one joint's matrix (the matrices' own blend, and
/// beside it the sum of each weight's gradient times where its joint puts the point). A bending elbow
/// or shoulder can be asked for up to about 0.6 of a level too coarse by that. `LEVEL_BIAS` asks for a
/// whole level more than the screen needs, which covers it while the budget has room; when figures
/// have given that level up, such a crease can be that much softer than the rest of the figure.
///
/// Left as it is on purpose. What can be known once per mesh is the steepest weight gradient of any
/// triangle, and a sound bound is that times how far apart the joints put one point. One narrow
/// blended triangle, as wrists and necks have them, would raise the whole mesh by it in every pose,
/// each level at four times the memory, taken from the other figures. And `uv_density` is the mesh's
/// mean, so a bound on its worst triangle would not make the whole a bound either.
fn posed(
    mesh: &GpuMesh,
    model: &Matrix,
    palette: &[Matrix],
    boxed: bool,
) -> Option<(f32, Option<Box3>)> {
    if mesh.joint_bounds.len() > palette.len() {
        return None;
    }
    let rigid = std::iter::once((&mesh.rigid_bounds, model));
    let parts = mesh.joint_bounds.iter().zip(palette).chain(rigid);
    let (mut stretch, mut held) = (0.0f32, None);
    for (&(lo, hi), matrix) in parts.filter(|((lo, hi), _)| lo[0] <= hi[0]) {
        stretch = stretch.max(largest_stretch(matrix));
        if boxed {
            held = union(held, transform_aabb(matrix, lo, hi));
        }
    }
    if boxed {
        for (center, matrix) in mesh.cor_bounds.iter().zip(palette) {
            if let Some(bounds) = center.posed(matrix) {
                held = union(held, bounds);
            }
        }
    }
    (stretch > 0.0).then_some((stretch, held))
}

/// A mesh drawn through virtual geometry whose textures stream.
pub(in crate::renderer) struct StreamedMesh {
    slots: [u32; 5],
    uv_density: f32,
    bounds: Box3,
    transform: Matrix,
}

impl Renderer {
    /// Queue a cached mesh for the frame. A static one asks for its textures here; a figure's
    /// meshes have asked together (`texture_streaming_observe_figure`).
    pub(in crate::renderer) fn push_model_draw(&mut self, draw: CachedModelDraw) {
        if !draw.skinned && !self.texture_streaming.entries.is_empty() {
            let mesh = self
                .model_gpu_cache
                .get(&draw.cache_handle)
                .and_then(|meshes| meshes.as_ref()?.get(draw.mesh_idx));
            if let Some(mesh) = mesh {
                let bounds = (mesh.local_min, mesh.local_max);
                let (slots, density) = (mesh.material_textures, mesh.uv_density);
                self.observe_mesh(slots, density, bounds, &draw.model);
            }
        }
        self.model_draw_commands.push(draw);
    }

    fn any_streamed(&self, slots: &[u32; 5]) -> bool {
        slots
            .iter()
            .any(|slot| self.texture_streaming.entries.contains_key(slot))
    }

    /// A mesh with the object-space box `bounds`, drawn with `model`, asks for its textures.
    fn observe_mesh(&mut self, slots: [u32; 5], density: f32, bounds: Box3, model: &Matrix) {
        if !self.any_streamed(&slots) {
            return;
        }
        let (lo, hi) = transform_aabb(model, bounds.0, bounds.1);
        let distance = if lo[0] <= hi[0] {
            distance_to_box(self.current_camera_pos, lo, hi)
        } else {
            0.0
        };
        self.ask(slots, density / largest_stretch(model), distance, false);
    }

    fn ask(&mut self, slots: [u32; 5], density: f32, distance: f32, figure: bool) {
        let (pixel_metres, orthographic) = self.streaming_pixel_metres();
        let distance = if orthographic { 1.0 } else { distance };
        self.want_textures(slots, density, distance, pixel_metres, figure);
    }

    /// A skinned figure asks for the textures of the meshes it shows, to the screen or to rays:
    /// posed by `palette` (of the frame's joints), its weightless vertices placed by `model`, and
    /// all of it inside `figure`.
    pub(in crate::renderer) fn texture_streaming_observe_figure(
        &mut self,
        handle_bits: u64,
        model: &Matrix,
        palette: std::ops::Range<usize>,
        figure: Option<Box3>,
        selection: &skin_lod::Selection,
    ) {
        if self.texture_streaming.entries.is_empty() {
            return;
        }
        let Some(Some(meshes)) = self.model_gpu_cache.get(&handle_bits) else {
            return;
        };
        let camera = self.current_camera_pos;
        let palette = &self.frame_joint_data[palette];
        let (to_figure, size) = figure.map_or((0.0, f32::MAX), |(lo, hi)| {
            (distance_to_box(camera, lo, hi), distance_to_box(lo, hi, hi))
        });
        // From two of its sizes away the figure's distance stands for each mesh's: they differ by
        // less than a level (a factor of 1.5), and a crowd need not box every mesh of everyone.
        let boxed = to_figure < 2.0 * size;
        let asks: Vec<([u32; 5], f32, f32)> = meshes
            .iter()
            .enumerate()
            .filter(|(index, mesh)| {
                selection.needed(*index) && self.any_streamed(&mesh.material_textures)
            })
            .map(|(_, mesh)| {
                let (stretch, held) = posed(mesh, model, palette, boxed)
                    .unwrap_or_else(|| (largest_stretch(model), None));
                (
                    mesh.material_textures,
                    mesh.uv_density / stretch,
                    held.map_or(to_figure, |(lo, hi)| distance_to_box(camera, lo, hi)),
                )
            })
            .collect();
        for (slots, density, distance) in asks {
            self.ask(slots, density, distance, true);
        }
    }

    /// What mesh `index` of `model` asks for when virtual geometry draws it; None when none of its
    /// textures stream.
    pub(in crate::renderer) fn streamed_mesh(
        &self,
        model: &crate::models::ModelData,
        index: usize,
    ) -> Option<StreamedMesh> {
        let mesh = &model.meshes[index];
        let slots = [
            mesh.texture_idx,
            mesh.normal_texture_idx,
            mesh.metallic_roughness_texture_idx,
            mesh.emissive_texture_idx,
            mesh.occlusion_texture_idx,
        ]
        .map(|slot| slot.unwrap_or(0));
        self.any_streamed(&slots).then(|| StreamedMesh {
            slots,
            uv_density: mesh.gpu_only().map_or_else(
                || super::uv_density(&mesh.vertices.to_vertices(), &mesh.indices),
                |geometry| geometry.uv_density,
            ),
            bounds: mesh.vertices.bounds(),
            transform: model.mesh_transform(index),
        })
    }

    /// A virtual-geometry placement of `meshes` at `model` asks for their textures.
    pub(in crate::renderer) fn texture_streaming_observe_placement(
        &mut self,
        meshes: &[StreamedMesh],
        model: &Matrix,
    ) {
        for mesh in meshes {
            let world = super::super::mat4_multiply(*model, mesh.transform);
            self.observe_mesh(mesh.slots, mesh.uv_density, mesh.bounds, &world);
        }
    }
}
