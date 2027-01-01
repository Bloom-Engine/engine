//! Hair lit along its strands (`set_strand_light`).
//!
//! A close head shows more than twenty layers of blended hair per pixel, and the scene shader
//! lights every one of them. Here a hair mesh made of ribbons (`strand_rows.rs`) is lit once per
//! strand and step along it: before the translucent pass it is drawn unrolled into a map, two
//! columns per ribbon (its normal turns from one side to the other) for each of its faces (one
//! that twists shows both within a step) and as many rows along it as its size on screen asks
//! for, with the scene shader itself, so every light and shadow it knows is in it. The
//! translucent pass then draws the hair with the light read from the map, and only works out its
//! coverage per pixel.
//!
//! A pixel reads one face only, so the triangles of a face that no pixel can see are not drawn
//! (`strand_faces.rs`). Where a device cannot list them, that face still goes through the vertex
//! stage and stays unlit where that is easy to tell (`strand_turn.rs`, `strand_margin`).
//! BLOOM_STRAND_LIGHT_BOTH_FACES=1 lights it all, for comparison.
//!
//! Its shaders compile on the prewarm threads as soon as the switch is on and such a mesh is
//! loaded (`strands_to_warm`), not when a head first comes into the picture.
//!
//! Only blended, skinned ribbon meshes with the groom profile (2.0) take this path; everything
//! else, and all of it while the switch is off, draws as before.

use super::lazy_pipeline::WarmHandle;
use super::pipelines_ahead::Made;
use super::strand_faces::{Faces, Listed};
use super::strand_rows::{self, StrandRows};
use super::strand_steps::{sane_floor, Figure, Levels};
use super::*;
use crate::gpu;
use crate::gpu::util::DeviceExt;

/// Distances between dynamic uniforms.
const PLACE_STRIDE: u64 = 256;
/// Heads lit along their strands in one frame; more are lit per pixel.
const MAX_PLACED: usize = 32;
/// Rows of the map, so samples along the longest strand. The lowest number is a setting
/// (`strand_steps.rs`), and this is its default.
pub(super) const MIN_STEPS: f32 = 24.0;
pub(super) const MAX_STEPS: f32 = 1024.0;
const GROOM_PROFILE: f32 = 2.0;
/// Columns a ribbon takes: two across its front, which `strand_color` reads between, and two
/// across its back.
const COLUMNS: u32 = 4;
/// Ribbons side by side in the map; a head with more goes on in lines below, as do more heads.
const PER_LINE: u32 = 2048;
const WIDEST: u32 = PER_LINE * COLUMNS;
/// Rows of the map (256 MB at the most); heads past them take longer steps.
const DEEPEST: u32 = 4096;

/// What a cached hair mesh keeps: the second vertex stream (column, place along it from 0 to 1 of
/// the longest strand, its own length on that scale, columns; then `StrandRows::turns`).
pub(super) struct StrandMesh {
    stream: gpu::Buffer,
    rows: u32,
    longest: f32,
    /// The triangles step by step, and how many steps (`strand_faces.rs`).
    steps: Option<(gpu::Buffer, u32)>,
}

impl StrandMesh {
    pub(super) fn steps(&self) -> Option<(&gpu::Buffer, u32)> {
        self.steps.as_ref().map(|(buffer, count)| (buffer, *count))
    }

    pub(super) fn new(device: &gpu::Device, rows: StrandRows) -> Self {
        let StrandRows {
            rows,
            coords,
            turns,
            lengths,
            longest,
            steps,
            tangents: _,
        } = rows;
        let stream: Vec<[f32; 7]> = coords
            .iter()
            .zip(&turns)
            .map(|(&[row, at], &[turn, size, thin])| {
                let length = lengths[row as usize] / longest;
                [row, at / longest, length, rows as f32, turn, size, thin]
            })
            .collect();
        Self {
            stream: device.create_buffer_init(&gpu::util::BufferInitDescriptor {
                label: Some("strand_rows"),
                contents: bytemuck::cast_slice(&stream),
                usage: gpu::BufferUsages::VERTEX,
            }),
            rows,
            longest,
            steps: (!steps.is_empty()).then(|| {
                let buffer = device.create_buffer_init(&gpu::util::BufferInitDescriptor {
                    label: Some("strand_steps"),
                    contents: bytemuck::cast_slice(&steps),
                    usage: gpu::BufferUsages::STORAGE,
                });
                (buffer, steps.len() as u32)
            }),
        }
    }
}

fn stream_desc() -> gpu::VertexBufferLayout<'static> {
    const ATTRIBUTES: [gpu::VertexAttribute; 2] = [
        gpu::VertexAttribute {
            offset: 0,
            shader_location: 7,
            format: gpu::VertexFormat::Float32x4,
        },
        gpu::VertexAttribute {
            offset: 16,
            shader_location: 8,
            format: gpu::VertexFormat::Float32x3,
        },
    ];
    gpu::VertexBufferLayout {
        array_stride: 28,
        step_mode: gpu::VertexStepMode::Vertex,
        attributes: &ATTRIBUTES,
    }
}

/// A draw's `Placed` once more, for the light pass's vertices: once for each face, with the number
/// of steps below zero for the backs.
fn place_desc() -> gpu::VertexBufferLayout<'static> {
    const ATTRIBUTES: [gpu::VertexAttribute; 1] = [gpu::VertexAttribute {
        offset: 0,
        shader_location: 9,
        format: gpu::VertexFormat::Float32x4,
    }];
    gpu::VertexBufferLayout {
        array_stride: 16,
        step_mode: gpu::VertexStepMode::Instance,
        attributes: &ATTRIBUTES,
    }
}

/// Where in the map a draw's strands are lit.
#[derive(Clone, Copy, Debug)]
pub(super) struct Placed {
    column: u32,
    columns: u32,
    /// Its first row, how many the longest strand takes, and its lines of ribbons.
    top: u32,
    steps: u32,
    lines: u32,
    /// Pixels a metre is at one metre from the camera, where a face no pixel reads may be left
    /// out; 0 where both are lit.
    facing: f32,
    slot: u32,
}

impl Placed {
    /// Rows of the map the longest strand takes.
    pub(super) fn steps(&self) -> u32 {
        self.steps
    }
}

struct Pipelines {
    /// The light's (`LIGHT`), then the hair's on screen (`hair_at`).
    shaded: Made<[LazyRenderPipeline; 3]>,
    layout: gpu::BindGroupLayout,
    places: gpu::Buffer,
}

const LIGHT: usize = 0;

/// The hair's pipeline on screen: plain, or with the reactive target.
fn hair_at(reactive: bool) -> usize {
    1 + usize::from(reactive)
}

/// Which of the pipelines frames draw with.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Forms {
    /// Temporal antialiasing is on: the hair writes the reactive target.
    reactive: bool,
    /// Some hair is skinned round its own centres (`cor_skin.rs`).
    centred: bool,
    /// A model is bent (`lazy_pipeline::bend_in_use`).
    bent: bool,
}

struct Map {
    texture: gpu::Texture,
    view: gpu::TextureView,
    size: (u32, u32),
    group: gpu::BindGroup,
}

#[derive(Default)]
pub(super) struct StrandLight {
    /// Pixels between two samples along a strand; 0 is off.
    spacing: f32,
    /// How many samples the longest strand takes.
    pub(super) levels: Levels,
    /// Light the faces no pixel reads as well.
    pub(super) both_faces: bool,
    /// Which triangles are drawn for each face.
    pub(super) faces: Faces,
    pipelines: Option<Pipelines>,
    /// What was last given to the prewarm threads.
    warmed: Option<Forms>,
    map: Option<Map>,
    /// This frame's draws, by their place in `model_draw_commands`.
    placed: HashMap<usize, Placed>,
    /// Hair whose mesh is not made of ribbons, said once for each model and material.
    said: std::sync::Mutex<std::collections::HashSet<(u64, String)>>,
}

fn lock<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

impl StrandLight {
    pub(super) fn reset_pipelines(&mut self) {
        self.pipelines = None;
        self.faces.reset();
        self.warmed = None;
        self.map = None;
    }
    pub(super) fn new() -> Self {
        let spacing = std::env::var("BLOOM_STRAND_LIGHT")
            .ok()
            .and_then(|value| value.trim().parse().ok())
            .map_or(0.0, sane_spacing);
        let floor = std::env::var("BLOOM_STRAND_LIGHT_STEPS")
            .ok()
            .and_then(|value| value.trim().parse().ok())
            .map_or(MIN_STEPS as u32, sane_floor);
        Self {
            spacing,
            levels: Levels::new(floor),
            both_faces: std::env::var("BLOOM_STRAND_LIGHT_BOTH_FACES").is_ok_and(|v| v == "1"),
            ..Default::default()
        }
    }
}

fn sane_spacing(pixels: f32) -> f32 {
    if pixels.is_finite() && pixels > 0.0 {
        pixels.clamp(0.5, 64.0)
    } else {
        0.0
    }
}

fn replace_once(source: String, from: &str, to: &str) -> String {
    assert_eq!(source.matches(from).count(), 1, "strand light: `{from}`");
    source.replacen(from, to, 1)
}

/// The scene shader with the strand stream through its vertex stage.
fn with_stream(source: &str) -> String {
    let source = replace_once(
        source.to_owned(),
        "    @location(6) tangent: vec4<f32>,\n};",
        "    @location(6) tangent: vec4<f32>,\n    @location(7) strand: vec4<f32>,\n};",
    );
    let source = replace_once(
        source,
        "    @location(6) prev_clip: vec4<f32>,",
        "    @location(6) prev_clip: vec4<f32>,\n    @location(7) strand: vec4<f32>,",
    );
    let source = replace_once(
        source,
        "        o.uv = in.uv;",
        "        o.uv = in.uv;\n        o.strand = in.strand;",
    );
    let source = replace_once(
        source,
        "    out.uv = in.uv;",
        "    out.uv = in.uv;\n    out.strand = in.strand;",
    );
    format!("const PER_LINE: u32 = {PER_LINE}u;\n{source}")
}

/// The mesh unrolled into the map, lit as the scene lights it.
pub(super) fn light_shader(scene: &str) -> String {
    let source = replace_once(
        with_stream(scene),
        "    @location(6) tangent: vec4<f32>,\n    @location(7) strand: vec4<f32>,\n};",
        "    @location(6) tangent: vec4<f32>,\n    @location(7) strand: vec4<f32>,\n    \
             @location(8) turn: vec3<f32>,\n    @location(9) place: vec4<f32>,\n};",
    );
    // The fragment stage has no use for the number of ribbons.
    let source = replace_once(
        source,
        "        o.strand = in.strand;",
        "        o.strand = vec4<f32>(in.strand.xyz, strand_margin(in, world4.xyz));",
    );
    // Highlights widen by how far the normal turns in a pixel; a step in the map is more or less.
    let source = replace_once(
        source,
        "    let nm_dx = dpdx(geometric_n);\n    let nm_dy = dpdy(geometric_n);",
        "    let nm_dx = dpdx(geometric_n) / strand_pixels.x;\n    \
             let nm_dy = dpdy(geometric_n) / strand_pixels.y;",
    );
    let source = replace_once(
        source,
        "        o.clip_position = c;",
        "        o.clip_position = strand_texel(in);",
    );
    // `fs_strand_light` returns early, but only where all four pixels of a quad do.
    format!("diagnostic(off, derivative_uniformity);\n{source}")
        + r#"
// Pixels on screen between two samples, across the ribbon and along it.
var<private> strand_pixels: vec2<f32>;

// Where in its part of the map a vertex goes: the ribbons side by side, PER_LINE to a line.
// Drawn twice, the fronts and the backs: those have a negative number of steps.
fn strand_texel(in: VertexInputScene) -> vec4<f32> {
    let ribbon = u32(in.strand.x + 0.5);
    let ribbons = u32(in.strand.w + 0.5);
    let across = f32(ribbon % PER_LINE) + 0.5 * (
        select(0.0, 1.0, in.place.y < 0.0) + select(0.0, 1.0, in.uv.x > 0.5));
    // A ribbon that ends before the middle of its first row would leave that row, which
    // `strand_color` reads for it, unlit: it is drawn over the whole row.
    let rows = in.strand.z * abs(in.place.y);
    let along = select(in.strand.y, in.strand.y / max(rows, 1e-6), rows < 0.51);
    let down = f32(ribbon / PER_LINE) + along;
    return vec4<f32>(
        across / f32(min(ribbons, PER_LINE)) * 2.0 - 1.0,
        1.0 - down / f32((ribbons + PER_LINE - 1u) / PER_LINE) * 2.0, 0.0, 1.0);
}

// How far past edge-on, as a sine, the triangle at a sample must be turned for no pixel to read
// its hidden face: as far as the triangles a row away are turned against it (strand_turn.rs), as
// the camera sees them from another side, and as rounding can turn a narrow one. 2 for never.
fn strand_margin(in: VertexInputScene, at: vec3<f32>) -> f32 {
    let per_metre = in.place.w;
    if (per_metre <= 0.0 || in.turn.x >= 1.5) { return 2.0; }
    // The one joint it hangs on, which must not stretch or shear.
    let weights = in.weights;
    let joints_of = in.joints;
    var heaviest = 0u;
    for (var k = 1u; k < 4u; k++) {
        if (weights[k] > weights[heaviest]) { heaviest = k; }
    }
    let joint = joints.matrices[u32(joints_of[heaviest] + u.misc.x)];
    let x = joint[0].xyz;
    let y = joint[1].xyz;
    let z = joint[2].xyz;
    let sizes = vec3<f32>(dot(x, x), dot(y, y), dot(z, z));
    let most = max(sizes.x, max(sizes.y, sizes.z));
    let least = min(sizes.x, min(sizes.y, sizes.z));
    let shear = max(abs(dot(x, y)), max(abs(dot(y, z)), abs(dot(z, x))));
    if (most <= 0.0 || least < 0.998 * most || shear > 0.001 * most) { return 2.0; }
    let scale = sqrt(most);
    let size = in.turn.y * scale;
    let away = distance(at, lighting.camera_pos.xyz);
    if (away <= 3.0 * size) { return 2.0; }
    let sides = asin(size / (away - size));
    // The rounding of world positions, and of corners on screen to 1/256 of a pixel.
    let thin = max(in.turn.z * scale, 1e-9);
    let largest = max(max(abs(at.x), abs(at.y)), abs(at.z));
    let rounding = (2e-6 * largest + (away + size) / (128.0 * per_metre)) / thin;
    let angle = in.turn.x + sides + rounding + 0.01;
    return select(2.0, sin(angle), angle < 1.5);
}

@fragment
fn fs_strand_light(
    unrolled: VertexOutputScene, @builtin(front_facing) wound: bool,
) -> @location(0) vec4<f32> {
    var in = unrolled;
    // Keep every light sample. Only screen pixels share the dither.
    in.dissolve = vec2<f32>(0.0);
    // Four columns a ribbon, from a multiple of four: two of its front, two of its back.
    let front = (u32(unrolled.clip_position.x) & 2u) == 0u;
    // The side the triangle shows as its front on screen: by its own shape, not by its normals, and
    // by its corners' order, which the map keeps, so a mirrored figure needs nothing more.
    let across = cross(dpdx(unrolled.world_pos), dpdy(unrolled.world_pos));
    let front_side = select(across, -across, wound);
    let eye = lighting.camera_pos.xyz - unrolled.world_pos;
    let seen = dot(front_side, eye) * select(-1.0, 1.0, front);
    let unread = select(
        0.0, 1.0, seen < -unrolled.strand.w * length(front_side) * length(eye));
    // Only as whole quads: the others' slopes need every pixel of theirs.
    let mixed = fwidthFine(unread);
    if (unread > 0.5 && mixed == 0.0 && fwidthFine(mixed) == 0.0) { return vec4<f32>(0.0); }
    // Lit at 0.36 and 0.64 of the way across, near the shaft's sides, not at the columns' middles.
    let inward = select(-0.22, 0.22, (u32(unrolled.clip_position.x) & 1u) == 0u);
    in.normal += dpdx(unrolled.normal) * inward;
    in.world_pos += dpdx(unrolled.world_pos) * inward;
    in.tangent += dpdx(unrolled.tangent) * inward;
    in.color += dpdx(unrolled.color) * inward;
    in.curr_clip += dpdx(unrolled.curr_clip) * inward;
    // Where the sample is on screen: the light clusters and the shadow dither go by it.
    let w = max(in.curr_clip.w, 1e-4);
    let ndc = in.curr_clip.xyz / w;
    in.clip_position = vec4<f32>(
        (vec2<f32>(0.5, 0.5) + vec2<f32>(0.5, -0.5) * ndc.xy) * lighting.room_count.yz,
        ndc.z, 1.0 / w);
    strand_pixels = max(vec2<f32>(
        length(dpdx(in.clip_position.xy)), length(dpdy(in.clip_position.xy))), vec2<f32>(0.25));
    // Nothing near the screen reads it.
    if (in.curr_clip.w <= 0.0 || max(abs(ndc.x), abs(ndc.y)) > 1.25) { discard; }
    return vec4<f32>(shade_main_scene(in, front).color.rgb, 1.0);
}
"#
}

/// The hair on screen: its coverage as the scene shader has it, its light from the map.
pub(super) fn hair_shader(scene: &str) -> String {
    // Hair is not bent by the impulse field, and its group 1 has no field (bindings 20-23).
    let scene = replace_once(
        scene.to_owned(),
        "        let bent = impulse_bend_local(local, prev_local, u.model, u.fade.zw);",
        "        let bent = array<vec3<f32>, 2>(local, prev_local);",
    );
    with_stream(&scene)
        + r#"
@group(1) @binding(40) var strand_map: texture_2d<f32>;
// x = first column, y = rows of the map the longest strand takes, z = first row
@group(1) @binding(41) var<uniform> strand_place: vec4<f32>;

fn strand_color(in: VertexOutputScene, front: bool) -> vec4<f32> {
    let base_uv = material_uv(in.uv, material.uv_transforms[0], material.uv_transforms[1]);
    let base_alpha = textureSampleBias(
        base_color_tex, base_color_samp, base_uv, lighting.shadow_cascade_splits.w).a * in.color.a;
    let alpha = base_alpha * ribbon_coverage(in.uv, fwidth(in.uv.x));
    if (dissolved(in.dissolve, in.clip_position.xy)) { discard; }
    let last = max(floor(in.strand.z * strand_place.y - 0.51), 0.0);
    let at = clamp(in.strand.y * strand_place.y - 0.5, 0.0, last);
    let low = floor(at);
    // The samples lie at 0.36 and 0.64 across; a pixel beyond them goes on as they change.
    let ribbon = u32(max(in.strand.x, 0.0) + 0.5);
    let column = i32(strand_place.x) + i32(ribbon % PER_LINE) * 4 + select(2, 0, front);
    let side = (in.uv.x - 0.36) / 0.28;
    let line = strand_place.z + f32(ribbon / PER_LINE) * strand_place.y;
    let here = i32(line + low);
    let next = i32(line + min(low + 1.0, last));
    let a = mix(textureLoad(strand_map, vec2<i32>(column, here), 0).rgb,
                textureLoad(strand_map, vec2<i32>(column + 1, here), 0).rgb, side);
    let b = mix(textureLoad(strand_map, vec2<i32>(column, next), 0).rgb,
                textureLoad(strand_map, vec2<i32>(column + 1, next), 0).rgb, side);
    return vec4<f32>(max(mix(a, b, at - low), vec3<f32>(0.0)), alpha);
}

struct StrandOut {
    @location(0) color: vec4<f32>,
    @location(1) reactive: f32,
};

@fragment
fn fs_strand(
    in: VertexOutputScene, @builtin(front_facing) front: bool,
) -> @location(0) vec4<f32> {
    return strand_color(in, front);
}

@fragment
fn fs_strand_reactive(
    in: VertexOutputScene, @builtin(front_facing) front: bool,
) -> StrandOut {
    let color = strand_color(in, front);
    return StrandOut(color, clamp(color.a, 0.0, 1.0));
}
"#
}

impl Renderer {
    /// Light groomed hair along its strands, one sample every `pixels` on screen, instead of at
    /// every pixel of every layer. 0, the default, is off.
    pub fn set_strand_light(&mut self, pixels: f32) {
        let spacing = sane_spacing(pixels);
        if spacing > 0.0 && self.strand_light.spacing <= 0.0 {
            self.models_seen.changed();
        }
        self.strand_light.spacing = spacing;
    }

    pub(super) fn strand_light_on(&self) -> bool {
        self.strand_light.spacing > 0.0 && !scene_shading_reduced()
    }

    /// Whether nothing is left to wait for before hair is drawn: the shaders that light it along
    /// its strands compile in the background; asked early, it starts that. Also true while
    /// `set_strand_light` is off or no hair for it is there, on the web, where nothing compiles
    /// ahead of its first use, and when no background thread is left to compile them
    /// (`Prewarming::compiling`): the draw then compiles what it needs. A game asks
    /// `EngineState::strand_light_ready`, which looks at the loaded models first.
    pub fn strand_light_ready(&mut self) -> bool {
        if cfg!(target_arch = "wasm32") || !self.strand_light_on() {
            return true;
        }
        let cold = self.strands_to_warm();
        if !cold.is_empty() {
            super::lazy_pipeline::prewarm(&mut self.prewarming, cold);
        }
        self.strands_drawn_with().iter().all(|p| p.is_built()) || !self.prewarming.compiling()
    }

    /// How many of the pipelines hair is drawn with now are compiled. For tests.
    #[doc(hidden)]
    pub fn strand_light_compiled(&self) -> usize {
        let drawn_with = self.strands_drawn_with();
        drawn_with.iter().filter(|p| p.is_built()).count()
    }

    /// What to compile in the background, once after it changed: nothing while the switch is off
    /// or no model has hair for it.
    pub(super) fn strands_to_warm(&mut self) -> Vec<WarmHandle> {
        // (weighted transparency lights every layer: record_strand_light)
        let weighted = matches!(
            self.transparency_composition_preference,
            TransparencyCompositionPreference::Weighted
        );
        if weighted || !self.strand_light_on() {
            return Vec::new();
        }
        let Some(centred) = self.hair_in_use() else {
            return Vec::new();
        };
        let forms = Forms {
            reactive: temporal_reactive::temporal_reactive_selected(
                self.taa_enabled,
                1,
                || false,
                || 0,
            ),
            centred,
            bent: super::lazy_pipeline::bend_in_use(),
        };
        if self.strand_light.warmed == Some(forms) {
            return Vec::new();
        }
        self.ensure_strand_pipelines();
        self.strand_light.warmed = Some(forms);
        let mut handles = self.strands_drawn_with();
        // Not waited for (`strand_light_ready`): without them hair looks the same.
        handles.extend(self.strand_faces_to_warm(false));
        if centred {
            handles.extend(self.strand_faces_to_warm(true));
        }
        handles
    }

    /// What a frame draws hair with, as last given to the prewarm threads.
    pub(super) fn strands_drawn_with(&self) -> Vec<WarmHandle> {
        let state = &self.strand_light;
        let (Some(pipelines), Some(forms)) = (&state.pipelines, state.warmed) else {
            return Vec::new();
        };
        let skins: &[bool] = if forms.centred {
            &[false, true]
        } else {
            &[false]
        };
        let mut handles = Vec::new();
        for at in [LIGHT, hair_at(forms.reactive)] {
            for &centred in skins {
                handles.push(pipelines.shaded.warm(centred, move |made| &made[at]));
            }
        }
        handles
    }

    /// Whether a mesh of a skinned model is hair the strand light takes, if it is made of ribbons.
    fn is_groom(&self, name: Option<&str>, blended: bool, double_sided: bool) -> bool {
        blended
            && double_sided // the hair pass draws both faces
            && name.is_some_and(|name| {
                self.surface_profiles[0].matching(name) == Some(GROOM_PROFILE)
            })
    }

    /// `is_groom` of a cached mesh.
    pub(super) fn groomed(&self, mesh: &GpuMesh) -> bool {
        mesh.layered_material_bg.is_none()
            && !mesh.transmission.is_active()
            && self.is_groom(
                mesh.profile_name.as_deref(),
                mesh.alpha_mode == MaterialAlphaMode::Blend,
                mesh.double_sided,
            )
    }

    /// `is_groom` of a loaded mesh.
    #[cfg(feature = "models3d")]
    pub(super) fn groomed_mesh(&self, mesh: &crate::models::MeshData) -> bool {
        !mesh.layered_pbr.is_active()
            && !mesh.transmission.is_active()
            && self.is_groom(
                mesh.material_name.as_deref(),
                mesh.alpha_mode == MaterialAlphaMode::Blend,
                mesh.double_sided,
            )
    }

    /// Draws lit along their strands in the last frame. For tests and stats.
    pub fn strand_light_draws(&self) -> usize {
        self.strand_light.placed.len()
    }

    /// The fewest samples the longest strand of a head takes, however small it is on screen:
    /// 2 to 24. 24 is the default, and anything that is not a count brings it back.
    pub fn set_strand_light_steps(&mut self, steps: f32) {
        self.strand_light.levels.set_floor(sane_floor(steps));
    }

    /// Samples along the longest strand in the last frame, the most of any draw. For tests and
    /// stats.
    pub fn strand_light_steps(&self) -> u32 {
        let placed = self.strand_light.placed.values();
        placed.map(|place| place.steps).max().unwrap_or(0)
    }

    /// The map as the last frame left it: four columns a ribbon, alpha 1 where a sample was lit.
    /// For tests.
    #[doc(hidden)]
    pub fn strand_light_map(&self) -> Option<&gpu::Texture> {
        self.strand_light.map.as_ref().map(|map| &map.texture)
    }

    /// Light every sample of the map, those on faces no pixel reads as well. For comparison.
    #[doc(hidden)]
    pub fn set_strand_light_both_faces(&mut self, on: bool) {
        self.strand_light.both_faces = on;
    }

    /// This frame's hair, placed in the map; what does not fit is lit per pixel.
    fn place_strands(&self, levels: &mut Levels) -> (HashMap<usize, Placed>, (u32, u32)) {
        let mut placed = HashMap::new();
        let view = if self.split.active {
            self.split.index
        } else {
            0
        };
        // Side by side, and in a new band below where the width is used up.
        let (mut column, mut top, mut band) = (0, 0, 0);
        let mut size = (0, 0);
        let limit = self.device.limits().max_texture_dimension_2d;
        let (widest, deepest) = (limit.min(WIDEST), limit.min(DEEPEST));
        let vp = mat4_multiply(
            self.current_proj_matrix_unjittered,
            self.current_view_matrix,
        );
        let planes = crate::scene::extract_frustum_planes(&vp);
        let (_, height) = self.render_extent();
        for (id, command) in self.model_draw_commands.iter().enumerate() {
            let Some(Some(meshes)) = self.model_gpu_cache.get(&command.cache_handle) else {
                continue;
            };
            let Some(mesh) = meshes.get(command.mesh_idx) else {
                continue;
            };
            if !command.skinned || !self.groomed(mesh) {
                continue;
            }
            let Some(strands) = mesh.strands.as_ref() else {
                let name = mesh.profile_name.as_deref().unwrap_or_default();
                let model = command.cache_handle;
                if let Some(why) = mesh.strands_refused {
                    if lock(&self.strand_light.said).insert((model, name.to_owned())) {
                        let file = self.model_cost.file(model);
                        let line =
                            strand_rows::unlit_line(name, file, model, command.mesh_idx, why);
                        eprintln!("{line}");
                    }
                }
                continue;
            };
            let (min, max) = command
                .bounds_override
                .unwrap_or_else(|| transform_aabb(&command.model, mesh.local_min, mesh.local_max));
            if min[0] > max[0] || crate::scene::aabb_outside_frustum(&planes, min, max) {
                continue;
            }
            // The nearest the box can be.
            let eye = self.current_camera_pos;
            let gap = [0, 1, 2].map(|k| (min[k] - eye[k]).max(eye[k] - max[k]).max(0.0));
            let near = (gap[0] * gap[0] + gap[1] * gap[1] + gap[2] * gap[2]).sqrt();
            // A metre of the mesh, in pixels: the draw's scale is in its matrix.
            let x = command.model[0];
            let scale = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
            let at_one_metre =
                0.5 * height as f32 * self.current_proj_matrix_unjittered[1][1].abs();
            let per_metre = scale * at_one_metre / near.max(0.05);
            let columns = strands.rows.min(PER_LINE) * COLUMNS;
            let lines = strands.rows.div_ceil(PER_LINE);
            if column + columns > widest {
                (column, top, band) = (0, top + band, 0);
            }
            // Longer steps where the map would grow too deep.
            let room = (deepest - top) / lines;
            let wanted = levels.steps(
                Figure {
                    joint_offset: command.joint_offset.to_bits(),
                    handle: command.cache_handle,
                    mesh: command.mesh_idx,
                    view,
                },
                strands.longest * per_metre / self.strand_light.spacing,
                self.skin_motion_epoch,
            );
            let steps = wanted.min(room);
            let too_few = steps < wanted.min(MIN_STEPS as u32);
            if placed.len() == MAX_PLACED || columns > widest || too_few {
                continue;
            }
            // `strand_turn.rs` looked as far as a row of `MIN_STEPS` goes, at the mesh as it was
            // loaded, and for a camera at a point.
            let one_face = !self.strand_light.both_faces
                && steps >= MIN_STEPS as u32
                && self.current_proj_matrix_unjittered[3][3] == 0.0
                && self
                    .morph
                    .vertex_buffer(command.cache_handle, command.joint_offset, command.mesh_idx)
                    .is_none();
            placed.insert(
                id,
                Placed {
                    column,
                    columns,
                    top,
                    steps,
                    lines,
                    facing: if one_face { at_one_metre } else { 0.0 },
                    slot: placed.len() as u32,
                },
            );
            column += columns;
            band = band.max(steps * lines);
            size = (size.0.max(column), size.1.max(top + steps * lines));
        }
        (placed, size)
    }

    /// Light this frame's hair into the map, ahead of the translucent pass.
    pub(super) fn record_strand_light(
        &mut self,
        encoder: &mut gpu::CommandEncoder,
        profiler: &mut crate::profiler::Profiler,
    ) {
        self.strand_light.placed.clear();
        self.strand_light.faces.listed.clear();
        if !self.strand_light_on()
            || !self.has_blend_model_draws
            || self.weighted_transparency_active
        {
            return;
        }
        let mut levels = std::mem::take(&mut self.strand_light.levels);
        let (placed, size) = self.place_strands(&mut levels);
        self.strand_light.levels = levels;
        if placed.is_empty() {
            return;
        }
        self.ensure_strand_light(size);
        // The light pass works out where on screen a sample is.
        let (width, height) = self.render_extent();
        self.lighting_uniforms.room_count[1] = width as f32;
        self.lighting_uniforms.room_count[2] = height as f32;
        self.flush_lighting_uniforms();
        self.record_strand_faces(encoder, profiler, &placed);
        let state = &self.strand_light;
        let pipelines = state.pipelines.as_ref().expect("made above");
        let map = state.map.as_ref().expect("made above");
        let light = &pipelines.shaded.get()[LIGHT];
        for (id, place) in &placed {
            let [column, steps, top] = [place.column, place.steps, place.top].map(|v| v as f32);
            // One for each face the light pass draws; the hair on screen reads the first.
            let facing = if state.faces.listed.contains_key(id) {
                // (the list has left out what `strand_margin` would)
                0.0
            } else {
                place.facing
            };
            let words = [[column, steps, top, facing], [column, -steps, top, facing]];
            self.queue.write_buffer(
                &pipelines.places,
                u64::from(place.slot) * PLACE_STRIDE,
                bytemuck::cast_slice(&words),
            );
        }
        profiler.begin("strand_light");
        {
            let mut pass = encoder.begin_render(&gpu::RenderTargets {
                label: Some("strand_light"),
                color: &[Some(gpu::ColorTarget::new(
                    &map.view,
                    gpu::LoadOp::Clear(gpu::Color::TRANSPARENT),
                    gpu::StoreOp::Store,
                ))],
                depth: None,
                timestamps: profiler.pass_timestamp_writes("strand_light"),
            });
            let mut active = None;
            pass.set_bind_group(1, &self.lighting_bind_group, &[]);
            pass.set_bind_group(3, &self.joint_bind_group, &[]);
            let mut joint_page = 0;
            for (&id, place) in &placed {
                pass.set_viewport(
                    place.column as f32,
                    place.top as f32,
                    place.columns as f32,
                    (place.steps * place.lines) as f32,
                    0.0,
                    1.0,
                );
                let cor = self.draw_cor(id);
                if active != Some(cor.is_some()) {
                    pass.set_pipeline(light.for_skin(cor.is_some()));
                    active = Some(cor.is_some());
                }
                self.bind_skin(
                    &mut pass,
                    self.model_draw_commands[id].joint_offset,
                    cor,
                    &mut joint_page,
                );
                let at = u64::from(place.slot) * PLACE_STRIDE;
                match state.faces.listed.get(&id) {
                    Some(list) => {
                        self.draw_strand_lists(&mut pass, id, list, &pipelines.places, at)
                    }
                    None => {
                        pass.set_vertex_buffer(2, pipelines.places.slice(at..at + 32));
                        self.draw_strand_mesh(&mut pass, id, 2);
                    }
                }
            }
        }
        profiler.end("strand_light");
        self.strand_light.placed = placed;
    }

    /// The mesh, its material and its strand stream; the pipeline, the light and the joints are
    /// the caller's.
    fn draw_strand_mesh<'a>(&'a self, pass: &mut gpu::RenderPass<'a>, id: usize, faces: u32) {
        let draw = self.bind_strand_mesh(pass, id);
        pass.draw_indexed(draw.index_range(), draw.base_vertex, 0..faces);
    }

    /// Only the triangles a pixel reads, each face from its own list, with its `Placed` from
    /// `at` in `places`.
    fn draw_strand_lists<'a>(
        &'a self,
        pass: &mut gpu::RenderPass<'a>,
        id: usize,
        list: &Listed,
        places: &'a gpu::Buffer,
        at: u64,
    ) {
        self.bind_strand_mesh(pass, id);
        let faces = &self.strand_light.faces;
        let (Some(indices), Some(arguments)) = (&faces.indices, &faces.arguments) else {
            return;
        };
        for face in 0..2 {
            let place = at + 16 * face as u64;
            pass.set_vertex_buffer(2, places.slice(place..place + 16));
            pass.set_index_buffer(
                indices.slice(list.indices[face]..),
                gpu::IndexFormat::Uint32,
            );
            pass.multi_draw_indexed_indirect(arguments, list.arguments[face], 1);
        }
    }

    fn bind_strand_mesh<'a>(
        &'a self,
        pass: &mut gpu::RenderPass<'a>,
        id: usize,
    ) -> MeshDrawRef<'a> {
        let command = &self.model_draw_commands[id];
        let mesh = &self.model_gpu_cache[&command.cache_handle]
            .as_ref()
            .expect("placed draws are cached")[command.mesh_idx];
        let strands = mesh.strands.as_ref().expect("placed draws have strands");
        let (draw, vertex_offset, index_offset) = self
            .gpu_driven
            .mesh_draw_localized(&mesh.geometry, mesh.index_count);
        // A morphed draw's own vertices start at the start of their buffer.
        let (vertex, vertex_offset) = match self.morph.vertex_buffer(
            command.cache_handle,
            command.joint_offset,
            command.mesh_idx,
        ) {
            Some(morphed) => (morphed, 0),
            None => (draw.vertex, vertex_offset),
        };
        pass.set_bind_group(
            0,
            &self.model_uniform_bind_groups[command.uniform_slot],
            &[],
        );
        pass.set_bind_group(2, &mesh.material_bg, &[]);
        pass.set_vertex_buffer(0, vertex.slice(vertex_offset..));
        pass.set_vertex_buffer(1, strands.stream.slice(..));
        pass.set_index_buffer(draw.index.slice(index_offset..), draw.index.format());
        draw
    }

    /// Draw one imported blended draw with its light from the map. False, and nothing drawn, if
    /// it has none there. Leaves another pipeline and light bound.
    pub(super) fn draw_strand_lit<'a>(
        &'a self,
        pass: &mut gpu::RenderPass<'a>,
        id: usize,
        reactive: bool,
    ) -> bool {
        let state = &self.strand_light;
        let (Some(place), Some(pipelines), Some(map)) =
            (state.placed.get(&id), &state.pipelines, &state.map)
        else {
            return false;
        };
        let cor = self.draw_cor(id);
        let hair = &pipelines.shaded.get()[hair_at(reactive)];
        pass.set_pipeline(hair.for_skin(cor.is_some()));
        pass.set_bind_group(1, &map.group, &[place.slot * PLACE_STRIDE as u32]);
        let page = joint_pages::joint_page_of(self.model_draw_commands[id].joint_offset);
        pass.set_bind_group(
            3,
            cor.unwrap_or_else(|| self.joint_page_bind_group(page)),
            &[],
        );
        self.draw_strand_mesh(pass, id, 1);
        true
    }

    fn ensure_strand_pipelines(&mut self) {
        if self.strand_light.pipelines.is_none() {
            self.strand_light.pipelines = Some(self.create_strand_pipelines());
            self.created_pipelines(3);
        }
    }

    fn ensure_strand_light(&mut self, size: (u32, u32)) {
        self.ensure_strand_pipelines();
        let old = self
            .strand_light
            .map
            .as_ref()
            .map_or((0, 0), |map| map.size);
        if old.0 >= size.0 && old.1 >= size.1 {
            return;
        }
        // Grown in steps, so a head that comes nearer does not remake it every frame.
        let limit = self.device.limits().max_texture_dimension_2d;
        let size = (
            size.0.max(old.0),
            size.1.max(old.1).next_multiple_of(128).min(limit),
        );
        let texture = self.device.create_texture(&gpu::TextureDescriptor {
            label: Some("strand_light_map"),
            size: gpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: gpu::TextureUsages::RENDER_ATTACHMENT
                | gpu::TextureUsages::TEXTURE_BINDING
                | gpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&gpu::TextureViewDescriptor::default());
        let pipelines = self.strand_light.pipelines.as_ref().expect("made above");
        let group = self.device.create_bind_group(&gpu::BindGroupDescriptor {
            label: Some("strand_light_map"),
            layout: &pipelines.layout,
            entries: &[
                gpu::BindGroupEntry {
                    binding: 0,
                    resource: self.lighting_buffer.as_entire_binding(),
                },
                gpu::BindGroupEntry {
                    binding: 40,
                    resource: gpu::BindingResource::TextureView(&view),
                },
                gpu::BindGroupEntry {
                    binding: 41,
                    resource: gpu::BindingResource::Buffer(gpu::BufferBinding {
                        buffer: &pipelines.places,
                        offset: 0,
                        size: std::num::NonZeroU64::new(16),
                    }),
                },
            ],
        });
        self.strand_light.map = Some(Map {
            texture,
            view,
            size,
            group,
        });
    }

    fn create_strand_pipelines(&self) -> Pipelines {
        let device = &self.device;
        let uniform = |binding, visibility, dynamic, size| gpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: gpu::BindingType::Buffer {
                ty: gpu::BufferBindingType::Uniform,
                has_dynamic_offset: dynamic,
                min_binding_size: size,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: Some("strand_light_map"),
            entries: &[
                uniform(0, gpu::ShaderStages::VERTEX_FRAGMENT, false, None),
                gpu::BindGroupLayoutEntry {
                    binding: 40,
                    visibility: gpu::ShaderStages::FRAGMENT,
                    ty: gpu::BindingType::Texture {
                        sample_type: gpu::TextureSampleType::Float { filterable: true },
                        view_dimension: gpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                uniform(
                    41,
                    gpu::ShaderStages::FRAGMENT,
                    true,
                    std::num::NonZeroU64::new(16),
                ),
            ],
        });
        let pipeline_layout = |group_1| {
            cor_pipeline::layout(
                device,
                &gpu::PipelineLayoutDescriptor {
                    label: Some("strand_light"),
                    bind_group_layouts: &[
                        Some(&self.uniform_3d_layout),
                        Some(group_1),
                        Some(&self.scene_material_layout),
                        Some(&self.joint_layout),
                    ],
                    immediate_size: 0,
                },
            )
        };
        let (light_layout, hair_layout) = (
            pipeline_layout(&self.lighting_layout),
            pipeline_layout(&layout),
        );
        let making = StrandMaking {
            device: device.clone(),
            light_layout,
            hair_layout,
            clustered: self.froxel.is_some(),
            virtual_map: self.shadow_map.virtual_map.requested(),
            centers: self.material_system.centers_enabled,
        };
        Pipelines {
            shaded: Made::new(Box::new(move || making.pipelines())),
            layout,
            places: device.create_buffer(&gpu::BufferDescriptor {
                label: Some("strand_light_places"),
                size: PLACE_STRIDE * MAX_PLACED as u64,
                usage: gpu::BufferUsages::UNIFORM
                    | gpu::BufferUsages::VERTEX
                    | gpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        }
    }
}

/// All that the strand light's pipelines are made of, for whichever thread makes them.
struct StrandMaking {
    device: gpu::Device,
    light_layout: cor_pipeline::Layout,
    hair_layout: cor_pipeline::Layout,
    clustered: bool,
    virtual_map: bool,
    centers: bool,
}

impl StrandMaking {
    /// In the order of `LIGHT` and `hair_at`.
    fn pipelines(&self) -> [LazyRenderPipeline; 3] {
        let device = &self.device;
        let scene = specialized_scene_shader_source(self.clustered, self.virtual_map);
        let module = |label, source: String, vertex| {
            cor_pipeline::shader(
                device,
                self.centers.then_some(vertex),
                gpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: gpu::ShaderSource::Wgsl(source.into()),
                },
            )
        };
        let light = module(
            "strand_light_shader",
            light_shader(&scene),
            cor_pipeline::Vertex::Light,
        );
        let hair = module(
            "strand_hair_shader",
            hair_shader(SCENE_SHADER),
            cor_pipeline::Vertex::Hair,
        );
        let pipeline = |label,
                        layout: &cor_pipeline::Layout,
                        module: &cor_pipeline::Shader,
                        entry,
                        buffers: &[gpu::VertexBufferLayout<'_>],
                        targets: &[Option<gpu::ColorTargetState>],
                        depth| {
            LazyRenderPipeline::skinnable(
                device,
                module,
                layout,
                &gpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(layout),
                    vertex: gpu::VertexState {
                        module,
                        entry_point: Some("vs_main_scene"),
                        buffers,
                        compilation_options: Default::default(),
                    },
                    fragment: Some(gpu::FragmentState {
                        module,
                        entry_point: Some(entry),
                        targets,
                        compilation_options: Default::default(),
                    }),
                    primitive: gpu::PrimitiveState::default(),
                    depth_stencil: depth,
                    multisample: gpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                },
            )
        };
        let color = |blend| {
            Some(gpu::ColorTargetState {
                format: HDR_FORMAT,
                blend,
                write_mask: gpu::ColorWrites::ALL,
            })
        };
        let blended = color(Some(gpu::BlendState::ALPHA_BLENDING));
        let reactive = Some(gpu::ColorTargetState {
            format: temporal_reactive::TEMPORAL_REACTIVE_FORMAT,
            blend: Some(temporal_reactive::reactive_union_blend()),
            write_mask: gpu::ColorWrites::RED,
        });
        // Tested against the opaque scene, not written: as the per-pixel hair.
        let depth = gpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(gpu::CompareFunction::LessEqual),
            stencil: gpu::StencilState::default(),
            bias: gpu::DepthBiasState::default(),
        };
        [
            pipeline(
                "strand_light",
                &self.light_layout,
                &light,
                "fs_strand_light",
                &[Vertex3D::desc(), stream_desc(), place_desc()],
                &[color(None)],
                None,
            ),
            pipeline(
                "strand_hair",
                &self.hair_layout,
                &hair,
                "fs_strand",
                &[Vertex3D::desc(), stream_desc()],
                &[blended.clone()],
                Some(depth.clone()),
            ),
            pipeline(
                "strand_hair_reactive",
                &self.hair_layout,
                &hair,
                "fs_strand_reactive",
                &[Vertex3D::desc(), stream_desc()],
                &[blended, reactive],
                Some(depth),
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_spacing_that_is_none_is_off() {
        assert_eq!(sane_spacing(0.0), 0.0);
        assert_eq!(sane_spacing(-1.0), 0.0);
        assert_eq!(sane_spacing(f32::NAN), 0.0);
        assert_eq!(sane_spacing(4.0), 4.0);
        assert_eq!(sane_spacing(0.1), 0.5);
    }
}
