//! Uniform + vertex types used throughout the renderer.
//!
//! Pure POD data (`bytemuck::Pod`-derived structs) — no Renderer state,
//! no wgpu resource ownership, no behavior beyond tiny constructors /
//! VertexBufferLayout descriptors. Split out of the 11 500-line
//! renderer monolith so the wiring and the data types are separable.
//!
//! `pub` items that external modules import (`Vertex3D`,
//! `SceneMaterialUniforms`) are re-exported from `renderer/mod.rs`
//! with `pub use types::*;` so their public paths
//! (`crate::renderer::Vertex3D`, etc.) stay stable.

use crate::gpu;
use crate::renderer::IDENTITY_MAT4;

// ============================================================
// Constants
// ============================================================

pub(super) const MAX_UNIFORM_SLOTS: usize = 8;

// ============================================================
// Vertex and Uniform types
// ============================================================

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct Uniforms2D {
    pub(super) screen_size: [f32; 2],
    pub(super) _pad: [f32; 2],
    pub(super) view_proj: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct Uniforms3D {
    pub(crate) mvp: [[f32; 4]; 4],
    pub(crate) model: [[f32; 4]; 4],
    pub(crate) prev_mvp: [[f32; 4]; 4],
    pub(crate) model_tint: [f32; 4],
    /// Skinned draws need all four lanes for joints, skinning, fabric and morphs.
    pub(crate) misc: [f32; 4],
    /// Skinned draws use x for the level and y for the whole draw. Static draws use misc.x.
    pub(crate) fade: [f32; 4],
}

/// Scene-pipeline per-material factors — the scalar parts of a glTF
/// PBR material that get multiplied onto the corresponding texture
/// samples. Sized to a multiple of 16 bytes for UBO alignment.
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SceneMaterialUniforms {
    /// x = metallic_factor, y = roughness_factor,
    /// z = texture workflow (0.0 = scalar factors, 1.0 = glTF
    ///     metallic-roughness GB, 2.0 = specular-glossiness RGBA),
    /// w = alpha_cutoff (0.0 = OPAQUE mode, >0 = MASK/BLEND — fragments
    ///     whose base-colour alpha is below this are discarded).
    pub metal_rough: [f32; 4],
    /// rgb = emissive_factor, w = base-color lower mips store MASK coverage.
    pub emissive: [f32; 4],
    /// rgb = KHR specularFactor, a = glossinessFactor. Only consumed when
    /// metal_rough.z selects the specular-glossiness texture workflow. The separate
    /// skin pipeline reuses RGB for diffuse wrap widths on MR materials.
    pub spec_gloss: [f32; 4],
    /// Two affine rows per standard texture slot, ordered base-color,
    /// normal, metallic-roughness, emissive, occlusion.
    pub uv_transforms: [[f32; 4]; 10],
    /// Micro-shadowing (`micro_shadow.rs`): x = strength, y = 1 when a rule
    /// set it (0: the renderer's global default applies), zw unused.
    pub micro_shadow: [f32; 4],
}

impl SceneMaterialUniforms {
    pub fn new(
        metallic: f32,
        roughness: f32,
        emissive: [f32; 3],
        has_mr_texture: bool,
        specular_glossiness_factor: Option<[f32; 4]>,
        alpha_cutoff: f32,
        alpha_coverage_mips: bool,
        texture_transforms: [crate::models::MaterialTextureAffineTransform;
            crate::models::StandardMaterialTextureSlot::COUNT],
        normal_scale: [f32; 2],
        occlusion_strength: f32,
        leaf_through: Option<[f32; 3]>,
    ) -> Self {
        let mut uv_transforms = [[0.0; 4]; 10];
        for (slot, transform) in texture_transforms.iter().enumerate() {
            uv_transforms[slot * 2] = transform.row_0;
            uv_transforms[slot * 2 + 1] = transform.row_1;
        }
        uv_transforms[2][3] = normal_scale[0];
        uv_transforms[3][3] = normal_scale[1];
        uv_transforms[8][3] = occlusion_strength;
        let leaf = crate::models::MaterialTextureParams::leaf_lanes(leaf_through);
        uv_transforms[4][3] = leaf[0];
        uv_transforms[5][3] = leaf[1];
        uv_transforms[6][3] = leaf[2];
        Self {
            metal_rough: [
                metallic,
                roughness,
                if specular_glossiness_factor.is_some() {
                    2.0
                } else if has_mr_texture {
                    1.0
                } else {
                    0.0
                },
                alpha_cutoff,
            ],
            emissive: [
                emissive[0],
                emissive[1],
                emissive[2],
                if alpha_coverage_mips { 1.0 } else { 0.0 },
            ],
            spec_gloss: specular_glossiness_factor.unwrap_or([1.0; 4]),
            uv_transforms,
            micro_shadow: [0.0; 4],
        }
    }
}

/// Scalar/UV contract used only by imported refractive scene materials.
///
/// Keeping this in a separate UBO and bind-group layout is deliberate:
/// ordinary opaque/masked/BLEND materials retain their original 32-byte
/// material UBO and binding footprint.
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct SceneTransmissionUniforms {
    /// x = transmission factor, y = IOR, z = authored thickness factor,
    /// w = transmission texture is bound and usable.
    pub(crate) transmission: [f32; 4],
    /// rgb = attenuation color, w = attenuation distance in world units.
    /// w == 0 denotes the glTF infinite-distance/no-absorption default.
    pub(crate) attenuation: [f32; 4],
    /// xy = offset, zw = scale for KHR_texture_transform.
    pub(crate) transmission_uv: [f32; 4],
    /// xy = cos/sin(rotation), z = thickness texture is bound/usable,
    /// w = transmission texture UV selector (0 = UV0, 1 = UV1).
    pub(crate) transmission_rotation: [f32; 4],
    /// xy = offset, zw = scale for the thickness texture.
    pub(crate) thickness_uv: [f32; 4],
    /// xy = cos/sin(rotation), z = thickness texture UV selector, w reserved.
    pub(crate) thickness_rotation: [f32; 4],
}

impl SceneTransmissionUniforms {
    pub(crate) fn new(
        transmission: crate::models::MaterialTransmission,
        has_transmission_texture: bool,
        has_thickness_texture: bool,
    ) -> Self {
        let transmission_transform = transmission
            .texture
            .map(|binding| binding.transform)
            .unwrap_or_default();
        let thickness_transform = transmission
            .thickness_texture
            .map(|binding| binding.transform)
            .unwrap_or_default();
        let attenuation_distance = if transmission.attenuation_distance.is_finite()
            && transmission.attenuation_distance > 0.0
        {
            transmission.attenuation_distance
        } else {
            0.0
        };
        let (transmission_sin, transmission_cos) = transmission_transform.rotation.sin_cos();
        let (thickness_sin, thickness_cos) = thickness_transform.rotation.sin_cos();
        Self {
            transmission: [
                transmission.factor.clamp(0.0, 1.0),
                transmission.effective_ior(),
                transmission.effective_thickness_factor(),
                has_transmission_texture as u8 as f32,
            ],
            attenuation: [
                transmission.attenuation_color[0].clamp(0.0, 1.0),
                transmission.attenuation_color[1].clamp(0.0, 1.0),
                transmission.attenuation_color[2].clamp(0.0, 1.0),
                attenuation_distance,
            ],
            transmission_uv: [
                transmission_transform.offset[0],
                transmission_transform.offset[1],
                transmission_transform.scale[0],
                transmission_transform.scale[1],
            ],
            transmission_rotation: [
                transmission_cos,
                transmission_sin,
                has_thickness_texture as u8 as f32,
                transmission_transform.tex_coord as f32,
            ],
            thickness_uv: [
                thickness_transform.offset[0],
                thickness_transform.offset[1],
                thickness_transform.scale[0],
                thickness_transform.scale[1],
            ],
            thickness_rotation: [
                thickness_cos,
                thickness_sin,
                thickness_transform.tex_coord as f32,
                0.0,
            ],
        }
    }
}

// Raised from 4/16: scenes were hard-capped at 16 point lights, the
// audit's top graphics blocker. Arrays stay in a uniform buffer so the
// cap raise works on every backend including WebGL2 (whose 16KB minimum
// UBO size this still fits: 256*32B + 8*32B + header < 9KB). Shaders
// loop only over the live count, so small scenes pay nothing. Per-pixel
// cost for genuinely large light counts is the follow-up (froxel
// clustering); this change removes the capability ceiling.
pub(crate) const MAX_DIR_LIGHTS: usize = 8;
pub(crate) const MAX_POINT_LIGHTS: usize = 256;
// Unshadowed spot lights (car headlights, torches): a short list of their own, looped in the
// scene shaders after the point lights. Not clustered, not in the point-light list, so the
// froxel pass, shadow compaction, materials and reflections are untouched by them.
// 32 x 64 B keeps the whole block under WebGL2's 16 KB uniform minimum.
pub(crate) const MAX_SPOT_LIGHTS: usize = 32;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct SpotLight {
    pub(super) position: [f32; 4],  // xyz + range
    pub(super) color: [f32; 4],     // rgb + intensity
    pub(super) direction: [f32; 4], // xyz (unit) + cos(outer half angle)
    pub(super) cone: [f32; 4], // x = cos(inner half angle), y = near fade (m, 0 = off), z = sin(upper cut-off), w = 1 cut-off on
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct DirLight {
    pub(super) direction: [f32; 4], // xyz + intensity
    pub(super) color: [f32; 4],     // rgb + _pad
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct PointLight {
    pub(super) position: [f32; 4], // xyz + range
    pub(super) color: [f32; 4],    // rgb + intensity
}

/// One irradiance box: a grid of probes over its hull, the first probe to the last.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct IrradianceBox {
    pub(super) origin: [f32; 4],  // xyz = first probe, w = intensity
    pub(super) step: [f32; 4],    // xyz = 1 / spacing, w = 1 on, 0 off
    pub(super) count: [u32; 4],   // xyz = probes a side, w = index of the first one (0 or 256)
    pub(super) fade_lo: [f32; 4], // xyz = spacing / metres of fade at the low sides, w = contact
    pub(super) fade_hi: [f32; 4], // xyz = the same at the high sides
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct LightingUniforms {
    pub(super) ambient: [f32; 4],                      // rgb + intensity
    pub(super) light_dir: [f32; 4],                    // xyz + intensity (legacy, kept for compat)
    pub(super) light_color: [f32; 4],                  // rgb + _pad (legacy)
    pub(super) dir_light_count: [f32; 4],              // [count, 0, 0, 0]
    pub(super) dir_lights: [DirLight; MAX_DIR_LIGHTS], // additional directional lights
    pub(super) point_light_count: [f32; 4],            // [count, 0, 0, 0]
    pub(super) point_lights: [PointLight; MAX_POINT_LIGHTS], // point lights
    /// Camera world-space position (xyz) + env intensity multiplier
    /// (w). Scene shader uses xyz to compute V = normalize(camera_pos
    /// - world_pos) for GGX specular, and multiplies w into every env
    /// sample so IBL stays in sync with the sky pass when the user
    /// scales their HDR. Written once per frame before the main pass.
    pub(super) camera_pos: [f32; 4],
    /// Cascaded shadow map: 3 light view-projection matrices (one per
    /// cascade). Scene shader selects the tightest cascade based on
    /// the fragment's view-space depth and projects through the
    /// corresponding matrix for shadow-map UV.
    pub(super) shadow_cascade_vps: [[[f32; 4]; 4]; 3],
    /// View-space Z split distances for cascade selection (xyz = split
    /// distances for cascades 0/1/2, w = unused). Fragment at depth z
    /// uses cascade i where z <= cascade_splits[i].
    pub(super) shadow_cascade_splits: [f32; 4],
    /// Camera view matrix — passed to the shader so the fragment shader
    /// can compute view-space Z for cascade selection without an extra
    /// buffer binding.
    pub(super) shadow_view_matrix: [[f32; 4]; 4],
    /// Wind for foliage sway in the built-in scene vertex shader:
    /// xy = wind direction in the XZ plane (magnitude scales sway),
    /// z = amplitude, w = elapsed time (seconds) for the sway phase.
    /// Appended last so existing field offsets stay stable.
    pub(super) wind: [f32; 4],
    /// Cloud deck for the built-in scene shader: x = shadow strength,
    /// y = deck height (m), z = feature scale, w = drift speed (m/s).
    /// Strength 0 = the scene ignores the clouds. Appended last so existing
    /// field offsets stay stable.
    pub(super) cloud: [f32; 4],
    /// x = delta_time (seconds). The scene VS needs LAST frame's wind offset to
    /// emit a correct motion vector for swaying foliage — without it TAA sees
    /// velocity 0 on every moving leaf and ghosts them. Appended last so existing
    /// field offsets stay stable. y / z = the two facings between which a cut-out card
    /// seen edge on is thinned out (`set_cutout_edge_fade`; 0 / 0 = off). w = the share of the
    /// environment's specular reflection taken away from cut-out materials
    /// (`set_cutout_env_specular`; 0 = none taken).
    pub(super) frame_misc: [f32; 4],
    /// Weather (`set_weather`): x = cloud cover, 0 a clear day to 1 a closed
    /// overcast, negative = no weather set (the fair-weather deck); y = how
    /// wet surfaces are, 0 to 1. zw reserved. Appended last so existing field
    /// offsets stay stable.
    pub(super) weather: [f32; 4],
    /// Unshadowed spot lights (`add_spot_light`): x = count. Appended last so
    /// existing field offsets stay stable.
    pub(super) spot_light_count: [f32; 4],
    pub(super) spot_lights: [SpotLight; MAX_SPOT_LIGHTS],
    pub(super) probe_origin: [f32; 4],        // xyz, enabled
    pub(super) probe_step: [f32; 4],          // inverse grid spacing, high-quality AO
    pub(super) probe_sh: [[[f32; 4]; 4]; 48], // RGB and sky transfer, L0/L1 in each row
    /// Light bounced off sunlit ground and walls (`set_bounce_light`): rgb
    /// irradiance colour, w = strength; 0 = off. Per frame (begin_frame
    /// resets it), so a scene that never sets it renders as before.
    /// Appended last so existing field offsets stay stable.
    pub(super) bounce: [f32; 4],
    /// The bounce's two terms for this frame (`set_bounce_terms`, reset with
    /// `bounce`): x = the ground's weight, y = the walls' weight. Used only
    /// with a bounce grid; zw reserved.
    pub(super) bounce_terms: [f32; 4],
    /// The bounce grid (`set_bounce_grid`): x, z of its first cell's corner,
    /// 1 / cell size (m), w = cells a side (0 = no grid: the old one-colour
    /// bounce). Kept until set again.
    pub(super) bounce_origin: [f32; 4],
    /// Per cell, row by row (z, then x), two words of four 8-bit unorm
    /// numbers: what the ground gives back (rgb albedo) and the share of it
    /// the sun reaches (a), then the walls' albedo (rgb) and how much of the
    /// view they fill (a). Packed (2 KB, not 8) so the renderer stays small.
    pub(super) bounce_cells: [[u32; 4]; BOUNCE_CELLS / 2],
    /// Room lights for this frame (`set_room_light`, opt-in; begin_frame resets
    /// the count to 0): x = how many of `room_lights` are in use.
    pub(super) room_count: [f32; 4],
    /// ROOM_LIGHT_WORDS vec4s a light: the room's box (centre xyz, cos yaw;
    /// half extents xyz, sin yaw), the sun's patch in it (centre xyz, radius
    /// squared; its normal xyz, w unused) and what it gives (flux rgb, w = the
    /// room's fill: irradiance per unit flux, the light the room gives back
    /// to itself). See `room_light_irradiance` in the scene shader.
    pub(super) room_lights: [[f32; 4]; MAX_ROOM_LIGHTS * ROOM_LIGHT_WORDS],
    /// How many occluders each room light has this frame (`set_room_occluder`,
    /// opt-in; begin_frame resets them to 0): room i's count in word i / 4,
    /// lane i % 4.
    pub(super) room_occ_count: [[f32; 4]; MAX_ROOM_LIGHTS / 4],
    /// MAX_ROOM_OCCLUDERS a room, two vec4s each: a capsule (or a sphere,
    /// its two ends one point) standing for a thing in the room: one end xyz
    /// and the radius, the other end xyz (w unused). The room light's patch
    /// and fill are shaded by them. See `room_light_irradiance`.
    pub(super) room_occ: [[f32; 4]; MAX_ROOM_LIGHTS * MAX_ROOM_OCCLUDERS * 2],
    /// xy correct velocity jitter for last frame's depth, z enables the lookup.
    pub(super) specular_history: [f32; 4],
    /// The irradiance boxes (`set_irradiance_box`, `irradiance_boxes.rs`): x = 1, a box is on;
    /// y = 1, one of them asks for contact. From here to the end the block is uploaded by itself,
    /// and only when a box changed (`lighting_upload.rs`). Appended last so existing field offsets
    /// stay stable.
    pub(super) irradiance_state: [f32; 4],
    pub(super) irradiance_boxes: [IrradianceBox; 2],
    /// A byte a probe, 256 a box: its weight in the blend, never 0.
    pub(super) irradiance_validity: [[u32; 4]; 32],
    /// Two words a probe, 256 a box: red, green | blue, sky; four half floats each.
    pub(super) irradiance_probes: [[u32; 4]; 1024],
}

/// Occluders a room light can have a frame (`set_room_occluder`).
pub(crate) const MAX_ROOM_OCCLUDERS: usize = 16;

/// Room lights a frame (`set_room_light`) and the vec4 words of each.
pub(crate) const MAX_ROOM_LIGHTS: usize = 12;
pub(crate) const ROOM_LIGHT_WORDS: usize = 5;

/// Cells in the bounce grid (16 a side).
pub(crate) const BOUNCE_SIDE: usize = 16;
pub(crate) const BOUNCE_CELLS: usize = BOUNCE_SIDE * BOUNCE_SIDE;

impl LightingUniforms {
    pub(super) fn defaults() -> Self {
        Self {
            ambient: [1.0, 1.0, 1.0, 0.3],
            light_dir: [0.5, 1.0, 0.3, 0.7],
            light_color: [1.0, 1.0, 1.0, 0.0],
            dir_light_count: [0.0; 4],
            dir_lights: [DirLight {
                direction: [0.0; 4],
                color: [0.0; 4],
            }; MAX_DIR_LIGHTS],
            // y: the sun's shadow floor (set_sun_shadow_floor)
            point_light_count: [0.0, super::light_api::SUN_SHADOW_FLOOR, 0.0, 0.0],
            point_lights: [PointLight {
                position: [0.0; 4],
                color: [0.0; 4],
            }; MAX_POINT_LIGHTS],
            // w = env_intensity multiplier for IBL + sky. 1.0 matches
            // the path-traced reference; apps with bright HDR envs
            // typically dial to 0.2–0.5 via set_env_intensity.
            camera_pos: [0.0, 0.0, 0.0, 1.0],
            shadow_cascade_vps: [IDENTITY_MAT4; 3],
            shadow_cascade_splits: [8.0, 25.0, 80.0, 0.0],
            shadow_view_matrix: IDENTITY_MAT4,
            wind: [0.0, 0.0, 0.0, 0.0],
            cloud: [0.0, 420.0, 0.0035, 8.0],
            frame_misc: [0.0; 4],
            weather: [-1.0, 0.0, 0.0, 0.0],
            spot_light_count: [0.0; 4],
            spot_lights: [SpotLight {
                position: [0.0; 4],
                color: [0.0; 4],
                direction: [0.0; 4],
                cone: [0.0; 4],
            }; MAX_SPOT_LIGHTS],
            probe_origin: [0.; 4],
            probe_step: [0.; 4],
            probe_sh: [[[0.; 4]; 4]; 48],
            bounce: [0.0; 4],
            bounce_terms: [0.0; 4],
            bounce_origin: [0.0; 4],
            bounce_cells: [[0; 4]; BOUNCE_CELLS / 2],
            room_count: [0.0; 4],
            room_lights: [[0.0; 4]; MAX_ROOM_LIGHTS * ROOM_LIGHT_WORDS],
            room_occ_count: [[0.0; 4]; MAX_ROOM_LIGHTS / 4],
            room_occ: [[0.0; 4]; MAX_ROOM_LIGHTS * MAX_ROOM_OCCLUDERS * 2],
            specular_history: [0.0; 4],
            irradiance_state: [0.0; 4],
            irradiance_boxes: bytemuck::Zeroable::zeroed(),
            irradiance_validity: [[0; 4]; 32],
            irradiance_probes: [[0; 4]; 1024],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex2D {
    pub position: [f32; 2],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

impl Vertex2D {
    pub fn desc() -> gpu::VertexBufferLayout<'static> {
        gpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as gpu::BufferAddress,
            step_mode: gpu::VertexStepMode::Vertex,
            attributes: &[
                gpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: gpu::VertexFormat::Float32x2,
                },
                gpu::VertexAttribute {
                    offset: 8,
                    shader_location: 1,
                    format: gpu::VertexFormat::Float32x2,
                },
                gpu::VertexAttribute {
                    offset: 16,
                    shader_location: 2,
                    format: gpu::VertexFormat::Float32x4,
                },
            ],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex3D {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4],
    pub uv: [f32; 2],
    pub joints: [f32; 4],  // bone indices (as floats for simplicity)
    pub weights: [f32; 4], // bone weights (sum to 1.0, or all 0.0 for unskinned)
    pub tangent: [f32; 4], // xyz = tangent direction, w = bitangent sign (±1). All zero = no tangent data; scene shader then skips normal mapping.
}

impl Default for Vertex3D {
    fn default() -> Self {
        bytemuck::Zeroable::zeroed()
    }
}

impl Vertex3D {
    pub fn desc() -> gpu::VertexBufferLayout<'static> {
        gpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as gpu::BufferAddress,
            step_mode: gpu::VertexStepMode::Vertex,
            attributes: &[
                gpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: gpu::VertexFormat::Float32x3,
                }, // position
                gpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: gpu::VertexFormat::Float32x3,
                }, // normal
                gpu::VertexAttribute {
                    offset: 24,
                    shader_location: 2,
                    format: gpu::VertexFormat::Float32x4,
                }, // color
                gpu::VertexAttribute {
                    offset: 40,
                    shader_location: 3,
                    format: gpu::VertexFormat::Float32x2,
                }, // uv
                gpu::VertexAttribute {
                    offset: 48,
                    shader_location: 4,
                    format: gpu::VertexFormat::Float32x4,
                }, // joints
                gpu::VertexAttribute {
                    offset: 64,
                    shader_location: 5,
                    format: gpu::VertexFormat::Float32x4,
                }, // weights
                gpu::VertexAttribute {
                    offset: 80,
                    shader_location: 6,
                    format: gpu::VertexFormat::Float32x4,
                }, // tangent
            ],
        }
    }
}

/// Refractive-only glTF TEXCOORD_1 stream.
///
/// This is deliberately a separate vertex buffer at slot 1/location 7. It is
/// allocated and fetched only for physical materials that actually sample
/// UV1, so `Vertex3D` and every ordinary scene pipeline remain unchanged.
pub(crate) fn secondary_uv_desc() -> gpu::VertexBufferLayout<'static> {
    gpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<[f32; 2]>() as gpu::BufferAddress,
        step_mode: gpu::VertexStepMode::Vertex,
        attributes: &[gpu::VertexAttribute {
            offset: 0,
            shader_location: 7,
            format: gpu::VertexFormat::Float32x2,
        }],
    }
}

/// Per-instance data for materials compiled with `wants_instancing = true`.
/// Bound at vertex buffer slot 1, step_mode = Instance. Layout is fixed
/// at engine V1; future extensions can parameterise from a material desc.
///
/// Per-vertex attributes use shader_location 0..6. Per-instance
/// attributes start at shader_location 7. The TS-side flat layout is 9
/// floats per instance (pos.xyz, rot_y, scale, tint.rgba); the Rust
/// side pads each instance to 12 floats so the GPU stride matches the
/// 48-byte vec4-aligned layout.
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct InstanceData3D {
    pub position: [f32; 3], // world-space position
    pub rot_y: f32,         // Y-axis rotation in radians
    pub scale: f32,         // uniform scale multiplier (1.0 = no scale)
    pub tint: [f32; 4],     // RGBA tint multiplier (1,1,1,1 = no tint)
    /// EN-026 — was pure padding to the 16-byte boundary; now carried to the
    /// shader as `@location(11) instance_extra: vec3<f32>`. The three floats
    /// were already being uploaded, so exposing them costs nothing: no stride
    /// change, no extra bandwidth. Particles use them for (atlas frame,
    /// velocity-stretch length, random seed); anything else can leave them 0
    /// and simply not declare location 11 — a vertex buffer may carry
    /// attributes the shader does not consume.
    pub extra: [f32; 3],
}

impl InstanceData3D {
    pub fn desc() -> gpu::VertexBufferLayout<'static> {
        gpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as gpu::BufferAddress,
            step_mode: gpu::VertexStepMode::Instance,
            attributes: &[
                gpu::VertexAttribute {
                    offset: 0,
                    shader_location: 7,
                    format: gpu::VertexFormat::Float32x3,
                }, // position
                gpu::VertexAttribute {
                    offset: 12,
                    shader_location: 8,
                    format: gpu::VertexFormat::Float32,
                }, // rot_y
                gpu::VertexAttribute {
                    offset: 16,
                    shader_location: 9,
                    format: gpu::VertexFormat::Float32,
                }, // scale
                gpu::VertexAttribute {
                    offset: 20,
                    shader_location: 10,
                    format: gpu::VertexFormat::Float32x4,
                }, // tint
                gpu::VertexAttribute {
                    offset: 36,
                    shader_location: 11,
                    format: gpu::VertexFormat::Float32x3,
                }, // extra (EN-026)
            ],
        }
    }
}

// ============================================================
// Draw call tracking
// ============================================================

pub(super) struct DrawCall2D {
    pub(super) scissor: usize,
    pub(super) texture_idx: u32,
    pub(super) uniform_idx: u32,
    pub(super) index_start: u32,
}

pub(super) struct DrawCall3D {
    pub(super) texture_idx: u32,
    pub(super) index_start: u32,
    /// First vertex of this segment in `vertices_3d` — lets the shadow
    /// pass lazily scan primitive-only segments for bounds.
    pub(super) vertex_start: u32,
    /// World AABB of the segment's content. Non-skinned verts contribute
    /// their (already world-space) positions; skinned model draws
    /// contribute the union of their joint-transformed rest AABBs (a
    /// rigorous conservative bound: a skinned vertex is a convex blend
    /// of per-joint transforms of the same rest position).
    /// `wmin[0] > wmax[0]` = not yet computed.
    pub(super) wmin: [f32; 3],
    pub(super) wmax: [f32; 3],
    /// Segment contains skinned (animated) vertices → its rendered
    /// output changes every frame, so shadow caching must treat it as
    /// always-dirty for the cascades it touches.
    pub(super) has_skinned: bool,
    /// FNV-1a over the non-skinned vertex positions appended to this
    /// segment — a cheap content identity so static immediate geometry
    /// (e.g. pickups re-submitted identically every frame) doesn't
    /// dirty the shadow cascades it sits in.
    pub(super) content_hash: u64,
    /// True when bounds/hash were maintained inline (model draws).
    /// False → primitive-only segment, scanned on demand.
    pub(super) bounded: bool,
    /// Drawn while `setDrawShadowCasting(false)` was in effect: the shadow
    /// pass skips the segment.
    pub(super) cast_shadow: bool,
    /// Drawn while `setDrawLocalShadowCasting(false)` was in effect: the
    /// local lights' shadow cubes skip the segment (the sun still sees it).
    pub(super) local_cast: bool,
}

pub(super) const FNV_OFFSET: u64 = 0xcbf29ce484222325;

#[inline]
pub(super) fn fnv1a_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[derive(PartialEq, Clone, Copy)]
pub enum RenderMode {
    ScreenSpace,
    Mode2D,
    Mode3D,
}

// ============================================================
// Pass / compute uniform params (moved out of mod.rs, EN-052)
// ============================================================
// Pure POD uniform structs for the sky, GI, SSR, post, and PT
// passes plus the card-ortho helper. Fields are pub(super) so the
// renderer and its pass submodules can build them by literal.

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct PrefilterUniforms {
    /// x = roughness (∈ [0, 1]), y = sample count, zw = mip resolution
    pub(super) params: [f32; 4],
}

// ============================================================
// Sky / equirectangular HDR background shader
// ============================================================
//
// Renders a fullscreen triangle with z=1 (far plane) and samples the
// environment map by the world-space view direction reconstructed from
// inverse VP. Tone-maps with the same ACES curve the rest of the
// renderer uses so the background blends seamlessly with lit
// geometry. Always overwrites depth — the 3D opaque pass drawn after
// will occlude wherever it has actual geometry.

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct SkyUniforms {
    /// Camera right vector × tan(fovy/2) × aspect — pre-scaled so the
    /// fragment shader just multiplies by NDC.x to get the horizontal
    /// offset from the forward direction.
    /// `.w` = camera world position X (see below).
    pub(super) right: [f32; 4],
    /// Camera up vector × tan(fovy/2). `.w` = camera world position Y.
    pub(super) up: [f32; 4],
    /// Camera forward unit vector. `.w` = camera world position Z.
    ///
    /// The camera POSITION rides in the spare `.w` lanes of the three basis
    /// vectors. The sky pass never needed it — a sky at infinity only cares
    /// which way you are looking — but the cloud deck is anchored in world
    /// space so that its shadow lands under it, and that makes the camera's
    /// position load-bearing. Packing it here keeps the bind group unchanged.
    pub(super) forward: [f32; 4],
    /// x = intensity multiplier, y = elapsed seconds (the cloud deck's clock);
    /// zw padding.
    pub(super) intensity: [f32; 4],
    /// Cloud deck: x = shadow strength, y = deck height (m), z = feature scale
    /// (noise units per metre), w = drift speed (m/s). Same vec4 the world
    /// materials get, so the sky and the ground cannot disagree.
    pub(super) cloud: [f32; 4],
    /// xy = wind direction in the XZ plane — the clouds drift downwind, the
    /// same way the grass is leaning.
    pub(super) wind: [f32; 4],
    /// The previous frame's unjittered view-projection, for the sky's
    /// rotation motion; read only when `intensity.w` is 1 (the platform
    /// upscaler in use: platform_upscale.rs).
    pub(super) prev_vp: [[f32; 4]; 4],
}

// EN-005 Phase 2 — uniforms for the procedural sky path.
//
// `SkyViewParams` drives the sky-view LUT compute shader (recomputed
// when the sun moves). `SunUniforms` drives the per-frame sun-disk
// composite in the procedural sky fragment shader.

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct SkyViewParams {
    /// xyz = sun direction (world space, unit), w = sun intensity scale.
    pub(super) sun: [f32; 4],
    /// x = rayleigh density mult, y = mie density mult, z = ground albedo, w unused.
    pub(super) knobs: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct SunUniforms {
    /// xyz = sun direction (unit), w = sun intensity.
    pub(super) sun: [f32; 4],
    /// x = sun angular radius (rad), y = limb darkening (0..1), zw unused.
    pub(super) params: [f32; 4],
}

// EN-005 V2 — aerial-perspective compute uniforms.
//
// Driven each frame from the renderer (camera + sun + atmosphere
// knobs). Layout must mirror `AerialParams` in
// AERIAL_PERSPECTIVE_SHADER_WGSL exactly.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct AerialParams {
    /// The view ray under a voxel, in world space and not normalized, is
    /// `ray_mid + ndc.x * ray_right + ndc.y * ray_up` (w unused). Build them
    /// with `atmosphere_lut::aerial_params`.
    pub(super) ray_mid: [f32; 4],
    pub(super) ray_right: [f32; 4],
    pub(super) ray_up: [f32; 4],
    /// xyz = sun direction (unit), w = sun intensity scalar.
    pub(super) sun: [f32; 4],
    /// x = rayleigh density mult, y = mie density mult, z = strength,
    /// w = max distance the LUT covers (km), negative with its slices spread quadratically.
    pub(super) knobs: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct HizLinearizeParams {
    /// xy = inv_size, z = proj[2][2], w = proj[3][2]
    pub(super) params: [f32; 4],
    /// xy = mip-0 size, zw unused
    pub(super) size: [u32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct HizDownsampleParams {
    /// xy = dst-mip size, zw unused
    pub(super) size: [u32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct SsaoParams {
    /// xy = inv_size (1/half_w, 1/half_h), z = radius (world units),
    /// w = strength
    pub(super) params: [f32; 4],
    /// x = proj[0][0], y = proj[1][1], z = proj[2][0] (TAA jitter),
    /// w = proj[2][1] (TAA jitter). Column-major: proj[col][row].
    pub(super) proj_row01: [f32; 4],
    /// x = proj[2][2], y = proj[3][2], z = 1/proj[0][0], w = 1/proj[1][1]
    pub(super) proj_z: [f32; 4],
    /// Light direction in view space (xyz, w unused). For contact shadows.
    pub(super) light_dir_vs: [f32; 4],
    /// x = half-res width, y = half-res height, z = frame phase
    /// (`frame_index % 4`), w = "force-refresh" flag (non-zero on
    /// first few frames, resize, or any host-side history invalidation).
    pub(super) size: [u32; 4],
    /// x = temporal blend alpha (≈0.25 steady, 4-frame EMA).
    /// y = per-frame Halton-5 rotation of the direction basis
    /// (uncorrelated with TAA's Halton-2/3 pixel jitter).
    /// zw unused.
    pub(super) temporal: [f32; 4],
}

// ============================================================
// SSAO Bilateral Blur post-process
// ============================================================

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct SsaoBlurParams {
    /// xy = texel_size (of the half-res SSAO RT), z = depth_sigma, w = unused.
    pub(super) params: [f32; 4],
}

// ============================================================
// Depth of Field (DoF) post-process
// ============================================================

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct DofParams {
    /// x = focus_distance, y = aperture, z = max blur radius (fraction of the
    /// frame's height), w = unused
    pub(super) params: [f32; 4],
    /// x = sharp metres in front of the focus distance, y = sharp metres
    /// behind it, z = height / width, w = unused
    pub(super) range: [f32; 4],
    /// x = proj[2][2], y = proj[3][2]: the two constants depth linearises from.
    pub(super) proj: [f32; 4],
}

// ============================================================
// Motion Blur post-process
// ============================================================
//
// Reads the TAA/DoF output (color) and the per-pixel velocity buffer.
// For each pixel, samples 8 taps along the velocity direction with a
// tent (linear) weight, blending them into a directionally-blurred
// result. Default OFF — no perf cost when disabled.

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct MotionBlurParams {
    /// x = strength, y = max_blur (UV), zw = unused.
    pub(super) params: [f32; 4],
}

// ============================================================
// Screen-Space Subsurface Scattering (SSS) post-process
// ============================================================
//
// Single-pass 9-tap disc blur applied after the motion blur pass
// (pre-composite). Uses a chromatic diffusion profile where red
// scatters furthest (kernel width 1×), green 0.5×, blue 0.25×,
// simulating the spectral absorption of skin/wax/leaves.
// Depth-guided bilateral weighting prevents color bleeding across
// depth discontinuities (hard edges stay sharp). Default OFF.

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct SssParams {
    /// x = strength, y = width, z = falloff, w = unused.
    pub(super) params: [f32; 4],
}

// ============================================================
// SSGI (Screen-Space Global Illumination) post-process
// ============================================================

// Ticket 007a: per-pass uniform params for the screen-probe SSGI chain.

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct ProbePlaceParams {
    pub(super) inv_view: [[f32; 4]; 4],
    /// x = proj[0][0], y = proj[1][1], z = proj[2][0], w = proj[2][1]
    pub(super) proj_row01: [f32; 4],
    /// x = half_w, y = half_h, z = grid_w, w = grid_h
    pub(super) size: [u32; 4],
    /// x = frame_index, y = tile_size (16.0), zw unused
    pub(super) params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct ProbeTraceParams {
    pub(super) view: [[f32; 4]; 4],
    pub(super) proj: [[f32; 4]; 4],
    pub(super) inv_view: [[f32; 4]; 4],
    pub(super) proj_row01: [f32; 4],
    pub(super) size: [u32; 4],
    /// x = frame_index, y = intensity, z = max_march_t (world units),
    /// w = firefly luma cap.
    pub(super) params: [f32; 4],
    /// Ticket 007b HW path — sun direction in world space (xyz) +
    /// intensity (w). Ignored by the SW-HiZ shader, consumed by HW + SDF.
    pub(super) sun_dir: [f32; 4],
    /// Sun colour (xyz), reserved (w). Used for analytical NdotL at hit.
    pub(super) sun_color: [f32; 4],
    /// Sky dome colour (xyz), reserved (w). Flat analytic sky for
    /// up-facing hits where the ray hits a surface with an up normal.
    pub(super) sky_color: [f32; 4],
    /// Ticket 014 V3 — clipmap origin (xyz) + full extent (w). Used
    /// by the SDF sphere-trace variant to map world-space march
    /// positions into clipmap sample UVs.
    pub(super) clipmap: [f32; 4],
    /// Ticket 014 V6/V13 — WSRC cascade cubes. Each entry is
    /// (origin xyz, extent w). Cascades are ordered near→far; miss
    /// paths pick the smallest cascade whose cube contains the
    /// ray-terminal position. `extent = 0.0` marks an unbaked
    /// cascade (shader falls through to the next one). HW + Hi-Z
    /// carry these for uniform-buffer size parity; Hi-Z ignores
    /// them.
    pub(super) wsrc_cascades: [[f32; 4]; 3],
    /// Directional-shadow transforms used by cardless HW hits. The detailed
    /// Bistro has more primitives than the fixed Mesh-Card atlas can cover,
    /// so the fallback must query the same visibility as the primary pass
    /// instead of inventing unoccluded sunlight.
    pub(super) shadow_vps: [[[f32; 4]; 4]; 3],
    /// xyz = camera-space cascade split distances, w unused.
    pub(super) shadow_splits: [f32; 4],
    /// x = comparison bias, y = shadows enabled, z = coherent card lighting,
    /// w = live instance records (SDF card lookup).
    pub(super) shadow_params: [f32; 4],
    /// Traced room light (`set_traced_gi`), read by the hardware trace only: x = 1 when a ray that
    /// misses returns the environment the forward pass lights with (the one sky source, ROOMLIGHT
    /// 7.2), y = that environment's intensity (`set_env_intensity`), z = the weather's cloud cover
    /// (as `weather_sky_light` reads it), w unused. Appended: the Hi-Z and SDF variants declare the
    /// struct without it.
    pub(super) traced: [f32; 4],
}

/// PT-2 — fixed size of the kernel's texture binding array. Real texture
/// indices at or above this clamp to 0 (white); unused tail slots are
/// padded with the white texture so no PARTIALLY_BOUND feature is needed.
pub(super) const PT_MAX_TEXTURES: usize = 256;

/// Uniform for the path-tracing megakernel — WGSL mirror `PtParams` in
/// shaders/pt.rs. Field-for-field, 16-byte aligned, 672 bytes.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct PtParamsCpu {
    pub(super) inv_vp: [[f32; 4]; 4],
    /// PT-3 — previous frame's unjittered VP (transposed like inv_vp)
    /// for temporal history reprojection in realtime mode.
    pub(super) prev_vp: [[f32; 4]; 4],
    /// xyz camera world pos, w unused.
    pub(super) cam_pos: [f32; 4],
    /// xyz unit vector toward the sun, w unused.
    pub(super) sun_dir: [f32; 4],
    /// rgb premultiplied by intensity, w unused.
    pub(super) sun_color: [f32; 4],
    /// rgb ambient-derived sky tint, w unused.
    pub(super) sky_color: [f32; 4],
    /// x/y = TRACE grid dims (half in realtime mode), z=frame_index,
    /// w=accum_count.
    pub(super) size: [u32; 4],
    /// x=mode (1 progressive / 2 realtime), y=max_bounces,
    /// z=point_light_count (≤16), w=debug view (BLOOM_PT_DEBUG).
    pub(super) cfg: [f32; 4],
    /// PT-3 half-res: x/y = full G-buffer dims. z = 1 → hybrid sun
    /// (shadow cascades instead of traced sun rays). w unused.
    pub(super) ext: [u32; 4],
    /// Raster shadow cascade VPs, transposed at upload like inv_vp.
    pub(super) shadow_vps: [[[f32; 4]; 4]; 3],
    /// 16 lights × (pos_range vec4, color_int vec4).
    pub(super) lights: [[f32; 4]; 32],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct ProbeTemporalParams {
    /// x = integrated phase-ring reciprocal (1/16),
    /// y = force_refresh (1→seed every phase with current),
    /// z = grid_w (f32), w = grid_h (f32)
    pub(super) params: [f32; 4],
    /// x = half_w, y = half_h, z = tile_size, w = projection p00.
    pub(super) size: [f32; 4],
    /// x = hardware ray provenance/confidence available,
    /// y = current angular phase [0, 15],
    /// z = short output-blend current weight, w unused.
    pub(super) confidence: [f32; 4],
    /// x = persistent world-cache capacity, y = static lighting/scene
    /// signature, z = monotonic probe frame, w = cache writes allowed.
    pub(super) world_cache: [u32; 4],
}

/// Persistent SSGI world-surface cache entry. This lives in the tail of the
/// existing probe-header buffer (not a separate allocation). The two atomics
/// form an immutable hash key and a sequence lock; the remaining vec4 records
/// mirror the shader ABI.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct ProbeWorldCacheEntryCpu {
    pub(super) key: u32,
    pub(super) sequence: u32,
    pub(super) _padding: [u32; 2],
    pub(super) world_pos: [f32; 4],
    pub(super) normal: [f32; 4],
    pub(super) diffuse: [f32; 4],
}

pub(super) const PROBE_WORLD_CACHE_FACTOR: u32 = 4;

/// Returns `(header_bytes, cache_offset, cache_bytes, cache_capacity)` for the
/// single storage buffer shared by screen-probe headers and the persistent
/// world-surface cache. Storage-buffer binding offsets must be 256-byte
/// aligned on every supported WebGPU adapter.
pub(super) fn probe_storage_buffer_layout(
    probe_count: u32,
    world_cache_enabled: bool,
) -> (u64, u64, u64, u32) {
    const STORAGE_OFFSET_ALIGNMENT: u64 = 256;
    let header_bytes = u64::from(probe_count) * std::mem::size_of::<ProbeHeaderCpu>() as u64;
    let cache_offset = header_bytes.div_ceil(STORAGE_OFFSET_ALIGNMENT) * STORAGE_OFFSET_ALIGNMENT;
    let cache_capacity = if world_cache_enabled {
        probe_count.saturating_mul(PROBE_WORLD_CACHE_FACTOR).max(1)
    } else {
        1
    };
    let cache_bytes =
        u64::from(cache_capacity) * std::mem::size_of::<ProbeWorldCacheEntryCpu>() as u64;
    (header_bytes, cache_offset, cache_bytes, cache_capacity)
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct ProbeResolveParams {
    pub(super) inv_view: [[f32; 4]; 4],
    /// Previous camera view used to validate the reprojected resolve depth.
    pub(super) prev_view: [[f32; 4]; 4],
    pub(super) proj_row01: [f32; 4],
    /// x = half_w, y = half_h, z = grid_w, w = grid_h
    pub(super) size: [u32; 4],
    /// x = tile_size, y = intensity, z = minimum current resolve weight
    /// (1 = reject history), w = camera moving.
    pub(super) params: [f32; 4],
    /// x = finite placement phase [0, 15], y = sub-tile jitter active.
    pub(super) temporal: [f32; 4],
}

/// On-GPU `ProbeHeader` layout (must match PROBE_HELPERS_WGSL's struct).
/// 112 bytes per probe. Diffuse stores the temporally accumulated convolution;
/// current_diffuse lets the later probe-space reconstruction clamp history to
/// the current-frame neighborhood without a new texture allocation. Placement
/// snapshots geometry and the integrated result before temporal workgroups run.
/// The final 16-byte record stores unfiltered temporal RGB and a current-frame
/// reconstruction energy ratio used only by fallback resolve.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct ProbeHeaderCpu {
    pub(super) world_pos: [f32; 4],
    pub(super) normal: [f32; 4],
    pub(super) diffuse: [f32; 4],
    pub(super) current_diffuse: [f32; 4],
    pub(super) previous_world_pos: [f32; 4],
    pub(super) previous_normal: [f32; 4],
    pub(super) previous_diffuse: [f32; 4],
}

pub(super) const PROBE_HEADER_RW_LAYOUT_ENTRY: gpu::BindGroupLayoutEntry =
    gpu::BindGroupLayoutEntry {
        binding: 4,
        visibility: gpu::ShaderStages::COMPUTE,
        ty: gpu::BindingType::Buffer {
            ty: gpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };

/// Ticket 013 V3 — CardCaptureParams. ortho_vp + base_color + emissive.
/// 96 bytes; we allocate 128 for uniform-alignment headroom.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct CardCaptureParams {
    pub(super) ortho_vp: [[f32; 4]; 4],
    pub(super) base_color: [f32; 4], // rgb = factor, w = has_base_texture (0/1)
    pub(super) emissive: [f32; 4],   // rgb = emissive_factor, w = has_emissive_texture (0/1)
}

/// The share of the depth range that a mesh takes at most in its card views, around the middle. A side
/// that lay exactly at depth 0 was cut off by rounding, and the opposite one at exactly 1 does not pass
/// the depth test against the cleared 1: the card stayed empty (issue 662).
const CARD_DEPTH_SHARE: f32 = 0.98;

/// Ticket 013 V2 — orthographic projection for the 6 signed axes.
/// `face_axis` encoding:
///   0 → +X, 1 → -X, 2 → +Y, 3 → -Y, 4 → +Z, 5 → -Z.
/// For each face we pick the two orthogonal AABB axes and map them
/// to clip-space [-1, +1]. Render-target V grows down, so consumers
/// invert the projected clip-space Y when converting between object
/// position and card-atlas UV. The ±pair for each axis differ only in
/// the sign of the "u" clip axis so that when the HW shader picks
/// axis N at hit and projects the hit into card UV, the UV lines up
/// with the mesh geometry as seen FROM that face.
pub(super) fn build_card_ortho_v2(face_axis: u32, bmin: [f32; 3], bmax: [f32; 3]) -> [[f32; 4]; 4] {
    let wx = (bmax[0] - bmin[0]).max(1e-4);
    let wy = (bmax[1] - bmin[1]).max(1e-4);
    let wz = (bmax[2] - bmin[2]).max(1e-4);
    let cx = bmin[0] + bmax[0];
    let cy = bmin[1] + bmax[1];
    let cz = bmin[2] + bmax[2];
    // Depth for one unit of length along an axis, and what the mesh's middle takes off 0.5. A mesh
    // that is thin for its place (a flat floor high up) gets a deeper range than its size, or the
    // rounding of its position would be larger than the margin.
    let depth = |axis: usize| {
        let size = bmax[axis] - bmin[axis];
        let place = bmin[axis].abs().max(bmax[axis].abs());
        CARD_DEPTH_SHARE / size.max(place * 1e-3).max(1e-4)
    };
    let middle = |axis: usize| (bmin[axis] + bmax[axis]) * 0.5 * depth(axis);
    match face_axis {
        // +X → project onto YZ; depth from bmax.x to bmin.x.
        0 => [
            [0.0, 0.0, -depth(0), 0.0],
            [2.0 / wy, 0.0, 0.0, 0.0],
            [0.0, 2.0 / wz, 0.0, 0.0],
            [-cy / wy, -cz / wz, 0.5 + middle(0), 1.0],
        ],
        // -X → flip u; depth from bmin.x to bmax.x.
        1 => [
            [0.0, 0.0, depth(0), 0.0],
            [-2.0 / wy, 0.0, 0.0, 0.0],
            [0.0, 2.0 / wz, 0.0, 0.0],
            [cy / wy, -cz / wz, 0.5 - middle(0), 1.0],
        ],
        // +Y → project onto XZ; depth from bmax.y to bmin.y.
        2 => [
            [2.0 / wx, 0.0, 0.0, 0.0],
            [0.0, 0.0, -depth(1), 0.0],
            [0.0, 2.0 / wz, 0.0, 0.0],
            [-cx / wx, -cz / wz, 0.5 + middle(1), 1.0],
        ],
        // -Y → flip u; depth from bmin.y to bmax.y.
        3 => [
            [-2.0 / wx, 0.0, 0.0, 0.0],
            [0.0, 0.0, depth(1), 0.0],
            [0.0, 2.0 / wz, 0.0, 0.0],
            [cx / wx, -cz / wz, 0.5 - middle(1), 1.0],
        ],
        // +Z → project onto XY; depth from bmax.z to bmin.z.
        4 => [
            [2.0 / wx, 0.0, 0.0, 0.0],
            [0.0, 2.0 / wy, 0.0, 0.0],
            [0.0, 0.0, -depth(2), 0.0],
            [-cx / wx, -cy / wy, 0.5 + middle(2), 1.0],
        ],
        // -Z → flip u; depth from bmin.z to bmax.z.
        _ => [
            [-2.0 / wx, 0.0, 0.0, 0.0],
            [0.0, 2.0 / wy, 0.0, 0.0],
            [0.0, 0.0, depth(2), 0.0],
            [cx / wx, -cy / wy, 0.5 - middle(2), 1.0],
        ],
    }
}

/// Ticket 014 — per-mesh SDF bake uniform.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct SdfBakeParams {
    pub(super) aabb_min: [f32; 4],
    pub(super) aabb_max: [f32; 4],
    /// x = triangle_count, y = sdf_resolution (32), zw unused
    pub(super) counts: [u32; 4],
}

/// Fullscreen-lag fix — an in-flight amortized scene-SDF-clipmap bake.
/// A job bakes `SCENE_SDF_CLIPMAP_LAYERS_PER_FRAME` voxel Z-layers per
/// frame into the staging texture; when the last slice lands the staging
/// contents are copied over the live clipmap and the origin flips
/// atomically, so traces never observe a half-baked field. The bind
/// group keeps the job's transient buffers alive.
pub(super) struct SdfClipmapBakeJob {
    pub(super) origin: [f32; 3],
    pub(super) aabb_min: [f32; 4],
    pub(super) aabb_max: [f32; 4],
    pub(super) scene_version: u64,
    pub(super) transparent_gi: bool,
    pub(super) uniform: gpu::Buffer,
    pub(super) bind_group: gpu::BindGroup,
    pub(super) next_z: u32,
}

/// Ticket 014 V6 — uniform for `WSRC_BAKE_WGSL`. Analytic sun × shadow
/// + analytic sky computed per probe-octel. Shadow VPs + splits +
/// flags mirror CARD_LIGHT_WGSL so the shader can re-use the same
/// cascade-sampling helper.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct WsrcBakeParams {
    pub(super) sun_dir: [f32; 4],
    pub(super) sun_color: [f32; 4],
    pub(super) sky_color: [f32; 4],
    /// xyz = WSRC cube origin, w = full extent.
    pub(super) grid: [f32; 4],
    /// Cascade 0..2 VPs. Only cascade 2 is actually sampled by V6
    /// (widest cascade covers the whole 120 m cube), but we carry
    /// all three to keep the uniform layout identical to the card-
    /// lighting params.
    pub(super) shadow_vps: [[[f32; 4]; 4]; 3],
    /// xyz = view-space split distances (unused by V6 because it
    /// always samples cascade 2), w = 0.
    pub(super) shadow_splits: [f32; 4],
    /// x = receiver depth bias in shadow texels (world-sized in the
    /// shader), y = shadows_enabled (0/1), zw unused.
    pub(super) flags: [f32; 4],
    /// EN-023 — xyz = scene-average albedo (mean of card-instance flat
    /// albedos) for the SW bake's ground-bounce term; w unused. The HW
    /// bake ignores it (it traces real geometry).
    pub(super) ground_albedo: [f32; 4],
}

/// Uniform struct for the card-lighting compute pass. Matches
/// CARD_LIGHT_WGSL.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct CardLightParams {
    pub(super) sun_dir: [f32; 4],
    pub(super) sun_color: [f32; 4],
    pub(super) sky_color: [f32; 4],
    /// [atlas_size, slot_size, slots_per_row, active_slot_count]
    pub(super) atlas_info: [u32; 4],
    /// Shadow cascade VPs (3× mat4) — identity when shadows disabled.
    pub(super) shadow_vps: [[[f32; 4]; 4]; 3],
    /// xyz = view-space split distances for cascades 0/1/2, w = 0.
    pub(super) shadow_splits: [f32; 4],
    /// Camera view matrix — needed to convert card-texel world pos
    /// into view-space Z for cascade selection.
    pub(super) view_matrix: [[f32; 4]; 4],
    /// x = receiver depth bias in shadow texels (world-sized in the
    /// shader), y = shadows_enabled (0/1), zw unused.
    pub(super) flags: [f32; 4],
}

/// Ticket 013 V3 — per-slot metadata consumed by `card_light_pass`.
/// Baked at capture time; carries enough state for the lighting
/// shader to reconstruct each texel's world-space position and query
/// the shadow cascade at that point. 128 bytes per slot × 4096 slots
/// = 512 KB — fits comfortably.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct CardSlotMetaCpu {
    /// xyz = world-space card-face normal, w = signed axis (0..6 as f32).
    pub(super) normal_ws: [f32; 4],
    /// Object-space AABB min (xyz); w = what the card's emission texture is multiplied by.
    pub(super) aabb_min: [f32; 4],
    /// Object-space AABB max (xyz) + padding (w).
    pub(super) aabb_max: [f32; 4],
    /// Mesh's world transform. Multiplied into the object-space
    /// card-plane position to land in world space for shadow lookup.
    pub(super) transform: [[f32; 4]; 4],
    /// Inverse-transpose of the transform's linear block, stored as three
    /// vec4 columns so the GPU storage layout remains 16-byte aligned.
    pub(super) normal_transform: [[f32; 4]; 3],
}

pub(super) fn card_normal_transform(m: &[[f32; 4]; 4]) -> [[f32; 4]; 3] {
    // Inverse-transpose of the world transform's linear block. Store columns
    // as padded vec4s so WGSL can evaluate M * n without layout ambiguity.
    let a = m[0][0];
    let b = m[1][0];
    let c = m[2][0];
    let d = m[0][1];
    let e = m[1][1];
    let f = m[2][1];
    let g = m[0][2];
    let h = m[1][2];
    let i = m[2][2];

    let inv00 = e * i - f * h;
    let inv10 = f * g - d * i;
    let inv20 = d * h - e * g;
    let inv01 = c * h - b * i;
    let inv11 = a * i - c * g;
    let inv21 = b * g - a * h;
    let inv02 = b * f - c * e;
    let inv12 = c * d - a * f;
    let inv22 = a * e - b * d;
    let det = a * inv00 + b * inv10 + c * inv20;
    if det.abs() < 1e-10 {
        return [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
    }
    let s = 1.0 / det;
    [
        [inv00 * s, inv01 * s, inv02 * s, 0.0],
        [inv10 * s, inv11 * s, inv12 * s, 0.0],
        [inv20 * s, inv21 * s, inv22 * s, 0.0],
    ]
}

/// Ticket 007b — per-TLAS-instance GI shading input. Indexed by the
/// hit's `instance_custom_data` in the HW trace shader. Layout must
/// match the `InstanceGIData` struct in SSGI_PROBE_TRACE_HW_WGSL.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct InstanceGiDataCpu {
    /// Flat albedo (per-mesh, pre-baked from material base-color).
    /// Used as a fallback when `card_slot.w < 0` (no card captured).
    pub(super) albedo: [f32; 3],
    /// The emission's red, linear; green and blue are `card_slot.yz`. Added at a hit as it is, not
    /// multiplied by `albedo` (instance_emission.rs).
    pub(super) emissive_r: f32,
    /// Flat world-space mesh normal. Rough — averaged over vertex
    /// normals at BLAS build time. Used when the card atlas is
    /// unavailable; ticket 013's textured path still drives lighting
    /// from this flat normal but multiplies the sampled albedo in.
    pub(super) normal_ws: [f32; 3],
    /// Matches the forward material's culling contract. Zero means a ray hit
    /// on the triangle back face must be skipped; one keeps both faces.
    pub(super) double_sided: f32,
    /// Ticket 013 — card slot for textured hit shading.
    /// `card_slot.x` = the first of the mesh's six slots.
    /// `card_slot.yz` = the emission's green and blue (`emissive_r`).
    /// `card_slot.w` = 0 for no card (fall back to the flat `albedo`); for a card, what its
    /// emission texture is multiplied by, at least 1 (card_capture_pass.rs). Test it with > 0.5.
    pub(super) card_slot: [f32; 4],
    /// Object-space AABB min (xyz) + transmission absorption R (w). The HW paths
    /// transform hits into object space (hit.world_to_object) and
    /// compare against THESE — do not world-ify them.
    pub(super) card_aabb_min: [f32; 4],
    /// Object-space AABB max (xyz) + transmission absorption G (w).
    pub(super) card_aabb_max: [f32; 4],
    /// EN-023 — WORLD-space AABB min/max. The SDF trace has no
    /// world_to_object (it marches a world-space clipmap), so its
    /// broad-phase compares the world hit against these. With the old
    /// object-space-only bounds, every transformed instance fell
    /// through to the flat-gray analytic fallback — zero colored
    /// bounce on non-RT adapters (round-2 audit F4).
    /// `world_aabb_min.w` stores transmission absorption B.
    pub(super) world_aabb_min: [f32; 4],
    /// `world_aabb_max.w` stores BLEND coverage (1 for OPAQUE/MASK).
    pub(super) world_aabb_max: [f32; 4],
    /// PT-2 — geometry window into the PT megabuffers + texture id.
    /// x = first vertex (Vertex3D-stride slot) in pt_geo_vertices,
    /// y = first index in pt_geo_indices, z = index count,
    /// w = albedo texture index (renderer texture store; 0 = white).
    /// z == 0 marks "no geometry window" (kernel falls back to the
    /// flat normal + card albedo, i.e. PT-1 behaviour).
    pub(super) geo: [u32; 4],
    /// PT-2 — x = roughness, y = metalness. Transparent GI reuses the
    /// formerly-unused lanes: z = dielectric transmission weight,
    /// w = normal-incidence Fresnel pass fraction.
    pub(super) mat_params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct SsrTemporalParams {
    /// x = blend_alpha (0.1), y = 1 for perspective depth, 0 for orthographic.
    pub(super) params: [f32; 4],
    /// Current inverse view-projection and previous view-projection provide the
    /// exact previous-frame geometric depth expected at a reprojected pixel.
    pub(super) inv_vp: [[f32; 4]; 4],
    pub(super) prev_vp: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct SsrParams {
    pub(super) inv_proj: [[f32; 4]; 4],
    pub(super) proj: [[f32; 4]; 4],
    /// x=strength, y=max_dist, z=n_steps, w=frame index
    pub(super) params: [f32; 4],
    /// EN-021 — view→world rotation (transpose of the view 3×3) for the
    /// env-miss fallback's direction lookup.
    pub(super) inv_view_rot: [[f32; 4]; 4],
    /// EN-021 — x = env max LOD, y = env intensity, z = step curve
    /// (1 = even steps), w unused.
    pub(super) params2: [f32; 4],
    /// The camera's world position and w = the room boxes in use: a miss
    /// inside a room box takes no sky (`env_outdoors` in the SSR shader).
    pub(super) cam_rooms: [f32; 4],
    /// The scene's room boxes this frame (set_room_box), two words each.
    pub(super) rooms: [[f32; 4]; MAX_ROOM_LIGHTS * 2],
    pub(super) specular_ao: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct SceneComposeParams {
    pub(super) misc: [f32; 4],
    pub(super) inv_vp: [[f32; 4]; 4],
    pub(super) fog_color_density: [f32; 4],
    /// x = height reference, y = falloff, z = the edge filter (renderer/edge_filter.rs), w padding.
    pub(super) fog_params: [f32; 4],
    pub(super) sun_shaft_uv_strength: [f32; 4],
    pub(super) sun_shaft_color: [f32; 4],
    /// x = fog start distance, y = its ramp (renderer/fog_start.rs); z = the contact occlusion's
    /// strength, w = its share in the sun (renderer/contact_occlusion_pass.rs).
    pub(super) fog_start: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct TaaParams {
    /// abs(x) = blend factor (current-frame weight), sign(x) = camera motion,
    /// yz = current jitter UV,
    /// abs(w) = render scale; sign(w) = perspective (+) / orthographic (-).
    pub(super) params: [f32; 4],
    pub(super) inv_vp: [[f32; 4]; 4],
    pub(super) prev_vp: [[f32; 4]; 4],
    /// x = 1: outlines keep their history (`set_taa_outline_history`); y = the farthest depth key
    /// told apart (`sky_air::taa_far_key`); z = the farthest one stored; w = the soft read's radius
    /// in input texels (`set_taa_soft_current`), 0 = off.
    pub(super) options: [f32; 4],
    /// x = up to this view distance a surface may travel with the camera (`set_taa_near_match`),
    /// 0 = off; yzw padding.
    pub(super) travel: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct UpscaleParams {
    /// x = mode (0 = bilinear, 1 = Catmull-Rom), yzw padding.
    pub(super) params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct RcasParams {
    /// x = sharpen strength (0 off, 1 max), yzw padding.
    pub(super) params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct ExposureParams {
    pub(super) params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct BloomParams {
    /// xy = source texel size, z = filter radius (upsample),
    /// w = HDR threshold (downsample-threshold variant).
    pub(super) params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct CompositeParams {
    /// x = tonemap kind (0 ACES / 1 AgX), y = auto-exposure toggle,
    /// z = manual exposure, w = auto-exposure target key.
    pub(super) params: [f32; 4],
    /// Filmic-look knobs — see WGSL comment.
    /// x = chromatic-aberration strength, y = vignette strength,
    /// z = vignette softness, w = grain strength.
    pub(super) filmic: [f32; 4],
    /// x = grain seed (frame index, animates the noise),
    /// y = sharpen strength, z = camera motion, w = path-tracing session.
    pub(super) misc: [f32; 4],
    /// x = output saturation (1 = neutral), yzw reserved.
    pub(super) color: [f32; 4],
    /// Night vision: x = cd/m2 per unit of scene radiance (0 = off),
    /// y = the blue shift's strength.
    pub(super) night: [f32; 4],
    pub(super) white_balance: [[f32; 4]; 3],
    /// x = proj[2][2], y = proj[3][2]: linear depth for the AO upsample (0 = none);
    /// z = 1 to read the AO's weight from the scene (`AoWeight::Scene`).
    pub(super) depth: [f32; 4],
}
#[cfg(test)]
mod physical_uv_tests {
    use super::*;
    use crate::models::{MaterialTextureBinding, MaterialTextureTransform, MaterialTransmission};
    use crate::renderer::CARD_AXES_PER_MESH;

    fn binding(tex_coord: u32) -> MaterialTextureBinding {
        MaterialTextureBinding {
            source_texture_index: 0,
            source_image_index: 0,
            runtime_texture_idx: Some(1),
            transform: MaterialTextureTransform {
                tex_coord,
                ..Default::default()
            },
        }
    }

    #[test]
    fn secondary_uv_keeps_established_vertex_and_uniform_abis() {
        assert_eq!(std::mem::size_of::<Vertex3D>(), 96);
        // Static meshes upload without joints/weights (vertex_formats.rs).
        assert_eq!(std::mem::size_of::<super::super::StaticVertex3D>(), 40);
        assert_eq!(super::super::StaticVertex3D::static_desc().array_stride, 40);
        assert_eq!(std::mem::size_of::<SceneTransmissionUniforms>(), 96);
        assert_eq!(std::mem::size_of::<SsrTemporalParams>(), 144);
        let layout = secondary_uv_desc();
        assert_eq!(layout.array_stride, 8);
        assert_eq!(layout.attributes.len(), 1);
        assert_eq!(layout.attributes[0].shader_location, 7);
    }

    #[test]
    fn scene_material_uniform_selects_specular_glossiness_without_an_extra_sample() {
        assert_eq!(std::mem::size_of::<SceneMaterialUniforms>(), 224);
        let transforms = [crate::models::MaterialTextureAffineTransform::default();
            crate::models::StandardMaterialTextureSlot::COUNT];
        let factors = [0.2, 0.4, 0.8, 0.65];
        let uniform = SceneMaterialUniforms::new(
            0.0,
            1.0,
            [0.0; 3],
            true,
            Some(factors),
            0.0,
            false,
            transforms,
            [1.0, 1.0],
            1.0,
            None,
        );
        assert_eq!(uniform.metal_rough[2], 2.0);
        assert_eq!(uniform.spec_gloss, factors);
        let ordinary = SceneMaterialUniforms::new(
            0.3,
            0.7,
            [0.0; 3],
            true,
            None,
            0.0,
            false,
            transforms,
            [0.5, 0.75],
            0.4,
            None,
        );
        assert_eq!(ordinary.metal_rough[2], 1.0);
        assert_eq!(ordinary.uv_transforms[2][3], 0.5);
        assert_eq!(ordinary.uv_transforms[3][3], 0.75);
        assert_eq!(ordinary.uv_transforms[8][3], 0.4);
    }

    #[test]
    fn probe_header_matches_shader_storage_abi() {
        assert_eq!(std::mem::size_of::<ProbeHeaderCpu>(), 112);
        assert_eq!(std::mem::size_of::<ProbeWorldCacheEntryCpu>(), 64);
        assert_eq!(std::mem::size_of::<ProbeTraceParams>(), 592);
        assert_eq!(std::mem::size_of::<ProbeTemporalParams>(), 64);
        let (header_bytes, cache_offset, cache_bytes, cache_capacity) =
            probe_storage_buffer_layout(64, true);
        assert_eq!(header_bytes, 64 * 112);
        assert_eq!(cache_offset % 256, 0);
        assert_eq!(cache_bytes, 64 * 4 * 64);
        assert_eq!(cache_capacity, 64 * 4);
    }

    #[test]
    fn card_capture_projection_accounts_for_render_target_y_direction() {
        let bmin = [-3.0, 2.0, 5.0];
        let bmax = [7.0, 11.0, 19.0];
        let point = [1.0, 8.0, 13.0];
        let expected = [
            [6.0 / 9.0, 1.0 - 8.0 / 14.0],
            [1.0 - 6.0 / 9.0, 1.0 - 8.0 / 14.0],
            [4.0 / 10.0, 1.0 - 8.0 / 14.0],
            [1.0 - 4.0 / 10.0, 1.0 - 8.0 / 14.0],
            [4.0 / 10.0, 1.0 - 6.0 / 9.0],
            [1.0 - 4.0 / 10.0, 1.0 - 6.0 / 9.0],
        ];

        for axis in 0..CARD_AXES_PER_MESH {
            let m = build_card_ortho_v2(axis, bmin, bmax);
            let clip_x = m[0][0] * point[0] + m[1][0] * point[1] + m[2][0] * point[2] + m[3][0];
            let clip_y = m[0][1] * point[0] + m[1][1] * point[1] + m[2][1] * point[2] + m[3][1];
            let texture_uv = [clip_x * 0.5 + 0.5, 0.5 - clip_y * 0.5];
            assert!((texture_uv[0] - expected[axis as usize][0]).abs() < 1e-6);
            assert!((texture_uv[1] - expected[axis as usize][1]).abs() < 1e-6);
        }
    }

    /// With the rounding of a fused multiply-add, as a GPU has it.
    #[test]
    fn card_captures_keep_every_side_inside_the_depth_range() {
        let boxes = [
            ([-1.501, 0.899, 0.899], [-1.099, 1.301, 1.301]), // lost its +Y and +Z sides
            ([-0.601, 1.499, -0.601], [0.601, 1.601, 0.601]),
            ([-5.0, 0.0, -5.0], [5.0, 0.0, 5.0]), // flat
            ([900.0, 100.0, -900.0], [910.0, 100.0, -890.0]), // flat, far from the origin
            ([-3.0, 2.0, 5.0], [7.0, 11.0, 19.0]),
        ];
        for (bmin, bmax) in boxes {
            for axis in 0..CARD_AXES_PER_MESH {
                let m = build_card_ortho_v2(axis, bmin, bmax);
                for side in [bmin, bmax] {
                    let depth = side[0].mul_add(
                        m[0][2],
                        side[1].mul_add(m[1][2], side[2].mul_add(m[2][2], m[3][2])),
                    );
                    assert!(
                        (0.005..=0.995).contains(&depth),
                        "{bmin:?}, view {axis}: {depth}"
                    );
                }
                let near = |p: [f32; 3]| p[0] * m[0][2] + p[1] * m[1][2] + p[2] * m[2][2];
                let k = (axis / 2) as usize;
                if bmin[k] < bmax[k] {
                    assert_eq!(near(bmax) < near(bmin), axis % 2 == 0, "view {axis}");
                }
            }
        }
    }

    #[test]
    fn physical_uniform_carries_independent_texture_uv_selectors() {
        let mut transmission = MaterialTransmission {
            authored: true,
            factor: 1.0,
            texture: Some(binding(1)),
            thickness_texture: Some(binding(0)),
            thickness_factor: 0.25,
            baked_thickness_scale: 2.0,
            ..Default::default()
        };
        let uniforms = SceneTransmissionUniforms::new(transmission, true, true);
        assert_eq!(uniforms.transmission[2], 0.5);
        assert_eq!(uniforms.transmission_rotation[3], 1.0);
        assert_eq!(uniforms.thickness_rotation[2], 0.0);
        assert_eq!(uniforms.transmission[3], 1.0);
        assert_eq!(uniforms.transmission_rotation[2], 1.0);

        transmission.baked_thickness_scale = f32::NAN;
        let defensive = SceneTransmissionUniforms::new(transmission, true, true);
        assert_eq!(defensive.transmission[2], 0.25);
    }
}
