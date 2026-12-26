//! EN-011 — Planar reflection probes.
//!
//! A planar reflection probe owns an off-screen RT (`Rgba16Float` HDR
//! colour + `Depth32Float` depth) into which the engine renders the
//! scene from a camera mirrored across a flat reflective plane. The
//! resulting texture is bound at `@group(2) @binding(12)` on materials
//! that opt in via `Renderer::set_material_reflection_probe`, so e.g.
//! a water shader can sample the *actual* trees / bridge above the
//! surface instead of just the static `env_tex` skybox.
//!
//! ## V1 design
//!
//! - **One probe per plane.** A river is one plane; lakes are one
//!   plane. Multi-probe blending lives in V2.
//! - **Rebuilt every frame** at the requested resolution. Half of the
//!   swapchain width × height is the typical caller-supplied number;
//!   nothing in this module enforces that — the FFI just defaults to
//!   it when the game passes 0.
//! - **Cull list = "everything in the opaque material bucket minus a
//!   hardcoded exclude list".** Implemented in `Renderer` (this
//!   module just owns the probe RT + plane parameters); the dispatch
//!   loop walks `material_system.commands` and skips the same
//!   material handles for every probe.
//!
//! ## Coordinate convention
//!
//! The reflection plane is defined by `plane_y` (a single y-value
//! offset from origin) and a unit `normal`. We mirror world-space
//! points across plane `n · p = d`, where `d = n · plane_origin` and
//! `plane_origin = (0, plane_y, 0)`. For the typical horizontal water
//! surface, `normal = (0, 1, 0)` and `d = plane_y`. Non-axis-aligned
//! planes work too — the math is general — but the FFI surface
//! exposes the simpler horizontal case explicitly.
//!
//! See `Renderer::dispatch_planar_reflections` for the per-frame
//! render-graph node that drives all registered probes.

use crate::gpu;
use crate::renderer::util::{mat4_invert, mat4_mul_vec4, mat4_multiply};

/// One planar reflection probe + its dedicated RT pair.
///
/// The texture views (`color_view`, `depth_view`) are stable for the
/// lifetime of the probe, so per-material bind groups built once at
/// `set_material_reflection_probe` time stay valid frame after frame
/// even as the engine repaints the texture each frame.
pub struct PlanarReflectionProbe {
    /// World-space y of the reflective plane (only used to build `d`
    /// when normal == +Y; otherwise carried for diagnostics).
    pub plane_y: f32,
    /// Unit normal of the plane in world space. The mirror matrix
    /// reflects across `n · p = d`, where `d = n · (0, plane_y, 0)`.
    pub normal: [f32; 3],
    /// Texture extent — width = height for a square probe; both
    /// dimensions get rounded to ≥ 16 px in `new` so a tiny RT can't
    /// crash the renderer.
    pub resolution: u32,

    pub color_rt: gpu::Texture,
    pub color_view: gpu::TextureView,
    pub depth_rt: gpu::Texture,
    pub depth_view: gpu::TextureView,

    /// Dummy G-buffer attachments for the user-material probe pass.
    /// Opaque-profile material pipelines target the full 4-attachment
    /// opaque layout (hdr + material + velocity + albedo), so the
    /// probe's material pass must present the same four attachments —
    /// wgpu validates pipeline targets against pass attachments
    /// exactly. Only the hdr result is kept; these three are cleared
    /// each frame and their stores discarded.
    pub aux_material_rt: gpu::Texture,
    pub aux_material_view: gpu::TextureView,
    pub aux_velocity_rt: gpu::Texture,
    pub aux_velocity_view: gpu::TextureView,
    pub aux_albedo_rt: gpu::Texture,
    pub aux_albedo_view: gpu::TextureView,
    /// The fifth dummy, where the main pass has the skin's target (skin_scattering.rs).
    pub aux_skin_light_view: Option<gpu::TextureView>,
    /// Models whose bounding sphere starts further than this from the mirrored eye are left out,
    /// metres. 0 draws them at any distance.
    pub model_distance: f32,
}

impl PlanarReflectionProbe {
    /// Allocate the colour + depth textures sized to `resolution²`.
    /// Format choices match the engine's HDR pipeline so the probe
    /// texture interoperates cleanly with the rest of `material_abi`:
    ///
    ///   - colour: `Rgba16Float` (`HDR_FORMAT`) so emissive geometry
    ///     reflected into the probe doesn't clamp to LDR
    ///   - depth: `Depth32Float` so the mirrored draws can z-test
    ///     against each other without a separate downsample
    pub fn new(device: &gpu::Device, plane_y: f32, normal: [f32; 3], resolution: u32) -> Self {
        // Clamp absurd inputs — a 0-px texture is illegal in wgpu
        // and a 16k-px probe would cost more than the rest of the
        // frame combined. 16..=4096 covers every realistic case.
        let res = resolution.clamp(16, 4096);

        let color_rt = device.create_texture(&gpu::TextureDescriptor {
            label: Some("planar_reflection_color"),
            size: gpu::Extent3d {
                width: res,
                height: res,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: super::formats::HDR_FORMAT,
            usage: gpu::TextureUsages::RENDER_ATTACHMENT | gpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let color_view = color_rt.create_view(&Default::default());

        let depth_rt = device.create_texture(&gpu::TextureDescriptor {
            label: Some("planar_reflection_depth"),
            size: gpu::Extent3d {
                width: res,
                height: res,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: super::formats::DEPTH_FORMAT,
            usage: gpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_rt.create_view(&Default::default());

        // Aux G-buffer dummies — see the struct field comment. Formats
        // must byte-match what `Renderer::compile_material` passes to
        // the pipeline descriptors or the probe pass fails validation.
        let make_aux = |label: &str, format: gpu::TextureFormat| {
            let tex = device.create_texture(&gpu::TextureDescriptor {
                label: Some(label),
                size: gpu::Extent3d {
                    width: res,
                    height: res,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: gpu::TextureDimension::D2,
                format,
                usage: gpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let view = tex.create_view(&Default::default());
            (tex, view)
        };
        let (aux_material_rt, aux_material_view) = make_aux(
            "planar_reflection_aux_material",
            super::formats::MATERIAL_FORMAT,
        );
        let (aux_velocity_rt, aux_velocity_view) = make_aux(
            "planar_reflection_aux_velocity",
            super::formats::VELOCITY_FORMAT,
        );
        let (aux_albedo_rt, aux_albedo_view) = make_aux(
            "planar_reflection_aux_albedo",
            gpu::TextureFormat::Rgba8Unorm,
        );
        let aux_skin_light_view = super::skin_scattering::decided().then(|| {
            make_aux(
                "planar_reflection_aux_skin_light",
                super::skin_scattering::SKIN_LIGHT_FORMAT,
            )
            .1
        });

        // Normalise the supplied normal — caller may pass a non-unit
        // vector; downstream math (specifically the reflection
        // matrix below) assumes |n| == 1.
        let n = normalise(normal);

        Self {
            plane_y,
            normal: n,
            resolution: res,
            color_rt,
            color_view,
            depth_rt,
            depth_view,
            aux_material_rt,
            aux_material_view,
            aux_velocity_rt,
            aux_velocity_view,
            aux_albedo_rt,
            aux_albedo_view,
            aux_skin_light_view,
            model_distance: 0.0,
        }
    }
}

/// Build the world-space reflection matrix for plane (n, plane_y).
///
/// Reflects a world-space point `p` across the plane `n · p = d`
/// where `d = n · (0, plane_y, 0) = n.y * plane_y`. The returned 4×4
/// matrix R has `R · p = p - 2 (n·p - d) n`, with R applied
/// post-multiply on column vectors (Bloom convention).
///
/// Plug this into the view chain via `mirror_view = view * R` —
/// post-multiplying R into the view matrix means: world → mirror
/// (R) → camera (view).
pub fn reflection_matrix(plane_y: f32, normal: [f32; 3]) -> [[f32; 4]; 4] {
    let n = normalise(normal);
    let d = n[1] * plane_y;
    // Standard Householder-style reflection across the plane.
    // Column-major; multiplies p as `R * p` (post-mul).
    let nx = n[0];
    let ny = n[1];
    let nz = n[2];
    [
        [1.0 - 2.0 * nx * nx, -2.0 * nx * ny, -2.0 * nx * nz, 0.0],
        [-2.0 * ny * nx, 1.0 - 2.0 * ny * ny, -2.0 * ny * nz, 0.0],
        [-2.0 * nz * nx, -2.0 * nz * ny, 1.0 - 2.0 * nz * nz, 0.0],
        [2.0 * nx * d, 2.0 * ny * d, 2.0 * nz * d, 1.0],
    ]
}

/// Compose a mirrored view matrix from the camera's current view
/// matrix and the reflection plane.
///
/// In Bloom's column-major / post-mul convention, `view` transforms
/// world points into camera space (`p_cam = view * p_world`). To
/// render the mirror image we want `p_cam = view * R * p_world` —
/// reflect first, then apply the existing view. The returned matrix
/// is `view * R`.
///
/// **Caller MUST flip front-face cull mode** when using this view —
/// reflection inverts triangle winding. The renderer handles that
/// by binding pipelines compiled with `cull_mode = None` for the
/// mirrored pass; we accept the small fragment-shader cost for V1.
pub fn mirrored_view(view: [[f32; 4]; 4], plane_y: f32, normal: [f32; 3]) -> [[f32; 4]; 4] {
    let r = reflection_matrix(plane_y, normal);
    mat4_multiply(view, r)
}

/// Reflect the camera's world position across the plane. Used for
/// `PerView.camera_pos` in the mirrored UBO so view-dependent shading
/// (Fresnel, specular, parallax) sees the mirror camera, not the
/// real one.
pub fn mirrored_camera_pos(pos: [f32; 3], plane_y: f32, normal: [f32; 3]) -> [f32; 3] {
    let n = normalise(normal);
    let d = n[1] * plane_y;
    let dist = n[0] * pos[0] + n[1] * pos[1] + n[2] * pos[2] - d;
    [
        pos[0] - 2.0 * dist * n[0],
        pos[1] - 2.0 * dist * n[1],
        pos[2] - 2.0 * dist * n[2],
    ]
}

/// Recompute `inv_proj` from a possibly-modified projection. After the
/// EN-011 V2 `oblique_proj` rewrite, the reflection pass uses a near-
/// plane-clipped projection that differs from the main camera's, so
/// the inverse needs to be recomputed for any view-space reconstruction
/// downstream (SSR, deferred unprojection).
pub fn inv_proj_for(proj: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    mat4_invert(proj)
}

/// Transform a world-space plane `(Nx, Ny, Nz, d)` (such that
/// `N · p + d = 0` for points on the plane) into eye / view space
/// using the view matrix. Plane equations transform by the inverse-
/// transpose of the matrix; for a rigid view matrix this is the same
/// as the matrix itself, but we do it the general way to stay safe
/// for skewed views.
///
/// For Bloom's column-major / post-mul convention, applying the
/// inverse-transpose of `view` to a plane `(N, d)` equates to the
/// standard direct-3D / OpenGL formulation.
pub fn world_plane_to_eye_space(view: [[f32; 4]; 4], plane_world: [f32; 4]) -> [f32; 4] {
    // `mat4_invert` returns the inverse TRANSPOSED (see `mat4_transpose`), which is
    // exactly the matrix a plane transforms by. Transposing it once more gave a
    // plane that was right only for a view without rotation or translation.
    mat4_mul_vec4(&mat4_invert(view), &plane_world)
}

/// EN-011 V2 — modify a projection matrix so its near plane is clipped
/// at the given eye-space plane. Used for planar reflection to prevent
/// geometry below the water from polluting the reflection along the
/// shoreline edge.
///
/// Reference: Eric Lengyel, "Oblique View Frustum Depth Projection
/// and Clipping" (Journal of Game Development, 2005). The technique
/// shifts the projection's near plane to coincide with the supplied
/// plane (typically the water plane), then any geometry on the wrong
/// side gets clipped at the rasterizer.
///
/// `proj` is the original column-major projection matrix.
/// `plane_eye_space` is `(Nx, Ny, Nz, d)` such that points on the
/// plane satisfy `N · p_eye + d = 0`. Use `world_plane_to_eye_space`
/// to convert from a world-space plane.
pub fn oblique_proj(proj: [[f32; 4]; 4], plane_eye_space: [f32; 4]) -> [[f32; 4]; 4] {
    let c = plane_eye_space;

    // Far-plane corner in clip space is in the direction of (sgn(c.x),
    // sgn(c.y), 1, 1) — Lengyel §2. Pulled back into eye space by
    // multiplying with `inv(proj)`.
    let sx = if c[0] >= 0.0 { 1.0 } else { -1.0 };
    let sy = if c[1] >= 0.0 { 1.0 } else { -1.0 };
    let q_clip = [sx, sy, 1.0, 1.0];
    // `mat4_invert` returns the transposed inverse. Used as it came, the far
    // plane landed inside the scene and cut banks and trees out of the
    // reflection along a slanted line.
    let inv_p = crate::renderer::util::mat4_transpose(mat4_invert(proj));
    let q = mat4_mul_vec4(&inv_p, &q_clip);

    // Scale `c` so the near plane crosses through the supplied plane. wgpu
    // uses D3D/Metal depth (`0 <= z <= w`), so the replacement z row is:
    //
    //   P_row2 = c / dot(c, q)
    //
    // The common OpenGL form, `2c / dot(c,q) - P_row3`, instead targets
    // `-w <= z <= w`. Using it here moves the wrong clip plane and can reject
    // every above-water draw from a mirrored camera.
    let denom = c[0] * q[0] + c[1] * q[1] + c[2] * q[2] + c[3] * q[3];
    if denom.abs() < 1e-10 {
        // Degenerate plane orientation w.r.t. the frustum — leave
        // projection unchanged rather than divide-by-zero. The
        // reflection still renders, just without near-plane clipping.
        return proj;
    }
    let scale = 1.0 / denom;
    let m = [c[0] * scale, c[1] * scale, c[2] * scale, c[3] * scale];

    // proj is column-major: proj[col][row]. The "third row" we want
    // to replace is at row index 2 across all four columns.
    let mut out = proj;
    out[0][2] = m[0];
    out[1][2] = m[1];
    out[2][2] = m[2];
    out[3][2] = m[3];
    out
}

/// How far (in NDC, both axes) a surface may read its probe away from its own
/// screen position. The water shader offsets its lookup by its ripple normal,
/// `screen_uv + n.xz * 0.08`: at most 0.08 in UV, 0.16 in NDC. A little more,
/// so a surface that ripples harder does not read past the drawn region.
pub const PROBE_READ_MARGIN_NDC: f32 = 0.25;

/// Clip a convex polygon against one plane (`p · x + d >= 0` is kept).
fn clip_polygon(poly: &[[f32; 3]], plane: [f32; 4]) -> Vec<[f32; 3]> {
    let side = |v: [f32; 3]| plane[0] * v[0] + plane[1] * v[1] + plane[2] * v[2] + plane[3];
    let mut out = Vec::with_capacity(poly.len() + 2);
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        let (da, db) = (side(a), side(b));
        if da >= 0.0 {
            out.push(a);
        }
        if (da >= 0.0) != (db >= 0.0) {
            let t = da / (da - db);
            out.push([
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
            ]);
        }
    }
    out
}

/// The NDC rectangle `[x0, x1, y0, y1]` a horizontal surface with world bounds
/// `wmin..wmax` covers on screen, clipped to the camera frustum, or `None` when
/// none of it is in view. The bounds' top and bottom faces are both projected,
/// so a surface displaced vertically (waves) stays inside the rectangle.
pub fn surface_screen_rect(
    vp: &[[f32; 4]; 4],
    planes: &[[f32; 4]; 6],
    wmin: [f32; 3],
    wmax: [f32; 3],
) -> Option<[f32; 4]> {
    let mut rect = [f32::MAX, f32::MIN, f32::MAX, f32::MIN];
    let mut any = false;
    for y in [wmin[1], wmax[1]] {
        let mut poly = vec![
            [wmin[0], y, wmin[2]],
            [wmax[0], y, wmin[2]],
            [wmax[0], y, wmax[2]],
            [wmin[0], y, wmax[2]],
        ];
        for p in planes.iter() {
            poly = clip_polygon(&poly, *p);
            if poly.is_empty() {
                break;
            }
        }
        for v in &poly {
            let c = mat4_mul_vec4(vp, &[v[0], v[1], v[2], 1.0]);
            if c[3] <= 1e-6 {
                // On the eye plane after clipping: cannot bound it, so
                // claim the whole screen rather than guess.
                return Some([-1.0, 1.0, -1.0, 1.0]);
            }
            let (x, y) = (c[0] / c[3], c[1] / c[3]);
            rect = [
                rect[0].min(x),
                rect[1].max(x),
                rect[2].min(y),
                rect[3].max(y),
            ];
            any = true;
        }
    }
    any.then_some(rect)
}

/// Grow a screen rectangle by `margin` on every side, clamped to the screen.
pub fn grow_screen_rect(r: [f32; 4], margin: f32) -> [f32; 4] {
    [
        (r[0] - margin).max(-1.0),
        (r[1] + margin).min(1.0),
        (r[2] - margin).max(-1.0),
        (r[3] + margin).min(1.0),
    ]
}

/// Frustum planes for the part of `vp`'s view inside the NDC rectangle
/// `[x0, x1, y0, y1]`: the same six planes `extract_frustum_planes` returns,
/// with the four side planes moved in. A full rectangle gives exactly the
/// plain frustum.
pub fn cropped_frustum_planes(vp: &[[f32; 4]; 4], r: [f32; 4]) -> [[f32; 4]; 6] {
    let row = |i: usize| [vp[0][i], vp[1][i], vp[2][i], vp[3][i]];
    let (r0, r1, r2, r3) = (row(0), row(1), row(2), row(3));
    let comb = |a: [f32; 4], sa: f32, b: [f32; 4], sb: f32| {
        [
            a[0] * sa + b[0] * sb,
            a[1] * sa + b[1] * sb,
            a[2] * sa + b[2] * sb,
            a[3] * sa + b[3] * sb,
        ]
    };
    [
        comb(r0, 1.0, r3, -r[0]), // x >= x0 * w
        comb(r3, r[1], r0, -1.0), // x <= x1 * w
        comb(r1, 1.0, r3, -r[2]), // y >= y0 * w
        comb(r3, r[3], r1, -1.0), // y <= y1 * w
        r2,
        comb(r3, 1.0, r2, -1.0),
    ]
}

/// The scissor rectangle `(x, y, w, h)` in texels of a `res`-square probe for
/// an NDC rectangle (NDC y up, texel y down). Never empty.
pub fn screen_rect_scissor(r: [f32; 4], res: u32) -> (u32, u32, u32, u32) {
    let f = res as f32;
    let x0 = (((r[0] + 1.0) * 0.5 * f).floor().max(0.0) as u32).min(res - 1);
    let x1 = (((r[1] + 1.0) * 0.5 * f).ceil() as u32).clamp(x0 + 1, res);
    let y0 = (((1.0 - r[3]) * 0.5 * f).floor().max(0.0) as u32).min(res - 1);
    let y1 = (((1.0 - r[2]) * 0.5 * f).ceil() as u32).clamp(y0 + 1, res);
    (x0, y0, x1 - x0, y1 - y0)
}

fn normalise(v: [f32; 3]) -> [f32; 3] {
    let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if len_sq < 1e-10 {
        // Default to +Y — a horizontal mirror like a calm lake.
        return [0.0, 1.0, 0.0];
    }
    let inv = 1.0 / len_sq.sqrt();
    [v[0] * inv, v[1] * inv, v[2] * inv]
}

// =====================================================================
// Tests
// =====================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer::util::mat4_mul_vec4;

    /// A point above a horizontal y=0 plane reflects to the mirror
    /// position below it — y-coordinate flips sign, x and z preserved.
    #[test]
    fn reflection_matrix_mirrors_above_to_below() {
        let r = reflection_matrix(0.0, [0.0, 1.0, 0.0]);
        let p = [3.0_f32, 5.0, -7.0, 1.0];
        let out = mat4_mul_vec4(&r, &p);
        assert!((out[0] - 3.0).abs() < 1e-5, "x preserved (got {})", out[0]);
        assert!((out[1] + 5.0).abs() < 1e-5, "y flipped (got {})", out[1]);
        assert!((out[2] + 7.0).abs() < 1e-5, "z preserved (got {})", out[2]);
        assert!((out[3] - 1.0).abs() < 1e-5, "w preserved");
    }

    /// A non-zero `plane_y` shifts the mirror — point at y=10 across
    /// plane y=2 lands at y = 2 - (10 - 2) = -6.
    #[test]
    fn reflection_matrix_offset_plane() {
        let r = reflection_matrix(2.0, [0.0, 1.0, 0.0]);
        let p = [0.0_f32, 10.0, 0.0, 1.0];
        let out = mat4_mul_vec4(&r, &p);
        assert!(
            (out[1] - (-6.0)).abs() < 1e-4,
            "y reflected across y=2 (got {})",
            out[1]
        );
    }

    /// Camera position helper agrees with applying the matrix to a
    /// (cam_pos, 1) vec4 — sanity check.
    #[test]
    fn mirrored_camera_pos_matches_matrix() {
        let plane_y = 0.5;
        let n = [0.0, 1.0, 0.0];
        let cam = [1.5_f32, 4.0, -2.0];

        let helper_out = mirrored_camera_pos(cam, plane_y, n);
        let r = reflection_matrix(plane_y, n);
        let mat_out = mat4_mul_vec4(&r, &[cam[0], cam[1], cam[2], 1.0]);

        assert!((helper_out[0] - mat_out[0]).abs() < 1e-5);
        assert!((helper_out[1] - mat_out[1]).abs() < 1e-5);
        assert!((helper_out[2] - mat_out[2]).abs() < 1e-5);
    }

    fn test_vp() -> [[f32; 4]; 4] {
        use crate::renderer::util::{mat4_look_at, mat4_perspective};
        let view = mat4_look_at([0.0, 3.0, 10.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        mat4_multiply(mat4_perspective(1.2, 16.0 / 9.0, 0.1, 500.0), view)
    }

    fn ndc(vp: &[[f32; 4]; 4], p: [f32; 3]) -> [f32; 2] {
        let c = mat4_mul_vec4(vp, &[p[0], p[1], p[2], 1.0]);
        [c[0] / c[3], c[1] / c[3]]
    }

    /// A surface wholly in view: the rectangle is the bounds of its projected
    /// corners. One wholly behind the camera: no rectangle.
    #[test]
    fn surface_rect_bounds_the_visible_surface() {
        let vp = test_vp();
        let planes = crate::scene::extract_frustum_planes(&vp);
        let (wmin, wmax) = ([-1.0, 0.0, -1.0], [1.0, 0.0, 1.0]);
        let r = surface_screen_rect(&vp, &planes, wmin, wmax).expect("in view");
        for x in [wmin[0], wmax[0]] {
            for z in [wmin[2], wmax[2]] {
                let p = ndc(&vp, [x, 0.0, z]);
                assert!(p[0] >= r[0] - 1e-4 && p[0] <= r[1] + 1e-4);
                assert!(p[1] >= r[2] - 1e-4 && p[1] <= r[3] + 1e-4);
            }
        }
        assert!(
            r[1] - r[0] < 1.0,
            "a 2 m patch 10 m away is not half the screen: {r:?}"
        );
        assert!(surface_screen_rect(&vp, &planes, [-1.0, 0.0, 20.0], [1.0, 0.0, 22.0]).is_none());
    }

    /// A surface far larger than the view (a river through the whole arena) is
    /// clipped to the frustum, not projected from corners behind the eye.
    #[test]
    fn surface_rect_clips_a_huge_surface_to_the_screen() {
        let vp = test_vp();
        let planes = crate::scene::extract_frustum_planes(&vp);
        let r = surface_screen_rect(&vp, &planes, [-500.0, 0.0, -500.0], [500.0, 0.0, 500.0])
            .expect("in view");
        for v in r {
            assert!((-1.0001..=1.0001).contains(&v), "{r:?}");
        }
        assert!(
            r[1] - r[0] > 1.9,
            "the ground plane spans the screen width: {r:?}"
        );
        assert!(r[2] < -0.99, "and reaches the bottom edge: {r:?}");
    }

    /// The full rectangle crops nothing; a crop rejects what projects outside
    /// it and keeps what projects inside.
    #[test]
    fn cropped_planes_cull_by_screen_rect() {
        let vp = test_vp();
        let full = cropped_frustum_planes(&vp, [-1.0, 1.0, -1.0, 1.0]);
        let plain = crate::scene::extract_frustum_planes(&vp);
        for (a, b) in full.iter().zip(plain.iter()) {
            for k in 0..4 {
                assert!((a[k] - b[k]).abs() < 1e-5);
            }
        }
        let left_half = cropped_frustum_planes(&vp, [-1.0, 0.0, -1.0, 1.0]);
        let left = ([-3.0, -0.2, -0.2], [-2.6, 0.2, 0.2]);
        let right = ([2.6, -0.2, -0.2], [3.0, 0.2, 0.2]);
        assert!(!crate::scene::aabb_outside_frustum(
            &left_half, left.0, left.1
        ));
        assert!(crate::scene::aabb_outside_frustum(
            &left_half, right.0, right.1
        ));
        assert!(!crate::scene::aabb_outside_frustum(
            &plain, right.0, right.1
        ));
    }

    #[test]
    fn scissor_covers_the_rect_and_is_never_empty() {
        assert_eq!(
            screen_rect_scissor([-1.0, 1.0, -1.0, 1.0], 512),
            (0, 0, 512, 512)
        );
        // Lower-left quarter: NDC y down = texel y up.
        assert_eq!(
            screen_rect_scissor([-1.0, 0.0, -1.0, 0.0], 512),
            (0, 256, 256, 256)
        );
        let (_, _, w, h) = screen_rect_scissor([0.3, 0.3, 0.3, 0.3], 512);
        assert!(w >= 1 && h >= 1);
        assert_eq!(
            grow_screen_rect([-0.9, 0.0, 0.5, 0.95], 0.25),
            [-1.0, 0.25, 0.25, 1.0]
        );
    }

    /// Reflection is its own inverse — applying it twice returns
    /// the original point.
    #[test]
    fn reflection_is_involution() {
        let r = reflection_matrix(0.5, [0.0, 1.0, 0.0]);
        let p = [3.0_f32, 5.0, -7.0, 1.0];
        let once = mat4_mul_vec4(&r, &p);
        let twice = mat4_mul_vec4(&r, &once);
        for i in 0..4 {
            assert!((twice[i] - p[i]).abs() < 1e-4, "comp {} mismatch", i);
        }
    }

    /// Headless wgpu device. Mirrors the EN-006 pattern from
    /// `transient.rs` / `impulse_field.rs`. Returns `None` when no GPU
    /// is available so the test skips gracefully on bare CI.
    fn try_create_device() -> Option<(gpu::Device, gpu::Queue)> {
        crate::test_device::found(
            "planar_reflection.rs: no device from try_create_device",
            try_create_device_or_none(),
        )
    }

    fn try_create_device_or_none() -> Option<(gpu::Device, gpu::Queue)> {
        let instance = gpu::Instance::new(gpu::InstanceDescriptor {
            backends: gpu::Backends::all(),
            ..crate::gpu_env::descriptor()
        });
        let adapter = pollster::block_on(instance.request_adapter(&gpu::RequestAdapterOptions {
            power_preference: gpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: true,
        }))
        .ok()?;
        let (device, queue) = pollster::block_on(adapter.request_device(&gpu::DeviceDescriptor {
            label: Some("planar-reflection-test-device"),
            required_features: gpu::Features::empty(),
            required_limits: gpu::Limits::downlevel_defaults(),
            ..Default::default()
        }))
        .ok()?;
        Some((device, queue))
    }

    /// EN-011 — verify `PlanarReflectionProbe::new` allocates HDR
    /// colour + Depth32 attachments at the requested resolution.
    /// Pure construction test — render-graph integration lives in
    /// `Renderer::dispatch_planar_reflections`.
    #[test]
    fn probe_creation_allocates_hdr_and_depth_attachments() {
        let Some((device, _queue)) = try_create_device() else {
            return;
        };
        let probe = PlanarReflectionProbe::new(&device, 0.5, [0.0, 1.0, 0.0], 256);
        assert_eq!(probe.resolution, 256, "resolution clamped to caller value");
        assert_eq!(probe.normal, [0.0, 1.0, 0.0], "normalised +Y stays +Y");
        let color_size = probe.color_rt.size();
        assert_eq!(color_size.width, 256);
        assert_eq!(color_size.height, 256);
        assert_eq!(probe.color_rt.format(), super::super::formats::HDR_FORMAT);
        assert_eq!(probe.depth_rt.format(), super::super::formats::DEPTH_FORMAT);
    }

    /// Tiny resolutions are clamped up to 16 px to keep wgpu happy.
    #[test]
    fn probe_resolution_clamps_minimum() {
        let Some((device, _queue)) = try_create_device() else {
            return;
        };
        let probe = PlanarReflectionProbe::new(&device, 0.0, [0.0, 1.0, 0.0], 4);
        assert_eq!(probe.resolution, 16, "clamps to 16 px floor");
    }

    /// EN-011 V2 — oblique projection clips a point on the wrong side
    /// of the supplied plane. A point ON the plane must map to z=0,
    /// point ABOVE it must project inside the wgpu [0, w] depth range,
    /// and point BELOW it must project outside that range.
    ///
    /// Setup: identity view (eye-space == world-space), a horizontal
    /// plane y = 0 (so eye-space plane = (0, 1, 0, 0)), and a perspective
    /// projection. We then check a point ABOVE (y = +5) renders, and a
    /// point BELOW (y = -5) gets clipped.
    #[test]
    fn oblique_proj_clips_below_plane() {
        use crate::renderer::util::mat4_perspective;
        // Standard perspective matching mat4_perspective conventions.
        let proj = mat4_perspective(70.0_f32.to_radians(), 16.0 / 9.0, 0.1, 100.0);
        // Horizontal plane y = 0 in eye-space, normal +Y, points above
        // satisfy y > 0 → N·p + d > 0 (kept). The plane equation
        // (Nx, Ny, Nz, d) for "y >= 0 is above" is (0, 1, 0, 0).
        let plane_eye = [0.0_f32, 1.0, 0.0, 0.0];
        let oblique = oblique_proj(proj, plane_eye);

        // This assertion distinguishes wgpu's [0,1] replacement from the
        // familiar OpenGL formula, which incorrectly maps the plane to z=-w.
        let p_on_plane = [3.0_f32, 0.0, -10.0, 1.0];
        let clip_on_plane = mat4_mul_vec4(&oblique, &p_on_plane);
        assert!(
            clip_on_plane[2].abs() < 1e-5,
            "oblique plane is the wgpu z=0 near plane (got z={})",
            clip_on_plane[2]
        );

        // A point in eye space ABOVE the plane, in front of camera:
        // y = +5 (above), z = -10 (in front, right-handed view).
        let p_above = [3.0_f32, 5.0, -10.0, 1.0];
        let clip_above = mat4_mul_vec4(&oblique, &p_above);
        // wgpu / D3D / Metal clip space: visible when 0 <= z <= w.
        // For a point above the plane, z/w should be inside [0, 1].
        assert!(
            clip_above[3] > 0.0,
            "point above plane has positive w (got {})",
            clip_above[3]
        );
        let ndc_z_above = clip_above[2] / clip_above[3];
        assert!(
            ndc_z_above >= 0.0 && ndc_z_above <= 1.0,
            "above-plane point ndc.z within [0,1] (got {})",
            ndc_z_above
        );

        // A point BELOW the plane: y = -5 (below), z = -10 (in front).
        // Oblique projection moves the near plane to coincide with
        // y = 0, so this point is on the wrong side and should clip.
        // wgpu's clip space requires 0 <= z <= w to be visible — any
        // ndc.z outside [0, 1] (or w <= 0) means the rasterizer drops
        // the fragment.
        let p_below = [3.0_f32, -5.0, -10.0, 1.0];
        let clip_below = mat4_mul_vec4(&oblique, &p_below);
        let visible = clip_below[3] > 0.0 && clip_below[2] >= 0.0 && clip_below[2] <= clip_below[3];
        assert!(
            !visible,
            "below-plane point should be clipped; got clip = ({}, {}, {}, {})",
            clip_below[0], clip_below[1], clip_below[2], clip_below[3]
        );
    }

    /// A camera that stands, turns and looks down: everything above the water
    /// that its mirror image has on screen must survive the clip, and nothing
    /// below the water may.
    #[test]
    fn mirrored_camera_keeps_what_stands_above_the_water() {
        use crate::renderer::util::{mat4_look_at, mat4_multiply, mat4_perspective};
        let proj = mat4_perspective(60.0_f32.to_radians(), 16.0 / 9.0, 0.1, 500.0);
        let plane_y = 1.25_f32;
        for (eye, target) in [
            ([4.0_f32, 4.0, 12.0], [0.0_f32, 2.0, 0.0]),
            ([-20.0, 3.0, 5.0], [-5.0, 0.5, -9.0]),
            ([7.0, 9.0, -15.0], [9.0, 1.0, 3.0]),
        ] {
            let view = mat4_look_at(eye, target, [0.0, 1.0, 0.0]);
            let mirror = mirrored_view(view, plane_y, [0.0, 1.0, 0.0]);
            let plane = world_plane_to_eye_space(mirror, [0.0, 1.0, 0.0, -plane_y]);
            let vp = mat4_multiply(oblique_proj(proj, plane), mirror);
            let mut kept = 0;
            for ix in -30..=30 {
                for iz in -30..=30 {
                    for h in [-6.0_f32, -0.5, 0.2, 2.0, 9.0] {
                        let p = [ix as f32 * 2.0, plane_y + h, iz as f32 * 2.0, 1.0];
                        let c = mat4_mul_vec4(&vp, &p);
                        if c[3] < 0.1 || c[0].abs() > c[3] || c[1].abs() > c[3] {
                            continue;
                        }
                        let inside = c[2] >= 0.0 && c[2] <= c[3];
                        assert_eq!(inside, h > 0.0, "{p:?} seen from {eye:?}: clip {c:?}");
                        kept += inside as u32;
                    }
                }
            }
            assert!(kept > 50, "the test must see something ({kept})");
        }
    }

    /// `world_plane_to_eye_space` round-trip: a horizontal world plane
    /// y = 0 (normal +Y) under an identity view stays as (0, 1, 0, 0)
    /// in eye space — sanity check the inverse-transpose plumbing.
    #[test]
    fn world_plane_to_eye_space_identity_view() {
        use crate::renderer::util::IDENTITY_MAT4;
        let plane_world = [0.0_f32, 1.0, 0.0, 0.0]; // y = 0 plane
        let plane_eye = world_plane_to_eye_space(IDENTITY_MAT4, plane_world);
        for i in 0..4 {
            assert!(
                (plane_eye[i] - plane_world[i]).abs() < 1e-5,
                "identity view leaves plane unchanged (comp {}: {} vs {})",
                i,
                plane_eye[i],
                plane_world[i]
            );
        }
    }
}
