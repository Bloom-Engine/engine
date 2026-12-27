//! Renderer: the public lighting API (ambient, directional, point and spot lights). Split from mod.rs.

#[allow(unused_imports)]
use super::*;

/// The share of the sun kept in its shadow by default (and at most): `set_sun_shadow_floor`.
pub(super) const SUN_SHADOW_FLOOR: f32 = 0.03;

impl Renderer {
    /// Diagnostic: the lights' diffuse as before issue 671 (the factor 1 - F of each light's half
    /// vector) instead of its coupling to the specular lobe. Only for comparing the two in one run.
    pub fn set_diffuse_coupling_study(&mut self, off: bool) {
        self.diffuse_coupling_off = off;
    }

    // ============================================================
    // Lighting
    // ============================================================

    /// Six header floats (origin, spacing), then 4x3x4 probes in x-major order.
    /// Each probe contains four L0/L1 rows: red, green, blue and sky visibility.
    /// It and the outer irradiance box (`set_irradiance_box`) take each other's place;
    /// an empty string removes whichever of the two is on.
    pub fn set_irradiance_volume(&mut self, data: &str, contact: bool) -> bool {
        if data.is_empty() {
            self.lighting_uniforms.irradiance_volume_off();
            self.lighting_uniforms.irradiance_box_off(0);
            return true;
        }
        let mut words = data.split_ascii_whitespace();
        let mut header = [0f32; 6];
        let mut probes = [[[0f32; 4]; 4]; 48];
        for value in header
            .iter_mut()
            .chain(probes.iter_mut().flatten().flatten())
        {
            let Some(number) = words.next().and_then(|s| s.parse::<f32>().ok()) else {
                return false;
            };
            if !number.is_finite() {
                return false;
            }
            *value = number;
        }
        let [x, y, z, dx, dy, dz] = header;
        if dx <= 0. || dy <= 0. || dz <= 0. || words.next().is_some() {
            return false;
        }
        self.lighting_uniforms.probe_origin = [x, y, z, 2.];
        self.lighting_uniforms.probe_step = [1. / dx, 1. / dy, 1. / dz, contact as u8 as f32];
        self.lighting_uniforms.probe_sh = probes;
        self.lighting_uniforms.irradiance_box_off(0);
        true
    }

    pub fn set_irradiance_intensity(&mut self, value: f32) {
        if self.lighting_uniforms.probe_origin[3] > 0. && value.is_finite() {
            self.lighting_uniforms.probe_origin[3] = 1. + value.max(0.);
        }
    }

    /// Opt-in diffuse light bounced up off sunlit ground and across from
    /// sunlit walls, for this frame (begin_frame resets it to off): rgb in
    /// 0..1, intensity >= 0. Surfaces facing down and sideways get the most.
    pub fn set_bounce_light(&mut self, r: f64, g: f64, b: f64, intensity: f64) {
        let ok = |v: f64| {
            if v.is_finite() {
                v.max(0.0) as f32
            } else {
                0.0
            }
        };
        self.lighting_uniforms.bounce = [ok(r), ok(g), ok(b), ok(intensity)];
    }

    /// Opt-in, with a bounce grid only, for this frame: the weight of the
    /// light given back by the sunlit ground (from below) and by the sunlit
    /// walls (from the sides). The grid's cells give each its colour.
    pub fn set_bounce_terms(&mut self, ground: f64, wall: f64) {
        let ok = |v: f64| {
            if v.is_finite() {
                v.max(0.0) as f32
            } else {
                0.0
            }
        };
        let [_, _, vo, flags] = self.lighting_uniforms.bounce_terms;
        self.lighting_uniforms.bounce_terms = [ok(ground), ok(wall), vo, flags];
    }

    /// Opt-in, kept across frames: an OPAQUE material's vertex colour alpha
    /// becomes an occlusion of its indirect light (ambient, sky and probe
    /// irradiance, the bounce, the diffuse and specular IBL), as the glTF
    /// occlusion map does; direct light is untouched and the pixel's alpha is
    /// written as 1. Off (the default): vertex alpha on opaque draws is
    /// ignored for lighting as before. For rooms: light that comes in only
    /// through a door and a window, baked per vertex by the game's builder.
    pub fn set_vertex_occlusion(&mut self, on: bool) {
        self.lighting_uniforms.bounce_terms[2] = if on { 1.0 } else { 0.0 };
    }

    /// Opt-in, for this frame: room light `index` (0 .. MAX_ROOM_LIGHTS) is
    /// the inside of a room, a box (centre, yaw about y in radians, half
    /// extents in the box's own frame). Only surfaces inside the box receive
    /// its light, so nothing leaks through the walls into the street. Lights
    /// in use are 0 .. the highest index set this frame. False (nothing set)
    /// past MAX_ROOM_LIGHTS or for a value that is not finite.
    pub fn set_room_box(
        &mut self,
        index: usize,
        centre: [f64; 3],
        yaw: f64,
        half: [f64; 3],
    ) -> bool {
        use super::types::{MAX_ROOM_LIGHTS, ROOM_LIGHT_WORDS};
        if index >= MAX_ROOM_LIGHTS
            || !centre.iter().chain(half.iter()).all(|v| v.is_finite())
            || !yaw.is_finite()
        {
            return false;
        }
        let w = index * ROOM_LIGHT_WORDS;
        let l = &mut self.lighting_uniforms;
        l.room_lights[w] = [
            centre[0] as f32,
            centre[1] as f32,
            centre[2] as f32,
            yaw.cos() as f32,
        ];
        l.room_lights[w + 1] = [
            half[0].max(0.0) as f32,
            half[1].max(0.0) as f32,
            half[2].max(0.0) as f32,
            yaw.sin() as f32,
        ];
        l.room_count[0] = l.room_count[0].max((index + 1) as f32);
        true
    }

    /// Opt-in, for this frame: what room light `index` gives. The sun's patch
    /// inside the room (where the light through its door or window falls: a
    /// disc of the given radius about `patch`, facing `normal`) sends `flux`
    /// (the patch's reflected flux, rgb, in the sun's units times m2: the sun's
    /// irradiance on the opening x its area x the patch's albedo) back into
    /// the room as a Lambertian emitter, and the room gives `fill` x flux back
    /// (a negative `fill` marks a patch the sky lights, through a window: it is not tested against the sun's shadow; |fill| is used)
    /// to itself everywhere (its interreflection: the albedo over the room's
    /// surface area times one less the albedo). The shader tests the sun's
    /// shadow at the patch, so a patch the street's houses shade gives
    /// nothing. Set the box first (set_room_box).
    pub fn set_room_patch(
        &mut self,
        index: usize,
        patch: [f64; 3],
        radius: f64,
        normal: [f64; 3],
        flux: [f64; 3],
        fill: f64,
    ) -> bool {
        use super::types::{MAX_ROOM_LIGHTS, ROOM_LIGHT_WORDS};
        let all = patch
            .iter()
            .chain(normal.iter())
            .chain(flux.iter())
            .chain([radius, fill].iter())
            .all(|v| v.is_finite());
        if index >= MAX_ROOM_LIGHTS || !all {
            return false;
        }
        let nl = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        let n = if nl > 1e-6 {
            [normal[0] / nl, normal[1] / nl, normal[2] / nl]
        } else {
            [0.0, 1.0, 0.0]
        };
        let w = index * ROOM_LIGHT_WORDS;
        let l = &mut self.lighting_uniforms;
        l.room_lights[w + 2] = [
            patch[0] as f32,
            patch[1] as f32,
            patch[2] as f32,
            (radius * radius).max(1e-4) as f32,
        ];
        l.room_lights[w + 3] = [n[0] as f32, n[1] as f32, n[2] as f32, 0.0];
        l.room_lights[w + 4] = [
            flux[0].max(0.0) as f32,
            flux[1].max(0.0) as f32,
            flux[2].max(0.0) as f32,
            fill as f32,
        ];
        true
    }

    /// Opt-in, for this frame: occluder `slot` (0 .. MAX_ROOM_OCCLUDERS) of
    /// room light `index` is a capsule from `a` to `b` of `radius` (a sphere
    /// when the two ends are one point): a thing standing in the room, a jar,
    /// a grain bin, an open door's leaf. The room light is shaded by it: the
    /// patch's light where the thing stands between a surface and the patch
    /// (soft by the patch's size), and the room's fill close round it (a
    /// sphere's occlusion, so the floor under a jar darkens to its foot). A
    /// surface inside the capsule is not shaded by it (the thing itself).
    /// Occluders in use are 0 .. the highest slot set this frame. False past
    /// the limits, for a value that is not finite or a radius not above 0.
    pub fn set_room_occluder(
        &mut self,
        index: usize,
        slot: usize,
        a: [f64; 3],
        b: [f64; 3],
        radius: f64,
    ) -> bool {
        use super::types::{MAX_ROOM_LIGHTS, MAX_ROOM_OCCLUDERS};
        let finite = a.iter().chain(b.iter()).all(|v| v.is_finite()) && radius.is_finite();
        if index >= MAX_ROOM_LIGHTS || slot >= MAX_ROOM_OCCLUDERS || !finite || radius <= 0.0 {
            return false;
        }
        let w = (index * MAX_ROOM_OCCLUDERS + slot) * 2;
        let l = &mut self.lighting_uniforms;
        l.room_occ[w] = [a[0] as f32, a[1] as f32, a[2] as f32, radius as f32];
        l.room_occ[w + 1] = [b[0] as f32, b[1] as f32, b[2] as f32, 0.0];
        let c = &mut l.room_occ_count[index / 4][index % 4];
        *c = c.max((slot + 1) as f32);
        true
    }

    /// The bounce grid: "x0 z0 cell n" then n*n cells (z rows of x), each
    /// eight numbers: the ground's albedo rgb and sunlit share, the walls'
    /// albedo rgb and view share. n must be the engine's BOUNCE_SIDE. Kept
    /// until set again; an empty string removes it (the bounce is then one
    /// colour, as set_bounce_light gives it). False if malformed (nothing
    /// changes).
    pub fn set_bounce_grid(&mut self, data: &str) -> bool {
        if data.trim().is_empty() {
            self.lighting_uniforms.bounce_origin = [0.0; 4];
            return true;
        }
        let Some(grid) = parse_bounce_grid(data) else {
            return false;
        };
        self.lighting_uniforms.bounce_origin = grid.origin;
        self.lighting_uniforms.bounce_cells = grid.cells;
        true
    }

    pub fn set_ambient_light(&mut self, r: f64, g: f64, b: f64, intensity: f64) {
        self.lighting_uniforms.ambient = [
            (r / 255.0) as f32,
            (g / 255.0) as f32,
            (b / 255.0) as f32,
            intensity as f32,
        ];
    }

    pub fn set_directional_light(
        &mut self,
        dx: f64,
        dy: f64,
        dz: f64,
        r: f64,
        g: f64,
        b: f64,
        intensity: f64,
    ) {
        // Note: the shadow cache reads `lighting_uniforms.light_dir`
        // directly at gate time, so no explicit invalidate is needed
        // here. Doing it via a setter would miss light changes that
        // happen through other paths (preset reset, etc.) anyway.
        self.lighting_uniforms.light_dir = [dx as f32, dy as f32, dz as f32, intensity as f32];
        self.lighting_uniforms.light_color = [
            (r / 255.0) as f32,
            (g / 255.0) as f32,
            (b / 255.0) as f32,
            // w: the tangent of the light's angular diameter for the cascade
            // filter (`set_sun_angular_diameter`; 0 = the fixed filter).
            self.shadow_map.sun_penumbra,
        ];
    }

    /// Add an additional directional light (up to MAX_DIR_LIGHTS).
    /// Color is 0-1 range (not 0-255).
    pub fn add_directional_light(
        &mut self,
        dx: f32,
        dy: f32,
        dz: f32,
        r: f32,
        g: f32,
        b: f32,
        intensity: f32,
    ) {
        let idx = self.lighting_uniforms.dir_light_count[0] as usize;
        if idx >= MAX_DIR_LIGHTS {
            return;
        }
        self.lighting_uniforms.dir_lights[idx] = DirLight {
            direction: [dx, dy, dz, intensity],
            color: [r, g, b, 0.0],
        };
        self.lighting_uniforms.dir_light_count[0] = (idx + 1) as f32;
    }

    /// Add a point light (up to MAX_POINT_LIGHTS).
    /// Color is 0-1 range.
    pub fn add_point_light(
        &mut self,
        x: f32,
        y: f32,
        z: f32,
        range: f32,
        r: f32,
        g: f32,
        b: f32,
        intensity: f32,
    ) {
        let idx = self.lighting_uniforms.point_light_count[0] as usize;
        if idx >= MAX_POINT_LIGHTS {
            return;
        }
        self.lighting_uniforms.point_lights[idx] = PointLight {
            position: [x, y, z, range],
            color: [r, g, b, intensity],
        };
        self.lighting_uniforms.point_light_count[0] = (idx + 1) as f32;
    }

    /// Submit an unshadowed spot light: a cone from (x, y, z) along the
    /// direction (need not be unit length), reaching `range` metres. Cone
    /// angles are full vertex angles in degrees; light fades from the inner
    /// cone to the outer one. `near_fade` (metres, 0 = off) brings the light
    /// in over that distance from the lamp, as a headlamp's reflector throws
    /// its light ahead rather than onto what is right in front of it.
    /// `upper_cutoff_degrees` (< 89 to use it) cuts the light above that
    /// angle over the axis, measured in the vertical plane through the axis:
    /// a dipped headlight's flat top, which lights the road and not the back
    /// window of the car in front. Ignored past MAX_SPOT_LIGHTS or for a zero
    /// direction.
    #[allow(clippy::too_many_arguments)]
    pub fn add_spot_light(
        &mut self,
        x: f32,
        y: f32,
        z: f32,
        direction_x: f32,
        direction_y: f32,
        direction_z: f32,
        range: f32,
        inner_cone_degrees: f32,
        outer_cone_degrees: f32,
        r: f32,
        g: f32,
        b: f32,
        intensity: f32,
        near_fade: f32,
        upper_cutoff_degrees: f32,
    ) {
        let idx = self.lighting_uniforms.spot_light_count[0] as usize;
        let len =
            (direction_x * direction_x + direction_y * direction_y + direction_z * direction_z)
                .sqrt();
        // (negated, so that a direction or a range that is not a number is left out as well)
        if idx >= MAX_SPOT_LIGHTS || !(len > 1e-6) || !(range > 0.0) {
            return;
        }
        let outer = outer_cone_degrees.clamp(0.1, 179.0);
        let inner = inner_cone_degrees.clamp(0.0, outer);
        let cos_outer = (0.5 * outer).to_radians().cos();
        // the inner cone a hair inside the outer one, so smoothstep never divides by zero
        let cos_inner = (0.5 * inner).to_radians().cos().max(cos_outer + 1e-4);
        self.lighting_uniforms.spot_lights[idx] = SpotLight {
            position: [x, y, z, range],
            color: [r, g, b, intensity],
            direction: [
                direction_x / len,
                direction_y / len,
                direction_z / len,
                cos_outer,
            ],
            // upper cut-off: sin of the angle above the axis (in the axis's vertical plane) past which the light
            // is cut; w = 1 when set (< 89 degrees)
            cone: [
                cos_inner,
                near_fade.max(0.0),
                upper_cutoff_degrees.clamp(-89.0, 89.0).to_radians().sin(),
                if upper_cutoff_degrees < 89.0 {
                    1.0
                } else {
                    0.0
                },
            ],
        };
        self.lighting_uniforms.spot_light_count[0] = (idx + 1) as f32;
    }

    /// Submit a point light whose direct contribution must never silently
    /// fall back to an unshadowed light. Unsupported renderers reject the
    /// request before changing the live light list.
    #[allow(clippy::too_many_arguments)]
    pub fn add_shadowed_point_light(
        &mut self,
        x: f32,
        y: f32,
        z: f32,
        range: f32,
        r: f32,
        g: f32,
        b: f32,
        intensity: f32,
    ) -> bool {
        let index = self.lighting_uniforms.point_light_count[0] as usize;
        if index >= MAX_POINT_LIGHTS
            || !self.shadow_map.enabled
            // The path tracer consumes the point-light list directly and
            // does not sample raster VSM pages. Reject instead of silently
            // turning this into an unshadowed traced light.
            || self.pt_active()
            || [r, g, b].iter().any(|value| !value.is_finite())
            || !self.shadow_map.virtual_map.submit_local_request(
                index as u16,
                [x, y, z],
                range,
                intensity,
            )
        {
            return false;
        }
        self.lighting_uniforms.point_lights[index] = PointLight {
            position: [x, y, z, range],
            // Fail closed at submission. The shadow pass restores intensity
            // only for a camera-visible request admitted to the shared page
            // budget; paths that never prepare shadows cannot leak an
            // unshadowed local light.
            color: [r, g, b, 0.0],
        };
        self.lighting_uniforms.point_light_count[0] = (index + 1) as f32;
        true
    }

    /// Submit a perspective spot light whose direct contribution remains
    /// fail-closed until its single local VSM page is resident and clean.
    /// Cone angles are full vertex angles in degrees.
    #[allow(clippy::too_many_arguments)]
    pub fn add_shadowed_spot_light(
        &mut self,
        x: f32,
        y: f32,
        z: f32,
        direction_x: f32,
        direction_y: f32,
        direction_z: f32,
        range: f32,
        inner_cone_degrees: f32,
        outer_cone_degrees: f32,
        r: f32,
        g: f32,
        b: f32,
        intensity: f32,
    ) -> bool {
        let index = self.lighting_uniforms.point_light_count[0] as usize;
        if index >= MAX_POINT_LIGHTS
            || !self.shadow_map.enabled
            || self.pt_active()
            || [r, g, b].iter().any(|value| !value.is_finite())
            || !self.shadow_map.virtual_map.submit_local_spot_request(
                index as u16,
                [x, y, z],
                [direction_x, direction_y, direction_z],
                range,
                inner_cone_degrees,
                outer_cone_degrees,
                intensity,
            )
        {
            return false;
        }
        self.lighting_uniforms.point_lights[index] = PointLight {
            position: [x, y, z, range],
            color: [r, g, b, 0.0],
        };
        self.lighting_uniforms.point_light_count[0] = (index + 1) as f32;
        true
    }

    /// How strongly the environment lights surfaces diffusely, on its own: by default (a negative
    /// value) as `set_env_intensity`, which scales its reflections and the sky as well. A game that
    /// lights the shade from the sky itself (its own ambient, from a physical sky) can take the
    /// environment's diffuse light down here, so the sky's light is counted once, and keep its
    /// reflections.
    pub fn set_env_diffuse_intensity(&mut self, intensity: f32) {
        self.env_diffuse_intensity = if intensity.is_finite() && intensity >= 0.0 {
            intensity.min(1.0e4)
        } else {
            -1.0
        };
        self.lighting_uniforms.point_light_count[2] = self.env_diffuse_intensity;
    }

    /// The share of the sun a surface in the sun's shadow still gets, 0 to 0.03 (default 0.03).
    /// The 3 % stands in for light the scene does not otherwise bring into the shade; a game that
    /// lights its shade itself (the sky, its own bounce light, SSGI) can lower it so sun and shade
    /// differ as much as they should. Rooms and traced diffuse light already take none.
    pub fn set_sun_shadow_floor(&mut self, floor: f32) {
        // (kept with the shadow settings: the lighting block is reset every frame)
        self.shadow_map.sun_floor = if floor.is_finite() {
            floor.clamp(0.0, SUN_SHADOW_FLOOR)
        } else {
            SUN_SHADOW_FLOOR
        };
        self.lighting_uniforms.point_light_count[1] = self.shadow_map.sun_floor;
    }

    /// Clear all additional lights (called at begin_frame).
    pub fn clear_additional_lights(&mut self) {
        // dir_light_count.y carries the shadows-enabled flag for the shadow
        // samplers (core sample_shadow + material-path sample_sun_shadow).
        // Written here because this runs unconditionally every frame before
        // any lighting upload; .x stays the actual additional-light count.
        // (shadow_cascade_splits.w is NOT usable for this — it carries the
        // TSR mip-LOD bias, written by the shadow pass each frame.)
        let shadows_flag = if self.shadow_map.enabled { 1.0 } else { 0.0 };
        // dir_light_count.z carries SSR's ownership share for EN-021's
        // IBL-specular complement in fs_main_scene: strength while SSR
        // runs, 0 when disabled (full IBL specular returns).
        let ssr_share = if self.ssr_enabled {
            self.ssr_strength
        } else {
            0.0
        };
        // dir_light_count.w selects the sun shadow's 4-tap filter.
        let filter_4tap = if self.shadow_map.filter_4tap {
            1.0
        } else {
            0.0
        };
        self.lighting_uniforms.dir_light_count = [0.0, shadows_flag, ssr_share, filter_4tap];
        // y: the sun's shadow floor (set_sun_shadow_floor); z: the environment's diffuse
        // intensity, negative to follow its intensity (set_env_diffuse_intensity)
        self.lighting_uniforms.point_light_count = [
            0.0,
            self.shadow_map.sun_floor,
            self.env_diffuse_intensity,
            0.0,
        ];
        // y: the diffuse coupling switched off, for the in-run cost comparison (issue 671).
        let coupling_off = if self.diffuse_coupling_off { 1.0 } else { 0.0 };
        // w: the dissolve phase, the same frame count custom materials get (material_abi.wgsl).
        let phase = (self.taa_frame_index % 64) as f32;
        // z: the global micro-shadowing strength (micro_shadow.rs).
        let micro = self.micro_shadow.default;
        self.lighting_uniforms.spot_light_count = [0.0, coupling_off, micro, phase];
        self.shadow_map.virtual_map.clear_local_requests();
        self.shadow_map.local_lights.clear_requests();
    }
}

/// A parsed bounce grid (`set_bounce_grid`).
pub(super) struct BounceGrid {
    pub(super) origin: [f32; 4],
    /// Two words a cell (ground, walls), four 8-bit unorm numbers each (r in the low byte).
    pub(super) cells: [[u32; 4]; super::types::BOUNCE_CELLS / 2],
}

fn pack_unorm4(v: [f32; 4]) -> u32 {
    v.iter().enumerate().fold(0u32, |acc, (k, x)| {
        acc | (((x.clamp(0.0, 1.0) * 255.0).round() as u32) << (8 * k))
    })
}

/// "x0 z0 cell n" then n*n cells of eight numbers (ground rgb + sunlit share, walls rgb + view share), each clamped to 0..1.
/// None if a number is missing, not finite or left over, the cell is not positive, or n is not BOUNCE_SIDE.
pub(super) fn parse_bounce_grid(data: &str) -> Option<BounceGrid> {
    use super::types::{BOUNCE_CELLS, BOUNCE_SIDE};
    let mut words = data.split_ascii_whitespace();
    let mut next = || -> Option<f32> {
        let v = words.next()?.parse::<f32>().ok()?;
        if v.is_finite() {
            Some(v)
        } else {
            None
        }
    };
    let (x0, z0, cell, n) = (next()?, next()?, next()?, next()?);
    if cell <= 0.0 || n.fract() != 0.0 || n as usize != BOUNCE_SIDE {
        return None;
    }
    let mut cells = [[0u32; 4]; BOUNCE_CELLS / 2];
    for i in 0..BOUNCE_CELLS {
        let mut ground = [0f32; 4];
        let mut wall = [0f32; 4];
        for c in 0..4 {
            ground[c] = next()?;
        }
        for c in 0..4 {
            wall[c] = next()?;
        }
        let w = 2 * i;
        cells[w / 4][w % 4] = pack_unorm4(ground);
        cells[(w + 1) / 4][(w + 1) % 4] = pack_unorm4(wall);
    }
    if next().is_some() {
        return None;
    }
    Some(BounceGrid {
        origin: [x0, z0, 1.0 / cell, n],
        cells,
    })
}

#[cfg(test)]
mod bounce_grid_tests {
    use super::super::types::BOUNCE_CELLS;
    use super::parse_bounce_grid;

    fn grid_text(n: usize, cells: usize, extra: &str) -> String {
        let mut s = format!("-336 -128 11 {}", n);
        for i in 0..cells {
            let v = (i % 7) as f32 / 10.0;
            s.push_str(&format!(
                " {} 0.4 0.3 0.5 0.6 0.55 0.5 {}",
                v,
                if i == 3 { 2.0 } else { 0.25 }
            ));
        }
        s.push_str(extra);
        s
    }

    #[test]
    fn parses_a_full_grid_and_clamps() {
        let g = parse_bounce_grid(&grid_text(16, BOUNCE_CELLS, "")).expect("valid grid");
        assert_eq!(g.origin, [-336.0, -128.0, 1.0 / 11.0, 16.0]);
        let un = |w: u32| [0, 1, 2, 3].map(|k| ((w >> (8 * k)) & 255) as f32 / 255.0);
        let close = |a: [f32; 4], b: [f32; 4]| {
            a.iter()
                .zip(b)
                .all(|(x, y)| (x - y).abs() < 0.5 / 255.0 + 1e-6)
        };
        // cell 1: words 2 and 3 of the first row
        assert!(
            close(un(g.cells[0][2]), [0.1, 0.4, 0.3, 0.5]),
            "{:?}",
            un(g.cells[0][2])
        );
        assert!(close(un(g.cells[0][3]), [0.6, 0.55, 0.5, 0.25]));
        // cell 3: its walls' word is word 7 (the second row's last); the view share is clamped to 1
        assert_eq!(un(g.cells[1][3])[3], 1.0, "view share clamped to 1");
    }

    #[test]
    fn rejects_malformed_grids() {
        assert!(
            parse_bounce_grid(&grid_text(16, BOUNCE_CELLS - 1, "")).is_none(),
            "a cell short"
        );
        assert!(
            parse_bounce_grid(&grid_text(16, BOUNCE_CELLS, " 1")).is_none(),
            "a number over"
        );
        assert!(
            parse_bounce_grid(&grid_text(8, 64, "")).is_none(),
            "wrong side"
        );
        assert!(
            parse_bounce_grid(&grid_text(16, BOUNCE_CELLS, "").replacen(" 11 ", " 0 ", 1))
                .is_none(),
            "zero cell"
        );
        assert!(
            parse_bounce_grid(&grid_text(16, BOUNCE_CELLS, "").replacen("0.4", "NaN", 1)).is_none(),
            "not finite"
        );
    }
}
