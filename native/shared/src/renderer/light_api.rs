//! Renderer: the public lighting API (ambient, directional, point and spot lights). Split from mod.rs.

#[allow(unused_imports)]
use super::*;

impl Renderer {
    // ============================================================
    // Lighting
    // ============================================================

    /// Six header floats (origin, spacing), then 4x3x4 probes in x-major order.
    /// Each probe contains four L0/L1 rows: red, green, blue and sky visibility.
    pub fn set_irradiance_volume(&mut self, data: &str, contact: bool) -> bool {
        if data.is_empty() {
            self.lighting_uniforms.probe_origin[3] = 0.;
            self.lighting_uniforms.probe_step[3] = 0.;
            return true;
        }
        let mut words = data.split_ascii_whitespace();
        let mut header = [0f32; 6];
        let mut probes = [[[0f32; 4]; 4]; 48];
        for value in header.iter_mut().chain(probes.iter_mut().flatten().flatten()) {
            let Some(number) = words.next().and_then(|s| s.parse::<f32>().ok()) else { return false };
            if !number.is_finite() { return false; }
            *value = number;
        }
        let [x, y, z, dx, dy, dz] = header;
        if dx <= 0. || dy <= 0. || dz <= 0. || words.next().is_some() { return false; }
        self.lighting_uniforms.probe_origin = [x, y, z, 2.];
        self.lighting_uniforms.probe_step = [1./dx, 1./dy, 1./dz, contact as u8 as f32];
        self.lighting_uniforms.probe_sh = probes;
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
        let ok = |v: f64| if v.is_finite() { v.max(0.0) as f32 } else { 0.0 };
        self.lighting_uniforms.bounce = [ok(r), ok(g), ok(b), ok(intensity)];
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
        let len = (direction_x * direction_x + direction_y * direction_y + direction_z * direction_z).sqrt();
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
            direction: [direction_x / len, direction_y / len, direction_z / len, cos_outer],
            // upper cut-off: sin of the angle above the axis (in the axis's vertical plane) past which the light
            // is cut; w = 1 when set (< 89 degrees)
            cone: [
                cos_inner,
                near_fade.max(0.0),
                upper_cutoff_degrees.clamp(-89.0, 89.0).to_radians().sin(),
                if upper_cutoff_degrees < 89.0 { 1.0 } else { 0.0 },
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
        self.lighting_uniforms.point_light_count = [0.0; 4];
        self.lighting_uniforms.spot_light_count = [0.0; 4];
        self.shadow_map.virtual_map.clear_local_requests();
        self.shadow_map.local_lights.clear_requests();
    }
}
