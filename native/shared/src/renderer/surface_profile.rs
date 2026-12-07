use super::*;

/// Suffix overrides for skinned cached draws. Each channel occupies the padding
/// of one base-color UV transform row.
#[derive(Default)]
pub(super) struct Profiles(HashMap<String, f32>);

impl Profiles {
    pub(super) fn write(
        &self,
        queue: &wgpu::Queue,
        uniform: &wgpu::Buffer,
        name: &str,
        row: usize,
        clear: bool,
    ) {
        let matched = self
            .0
            .iter()
            .filter(|(s, _)| name.ends_with(s.as_str()))
            .max_by_key(|(s, _)| s.len())
            .map(|(_, v)| *v);
        if matched.is_none() && !clear {
            return;
        }
        let strength = matched.unwrap_or(0.);
        let offset = std::mem::offset_of!(SceneMaterialUniforms, uv_transforms) + 16 * row + 12;
        queue.write_buffer(uniform, offset as u64, bytemuck::bytes_of(&strength));
    }
}

impl Renderer {
    pub fn set_fiber_material_profile(&mut self, suffix: &str, strength: f32) -> bool {
        self.set_surface_profile(0, suffix, strength)
    }

    pub fn set_eye_material_profile(&mut self, suffix: &str, strength: f32) -> bool {
        self.set_surface_profile(1, suffix, strength)
    }

    fn set_surface_profile(&mut self, row: usize, suffix: &str, strength: f32) -> bool {
        let profiles = &mut self.surface_profiles[row];
        if suffix.is_empty() || !(-1.0..=1.0).contains(&strength) {
            return false;
        }
        if strength == 0. {
            if profiles.0.remove(suffix).is_none() {
                return true;
            }
        } else if profiles.0.insert(suffix.to_owned(), strength) == Some(strength) {
            return true;
        }
        for mesh in self.model_gpu_cache.values().flatten().flatten() {
            if let Some(name) = mesh.profile_name.as_deref().filter(|s| s.ends_with(suffix)) {
                profiles.write(&self.queue, &mesh._material_uniform, name, row, true);
            }
        }
        true
    }

    pub fn set_portrait_shadow_range(&mut self, meters: f32) {
        if !meters.is_finite() {
            return;
        }
        let range = meters.max(0.);
        if range != self.shadow_map.portrait_range {
            self.shadow_map.portrait_range = range;
            self.shadow_map.local_lights.portrait = range > 0.;
            self.weather_params[3] = range;
            self.shadow_map.invalidate();
        }
    }

    pub fn set_cutout_reconstruction(&mut self, enabled: bool) {
        self.weather_params[2] = enabled as u8 as f32;
    }
}
