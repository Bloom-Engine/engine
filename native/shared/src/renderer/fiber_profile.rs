use super::*;

/// A positive strength is a longitudinal strand lobe, a negative strength
/// a broad fleece lobe. Only skinned cached-model draws use these overrides.
#[derive(Default)]
pub(super) struct FiberProfiles(HashMap<String, f32>);

impl FiberProfiles {
    pub(super) fn write(&self, queue: &wgpu::Queue, uniform: &wgpu::Buffer, name: &str, clear: bool) {
        let matched = self.0.iter().filter(|(s, _)| name.ends_with(s.as_str()))
            .max_by_key(|(s, _)| s.len()).map(|(_, v)| *v);
        if matched.is_none() && !clear { return; }
        let strength = matched.unwrap_or(0.);
        let offset = std::mem::offset_of!(SceneMaterialUniforms, uv_transforms) + 12;
        queue.write_buffer(uniform, offset as u64, bytemuck::bytes_of(&strength));
    }
}

impl Renderer {
    pub fn set_fiber_material_profile(&mut self, suffix: &str, strength: f32) -> bool {
        if suffix.is_empty() || !(-1.0..=1.0).contains(&strength) { return false; }
        if strength == 0. {
            if self.fiber_profiles.0.remove(suffix).is_none() { return true; }
        } else if self.fiber_profiles.0.insert(suffix.to_owned(), strength) == Some(strength) {
            return true;
        }
        for mesh in self.model_gpu_cache.values().flatten().flatten() {
            if let Some(name) = mesh.profile_name.as_deref().filter(|s| s.ends_with(suffix)) {
                self.fiber_profiles.write(&self.queue, &mesh._material_uniform, name, true);
            }
        }
        true
    }

    pub fn set_cutout_reconstruction(&mut self, enabled: bool) {
        self.weather_params[2] = enabled as u8 as f32;
    }
}
