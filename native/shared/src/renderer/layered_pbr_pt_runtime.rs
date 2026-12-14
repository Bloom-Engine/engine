//! Runtime qualification and record updates for layered path tracing.

use super::*;

impl Renderer {
    pub(in crate::renderer) fn pt_layered_transport_active(&self) -> bool {
        self.pt_layered_fit().layered
            && self
                .pt_layered
                .records
                .iter()
                .copied()
                .any(PtLayeredMaterialCpu::has_qualified_transport)
            || (self.pt_texture_arrays_enabled
                && (self.pt_layered_texture_active()
                    || self.pt_layered_clearcoat_texture_active()
                    || self.pt_layered_clearcoat_normal_active()
                    || self.pt_layered_sheen_texture_active()
                    || self.pt_layered_iridescence_texture_active()
                    || self.pt_layered_anisotropy_texture_active()))
    }

    pub(in crate::renderer) fn pt_layered_sheen_active(&self) -> bool {
        self.pt_layered_fit().layered
            && self
                .pt_layered
                .records
                .iter()
                .copied()
                .any(PtLayeredMaterialCpu::has_sheen)
            || (self.pt_texture_arrays_enabled && self.pt_layered_sheen_texture_active())
    }

    pub(in crate::renderer) fn pt_layered_anisotropy_active(&self) -> bool {
        self.pt_layered_fit().layered
            && self
                .pt_layered
                .records
                .iter()
                .copied()
                .any(PtLayeredMaterialCpu::has_anisotropy)
            || (self.pt_texture_arrays_enabled && self.pt_layered_anisotropy_texture_active())
    }

    pub(in crate::renderer) fn pt_layered_iridescence_active(&self) -> bool {
        self.pt_layered_fit().layered
            && self
                .pt_layered
                .records
                .iter()
                .copied()
                .any(PtLayeredMaterialCpu::has_iridescence)
            || (self.pt_texture_arrays_enabled && self.pt_layered_iridescence_texture_active())
    }

    fn pt_layered_texture_wanted(&self) -> bool {
        self.pt_layered
            .texture_records
            .iter()
            .copied()
            .any(PtLayeredTextureCpu::has_specular_ior)
    }

    fn pt_layered_clearcoat_texture_wanted(&self) -> bool {
        self.pt_layered
            .clearcoat_texture_records
            .iter()
            .copied()
            .any(PtClearcoatTextureCpu::active)
    }

    fn pt_layered_clearcoat_normal_wanted(&self) -> bool {
        self.pt_layered
            .clearcoat_normal_records
            .iter()
            .copied()
            .any(PtClearcoatNormalCpu::active)
    }

    fn pt_layered_sheen_texture_wanted(&self) -> bool {
        self.pt_layered
            .sheen_texture_records
            .iter()
            .copied()
            .any(PtSheenTextureCpu::active)
    }

    fn pt_layered_iridescence_texture_wanted(&self) -> bool {
        self.pt_layered
            .iridescence_texture_records
            .iter()
            .copied()
            .any(PtIridescenceTextureCpu::active)
    }

    fn pt_layered_anisotropy_texture_wanted(&self) -> bool {
        self.pt_layered
            .anisotropy_texture_records
            .iter()
            .copied()
            .any(PtAnisotropyTextureCpu::active)
    }

    pub(in crate::renderer) fn pt_layered_uv1_active(&self) -> bool {
        self.pt_layered
            .texture_records
            .iter()
            .copied()
            .any(PtLayeredTextureCpu::has_uv1)
            || self
                .pt_layered
                .clearcoat_texture_records
                .iter()
                .copied()
                .any(PtClearcoatTextureCpu::has_uv1)
            || self
                .pt_layered
                .clearcoat_normal_records
                .iter()
                .copied()
                .any(PtClearcoatNormalCpu::has_uv1)
            || self
                .pt_layered
                .sheen_texture_records
                .iter()
                .copied()
                .any(PtSheenTextureCpu::has_uv1)
            || self
                .pt_layered
                .iridescence_texture_records
                .iter()
                .copied()
                .any(PtIridescenceTextureCpu::has_uv1)
            || self
                .pt_layered
                .anisotropy_texture_records
                .iter()
                .copied()
                .any(PtAnisotropyTextureCpu::has_uv1)
    }

    pub(in crate::renderer) fn set_pt_layered_records(
        &mut self,
        records: Option<Vec<PtLayeredMaterialCpu>>,
        texture_records: Option<Vec<PtLayeredTextureCpu>>,
        clearcoat_texture_records: Option<Vec<PtClearcoatTextureCpu>>,
        clearcoat_normal_records: Option<Vec<PtClearcoatNormalCpu>>,
        sheen_texture_records: Option<Vec<PtSheenTextureCpu>>,
        iridescence_texture_records: Option<Vec<PtIridescenceTextureCpu>>,
        anisotropy_texture_records: Option<Vec<PtAnisotropyTextureCpu>>,
        instance_count: usize,
    ) {
        let records = records.unwrap_or_default();
        let texture_records = texture_records.unwrap_or_default();
        let clearcoat_texture_records = clearcoat_texture_records.unwrap_or_default();
        let clearcoat_normal_records = clearcoat_normal_records.unwrap_or_default();
        let sheen_texture_records = sheen_texture_records.unwrap_or_default();
        let iridescence_texture_records = iridescence_texture_records.unwrap_or_default();
        let anisotropy_texture_records = anisotropy_texture_records.unwrap_or_default();
        debug_assert!(records.is_empty() || records.len() == instance_count);
        debug_assert!(texture_records.is_empty() || texture_records.len() == instance_count);
        debug_assert!(
            clearcoat_texture_records.is_empty()
                || clearcoat_texture_records.len() == instance_count
        );
        debug_assert!(
            clearcoat_normal_records.is_empty() || clearcoat_normal_records.len() == instance_count
        );
        debug_assert!(
            sheen_texture_records.is_empty() || sheen_texture_records.len() == instance_count
        );
        debug_assert!(
            iridescence_texture_records.is_empty()
                || iridescence_texture_records.len() == instance_count
        );
        debug_assert!(
            anisotropy_texture_records.is_empty()
                || anisotropy_texture_records.len() == instance_count
        );
        if self.pt_layered.records != records {
            self.pt_layered.records = records;
            self.pt_layered.dirty = !self.pt_layered.records.is_empty();
            self.pt_accum_count = 0;
            self.pt_wrote_frame = false;
        }
        if self.pt_layered.clearcoat_texture_records != clearcoat_texture_records {
            self.pt_layered.clearcoat_texture_records = clearcoat_texture_records;
            self.pt_layered.clearcoat_texture_dirty =
                !self.pt_layered.clearcoat_texture_records.is_empty();
            self.pt_accum_count = 0;
            self.pt_wrote_frame = false;
        }
        if self.pt_layered.clearcoat_normal_records != clearcoat_normal_records {
            self.pt_layered.clearcoat_normal_records = clearcoat_normal_records;
            self.pt_layered.clearcoat_normal_dirty =
                !self.pt_layered.clearcoat_normal_records.is_empty();
            self.pt_accum_count = 0;
            self.pt_wrote_frame = false;
        }
        if self.pt_layered.sheen_texture_records != sheen_texture_records {
            self.pt_layered.sheen_texture_records = sheen_texture_records;
            self.pt_layered.sheen_texture_dirty = !self.pt_layered.sheen_texture_records.is_empty();
            self.pt_accum_count = 0;
            self.pt_wrote_frame = false;
        }
        if self.pt_layered.iridescence_texture_records != iridescence_texture_records {
            self.pt_layered.iridescence_texture_records = iridescence_texture_records;
            self.pt_layered.iridescence_texture_dirty =
                !self.pt_layered.iridescence_texture_records.is_empty();
            self.pt_accum_count = 0;
            self.pt_wrote_frame = false;
        }
        if self.pt_layered.anisotropy_texture_records != anisotropy_texture_records {
            self.pt_layered.anisotropy_texture_records = anisotropy_texture_records;
            self.pt_layered.anisotropy_texture_dirty =
                !self.pt_layered.anisotropy_texture_records.is_empty();
            self.pt_accum_count = 0;
            self.pt_wrote_frame = false;
        }
        if self.pt_layered.texture_records != texture_records {
            self.pt_layered.texture_records = texture_records;
            self.pt_layered.texture_dirty = !self.pt_layered.texture_records.is_empty();
            self.pt_accum_count = 0;
            self.pt_wrote_frame = false;
        }
    }

    pub(in crate::renderer) fn pt_layered_texture_active(&self) -> bool {
        self.pt_layered_texture_wanted() && self.pt_layered_fit().keeps(pt_layered_fit::SPECULAR)
    }

    pub(in crate::renderer) fn pt_layered_clearcoat_texture_active(&self) -> bool {
        self.pt_layered_clearcoat_texture_wanted()
            && self.pt_layered_fit().keeps(pt_layered_fit::CLEARCOAT)
    }

    pub(in crate::renderer) fn pt_layered_clearcoat_normal_active(&self) -> bool {
        self.pt_layered_clearcoat_normal_wanted()
            && self
                .pt_layered_fit()
                .keeps(pt_layered_fit::CLEARCOAT_NORMAL)
    }

    pub(in crate::renderer) fn pt_layered_sheen_texture_active(&self) -> bool {
        self.pt_layered_sheen_texture_wanted() && self.pt_layered_fit().keeps(pt_layered_fit::SHEEN)
    }

    pub(in crate::renderer) fn pt_layered_iridescence_texture_active(&self) -> bool {
        self.pt_layered_iridescence_texture_wanted()
            && self.pt_layered_fit().keeps(pt_layered_fit::IRIDESCENCE)
    }

    pub(in crate::renderer) fn pt_layered_anisotropy_texture_active(&self) -> bool {
        self.pt_layered_anisotropy_texture_wanted()
            && self.pt_layered_fit().keeps(pt_layered_fit::ANISOTROPY)
    }

    /// The texture features the scene's layered materials use, before the device's limits.
    fn pt_layered_textures_wanted(&self) -> u8 {
        if !self.pt_texture_arrays_enabled {
            return 0;
        }
        (self.pt_layered_texture_wanted() as u8 * pt_layered_fit::SPECULAR)
            | (self.pt_layered_clearcoat_texture_wanted() as u8 * pt_layered_fit::CLEARCOAT)
            | (self.pt_layered_clearcoat_normal_wanted() as u8 * pt_layered_fit::CLEARCOAT_NORMAL)
            | (self.pt_layered_sheen_texture_wanted() as u8 * pt_layered_fit::SHEEN)
            | (self.pt_layered_iridescence_texture_wanted() as u8 * pt_layered_fit::IRIDESCENCE)
            | (self.pt_layered_anisotropy_texture_wanted() as u8 * pt_layered_fit::ANISOTROPY)
    }

    /// What of the layered path tracer fits the device's storage buffers (layered_pbr_pt_fit.rs).
    pub(in crate::renderer) fn pt_layered_fit(&self) -> pt_layered_fit::Fit {
        pt_layered_fit::fit(
            self.device.limits().max_storage_buffers_per_shader_stage,
            self.pt_layered_textures_wanted(),
        )
    }

    /// Says once what the device's limits turned off, if anything the scene wants.
    pub(in crate::renderer) fn tell_pt_layered_fit(&self) {
        static TOLD: std::sync::Once = std::sync::Once::new();
        if TOLD.is_completed() || self.pt_layered.records.is_empty() {
            return;
        }
        let wanted = self.pt_layered_textures_wanted();
        let layered = wanted != 0
            || self
                .pt_layered
                .records
                .iter()
                .copied()
                .any(PtLayeredMaterialCpu::has_qualified_transport);
        if let Some(line) = self.pt_layered_fit().told(wanted, layered) {
            TOLD.call_once(|| log::warn!("{line}"));
        }
    }
}
