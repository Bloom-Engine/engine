//! `setEmissiveStrengthHonoured`: whether KHR_materials_emissive_strength multiplies a material's
//! glow (the default), or is read as 1, as the loader did before it learned the extension. For
//! games whose files carry strengths they were never seen with. It acts at load, for glTF files and
//! cooked scenes alike: a cooked scene keeps the factor and the strength apart.

#[cfg(not(test))]
static HONOURED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

// (each test runs on its own thread, so one test's setting can't reach another's loads)
#[cfg(test)]
thread_local! {
    static HONOURED: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Whether models loaded from now on multiply their glow by the file's emissive strength.
pub fn set_emissive_strength_honoured(on: bool) {
    #[cfg(not(test))]
    HONOURED.store(on, std::sync::atomic::Ordering::Relaxed);
    #[cfg(test)]
    HONOURED.with(|honoured| honoured.set(on));
}

pub fn emissive_strength_honoured() -> bool {
    #[cfg(not(test))]
    return HONOURED.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(test)]
    HONOURED.with(std::cell::Cell::get)
}

/// What a material's emissive factor is multiplied by, for a file's `strength`.
pub fn applied_emissive_strength(strength: f32) -> f32 {
    if emissive_strength_honoured() {
        strength
    } else {
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_strength_is_read_as_1_when_not_honoured() {
        assert_eq!(applied_emissive_strength(6.0), 6.0);
        set_emissive_strength_honoured(false);
        assert_eq!(applied_emissive_strength(6.0), 1.0);
        set_emissive_strength_honoured(true);
        assert_eq!(applied_emissive_strength(0.0), 0.0);
    }
}
