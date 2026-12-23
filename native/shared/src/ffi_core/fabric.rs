//! Cooked fabrics for the tiling fabric layer (`renderer/fabric_cooked.rs`).
//!
//! Section of [`define_core_ffi!`](crate::define_core_ffi) — see
//! `ffi_core/mod.rs` for the architecture and the invoking-crate contract.
//! Internal: platform crates must invoke `define_core_ffi!()`, never the
//! section macros directly.

#[doc(hidden)]
#[macro_export]
macro_rules! __bloom_ffi_fabric {
    () => {
        /// A fabric for the tiling fabric layer, from `<prefix>.bc.fabric` or
        /// `<prefix>.astc.fabric`, whichever the device samples. 1 when registered.
        #[no_mangle]
        pub extern "C" fn bloom_register_cooked_fabric(name: *const u8, prefix: *const u8) -> f64 {
            $crate::ffi::guard("bloom_register_cooked_fabric", move || {
                let name = $crate::string_header::str_from_header(name);
                let prefix = $crate::string_header::str_from_header(prefix);
                // (each file by its whole path: a platform may resolve only files that exist)
                let files = engine().renderer.cooked_fabric_files(prefix);
                let file = files
                    .iter()
                    .find_map(|file| std::fs::read(&*bloom_resolve_asset_path(file)).ok());
                let Some(file) = file else {
                    eprintln!(
                        "[bloom] fabric {name:?} not registered: no {}",
                        files.join(" and no ")
                    );
                    return 0.0;
                };
                match engine().renderer.register_cooked_fabric(name, &file) {
                    Ok(note) => {
                        if let Some(note) = note {
                            eprintln!("[bloom] {note}");
                        }
                        1.0
                    }
                    Err(error) => {
                        eprintln!("[bloom] fabric {name:?} not registered: {error:?}");
                        0.0
                    }
                }
            })
        }
    };
}
