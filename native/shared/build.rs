//! Build script for bloom-shared.
//!
//! Only does work when the `jolt` feature is enabled. In that case it builds
//! the `bloom_jolt` C++ shim (and JoltPhysics, via its own CMakeLists) via the
//! `cmake` crate and emits link directives so rustc picks up both archives.

// The split-sum BRDF table is a constant: generate it here, once per build,
// instead of in every app's startup (see src/renderer/brdf_lut.rs).
#[path = "src/renderer/brdf_lut.rs"]
mod brdf_lut;

fn write_brdf_lut() {
    println!("cargo:rerun-if-changed=src/renderer/brdf_lut.rs");
    let texels = brdf_lut::build_brdf_lut(brdf_lut::BRDF_LUT_SIZE);
    let bytes: Vec<u8> = texels.iter().flat_map(|t| t.to_le_bytes()).collect();
    let out = std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("brdf_lut.bin");
    std::fs::write(&out, bytes).expect("write brdf_lut.bin");
}

fn main() {
    // Always re-run when these change.
    println!("cargo:rerun-if-changed=build.rs");
    write_brdf_lut();
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_JOLT");

    // The backend of the build, as bgpu's build script chose it (native/bgpu/build.rs; `links = "bgpu"`
    // hands its answer on as DEP_BGPU_*): the same cfgs here, for the renderer's own `cfg(bloom_*)`.
    for cfg in [
        "bloom_native",
        "bloom_metal",
        "bloom_vulkan",
        "bloom_d3d12",
        "bloom_webgpu",
        "bloom_external",
    ] {
        println!("cargo:rustc-check-cfg=cfg({cfg})");
    }
    let dep = |key: &str| std::env::var(format!("DEP_BGPU_{key}")).ok();
    if dep("EXTERNAL").is_some() {
        println!("cargo:rustc-cfg=bloom_native");
        println!("cargo:rustc-cfg=bloom_external");
        if let Some(base) = dep("EXTERNAL_BASE") {
            println!("cargo:rustc-cfg={base}");
        }
    } else if let Some(backend) = dep("BACKEND") {
        println!("cargo:rustc-cfg=bloom_native");
        println!("cargo:rustc-cfg={backend}");
    } else {
        // bgpu refuses a build without a backend (../bgpu/src/gpu/mod.rs), so this is a bgpu whose build
        // script said nothing: stop rather than let `cfg(bloom_*)` here take the wrong arms.
        eprintln!("bloom-shared: bgpu's build script named no backend (DEP_BGPU_BACKEND)");
        std::process::exit(1);
    }

    // SH-055 — `fold_scene_inputs` cfg. GPUs that cap `maxBindGroups` at 4 —
    // WebGPU/wasm (EN-063) and Android (Adreno et al.) — can't host the group-4
    // SceneInputs bind group, so the renderer folds those seven bindings into
    // group 0. Both platforms share the identical fold; emit one cfg so every
    // fold site reads as a single intent instead of scattering `any(wasm32,
    // android)`. (Must run before the jolt-feature early return below.)
    println!("cargo:rustc-check-cfg=cfg(fold_scene_inputs)");
    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_arch == "wasm32" || target_os == "android" {
        println!("cargo:rustc-cfg=fold_scene_inputs");
    }

    // SH-055 — `lean_mrt` cfg (Android only). Adreno GPUs are tile-based with a
    // small on-chip cache (GMEM); main_hdr_pass's 4 simultaneous color targets
    // (hdr+material+velocity+albedo, ~20 bytes/pixel) measured as a
    // content-independent GPU cost on a Pixel 4a (Adreno 618) — a classic GMEM-
    // overflow signature. `material` only feeds SSR (off on Android) and
    // hardware-ray-traced path tracing (unavailable on Adreno 618); `albedo`
    // only feeds SSGI-modulation and SSAO-alpha-weighting (both off on
    // Android) in the scene-compose shader. Both are genuinely unread when
    // Android's render profile runs, so main_hdr_pass drops them to `None`
    // targets (see `RenderPassContext::check_compatible` in wgpu-core — a
    // pipeline target and its render-pass attachment must both be `None` at
    // the same index; the material's WGSL keeps writing `out.material`/
    // `out.albedo` unchanged, those writes are just discarded with no backing
    // attachment). `velocity` stays — Android keeps TAA on, which reprojects
    // via motion vectors. wasm is NOT included: no Adreno-specific GMEM data
    // for WebGPU/browser GPUs, so this stays narrower than `fold_scene_inputs`.
    //
    // SH-069 (2026-11-15): OFF by default now; `BLOOM_LEAN_MRT=1` at build time turns it back on.
    // A pass after the main pass still reads the material/albedo targets this drops, and every
    // cached model (the player above all) came out half see-through under TAA on a Pixel 4a. It
    // bought ~4 % of a frame there (9.9 vs 9.5 fps in a fight), and its own measurement in July
    // found no gain at all; a see-through player is not worth it.
    println!("cargo:rustc-check-cfg=cfg(lean_mrt)");
    println!("cargo:rerun-if-env-changed=BLOOM_LEAN_MRT");
    if target_os == "android" && std::env::var_os("BLOOM_LEAN_MRT").is_some() {
        println!("cargo:rustc-cfg=lean_mrt");
    }

    // SH-055 — `mobile_lights` cfg (Android only). The froxel *clustered*
    // point-light path reads the per-froxel light list from storage buffers
    // once per fragment. On Adreno 618 those SSBO reads are cache-hostile and,
    // multiplied by foliage overdraw, measured as ~230ms/frame — the single
    // largest cost in the whole frame (SurfaceFlinger-measured 3.1→10.1 fps
    // just from switching it off). The plain UBO-array loop it replaces is the
    // exact semantic reference the clustered path is built to match (enforced
    // by the many_point_lights golden), so for scenes within the UBO's
    // point-light capacity there is no visible difference. Android therefore
    // defaults to the plain loop; `BLOOM_SKIP=clustered_on` forces the froxel
    // path back on for A/B measurement.
    println!("cargo:rustc-check-cfg=cfg(mobile_lights)");
    if target_os == "android" {
        println!("cargo:rustc-cfg=mobile_lights");
    }

    jolt();
}

/// The Jolt shim, with the `jolt` feature.
fn jolt() {
    if std::env::var_os("CARGO_FEATURE_JOLT").is_none() {
        return;
    }

    // The Jolt C++ shim cannot target WebAssembly via the normal cmake path —
    // Emscripten + Jolt is a separate build pipeline (see JoltPhysics.js).
    // On wasm32 the web crate routes bloom_physics_* FFI to JoltPhysics.js
    // directly via wasm_bindgen; no static library is needed here.
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("wasm32") {
        return;
    }

    build_jolt();
}

#[cfg(not(feature = "jolt"))]
fn build_jolt() {}

#[cfg(feature = "jolt")]
fn build_jolt() {
    use std::path::PathBuf;

    // Locate native/third_party/bloom_jolt relative to this crate.
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let shim_dir = manifest_dir
        .parent()
        .unwrap()
        .join("third_party")
        .join("bloom_jolt");

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();

    println!("cargo:rerun-if-env-changed=BLOOM_JOLT_PREBUILT_DIR");
    println!("cargo:rerun-if-env-changed=BLOOM_JOLT_FROM_SOURCE");

    // Prebuilt fast path — if `@bloomengine/jolt-prebuilt` is available
    // (via env var or a node_modules sibling), link its archives and
    // skip the multi-minute cmake build of JoltPhysics entirely. The
    // env var BLOOM_JOLT_FROM_SOURCE=1 forces the cmake fallback even
    // when prebuilts are present, useful for hacking on the C++ shim.
    let from_source = std::env::var_os("BLOOM_JOLT_FROM_SOURCE").is_some();
    if !from_source {
        if let Some(prebuilt_dir) = find_prebuilt_dir(&manifest_dir, &target_os, &target_arch)
            .filter(|dir| prebuilt_has_the_shim(dir, &shim_dir, &target_os))
        {
            // In the build script's output, so a run can say where its Jolt came from.
            println!(
                "bloom-shared: Jolt prebuilt from {}",
                prebuilt_dir.display()
            );
            link_prebuilt(&prebuilt_dir, &target_os);
            emit_cxx_runtime_link(&target_os);
            return;
        }
    }
    // The source build below compiles for iOS, not for Mac Catalyst, and the linker refuses an
    // iOS object in a Catalyst program: say so here rather than there.
    if apple_variant() == "macabi" {
        eprintln!(
            "bloom-shared: Jolt has no Mac Catalyst build. Build without the `jolt` feature \
             (--no-default-features with the features wanted), or give BLOOM_JOLT_PREBUILT_DIR a \
             folder with an <os>-<arch>-macabi archive."
        );
        std::process::exit(1);
    }
    println!("bloom-shared: Jolt from source ({})", shim_dir.display());

    if !shim_dir.join("CMakeLists.txt").exists() {
        panic!(
            "bloom_jolt shim not found at {}; did the third_party submodules init?",
            shim_dir.display()
        );
    }

    println!(
        "cargo:rerun-if-changed={}",
        shim_dir.join("CMakeLists.txt").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        shim_dir.join("include/bloom_jolt.h").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        shim_dir.join("src/bloom_jolt.cpp").display()
    );

    // Build into a stable, short path next to the shim itself rather than the
    // per-build OUT_DIR. Two reasons:
    //   1. Cargo wraps OUT_DIR with the `\\?\` long-path prefix on Windows
    //      whenever the absolute path approaches MAX_PATH; MSBuild and cl.exe
    //      both choke on `\\?\`-prefixed paths in subtle ways (echo'd build
    //      events fail with MSB3073, cl.exe rewrites the file to `\\testfile`
    //      and reports C1083).
    //   2. The Jolt build is expensive and identical across every cargo target
    //      hash — caching it once per profile lets `cargo clean` not nuke a
    //      multi-minute compile.
    // Apple simulators share target_os/target_arch with the device (only the
    // "sim" ABI tells them apart), so they need their own cache: a shared one
    // hands simulator objects to a device link and ld rejects the platform.
    // "sim" in `target_env` or `target_abi` (`apple_variant`); Catalyst stopped above.
    let sim_suffix = if apple_variant() == "sim" { "-sim" } else { "" };
    let dst = shim_dir
        .join("build")
        .join(format!("{}-{}{}", target_os, target_arch, sim_suffix));

    let lib_ext = if target_os == "windows" { "lib" } else { "a" };
    let lib_prefix = if target_os == "windows" { "" } else { "lib" };
    let bloom_jolt_lib = dst
        .join("lib")
        .join(format!("{}bloom_jolt.{}", lib_prefix, lib_ext));
    let jolt_lib = dst
        .join("lib")
        .join(format!("{}Jolt.{}", lib_prefix, lib_ext));

    // The cache is keyed on the archives existing, so an edit to the shim was
    // silently ignored: the old archive linked, and a new shim function showed
    // up as an undefined symbol in the game's link, far from its cause. Rebuild
    // when any shim source is newer than the archive (cmake recompiles the shim
    // only; Jolt's own objects are still in the build directory).
    let modified = |p: &std::path::Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
    let shim_stale = match modified(&bloom_jolt_lib) {
        Some(built) => [
            shim_dir.join("CMakeLists.txt"),
            shim_dir.join("include/bloom_jolt.h"),
            shim_dir.join("src/bloom_jolt.cpp"),
        ]
        .iter()
        .any(|src| modified(src).is_some_and(|t| t > built)),
        None => true,
    };

    if shim_stale || !jolt_lib.exists() {
        let mut cfg = cmake::Config::new(&shim_dir);
        cfg.out_dir(&dst)
            .profile("Release")
            .define("CMAKE_BUILD_TYPE", "Release");
        if target_os == "windows" {
            // perry links the prebuilt Jolt archive with lld-link, which
            // cannot read MSVC `/GL` (whole-program-optimization) object
            // files — they're LTCG intermediates, not native COFF, and the
            // link fails with "is not a native COFF file. Recompile without
            // /GL?". Turn off Jolt's interprocedural optimization so the
            // archive holds ordinary COFF objects perry can consume. (Costs
            // a little Jolt codegen perf; physics is not the bottleneck.)
            cfg.define("INTERPROCEDURAL_OPTIMIZATION", "OFF")
                .define("CMAKE_INTERPROCEDURAL_OPTIMIZATION", "OFF");
        }
        let _ = cfg.build();
    }

    println!(
        "cargo:rustc-link-search=native={}",
        dst.join("lib").display()
    );
    println!("cargo:rustc-link-lib=static=bloom_jolt");
    println!("cargo:rustc-link-lib=static=Jolt");

    emit_cxx_runtime_link(&target_os);
}

/// Locate the `@bloomengine/jolt-prebuilt` package's lib dir for the
/// active build target. Returns `Some(dir)` only when both expected
/// archives are present — a half-shipped package falls through to the
/// cmake build instead of producing a confusing linker error.
///
/// Resolution order:
///   1. `BLOOM_JOLT_PREBUILT_DIR` env var — points at a directory
///      containing per-target subdirs (`<dir>/<os>-<arch>/lib*.a`).
///      Used for local spike testing and for CI matrix jobs that
///      stage archives outside `node_modules`.
///   2. Walk up from `CARGO_MANIFEST_DIR` looking for any
///      `node_modules/@bloomengine/jolt-prebuilt/lib/<os>-<arch>/`.
///      Matches what npm's resolver does when `@bloomengine/engine`
///      depends on `@bloomengine/jolt-prebuilt` — the consumer's
///      install creates this directory next to the engine package.
#[cfg(feature = "jolt")]
fn find_prebuilt_dir(
    manifest_dir: &std::path::Path,
    target_os: &str,
    target_arch: &str,
) -> Option<std::path::PathBuf> {
    // Map Rust's target_arch to the npm/Node convention used in this
    // package's directory layout. Keep this in sync with the matrix in
    // npm/jolt-prebuilt/README.md.
    let arch_token = match target_arch {
        "aarch64" => "arm64",
        "x86_64" => "x64",
        other => other,
    };
    // Apple simulator targets share `target_os`/`target_arch` with their
    // device counterpart (e.g. aarch64-apple-tvos-sim vs -tvos both report
    // os=tvos arch=aarch64) and are only distinguished by the "sim" ABI.
    // jolt-prebuilt ships a separate `<os>-<arch>-sim` archive built for the
    // simulator platform; without this suffix we'd link the device archive
    // into a simulator build and ld would reject the platform mismatch.
    // Today's Rust says "sim" (and Mac Catalyst's "macabi") in `target_env`, some older releases in
    // `target_abi`: either one. A Catalyst build takes a `-macabi` archive, which the package does
    // not ship today (`build_jolt` then stops with what to do), never the iOS device one.
    let sim_suffix = match apple_variant().as_str() {
        "sim" => "-sim",
        "macabi" => "-macabi",
        _ => "",
    };
    // The package names Windows as Node does (`win32-x64`, release.yml's matrix); Rust's
    // `windows-x64` is still taken, after it, for archives staged by hand.
    let mut tokens = vec![format!("{}-{}{}", target_os, arch_token, sim_suffix)];
    if target_os == "windows" {
        tokens.insert(0, format!("win32-{}{}", arch_token, sim_suffix));
    }

    let roots = std::env::var_os("BLOOM_JOLT_PREBUILT_DIR")
        .map(std::path::PathBuf::from)
        .into_iter()
        .chain(
            walk_up_for_node_modules(manifest_dir)
                .map(|nm| nm.join("@bloomengine").join("jolt-prebuilt").join("lib")),
        );
    let candidates = roots.flat_map(|root| tokens.iter().map(move |token| root.join(token)));

    let (lib_prefix, lib_ext) = if target_os == "windows" {
        ("", "lib")
    } else {
        ("lib", "a")
    };

    for dir in candidates {
        let bloom_jolt = dir.join(format!("{}bloom_jolt.{}", lib_prefix, lib_ext));
        let jolt = dir.join(format!("{}Jolt.{}", lib_prefix, lib_ext));
        if bloom_jolt.exists() && jolt.exists() {
            return Some(dir);
        }
    }
    None
}

/// An Apple simulator ("sim") or Mac Catalyst ("macabi"), or "" for anything else: `target_env`
/// on today's Rust, `target_abi` on some older releases.
#[cfg(feature = "jolt")]
fn apple_variant() -> String {
    let get = |key: &str| std::env::var(format!("CARGO_CFG_TARGET_{key}")).unwrap_or_default();
    [get("ENV"), get("ABI")]
        .into_iter()
        .find(|v| v == "sim" || v == "macabi")
        .unwrap_or_default()
}

/// Iterator over every ancestor `node_modules/` reachable from
/// `start`. Yields each directory once, parent-first, so a closer
/// prebuilt installation wins over a higher one (matching node's
/// resolution algorithm).
#[cfg(feature = "jolt")]
fn walk_up_for_node_modules(
    start: &std::path::Path,
) -> impl Iterator<Item = std::path::PathBuf> + '_ {
    let mut next: Option<&std::path::Path> = Some(start);
    std::iter::from_fn(move || {
        while let Some(cur) = next {
            next = cur.parent();
            let candidate = cur.join("node_modules");
            if candidate.is_dir() {
                return Some(candidate);
            }
        }
        None
    })
}

/// Whether the prebuilt shim archive exports every function the shim's header declares. A
/// prebuilt package older than the shim (0.4.1 lacks `bj_bodies_set_linked_group` and
/// `bj_constraint_swing_twist`) would otherwise link the engine into undefined symbols; this
/// says which are missing and the build falls back to the source.
#[cfg(feature = "jolt")]
fn prebuilt_has_the_shim(
    dir: &std::path::Path,
    shim_dir: &std::path::Path,
    target_os: &str,
) -> bool {
    let header = shim_dir.join("include").join("bloom_jolt.h");
    println!("cargo:rerun-if-changed={}", header.display());
    let Ok(header) = std::fs::read_to_string(&header) else {
        // No shim source to compare with (nor to build from): take the prebuilt.
        return true;
    };
    let archive = if target_os == "windows" {
        "bloom_jolt.lib"
    } else {
        "libbloom_jolt.a"
    };
    let Ok(archive) = std::fs::read(dir.join(archive)) else {
        return false;
    };
    let identifier = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    // `bj_name(` in the header; in the archive's symbol table the name ends at a byte that
    // cannot continue it (Mach-O puts `_` before it, which the search allows).
    let mut declared: Vec<&str> = header
        .match_indices("bj_")
        .filter(|&(at, _)| at == 0 || !identifier(header.as_bytes()[at - 1]))
        .filter_map(|(at, _)| {
            let name = &header[at..];
            let end = name.bytes().position(|b| !identifier(b))?;
            name[end..]
                .trim_start()
                .starts_with('(')
                .then(|| &name[..end])
        })
        .collect();
    declared.sort_unstable();
    declared.dedup();
    let exported = |name: &str| {
        let name = name.as_bytes();
        archive
            .windows(name.len() + 1)
            .any(|w| w[..name.len()] == *name && !identifier(w[name.len()]))
    };
    let missing: Vec<&str> = declared
        .iter()
        .copied()
        .filter(|name| !exported(name))
        .collect();
    if !missing.is_empty() {
        println!(
            "cargo:warning=the prebuilt Jolt in {} is older than the shim (it lacks {}): building Jolt from source",
            dir.display(),
            missing.join(", ")
        );
    }
    missing.is_empty()
}

#[cfg(feature = "jolt")]
fn link_prebuilt(dir: &std::path::Path, target_os: &str) {
    // Rerun if any archive in the prebuilt dir changes — covers the
    // case where a new release of jolt-prebuilt drops in new bytes.
    let (lib_prefix, lib_ext) = if target_os == "windows" {
        ("", "lib")
    } else {
        ("lib", "a")
    };
    println!(
        "cargo:rerun-if-changed={}",
        dir.join(format!("{}bloom_jolt.{}", lib_prefix, lib_ext))
            .display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        dir.join(format!("{}Jolt.{}", lib_prefix, lib_ext))
            .display()
    );

    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-lib=static=bloom_jolt");
    println!("cargo:rustc-link-lib=static=Jolt");
}

/// Emit the C++ standard library link directive that matches the
/// archives we just linked. Required because the static archives pull
/// in libc++ / libstdc++ symbols that the Rust toolchain doesn't
/// resolve on its own.
#[cfg(feature = "jolt")]
fn emit_cxx_runtime_link(target_os: &str) {
    match target_os {
        "macos" | "ios" | "tvos" | "watchos" => {
            println!("cargo:rustc-link-lib=dylib=c++");
        }
        "linux" | "android" => {
            println!("cargo:rustc-link-lib=dylib=stdc++");
        }
        "windows" => {
            // MSVC toolchain handles libc++ automatically; MinGW would need stdc++.
        }
        _ => {}
    }
}
