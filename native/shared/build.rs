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

/// Which backend of Bloom's own this build has, if any. In this order:
///
/// 1. A backend feature that is named wins (`metal-native`, `vulkan-backend`,
///    `d3d12-backend`, `webgpu-backend`): that is how a test or a tool takes a backend on a target whose default
///    is another.
/// 2. `wgpu-backend` means wgpu, the reference, on every target. The test features that work on
///    wgpu imply it (Cargo.toml).
/// 3. Otherwise the target decides (`default_backend`).
///
/// Two named backends, or one with `wgpu-backend`, are refused in `src/gpu/mod.rs`, which can say
/// so better than a panic here; this then answers none.
fn backend() -> Option<&'static str> {
    let feature = |name: &str| std::env::var_os(format!("CARGO_FEATURE_{name}")).is_some();
    let named: Vec<&str> = [
        ("METAL_NATIVE", "bloom_metal"),
        ("VULKAN_BACKEND", "bloom_vulkan"),
        ("D3D12_BACKEND", "bloom_d3d12"),
        ("WEBGPU_BACKEND", "bloom_webgpu"),
    ]
    .into_iter()
    .filter(|(name, _)| feature(name))
    .map(|(_, cfg)| cfg)
    .collect();
    let wgpu = feature("WGPU_BACKEND");
    match named[..] {
        [one] if !wgpu => Some(one),
        [] if !wgpu => default_backend(),
        _ => None,
    }
}

/// The backend a target gets when no feature says. Every target answers wgpu today: a platform
/// moves to Bloom's own backend by getting a row here (and, in Cargo.toml, the backend's
/// dependencies for that target without a feature), in a change of its own with its gate.
fn default_backend() -> Option<&'static str> {
    let target = |key: &str| std::env::var(format!("CARGO_CFG_TARGET_{key}")).unwrap_or_default();
    // A simulator or Mac Catalyst says so in `env` on today's Rust and in `abi` on some older
    // releases: both must be empty.
    let device = target("ENV").is_empty() && target("ABI").is_empty();
    match (target("OS").as_str(), target("ARCH").as_str(), device) {
        // Macs: Bloom's Metal (docs/gpu-interface.md, 5d). On Apple's chips proven by the golden
        // suite; on Intel Macs only compiled in CI and never run (no Intel hardware in the loop;
        // Intel is supported but optional for now). visionOS waits for its window test.
        // The dependencies come without a feature for the same targets (Cargo.toml,
        // `[target.'cfg(...)'.dependencies]`), and wgpu comes without a feature for the others
        // (the `cfg(not(any(...)))` table there); the lists must agree.
        ("macos", _, true) => Some("bloom_metal"),
        // iPhones and iPads, their simulators on Apple's chips (`env` "sim": `shader::FEW_SLOTS`,
        // 31 textures a stage) and Mac Catalyst on Apple's chips ("macabi", the device paths on
        // the Mac's GPU): Bloom's Metal. The golden suite on an iPad Pro, on the iOS 26.5
        // simulator and as Catalyst on an M1 Max (docs/gpu-interface.md, 5d). The x86_64
        // simulator and x86_64 Catalyst too, compiled in CI and never run (as Intel Macs).
        ("ios", _, _) => Some("bloom_metal"),
        // Apple TV, the device and its simulator (aarch64-apple-tvos, aarch64-apple-tvos-sim):
        // Bloom's Metal. The golden suite on the tvOS 26.5 simulator, the game on an Apple TV 4K
        // (docs/gpu-interface.md, 5d); the simulator takes `shader::FEW_SLOTS` there.
        ("tvos", "aarch64", _) => Some("bloom_metal"),
        // Vision Pro, the device and its simulator (aarch64-apple-visionos, -visionos-sim):
        // Bloom's Metal. The golden suite on the visionOS 27.2 simulator, and the visionOS crate's
        // flat window showing a frame Bloom drew there (tools/visionos_window.py;
        // docs/gpu-interface.md, 5d); the simulator takes `shader::FEW_SLOTS`. No Vision Pro has
        // run it.
        ("visionos", "aarch64", _) => Some("bloom_metal"),
        // Android phones and tablets with 64-bit ARM: Bloom's Vulkan
        // (docs/android-known-issues.md, section 5). A phone below its minimum (Vulkan 1.1 and
        // the engine's limits) is told so at start. x86_64 too, for the emulators only (the
        // android-emulator job's golden kit is its proof; store builds are arm64-v8a). 32-bit ARM
        // and x86 are not Bloom's targets: no row, and not built in CI. ash and naga's two halves
        // come without a feature for the same targets (Cargo.toml), and the Android crate asks the
        // same question in its own words (`BLOOM_VULKAN` in its lib.rs).
        ("android", "aarch64" | "x86_64", _) => Some("bloom_vulkan"),
        // Windows, every target: Bloom's Direct3D 12 (docs/d3d12-backend-known-issues.md, issue
        // 329 A5). The gate, on x86_64 with MSVC: the kit on a real GPU, with and without the
        // debug layer, and with ray queries; the library suite on WARP in CI; a windowed game.
        // ARM64 Windows and the GNU toolchain are compiled in CI and have never run: no such
        // machine is in the loop (docs/gpu-interface.md). The dependencies come without a feature
        // for the same targets (Cargo.toml), and the Windows crate asks the same question in its
        // own words (`BLOOM_D3D12` in its lib.rs).
        ("windows", _, _) => Some("bloom_d3d12"),
        // Linux PCs: Bloom's Vulkan. x86_64 has run it (issue 366: the Linux kit on a real GPU is
        // its proof); 64-bit ARM is compiled only (CI's build-linux on an ARM runner), never run:
        // no target stays behind on wgpu. No OpenGL path (issue 402): a machine below Vulkan 1.1
        // and the engine's limits is told so at start. ash and naga's two halves come without a
        // feature here too (Cargo.toml), and the Linux crate asks the same question in its own
        // words (`BLOOM_VULKAN` in its lib.rs).
        ("linux", "x86_64" | "aarch64", _) => Some("bloom_vulkan"),
        // The browser: Bloom's WebGPU (docs/webgpu-backend.md), with the `web` feature it is built
        // on. No WebGL fallback: a browser without WebGPU gets a page that says so
        // (native/web/bloom_glue.js, `notSupported`). Gate: the browser goldens and smoke in
        // Chrome in CI, and Safari and Firefox by hand. wgpu stays the web's reference in CI by name.
        ("unknown", "wasm32", _) if std::env::var_os("CARGO_FEATURE_WEB").is_some() => {
            Some("bloom_webgpu")
        }
        _ => None,
    }
}

/// The base of an external backend: `d3d12-backend` or `vulkan-backend` named with
/// `external-backend`, or none. Its module is compiled and its cfg set, but its types are not the
/// build's: the external folder's are. Any other backend with it, or both, is refused in
/// `src/gpu/mod.rs`; this then answers none.
fn external_base() -> Option<&'static str> {
    let feature = |name: &str| std::env::var_os(format!("CARGO_FEATURE_{name}")).is_some();
    match (feature("D3D12_BACKEND"), feature("VULKAN_BACKEND")) {
        (true, false) => Some("bloom_d3d12"),
        (false, true) => Some("bloom_vulkan"),
        _ => None,
    }
}

/// A backend whose source is outside this repository (feature `external-backend`,
/// docs/gpu-interface.md): `BLOOM_EXTERNAL_BACKEND` names its folder, whose `mod.rs` this crate
/// compiles as `gpu::external` through `$OUT_DIR/external_backend.rs`. The folder may hold
/// `link.txt`, whose link directives are passed on to cargo (`link_directive`).
///
/// What the build's output shows of it: the folder's path, in the one line that says why the
/// build stops, and nothing else from the folder: no file names, no contents. The link file is
/// read whole before any of it is passed on, and this runs last, so a build that stops shows none
/// of its lines either.
fn external_backend() {
    println!("cargo:rerun-if-env-changed=BLOOM_EXTERNAL_BACKEND");
    let out = std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let generated = out.join("external_backend.rs");
    if std::env::var_os("CARGO_FEATURE_EXTERNAL_BACKEND").is_none() {
        std::fs::write(&generated, "").expect("write external_backend.rs");
        return;
    }
    let stop = |why: String| -> ! {
        eprintln!("external-backend: {why}");
        std::process::exit(1)
    };
    let Some(folder) = std::env::var_os("BLOOM_EXTERNAL_BACKEND") else {
        stop("BLOOM_EXTERNAL_BACKEND is not set: it names the backend's folder".into())
    };
    let folder = std::path::PathBuf::from(folder);
    let shown = folder.display().to_string();
    if !folder.is_absolute() {
        stop(format!("{shown} is not an absolute path"))
    }
    let (Some(text), Some(module)) = (
        folder.to_str(),
        folder.join("mod.rs").to_str().map(String::from),
    ) else {
        stop(format!("{shown} is not a UTF-8 path"))
    };
    if !folder.join("mod.rs").is_file() {
        stop(format!("{shown} has no mod.rs"))
    }
    let mut directives = Vec::new();
    let link = folder.join("link.txt");
    if link.exists() {
        let Ok(lines) = std::fs::read_to_string(&link) else {
            stop(format!("{shown}: link.txt cannot be read as text"))
        };
        for (index, line) in lines.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            match link_directive(line, &folder) {
                Some(directive) => directives.push(directive),
                None => stop(format!(
                    "{shown}: link.txt line {} is not an allowed directive",
                    index + 1
                )),
            }
        }
    }
    std::fs::write(&generated, format!("#[path = {module:?}]\nmod external;\n"))
        .expect("write external_backend.rs");
    // A folder: cargo looks at every file in it.
    println!("cargo:rerun-if-changed={text}");
    for directive in directives {
        println!("cargo:{directive}");
    }
}

/// One line of an external backend's `link.txt` as the cargo directive it allows, or `None`:
/// `rustc-link-lib=[KIND[:MODIFIERS]=]NAME` with KIND `static`, `dylib` or `framework`, and
/// `rustc-link-search=[KIND=]PATH` with KIND `native`, `dependency`, `framework` or `all`, a
/// relative PATH taken from the folder. Nothing else.
fn link_directive(line: &str, folder: &std::path::Path) -> Option<String> {
    if let Some(value) = line.strip_prefix("rustc-link-lib=") {
        let name = match value.split_once('=') {
            Some((kind, name)) => {
                let (kind, modifiers) = kind.split_once(':').unwrap_or((kind, ""));
                if !matches!(kind, "static" | "dylib" | "framework") {
                    return None;
                }
                let modifier = |m: &str| {
                    let m = m.strip_prefix(['+', '-'])?;
                    matches!(m, "bundle" | "whole-archive" | "verbatim" | "as-needed").then_some(())
                };
                if !modifiers.is_empty() && modifiers.split(',').any(|m| modifier(m).is_none()) {
                    return None;
                }
                name
            }
            None => value,
        };
        let allowed = |c: char| c.is_ascii_alphanumeric() || "_-.+".contains(c);
        if name.is_empty() || !name.chars().all(allowed) {
            return None;
        }
        return Some(format!("rustc-link-lib={value}"));
    }
    let value = line.strip_prefix("rustc-link-search=")?;
    let (kind, path) = match value.split_once('=') {
        Some((kind, path)) => (Some(kind), path),
        None => (None, value),
    };
    if kind.is_some_and(|k| !matches!(k, "native" | "dependency" | "framework" | "all"))
        || path.is_empty()
    {
        return None;
    }
    // An absolute PATH replaces the folder.
    let path = folder.join(path);
    let path = path.to_str()?;
    Some(match kind {
        Some(kind) => format!("rustc-link-search={kind}={path}"),
        None => format!("rustc-link-search={path}"),
    })
}

fn main() {
    // Always re-run when these change.
    println!("cargo:rerun-if-changed=build.rs");
    write_brdf_lut();
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_JOLT");

    // `bloom_hybrid`: a test build in which wgpu draws the frame and a backend of Bloom's own
    // records chosen passes (src/gpu/vulkan/hybrid.rs).
    // One cfg for the places in src/gpu that give each object its second half.
    println!("cargo:rustc-check-cfg=cfg(bloom_hybrid)");
    if std::env::var_os("CARGO_FEATURE_VULKAN_HYBRID").is_some() {
        println!("cargo:rustc-cfg=bloom_hybrid");
    }

    // The backend of the build: `bloom_metal`, `bloom_vulkan`, `bloom_d3d12` or `bloom_webgpu`, and with any of
    // them `bloom_native` (a backend of Bloom's own, wgpu's not compiled). None of them: wgpu.
    for cfg in [
        "bloom_native",
        "bloom_metal",
        "bloom_vulkan",
        "bloom_d3d12",
        "bloom_webgpu",
    ] {
        println!("cargo:rustc-check-cfg=cfg({cfg})");
    }
    // `bloom_external`: the backend of the build is an external one (`external_backend`), with
    // `bloom_native`, and with its base's cfg if it has a base, so that everything outside `gpu::`
    // that asks for the base's cfg takes the base's path.
    println!("cargo:rustc-check-cfg=cfg(bloom_external)");
    if std::env::var_os("CARGO_FEATURE_EXTERNAL_BACKEND").is_some() {
        println!("cargo:rustc-cfg=bloom_native");
        println!("cargo:rustc-cfg=bloom_external");
        if let Some(base) = external_base() {
            println!("cargo:rustc-cfg={base}");
        }
    } else if let Some(backend) = backend() {
        println!("cargo:rustc-cfg=bloom_native");
        println!("cargo:rustc-cfg={backend}");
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
    // Last: see its comment.
    external_backend();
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
