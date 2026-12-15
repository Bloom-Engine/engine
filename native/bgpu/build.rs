//! Build script for bgpu: which backend this build has, and an external backend's folder.
//!
//! Sets the backend's cfgs for bgpu (`bloom_metal`, `bloom_vulkan`, `bloom_d3d12`, `bloom_webgpu`,
//! `bloom_external`, each with `bloom_native`) and hands the same answer on to the crates that depend
//! on bgpu through `links = "bgpu"`: `cargo:backend=<cfg>`, `cargo:external=1` and
//! `cargo:external_base=<cfg>`, which their build scripts read as `DEP_BGPU_BACKEND`,
//! `DEP_BGPU_EXTERNAL` and `DEP_BGPU_EXTERNAL_BASE` (bloom-shared's does). Moved unchanged from
//! bloom-shared's build.rs (docs/rfc/0004-bgpu.md, section 2).

/// Which backend of Bloom's own this build has, if any. In this order:
///
/// 1. A backend feature that is named wins (`metal-native`, `vulkan-backend`,
///    `d3d12-backend`, `webgpu-backend`): that is how a test or a tool takes a backend on a target whose default
///    is another.
/// 2. Otherwise the target decides (`default_backend`).
///
/// Two named backends are refused in `src/gpu/mod.rs`, which can say so better than a panic here;
/// this then answers none.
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
    match named[..] {
        [one] => Some(one),
        [] => default_backend(),
        _ => None,
    }
}

/// The backend a target gets when no feature says. A target without a row has no backend, and its
/// build stops (`src/gpu/mod.rs`): a platform gets a row here and, in Cargo.toml, the backend's
/// dependencies for that target without a feature, in a change of its own with its gate.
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
        // `[target.'cfg(...)'.dependencies]`); the lists must agree.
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
        // Chrome in CI, and Safari and Firefox by hand.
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
    println!("cargo:rerun-if-changed=build.rs");
    // The backend of the build: `bloom_metal`, `bloom_vulkan`, `bloom_d3d12` or `bloom_webgpu`, and with any of
    // them `bloom_native`. None of them: no backend, which `src/gpu/mod.rs` refuses (wgpu, the
    // backend of such builds before, went in issue 402).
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
        println!("cargo:external=1");
        if let Some(base) = external_base() {
            println!("cargo:rustc-cfg={base}");
            println!("cargo:external_base={base}");
        }
    } else if let Some(backend) = backend() {
        println!("cargo:rustc-cfg=bloom_native");
        println!("cargo:rustc-cfg={backend}");
        println!("cargo:backend={backend}");
    }

    // Last: see its comment.
    external_backend();
}
