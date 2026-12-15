//! Metal's part of the cooked shaders (`gpu/cooked.rs`): libraries compiled before the game
//! runs, and the offline step that makes a pack (`pack`, through `gpu::cook::pack`).
//!
//! What is cooked is the MSL that `shader.rs` translates, not the WGSL. The translation needs
//! the pipeline's layouts and stays in the process; what costs at a cold start is Metal's
//! compiler (`newLibraryWithSource`), about 1.27 s of 1.39 s before the first frame of
//! render-perf's static-ultra on an M1 Max with the system's shader cache cleared. So a
//! request's text is the translated MSL, and a module is that text compiled by Apple's
//! `metal` and `metallib`: a pack answers only a translation it has seen, and a change of
//! naga or of `shader.rs` changes the text, misses, and is compiled in the process as before.
//!
//! A metallib is made for one system and a lowest version of it, so the variant names the
//! system and the language version the process asks for (`shader::language`), which fixes
//! the lowest version (`lowest`).

use super::pipeline::BuildError;
use super::Device;
use crate::gpu::cooked::{self, Request, Stage};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::*;
use std::path::Path;
use std::process::Command;

/// This backend's section of a pack: metallibs.
pub const TAG: [u8; 4] = *b"MTL1";

/// Raised by hand when something changes what a cooked library means without changing the
/// MSL text or this file: the options of Metal's compiler below are in this file.
const EXTRA: u8 = 1;

/// The systems a metallib is made for.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[allow(clippy::enum_variant_names)] // the systems' own names
pub enum System {
    MacOs = 1,
    IOs = 2,
    TvOs = 3,
    VisionOs = 4,
}

impl System {
    /// This process's. A simulator's has its own metallibs that this does not tell from the
    /// device's: there a cooked library fails to load and is compiled in the process.
    pub fn current() -> Self {
        if cfg!(target_os = "ios") {
            System::IOs
        } else if cfg!(target_os = "tvos") {
            System::TvOs
        } else if cfg!(target_os = "visionos") {
            System::VisionOs
        } else {
            System::MacOs
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            System::MacOs => "macos",
            System::IOs => "ios",
            System::TvOs => "tvos",
            System::VisionOs => "visionos",
        }
    }

    fn named(name: &str) -> Option<Self> {
        [System::MacOs, System::IOs, System::TvOs, System::VisionOs]
            .into_iter()
            .find(|system| system.name() == name)
    }
}

/// The lowest version of the system a library of this language version is made for: the
/// first that has the language (`shader::language`).
fn lowest(system: System, language: (u8, u8)) -> &'static str {
    match (system, language) {
        (System::MacOs, (3, 2)) => "15.0",
        (System::MacOs, (3, 1)) => "14.0",
        (System::MacOs, _) => "13.0",
        (System::IOs | System::TvOs, (3, 2)) => "18.0",
        (System::IOs | System::TvOs, (3, 1)) => "17.0",
        (System::IOs | System::TvOs, _) => "16.0",
        (System::VisionOs, (3, 2)) => "2.0",
        (System::VisionOs, _) => "1.0",
    }
}

/// The cooker's version: this file, as compiled into this build, holds the compiler's options.
fn cooker() -> cooked::Key {
    static COOKER: std::sync::OnceLock<cooked::Key> = std::sync::OnceLock::new();
    *COOKER.get_or_init(|| cooked::hash(include_bytes!("cooked.rs")))
}

/// The cooker's version as a pack holds it: `EXTRA` and `cooker`.
fn cooker_bytes() -> Vec<u8> {
    let mut bytes = vec![EXTRA];
    for half in cooker() {
        bytes.extend(half.to_le_bytes());
    }
    bytes
}

fn variant(system: System, language: (u8, u8)) -> Vec<u8> {
    let mut bytes = vec![system as u8, language.0, language.1];
    bytes.extend(cooker_bytes());
    bytes
}

fn variant_name(system: System, language: (u8, u8)) -> String {
    format!("{} metal{}.{}", system.name(), language.0, language.1)
}

/// The request for a translated stage. Its text is MSL (see the top of this file); what the
/// compiler is told beside the text is in `own`: the language version and invariance kept.
fn request<'a>(
    source: &'a str,
    function: &'a str,
    stage: Stage,
    language: (u8, u8),
) -> Request<'a> {
    Request {
        tag: TAG,
        wgsl: source,
        stage,
        entry: Some(function),
        constants: Vec::new(),
        arrays: Vec::new(),
        own: vec![language.0, language.1, 1],
    }
}

/// The library of a translated stage: from the pack if it has it, else compiled now, as it
/// always was without a pack.
pub fn library(
    device: &Device,
    source: &str,
    function: &str,
    stage: Stage,
) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, BuildError> {
    let language = super::shader::language();
    let system = System::current();
    let asked = request(source, function, stage, language);
    let text = cooked::hash(source.as_bytes());
    let name = variant_name(system, language);
    match cooked::find(
        &asked,
        text,
        &variant(system, language),
        &name,
        &cooker_bytes(),
    ) {
        Ok(Some((_, bytes))) => {
            let data = dispatch2::DispatchData::from_bytes(&bytes);
            match device.newLibraryWithData_error(&data) {
                Ok(library) => return Ok(library),
                // A metallib for another system or a newer one: compiled as without a pack,
                // and counted so.
                Err(error) => cooked::not_loaded(format!(
                    "the cooked library of {function} ({name}) does not load: {}",
                    error.localizedDescription()
                ))
                .map_err(BuildError::Shader)?,
            }
        }
        Ok(None) => {}
        Err(strict) => return Err(BuildError::Shader(strict)),
    }
    compile(device, source, language)
}

/// Metal's compiler in the process, with the options the offline step gives `metal`.
fn compile(
    device: &Device,
    source: &str,
    language: (u8, u8),
) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, BuildError> {
    let options = MTLCompileOptions::new();
    options.setLanguageVersion(match language {
        (3, 2) => MTLLanguageVersion::Version3_2,
        (3, 1) => MTLLanguageVersion::Version3_1,
        _ => MTLLanguageVersion::Version3_0,
    });
    options.setPreserveInvariance(true);
    device
        .newLibraryWithSource_options_error(&NSString::from_str(source), Some(&options))
        .map_err(|error| {
            let error = error.localizedDescription();
            BuildError::Metal(format!("{error}\n{source}"))
        })
}

/// What `metal` and `metallib` make of an MSL text, for one system and language version:
/// the options of `compile` (fast math is the default of both), the lowest version from
/// `lowest`.
fn metallib(
    source: &str,
    system: System,
    language: (u8, u8),
    scratch: &Path,
) -> Result<Vec<u8>, String> {
    let (sdk, flag) = match system {
        System::MacOs => ("macosx", "-mmacosx-version-min"),
        System::IOs => ("iphoneos", "-mios-version-min"),
        System::TvOs => ("appletvos", "-mtvos-version-min"),
        System::VisionOs => ("xros", "-mxros-version-min"),
    };
    let (metal, air, lib) = (
        scratch.join("s.metal"),
        scratch.join("s.air"),
        scratch.join("s.metallib"),
    );
    std::fs::write(&metal, source).map_err(|e| e.to_string())?;
    let run = |command: &mut Command| -> Result<(), String> {
        let out = command.output().map_err(|e| format!("xcrun: {e}"))?;
        if out.status.success() {
            Ok(())
        } else {
            Err(String::from_utf8_lossy(&out.stderr)
                .lines()
                .take(3)
                .collect::<Vec<_>>()
                .join(" / "))
        }
    };
    run(Command::new("xcrun")
        .args(["-sdk", sdk, "metal", "-c"])
        .arg(format!("-std=metal{}.{}", language.0, language.1))
        .arg(format!("{flag}={}", lowest(system, language)))
        .arg("-fpreserve-invariance")
        .arg(&metal)
        .arg("-o")
        .arg(&air))?;
    run(Command::new("xcrun")
        .args(["-sdk", sdk, "metallib"])
        .arg(&air)
        .arg("-o")
        .arg(&lib))?;
    std::fs::read(&lib).map_err(|e| e.to_string())
}

/// Compiles the Metal requests among `requests` for each system `systems` names
/// (comma-separated; `macos` if `None`) with Apple's `metal` and `metallib` (Xcode's Metal
/// toolchain), and makes the pack (`gpu::cook::pack`). The language version is the one the
/// recording process asked for; a library is made for the lowest system version that has it.
/// A text the compiler refuses is named and left out.
pub fn pack(
    requests: &[crate::gpu::cook::ShaderRequest],
    systems: Option<&str>,
    salt: Option<&str>,
    run: &str,
) -> Result<(Vec<u8>, crate::gpu::cook::PackSummary), crate::gpu::cook::CookError> {
    use crate::gpu::cook::{CookError, PackSummary};
    let wanted = systems.unwrap_or("macos");
    let mut chosen = Vec::new();
    for name in wanted.split(',') {
        let system = System::named(name);
        chosen.push(system.ok_or_else(|| CookError::Unknown(format!("no system {name}")))?);
    }
    let version = Command::new("xcrun")
        .args(["-sdk", "macosx", "metal", "--version"])
        .output();
    let compiler = match version {
        Ok(out) => String::from_utf8_lossy(&out.stdout)
            .lines()
            .next()
            .unwrap_or("?")
            .to_owned(),
        Err(error) => {
            let error = error.to_string();
            return Err(CookError::Tool {
                tool: "xcrun (Xcode's Metal toolchain)".into(),
                error,
            });
        }
    };
    let scratch = std::env::temp_dir().join(format!("bloom-metal-pack-{}", std::process::id()));
    std::fs::create_dir_all(&scratch)
        .map_err(|error| CookError::Io(format!("{}: {error}", scratch.display())))?;
    let (mut modules, mut refused, mut bytes, mut asked) = (Vec::new(), Vec::new(), 0usize, 0);
    let mut names = std::collections::BTreeSet::new();
    for request in requests {
        let read = request.read();
        if read.tag != TAG {
            continue;
        }
        asked += 1;
        let (Some(function), &[major, minor, ..]) = (read.entry, &read.own[..]) else {
            refused.push(format!("{:?}: not a Metal request", read.entry));
            continue;
        };
        let language = (major, minor);
        let text = cooked::hash(read.wgsl.as_bytes());
        // Measurements only: a comment at the top of every compiled text (not of its key)
        // makes the system's shader cache see new libraries, as a first start after an
        // install does.
        let compiled = match salt {
            Some(salt) => format!("// {salt}\n{}", read.wgsl),
            None => read.wgsl.to_owned(),
        };
        for system in &chosen {
            match metallib(&compiled, *system, language, &scratch) {
                Ok(lib) => {
                    bytes += lib.len();
                    let key = read.key(text, &variant(*system, language));
                    modules.push((key, function.to_owned(), lib));
                    names.insert(variant_name(*system, language));
                }
                Err(error) => refused.push(format!(
                    "{function} {}: {error}",
                    variant_name(*system, language)
                )),
            }
        }
    }
    let _ = std::fs::remove_dir_all(&scratch);
    let about = format!("{run}; {asked} requests, systems {wanted}; {compiler}");
    let names: Vec<String> = names.into_iter().collect();
    let about = format!("{about}; variants {}", names.join(", "));
    let pack = cooked::pack_bytes(&about, TAG, &cooker_bytes(), &names, &modules);
    let said = format!(
        "{asked} requests, systems {wanted}: {} libraries, {:.1} MB, {} refused",
        modules.len(),
        bytes as f64 / 1e6,
        refused.len(),
    );
    let mut summary = PackSummary::default();
    (summary.requests, summary.modules, summary.bytes) = (asked, modules.len(), bytes);
    (summary.refused, summary.said) = (refused, said);
    Ok((pack, summary))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// The options of the in-process compiler and of the offline one are the same list: a
    /// change to either changes this file and so the cooker's version.
    #[test]
    fn the_variant_names_system_language_and_cooker() {
        assert_ne!(variant(System::MacOs, (3, 2)), variant(System::IOs, (3, 2)));
        assert_ne!(
            variant(System::MacOs, (3, 2)),
            variant(System::MacOs, (3, 1))
        );
        let source = "#include <metal_stdlib>\nkernel void k() {}";
        let a = request(source, "k", Stage::Compute, (3, 2));
        let b = request(source, "k", Stage::Compute, (3, 1));
        let text = cooked::hash(source.as_bytes());
        assert_ne!(a.key(text, &[]), b.key(text, &[]));
    }

    /// Compiles the Metal requests of one folder or several, comma-separated (`BLOOM_COOK_RECORD`
    /// of metal-native runs wrote them) with `gpu::cook::pack`, as `bloom-cook shaders --target
    /// metal` does:
    ///
    /// `BLOOM_COOK_REQUESTS=<folder> BLOOM_COOK_PACK=<file> BLOOM_COOK_ABOUT="<which run asked: no names of people, computers or folders, it ships>" [BLOOM_COOK_SYSTEMS=macos,ios,tvos,visionos]
    /// cargo test --release --features metal-native --lib metal::cooked::tests::pack_requests -- --ignored --nocapture`
    #[test]
    #[ignore = "needs BLOOM_COOK_REQUESTS, BLOOM_COOK_PACK and Xcode's Metal toolchain"]
    fn pack_requests() {
        let from = std::env::var("BLOOM_COOK_REQUESTS").expect("BLOOM_COOK_REQUESTS");
        let to = PathBuf::from(std::env::var("BLOOM_COOK_PACK").expect("BLOOM_COOK_PACK"));
        let run = std::env::var("BLOOM_COOK_ABOUT").expect("BLOOM_COOK_ABOUT: which run asked");
        let target = crate::gpu::cook::CookTarget::Metal {
            systems: std::env::var("BLOOM_COOK_SYSTEMS").ok(),
            salt: std::env::var("BLOOM_MTL_COOK_SALT").ok(),
        };
        let folders: Vec<&str> = from.split(',').collect();
        let requests = crate::gpu::cook::requests_in(&folders).unwrap();
        let mut out = std::fs::File::create(&to).unwrap();
        let summary = crate::gpu::cook::pack(&target, &requests, &run, &mut out).unwrap();
        println!("{}; pack {}", summary.said, to.display());
        for line in &summary.refused {
            println!("  {line}");
        }
        let refused = summary.refused.len();
        assert!(refused == 0, "{refused} libraries were refused");
    }
}
