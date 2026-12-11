//! Vulkan's part of the cooked shaders (`gpu/cooked.rs`): a request as SPIR-V, the variants a
//! Vulkan device may want, and the offline step that makes a pack (`pack_requests`, a test
//! run by hand, below).
//!
//! The variants are those of `cook.rs`: bounds checked in the shader or by the device, and
//! workgroup memory zeroed by the shader or not (MoltenVK cannot translate the zeroing).

use super::cook::{self, Checks};
use crate::gpu::cooked::{self, Key, Request, Stage};

/// This backend's section of a pack: SPIR-V for Vulkan 1.1.
pub const TAG: [u8; 4] = *b"SPV1";

/// The cooker's version, part of every key: a pack made by another cooker misses. **Raise
/// the number after the dash when naga is updated or `cook.rs` changes what it writes.**
const COOKER: &[u8] = b"naga29.0.1-1";

fn variant(checks: Checks, zero: bool) -> Vec<u8> {
    let mut bytes = vec![checks as u8, u8::from(zero)];
    bytes.extend(COOKER);
    bytes
}

fn variant_name(checks: Checks, zero: bool) -> String {
    format!("{}{}", checks.name(), if zero { "-zero" } else { "" })
}

/// As SPIR-V, and the entry point's name.
fn spirv(request: &Request<'_>, checks: Checks, zero: bool) -> Result<(String, Vec<u32>), String> {
    let array_size = |group: u32, binding: u32| {
        let found = request.arrays.iter().find(|(g, b, _)| (*g, *b) == (group, binding));
        found.map(|(_, _, length)| *length)
    };
    let stage = match request.stage {
        Stage::Vertex => naga::ShaderStage::Vertex,
        Stage::Fragment => naga::ShaderStage::Fragment,
        Stage::Compute => naga::ShaderStage::Compute,
    };
    let (wgsl, entry) = (request.wgsl, request.entry);
    cook::cook_entry(wgsl, stage, entry, &request.constants, checks, zero, &array_size)
}

/// The module for a request: from the pack if there is one, else cooked now.
pub fn module(
    request: &Request<'_>,
    text: Key,
    checks: Checks,
    zero: bool,
) -> Result<(String, Vec<u32>), String> {
    let name = variant_name(checks, zero);
    match cooked::find(request, text, &variant(checks, zero), &name)? {
        Some((entry, bytes)) => {
            let words = bytes.chunks_exact(4);
            let words = words.map(|word| u32::from_le_bytes(word.try_into().expect("four")));
            Ok((entry, words.collect()))
        }
        None => spirv(request, checks, zero),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// Cooks the requests of a folder (`BLOOM_COOK_RECORD` of a run wrote it) in every variant,
    /// has spirv-val judge every module, and writes the pack:
    ///
    /// `BLOOM_COOK_REQUESTS=<folder> BLOOM_COOK_PACK=<file> BLOOM_COOK_ABOUT="<which run asked: no names of people, computers or folders, it ships>" [BLOOM_COOK_VARIANTS=checked,robust,checked-zero,robust-zero]
    /// cargo test --release --features vulkan-backend --lib pack_requests -- --ignored --nocapture`
    ///
    /// A module spirv-val refuses is left out and named, and the test fails; but see 10684.
    #[test]
    #[ignore = "needs BLOOM_COOK_REQUESTS, BLOOM_COOK_PACK and spirv-val"]
    fn pack_requests() {
        let from = PathBuf::from(std::env::var("BLOOM_COOK_REQUESTS").expect("BLOOM_COOK_REQUESTS"));
        let to = PathBuf::from(std::env::var("BLOOM_COOK_PACK").expect("BLOOM_COOK_PACK"));
        let all = "checked,robust,checked-zero,robust-zero".to_owned();
        let wanted = std::env::var("BLOOM_COOK_VARIANTS").unwrap_or(all);
        let variants: Vec<(Checks, bool)> = wanted
            .split(',')
            .map(|name| {
                let checks = Checks::ALL.into_iter().find(|c| name.starts_with(c.name()));
                (checks.unwrap_or_else(|| panic!("no variant {name}")), name.ends_with("-zero"))
            })
            .collect();
        let mut files: Vec<_> = std::fs::read_dir(&from)
            .unwrap()
            .map(|file| file.unwrap().path())
            .filter(|file| file.extension().is_some_and(|e| e == "request"))
            .collect();
        files.sort();
        let scratch = std::env::temp_dir().join(format!("bloom-pack-{}.spv", std::process::id()));
        let (mut modules, mut refused, mut bytes, mut asked) = (Vec::new(), Vec::new(), 0usize, 0);
        let mut known = 0;
        for file in &files {
            let written = std::fs::read(file).unwrap();
            let request =
                cooked::read(&written).unwrap_or_else(|| panic!("{}: not a request", file.display()));
            if request.tag != TAG {
                continue;
            }
            asked += 1;
            let text = cooked::hash(request.wgsl.as_bytes());
            let label = format!("{:?} {:?}", request.stage, request.entry);
            for (checks, zero) in &variants {
                let variant = variant_name(*checks, *zero);
                let (name, words) = match spirv(&request, *checks, *zero) {
                    Ok(cooked) => cooked,
                    Err(error) => {
                        let first = error.lines().next().unwrap_or_default();
                        refused.push(format!("naga: {label} {variant}: {first}"));
                        continue;
                    }
                };
                let raw: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
                std::fs::write(&scratch, &raw).unwrap();
                let judged = std::process::Command::new("spirv-val")
                    .args(["--target-env", "vulkan1.1"])
                    .arg(&scratch)
                    .output()
                    .expect("spirv-val");
                if !judged.status.success() {
                    let said = String::from_utf8_lossy(&judged.stderr);
                    let first = said.lines().next().unwrap_or("?");
                    // naga's stride on arrays of workgroup memory (wgpu issue 7696): wgpu runs
                    // such modules and so does this backend, which hides the rule's messages
                    // and counts them (`native/adapter.rs`). Kept, and counted here too.
                    if first.contains("VUID-StandaloneSpirv-None-10684") {
                        known += 1;
                    } else {
                        refused.push(format!("spirv-val: {label} {name} {variant}: {first}"));
                        continue;
                    }
                }
                bytes += raw.len();
                modules.push((request.key(text, &super::variant(*checks, *zero)), name, raw));
            }
        }
        let _ = std::fs::remove_file(&scratch);
        let run = std::env::var("BLOOM_COOK_ABOUT").expect("BLOOM_COOK_ABOUT: which run asked");
        let about = format!("{run}; {asked} requests, variants {wanted}");
        cooked::write_pack(&to, &about, TAG, &modules).unwrap();
        println!(
            "{} requests, variants {wanted}: {} modules, {:.1} MB, {} refused, {known} kept against VUID 10684 (naga, wgpu issue 7696); pack {}",
            asked,
            modules.len(),
            bytes as f64 / 1e6,
            refused.len(),
            to.display()
        );
        for line in &refused {
            println!("  {line}");
        }
        assert!(refused.is_empty(), "{} modules were refused", refused.len());
    }
}
