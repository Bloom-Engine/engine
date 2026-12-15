//! Vulkan's part of the cooked shaders (`gpu/cooked.rs`): a request as SPIR-V, the variants a
//! Vulkan device may want, and the offline step that makes a pack (`pack_requests`, a test
//! run by hand, below).
//!
//! The variants are those of `cook.rs`: bounds checked in the shader or by the device, and
//! workgroup memory zeroed by the shader, by the driver, or not (MoltenVK cannot translate the
//! shader's zeroing).

use super::cook::{self, Checks, Zeroing};
use crate::gpu::cooked::{self, Key, Request, Stage};

/// This backend's section of a pack: SPIR-V for Vulkan 1.1.
pub const TAG: [u8; 4] = *b"SPV1";

/// Raised by hand as an extra, when something changes what a cooked module means without
/// changing the cooker's source or what naga writes.
const EXTRA: u8 = 1;

/// A WGSL text with a bit of everything, cooked once in every variant to see what the naga
/// of this build writes.
const CANARY: &str = "
struct U { m: mat4x4<f32>, n: u32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var t: texture_2d<f32>;
@group(0) @binding(2) var s: sampler;
@group(0) @binding(3) var<storage, read_write> data: array<vec4<f32>>;
@group(1) @binding(0) var many: binding_array<texture_2d<f32>>;
var<workgroup> kept: array<vec3<f32>, 8>;
override scale: f32 = 1.0;
struct V { @builtin(position) p: vec4<f32>, @location(0) uv: vec2<f32> }
@vertex fn vs(@builtin(vertex_index) i: u32) -> V {
    var o: V;
    let x = f32(i & 1u);
    o.p = u.m * vec4<f32>(x, f32(i >> 1u), 0.0, 1.0);
    o.uv = vec2<f32>(x, scale);
    return o;
}
@fragment fn fs(v: V) -> @location(0) vec4<f32> {
    var c = textureSample(t, s, v.uv);
    for (var k = 0u; k < u.n; k++) {
        c += textureLoad(many[k], vec2<i32>(0), 0);
    }
    return c;
}
@compute @workgroup_size(8) fn cs(
    @builtin(local_invocation_index) l: u32,
    @builtin(global_invocation_id) g: vec3<u32>,
) {
    kept[l] = data[g.x].xyz;
    workgroupBarrier();
    data[g.x] = vec4<f32>(kept[(l + 1u) % 8u], scale);
}";

/// The cooker's version, part of every key, so that a pack made by another cooker misses
/// and is never taken for a current one. Nobody has to remember to raise it: it is a hash
/// of the cooker's source with its options (`cook.rs`, as compiled into this build) and of
/// what this build's naga writes for `CANARY` in every variant. The version of naga in
/// Cargo.lock is not read: the lock that counts is the app crate's, which this crate cannot
/// name, and the canary asks naga itself. A change of naga that leaves the canary's modules
/// as they were would not be seen; `EXTRA` is for that.
fn cooker() -> &'static [u8; 33] {
    static COOKER: std::sync::OnceLock<[u8; 33]> = std::sync::OnceLock::new();
    COOKER.get_or_init(|| {
        let source = cooked::hash(include_bytes!("cook.rs"));
        let mut written = Vec::new();
        let stages = [
            (naga::ShaderStage::Vertex, "vs"),
            (naga::ShaderStage::Fragment, "fs"),
            (naga::ShaderStage::Compute, "cs"),
        ];
        for (checks, zero) in VARIANTS {
            for (stage, entry) in stages {
                let constants = [("scale".to_owned(), 2.0)];
                let size = |_, _| Some(4);
                match cook::cook_entry(CANARY, stage, Some(entry), &constants, checks, zero, &size)
                {
                    Ok((_, words)) => written.extend(words.iter().flat_map(|w| w.to_le_bytes())),
                    // Still the same on every run of this build.
                    Err(error) => written.extend(error.as_bytes()),
                }
            }
        }
        let canary = cooked::hash(&written);
        let mut bytes = [EXTRA; 33];
        for (at, part) in source.iter().chain(&canary).enumerate() {
            bytes[1 + 8 * at..9 + 8 * at].copy_from_slice(&part.to_le_bytes());
        }
        bytes
    })
}

/// Every variant a Vulkan device may want.
const VARIANTS: [(Checks, Zeroing); 6] = [
    (Checks::InShader, Zeroing::None),
    (Checks::ByDevice, Zeroing::None),
    (Checks::InShader, Zeroing::Polyfill),
    (Checks::ByDevice, Zeroing::Polyfill),
    (Checks::InShader, Zeroing::ByDevice),
    (Checks::ByDevice, Zeroing::ByDevice),
];

fn variant(checks: Checks, zero: Zeroing) -> Vec<u8> {
    let mut bytes = vec![checks as u8, zero as u8];
    bytes.extend(cooker());
    bytes
}

fn variant_name(checks: Checks, zero: Zeroing) -> String {
    format!("{}{}", checks.name(), zero.suffix())
}

/// As SPIR-V, and the entry point's name.
fn spirv(
    request: &Request<'_>,
    checks: Checks,
    zero: Zeroing,
) -> Result<(String, Vec<u32>), String> {
    let array_size = |group: u32, binding: u32| {
        let found = request
            .arrays
            .iter()
            .find(|(g, b, _)| (*g, *b) == (group, binding));
        found.map(|(_, _, length)| *length)
    };
    let stage = match request.stage {
        Stage::Vertex => naga::ShaderStage::Vertex,
        Stage::Fragment => naga::ShaderStage::Fragment,
        Stage::Compute => naga::ShaderStage::Compute,
    };
    let (wgsl, entry) = (request.wgsl, request.entry);
    cook::cook_entry(
        wgsl,
        stage,
        entry,
        &request.constants,
        checks,
        zero,
        &array_size,
    )
}

/// The module for a request: from the pack if there is one, else cooked now.
pub fn module(
    request: &Request<'_>,
    text: Key,
    checks: Checks,
    zero: Zeroing,
) -> Result<(String, Vec<u32>), String> {
    let name = variant_name(checks, zero);
    match cooked::find(request, text, &variant(checks, zero), &name, cooker())? {
        Some((entry, bytes)) => {
            let words = bytes.chunks_exact(4);
            let words = words.map(|word| u32::from_le_bytes(word.try_into().expect("four")));
            Ok((entry, words.collect()))
        }
        None => spirv(request, checks, zero),
    }
}

/// Cooks the Vulkan requests among `requests` in the variants `wanted` names (comma-separated;
/// all of them if `None`), has spirv-val judge every module, and makes the pack
/// (`gpu::cook::pack`). A module spirv-val refuses is left out and named; but see 10684.
pub fn pack(
    requests: &[crate::gpu::cook::ShaderRequest],
    wanted: Option<&str>,
    run: &str,
) -> Result<(Vec<u8>, crate::gpu::cook::PackSummary), crate::gpu::cook::CookError> {
    use crate::gpu::cook::{CookError, PackSummary};
    let all = VARIANTS
        .map(|(checks, zero)| variant_name(checks, zero))
        .join(",");
    let wanted = wanted.map_or(all, str::to_owned);
    let mut variants: Vec<(Checks, Zeroing)> = Vec::new();
    for name in wanted.split(',') {
        let found = VARIANTS
            .into_iter()
            .find(|(c, z)| variant_name(*c, *z) == name);
        variants.push(found.ok_or_else(|| CookError::Unknown(format!("no variant {name}")))?);
    }
    let scratch = std::env::temp_dir().join(format!("bloom-pack-{}.spv", std::process::id()));
    let (mut modules, mut refused, mut bytes, mut asked) = (Vec::new(), Vec::new(), 0usize, 0);
    let mut known = 0;
    for request in requests {
        let request = request.read();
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
            std::fs::write(&scratch, &raw)
                .map_err(|error| CookError::Io(format!("{}: {error}", scratch.display())))?;
            let judged = std::process::Command::new("spirv-val")
                .args(["--target-env", "vulkan1.1"])
                .arg(&scratch)
                .output();
            let judged = match judged {
                Ok(judged) => judged,
                Err(error) => {
                    let _ = std::fs::remove_file(&scratch);
                    let error = error.to_string();
                    return Err(CookError::Tool {
                        tool: "spirv-val".into(),
                        error,
                    });
                }
            };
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
            modules.push((request.key(text, &variant(*checks, *zero)), name, raw));
        }
    }
    let _ = std::fs::remove_file(&scratch);
    let about = format!("{run}; {asked} requests, variants {wanted}");
    let names: Vec<String> = variants.iter().map(|(c, z)| variant_name(*c, *z)).collect();
    let pack = cooked::pack_bytes(&about, TAG, cooker(), &names, &modules);
    let said = format!(
        "{} requests, variants {wanted}: {} modules, {:.1} MB, {} refused, {known} kept against VUID 10684 (naga, wgpu issue 7696)",
        asked,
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

    /// The canary cooks: a cooker whose canary fails would still have a version, a useless one.
    #[test]
    fn the_canary_cooks_in_every_variant() {
        for (checks, zero) in VARIANTS {
            for (stage, entry) in [
                (naga::ShaderStage::Vertex, "vs"),
                (naga::ShaderStage::Fragment, "fs"),
                (naga::ShaderStage::Compute, "cs"),
            ] {
                let constants = [("scale".to_owned(), 2.0)];
                let size = |_, _| Some(4);
                cook::cook_entry(CANARY, stage, Some(entry), &constants, checks, zero, &size)
                    .unwrap_or_else(|error| panic!("{entry} {checks:?} {zero:?}: {error}"));
            }
        }
        assert_ne!(
            variant(Checks::InShader, Zeroing::None),
            variant(Checks::InShader, Zeroing::Polyfill)
        );
        assert_ne!(
            variant(Checks::InShader, Zeroing::Polyfill),
            variant(Checks::InShader, Zeroing::ByDevice)
        );
        println!("cooker {:02x?}", cooker());
    }

    /// Cooks the requests of a folder (`BLOOM_COOK_RECORD` of a run wrote it) with
    /// `gpu::cook::pack`, as `bloom-cook shaders --target vulkan` does:
    ///
    /// `BLOOM_COOK_REQUESTS=<folder> BLOOM_COOK_PACK=<file> BLOOM_COOK_ABOUT="<which run asked: no names of people, computers or folders, it ships>" [BLOOM_COOK_VARIANTS=checked,robust,checked-zero,robust-zero,checked-zero-device,robust-zero-device]
    /// cargo test --release --features vulkan-backend --lib pack_requests -- --ignored --nocapture`
    #[test]
    #[ignore = "needs BLOOM_COOK_REQUESTS, BLOOM_COOK_PACK and spirv-val"]
    fn pack_requests() {
        let from =
            PathBuf::from(std::env::var("BLOOM_COOK_REQUESTS").expect("BLOOM_COOK_REQUESTS"));
        let to = PathBuf::from(std::env::var("BLOOM_COOK_PACK").expect("BLOOM_COOK_PACK"));
        let run = std::env::var("BLOOM_COOK_ABOUT").expect("BLOOM_COOK_ABOUT: which run asked");
        let target = crate::gpu::cook::CookTarget::Vulkan {
            variants: std::env::var("BLOOM_COOK_VARIANTS").ok(),
        };
        let requests = crate::gpu::cook::requests_in(&[from]).unwrap();
        let mut out = std::fs::File::create(&to).unwrap();
        let summary = crate::gpu::cook::pack(&target, &requests, &run, &mut out).unwrap();
        println!("{}; pack {}", summary.said, to.display());
        for line in &summary.refused {
            println!("  {line}");
        }
        let refused = summary.refused.len();
        assert!(refused == 0, "{refused} modules were refused");
    }
}
