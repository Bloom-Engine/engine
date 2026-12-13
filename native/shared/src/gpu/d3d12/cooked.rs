//! Direct3D 12's part of the cooked shaders (`gpu/cooked.rs`): a request as DXIL, and the
//! offline step that makes a pack (`pack_requests`, a test run by hand, below).
//!
//! A request names its shader model in its own bytes (`cook::Own`), so the variant is part of
//! the request; the offline step cooks each request in every shader model asked for.

use super::cook::{self, Own, ShaderModel};
use crate::gpu::cooked::{self, Key, Request, Stage};

/// This backend's section of a pack: DXIL.
pub const TAG: [u8; 4] = *b"DXL1";

/// Raised by hand when something changes what a cooked module means without changing the
/// cooker's source or what naga writes: a new DXC, for one.
const EXTRA: u8 = 1;

/// A WGSL text with a bit of everything, written as HLSL once to see what this build's naga
/// writes.
const CANARY: &str = "
struct U { m: mat4x4<f32>, n: u32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var t: texture_2d<f32>;
@group(0) @binding(2) var s: sampler;
@group(0) @binding(3) var<storage, read_write> data: array<vec4<f32>>;
@group(1) @binding(0) var many: binding_array<texture_2d<f32>>;
@group(1) @binding(1) var c: sampler_comparison;
@group(1) @binding(2) var d: texture_depth_2d;
var<workgroup> kept: array<vec3<f32>, 8>;
override scale: f32 = 1.0;
struct V { @builtin(position) p: vec4<f32>, @location(0) uv: vec2<f32>, @location(1) w: f32 }
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) k: u32) -> V {
    var o: V;
    let x = f32(i & 1u);
    o.p = u.m * vec4<f32>(x, f32(i >> 1u), f32(k), 1.0);
    o.uv = vec2<f32>(x, scale);
    o.w = 1.0;
    return o;
}
@fragment fn fs(v: V) -> @location(0) vec4<f32> {
    var c0 = textureSample(t, s, v.uv) * textureSampleCompare(d, c, v.uv, 0.5);
    for (var k = 0u; k < u.n; k++) {
        c0 += textureLoad(many[k], vec2<i32>(0), 0);
    }
    return c0;
}
@compute @workgroup_size(8) fn cs(
    @builtin(local_invocation_index) l: u32,
    @builtin(global_invocation_id) g: vec3<u32>,
    @builtin(num_workgroups) n: vec3<u32>,
) {
    kept[l] = data[g.x].xyz;
    workgroupBarrier();
    data[g.x] = vec4<f32>(kept[(l + 1u) % 8u], scale * f32(n.x));
}";

/// The cooker's version, part of every key: a hash of `cook.rs` as compiled into this build
/// and of the HLSL this build's naga writes for `CANARY`. DXC's version is not in it: a game
/// that runs from a pack has no DXC to ask. It is in the pack's text (`pack_requests`), and
/// `EXTRA` is raised by hand when a pack must be cooked again for it.
fn cooker() -> &'static [u8; 17] {
    static COOKER: std::sync::OnceLock<[u8; 17]> = std::sync::OnceLock::new();
    COOKER.get_or_init(|| {
        let source = cooked::hash(include_bytes!("cook.rs"));
        let mut written = Vec::new();
        for (stage, entry) in [
            (naga::ShaderStage::Vertex, "vs"),
            (naga::ShaderStage::Fragment, "fs"),
            (naga::ShaderStage::Compute, "cs"),
        ] {
            let own = Own {
                fragment_inputs: (stage == naga::ShaderStage::Vertex).then(|| vec![0]),
                dynamic_uniforms: vec![(0, 0)],
                shader_model: ShaderModel::HIGHEST,
            };
            let constants = [("scale".to_owned(), 2.0)];
            match cook::hlsl(CANARY, stage, Some(entry), &constants, &[(1, 0, 4)], &own) {
                Ok((name, text)) => {
                    written.extend(name.as_bytes());
                    written.extend(text.as_bytes());
                }
                Err(error) => written.extend(error.as_bytes()),
            }
        }
        let canary = cooked::hash(&written);
        let mut bytes = [EXTRA; 17];
        let parts = [source[0] ^ canary[1], source[1] ^ canary[0]];
        for (at, part) in parts.iter().enumerate() {
            bytes[1 + 8 * at..9 + 8 * at].copy_from_slice(&part.to_le_bytes());
        }
        bytes
    })
}

fn stage_of(stage: Stage) -> naga::ShaderStage {
    match stage {
        Stage::Vertex => naga::ShaderStage::Vertex,
        Stage::Fragment => naga::ShaderStage::Fragment,
        Stage::Compute => naga::ShaderStage::Compute,
    }
}

/// As DXIL, and the entry point's name.
fn dxil(request: &Request<'_>, parsed: Parsed<'_>) -> Result<(String, Vec<u8>), String> {
    let own = Own::read(&request.own).ok_or("a request of another kind")?;
    cook::cook_entry(
        request.wgsl,
        parsed,
        stage_of(request.stage),
        request.entry,
        &request.constants,
        &request.arrays,
        &own,
    )
}

/// The request's WGSL as `cook::parse` reads it, if the caller has it.
pub type Parsed<'a> = Option<(&'a naga::Module, &'a naga::valid::ModuleInfo)>;

/// The module for a request: from the pack if there is one, else cooked now (from `parsed`,
/// if given, without reading the WGSL again).
pub fn module(
    request: &Request<'_>,
    text: Key,
    parsed: Parsed<'_>,
) -> Result<(String, Vec<u8>), String> {
    let own = Own::read(&request.own).ok_or("a request of another kind")?;
    // The shader model is in the request's own bytes; the variant is the cooker's version.
    let name = own.shader_model.name();
    match cooked::find(request, text, cooker(), &name, cooker())? {
        Some(found) => Ok(found),
        None => dxil(request, parsed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// The canary is written: a cooker whose canary fails would still have a version, a
    /// useless one.
    #[test]
    fn the_canary_is_written() {
        for (stage, entry) in [
            (naga::ShaderStage::Vertex, "vs"),
            (naga::ShaderStage::Fragment, "fs"),
            (naga::ShaderStage::Compute, "cs"),
        ] {
            let own = Own {
                fragment_inputs: (stage == naga::ShaderStage::Vertex).then(|| vec![0]),
                dynamic_uniforms: vec![(0, 0)],
                shader_model: ShaderModel::HIGHEST,
            };
            let constants = [("scale".to_owned(), 2.0)];
            cook::hlsl(CANARY, stage, Some(entry), &constants, &[(1, 0, 4)], &own)
                .unwrap_or_else(|error| panic!("{entry}: {error}"));
        }
        println!("cooker {:02x?}", cooker());
    }

    /// The canary cooks to DXIL in both models a pack is made in by default (needs DXC).
    #[test]
    #[ignore = "needs DXC"]
    fn the_canary_cooks() {
        for model in [ShaderModel::LOWEST, ShaderModel::HIGHEST] {
            for (stage, entry) in [
                (naga::ShaderStage::Vertex, "vs"),
                (naga::ShaderStage::Fragment, "fs"),
                (naga::ShaderStage::Compute, "cs"),
            ] {
                let own = Own {
                    fragment_inputs: (stage == naga::ShaderStage::Vertex).then(|| vec![0]),
                    dynamic_uniforms: vec![(0, 0)],
                    shader_model: model,
                };
                let constants = [("scale".to_owned(), 2.0)];
                cook::cook_entry(
                    CANARY,
                    None,
                    stage,
                    Some(entry),
                    &constants,
                    &[(1, 0, 4)],
                    &own,
                )
                .unwrap_or_else(|error| panic!("{entry} {model:?}: {error}"));
            }
        }
    }

    /// Cooks the requests of a folder (`BLOOM_COOK_RECORD` of a run wrote it) in every shader
    /// model asked for and writes the pack. DXC validates and signs every module; one it
    /// refuses is named, left out, and fails the test.
    ///
    /// `BLOOM_COOK_REQUESTS=<folder> BLOOM_COOK_PACK=<file> BLOOM_COOK_ABOUT="<which run asked: no names of people, computers or folders, it ships>" [BLOOM_COOK_MODELS=0,8]
    /// cargo test --release --features d3d12-backend --lib d3d12::cooked::tests::pack_requests -- --ignored --nocapture`
    #[test]
    #[ignore = "needs BLOOM_COOK_REQUESTS, BLOOM_COOK_PACK and DXC"]
    fn pack_requests() {
        let from =
            PathBuf::from(std::env::var("BLOOM_COOK_REQUESTS").expect("BLOOM_COOK_REQUESTS"));
        let to = PathBuf::from(std::env::var("BLOOM_COOK_PACK").expect("BLOOM_COOK_PACK"));
        let models: Vec<ShaderModel> = std::env::var("BLOOM_COOK_MODELS")
            .unwrap_or_else(|_| format!("{},{}", ShaderModel::LOWEST.0, ShaderModel::HIGHEST.0))
            .split(',')
            .map(|m| ShaderModel(m.trim().parse().expect("a minor number of 6.x")))
            .collect();
        let mut files: Vec<_> = std::fs::read_dir(&from)
            .unwrap()
            .map(|file| file.unwrap().path())
            .filter(|file| file.extension().is_some_and(|e| e == "request"))
            .collect();
        files.sort();
        let (mut modules, mut refused, mut bytes, mut asked) = (Vec::new(), Vec::new(), 0, 0);
        // Two runs may ask for the same module: it is cooked once.
        let mut seen = std::collections::HashSet::new();
        for file in &files {
            let written = std::fs::read(file).unwrap();
            let request = cooked::read(&written)
                .unwrap_or_else(|| panic!("{}: not a request", file.display()));
            if request.tag != TAG {
                continue;
            }
            asked += 1;
            let text = cooked::hash(request.wgsl.as_bytes());
            let mut own = Own::read(&request.own).expect("a Direct3D 12 request");
            for model in &models {
                own.shader_model = *model;
                let request = Request {
                    own: own.bytes(),
                    constants: request.constants.clone(),
                    arrays: request.arrays.clone(),
                    ..request
                };
                if !seen.insert((request.key(text, cooker()), model.name())) {
                    continue;
                }
                let label = format!("{:?} {:?} {}", request.stage, request.entry, model.name());
                match dxil(&request, None) {
                    Ok((name, dxil)) => {
                        bytes += dxil.len();
                        modules.push((request.key(text, cooker()), name, dxil));
                    }
                    Err(error) => {
                        let first = error.lines().next().unwrap_or_default();
                        refused.push(format!("{label}: {first}"));
                    }
                }
            }
        }
        let run = std::env::var("BLOOM_COOK_ABOUT").expect("BLOOM_COOK_ABOUT: which run asked");
        let (major, minor) = cook::version().expect("DXC");
        let names: Vec<String> = models.iter().map(|m| m.name()).collect();
        let about = format!(
            "{run}; {asked} requests, {}, DXC {major}.{minor}",
            names.join(" ")
        );
        cooked::write_pack(&to, &about, TAG, cooker(), &names, &modules).unwrap();
        println!(
            "{asked} requests: {} modules, {:.1} MB, {} refused; pack {}",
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
