//! WGSL to SPIR-V, done before the game runs (feature `shader-cook`).
//!
//! The options are the ones wgpu's Vulkan backend hands to naga
//! (wgpu-hal `vulkan/adapter.rs`), so a cooked shader is the code wgpu would
//! have run. Where wgpu decides by device, the cooker makes a variant:
//!
//! - `Checks::InShader`: buffer and image accesses are clamped in the shader.
//!   wgpu does this on a device without robustBufferAccess2 or
//!   robustImageAccess.
//! - `Checks::ByDevice`: they are not, and the device's robust access is relied
//!   on, as wgpu does when the device has it.
//!
//! What differs from wgpu, and why:
//!
//! - One SPIR-V version, 1.3 (Vulkan 1.1). wgpu takes 1.0, 1.3, 1.5 or 1.6 by
//!   the device's Vulkan version.
//! - Bindings keep the numbers the WGSL gives them. wgpu renumbers them 0, 1,
//!   2... in the order of the bind group layout, which is not known here; the
//!   backend's layouts use the WGSL's numbers instead.
//! - Workgroup memory is zeroed by assignments in the shader. wgpu lets the
//!   driver do it where Vulkan 1.3 or the extension allows.
//! - No names on varyings (`LABEL_VARYINGS`): wgpu writes them except on
//!   Qualcomm, and they are names only.
//! - One module per entry point, as wgpu compiles one per pipeline stage.
//!
//! A WGSL `override` gets its value when the pipeline is made. The cooker makes
//! a module for each value of every `bool` override; any other override keeps
//! the value the WGSL gives it.

use naga::back::spv;
use naga::proc::{BoundsCheckPolicies, BoundsCheckPolicy};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Checks {
    InShader,
    ByDevice,
}

impl Checks {
    pub const ALL: [Self; 2] = [Self::InShader, Self::ByDevice];

    pub fn name(self) -> &'static str {
        match self {
            Self::InShader => "checked",
            Self::ByDevice => "robust",
        }
    }
}

pub struct Cooked {
    pub entry_point: String,
    pub stage: naga::ShaderStage,
    pub checks: Checks,
    /// The value each `bool` override was cooked with, in the WGSL's order.
    pub overrides: Vec<(String, bool)>,
    pub words: Vec<u32>,
}

/// Every entry point of `wgsl`, in every variant. `array_size` is the length
/// given to binding arrays the WGSL leaves unsized (wgpu takes it from the
/// bind group layout); `None` leaves them unsized.
pub fn cook(wgsl: &str, array_size: Option<u32>) -> Result<Vec<Cooked>, String> {
    let module = naga::front::wgsl::parse_str(wgsl).map_err(|error| error.emit_to_string(wgsl))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|error| error.emit_to_string(wgsl))?;

    let binding_map = binding_map(&module, &|_, _| array_size);

    let switches: Vec<String> = module
        .overrides
        .iter()
        .filter(|(_, o)| module.types[o.ty].inner == naga::TypeInner::Scalar(naga::Scalar::BOOL))
        .filter_map(|(_, o)| o.name.clone())
        .collect();

    let mut cooked = Vec::new();
    for (checks, choice) in Checks::ALL
        .into_iter()
        .flat_map(|checks| (0..1u32 << switches.len()).map(move |choice| (checks, choice)))
    {
        let overrides: Vec<(String, bool)> = switches
            .iter()
            .enumerate()
            .map(|(bit, name)| (name.clone(), choice >> bit & 1 == 1))
            .collect();
        let mut constants = naga::back::PipelineConstants::default();
        for (name, value) in &overrides {
            constants.insert(name.clone(), f64::from(u8::from(*value)));
        }
        let options = options(binding_map.clone(), checks, true);
        for entry in &module.entry_points {
            let pipeline = spv::PipelineOptions {
                shader_stage: entry.stage,
                entry_point: entry.name.clone(),
            };
            let (module, info) = naga::back::pipeline_constants::process_overrides(
                &module,
                &info,
                Some((entry.stage, &entry.name)),
                &constants,
            )
            .map_err(|error| format!("{}: {error}", entry.name))?;
            let words = spv::write_vec(&module, &info, &options, Some(&pipeline))
                .map_err(|error| format!("{}: {error}", entry.name))?;
            cooked.push(Cooked {
                entry_point: entry.name.clone(),
                stage: entry.stage,
                checks,
                overrides: overrides.clone(),
                words,
            });
        }
    }
    Ok(cooked)
}

/// Where each binding goes: where the WGSL says.
fn binding_map(
    module: &naga::Module,
    array_size: &dyn Fn(u32, u32) -> Option<u32>,
) -> spv::BindingMap {
    let mut binding_map = spv::BindingMap::default();
    for (_, global) in module.global_variables.iter() {
        if let Some(binding) = global.binding {
            let unsized_array = matches!(
                module.types[global.ty].inner,
                naga::TypeInner::BindingArray {
                    size: naga::ArraySize::Dynamic,
                    ..
                }
            );
            binding_map.insert(
                binding,
                spv::BindingInfo {
                    descriptor_set: binding.group,
                    binding: binding.binding,
                    binding_array_size: match unsized_array {
                        true => array_size(binding.group, binding.binding),
                        false => None,
                    },
                },
            );
        }
    }
    binding_map
}

fn options(
    binding_map: spv::BindingMap,
    checks: Checks,
    zero_workgroup_memory: bool,
) -> spv::Options<'static> {
    let access = match checks {
        Checks::InShader => BoundsCheckPolicy::Restrict,
        Checks::ByDevice => BoundsCheckPolicy::Unchecked,
    };
    spv::Options {
        lang_version: (1, 3),
        flags: spv::WriterFlags::FORCE_POINT_SIZE,
        capabilities: None,
        bounds_check_policies: BoundsCheckPolicies {
            index: BoundsCheckPolicy::Restrict,
            buffer: access,
            image_load: access,
            binding_array: BoundsCheckPolicy::Unchecked,
        },
        zero_initialize_workgroup_memory: if zero_workgroup_memory {
            spv::ZeroInitializeWorkgroupMemoryMode::Polyfill
        } else {
            spv::ZeroInitializeWorkgroupMemoryMode::None
        },
        force_loop_bounding: true,
        ray_query_initialization_tracking: true,
        use_storage_input_output_16: false,
        fake_missing_bindings: false,
        binding_map,
        debug_info: None,
        task_dispatch_limits: None,
        mesh_shader_primitive_indices_clamp: true,
    }
}

/// One entry point of `wgsl` with a pipeline's constants: what a pipeline made while the
/// program runs needs. Only the hybrid of tests makes pipelines so; a game loads what `cook`
/// made. `entry_point` may be left out if the stage has one. `zero_workgroup_memory` off is for
/// MoltenVK, which cannot translate the zeroing (`docs/vulkan-backend-known-issues.md`).
/// `array_size` says, by group and binding, how long an array without a length is: what the
/// pipeline's layout has there.
pub fn cook_entry(
    wgsl: &str,
    stage: naga::ShaderStage,
    entry_point: Option<&str>,
    constants: &[(String, f64)],
    checks: Checks,
    zero_workgroup_memory: bool,
    array_size: &dyn Fn(u32, u32) -> Option<u32>,
) -> Result<(String, Vec<u32>), String> {
    let module = naga::front::wgsl::parse_str(wgsl).map_err(|error| error.emit_to_string(wgsl))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|error| error.emit_to_string(wgsl))?;
    let mut of_stage = module
        .entry_points
        .iter()
        .filter(|entry| entry.stage == stage);
    let name = match entry_point {
        Some(name) => name.to_owned(),
        None => of_stage
            .next()
            .ok_or("no entry point of the stage")?
            .name
            .clone(),
    };
    let options = options(
        binding_map(&module, array_size),
        checks,
        zero_workgroup_memory,
    );
    let pipeline = spv::PipelineOptions {
        shader_stage: stage,
        entry_point: name.clone(),
    };
    let constants: naga::back::PipelineConstants = constants
        .iter()
        .map(|(name, value)| (name.clone(), *value))
        .collect();
    let (module, info) = naga::back::pipeline_constants::process_overrides(
        &module,
        &info,
        Some((stage, &name)),
        &constants,
    )
    .map_err(|error| format!("{name}: {error}"))?;
    let words = spv::write_vec(&module, &info, &options, Some(&pipeline))
        .map_err(|error| format!("{name}: {error}"))?;
    Ok((name, words))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    /// Cooks a folder of WGSL texts (`BLOOM_WGSL_DUMP_DIR` of a test run writes one) and has
    /// spirv-val judge every module.
    ///
    /// `BLOOM_COOK_IN=<folder> BLOOM_COOK_OUT=<folder> [BLOOM_COOK_ARRAY_SIZE=<n>]
    /// cargo test --release --features shader-cook --lib cook_a_folder -- --ignored --nocapture`
    #[test]
    #[ignore = "needs BLOOM_COOK_IN, BLOOM_COOK_OUT and spirv-val"]
    fn cook_a_folder() {
        let from = PathBuf::from(std::env::var("BLOOM_COOK_IN").expect("BLOOM_COOK_IN"));
        let to = PathBuf::from(std::env::var("BLOOM_COOK_OUT").expect("BLOOM_COOK_OUT"));
        let array_size = std::env::var("BLOOM_COOK_ARRAY_SIZE")
            .ok()
            .map(|n| n.parse().unwrap());
        std::fs::create_dir_all(&to).unwrap();
        let mut files: Vec<_> = std::fs::read_dir(&from)
            .unwrap()
            .map(|file| file.unwrap().path())
            .filter(|file| file.extension().is_some_and(|e| e == "wgsl"))
            .collect();
        files.sort();

        let (mut texts, mut modules, mut bytes) = (0, 0, [0usize; 2]);
        let mut stages: BTreeMap<String, usize> = BTreeMap::new();
        let mut failures: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for file in &files {
            let name = file.file_stem().unwrap().to_string_lossy().into_owned();
            let wgsl = std::fs::read_to_string(file).unwrap();
            let cooked = match cook(&wgsl, array_size) {
                Ok(cooked) => cooked,
                Err(error) => {
                    let first = error.lines().next().unwrap_or_default().to_string();
                    failures
                        .entry(format!("naga: {first}"))
                        .or_default()
                        .push(name);
                    continue;
                }
            };
            texts += 1;
            for entry in cooked {
                let mut variant = entry.checks.name().to_string();
                for (switch, value) in &entry.overrides {
                    variant += &format!(".{switch}={}", u8::from(*value));
                }
                let out = to.join(format!("{name}.{}.{variant}.spv", entry.entry_point));
                let raw: Vec<u8> = entry
                    .words
                    .iter()
                    .flat_map(|word| word.to_le_bytes())
                    .collect();
                std::fs::write(&out, &raw).unwrap();
                modules += 1;
                bytes[entry.checks as usize] += raw.len();
                if entry.checks == Checks::InShader && entry.overrides.iter().all(|(_, on)| *on) {
                    *stages.entry(format!("{:?}", entry.stage)).or_default() += 1;
                }
                let judged = std::process::Command::new("spirv-val")
                    .args(["--target-env", "vulkan1.1"])
                    .arg(&out)
                    .output()
                    .expect("spirv-val");
                if !judged.status.success() {
                    let text = String::from_utf8_lossy(&judged.stderr);
                    let rule = text
                        .split('[')
                        .nth(1)
                        .and_then(|rest| rest.split(']').next());
                    let what = rule
                        .unwrap_or(text.lines().next().unwrap_or("?"))
                        .to_string();
                    failures
                        .entry(format!("spirv-val: {what}"))
                        .or_default()
                        .push(format!("{name}.{}.{variant}", entry.entry_point));
                }
            }
        }
        println!(
            "cooked {texts} of {} texts into {modules} modules; entry points {stages:?}; \
             bytes checked {} robust {}",
            files.len(),
            bytes[0],
            bytes[1]
        );
        for (what, names) in &failures {
            let shown: Vec<_> = names.iter().take(4).cloned().collect();
            println!("FAILED {what}: {} ({})", names.len(), shown.join(", "));
        }
    }
}
