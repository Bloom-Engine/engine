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
//! - One SPIR-V version, 1.3 (Vulkan 1.1), and 1.4 for a module with ray
//!   queries (`VK_KHR_ray_query` comes with `VK_KHR_spirv_1_4`, `rays.rs`).
//!   wgpu takes 1.0, 1.3, 1.5 or 1.6 by the device's Vulkan version.
//! - Bindings keep the numbers the WGSL gives them. wgpu renumbers them 0, 1,
//!   2... in the order of the bind group layout, which is not known here; the
//!   backend's layouts use the WGSL's numbers instead.
//! - `Zeroing`: workgroup memory is zeroed by assignments in the shader
//!   (`Polyfill`), by the driver where the device has
//!   `VK_KHR_zero_initialize_workgroup_memory` (`ByDevice`, as wgpu does), or
//!   not at all (`None`: MoltenVK, which cannot translate the assignments).
//!   The assignments cost: `probe_temporal` took 0.27 ms on a Radeon 760M
//!   (RADV) with them and 0.10 ms with the driver's zeroing.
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

/// Who zeroes workgroup memory, as WGSL wants it zeroed. The numbers are part of a pack's keys.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Zeroing {
    /// Nobody: for MoltenVK only, which cannot translate the shader's assignments.
    None = 0,
    /// Assignments at the top of the shader, and a barrier.
    Polyfill = 1,
    /// The driver: the device has `shaderZeroInitializeWorkgroupMemory` on.
    ByDevice = 2,
}

impl Zeroing {
    /// As a variant's name ends: "", "-zero", "-zero-device".
    pub fn suffix(self) -> &'static str {
        match self {
            Self::None => "",
            Self::Polyfill => "-zero",
            Self::ByDevice => "-zero-device",
        }
    }

    fn mode(self) -> spv::ZeroInitializeWorkgroupMemoryMode {
        match self {
            Self::None => spv::ZeroInitializeWorkgroupMemoryMode::None,
            Self::Polyfill => spv::ZeroInitializeWorkgroupMemoryMode::Polyfill,
            Self::ByDevice => spv::ZeroInitializeWorkgroupMemoryMode::Native,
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
        let options = options(&module, binding_map.clone(), checks, Zeroing::Polyfill);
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

/// Gives each binding array without a length the length the layout has for it, so a clamp of
/// its indices has a bound: SPIR-V cannot ask an unsized binding array for its length (naga:
/// "bad SPIR-V wrapper struct inference"). For the array checks only.
fn size_binding_arrays(
    module: &mut naga::Module,
    array_size: &dyn Fn(u32, u32) -> Option<u32>,
) -> Result<(), String> {
    let mut lengths: Vec<(naga::Handle<naga::Type>, u32)> = Vec::new();
    for (_, global) in module.global_variables.iter() {
        let (
            Some(binding),
            naga::TypeInner::BindingArray {
                size: naga::ArraySize::Dynamic,
                ..
            },
        ) = (global.binding, &module.types[global.ty].inner)
        else {
            continue;
        };
        let length = array_size(binding.group, binding.binding).ok_or_else(|| {
            format!(
                "array checks: no length for the binding array at {}/{}",
                binding.group, binding.binding
            )
        })?;
        match lengths.iter().find(|(ty, _)| *ty == global.ty) {
            Some((_, other)) if *other != length => {
                return Err(format!(
                    "array checks: one binding-array type with lengths {other} and {length}"
                ));
            }
            Some(_) => {}
            None => lengths.push((global.ty, length)),
        }
    }
    for (ty, length) in lengths {
        let naga::TypeInner::BindingArray { base, .. } = module.types[ty].inner else {
            unreachable!("collected as a binding array");
        };
        let size =
            std::num::NonZeroU32::new(length).ok_or("array checks: a binding array of length 0")?;
        let sized = naga::Type {
            name: module.types[ty].name.clone(),
            inner: naga::TypeInner::BindingArray {
                base,
                size: naga::ArraySize::Constant(size),
            },
        };
        if module.types.get(&sized).is_some() {
            return Err(format!("array checks: the module already has a binding array of length {length} of that type"));
        }
        module.types.replace(ty, sized);
    }
    Ok(())
}

/// Indices into binding arrays: unchecked, as wgpu has them, unless
/// `BLOOM_COOK_ARRAY_CHECKS=checked` clamps them, to find whether a crash is an index past an
/// array's end. Evidence only: for shaders cooked while the program runs (no pack), as the tests
/// have them; a pack keeps what it was cooked with.
fn array_checks() -> BoundsCheckPolicy {
    if std::env::var("BLOOM_COOK_ARRAY_CHECKS").as_deref() != Ok("checked") {
        return BoundsCheckPolicy::Unchecked;
    }
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| eprintln!("bloom vulkan: binding-array indices clamped in shaders"));
    BoundsCheckPolicy::Restrict
}

/// Whether `module` traces rays: SPIR-V 1.4 for it.
fn traces(module: &naga::Module) -> bool {
    module.types.iter().any(|(_, ty)| {
        matches!(
            ty.inner,
            naga::TypeInner::RayQuery { .. } | naga::TypeInner::AccelerationStructure { .. }
        )
    })
}

fn options(
    module: &naga::Module,
    binding_map: spv::BindingMap,
    checks: Checks,
    zeroing: Zeroing,
) -> spv::Options<'static> {
    let access = match checks {
        Checks::InShader => BoundsCheckPolicy::Restrict,
        Checks::ByDevice => BoundsCheckPolicy::Unchecked,
    };
    spv::Options {
        lang_version: if traces(module) { (1, 4) } else { (1, 3) },
        flags: spv::WriterFlags::FORCE_POINT_SIZE,
        capabilities: None,
        bounds_check_policies: BoundsCheckPolicies {
            index: BoundsCheckPolicy::Restrict,
            buffer: access,
            image_load: access,
            binding_array: array_checks(),
        },
        zero_initialize_workgroup_memory: zeroing.mode(),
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
/// made. `entry_point` may be left out if the stage has one. `zeroing` is what the device
/// allows (`Zeroing`).
/// `array_size` says, by group and binding, how long an array without a length is: what the
/// pipeline's layout has there.
pub fn cook_entry(
    wgsl: &str,
    stage: naga::ShaderStage,
    entry_point: Option<&str>,
    constants: &[(String, f64)],
    checks: Checks,
    zeroing: Zeroing,
    array_size: &dyn Fn(u32, u32) -> Option<u32>,
) -> Result<(String, Vec<u32>), String> {
    let mut module =
        naga::front::wgsl::parse_str(wgsl).map_err(|error| error.emit_to_string(wgsl))?;
    if array_checks() != BoundsCheckPolicy::Unchecked {
        size_binding_arrays(&mut module, array_size)?;
    }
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
    let options = options(&module, binding_map(&module, array_size), checks, zeroing);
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
