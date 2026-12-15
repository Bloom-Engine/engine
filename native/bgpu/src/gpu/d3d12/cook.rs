//! WGSL to HLSL (naga's `hlsl-out`) to DXIL (DXC), done before the game runs (features
//! `d3d12-cook`, `d3d12-backend`).
//!
//! **DXC, not FXC.** FXC writes shader model 5.1 at most: no wave operations, no ray queries
//! (6.5), no 16-bit types, and it is frozen; it also fails on loops it cannot unroll where
//! DXC does not (`textureSample` in a loop, X3511). DXC writes DXIL for 6.0 and later and is
//! what wgpu's Direct3D 12 backend uses on Windows today (`native/windows`, `DynamicDxc`).
//! A game ships neither compiler: it ships the DXIL in the pack (`cooked.rs`). DXC is only
//! needed where shaders are cooked, by `bloom-cook` and in a run that misses the pack. It is
//! loaded from `dxcompiler.dll`, with `dxil.dll` beside it to sign the DXIL; both come with
//! the Windows SDK and with DXC's own releases, whose licence lets them be redistributed.
//! The hosted CI's FXC lane is wgpu's and stays as it is.
//!
//! The options are the ones wgpu's Direct3D 12 backend gives naga and DXC (wgpu-hal
//! `dx12/device.rs` `create_pipeline_layout`, `dx12/shader_compilation.rs` `compile_dxc`):
//! HLSL 2018, strict, no warnings; indices of arrays, vectors and matrices restricted;
//! workgroup memory zeroed in the shader (Direct3D 12 has no driver zeroing); loops bounded.
//! What differs, and why:
//!
//! - **Registers.** wgpu numbers a group's bindings 0, 1, 2... per register class in the order
//!   of the bind group layout, so the HLSL depends on the layout. Here a binding's register is
//!   its WGSL number, moved up by the length of the arrays before it in its group
//!   (`register`), in the space of its group. So a cooked module depends on the WGSL and on
//!   the lengths of the layout's arrays, which a request holds already, and the root signature
//!   (`native/objects.rs`) is built with the same function.
//! - **Samplers** are wgpu's: one heap of 2048 for the device, two tables over it (plain and
//!   comparison), and per group a buffer of indices into it (`SAMPLER_INDEX_REGISTER`). The
//!   index of a sampler in that buffer is its register, as above.
//! - **Buffers with a dynamic offset** are root descriptors (a uniform buffer a root CBV, as
//!   wgpu has it; a storage buffer a root SRV or UAV, where wgpu adds the offset in the
//!   shader). The shader does not see the difference but for wgpu's restricted indexing of a
//!   root CBV, which this keeps: the request names those bindings (`Own`).
//! - One shader model per variant of the pack (`ShaderModel`): 6.8 where the device has it,
//!   else 6.0.
//! - **The first vertex and instance** of a draw are naga's root constants, but in a vertex
//!   shader of 6.8 they are the system's `SV_StartVertexLocation` and
//!   `SV_StartInstanceLocation`, which the GPU takes from an indirect draw's own arguments
//!   (`start_locations`): indirect draws then need no constants of their own (#269,
//!   `native/indirect.rs`).

use naga::back::hlsl;
use std::collections::BTreeMap;

/// A shader model 6.x, by its minor number.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct ShaderModel(pub u8);

impl ShaderModel {
    /// The models a pack is cooked in by default: the first, and the first in which a vertex
    /// shader can read where a draw starts.
    pub const LOWEST: Self = Self(0);
    pub const HIGHEST: Self = Self(8);

    /// A vertex shader reads the draw's first vertex and instance from the system
    /// (`SV_StartVertexLocation`, `SV_StartInstanceLocation`), not from naga's constants.
    pub fn has_start_locations(self) -> bool {
        self.0 >= 8
    }

    pub fn naga(self) -> hlsl::ShaderModel {
        use hlsl::ShaderModel as M;
        match self.0 {
            0 => M::V6_0,
            1 => M::V6_1,
            2 => M::V6_2,
            3 => M::V6_3,
            4 => M::V6_4,
            5 => M::V6_5,
            6 => M::V6_6,
            7 => M::V6_7,
            8 => M::V6_8,
            _ => M::V6_9,
        }
    }

    /// DXC's target, as `vs_6_5`.
    pub fn profile(self, stage: naga::ShaderStage) -> String {
        let kind = match stage {
            naga::ShaderStage::Vertex => "vs",
            naga::ShaderStage::Fragment => "ps",
            _ => "cs",
        };
        format!("{kind}_6_{}", self.0)
    }

    pub fn name(self) -> String {
        format!("sm6.{}", self.0)
    }
}

// ------------------------------------------------------------------ the binding scheme

/// Register (in a group's space) of the buffer of sampler indices of that group.
pub const SAMPLER_INDEX_REGISTER: u32 = 0xFFFF;
/// Space and register of the three constants naga adds for `vertex_index`, `instance_index`
/// and `num_workgroups` (first vertex, first instance, other).
pub const SPECIAL_SPACE: u8 = 254;
/// The device's sampler heap is in space 0 at `s0` and, for comparison samplers, `s2048`.
pub const SAMPLER_HEAP: u32 = 2048;

/// The register of `binding` in its group's space: its number, moved up by the length of the
/// arrays before it. `arrays` is (group, binding, length) of the layout's arrays.
pub fn register(arrays: &[(u32, u32, u32)], group: u32, binding: u32) -> u32 {
    let before = arrays
        .iter()
        .filter(|(g, b, _)| *g == group && *b < binding)
        .map(|(_, _, length)| length - 1);
    binding + before.sum::<u32>()
}

/// What a request holds besides what `gpu/cooked.rs` gives every backend.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Own {
    /// For a vertex stage: the locations the fragment stage reads. naga leaves the other
    /// outputs out, as wgpu has it do, so the two stages' signatures match.
    pub fragment_inputs: Option<Vec<u32>>,
    /// Uniform buffers bound with a dynamic offset, (group, binding): root CBVs.
    pub dynamic_uniforms: Vec<(u32, u32)>,
    pub shader_model: ShaderModel,
}

impl Default for ShaderModel {
    fn default() -> Self {
        Self::LOWEST
    }
}

impl Own {
    pub fn bytes(&self) -> Vec<u8> {
        let mut out = vec![self.shader_model.0];
        match &self.fragment_inputs {
            None => out.push(0),
            Some(locations) => {
                out.push(1);
                out.extend((locations.len() as u32).to_le_bytes());
                locations.iter().for_each(|l| out.extend(l.to_le_bytes()));
            }
        }
        out.extend((self.dynamic_uniforms.len() as u32).to_le_bytes());
        for (group, binding) in &self.dynamic_uniforms {
            out.extend(group.to_le_bytes());
            out.extend(binding.to_le_bytes());
        }
        out
    }

    pub fn read(bytes: &[u8]) -> Option<Self> {
        let mut at = 0;
        let mut take = |count: usize| -> Option<&[u8]> {
            let part = bytes.get(at..at + count)?;
            at += count;
            Some(part)
        };
        let shader_model = ShaderModel(take(1)?[0]);
        let fragment_inputs = match take(1)?[0] {
            0 => None,
            _ => {
                let count = u32::from_le_bytes(take(4)?.try_into().ok()?);
                let mut all = Vec::new();
                for _ in 0..count {
                    all.push(u32::from_le_bytes(take(4)?.try_into().ok()?));
                }
                Some(all)
            }
        };
        let count = u32::from_le_bytes(take(4)?.try_into().ok()?);
        let mut dynamic_uniforms = Vec::new();
        for _ in 0..count {
            let group = u32::from_le_bytes(take(4)?.try_into().ok()?);
            let binding = u32::from_le_bytes(take(4)?.try_into().ok()?);
            dynamic_uniforms.push((group, binding));
        }
        Some(Self {
            fragment_inputs,
            dynamic_uniforms,
            shader_model,
        })
    }
}

/// The locations a fragment entry point reads, for `Own::fragment_inputs`.
pub fn fragment_inputs(module: &naga::Module, entry: &str) -> Option<Vec<u32>> {
    let point = module
        .entry_points
        .iter()
        .find(|p| p.stage == naga::ShaderStage::Fragment && p.name == entry)?;
    let mut locations = Vec::new();
    let mut push = |binding: &Option<naga::Binding>| {
        if let Some(naga::Binding::Location { location, .. }) = binding {
            locations.push(*location);
        }
    };
    for argument in &point.function.arguments {
        match &module.types[argument.ty].inner {
            naga::TypeInner::Struct { members, .. } => {
                members.iter().for_each(|m| push(&m.binding))
            }
            _ => push(&argument.binding),
        }
    }
    locations.sort_unstable();
    locations.dedup();
    Some(locations)
}

/// naga's options for a module with these arrays and dynamic uniforms.
fn options(module: &naga::Module, arrays: &[(u32, u32, u32)], own: &Own) -> hlsl::Options {
    let mut binding_map = BTreeMap::new();
    let mut sampler_groups = std::collections::BTreeSet::new();
    for (_, global) in module.global_variables.iter() {
        let Some(binding) = global.binding else {
            continue;
        };
        let (group, number) = (binding.group, binding.binding);
        let register = register(arrays, group, number);
        let length = arrays
            .iter()
            .find(|(g, b, _)| (*g, *b) == (group, number))
            .map(|(_, _, length)| *length);
        let mut inner = &module.types[global.ty].inner;
        if let naga::TypeInner::BindingArray { base, .. } = inner {
            inner = &module.types[*base].inner;
        }
        let sampler = matches!(inner, naga::TypeInner::Sampler { .. });
        if sampler {
            sampler_groups.insert(group);
        }
        binding_map.insert(
            binding,
            hlsl::BindTarget {
                // naga does not read the space of a sampler.
                space: if sampler { 255 } else { group as u8 },
                register,
                binding_array_size: length,
                dynamic_storage_buffer_offsets_index: None,
                restrict_indexing: own.dynamic_uniforms.contains(&(group, number)),
            },
        );
    }
    let target = |space, register| hlsl::BindTarget {
        space,
        register,
        binding_array_size: None,
        dynamic_storage_buffer_offsets_index: None,
        restrict_indexing: false,
    };
    let sampler_buffer_binding_map = sampler_groups
        .iter()
        .map(|group| {
            (
                hlsl::SamplerIndexBufferKey { group: *group },
                target(*group as u8, SAMPLER_INDEX_REGISTER),
            )
        })
        .collect();
    hlsl::Options {
        shader_model: own.shader_model.naga(),
        binding_map,
        fake_missing_bindings: false,
        special_constants_binding: Some(target(SPECIAL_SPACE, 0)),
        immediates_target: None,
        sampler_heap_target: hlsl::SamplerHeapBindTargets {
            standard_samplers: target(0, 0),
            comparison_samplers: target(0, SAMPLER_HEAP),
        },
        sampler_buffer_binding_map,
        dynamic_storage_buffer_offsets_targets: Default::default(),
        external_texture_binding_map: Default::default(),
        zero_initialize_workgroup_memory: true,
        restrict_indexing: true,
        force_loop_bounding: true,
        ray_query_initialization_tracking: true,
    }
}

/// One entry point of `wgsl` as HLSL: (its name in the HLSL, the HLSL).
pub fn hlsl(
    wgsl: &str,
    stage: naga::ShaderStage,
    entry_point: Option<&str>,
    constants: &[(String, f64)],
    arrays: &[(u32, u32, u32)],
    own: &Own,
) -> Result<(String, String), String> {
    let (module, info) = parse(wgsl)?;
    hlsl_of(&module, &info, stage, entry_point, constants, arrays, own)
}

/// WGSL as naga reads and checks it, as the device does for a shader module.
pub fn parse(wgsl: &str) -> Result<(naga::Module, naga::valid::ModuleInfo), String> {
    let module = naga::front::wgsl::parse_str(wgsl).map_err(|error| error.emit_to_string(wgsl))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|error| error.emit_to_string(wgsl))?;
    Ok((module, info))
}

/// As `hlsl`, from WGSL that `parse` read.
pub fn hlsl_of(
    module: &naga::Module,
    info: &naga::valid::ModuleInfo,
    stage: naga::ShaderStage,
    entry_point: Option<&str>,
    constants: &[(String, f64)],
    arrays: &[(u32, u32, u32)],
    own: &Own,
) -> Result<(String, String), String> {
    let name = match entry_point {
        Some(name) => name.to_owned(),
        None => {
            let mut of_stage = module.entry_points.iter().filter(|e| e.stage == stage);
            of_stage
                .next()
                .ok_or("no entry point of the stage")?
                .name
                .clone()
        }
    };
    let constants: naga::back::PipelineConstants = constants
        .iter()
        .map(|(name, value)| (name.clone(), *value))
        .collect();
    let (module, info) = naga::back::pipeline_constants::process_overrides(
        module,
        info,
        Some((stage, &name)),
        &constants,
    )
    .map_err(|error| format!("{name}: {error}"))?;
    let options = options(&module, arrays, own);
    // A fragment stage that reads exactly the locations the vertex stage must keep.
    let fragment = own.fragment_inputs.as_ref().map(|locations| {
        let arguments: Vec<String> = locations
            .iter()
            .map(|l| format!("@location({l}) a{l}: f32"))
            .collect();
        let text = format!("@fragment fn f({}) {{}}", arguments.join(", "));
        naga::front::wgsl::parse_str(&text).expect("a fragment stage of locations")
    });
    let fragment = fragment.as_ref().map(|module| {
        hlsl::FragmentEntryPoint::new(module, "f").expect("the fragment stage made above")
    });
    let pipeline = hlsl::PipelineOptions {
        entry_point: Some((stage, name.clone())),
    };
    let mut source = String::new();
    let mut writer = hlsl::Writer::new(&mut source, &options, &pipeline);
    let mut reflection = writer
        .write(&module, &info, fragment.as_ref())
        .map_err(|error| format!("{name}: {error}"))?;
    drop(writer);
    let entry = reflection
        .entry_point_names
        .pop()
        .ok_or_else(|| format!("{name}: no entry point written"))?
        .map_err(|error| format!("{name}: {error}"))?;
    if stage == naga::ShaderStage::Vertex && own.shader_model.has_start_locations() {
        source = start_locations(&source, &entry).map_err(|error| format!("{name}: {error}"))?;
    }
    if stage == naga::ShaderStage::Fragment {
        source = primitive_id_last(&source, &entry);
    }
    Ok((entry, source))
}

/// `SV_PrimitiveID` as the last input of a fragment entry point. naga sorts it first, for FXC,
/// which gives it no register; DXC gives it one, and everything after it, `SV_Position` among
/// them, then sits a register later than the vertex stage wrote it: the pipeline is refused
/// (debug layer: "Signatures between stages are incompatible"). Last, it moves nothing.
pub fn primitive_id_last(source: &str, entry: &str) -> String {
    let start = format!("struct FragmentInput_{entry} {{\n");
    let Some(open) = source.find(&start).map(|at| at + start.len()) else {
        return source.to_owned();
    };
    let Some(close) = source[open..].find("};").map(|at| open + at) else {
        return source.to_owned();
    };
    let members = &source[open..close];
    let Some(line) = members
        .lines()
        .find(|l| l.trim_end().ends_with(": SV_PrimitiveID;"))
    else {
        return source.to_owned();
    };
    let line = format!("{line}\n");
    let rest = members.replacen(&line, "", 1);
    format!("{}{rest}{line}{}", &source[..open], &source[close..])
}

/// naga's first vertex and instance (`_NagaConstants.first_vertex`, `.first_instance`) as the
/// system's, in naga's HLSL of a vertex entry point: two more inputs of the entry point. naga
/// reads the constants only in the entry point, where it adds them to `SV_VertexID` and
/// `SV_InstanceID`.
pub fn start_locations(source: &str, entry: &str) -> Result<String, String> {
    const VERTEX: &str = "_NagaConstants.first_vertex";
    const INSTANCE: &str = "_NagaConstants.first_instance";
    if !source.contains(VERTEX) && !source.contains(INSTANCE) {
        return Ok(source.to_owned());
    }
    // The entry point: `<type> <entry>(<inputs>)`, at the start of a line, maybe followed by
    // a semantic; its inputs may run over several lines.
    let called = format!(" {entry}(");
    let open = source
        .match_indices(&called)
        .map(|(at, _)| at)
        .find(|&at| {
            let line = source[..at].rfind('\n').map_or(0, |n| n + 1);
            !source[line..].starts_with([' ', '\t'])
        })
        .ok_or("no entry point to give the start locations")?
        + called.len();
    let mut depth = 1;
    let close = open
        + source[open..]
            .find(|c| {
                match c {
                    '(' => depth += 1,
                    ')' => depth -= 1,
                    _ => {}
                }
                depth == 0
            })
            .ok_or("the entry point's inputs do not end")?;
    // Only what the shader reads.
    let mut inputs = Vec::new();
    let mut out = source.to_owned();
    if source.contains(VERTEX) {
        inputs.push("int _bloom_start_vertex : SV_StartVertexLocation");
        out = out.replace(VERTEX, "_bloom_start_vertex");
    }
    if source.contains(INSTANCE) {
        inputs.push("uint _bloom_start_instance : SV_StartInstanceLocation");
        out = out.replace(INSTANCE, "_bloom_start_instance");
    }
    if inputs.is_empty() {
        return Ok(out);
    }
    let comma = if source[open..close].trim().is_empty() {
        ""
    } else {
        ", "
    };
    // `open` and `close` are of `source`, and the entry point's line comes before any use of
    // the constants it replaced (they are read in its body): the same in `out`.
    let inputs = format!("{comma}{}", inputs.join(", "));
    out.insert_str(close, &inputs);
    Ok(out)
}

// ------------------------------------------------------------------ DXC

#[cfg(windows)]
pub use dxc::{compile, version};

#[cfg(windows)]
mod dxc {
    use std::sync::OnceLock;
    use windows::core::{Interface, GUID, HRESULT, PCWSTR};
    use windows::Win32::Graphics::Direct3D::Dxc::{
        CLSID_DxcCompiler, DxcBuffer, IDxcBlob, IDxcBlobUtf8, IDxcCompiler3, IDxcResult,
        IDxcVersionInfo, DXC_ARG_ENABLE_STRICTNESS, DXC_CP_UTF8, DXC_OUT_ERRORS, DXC_OUT_OBJECT,
    };
    use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    type Create =
        unsafe extern "system" fn(*const GUID, *const GUID, *mut *mut core::ffi::c_void) -> HRESULT;

    struct Library {
        create: Create,
        version: (u32, u32),
    }

    fn wide(text: &str) -> Vec<u16> {
        text.encode_utf16().chain([0]).collect()
    }

    /// The folders `dxcompiler.dll` is looked for in: `BLOOM_DXC_DIR`, the program's folder,
    /// the system's search path, then the newest Windows SDK's, in the folder of the program's
    /// own architecture (DXC is a DLL: an ARM64 program cannot load the x64 one).
    fn candidates() -> Vec<Option<std::path::PathBuf>> {
        let mut all = Vec::new();
        if let Some(folder) = std::env::var_os("BLOOM_DXC_DIR") {
            all.push(Some(folder.into()));
        }
        if let Some(folder) = std::env::current_exe()
            .ok()
            .and_then(|e| e.parent().map(|p| p.to_owned()))
        {
            all.push(Some(folder));
        }
        all.push(None);
        let kits = std::path::Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
        if let Ok(read) = std::fs::read_dir(kits) {
            let mut versions: Vec<_> = read.flatten().map(|e| e.path()).collect();
            versions.sort();
            for version in versions.into_iter().rev() {
                all.push(Some(version.join(if cfg!(target_arch = "aarch64") {
                    "arm64"
                } else {
                    "x64"
                })));
            }
        }
        all
    }

    fn library() -> Result<&'static Library, String> {
        static LIBRARY: OnceLock<Result<Library, String>> = OnceLock::new();
        LIBRARY
            .get_or_init(|| {
                for folder in candidates() {
                    let path = |name: &str| match &folder {
                        Some(folder) => folder.join(name).to_string_lossy().into_owned(),
                        None => name.to_owned(),
                    };
                    if folder
                        .as_ref()
                        .is_some_and(|f| !f.join("dxcompiler.dll").exists())
                    {
                        continue;
                    }
                    // `dxil.dll` signs what DXC writes; DXC loads it by name, so it is loaded
                    // first from the same folder and then found among the loaded ones.
                    let signer = unsafe { LoadLibraryW(PCWSTR(wide(&path("dxil.dll")).as_ptr())) };
                    let Ok(module) =
                        (unsafe { LoadLibraryW(PCWSTR(wide(&path("dxcompiler.dll")).as_ptr())) })
                    else {
                        continue;
                    };
                    if signer.is_err() {
                        return Err(format!(
                            "dxil.dll is not beside {}: DXIL would not be signed",
                            path("dxcompiler.dll")
                        ));
                    }
                    let Some(create) =
                        (unsafe { GetProcAddress(module, windows::core::s!("DxcCreateInstance")) })
                    else {
                        continue;
                    };
                    // SAFETY: the function DXC exports under that name has this signature.
                    let create: Create = unsafe { std::mem::transmute(create) };
                    let compiler = instance(create)?;
                    let (mut major, mut minor) = (1, 0);
                    if let Ok(info) = compiler.cast::<IDxcVersionInfo>() {
                        let _ = unsafe { info.GetVersion(&mut major, &mut minor) };
                    }
                    return Ok(Library {
                        create,
                        version: (major, minor),
                    });
                }
                Err("no dxcompiler.dll (BLOOM_DXC_DIR names its folder)".into())
            })
            .as_ref()
            .map_err(Clone::clone)
    }

    fn instance(create: Create) -> Result<IDxcCompiler3, String> {
        let mut made: Option<IDxcCompiler3> = None;
        unsafe {
            create(
                &CLSID_DxcCompiler,
                &IDxcCompiler3::IID,
                <*mut _>::cast(&mut made),
            )
        }
        .ok()
        .map_err(|error| format!("DxcCreateInstance: {error}"))?;
        made.ok_or_else(|| "DxcCreateInstance gave nothing".into())
    }

    /// DXC's version, (major, minor).
    pub fn version() -> Result<(u32, u32), String> {
        library().map(|library| library.version)
    }

    /// Compilers not in use. DXC's compilers are not to be shared, so a compile takes one of
    /// its own, and gives it back. Never released: not in a thread's locals either, whose
    /// destructors run when the process ends, after `dxcompiler.dll` may be gone (`0xC0000409`
    /// at exit). As many are made as compile at once.
    static COMPILERS: std::sync::Mutex<Vec<Compiler>> = std::sync::Mutex::new(Vec::new());

    /// How many compile at once (`BLOOM_D3D12_DXC_AT_ONCE` sets another number). Each compile
    /// holds tens of MiB while it runs. On `bloom-render-perf`'s static-ultra (AMD Radeon 760M),
    /// compiling in the process, the peak of private memory and the time to 60 frames were:
    /// 1 at once 1035-1055 MiB, 4.2-5.5 s; 2 at once 1066-1074 MiB, 2.8 s; 4 at once
    /// 1085-1096 MiB, 2.1 s; as many as the prewarm threads 1121-1134 MiB, 1.7 s; wgpu's
    /// Direct3D 12 1081 MiB, 1.4 s. A cooked pack compiles nothing.
    const AT_ONCE: usize = 2;

    static COMPILING: (std::sync::Mutex<usize>, std::sync::Condvar) =
        (std::sync::Mutex::new(0), std::sync::Condvar::new());

    /// A turn to compile, given back when dropped.
    struct Turn;

    impl Turn {
        fn take() -> Self {
            let (count, freed) = &COMPILING;
            let mut count = count.lock().unwrap_or_else(|e| e.into_inner());
            static LIMIT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let limit = *LIMIT.get_or_init(|| {
                std::env::var("BLOOM_D3D12_DXC_AT_ONCE")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .filter(|&n| n > 0)
                    .unwrap_or(AT_ONCE)
            });
            while *count >= limit {
                count = freed.wait(count).unwrap_or_else(|e| e.into_inner());
            }
            *count += 1;
            Turn
        }
    }

    impl Drop for Turn {
        fn drop(&mut self) {
            let (count, freed) = &COMPILING;
            *count.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
            freed.notify_one();
        }
    }

    struct Compiler(IDxcCompiler3);
    // SAFETY: one thread at a time uses it; DXC's objects are not bound to a thread.
    unsafe impl Send for Compiler {}

    /// HLSL to signed DXIL, with wgpu's arguments.
    pub fn compile(source: &str, entry: &str, profile: &str) -> Result<Vec<u8>, String> {
        let library = library()?;
        let _turn = Turn::take();
        let taken = COMPILERS.lock().unwrap_or_else(|e| e.into_inner()).pop();
        let compiler = match taken {
            Some(compiler) => compiler,
            None => Compiler(instance(library.create)?),
        };
        let compiled = run(&compiler.0, source, entry, profile);
        COMPILERS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(compiler);
        compiled
    }

    fn run(
        compiler: &IDxcCompiler3,
        source: &str,
        entry: &str,
        profile: &str,
    ) -> Result<Vec<u8>, String> {
        {
            let (entry, profile) = (super::dxc::wide(entry), super::dxc::wide(profile));
            let arguments = [
                windows::core::w!("-E"),
                PCWSTR(entry.as_ptr()),
                windows::core::w!("-T"),
                PCWSTR(profile.as_ptr()),
                windows::core::w!("-HV"),
                windows::core::w!("2018"),
                windows::core::w!("-no-warnings"),
                DXC_ARG_ENABLE_STRICTNESS,
            ];
            let buffer = DxcBuffer {
                Ptr: source.as_ptr().cast(),
                Size: source.len(),
                Encoding: DXC_CP_UTF8.0,
            };
            let result: IDxcResult = unsafe { compiler.Compile(&buffer, Some(&arguments), None) }
                .map_err(|error| format!("DXC: {error}"))?;
            let mut errors: Option<IDxcBlobUtf8> = None;
            let _ = unsafe { result.GetOutput(DXC_OUT_ERRORS, &mut None, &mut errors) };
            if let Some(errors) = errors {
                let length = unsafe { errors.GetStringLength() };
                if length != 0 {
                    let text =
                        unsafe { std::slice::from_raw_parts(errors.GetStringPointer().0, length) };
                    return Err(format!("DXC: {}", String::from_utf8_lossy(text)));
                }
            }
            let status = unsafe { result.GetStatus() }.map_err(|e| format!("DXC: {e}"))?;
            status.ok().map_err(|error| format!("DXC: {error}"))?;
            let mut object: Option<IDxcBlob> = None;
            unsafe { result.GetOutput(DXC_OUT_OBJECT, &mut None, &mut object) }
                .map_err(|error| format!("DXC: {error}"))?;
            let object = object.ok_or("DXC: no DXIL")?;
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    object.GetBufferPointer() as *const u8,
                    object.GetBufferSize(),
                )
            };
            Ok(bytes.to_vec())
        }
    }
}

/// WGSL to DXIL for one entry point: (its name, the DXIL). `parsed` is the WGSL as `parse`
/// reads it, if the caller has it already.
///
/// The same HLSL for the same entry point and profile is compiled once (pipelines share
/// stages: about a third of the compiles on render-perf's workloads were repeats). The DXIL
/// is kept for the process, up to `KEPT_DXIL` bytes, then forgotten all at once.
#[cfg(windows)]
pub fn cook_entry(
    wgsl: &str,
    parsed: Option<(&naga::Module, &naga::valid::ModuleInfo)>,
    stage: naga::ShaderStage,
    entry_point: Option<&str>,
    constants: &[(String, f64)],
    arrays: &[(u32, u32, u32)],
    own: &Own,
) -> Result<(String, Vec<u8>), String> {
    let (entry, source) = match parsed {
        Some((module, info)) => hlsl_of(module, info, stage, entry_point, constants, arrays, own)?,
        None => hlsl(wgsl, stage, entry_point, constants, arrays, own)?,
    };
    let profile = own.shader_model.profile(stage);
    let key = {
        let mut bytes = Vec::with_capacity(source.len() + entry.len() + profile.len() + 2);
        for part in [
            source.as_bytes(),
            b"\0",
            entry.as_bytes(),
            b"\0",
            profile.as_bytes(),
        ] {
            bytes.extend_from_slice(part);
        }
        crate::gpu::cooked::hash(&bytes)
    };
    let slot = compiled::slot(key);
    let mut made = false;
    let dxil = slot.get_or_init(|| {
        made = true;
        compile(&source, &entry, &profile).map_err(|error| {
            let legacy = || std::env::var_os("BLOOM_D3D12_HLSL_ON_ERROR").is_some();
            // `Diagnostics::hlsl_on_error`, process-wide; unsaid, the variable.
            if crate::gpu::vocab::HLSL_ON_ERROR
                .get()
                .unwrap_or_else(legacy)
            {
                eprintln!("{source}");
            }
            format!("{entry}: {error}")
        })
    });
    let dxil = dxil.clone()?;
    if made {
        compiled::kept(dxil.len());
    }
    Ok((entry, dxil))
}

/// DXIL compiled in this process, by `cook_entry`'s key.
#[cfg(windows)]
mod compiled {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};

    /// Bytes of DXIL kept at most.
    const KEPT_DXIL: usize = 32 << 20;

    type Slot = Arc<OnceLock<Result<Vec<u8>, String>>>;

    static SLOTS: Mutex<Option<(HashMap<crate::gpu::cooked::Key, Slot>, usize)>> = Mutex::new(None);

    /// The slot for `key`: a thread that finds it empty compiles into it while the others
    /// wait for that (`OnceLock::get_or_init`).
    pub fn slot(key: crate::gpu::cooked::Key) -> Slot {
        let mut slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        let (map, _) = slots.get_or_insert_with(Default::default);
        map.entry(key).or_default().clone()
    }

    /// `bytes` more are kept: past the limit, all are forgotten.
    pub fn kept(bytes: usize) {
        let mut slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        let (map, total) = slots.get_or_insert_with(Default::default);
        *total += bytes;
        if *total > KEPT_DXIL {
            map.clear();
            *total = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `SV_PrimitiveID` goes after `SV_Position` in a fragment's inputs, and nothing else moves.
    #[test]
    fn the_primitive_id_is_the_last_input() {
        let wgsl = "enable primitive_index;
struct V { @builtin(position) p: vec4<f32>, @location(0) @interpolate(flat) d: u32 }
@vertex fn vs() -> V { return V(vec4<f32>(0.0), 1u); }
@fragment fn fs(v: V, @builtin(primitive_index) i: u32, @builtin(front_facing) f: bool)
    -> @location(0) vec2<u32> { return vec2<u32>(v.d, i + u32(f)); }";
        let own = Own {
            fragment_inputs: None,
            dynamic_uniforms: Vec::new(),
            shader_model: ShaderModel::HIGHEST,
        };
        let (_, hlsl) = hlsl(
            wgsl,
            naga::ShaderStage::Fragment,
            Some("fs"),
            &[],
            &[],
            &own,
        )
        .unwrap();
        let open = hlsl.find("struct FragmentInput_fs {").unwrap();
        let members: Vec<&str> = hlsl[open..]
            .lines()
            .skip(1)
            .take_while(|l| !l.starts_with("};"))
            .map(|l| l.rsplit(':').next().unwrap().trim())
            .collect();
        assert_eq!(
            members,
            [
                "LOC0;",
                "SV_Position;",
                "SV_IsFrontFace;",
                "SV_PrimitiveID;"
            ]
        );
    }

    #[test]
    fn registers_move_up_by_the_arrays_before_them() {
        let arrays = [(1, 2, 16), (1, 5, 4), (2, 0, 8)];
        assert_eq!(register(&arrays, 0, 3), 3);
        assert_eq!(register(&arrays, 1, 2), 2);
        assert_eq!(register(&arrays, 1, 3), 18);
        assert_eq!(register(&arrays, 1, 6), 24);
        assert_eq!(register(&arrays, 2, 1), 8);
    }

    #[test]
    fn what_a_request_owns_reads_back() {
        let own = Own {
            fragment_inputs: Some(vec![0, 3, 7]),
            dynamic_uniforms: vec![(2, 1)],
            shader_model: ShaderModel(5),
        };
        assert_eq!(Own::read(&own.bytes()), Some(own));
        assert_eq!(Own::read(&Own::default().bytes()), Some(Own::default()));
    }
}
