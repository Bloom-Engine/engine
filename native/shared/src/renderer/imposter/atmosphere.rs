use super::*;

// Group 1 already carries the specular panorama and sampler, including when
// the sky changes. The stock shader uses its dimensions for seam clamping.
// Only the hooked shader samples its radiance. No extra texture slots.
fn source(vsm: bool, hook: &str) -> Result<String, String> {
    // Limit the extension to one function. In particular a declaration of
    // another binding could pass WGSL validation but break the fixed layout.
    let isolated = format!(
        "{hook}\nfn sample_env(d:vec3f,l:f32)->vec3f{{return d;}}
        fn env_mip_count()->f32{{return 1.;}}"
    );
    let parsed =
        naga::front::wgsl::parse_str(&isolated).map_err(|e| e.emit_to_string(&isolated))?;
    if parsed.functions.len() != 3
        || !parsed.entry_points.is_empty()
        || !parsed.global_variables.is_empty()
        || !parsed.overrides.is_empty()
        || !parsed.constants.is_empty()
    {
        return Err("Supply just one WGSL function named imposter_atmosphere".into());
    }

    let original = shader(vsm);
    let (before, after) = original
        .split_once("return Color(vec4<f32>(hdr,1),")
        .expect("impostor camera HDR output");
    let src = format!(
        "{before}let hazed: vec3<f32> = imposter_atmosphere(hdr, pos, lighting.camera_pos.xyz);
    return Color(vec4<f32>(hazed,1),{after}
fn sample_env(dir: vec3<f32>, lod: f32) -> vec3<f32> {{
    return textureSampleLevel(env_tex, env_samp,
        seamless_equirect_uv(dir_to_equirect_uv(dir)), lod).rgb * lighting.camera_pos.w;
}}
fn env_mip_count() -> f32 {{ return f32(textureNumLevels(env_tex)); }}
{hook}"
    );
    let module = naga::front::wgsl::parse_str(&src).map_err(|e| e.emit_to_string(&src))?;
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        // (unpack2x16float, core WGSL: the irradiance boxes' probes in the lighting block)
        naga::valid::Capabilities::default() | naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
    )
    .validate(&module)
    .map_err(|e| e.emit_to_string(&src))?;
    Ok(src)
}

fn compile(
    r: &Renderer,
    layout: &gpu::BindGroupLayout,
    hook: &str,
) -> Result<pipeline::Cameras, String> {
    let src = source(r.shadow_map.virtual_map.requested(), hook)?;
    let device = &r.device;
    #[cfg(not(target_arch = "wasm32"))]
    let (oom, internal, validation) = (
        device.push_error_scope(gpu::ErrorFilter::OutOfMemory),
        device.push_error_scope(gpu::ErrorFilter::Internal),
        device.push_error_scope(gpu::ErrorFilter::Validation),
    );
    let cameras = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let module = device.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("imposter_atmosphere"),
            source: gpu::ShaderSource::Wgsl(src.into()),
        });
        pipeline::Cameras::new(r, layout, &module)
    }));
    // Pop every scope before propagating an error. Native scopes resolve
    // synchronously. A pending result cannot certify a replacement.
    #[cfg(not(target_arch = "wasm32"))]
    for result in [validation.pop(), internal.pop(), oom.pop()] {
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        match std::future::Future::poll(std::pin::pin!(result), &mut cx) {
            std::task::Poll::Ready(None) => (),
            std::task::Poll::Ready(Some(error)) => return Err(error.to_string()),
            std::task::Poll::Pending => return Err("GPU pipeline validation pending".into()),
        }
    }
    cameras.map_err(|payload| {
        if let Some(message) = payload.downcast_ref::<String>() {
            return message.clone();
        }
        payload
            .downcast_ref::<&str>()
            .copied()
            .unwrap_or("GPU pipeline creation failed")
            .to_owned()
    })
}

impl Renderer {
    /// Replace both colour pipelines together. Clearing always restores the
    /// stock pipelines, without recompilation or disturbing LOD history.
    /// Zero means success. On failure, see `imposter_atmosphere_error`.
    pub fn set_imposter_atmosphere(&mut self, hook: &str) -> u32 {
        if hook.is_empty() {
            if let Some(sys) = &mut self.imposters {
                sys.atmosphere = None;
                sys.atmosphere_error.clear();
            }
            return 0;
        }
        let candidate = self.prepare_atmosphere(hook);
        self.install_atmosphere(candidate)
    }

    fn prepare_atmosphere(&mut self, hook: &str) -> Result<pipeline::Cameras, String> {
        if self.imposters.is_none() {
            self.imposters = Some(Box::new(System::new(self)));
        }
        compile(self, &self.imposters.as_ref().unwrap().layout, hook)
    }

    fn install_atmosphere(&mut self, candidate: Result<pipeline::Cameras, String>) -> u32 {
        let sys = self.imposters.as_mut().unwrap();
        match candidate {
            Ok(pair) => {
                sys.atmosphere = Some(pair);
                sys.atmosphere_error.clear();
                0
            }
            Err(error) => {
                sys.atmosphere_error = format!("imposter_atmosphere: {error}");
                crate::ffi::log_error(&sys.atmosphere_error);
                1
            }
        }
    }

    /// The page owns WebGPU's asynchronous error scopes. Keep both new
    /// pipelines in the completion callback until the device accepts them.
    #[cfg(any(target_arch = "wasm32", all(test, not(lean_mrt))))]
    pub fn prepare_web_imposter_atmosphere(
        &mut self,
        hook: &str,
    ) -> Result<impl FnOnce(&mut Renderer, Result<(), String>) + 'static, u32> {
        let pair = self
            .prepare_atmosphere(hook)
            .map_err(|error| self.install_atmosphere(Err(error)))?;
        self.imposters.as_mut().unwrap().atmosphere_error.clear();

        // bgpu catches pipeline creation errors in its own nested scopes.
        // Binding an invalid pipeline also fails the enclosing page scope.
        // Finish the encoder for validation, without submitting any work.
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let targets = [
            &self.hdr_rt_view,
            &self.material_rt_view,
            &self.velocity_rt_view,
            &self.albedo_rt_view,
        ]
        .map(|view| {
            Some(gpu::ColorTarget::new(
                view,
                gpu::LoadOp::Load,
                gpu::StoreOp::Store,
            ))
        });
        let colors = skin_scattering::main_attachments(
            &targets,
            self.skin_scattering.target(),
            gpu::LoadOp::Load,
            gpu::StoreOp::Store,
        );
        {
            let mut pass = encoder.begin_render(&gpu::RenderTargets {
                label: Some("imposter_atmosphere validation"),
                color: &colors,
                depth: Some(gpu::DepthTarget::new(
                    &self.depth_view,
                    gpu::LoadOp::Load,
                    gpu::StoreOp::Store,
                )),
                timestamps: None,
            });
            pass.set_pipeline(&pair.manual);
            pass.set_pipeline(&pair.split);
        }
        drop(encoder.finish());
        Ok(move |r: &mut Renderer, result: Result<(), String>| {
            r.install_atmosphere(result.map(|_| pair));
        })
    }

    pub fn imposter_atmosphere_error(&self) -> &str {
        self.imposters
            .as_ref()
            .map_or("", |s| s.atmosphere_error.as_str())
    }
}

#[test]
fn atmosphere_shader() {
    for vsm in [false, true] {
        source(vsm, include_str!("proof/haze.wgsl")).unwrap();
    }
}

#[test]
fn atmosphere_rejects_invalid_interface() {
    for hook in [
        "fn imposter_atmosphere(h:vec3f)->vec3f { return h; }",
        "fn imposter_atmosphere(h:vec3f,p:vec3f,c:vec3f)->vec3f { return 1.0; }",
        "@group(2) @binding(0) var extra:texture_2d<f32>;
         fn imposter_atmosphere(h:vec3f,p:vec3f,c:vec3f)->vec3f { return h; }",
    ] {
        assert!(source(false, hook).is_err(), "{hook}");
    }
}
