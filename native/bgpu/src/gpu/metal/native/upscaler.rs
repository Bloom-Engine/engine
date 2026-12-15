//! The platform upscaler on Bloom's Metal: MetalFX's temporal scaler (docs/rfc/0003-platform-upscaler.md).
//!
//! Nothing links MetalFX: the framework is opened at run time (dlopen) and its classes are found by
//! name, the way `asset_packs_apple.rs` opens BackgroundAssets. So a build runs where MetalFX is
//! missing (the simulators ship none; visionOS has no temporal scaler; tvOS has it from 27.1), and
//! there `platform_upscaler_limits` is `None`.
//!
//! The classic `MTLFX*` API, not `MTL4FX*`, which needs Metal 4 command buffers. The scaler is
//! created with MetalFX's default asynchronous compile (`requiresSynchronousInitialization` off):
//! the first frames run slower and look the same.
//!
//! The scale queries (`supportedInputContentMin/MaxScaleForDevice:`) are macOS 14, iOS 17 and tvOS
//! 27.1. Without them the range is not known, so the upscaler is reported missing there (macOS 13,
//! iOS 16).

use super::fresh::First;
use super::{Adapter, CommandEncoder, Device, Texture};
use crate::gpu::metal::convert;
use crate::gpu::{
    PlatformUpscaleInputs, PlatformUpscalerDescriptor, PlatformUpscalerLimits, TextureUsages,
};
use objc2::rc::Retained;
use objc2::runtime::{AnyClass, AnyObject, ProtocolObject};
use objc2::{msg_send, sel};
use objc2_metal::*;
use std::ffi::{c_char, c_void};
use std::sync::OnceLock;

extern "C" {
    fn dlopen(path: *const c_char, mode: i32) -> *mut c_void;
}
const RTLD_NOW: i32 = 2;

/// MetalFX's temporal-scaler descriptor class, if MetalFX is on this system.
fn descriptor_class() -> Option<&'static AnyClass> {
    static OPENED: OnceLock<bool> = OnceLock::new();
    let opened = *OPENED.get_or_init(|| {
        let path = c"/System/Library/Frameworks/MetalFX.framework/MetalFX";
        // SAFETY: a system framework's path; dlopen is thread-safe.
        !unsafe { dlopen(path.as_ptr(), RTLD_NOW) }.is_null()
    });
    if !opened || off() {
        return None;
    }
    AnyClass::get(c"MTLFXTemporalScalerDescriptor")
}

/// `BLOOM_PLATFORM_UPSCALER=off` hides it, for an A/B in one binary.
fn off() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    // `Lacking::platform_upscaler`, process-wide; unsaid, the variable.
    let legacy = || std::env::var("BLOOM_PLATFORM_UPSCALER").is_ok_and(|v| v.trim() == "off");
    crate::gpu::vocab::NO_PLATFORM_UPSCALER
        .get()
        .unwrap_or_else(|| *OFF.get_or_init(legacy))
}

fn usages(usage: MTLTextureUsage) -> TextureUsages {
    let mut out = TextureUsages::empty();
    if usage.contains(MTLTextureUsage::ShaderRead) {
        out |= TextureUsages::TEXTURE_BINDING;
    }
    if usage.contains(MTLTextureUsage::ShaderWrite) {
        out |= TextureUsages::STORAGE_BINDING;
    }
    if usage.contains(MTLTextureUsage::RenderTarget) {
        out |= TextureUsages::RENDER_ATTACHMENT;
    }
    out
}

/// What the limits promise before any scaler exists; a scaler that asks for more is refused at
/// creation (`create_platform_upscaler`), so a texture made with these always fits.
const INPUT_USAGE: TextureUsages = TextureUsages::TEXTURE_BINDING;
const OUTPUT_USAGE: TextureUsages = TextureUsages::TEXTURE_BINDING
    .union(TextureUsages::STORAGE_BINDING)
    .union(TextureUsages::RENDER_ATTACHMENT);

fn limits(device: &ProtocolObject<dyn MTLDevice>) -> Option<PlatformUpscalerLimits> {
    let class = descriptor_class()?;
    let device: &AnyObject = device.as_ref();
    // SAFETY: class methods of MTLFXTemporalScalerDescriptor, with the selectors and types of
    // MTLFXTemporalScaler.h; the scale queries only after checking they exist.
    unsafe {
        let supported: bool = msg_send![class, supportsDevice: device];
        // Class methods: the metaclass answers (`responds_to` asks of instances).
        let meta = class.metaclass();
        let queries = meta.responds_to(sel!(supportedInputContentMinScaleForDevice:))
            && meta.responds_to(sel!(supportedInputContentMaxScaleForDevice:));
        if !supported || !queries {
            return None;
        }
        // MetalFX's scales are upscale factors (output over input, 1.0 to 3.0 on an M1 Max); Bloom's
        // are input over output, so MetalFX's largest factor is Bloom's smallest scale.
        let min_factor: f32 = msg_send![class, supportedInputContentMinScaleForDevice: device];
        let max_factor: f32 = msg_send![class, supportedInputContentMaxScaleForDevice: device];
        let (min_scale, max_scale) = (1.0 / max_factor, 1.0 / min_factor);
        let reactive_mask = class.responds_to(sel!(setReactiveMaskTextureEnabled:));
        Some(PlatformUpscalerLimits {
            min_scale,
            max_scale,
            reactive_mask,
            input_usage: INPUT_USAGE,
            output_usage: OUTPUT_USAGE,
        })
    }
}

/// MetalFX's temporal scaler, and what it was made for.
#[derive(Debug)]
pub struct PlatformUpscaler {
    raw: Retained<AnyObject>,
    desc: PlatformUpscalerDescriptor,
    /// The usages the scaler asks of its inputs and output.
    input_usage: TextureUsages,
    output_usage: TextureUsages,
}

// Metal's objects may be used from any thread; the scaler's per-frame properties are only set
// through `&mut` (`platform_upscale`).
unsafe impl Send for PlatformUpscaler {}
unsafe impl Sync for PlatformUpscaler {}

impl Adapter {
    /// MetalFX's temporal scaler on this device, if there is one (module docs).
    pub fn platform_upscaler_limits(&self) -> Option<PlatformUpscalerLimits> {
        limits(self.raw())
    }
}

impl Device {
    /// The same as the adapter's: the renderer holds only the device.
    pub fn platform_upscaler_limits(&self) -> Option<PlatformUpscalerLimits> {
        limits(&self.0.raw)
    }

    /// A temporal scaler for these sizes and formats, or `None` where there is none or MetalFX
    /// refuses them.
    pub fn create_platform_upscaler(
        &self,
        desc: &PlatformUpscalerDescriptor,
    ) -> Option<PlatformUpscaler> {
        let raw_device = &self.0.raw;
        let limits = limits(raw_device)?;
        let class = descriptor_class()?;
        let device: &AnyObject = raw_device.as_ref();
        objc2::rc::autoreleasepool(|_| unsafe {
            // SAFETY: MTLFXTemporalScalerDescriptor's properties and factory, with the types of
            // MTLFXTemporalScaler.h; the reactive-mask properties only where they exist.
            let d: Retained<AnyObject> = msg_send![class, new];
            let _: () = msg_send![&*d, setColorTextureFormat: convert::format(desc.color)];
            let _: () = msg_send![&*d, setDepthTextureFormat: convert::format(desc.depth)];
            let _: () = msg_send![&*d, setMotionTextureFormat: convert::format(desc.motion)];
            let _: () = msg_send![&*d, setOutputTextureFormat: convert::format(desc.output_format)];
            let _: () = msg_send![&*d, setInputWidth: desc.max_input.width as usize];
            let _: () = msg_send![&*d, setInputHeight: desc.max_input.height as usize];
            let _: () = msg_send![&*d, setOutputWidth: desc.output.width as usize];
            let _: () = msg_send![&*d, setOutputHeight: desc.output.height as usize];
            // Bloom's exposure, never MetalFX's own: it would disagree with ours.
            let _: () = msg_send![&*d, setAutoExposureEnabled: false];
            if let Some((min, max)) = desc.dynamic_scale {
                let _: () = msg_send![&*d, setInputContentPropertiesEnabled: true];
                // Upscale factors, as the limits' queries: Bloom's largest scale is the smallest factor.
                let _: () = msg_send![&*d, setInputContentMinScale: 1.0 / max];
                let _: () = msg_send![&*d, setInputContentMaxScale: 1.0 / min];
            }
            if let Some(format) = desc.reactive {
                if !limits.reactive_mask {
                    return None;
                }
                let _: () = msg_send![&*d, setReactiveMaskTextureEnabled: true];
                let _: () = msg_send![&*d, setReactiveMaskTextureFormat: convert::format(format)];
            }
            let raw: Option<Retained<AnyObject>> =
                msg_send![&*d, newTemporalScalerWithDevice: device];
            let raw = raw?;
            let usage = |name| -> TextureUsages {
                let usage: MTLTextureUsage = match name {
                    0 => msg_send![&*raw, colorTextureUsage],
                    1 => msg_send![&*raw, depthTextureUsage],
                    2 => msg_send![&*raw, motionTextureUsage],
                    _ => msg_send![&*raw, outputTextureUsage],
                };
                usages(usage)
            };
            let input_usage = usage(0) | usage(1) | usage(2);
            let output_usage = usage(3);
            if !limits.input_usage.contains(input_usage)
                || !limits.output_usage.contains(output_usage)
            {
                eprintln!(
                    "gpu: MetalFX's scaler asks for texture usages beyond the limits it was \
                     reported with (inputs {input_usage:?}, output {output_usage:?}); not used"
                );
                return None;
            }
            Some(PlatformUpscaler {
                raw,
                desc: *desc,
                input_usage,
                output_usage,
            })
        })
    }
}

impl CommandEncoder {
    /// Reconstructs and upscales one frame into `inputs.output`: its own step between passes,
    /// like a copy, never inside a render pass.
    pub fn platform_upscale(
        &mut self,
        upscaler: &mut PlatformUpscaler,
        inputs: &PlatformUpscaleInputs<'_>,
    ) {
        // A destroyed or invalid input or output: not recorded (`DeviceErrors::uses`).
        let textures = [
            Some(inputs.color),
            Some(inputs.depth),
            Some(inputs.motion),
            inputs.reactive,
            inputs.exposure,
            Some(inputs.output),
        ];
        for texture in textures.into_iter().flatten() {
            if !self.named(texture.life(), || {
                "a texture of the platform upscaler".into()
            }) {
                return;
            }
        }
        let desc = upscaler.desc;
        let check = |texture: &Texture, usage: TextureUsages, what: &str| {
            assert!(
                texture.usage().contains(usage),
                "gpu: the platform upscaler's {what} was made without the usages it needs \
                 ({usage:?}; it has {:?})",
                texture.usage()
            );
        };
        check(inputs.color, upscaler.input_usage, "colour");
        check(inputs.depth, upscaler.input_usage, "depth");
        check(inputs.motion, upscaler.input_usage, "motion");
        check(inputs.output, upscaler.output_usage, "output");
        assert_eq!(
            (inputs.output.width(), inputs.output.height()),
            (desc.output.width, desc.output.height),
            "gpu: the platform upscaler's output is not the size it was made for"
        );
        assert!(
            inputs.input_size.width <= desc.max_input.width
                && inputs.input_size.height <= desc.max_input.height,
            "gpu: the platform upscaler's input is larger than it was made for"
        );
        assert_eq!(
            inputs.reactive.is_some(),
            desc.reactive.is_some(),
            "gpu: a reactive mask each frame exactly when the upscaler was made with one"
        );
        for texture in [inputs.color, inputs.depth, inputs.motion]
            .into_iter()
            .chain(inputs.reactive)
            .chain(inputs.exposure)
        {
            self.first_use(texture, First::Use);
        }
        let all = if inputs.output.is_one_image() {
            First::WriteAll
        } else {
            First::Use
        };
        self.first_use(inputs.output, all);
        let texture = |t: &Texture| -> *const AnyObject {
            let raw: &ProtocolObject<dyn MTLTexture> = t.raw();
            let object: &AnyObject = raw.as_ref();
            object
        };
        let s = &*upscaler.raw;
        // SAFETY: MTLFXTemporalScaler's per-frame properties and encode, with the types of
        // MTLFXTemporalScaler.h. The textures stay alive: the command buffer retains what it
        // encodes, and the caller's `Texture`s outlive the call.
        unsafe {
            let _: () = msg_send![s, setColorTexture: texture(inputs.color)];
            let _: () = msg_send![s, setDepthTexture: texture(inputs.depth)];
            let _: () = msg_send![s, setMotionTexture: texture(inputs.motion)];
            let _: () = msg_send![s, setOutputTexture: texture(inputs.output)];
            let exposure = inputs.exposure.map_or(std::ptr::null(), texture);
            let _: () = msg_send![s, setExposureTexture: exposure];
            if let Some(reactive) = inputs.reactive {
                let _: () = msg_send![s, setReactiveMaskTexture: texture(reactive)];
            }
            if desc.dynamic_scale.is_some() {
                let _: () = msg_send![s, setInputContentWidth: inputs.input_size.width as usize];
                let _: () = msg_send![s, setInputContentHeight: inputs.input_size.height as usize];
            }
            let _: () = msg_send![s, setJitterOffsetX: inputs.jitter_px[0]];
            let _: () = msg_send![s, setJitterOffsetY: inputs.jitter_px[1]];
            let _: () = msg_send![s, setMotionVectorScaleX: inputs.motion_scale[0]];
            let _: () = msg_send![s, setMotionVectorScaleY: inputs.motion_scale[1]];
            let _: () = msg_send![s, setDepthReversed: inputs.depth_reversed];
            let _: () = msg_send![s, setReset: inputs.reset];
            // Bloom's open encoders end first (`raw` ends the blit); render and compute passes
            // are already ended, being borrows of the encoder.
            let commands: &ProtocolObject<dyn MTLCommandBuffer> = self.raw();
            let commands: &AnyObject = commands.as_ref();
            let _: () = msg_send![s, encodeToCommandBuffer: commands];
        }
    }
}
