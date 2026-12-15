// `static mut` is intentional throughout this FFI surface — Perry calls
// us from a single OS thread (the UIKit main run-loop), so the engine
// singleton + view/window scratch state never race. The 2024 lint
// flagging `&UI_VIEW`-style accesses is a real concern in
// multi-threaded code, but inapplicable here. Suppress at the crate
// root to avoid a dozen noise lines in every build. Mirrors
// native/macos/src/lib.rs.
#![allow(static_mut_refs)]

use bloom_shared::gpu;
use bloom_shared::engine::EngineState;
use bloom_shared::renderer::Renderer;
use bloom_shared::string_header::str_from_header;

use objc2::encode::{Encode, Encoding, RefEncode};
use objc2::rc::{Allocated, Retained};
use objc2::runtime::{AnyClass, AnyObject, Bool, Sel};
use objc2::{msg_send, sel};

use raw_window_handle::{RawDisplayHandle, RawWindowHandle, UiKitDisplayHandle, UiKitWindowHandle};

use std::ffi::c_void;
use std::sync::OnceLock;

static mut ENGINE: OnceLock<EngineState> = OnceLock::new();
static mut UI_WINDOW: Option<Retained<AnyObject>> = None;
static mut UI_VIEW: Option<Retained<AnyObject>> = None;
static mut TOUCH_MAP: [*const c_void; 10] = [std::ptr::null(); 10];
static mut BUNDLE_PATH: Option<String> = None;
static mut SCREEN_SCALE: f64 = 1.0;
/// Surface pixels per point: `SCREEN_SCALE` times the game's `setSurfaceScale` (1 unless set).
static mut PIXEL_SCALE: f64 = 1.0;
/// UIInterfaceOrientationMask for the root view controller.
/// Default: all (0x1E). Set to landscape (0x18) from bloom_init_window when width > height.
static mut ORIENTATION_MASK: u64 = 0x1E; // UIInterfaceOrientationMaskAll

/// Resolve a relative asset path to the app bundle path.
fn resolve_path(path: &str) -> String {
    if path.starts_with('/') {
        return path.to_string();
    }
    unsafe {
        // A program may read files before bloom_init_window (module-level code runs first), so
        // the bundle path is looked up on first use, not only when the window opens.
        if BUNDLE_PATH.is_none() {
            BUNDLE_PATH = main_bundle_resource_path();
        }
        if let Some(ref base) = BUNDLE_PATH {
            format!("{}/{}", base, path)
        } else {
            path.to_string()
        }
    }
}

/// `NSBundle.mainBundle.resourcePath`, or None if it is unavailable.
fn main_bundle_resource_path() -> Option<String> {
    unsafe {
        let bundle_cls = AnyClass::get(c"NSBundle")?;
        let main_bundle: Retained<AnyObject> = msg_send![bundle_cls, mainBundle];
        let resource_path: *const AnyObject = msg_send![&*main_bundle, resourcePath];
        if resource_path.is_null() {
            return None;
        }
        let utf8: *const u8 = msg_send![&*resource_path, UTF8String];
        if utf8.is_null() {
            return None;
        }
        std::ffi::CStr::from_ptr(utf8 as *const i8)
            .to_str()
            .ok()
            .map(|s| s.to_string())
    }
}

fn engine() -> &'static mut EngineState {
    unsafe { ENGINE.get_mut().expect("Engine not initialized") }
}
/// Asset-path hook for define_core_ffi! — routes through this platform's
/// resolve_path (relative paths don't resolve from the app working dir here).
fn bloom_resolve_asset_path(path: &str) -> std::borrow::Cow<'_, str> {
    // (a path in a download pack, once the pack is on the device: app_services::asset_packs)
    bloom_shared::app_services::asset_packs::resolve(path, std::borrow::Cow::Owned(resolve_path(path)))
}

// The full shared (non-physics) FFI surface. See bloom_shared::ffi_core
// docs for the contract; tools/validate-ffi.js checks parity in CI.
bloom_shared::define_core_ffi!();

// ============================================================
// CG types with objc2 Encode
// ============================================================

#[repr(C)]
#[derive(Copy, Clone)]
struct CGPoint {
    x: f64,
    y: f64,
}

unsafe impl Encode for CGPoint {
    const ENCODING: Encoding = Encoding::Struct("CGPoint", &[Encoding::Double, Encoding::Double]);
}
unsafe impl RefEncode for CGPoint {
    const ENCODING_REF: Encoding = Encoding::Pointer(&Self::ENCODING);
}

#[repr(C)]
#[derive(Copy, Clone)]
struct CGSize {
    width: f64,
    height: f64,
}

unsafe impl Encode for CGSize {
    const ENCODING: Encoding = Encoding::Struct("CGSize", &[Encoding::Double, Encoding::Double]);
}
unsafe impl RefEncode for CGSize {
    const ENCODING_REF: Encoding = Encoding::Pointer(&Self::ENCODING);
}

#[repr(C)]
#[derive(Copy, Clone)]
struct CGRect {
    origin: CGPoint,
    size: CGSize,
}

unsafe impl Encode for CGRect {
    const ENCODING: Encoding = Encoding::Struct("CGRect", &[CGPoint::ENCODING, CGSize::ENCODING]);
}
unsafe impl RefEncode for CGRect {
    const ENCODING_REF: Encoding = Encoding::Pointer(&Self::ENCODING);
}

#[repr(C)]
#[derive(Copy, Clone)]
struct UIEdgeInsets {
    top: f64,
    left: f64,
    bottom: f64,
    right: f64,
}

unsafe impl Encode for UIEdgeInsets {
    const ENCODING: Encoding = Encoding::Struct(
        "UIEdgeInsets",
        &[Encoding::Double, Encoding::Double, Encoding::Double, Encoding::Double],
    );
}
unsafe impl RefEncode for UIEdgeInsets {
    const ENCODING_REF: Encoding = Encoding::Pointer(&Self::ENCODING);
}

// ============================================================
// ObjC runtime
// ============================================================

extern "C" {
    fn objc_allocateClassPair(
        superclass: *const AnyClass,
        name: *const u8,
        extra_bytes: usize,
    ) -> *mut AnyClass;
    fn objc_registerClassPair(cls: *mut AnyClass);
    fn class_addMethod(cls: *mut AnyClass, sel: Sel, imp: *const c_void, types: *const u8) -> bool;

    fn CFRunLoopRunInMode(mode: *const c_void, seconds: f64, return_after: u8) -> i32;
    static kCFRunLoopDefaultMode: *const c_void;
}

fn pump_run_loop(seconds: f64) {
    unsafe {
        CFRunLoopRunInMode(kCFRunLoopDefaultMode, seconds, 0);
    }
}

// ============================================================
// Register BloomMetalView — UIView subclass with +layerClass = CAMetalLayer
// ============================================================

unsafe extern "C" fn bloom_layer_class(_cls: *const c_void, _sel: Sel) -> *const c_void {
    AnyClass::get(c"CAMetalLayer").unwrap() as *const AnyClass as *const c_void
}

unsafe extern "C" fn bloom_touches_began(
    _this: *mut c_void,
    _sel: Sel,
    touches: *const AnyObject,
    _event: *const AnyObject,
) {
    handle_touches(touches, TouchPhase::Began);
}

unsafe extern "C" fn bloom_touches_moved(
    _this: *mut c_void,
    _sel: Sel,
    touches: *const AnyObject,
    _event: *const AnyObject,
) {
    handle_touches(touches, TouchPhase::Moved);
}

unsafe extern "C" fn bloom_touches_ended(
    _this: *mut c_void,
    _sel: Sel,
    touches: *const AnyObject,
    _event: *const AnyObject,
) {
    handle_touches(touches, TouchPhase::Ended);
}

unsafe extern "C" fn bloom_touches_cancelled(
    _this: *mut c_void,
    _sel: Sel,
    touches: *const AnyObject,
    _event: *const AnyObject,
) {
    handle_touches(touches, TouchPhase::Ended);
}

enum TouchPhase {
    Began,
    Moved,
    Ended,
}

unsafe fn handle_touches(touches: *const AnyObject, phase: TouchPhase) {
    if touches.is_null() {
        return;
    }

    let view_ptr: *const AnyObject = match UI_VIEW.as_ref() {
        Some(v) => Retained::as_ptr(v),
        None => std::ptr::null(),
    };

    let enumerator: Retained<AnyObject> = msg_send![&*touches, objectEnumerator];
    loop {
        let touch: *const AnyObject = msg_send![&*enumerator, nextObject];
        if touch.is_null() {
            break;
        }

        let touch_id = touch as *const c_void;
        let loc: CGPoint = msg_send![&*touch, locationInView: view_ptr];

        let index = match phase {
            TouchPhase::Began => {
                let mut slot = None;
                for i in 0..10 {
                    if TOUCH_MAP[i].is_null() {
                        TOUCH_MAP[i] = touch_id;
                        slot = Some(i);
                        break;
                    }
                }
                match slot {
                    Some(i) => i,
                    None => continue,
                }
            }
            TouchPhase::Moved => match TOUCH_MAP.iter().position(|&p| p == touch_id) {
                Some(i) => i,
                None => continue,
            },
            TouchPhase::Ended => match TOUCH_MAP.iter().position(|&p| p == touch_id) {
                Some(i) => {
                    TOUCH_MAP[i] = std::ptr::null();
                    i
                }
                None => continue,
            },
        };

        if let Some(eng) = ENGINE.get_mut() {
            let active = !matches!(phase, TouchPhase::Ended);
            // Scale touch from points to pixels to match getScreenWidth/Height
            let sx = loc.x * PIXEL_SCALE;
            let sy = loc.y * PIXEL_SCALE;
            eng.input.set_touch(index, sx, sy, active);

            if index == 0 {
                eng.input.set_mouse_position(sx, sy);
                if active {
                    eng.input.set_mouse_button_down(0);
                } else {
                    eng.input.set_mouse_button_up(0);
                }
            }
        }
    }
}

/// The pointer without a click (Mac Catalyst, an iPad with a trackpad or a mouse): a hover gesture on
/// the view. A click and a drag come as touch 0 (`handle_touches`), which this leaves alone.
unsafe extern "C" fn bloom_hover(_this: *mut c_void, _sel: Sel, recognizer: *const AnyObject) {
    if recognizer.is_null() || !TOUCH_MAP[0].is_null() {
        return;
    }
    let view_ptr: *const AnyObject = match UI_VIEW.as_ref() {
        Some(v) => Retained::as_ptr(v),
        None => return,
    };
    let loc: CGPoint = msg_send![&*recognizer, locationInView: view_ptr];
    if let Some(eng) = ENGINE.get_mut() {
        eng.input.set_mouse_position(loc.x * PIXEL_SCALE, loc.y * PIXEL_SCALE);
    }
}

fn register_metal_view_class() {
    if AnyClass::get(c"BloomMetalView").is_some() {
        return;
    }

    unsafe {
        let superclass = AnyClass::get(c"UIView").unwrap();
        let cls = objc_allocateClassPair(
            superclass as *const AnyClass,
            b"BloomMetalView\0".as_ptr(),
            0,
        );
        if cls.is_null() {
            return;
        }

        extern "C" {
            fn object_getClass(obj: *const c_void) -> *mut AnyClass;
        }
        let meta = object_getClass(cls as *const c_void);

        class_addMethod(
            meta,
            sel!(layerClass),
            bloom_layer_class as *const c_void,
            b"#8@0:8\0".as_ptr(),
        );

        let touch_types = b"v32@0:8@16@24\0".as_ptr();
        class_addMethod(
            cls,
            sel!(touchesBegan:withEvent:),
            bloom_touches_began as *const c_void,
            touch_types,
        );
        class_addMethod(
            cls,
            sel!(touchesMoved:withEvent:),
            bloom_touches_moved as *const c_void,
            touch_types,
        );
        class_addMethod(
            cls,
            sel!(touchesEnded:withEvent:),
            bloom_touches_ended as *const c_void,
            touch_types,
        );
        class_addMethod(
            cls,
            sel!(touchesCancelled:withEvent:),
            bloom_touches_cancelled as *const c_void,
            touch_types,
        );
        class_addMethod(
            cls,
            sel!(bloomHover:),
            bloom_hover as *const c_void,
            b"v24@0:8@16\0".as_ptr(),
        );

        objc_registerClassPair(cls);
    }
}

// ============================================================
// Register BloomViewController — UIViewController with orientation lock
// ============================================================

unsafe extern "C" fn bloom_vc_supported_orientations(_this: *const c_void, _sel: Sel) -> u64 {
    unsafe { ORIENTATION_MASK }
}

fn register_view_controller_class() {
    if AnyClass::get(c"BloomViewController").is_some() {
        return;
    }

    unsafe {
        let superclass = AnyClass::get(c"UIViewController").unwrap();
        let cls = objc_allocateClassPair(
            superclass as *const AnyClass,
            b"BloomViewController\0".as_ptr(),
            0,
        );
        if cls.is_null() {
            return;
        }

        let sel = Sel::register(c"supportedInterfaceOrientations");
        class_addMethod(
            cls,
            sel,
            bloom_vc_supported_orientations as *const c_void,
            b"Q16@0:8\0".as_ptr(),
        );

        // Full-screen game: no status bar. Under the scene lifecycle the view controller
        // decides this (Info.plist UIStatusBarHidden only covers launch).
        unsafe extern "C" fn bloom_vc_prefers_status_bar_hidden(_this: *mut c_void, _sel: Sel) -> Bool {
            Bool::YES
        }
        class_addMethod(
            cls,
            Sel::register(c"prefersStatusBarHidden"),
            bloom_vc_prefers_status_bar_hidden as *const c_void,
            b"B16@0:8\0".as_ptr(),
        );

        // Games keep the thumbs near the screen edges: a swipe there first shows the home indicator / control
        // centre handle, and only a second swipe leaves the app (UIRectEdgeAll = 15).
        class_addMethod(
            cls,
            Sel::register(c"preferredScreenEdgesDeferringSystemGestures"),
            bloom_vc_deferred_edges as *const c_void,
            b"Q16@0:8\0".as_ptr(),
        );
        class_addMethod(
            cls,
            Sel::register(c"prefersHomeIndicatorAutoHidden"),
            bloom_vc_yes as *const c_void,
            b"B16@0:8\0".as_ptr(),
        );

        objc_registerClassPair(cls);
    }
}

unsafe extern "C" fn bloom_vc_deferred_edges(_this: *const c_void, _sel: Sel) -> u64 {
    15
}

unsafe extern "C" fn bloom_vc_yes(_this: *const c_void, _sel: Sel) -> bool {
    true
}

// ============================================================
// Scene delegate — creates UIWindow + Metal view + wgpu engine
// ============================================================

/// sceneWillEnterForeground: / sceneDidBecomeActive: set up the window if
/// scene:willConnectToSession:connectionOptions: has not: UIKit (iOS 26.5 simulator) never sends
/// that one to this runtime-registered delegate, while the activation callbacks do arrive.
unsafe extern "C" fn scene_activates(_this: *mut c_void, _sel: Sel, scene: *const AnyObject) {
    if !scene.is_null() && ENGINE.get().is_none() {
        perry_scene_will_connect(scene as *const c_void);
    }
}

unsafe extern "C" fn scene_will_connect(
    _this: *mut c_void,
    _sel: Sel,
    scene: *const AnyObject,
    _session: *const AnyObject,
    _options: *const AnyObject,
) {
    if scene.is_null() {
        return;
    }
    // One window/engine setup for both lifecycles (see perry_scene_will_connect).
    perry_scene_will_connect(scene as *const c_void);
}

/// Called by the perry runtime's main() before UIApplicationMain to register
/// ObjC classes needed for the scene lifecycle.
#[no_mangle]
pub unsafe extern "C" fn perry_register_native_classes() {
    register_metal_view_class();
    register_view_controller_class();
    register_scene_delegate();
}

/// Whether the app's Info.plist declares a UIApplicationSceneManifest (scene lifecycle).
unsafe fn app_declares_scene_manifest() -> bool {
    let Some(bundle_cls) = AnyClass::get(c"NSBundle") else {
        return false;
    };
    let bundle: *const AnyObject = msg_send![bundle_cls, mainBundle];
    if bundle.is_null() {
        return false;
    }
    let Some(string_cls) = AnyClass::get(c"NSString") else {
        return false;
    };
    let key: *const AnyObject =
        msg_send![string_cls, stringWithUTF8String: c"UIApplicationSceneManifest".as_ptr()];
    let value: *const AnyObject = msg_send![&*bundle, objectForInfoDictionaryKey: key];
    !value.is_null()
}

/// Called by the runtime's scene delegate when the UIWindowScene connects.
/// This runs on the main thread — safe for all UIKit operations.
#[no_mangle]
pub unsafe extern "C" fn perry_scene_will_connect(scene: *const c_void) {
    // iOS 27 terminates apps linked against its SDK that don't adopt the UIScene lifecycle
    // (_UIApplicationEvaluateRuntimeIssueForNoSceneLifecycleAdoption). An app whose Info.plist
    // declares a UIApplicationSceneManifest gets its window from PerrySceneDelegate; the app
    // delegate's sceneless call (scene = null, from didFinishLaunching) must then do nothing, or
    // ENGINE would be bound to a window that is never shown.
    if scene.is_null() && app_declares_scene_manifest() {
        return;
    }
    if ENGINE.get().is_some() {
        return;
    }
    let screen_cls = AnyClass::get(c"UIScreen").unwrap();
    let screen: Retained<AnyObject> = msg_send![screen_cls, mainScreen];
    let bounds: CGRect = msg_send![&*screen, bounds];
    let scale: f64 = msg_send![&*screen, scale];

    let pixel_width = (bounds.size.width * scale) as u32;
    let pixel_height = (bounds.size.height * scale) as u32;

    // Store scale for touch coordinate conversion (points → pixels)
    SCREEN_SCALE = scale;
    PIXEL_SCALE = scale;

    // Create UIWindow — attached to scene if available, otherwise plain
    let window_cls = AnyClass::get(c"UIWindow").unwrap();
    let window: Retained<AnyObject> = if !scene.is_null() {
        let w: Allocated<AnyObject> = msg_send![window_cls, alloc];
        msg_send![w, initWithWindowScene: scene as *const AnyObject]
    } else {
        let w: Allocated<AnyObject> = msg_send![window_cls, alloc];
        msg_send![w, initWithFrame: bounds]
    };

    // Create BloomViewController (with orientation lock support)
    let vc_cls = AnyClass::get(c"BloomViewController")
        .unwrap_or_else(|| AnyClass::get(c"UIViewController").unwrap());
    let vc: Allocated<AnyObject> = msg_send![vc_cls, alloc];
    let vc: Retained<AnyObject> = msg_send![vc, init];

    // Create BloomMetalView
    let view_cls = AnyClass::get(c"BloomMetalView").unwrap();
    let view: Allocated<AnyObject> = msg_send![view_cls, alloc];
    let view: Retained<AnyObject> = msg_send![view, initWithFrame: bounds];

    // Set background to black
    let color_cls = AnyClass::get(c"UIColor").unwrap();
    let black: Retained<AnyObject> = msg_send![color_cls, blackColor];
    let _: () = msg_send![&*view, setBackgroundColor: &*black];

    // Configure CAMetalLayer
    let layer: Retained<AnyObject> = msg_send![&*view, layer];
    let drawable_size = CGSize {
        width: pixel_width as f64,
        height: pixel_height as f64,
    };
    let _: () = msg_send![&*layer, setDrawableSize: drawable_size];
    let _: () = msg_send![&*layer, setContentsScale: scale];
    let _: () = msg_send![&*layer, setOpaque: Bool::YES];

    // Enable touches
    let _: () = msg_send![&*view, setUserInteractionEnabled: Bool::YES];
    let _: () = msg_send![&*view, setMultipleTouchEnabled: Bool::YES];
    // The pointer between clicks (UIHoverGestureRecognizer: iOS 13 and later, Mac Catalyst).
    if let Some(hover_cls) = AnyClass::get(c"UIHoverGestureRecognizer") {
        let hover: Allocated<AnyObject> = msg_send![hover_cls, alloc];
        let hover: Retained<AnyObject> =
            msg_send![hover, initWithTarget: &*view, action: sel!(bloomHover:)];
        let _: () = msg_send![&*view, addGestureRecognizer: &*hover];
    }

    // Set up window hierarchy
    let _: () = msg_send![&*vc, setView: &*view];
    let _: () = msg_send![&*window, setRootViewController: &*vc];
    let _: () = msg_send![&*window, makeKeyAndVisible];

    // Store references
    UI_VIEW = Some(view.clone());
    UI_WINDOW = Some(window);
    bloom_shared::app_services::apple::install_uikit_lifecycle();
    create_haptics();

    // Create wgpu surface and engine
    let instance = gpu::Instance::new(gpu::InstanceDescriptor {
        backends: gpu::Backends::METAL,
        ..bloom_shared::gpu_env::descriptor()
    });

    let view_ptr = Retained::as_ptr(&view) as *mut c_void;
    let handle = UiKitWindowHandle::new(std::ptr::NonNull::new(view_ptr).unwrap());
    let raw = RawWindowHandle::UiKit(handle);
    let surface = instance
        .create_surface_unsafe(gpu::SurfaceTargetUnsafe::RawHandle {
            raw_display_handle: Some(RawDisplayHandle::UiKit(UiKitDisplayHandle::new())),
            raw_window_handle: raw,
        })
        .expect("Failed to create wgpu surface");

    let adapter = pollster_block_on(instance.request_adapter(&gpu::RequestAdapterOptions {
        compatible_surface: Some(&surface),
        power_preference: gpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .expect("No GPU adapter found");

    let negotiated = request_renderer_device(&adapter);
    let negotiation_report = negotiated.report.report_json();
    eprintln!("[bloom-ios] renderer device negotiation = {negotiation_report}");
    let device = negotiated.device;
    let queue = negotiated.queue;

    let surface_caps = surface.get_capabilities(&adapter);
    let format = surface_caps
        .formats
        .iter()
        .find(|f| f.is_srgb())
        .copied()
        .unwrap_or(surface_caps.formats[0]);

    let surface_config = gpu::SurfaceConfiguration {
        // COPY_SRC (where the surface offers it, as Metal does): bloom_take_screenshot reads
        // the swapchain back, and without the flag the copy is a validation error that aborts.
        usage: gpu::TextureUsages::RENDER_ATTACHMENT
            | (surface_caps.usages & gpu::TextureUsages::COPY_SRC),
        format,
        width: pixel_width,
        height: pixel_height,
        present_mode: gpu::PresentMode::Fifo,
        alpha_mode: surface_caps.alpha_modes[0],
        view_formats: vec![],
        desired_maximum_frame_latency: 2,
    };
    surface.configure(&device, &surface_config);

    // Before the first pipeline: the app's cooked shaders, if it ships them.
    // A pack the options name (`gpu_env`, `BGPU_*`) comes in place of the app's; strict holds.
    let options = bloom_shared::gpu_env::options().or(gpu::Options::from_env());
    gpu::use_bundled_shader_pack(&options.shaders);
    let mut renderer = Renderer::new(
        device,
        queue,
        surface,
        surface_config,
        pixel_width,
        pixel_height,
    );
    renderer.set_device_negotiation_report(negotiation_report);
    let _ = ENGINE.set(EngineState::new(renderer));
}

fn register_scene_delegate() {
    if AnyClass::get(c"PerrySceneDelegate").is_some() {
        return;
    }

    unsafe {
        let superclass = AnyClass::get(c"UIResponder").unwrap();
        let cls = objc_allocateClassPair(
            superclass as *const AnyClass,
            b"PerrySceneDelegate\0".as_ptr(),
            0,
        );
        if cls.is_null() {
            return;
        }

        // scene:willConnectToSession:connectionOptions:
        let sel = Sel::register(c"scene:willConnectToSession:connectionOptions:");
        let types = b"v48@0:8@16@24@32\0".as_ptr();
        class_addMethod(cls, sel, scene_will_connect as *const c_void, types);

        for name in [c"sceneWillEnterForeground:", c"sceneDidBecomeActive:"] {
            class_addMethod(cls, Sel::register(name), scene_activates as *const c_void, b"v24@0:8@16\0".as_ptr());
        }

        // Add UIWindowSceneDelegate protocol
        extern "C" {
            fn objc_getProtocol(name: *const u8) -> *const c_void;
        }
        let protocol = objc_getProtocol(b"UIWindowSceneDelegate\0".as_ptr());
        if !protocol.is_null() {
            extern "C" {
                fn class_addProtocol(cls: *mut AnyClass, protocol: *const c_void) -> bool;
            }
            class_addProtocol(cls, protocol);
        }

        objc_registerClassPair(cls);
    }
}

// ============================================================
// Minimal pollster
// ============================================================

fn pollster_block_on<F: std::future::Future>(future: F) -> F::Output {
    use std::pin::Pin;
    use std::sync::Arc;
    use std::task::{Context, Poll, Wake, Waker};
    struct NoopWaker;
    impl Wake for NoopWaker {
        fn wake(self: Arc<Self>) {}
    }
    let waker = Waker::from(Arc::new(NoopWaker));
    let mut cx = Context::from_waker(&waker);
    let mut future = unsafe { Pin::new_unchecked(Box::new(future)) };
    loop {
        match future.as_mut().poll(&mut cx) {
            Poll::Ready(result) => return result,
            Poll::Pending => {
                pump_run_loop(0.001);
            }
        }
    }
}

fn request_renderer_device(
    adapter: &gpu::Adapter,
) -> bloom_shared::renderer::device_negotiation::NegotiatedDevice {
    // Some iPhones advertise experimental ray query but reject it during Metal
    // device creation. The shared planner's featureless retry preserves that
    // established startup fallback while keeping both requests bounded to the
    // renderer's active full-layout contract.
    let force_sw_gi = std::env::var("BLOOM_FORCE_SW_GI")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    pollster_block_on(
        bloom_shared::renderer::device_negotiation::request_device_with_fallback(
            adapter,
            bloom_shared::renderer::device_negotiation::DeviceRequestOptions {
                allow_ray_query: !force_sw_gi,
                profile:
                    bloom_shared::renderer::device_negotiation::DeviceRequestProfile::NativeFull,
            },
        ),
    )
    .unwrap_or_else(|error| panic!("Failed to create renderer device: {error}"))
}

// ============================================================
// FFI entry points
// ============================================================

#[no_mangle]
pub extern "C" fn bloom_init_window(
    _width: f64,
    _height: f64,
    title_ptr: *const u8,
    _fullscreen: f64,
) {
    let _title = str_from_header(title_ptr);

    // Set orientation mask based on requested dimensions
    // width > height → landscape, otherwise all orientations
    if _width > _height {
        unsafe {
            ORIENTATION_MASK = 0x18;
        } // UIInterfaceOrientationMaskLandscape
    }

    // Register ObjC classes for the scene delegate (window/view creation)
    register_metal_view_class();
    register_view_controller_class();
    register_scene_delegate();

    // Signal the main thread that our ObjC classes are ready.
    // UIApplicationMain (on main thread) waits for this before starting.
    extern "C" {
        fn perry_ios_classes_registered();
    }
    unsafe {
        perry_ios_classes_registered();
    }

    // Debug: write marker to confirm we reached this point
    let _ = std::fs::write("/tmp/bloom_checkpoint_1.txt", "classes registered\n");

    // Get app bundle path for resolving relative asset paths
    unsafe {
        BUNDLE_PATH = main_bundle_resource_path();
    }

    // With --features ios-game-loop, this function runs on the game thread.
    // UIApplicationMain runs on the main thread. The runtime's scene delegate
    // calls perry_scene_will_connect() which creates the window, view, wgpu
    // surface, and ENGINE — all on the main thread. We just wait for it.
    unsafe {
        for _ in 0..1000 {
            if ENGINE.get().is_some() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }

    if unsafe { ENGINE.get().is_none() } {
        panic!(
            "[bloom-ios] Engine not initialized after 10s. \
                Compile with: perry compile --target ios-simulator --features ios-game-loop"
        );
    }
}

/// Attach the engine to a host-owned `UIView*` instead of creating its
/// own UIWindow (PerryTS/perry#5519). `handle` is the raw `UIView*` the
/// host (Perry UI's `BloomView`) owns; `width`/`height` are its size in
/// points. Returns 1.0 on success, 0.0 on a null/invalid handle or if
/// surface bring-up failed. Idempotent once attached.
///
/// HiDPI: callers wanting full backing resolution should pass the pixel
/// size (points × `UIScreen.scale`); this path uses `width`/`height` as
/// the drawable size directly.
#[no_mangle]
pub extern "C" fn bloom_attach_native(handle: i64, width: f64, height: f64) -> f64 {
    if handle == 0 {
        return 0.0;
    }
    if unsafe { ENGINE.get() }.is_some() {
        return 1.0;
    }
    let Some(view_nn) = std::ptr::NonNull::new(handle as *mut c_void) else {
        return 0.0;
    };
    let target = {
        let h = UiKitWindowHandle::new(view_nn);
        gpu::SurfaceTargetUnsafe::RawHandle {
            raw_display_handle: Some(RawDisplayHandle::UiKit(UiKitDisplayHandle::new())),
            raw_window_handle: RawWindowHandle::UiKit(h),
        }
    };
    match unsafe {
        bloom_shared::attach::attach_engine(
            target,
            bloom_shared::attach::AttachParams {
                backends: gpu::Backends::METAL,
                logical_w: width as u32,
                logical_h: height as u32,
                physical_w: (width as u32).max(1),
                physical_h: (height as u32).max(1),
                format: bloom_shared::attach::FormatPreference::Srgb,
            },
        )
    } {
        Ok(es) => {
            unsafe {
                let _ = ENGINE.set(es);
            }
            1.0
        }
        Err(_) => 0.0,
    }
}

/// Resize the engine's surface (#70 parity; used by host-driven
/// BloomViews on layout changes). `phys_*` physical px, `log_*` logical.
#[no_mangle]
pub extern "C" fn bloom_resize(phys_w: f64, phys_h: f64, log_w: f64, log_h: f64) {
    if let Some(eng) = unsafe { ENGINE.get_mut() } {
        eng.renderer
            .resize(phys_w as u32, phys_h as u32, log_w as u32, log_h as u32);
    }
}

/// HWND host-embed (#70) — Windows only; a no-op here for FFI-manifest
/// parity. Non-Windows hosts attach via `bloom_attach_native`.
#[no_mangle]
pub extern "C" fn bloom_attach_hwnd(_hwnd_bits: f64, _width: f64, _height: f64) {}

#[no_mangle]
pub extern "C" fn bloom_close_window() {
    unsafe {
        UI_VIEW = None;
        UI_WINDOW = None;
    }
}

#[no_mangle]
pub extern "C" fn bloom_window_should_close() -> f64 {
    if engine().should_close {
        1.0
    } else {
        0.0
    }
}

/// Poll the first connected game controller (MFi / Xbox / PlayStation) through
/// the GameController framework and feed it into the shared input state.
///
/// iOS had NO gamepad support before this despite iPhone/iPad supporting MFi and
/// console controllers — the shared gamepad FFI read `engine().input`, which
/// nothing populated. Resolved dynamically via the ObjC runtime so no
/// GameController link dep is needed; a no-op when absent. Identical to the
/// macOS poll (compile-verified there); button/axis indices match the
/// tvOS/visionOS map. Values are ObjC `float`, read as `f32` (reading them as
/// `f64` is an ABI mismatch).
///
/// NOTE: compile-verified on the macOS twin; not yet run on an iOS device.
fn poll_game_controllers() {
    use objc2::runtime::{AnyClass, AnyObject, Bool};
    macro_rules! btn_down {
        ($btn:expr, $eng:expr, $idx:expr) => {{
            let b: Retained<AnyObject> = $btn;
            let pressed: Bool = msg_send![&*b, isPressed];
            if pressed.as_bool() {
                $eng.input.set_gamepad_button_down($idx);
            }
        }};
    }
    unsafe {
        let gc_cls = match AnyClass::get(c"GCController") {
            Some(c) => c,
            None => return,
        };
        let controllers: Retained<AnyObject> = msg_send![gc_cls, controllers];
        let count: usize = msg_send![&*controllers, count];
        if count == 0 {
            return; // no pad: leave any injected gamepad state untouched
        }
        let controller: Retained<AnyObject> = msg_send![&*controllers, objectAtIndex: 0usize];
        let extended: *mut AnyObject = msg_send![&*controller, extendedGamepad];
        if extended.is_null() {
            return;
        }
        let extended: &AnyObject = &*extended;

        let eng = engine();
        eng.input.reset_gamepad();
        eng.input.gamepad_available = true;

        let ls: Retained<AnyObject> = msg_send![extended, leftThumbstick];
        let ls_x: Retained<AnyObject> = msg_send![&*ls, xAxis];
        let ls_y: Retained<AnyObject> = msg_send![&*ls, yAxis];
        let lx: f32 = msg_send![&*ls_x, value];
        let ly: f32 = msg_send![&*ls_y, value];
        eng.input.set_gamepad_axis(0, lx);
        eng.input.set_gamepad_axis(1, -ly);
        let rs: Retained<AnyObject> = msg_send![extended, rightThumbstick];
        let rs_x: Retained<AnyObject> = msg_send![&*rs, xAxis];
        let rs_y: Retained<AnyObject> = msg_send![&*rs, yAxis];
        let rx: f32 = msg_send![&*rs_x, value];
        let ry: f32 = msg_send![&*rs_y, value];
        eng.input.set_gamepad_axis(2, rx);
        eng.input.set_gamepad_axis(3, -ry);

        btn_down!(msg_send![extended, buttonA], eng, 0);
        btn_down!(msg_send![extended, buttonB], eng, 1);
        btn_down!(msg_send![extended, buttonX], eng, 2);
        btn_down!(msg_send![extended, buttonY], eng, 3);
        btn_down!(msg_send![extended, leftShoulder], eng, 4);
        btn_down!(msg_send![extended, rightShoulder], eng, 5);
        let dpad: Retained<AnyObject> = msg_send![extended, dpad];
        btn_down!(msg_send![&*dpad, up], eng, 12);
        btn_down!(msg_send![&*dpad, down], eng, 13);
        btn_down!(msg_send![&*dpad, left], eng, 14);
        btn_down!(msg_send![&*dpad, right], eng, 15);

        let lt: Retained<AnyObject> = msg_send![extended, leftTrigger];
        let rt: Retained<AnyObject> = msg_send![extended, rightTrigger];
        let ltv: f32 = msg_send![&*lt, value];
        let rtv: f32 = msg_send![&*rt, value];
        eng.input.set_gamepad_axis(4, ltv);
        eng.input.set_gamepad_axis(5, rtv);
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CMAcceleration { x: f64, y: f64, z: f64 }
unsafe impl Encode for CMAcceleration {
    const ENCODING: Encoding = Encoding::Struct("?", &[Encoding::Double, Encoding::Double, Encoding::Double]);
}

static mut MOTION_MANAGER: Option<Retained<AnyObject>> = None;
static MOTION_TRIED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Read the accelerometer (pull mode) into the shared gravity value: getDeviceGravity().
fn poll_device_gravity() {
    unsafe {
        if !MOTION_TRIED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            if let Some(cls) = AnyClass::get(c"CMMotionManager") {
                let m: Allocated<AnyObject> = msg_send![cls, alloc];
                let m: Retained<AnyObject> = msg_send![m, init];
                let ok: Bool = msg_send![&*m, isAccelerometerAvailable];
                if ok.as_bool() {
                    let _: () = msg_send![&*m, setAccelerometerUpdateInterval: 1.0f64 / 60.0];
                    let _: () = msg_send![&*m, startAccelerometerUpdates];
                    MOTION_MANAGER = Some(m);
                }
            }
        }
        #[allow(static_mut_refs)]
        if let Some(m) = MOTION_MANAGER.as_ref() {
            let data: *const AnyObject = msg_send![&**m, accelerometerData];
            if !data.is_null() {
                let a: CMAcceleration = msg_send![data, acceleration];
                bloom_shared::display::set_device_gravity(a.x as f32, a.y as f32, a.z as f32);
            }
        }
    }
}

// ---- EN-031 on a phone: `gamepadRumble` plays a UIKit impact tap (light / medium / heavy by strength) ----
// The generators are made on the main thread (with the window) and fired there too, via
// performSelectorOnMainThread, since UIKit feedback must happen on the main thread. A device without a
// Taptic Engine (iPad, Apple TV) simply does nothing.
static mut HAPTICS: [Option<Retained<AnyObject>>; 3] = [None, None, None];

unsafe fn create_haptics() {
    if let Some(cls) = AnyClass::get(c"UIImpactFeedbackGenerator") {
        for style in 0..3usize {
            let g: Allocated<AnyObject> = msg_send![cls, alloc];
            let g: Retained<AnyObject> = msg_send![g, initWithStyle: style as isize];
            let _: () = msg_send![&*g, prepare];
            HAPTICS[style] = Some(g);
        }
    }
}

fn poll_haptics() {
    unsafe {
        let inp = &mut engine().input;
        if inp.rumble[2] <= 0.0 { return; }
        let strength = inp.rumble[0].max(inp.rumble[1]);
        inp.rumble = [0.0, 0.0, 0.0];
        if strength < 0.05 { return; }
        let style = if strength > 0.66 { 2 } else if strength > 0.33 { 1 } else { 0 };
        #[allow(static_mut_refs)]
        if let Some(g) = HAPTICS[style].as_ref() {
            let nil: *const AnyObject = std::ptr::null();
            let _: () = msg_send![&**g, performSelectorOnMainThread: sel!(impactOccurred), withObject: nil, waitUntilDone: Bool::NO];
        }
    }
}

#[no_mangle]
pub extern "C" fn bloom_begin_drawing() {
    // In the background no GPU work may be submitted (iOS refuses it and may kill the app):
    // the game thread waits here until the app is back in front (app_services::app_state).
    bloom_shared::app_services::app_state::frame_gate_enter(|| {
        if let Some(eng) = unsafe { ENGINE.get_mut() } {
            let _ = eng.renderer.device.poll(gpu::PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(1)),
            });
        }
    });
    // No run loop pumping needed — UIApplicationMain handles the main run loop
    // on its own thread. The game runs on the game thread.

    // Poll a connected controller before either begin_frame path below.
    poll_game_controllers();
    // A hardware keyboard and the mouse's other buttons (Mac Catalyst, iPads).
    bloom_shared::apple_keyboard_mouse::poll(&mut engine().input);
    // pads 1..=3 (local multiplayer); pad 0 above is untouched
    bloom_shared::apple_pads::poll_extra_pads(
        &mut engine().input,
        bloom_shared::apple_pads::Pad0Rule::FirstIfExtended,
    );
    poll_device_gravity();
    poll_haptics();

    // Update drawable size to match actual view bounds (handles orientation changes)
    unsafe {
        if let Some(view) = &UI_VIEW {
            let view_ptr = Retained::as_ptr(view);
            let layer: Retained<AnyObject> = msg_send![&*view_ptr, layer];
            let view_bounds: CGRect = msg_send![&*view_ptr, bounds];
            // The view's own display scale and safe area, not UIScreen.mainScreen's:
            // on a device with two displays (iPhone Duo) the main screen is
            // ambiguous, and the safe area follows rotation, split view and the
            // device opening or closing. Published for getDisplayScale() /
            // getSafeAreaInset(), in the pixels getScreenWidth() reports.
            let traits: *const AnyObject = msg_send![&*view_ptr, traitCollection];
            if !traits.is_null() {
                let display_scale: f64 = msg_send![&*traits, displayScale];
                if display_scale.is_finite() && display_scale > 0.0 {
                    SCREEN_SCALE = display_scale;
                }
            }
            let insets: UIEdgeInsets = msg_send![&*view_ptr, safeAreaInsets];
            // (opt-in, setSurfaceScale: a drawable smaller than the display, scaled up by the system)
            PIXEL_SCALE = SCREEN_SCALE * bloom_shared::display::surface_scale();
            bloom_shared::display::set_display_scale(PIXEL_SCALE);
            bloom_shared::display::set_safe_area_insets(
                insets.top * PIXEL_SCALE,
                insets.right * PIXEL_SCALE,
                insets.bottom * PIXEL_SCALE,
                insets.left * PIXEL_SCALE,
            );
            let scale = PIXEL_SCALE;
            let pw = (view_bounds.size.width * scale) as u32;
            let ph = (view_bounds.size.height * scale) as u32;
            let eng = engine();
            if pw > 0 && ph > 0 && (pw != eng.renderer.width() || ph != eng.renderer.height()) {
                let ds = CGSize {
                    width: pw as f64,
                    height: ph as f64,
                };
                let _: () = msg_send![&*layer, setDrawableSize: ds];
                eng.renderer.resize(pw, ph, pw, ph);
            } else {
                eng.begin_frame();
                return;
            }
        }
    }
    engine().begin_frame();
}

#[no_mangle]
pub extern "C" fn bloom_end_drawing() {
    engine().end_frame();
    bloom_shared::app_services::app_state::frame_gate_leave();
}

// ============================================================
// Keyboard input
// ============================================================

// ============================================================
// Mouse input
// ============================================================

// ============================================================
// Shape drawing
// ============================================================

// ============================================================
// Text
// ============================================================

// ============================================================
// Textures
// ============================================================

// ============================================================
// Camera 2D
// ============================================================

// ============================================================
// 3D Camera and Drawing
// ============================================================

// ============================================================
// Joint test (skeletal animation debug)
// ============================================================

// ============================================================
// Lighting
// ============================================================

// ============================================================
// Models
// ============================================================

// ============================================================
// Phase 1c — material system FFI
// ============================================================

// ============================================================
// CoreAudio (iOS) — RemoteIO Audio Unit
// ============================================================

type AudioUnit = *mut c_void;
type OSStatus = i32;
type AudioUnitPropertyID = u32;
type AudioUnitScope = u32;
type AudioUnitElement = u32;

#[repr(C)]
#[derive(Clone, Copy)]
struct AudioComponentDescription {
    component_type: u32,
    component_sub_type: u32,
    component_manufacturer: u32,
    component_flags: u32,
    component_flags_mask: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AudioStreamBasicDescription {
    sample_rate: f64,
    format_id: u32,
    format_flags: u32,
    bytes_per_packet: u32,
    frames_per_packet: u32,
    bytes_per_frame: u32,
    channels_per_frame: u32,
    bits_per_channel: u32,
    reserved: u32,
}

#[repr(C)]
struct AudioBufferList {
    number_buffers: u32,
    buffers: [AudioBufferData; 1],
}

#[repr(C)]
struct AudioBufferData {
    number_channels: u32,
    data_byte_size: u32,
    data: *mut c_void,
}

type AURenderCallback = unsafe extern "C" fn(
    in_ref_con: *mut c_void,
    io_action_flags: *mut u32,
    in_time_stamp: *const c_void,
    in_bus_number: u32,
    in_number_frames: u32,
    io_data: *mut AudioBufferList,
) -> OSStatus;

#[repr(C)]
struct AURenderCallbackStruct {
    input_proc: AURenderCallback,
    input_proc_ref_con: *mut c_void,
}

type AudioComponent = *mut c_void;

#[link(name = "AudioToolbox", kind = "framework")]
extern "C" {
    fn AudioComponentFindNext(
        component: AudioComponent,
        desc: *const AudioComponentDescription,
    ) -> AudioComponent;
    fn AudioComponentInstanceNew(component: AudioComponent, out: *mut AudioUnit) -> OSStatus;
    fn AudioUnitSetProperty(
        unit: AudioUnit,
        property_id: AudioUnitPropertyID,
        scope: AudioUnitScope,
        element: AudioUnitElement,
        data: *const c_void,
        data_size: u32,
    ) -> OSStatus;
    fn AudioUnitInitialize(unit: AudioUnit) -> OSStatus;
    fn AudioOutputUnitStart(unit: AudioUnit) -> OSStatus;
    fn AudioOutputUnitStop(unit: AudioUnit) -> OSStatus;
    fn AudioComponentInstanceDispose(unit: AudioUnit) -> OSStatus;
}

const K_AUDIO_UNIT_TYPE_OUTPUT: u32 = u32::from_be_bytes(*b"auou");
const K_AUDIO_UNIT_SUB_TYPE_REMOTE_IO: u32 = u32::from_be_bytes(*b"rioc");
const K_AUDIO_UNIT_MANUFACTURER_APPLE: u32 = u32::from_be_bytes(*b"appl");

const K_AUDIO_UNIT_PROPERTY_STREAM_FORMAT: AudioUnitPropertyID = 8;
const K_AUDIO_UNIT_PROPERTY_SET_RENDER_CALLBACK: AudioUnitPropertyID = 23;
const K_AUDIO_UNIT_SCOPE_INPUT: AudioUnitScope = 1;

const K_AUDIO_FORMAT_LINEAR_PCM: u32 = u32::from_be_bytes(*b"lpcm");
const K_AUDIO_FORMAT_FLAG_IS_FLOAT: u32 = 1;
const K_AUDIO_FORMAT_FLAG_IS_PACKED: u32 = 8;

struct AudioUnitInstance {
    unit: AudioUnit,
}
unsafe impl Send for AudioUnitInstance {}
unsafe impl Sync for AudioUnitInstance {}

static mut AUDIO_UNIT: Option<AudioUnitInstance> = None;
// Render half of the audio system — owned by the CoreAudio render thread
// after bloom_init_audio hands it off via AudioMixer::take_renderer.
// See native/shared/src/audio/mod.rs for the threading contract.
static mut AUDIO_RENDERER: Option<bloom_shared::audio::AudioRenderer> = None;

unsafe extern "C" fn audio_render_callback(
    _in_ref_con: *mut c_void,
    _io_action_flags: *mut u32,
    _in_time_stamp: *const c_void,
    _in_bus_number: u32,
    in_number_frames: u32,
    io_data: *mut AudioBufferList,
) -> OSStatus {
    let buffer_list = &mut *io_data;
    let buffer = &mut buffer_list.buffers[0];
    let num_samples = in_number_frames as usize * 2;
    let output = std::slice::from_raw_parts_mut(buffer.data as *mut f32, num_samples);
    match AUDIO_RENDERER.as_mut() {
        Some(r) => r.mix(output),
        None => output.iter_mut().for_each(|s| *s = 0.0),
    }
    0
}

#[no_mangle]
pub extern "C" fn bloom_init_audio() {
    unsafe {
        // Started once: a second call (several Web Audio objects each ask
        // for the device) would start a second output unit pulling from the
        // same renderer, each playing every other block: crackling noise.
        if AUDIO_UNIT.is_some() {
            return;
        }
        // Configure the audio session BEFORE bringing up RemoteIO. Without a
        // category the session defaults to SoloAmbient: audio is silenced by
        // the ring/silent switch and stops when the screen locks (audit gap).
        // `Playback` keeps game audio audible over the silent switch. Done via
        // the ObjC runtime so the crate needs no AVFAudio link dependency; the
        // category constants' NSString VALUES equal their symbol names, so we
        // build the string directly rather than linking the extern constant.
        // NOTE: written blind (no iOS SDK here) — verify on device.
        if let Some(av_cls) = objc2::runtime::AnyClass::get(c"AVAudioSession") {
            let session: Retained<objc2::runtime::AnyObject> = msg_send![av_cls, sharedInstance];
            let cat = objc2_foundation::NSString::from_str("AVAudioSessionCategoryPlayback");
            let null_err: *mut *mut objc2::runtime::AnyObject = std::ptr::null_mut();
            let _: objc2::runtime::Bool = msg_send![&*session, setCategory: &*cat, error: null_err];
            let _: objc2::runtime::Bool = msg_send![&*session, setActive: true, error: null_err];
        }

        // Hand the render half to the audio thread before the callback
        // can fire. Idempotent: a second init keeps the existing renderer.
        if AUDIO_RENDERER.is_none() {
            AUDIO_RENDERER = engine().audio.take_renderer();
        }
        let desc = AudioComponentDescription {
            component_type: K_AUDIO_UNIT_TYPE_OUTPUT,
            component_sub_type: K_AUDIO_UNIT_SUB_TYPE_REMOTE_IO,
            component_manufacturer: K_AUDIO_UNIT_MANUFACTURER_APPLE,
            component_flags: 0,
            component_flags_mask: 0,
        };

        let component = AudioComponentFindNext(std::ptr::null_mut(), &desc);
        if component.is_null() {
            return;
        }

        let mut unit: AudioUnit = std::ptr::null_mut();
        if AudioComponentInstanceNew(component, &mut unit) != 0 {
            return;
        }

        let stream_desc = AudioStreamBasicDescription {
            sample_rate: 44100.0,
            format_id: K_AUDIO_FORMAT_LINEAR_PCM,
            format_flags: K_AUDIO_FORMAT_FLAG_IS_FLOAT | K_AUDIO_FORMAT_FLAG_IS_PACKED,
            bytes_per_packet: 8,
            frames_per_packet: 1,
            bytes_per_frame: 8,
            channels_per_frame: 2,
            bits_per_channel: 32,
            reserved: 0,
        };

        AudioUnitSetProperty(
            unit,
            K_AUDIO_UNIT_PROPERTY_STREAM_FORMAT,
            K_AUDIO_UNIT_SCOPE_INPUT,
            0,
            &stream_desc as *const _ as *const c_void,
            std::mem::size_of::<AudioStreamBasicDescription>() as u32,
        );

        let callback_struct = AURenderCallbackStruct {
            input_proc: audio_render_callback,
            input_proc_ref_con: std::ptr::null_mut(),
        };

        AudioUnitSetProperty(
            unit,
            K_AUDIO_UNIT_PROPERTY_SET_RENDER_CALLBACK,
            K_AUDIO_UNIT_SCOPE_INPUT,
            0,
            &callback_struct as *const _ as *const c_void,
            std::mem::size_of::<AURenderCallbackStruct>() as u32,
        );

        AudioUnitInitialize(unit);
        AudioOutputUnitStart(unit);
        AUDIO_UNIT = Some(AudioUnitInstance { unit });
    }
}

#[no_mangle]
pub extern "C" fn bloom_close_audio() {
    unsafe {
        if let Some(au) = AUDIO_UNIT.take() {
            AudioOutputUnitStop(au.unit);
            AudioComponentInstanceDispose(au.unit);
        }
    }
}

// ============================================================
// Music
// ============================================================

// ============================================================
// Gamepad input
// ============================================================

// ============================================================
// Touch input
// ============================================================

// ============================================================
// Utility
// ============================================================

#[no_mangle]
pub extern "C" fn bloom_toggle_fullscreen() {}

#[no_mangle]
pub extern "C" fn bloom_set_window_title(_title_ptr: *const u8) {}

#[no_mangle]
pub extern "C" fn bloom_set_window_icon(_path_ptr: *const u8) {}

#[no_mangle]
pub extern "C" fn bloom_disable_cursor() {
    engine().input.cursor_disabled = true;
}

#[no_mangle]
pub extern "C" fn bloom_enable_cursor() {
    engine().input.cursor_disabled = false;
}

// E4: Clipboard (stub on this platform)
#[no_mangle]
pub extern "C" fn bloom_set_clipboard_text(_text_ptr: *const u8) {}
#[no_mangle]
pub extern "C" fn bloom_get_clipboard_text() -> *const u8 {
    std::ptr::null()
}

// E5b: File dialogs (stub on this platform)
#[no_mangle]
pub extern "C" fn bloom_open_file_dialog(
    _filter_ptr: *const u8,
    _title_ptr: *const u8,
) -> *const u8 {
    std::ptr::null()
}
#[no_mangle]
pub extern "C" fn bloom_save_file_dialog(
    _default_name_ptr: *const u8,
    _title_ptr: *const u8,
) -> *const u8 {
    std::ptr::null()
}

// ============================================================
// Input injection + platform detection
// ============================================================
#[no_mangle]
pub extern "C" fn bloom_get_platform() -> f64 {
    2.0
}

/// Relaunch the running program with the arguments it was started with.
/// Returns 0 when this platform cannot (the caller should tell the player to
/// reopen the app); where it can, it does not return. See `restartApp()`.
#[no_mangle]
pub extern "C" fn bloom_restart_app() -> f64 {
    0.0 // an app cannot relaunch itself on this OS
}

/// Preferred OS language packed as `c0*256+c1` (ISO-639 primary subtag). See macos lib for format.
#[no_mangle]
pub extern "C" fn bloom_get_language() -> f64 {
    fn pack(code: &str) -> f64 {
        let l = code.to_ascii_lowercase();
        let b = l.as_bytes();
        if b.len() >= 2 {
            (b[0] as f64) * 256.0 + (b[1] as f64)
        } else {
            25966.0
        }
    }
    let langs = objc2_foundation::NSLocale::preferredLanguages();
    match langs.firstObject() {
        Some(s) => pack(&s.to_string()),
        None => 25966.0,
    }
}

// ============================================================
// Thread-safe staging (for async asset loading via Perry threads)
// ============================================================

// Q6: Multi-hit picking
// ============================================================

// ============================================================
// Render quality toggles (individual + preset) — ticket 011
// Mirror of the macOS FFI surface added in commit 95da6af; previously
// macOS-only, now exposed on every native platform so non-macOS builds
// don't fail at runtime (missing symbol) when the TS API invokes them.
// ============================================================

// ============================================================
// Profiler — CPU phase timings (always available) + GPU timestamps
// (when the adapter supports TIMESTAMP_QUERY). Disabled by default.
// ============================================================

// ============================================================
// Physics (Jolt 5.x) — FFI surface generated from shared macro
// ============================================================

#[cfg(feature = "jolt")]
#[inline]
fn bloom_jolt_ffi_physics() -> &'static mut bloom_shared::physics_jolt::JoltPhysics {
    &mut engine().jolt
}

#[cfg(feature = "jolt")]
bloom_shared::define_physics_ffi!();
