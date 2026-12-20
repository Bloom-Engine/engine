//! UIKit pieces shared by the iOS, tvOS and visionOS crates: CoreGraphics
//! types for `msg_send!`, NSString, the main queue, and the view-geometry
//! hooks that publish `view_metrics` from the main thread.
#![allow(non_upper_case_globals)]
use crate::view_metrics::{self, ViewMetrics};
use objc2::encode::{Encode, Encoding, RefEncode};
use objc2::rc::{Allocated, Retained};
use objc2::runtime::{AnyClass, AnyObject, Sel};
use objc2::{msg_send, sel};
use std::ffi::c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CGPoint {
    pub x: f64,
    pub y: f64,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CGSize {
    pub width: f64,
    pub height: f64,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CGRect {
    pub origin: CGPoint,
    pub size: CGSize,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct UIEdgeInsets {
    pub top: f64,
    pub left: f64,
    pub bottom: f64,
    pub right: f64,
}
unsafe impl Encode for CGPoint {
    const ENCODING: Encoding = Encoding::Struct("CGPoint", &[Encoding::Double, Encoding::Double]);
}
unsafe impl Encode for CGSize {
    const ENCODING: Encoding = Encoding::Struct("CGSize", &[Encoding::Double, Encoding::Double]);
}
unsafe impl Encode for CGRect {
    const ENCODING: Encoding = Encoding::Struct("CGRect", &[CGPoint::ENCODING, CGSize::ENCODING]);
}
unsafe impl Encode for UIEdgeInsets {
    const ENCODING: Encoding = Encoding::Struct(
        "UIEdgeInsets",
        &[
            Encoding::Double,
            Encoding::Double,
            Encoding::Double,
            Encoding::Double,
        ],
    );
}
unsafe impl RefEncode for CGRect {
    const ENCODING_REF: Encoding = Encoding::Pointer(&Self::ENCODING);
}

extern "C" {
    static _dispatch_main_q: c_void;
    fn dispatch_async_f(
        queue: *const c_void,
        context: *mut c_void,
        work: extern "C" fn(*mut c_void),
    );
    fn pthread_main_np() -> i32;
}

/// Run `work(context)` on the main queue, later.
pub fn on_main(context: usize, work: extern "C" fn(*mut c_void)) {
    unsafe {
        dispatch_async_f(
            &_dispatch_main_q as *const c_void,
            context as *mut c_void,
            work,
        )
    }
}

pub fn is_main_thread() -> bool {
    unsafe { pthread_main_np() != 0 }
}

/// An NSString with the text's bytes (no NUL needed).
pub fn ns_string(s: &str) -> Option<Retained<AnyObject>> {
    let cls = AnyClass::get(c"NSString")?;
    unsafe {
        let a: Allocated<AnyObject> = msg_send![cls, alloc];
        msg_send![a, initWithBytes: s.as_ptr() as *const c_void, length: s.len(), encoding: 4usize]
    }
}

/// Main thread: publish the view's size, display scale and safe area.
///
/// # Safety
/// `view` is a live UIView and this runs on the main thread.
pub unsafe fn publish_view_metrics(view: &AnyObject) {
    let bounds: CGRect = msg_send![view, bounds];
    let mut display_scale = 0.0f64;
    let traits: *const AnyObject = msg_send![view, traitCollection];
    if !traits.is_null() {
        display_scale = msg_send![traits, displayScale];
    }
    if !(display_scale.is_finite() && display_scale > 0.) {
        if let Some(screen) = AnyClass::get(c"UIScreen") {
            let main: *const AnyObject = msg_send![screen, mainScreen];
            if !main.is_null() {
                display_scale = msg_send![main, scale];
            }
        }
    }
    let insets: UIEdgeInsets = msg_send![view, safeAreaInsets];
    view_metrics::publish(ViewMetrics {
        size: [bounds.size.width, bounds.size.height],
        display_scale,
        insets: [insets.top, insets.right, insets.bottom, insets.left],
    });
}

fn uiview() -> &'static AnyClass {
    AnyClass::get(c"UIView").expect("UIKit")
}

extern "C" fn layout_subviews(this: &AnyObject, _: Sel) {
    unsafe {
        let _: () = msg_send![super(this, uiview()), layoutSubviews];
        publish_view_metrics(this);
    }
}
extern "C" fn safe_area_changed(this: &AnyObject, _: Sel) {
    unsafe {
        let _: () = msg_send![super(this, uiview()), safeAreaInsetsDidChange];
        publish_view_metrics(this);
    }
}
extern "C" fn traits_changed(this: &AnyObject, _: Sel, previous: *const AnyObject) {
    unsafe {
        let _: () = msg_send![super(this, uiview()), traitCollectionDidChange: previous];
        publish_view_metrics(this);
    }
}

extern "C" {
    fn class_addMethod(cls: *mut AnyClass, sel: Sel, imp: *const c_void, types: *const u8) -> bool;
}

/// Add the geometry hooks to a UIView subclass being built with
/// `objc_allocateClassPair` (a direct subclass of UIView).
///
/// # Safety
/// `cls` is a class pair not yet registered, whose superclass is UIView.
pub unsafe fn add_view_metrics_methods(cls: *mut AnyClass) {
    class_addMethod(
        cls,
        sel!(layoutSubviews),
        layout_subviews as *const c_void,
        c"v16@0:8".as_ptr().cast(),
    );
    class_addMethod(
        cls,
        sel!(safeAreaInsetsDidChange),
        safe_area_changed as *const c_void,
        c"v16@0:8".as_ptr().cast(),
    );
    class_addMethod(
        cls,
        sel!(traitCollectionDidChange:),
        traits_changed as *const c_void,
        c"v24@0:8@16".as_ptr().cast(),
    );
}
