//! Apple platforms (macOS, iOS, tvOS, visionOS): the lifecycle notifications
//! and the key-value store on `NSUserDefaults`, mirrored to
//! `NSUbiquitousKeyValueStore` when the game turns the mirror on.
//!
//! Only `objc2` is used (plain `msg_send!` on Foundation / UIKit / AppKit
//! classes looked up at run time), so the shared crate gains no framework
//! bindings. Notification names come from the frameworks' own constants.
//!
//! iCloud without the entitlement: `NSUbiquitousKeyValueStore` still exists
//! and accepts calls (it logs a "BUG IN CLIENT OF KVS" line), but
//! `-synchronize` returns NO ("this method returns NO if an app was not built
//! with the proper entitlement requests"). The mirror is only turned on when
//! that first `-synchronize` says YES, so without the entitlement every cloud
//! call stays a no-op and nothing else is touched.
use std::ffi::{c_char, c_void, CStr};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::Once;
#[cfg(not(target_os = "macos"))]
use std::time::Duration;

use objc2::msg_send;
use objc2::rc::{autoreleasepool, Allocated, Retained};
use objc2::runtime::{AnyClass, AnyObject, Bool, ClassBuilder, Sel};
use objc2::sel;

use super::app_state;

const LOCAL_PREFIX: &str = "bloom.kv.";
/// iCloud key-value keys are at most 64 bytes (UTF-8).
const CLOUD_MAX_KEY: usize = 64;

// ---- strings -----------------------------------------------------------------

fn ns(s: &str) -> Option<Retained<AnyObject>> {
    let cls = AnyClass::get(c"NSString")?;
    unsafe {
        let a: Allocated<AnyObject> = msg_send![cls, alloc];
        msg_send![a, initWithBytes: s.as_ptr() as *const c_void, length: s.len(), encoding: 4usize]
    }
}

/// The Rust string of an NSString; None for nil or anything that is not a string.
unsafe fn rs(obj: Option<&AnyObject>) -> Option<String> {
    let obj = obj?;
    let cls = AnyClass::get(c"NSString")?;
    let is: Bool = msg_send![obj, isKindOfClass: cls];
    if !is.as_bool() {
        return None;
    }
    let p: *const c_char = msg_send![obj, UTF8String];
    if p.is_null() {
        return Some(String::new());
    }
    Some(CStr::from_ptr(p).to_string_lossy().into_owned())
}

/// The keys of an NSDictionary, as Rust strings (non-string keys skipped).
unsafe fn dict_keys(dict: &AnyObject) -> Vec<String> {
    let keys: Option<Retained<AnyObject>> = msg_send![dict, allKeys];
    let Some(keys) = keys else { return Vec::new() };
    array_strings(&keys)
}

unsafe fn array_strings(arr: &AnyObject) -> Vec<String> {
    let n: usize = msg_send![arr, count];
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let o: Option<Retained<AnyObject>> = msg_send![arr, objectAtIndex: i];
        if let Some(s) = rs(o.as_deref()) {
            out.push(s);
        }
    }
    out
}

// ---- local store: NSUserDefaults ------------------------------------------------

fn defaults() -> Option<Retained<AnyObject>> {
    let cls = AnyClass::get(c"NSUserDefaults")?;
    unsafe { msg_send![cls, standardUserDefaults] }
}

fn local_get(key: &str) -> Option<String> {
    let d = defaults()?;
    let k = ns(&format!("{LOCAL_PREFIX}{key}"))?;
    unsafe {
        let v: Option<Retained<AnyObject>> = msg_send![&*d, objectForKey: &*k];
        rs(v.as_deref())
    }
}

fn local_set(key: &str, value: &str) -> bool {
    let (Some(d), Some(k), Some(v)) = (defaults(), ns(&format!("{LOCAL_PREFIX}{key}")), ns(value))
    else {
        return false;
    };
    unsafe {
        let _: () = msg_send![&*d, setObject: &*v, forKey: &*k];
    }
    true
}

fn local_remove(key: &str) -> bool {
    let (Some(d), Some(k)) = (defaults(), ns(&format!("{LOCAL_PREFIX}{key}"))) else {
        return false;
    };
    unsafe {
        let _: () = msg_send![&*d, removeObjectForKey: &*k];
    }
    true
}

/// Every key this store holds locally (without the prefix).
fn local_keys() -> Vec<String> {
    let Some(d) = defaults() else {
        return Vec::new();
    };
    unsafe {
        let dict: Option<Retained<AnyObject>> = msg_send![&*d, dictionaryRepresentation];
        let Some(dict) = dict else { return Vec::new() };
        dict_keys(&dict)
            .into_iter()
            .filter_map(|k| k.strip_prefix(LOCAL_PREFIX).map(str::to_string))
            .collect()
    }
}

// ---- cloud: NSUbiquitousKeyValueStore ------------------------------------------

static CLOUD_ON: AtomicBool = AtomicBool::new(false);
static CLOUD_OK: AtomicBool = AtomicBool::new(false);
static CLOUD_CHANGES: AtomicU32 = AtomicU32::new(0);

fn cloud_store() -> Option<Retained<AnyObject>> {
    let cls = AnyClass::get(c"NSUbiquitousKeyValueStore")?;
    unsafe { msg_send![cls, defaultStore] }
}

fn cloud_key_ok(key: &str) -> bool {
    key.len() <= CLOUD_MAX_KEY
}

fn cloud_get(store: &AnyObject, key: &str) -> Option<String> {
    let k = ns(key)?;
    unsafe {
        let v: Option<Retained<AnyObject>> = msg_send![store, objectForKey: &*k];
        rs(v.as_deref())
    }
}

fn cloud_put(key: &str, value: Option<&str>) {
    if !CLOUD_ON.load(Ordering::SeqCst) || !cloud_key_ok(key) {
        return;
    }
    let (Some(store), Some(k)) = (cloud_store(), ns(key)) else {
        return;
    };
    unsafe {
        match value.and_then(ns) {
            Some(v) => {
                let _: () = msg_send![&*store, setObject: &*v, forKey: &*k];
            }
            None => {
                let _: () = msg_send![&*store, removeObjectForKey: &*k];
            }
        }
    }
}

/// Copy the given cloud keys (all of them when None) into the local store.
/// True when a local value changed.
fn pull_from_cloud(store: &AnyObject, keys: Option<Vec<String>>) -> bool {
    let keys = match keys {
        Some(k) => k,
        None => unsafe {
            let dict: Option<Retained<AnyObject>> = msg_send![store, dictionaryRepresentation];
            match dict {
                Some(d) => dict_keys(&d),
                None => Vec::new(),
            }
        },
    };
    let mut changed = false;
    for k in keys {
        if !super::kv::key_ok(&k) {
            continue;
        }
        let cloud = cloud_get(store, &k);
        if cloud != local_get(&k) {
            match cloud {
                Some(v) => local_set(&k, &v),
                None => local_remove(&k),
            };
            changed = true;
        }
    }
    changed
}

extern "C" fn kvs_changed(_this: &AnyObject, _cmd: Sel, note: *mut AnyObject) {
    if !CLOUD_ON.load(Ordering::SeqCst) {
        return;
    }
    autoreleasepool(|_| {
        let Some(store) = cloud_store() else { return };
        let keys = unsafe {
            if note.is_null() {
                None
            } else {
                let info: Option<Retained<AnyObject>> = msg_send![&*note, userInfo];
                info.and_then(|info| {
                    let key = ns_const(NsConst::KvsChangedKeysKey)?;
                    let arr: Option<Retained<AnyObject>> = msg_send![&*info, objectForKey: key];
                    arr.map(|a| array_strings(&a))
                })
            }
        };
        if pull_from_cloud(&store, keys) {
            CLOUD_CHANGES.fetch_add(1, Ordering::SeqCst);
        }
    });
}

// ---- the store's API (kv.rs) -----------------------------------------------------

pub fn set(key: &str, value: &str) -> bool {
    autoreleasepool(|_| {
        let ok = local_set(key, value);
        if ok {
            cloud_put(key, Some(value));
        }
        ok
    })
}

pub fn get(key: &str) -> String {
    autoreleasepool(|_| local_get(key).unwrap_or_default())
}

pub fn remove(key: &str) -> bool {
    autoreleasepool(|_| {
        let ok = local_remove(key);
        cloud_put(key, None);
        ok
    })
}

pub fn sync() -> bool {
    autoreleasepool(|_| {
        let Some(d) = defaults() else { return false };
        let ok: Bool = unsafe { msg_send![&*d, synchronize] };
        if CLOUD_ON.load(Ordering::SeqCst) {
            if let Some(store) = cloud_store() {
                let _: Bool = unsafe { msg_send![&*store, synchronize] };
            }
        }
        ok.as_bool()
    })
}

pub fn set_cloud(on: bool) -> bool {
    if !on {
        CLOUD_ON.store(false, Ordering::SeqCst);
        return CLOUD_OK.load(Ordering::SeqCst);
    }
    autoreleasepool(|_| {
        let Some(store) = cloud_store() else {
            return false;
        };
        let ok: Bool = unsafe { msg_send![&*store, synchronize] };
        CLOUD_OK.store(ok.as_bool(), Ordering::SeqCst);
        if !ok.as_bool() {
            // no entitlement (or no iCloud here): stay local, touch nothing
            CLOUD_ON.store(false, Ordering::SeqCst);
            return false;
        }
        observe(
            NsConst::KvsDidChangeExternally,
            sel!(bloomKvsChanged:),
            Some(&store),
        );
        CLOUD_ON.store(true, Ordering::SeqCst);
        // what the cloud has wins (a new device restores from it); what only this device has goes up
        let changed = pull_from_cloud(&store, None);
        for k in local_keys() {
            if cloud_key_ok(&k) && cloud_get(&store, &k).is_none() {
                if let Some(v) = local_get(&k) {
                    cloud_put(&k, Some(&v));
                }
            }
        }
        if changed {
            CLOUD_CHANGES.fetch_add(1, Ordering::SeqCst);
        }
        true
    })
}

pub fn cloud_available() -> bool {
    CLOUD_OK.load(Ordering::SeqCst)
}

pub fn cloud_changes() -> u32 {
    CLOUD_CHANGES.load(Ordering::SeqCst)
}

// ---- notification names ------------------------------------------------------------

#[derive(Clone, Copy)]
enum NsConst {
    KvsDidChangeExternally,
    KvsChangedKeysKey,
    #[cfg(not(target_os = "macos"))]
    Ui(usize),
    #[cfg(target_os = "macos")]
    Ns(usize),
}

#[link(name = "Foundation", kind = "framework")]
extern "C" {
    static NSUbiquitousKeyValueStoreDidChangeExternallyNotification: *const AnyObject;
    static NSUbiquitousKeyValueStoreChangedKeysKey: *const AnyObject;
}

#[cfg(not(target_os = "macos"))]
#[link(name = "UIKit", kind = "framework")]
extern "C" {
    static UIApplicationWillResignActiveNotification: *const AnyObject;
    static UIApplicationDidEnterBackgroundNotification: *const AnyObject;
    static UIApplicationWillEnterForegroundNotification: *const AnyObject;
    static UIApplicationDidBecomeActiveNotification: *const AnyObject;
    static UISceneWillDeactivateNotification: *const AnyObject;
    static UISceneDidEnterBackgroundNotification: *const AnyObject;
    static UISceneWillEnterForegroundNotification: *const AnyObject;
    static UISceneDidActivateNotification: *const AnyObject;
    static UIApplicationDidReceiveMemoryWarningNotification: *const AnyObject;
}

#[cfg(target_os = "macos")]
#[link(name = "AppKit", kind = "framework")]
extern "C" {
    static NSApplicationDidHideNotification: *const AnyObject;
    static NSApplicationDidUnhideNotification: *const AnyObject;
    static NSApplicationDidBecomeActiveNotification: *const AnyObject;
    static NSApplicationDidResignActiveNotification: *const AnyObject;
    static NSWindowDidMiniaturizeNotification: *const AnyObject;
    static NSWindowDidDeminiaturizeNotification: *const AnyObject;
}

fn ns_const(c: NsConst) -> Option<&'static AnyObject> {
    let p = unsafe {
        match c {
            NsConst::KvsDidChangeExternally => {
                NSUbiquitousKeyValueStoreDidChangeExternallyNotification
            }
            NsConst::KvsChangedKeysKey => NSUbiquitousKeyValueStoreChangedKeysKey,
            #[cfg(not(target_os = "macos"))]
            NsConst::Ui(i) => [
                UIApplicationWillResignActiveNotification,
                UIApplicationDidEnterBackgroundNotification,
                UIApplicationWillEnterForegroundNotification,
                UIApplicationDidBecomeActiveNotification,
                UISceneWillDeactivateNotification,
                UISceneDidEnterBackgroundNotification,
                UISceneWillEnterForegroundNotification,
                UISceneDidActivateNotification,
                UIApplicationDidReceiveMemoryWarningNotification,
            ][i],
            #[cfg(target_os = "macos")]
            NsConst::Ns(i) => [
                NSApplicationDidHideNotification,
                NSApplicationDidUnhideNotification,
                NSApplicationDidBecomeActiveNotification,
                NSApplicationDidResignActiveNotification,
                NSWindowDidMiniaturizeNotification,
                NSWindowDidDeminiaturizeNotification,
            ][i],
        }
    };
    unsafe { p.as_ref() }
}

// ---- the observer object -------------------------------------------------------------

/// The one observer instance (leaked; it lives as long as the app).
static OBSERVER: AtomicUsize = AtomicUsize::new(0);
static OBSERVER_ONCE: Once = Once::new();

fn observer() -> Option<&'static AnyObject> {
    OBSERVER_ONCE.call_once(|| {
        let Some(sup) = AnyClass::get(c"NSObject") else {
            return;
        };
        let cls = match ClassBuilder::new(c"BloomAppServicesObserver", sup) {
            Some(mut b) => {
                unsafe {
                    b.add_method(
                        sel!(bloomKvsChanged:),
                        kvs_changed as extern "C" fn(_, _, _),
                    );
                    b.add_method(
                        sel!(bloomResignActive:),
                        on_resign_active as extern "C" fn(_, _, _),
                    );
                    b.add_method(
                        sel!(bloomEnterBackground:),
                        on_enter_background as extern "C" fn(_, _, _),
                    );
                    b.add_method(
                        sel!(bloomEnterForeground:),
                        on_enter_foreground as extern "C" fn(_, _, _),
                    );
                    b.add_method(
                        sel!(bloomBecomeActive:),
                        on_become_active as extern "C" fn(_, _, _),
                    );
                    b.add_method(
                        sel!(bloomMemoryWarning:),
                        on_memory_warning as extern "C" fn(_, _, _),
                    );
                    b.add_method(
                        sel!(bloomMacChanged:),
                        on_mac_changed as extern "C" fn(_, _, _),
                    );
                    b.add_method(sel!(bloomMacMini:), on_mac_mini as extern "C" fn(_, _, _));
                    b.add_method(
                        sel!(bloomMacDemini:),
                        on_mac_demini as extern "C" fn(_, _, _),
                    );
                }
                b.register()
            }
            // already registered (a second copy of the engine in the process)
            None => match AnyClass::get(c"BloomAppServicesObserver") {
                Some(c) => c,
                None => return,
            },
        };
        let obj: Option<Retained<AnyObject>> = unsafe { msg_send![cls, new] };
        if let Some(obj) = obj {
            OBSERVER.store(Retained::into_raw(obj) as usize, Ordering::SeqCst);
        }
    });
    let p = OBSERVER.load(Ordering::SeqCst) as *const AnyObject;
    unsafe { p.as_ref() }
}

fn observe(name: NsConst, sel: Sel, object: Option<&AnyObject>) {
    let (Some(obs), Some(name)) = (observer(), ns_const(name)) else {
        return;
    };
    let Some(center_cls) = AnyClass::get(c"NSNotificationCenter") else {
        return;
    };
    unsafe {
        let center: Option<Retained<AnyObject>> = msg_send![center_cls, defaultCenter];
        let Some(center) = center else { return };
        let obj: *const AnyObject = object.map_or(std::ptr::null(), |o| o as *const AnyObject);
        let _: () = msg_send![&*center, addObserver: obs, selector: sel, name: name, object: obj];
    }
}

// ---- lifecycle ------------------------------------------------------------------------

extern "C" fn on_resign_active(_: &AnyObject, _: Sel, _: *mut AnyObject) {
    app_state::set_app_state(app_state::INACTIVE);
}

extern "C" fn on_enter_background(_: &AnyObject, _: Sel, _: *mut AnyObject) {
    app_state::set_app_state(app_state::BACKGROUND);
    // UIKit: no GPU work may be submitted once this returns. Let the game
    // thread finish the frame it is in; it parks at its next begin_drawing.
    #[cfg(not(target_os = "macos"))]
    app_state::wait_until_out_of_frame(Duration::from_millis(1500));
    // keep what the game saved
    autoreleasepool(|_| {
        if let Some(d) = defaults() {
            let _: Bool = unsafe { msg_send![&*d, synchronize] };
        }
    });
}

/// The game thread takes it at its next frame. In the background there is none that could give
/// memory back, and by the time there is one the warning is old.
extern "C" fn on_memory_warning(_: &AnyObject, _: Sel, _: *mut AnyObject) {
    use super::memory_warning::{MemoryPressure, NOTICE};
    if app_state::app_state() != app_state::BACKGROUND {
        NOTICE.give(MemoryPressure::Warning);
    }
}

extern "C" fn on_enter_foreground(_: &AnyObject, _: Sel, _: *mut AnyObject) {
    app_state::set_app_state(app_state::INACTIVE);
}

extern "C" fn on_become_active(_: &AnyObject, _: Sel, _: *mut AnyObject) {
    app_state::set_app_state(app_state::ACTIVE);
}

static MAC_MINIATURIZED: AtomicBool = AtomicBool::new(false);

extern "C" fn on_mac_mini(this: &AnyObject, cmd: Sel, n: *mut AnyObject) {
    MAC_MINIATURIZED.store(true, Ordering::SeqCst);
    on_mac_changed(this, cmd, n);
}

extern "C" fn on_mac_demini(this: &AnyObject, cmd: Sel, n: *mut AnyObject) {
    MAC_MINIATURIZED.store(false, Ordering::SeqCst);
    on_mac_changed(this, cmd, n);
}

/// macOS: hidden or minimized = 2, another app in front = 1, else 0.
extern "C" fn on_mac_changed(_: &AnyObject, _: Sel, _: *mut AnyObject) {
    let Some(cls) = AnyClass::get(c"NSApplication") else {
        return;
    };
    let (hidden, active) = unsafe {
        let app: Option<Retained<AnyObject>> = msg_send![cls, sharedApplication];
        let Some(app) = app else { return };
        let h: Bool = msg_send![&*app, isHidden];
        let a: Bool = msg_send![&*app, isActive];
        (h.as_bool(), a.as_bool())
    };
    let s = if hidden || MAC_MINIATURIZED.load(Ordering::SeqCst) {
        app_state::BACKGROUND
    } else if !active {
        app_state::INACTIVE
    } else {
        app_state::ACTIVE
    };
    app_state::set_app_state(s);
}

static LIFECYCLE_ONCE: Once = Once::new();

/// iOS / tvOS / visionOS: register for the UIApplication (and UIScene)
/// lifecycle notifications. Call once from the main thread when the window is
/// made; later calls do nothing.
#[cfg(not(target_os = "macos"))]
pub fn install_uikit_lifecycle() {
    LIFECYCLE_ONCE.call_once(|| {
        autoreleasepool(|_| {
            let sels = [
                sel!(bloomResignActive:),
                sel!(bloomEnterBackground:),
                sel!(bloomEnterForeground:),
                sel!(bloomBecomeActive:),
            ];
            for i in 0..8 {
                observe(NsConst::Ui(i), sels[i % 4], None);
            }
            observe(NsConst::Ui(8), sel!(bloomMemoryWarning:), None);
            // UIApplicationState has the same numbers as getAppState()
            if unsafe { libc::pthread_main_np() } != 0 {
                if let Some(cls) = AnyClass::get(c"UIApplication") {
                    unsafe {
                        let app: Option<Retained<AnyObject>> = msg_send![cls, sharedApplication];
                        if let Some(app) = app {
                            let s: isize = msg_send![&*app, applicationState];
                            app_state::init_app_state(s.clamp(0, 2) as u32);
                        }
                    }
                }
            }
        });
    });
}

/// macOS: register for hide / unhide, activate / deactivate and the window
/// being minimized. Call once when the window is made.
#[cfg(target_os = "macos")]
pub fn install_appkit_lifecycle() {
    LIFECYCLE_ONCE.call_once(|| {
        autoreleasepool(|_| {
            observe(NsConst::Ns(0), sel!(bloomMacChanged:), None);
            observe(NsConst::Ns(1), sel!(bloomMacChanged:), None);
            observe(NsConst::Ns(2), sel!(bloomMacChanged:), None);
            observe(NsConst::Ns(3), sel!(bloomMacChanged:), None);
            observe(NsConst::Ns(4), sel!(bloomMacMini:), None);
            observe(NsConst::Ns(5), sel!(bloomMacDemini:), None);
        });
    });
}
