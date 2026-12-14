//! Download packs on iOS / tvOS 26+: Apple-hosted (or, in development, the
//! `ba-serve` mock server's) Managed Background Assets, through
//! `BAAssetPackManager`. See `asset_packs` for the model.
//!
//! Nothing links BackgroundAssets: the framework is opened (dlopen) the first
//! time a pack is looked at, and every class and method is looked up at run
//! time, so a game that declares no pack gains nothing and an OS without the
//! API (before 26) reports `ERR_UNSUPPORTED` instead of failing to launch.
//!
//! What the app needs besides this (the game's build does it): an Apple-hosted
//! downloader extension (ExtensionKit, `com.apple.background-asset-downloader-
//! extension`), an App Group shared by the app and the extension, and the
//! Info.plist keys `BAAppGroupID`, `BAHasManagedAssetPacks` = YES,
//! `BAUsesAppleHosting` = YES.
//!
//! Each pack holds a marker file `packs/<id>.pack`; the folder a pack's files
//! are found in is the marker's path less that suffix (the system lays the
//! packs out as the folder they were packaged from).
use std::ffi::{c_char, c_void, CStr};
use std::sync::OnceLock;

use block2::RcBlock;
use objc2::msg_send;
use objc2::rc::{Allocated, Retained};
use objc2::runtime::{AnyClass, AnyObject, AnyProtocol, Bool, ClassBuilder, Sel};
use objc2::sel;

use super::asset_packs::{
    set_bytes, set_failed, set_progress, set_ready, ERR_NETWORK, ERR_NOT_FOUND, ERR_OTHER,
    ERR_SPACE, ERR_UNSUPPORTED,
};

extern "C" {
    fn dlopen(path: *const c_char, mode: i32) -> *mut c_void;
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    fn close(fd: i32) -> i32;
}
const RTLD_NOW: i32 = 2;
const F_GETPATH: i32 = 50;
const MAXPATHLEN: usize = 1024;

fn marker(id: &str) -> String {
    format!("packs/{id}.pack")
}

fn ns(s: &str) -> Option<Retained<AnyObject>> {
    let cls = AnyClass::get(c"NSString")?;
    unsafe {
        let a: Allocated<AnyObject> = msg_send![cls, alloc];
        msg_send![a, initWithBytes: s.as_ptr() as *const c_void, length: s.len(), encoding: 4usize]
    }
}

unsafe fn rs(obj: *mut AnyObject) -> Option<String> {
    if obj.is_null() {
        return None;
    }
    let p: *const c_char = msg_send![&*obj, UTF8String];
    if p.is_null() {
        return None;
    }
    Some(CStr::from_ptr(p).to_string_lossy().into_owned())
}

/// The shared `BAAssetPackManager`, the framework opened on first use; None
/// before iOS / tvOS 26.
fn manager() -> Option<&'static AnyObject> {
    // BackgroundAssets stops the process (a Swift fatal error, "The main bundle lacks an ID") when
    // the program has no bundle ID: a test or tool run bare, as cargo runs Mac Catalyst's tests.
    // An app always has one.
    if !in_an_app() {
        return None;
    }
    static OPENED: OnceLock<bool> = OnceLock::new();
    OPENED.get_or_init(|| unsafe {
        let p = c"/System/Library/Frameworks/BackgroundAssets.framework/BackgroundAssets";
        !dlopen(p.as_ptr(), RTLD_NOW).is_null()
    });
    let cls = AnyClass::get(c"BAAssetPackManager")?;
    unsafe {
        let m: *mut AnyObject = msg_send![cls, sharedManager];
        // the shared manager lives as long as the process
        m.as_ref()
    }
}

/// The program has a bundle ID (every app does; a bare test binary or tool does not). Asked once.
pub fn in_an_app() -> bool {
    static IN_AN_APP: OnceLock<bool> = OnceLock::new();
    *IN_AN_APP.get_or_init(|| {
        let Some(cls) = AnyClass::get(c"NSBundle") else {
            return false;
        };
        unsafe {
            let bundle: *mut AnyObject = msg_send![cls, mainBundle];
            let Some(bundle) = bundle.as_ref() else {
                return false;
            };
            let id: *mut AnyObject = msg_send![bundle, bundleIdentifier];
            !id.is_null()
        }
    })
}

fn responds(obj: &AnyObject, sel: Sel) -> bool {
    unsafe {
        let r: Bool = msg_send![obj, respondsToSelector: sel];
        r.as_bool()
    }
}

/// The real path of a file the manager hands out as a descriptor.
unsafe fn path_of_fd(fd: i32) -> Option<String> {
    if fd < 0 {
        return None;
    }
    let mut buf = vec![0u8; MAXPATHLEN];
    let r = fcntl(fd, F_GETPATH, buf.as_mut_ptr());
    close(fd);
    if r < 0 {
        return None;
    }
    let s = CStr::from_ptr(buf.as_ptr() as *const c_char)
        .to_string_lossy()
        .into_owned();
    Some(s)
}

/// The folder a downloaded pack's relative paths are found under, if the pack
/// is on the device.
pub fn local_root(id: &str) -> Option<String> {
    let m = manager()?;
    let mark = marker(id);
    let rel = ns(&mark)?;
    let pid = ns(id)?;
    unsafe {
        if responds(m, sel!(assetPackIsAvailableLocallyWithIdentifier:)) {
            let here: Bool = msg_send![m, assetPackIsAvailableLocallyWithIdentifier: &*pid];
            if !here.as_bool() {
                return None;
            }
        }
        let mut err: *mut AnyObject = std::ptr::null_mut();
        let url: *mut AnyObject = msg_send![m, URLForPath: &*rel, error: &mut err];
        let mut full: Option<String> = None;
        if !url.is_null() {
            let path: *mut AnyObject = msg_send![&*url, path];
            full = rs(path);
        }
        if full.is_none() {
            // (the URL call has been seen to fail for a pack that is there; the descriptor is the other way in)
            let mut err2: *mut AnyObject = std::ptr::null_mut();
            let fd: i32 = msg_send![m, fileDescriptorForPath: &*rel, searchingInAssetPackWithIdentifier: &*pid, error: &mut err2];
            full = path_of_fd(fd);
        }
        let full = full?;
        let root = full.strip_suffix(&mark)?.trim_end_matches('/').to_string();
        if root.is_empty() {
            return None;
        }
        Some(root)
    }
}

// ---- errors ------------------------------------------------------------------------

/// The kind of an NSError (its underlying errors searched too).
unsafe fn kind_of(err: *mut AnyObject) -> u8 {
    let mut e = err;
    for _ in 0..5 {
        if e.is_null() {
            break;
        }
        let domain: *mut AnyObject = msg_send![&*e, domain];
        let code: isize = msg_send![&*e, code];
        let d = rs(domain).unwrap_or_default();
        match d.as_str() {
            "NSURLErrorDomain" | "kCFErrorDomainCFNetwork" => return ERR_NETWORK,
            "NSPOSIXErrorDomain" if code == 28 => return ERR_SPACE,
            "NSCocoaErrorDomain" if code == 640 => return ERR_SPACE,
            "BAManagedErrorDomain" if code == 0 => return ERR_NOT_FOUND,
            _ => {}
        }
        let info: *mut AnyObject = msg_send![&*e, userInfo];
        if info.is_null() {
            break;
        }
        let Some(key) = ns("NSUnderlyingError") else {
            break;
        };
        e = msg_send![&*info, objectForKey: &*key];
    }
    ERR_OTHER
}

unsafe fn pack_id(pack: *mut AnyObject) -> Option<String> {
    if pack.is_null() {
        return None;
    }
    let s: *mut AnyObject = msg_send![&*pack, identifier];
    rs(s)
}

// ---- the delegate (progress, pauses) -------------------------------------------------

extern "C" fn d_began(_this: *mut AnyObject, _cmd: Sel, pack: *mut AnyObject) {
    unsafe {
        if let Some(id) = pack_id(pack) {
            set_progress(&id, 0.0);
            super::asset_packs::set_waiting(&id, false);
        }
    }
}
extern "C" fn d_paused(_this: *mut AnyObject, _cmd: Sel, pack: *mut AnyObject) {
    unsafe {
        if let Some(id) = pack_id(pack) {
            super::asset_packs::set_waiting(&id, true);
        }
    }
}
extern "C" fn d_progress(
    _this: *mut AnyObject,
    _cmd: Sel,
    pack: *mut AnyObject,
    progress: *mut AnyObject,
) {
    unsafe {
        if let Some(id) = pack_id(pack) {
            if !progress.is_null() {
                let f: f64 = msg_send![&*progress, fractionCompleted];
                set_progress(&id, f);
                super::asset_packs::set_waiting(&id, false);
            }
        }
    }
}
extern "C" fn d_finished(_this: *mut AnyObject, _cmd: Sel, pack: *mut AnyObject) {
    unsafe {
        if let Some(id) = pack_id(pack) {
            set_progress(&id, 1.0);
        }
    }
}
extern "C" fn d_failed(
    _this: *mut AnyObject,
    _cmd: Sel,
    pack: *mut AnyObject,
    err: *mut AnyObject,
) {
    unsafe {
        if let Some(id) = pack_id(pack) {
            set_failed(&id, kind_of(err));
        }
    }
}

struct Delegate(#[allow(dead_code)] Retained<AnyObject>);
// The object only receives callbacks; it holds no state of its own.
unsafe impl Send for Delegate {}
unsafe impl Sync for Delegate {}
static DELEGATE: OnceLock<Option<Delegate>> = OnceLock::new();

fn install_delegate(m: &AnyObject) {
    DELEGATE.get_or_init(|| unsafe {
        let sup = AnyClass::get(c"NSObject")?;
        let mut b = ClassBuilder::new(c"BloomAssetPackDelegate", sup)?;
        if let Some(p) = AnyProtocol::get(c"BAManagedAssetPackDownloadDelegate") {
            b.add_protocol(p);
        }
        b.add_method(
            sel!(downloadOfAssetPackBegan:),
            d_began as extern "C" fn(_, _, _),
        );
        b.add_method(
            sel!(downloadOfAssetPackPaused:),
            d_paused as extern "C" fn(_, _, _),
        );
        b.add_method(
            sel!(downloadOfAssetPack:hasProgress:),
            d_progress as extern "C" fn(_, _, _, _),
        );
        b.add_method(
            sel!(downloadOfAssetPackFinished:),
            d_finished as extern "C" fn(_, _, _),
        );
        b.add_method(
            sel!(downloadOfAssetPack:failedWithError:),
            d_failed as extern "C" fn(_, _, _, _),
        );
        let cls = b.register();
        let obj: Allocated<AnyObject> = msg_send![cls, alloc];
        let obj: Retained<AnyObject> = msg_send![obj, init];
        // (the manager's delegate is weak: DELEGATE keeps it alive)
        let _: () = msg_send![m, setDelegate: &*obj];
        Some(Delegate(obj))
    });
}

// ---- free space ---------------------------------------------------------------------

/// Bytes free for the app's data, if the system says.
fn free_bytes() -> Option<u64> {
    unsafe {
        let fm_cls = AnyClass::get(c"NSFileManager")?;
        let fm: *mut AnyObject = msg_send![fm_cls, defaultManager];
        let home = ns(&std::env::var("HOME").ok()?)?;
        let mut err: *mut AnyObject = std::ptr::null_mut();
        let attrs: *mut AnyObject =
            msg_send![&*fm, attributesOfFileSystemForPath: &*home, error: &mut err];
        if attrs.is_null() {
            return None;
        }
        let key = ns("NSFileSystemFreeSize")?;
        let n: *mut AnyObject = msg_send![&*attrs, objectForKey: &*key];
        if n.is_null() {
            return None;
        }
        let v: u64 = msg_send![&*n, unsignedLongLongValue];
        Some(v)
    }
}

// ---- asking -------------------------------------------------------------------------------

/// Start (or resume) the download of a pack; the result arrives through the
/// `set_*` calls of `asset_packs`.
pub fn start(id: &str, bytes: u64) {
    let Some(m) = manager() else {
        set_failed(id, ERR_UNSUPPORTED);
        return;
    };
    if let Some(root) = local_root(id) {
        set_ready(id, Some(root));
        return;
    }
    // room for the unpacked files and a margin (the download itself is compressed, and goes as it unpacks)
    if let Some(free) = free_bytes() {
        if free < bytes.saturating_add(200_000_000) {
            set_failed(id, ERR_SPACE);
            return;
        }
    }
    install_delegate(m);
    let Some(pid) = ns(id) else {
        set_failed(id, ERR_OTHER);
        return;
    };
    let owned = id.to_string();
    let got = RcBlock::new(move |pack: *mut AnyObject, err: *mut AnyObject| unsafe {
        let id = owned.clone();
        if pack.is_null() {
            set_failed(
                &id,
                if err.is_null() {
                    ERR_NOT_FOUND
                } else {
                    kind_of(err)
                },
            );
            return;
        }
        let size: isize = msg_send![&*pack, downloadSize];
        if size > 0 {
            set_bytes(&id, size as u64);
        }
        let Some(m) = manager() else { return };
        let id2 = id.clone();
        let done = RcBlock::new(move |err: *mut AnyObject| {
            if !err.is_null() {
                set_failed(&id2, kind_of(err));
                return;
            }
            match local_root(&id2) {
                Some(root) => set_ready(&id2, Some(root)),
                None => set_failed(&id2, ERR_OTHER),
            }
        });
        let _: () =
            msg_send![m, ensureLocalAvailabilityOfAssetPack: &*pack, completionHandler: &*done];
    });
    unsafe {
        let _: () = msg_send![m, getAssetPackWithIdentifier: &*pid, completionHandler: &*got];
    }
}
