//! VoiceOver on iOS and tvOS: the runtime UI's snapshot as
//! `UIAccessibilityElement`s inside the game view.
//!
//! Everything here runs on the main thread. The game thread only publishes
//! to `accessibility::MAILBOX`, which schedules one `drain` on the main
//! queue. Elements keep their node's key in ivars and send actions back as
//! ordered `Event::Semantic`s; the game thread checks the key. No callback
//! holds a lock or a borrow while UIKit runs, and none touches the engine.
#![allow(non_upper_case_globals)]
use crate::accessibility::{
    self as ax, AxRole, Delivery, NodeKey, SemanticAction, SemanticNode, SemanticOperation,
    WindowSnapshot, ACTION_ACTIVATE, ACTION_DECREMENT, ACTION_INCREMENT, AX_DISABLED, AX_HEADER,
    AX_SELECTED, MAILBOX,
};
use crate::apple_ui::{ns_string, on_main, CGRect};
use crate::input_events::{post, Event};
use objc2::rc::{Allocated, Retained};
use objc2::runtime::{AnyClass, AnyObject, Bool, ClassBuilder, Sel};
use objc2::{msg_send, sel};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;

#[link(name = "UIKit", kind = "framework")]
extern "C" {
    static UIAccessibilityTraitButton: u64;
    static UIAccessibilityTraitHeader: u64;
    static UIAccessibilityTraitStaticText: u64;
    static UIAccessibilityTraitImage: u64;
    static UIAccessibilityTraitAdjustable: u64;
    static UIAccessibilityTraitNotEnabled: u64;
    static UIAccessibilityTraitSelected: u64;
    static UIAccessibilityTraitUpdatesFrequently: u64;
    static UIAccessibilityScreenChangedNotification: u32;
    static UIAccessibilityLayoutChangedNotification: u32;
    static UIAccessibilityAnnouncementNotification: u32;
    static UIAccessibilityVoiceOverStatusDidChangeNotification: *const AnyObject;
    fn UIAccessibilityPostNotification(notification: u32, argument: *const AnyObject);
    fn UIAccessibilityIsVoiceOverRunning() -> Bool;
}
extern "C" {
    fn dlsym(handle: *mut c_void, symbol: *const std::ffi::c_char) -> *mut c_void;
}

/// iOS/tvOS 17 and later; looked up at run time so older systems still load.
fn toggle_trait() -> Option<u64> {
    let p = unsafe {
        dlsym(
            -2isize as *mut c_void,
            c"UIAccessibilityTraitToggleButton".as_ptr(),
        )
    };
    (!p.is_null()).then(|| unsafe { *(p as *const u64) })
}

struct Bridge {
    epoch: u64,
    view: Retained<AnyObject>,
    applied: Option<Arc<WindowSnapshot>>,
    elements: HashMap<NodeKey, Retained<AnyObject>>,
    observer: Option<Retained<AnyObject>>,
    /// tvOS: told when VoiceOver takes or gives back the remote.
    on_owner_change: Option<fn(bool)>,
}

thread_local! {
    // Main thread only. Borrowed briefly, never across a UIKit call that
    // could call back into an element.
    static BRIDGE: RefCell<Option<Bridge>> = const { RefCell::new(None) };
    static APPLIED: RefCell<Option<Arc<WindowSnapshot>>> = const { RefCell::new(None) };
}

fn element_class() -> Option<&'static AnyClass> {
    if let Some(c) = AnyClass::get(c"BloomAccessibilityElement") {
        return Some(c);
    }
    let sup = AnyClass::get(c"UIAccessibilityElement")?;
    let mut b = ClassBuilder::new(c"BloomAccessibilityElement", sup)?;
    b.add_ivar::<u64>(c"bloomContext");
    b.add_ivar::<u64>(c"bloomGeneration");
    b.add_ivar::<u32>(c"bloomId");
    unsafe {
        b.add_method(
            sel!(accessibilityActivate),
            activate as extern "C" fn(_, _) -> _,
        );
        b.add_method(
            sel!(accessibilityIncrement),
            increment as extern "C" fn(_, _),
        );
        b.add_method(
            sel!(accessibilityDecrement),
            decrement as extern "C" fn(_, _),
        );
        b.add_method(
            sel!(accessibilityScroll:),
            scroll as extern "C" fn(_, _, _) -> _,
        );
        b.add_method(
            sel!(accessibilityPerformEscape),
            escape as extern "C" fn(_, _) -> _,
        );
        b.add_method(
            sel!(accessibilityElementDidBecomeFocused),
            focused as extern "C" fn(_, _),
        );
        b.add_method(
            sel!(accessibilityElementDidLoseFocus),
            unfocused as extern "C" fn(_, _),
        );
    }
    Some(b.register())
}

fn ivar<T: objc2::encode::Encode>(obj: &AnyObject, name: &std::ffi::CStr) -> *mut T {
    let ivar = obj.class().instance_variable(name).expect("ivar");
    unsafe { ivar.load_ptr::<T>(obj) }
}

fn key_of(obj: &AnyObject) -> NodeKey {
    unsafe {
        NodeKey {
            context: *ivar::<u64>(obj, c"bloomContext"),
            id: *ivar::<u32>(obj, c"bloomId"),
            generation: *ivar::<u64>(obj, c"bloomGeneration"),
        }
    }
}

fn set_key(obj: &AnyObject, k: NodeKey) {
    unsafe {
        *ivar::<u64>(obj, c"bloomContext") = k.context;
        *ivar::<u32>(obj, c"bloomId") = k.id;
        *ivar::<u64>(obj, c"bloomGeneration") = k.generation;
    }
}

/// The node an element stands for, if the bridge still shows it. A retired
/// element has generation zero and finds nothing.
fn node_of(obj: &AnyObject) -> Option<SemanticNode> {
    let k = key_of(obj);
    if k.generation == 0 {
        return None;
    }
    APPLIED.with(|a| a.try_borrow().ok()?.as_ref()?.lookup(k).cloned())
}

fn send(target: NodeKey, operation: SemanticOperation) {
    post(Event::Semantic(SemanticAction { target, operation }));
}

extern "C" fn activate(this: &AnyObject, _: Sel) -> Bool {
    match node_of(this) {
        Some(n) if n.actions & ACTION_ACTIVATE != 0 => {
            send(n.key, SemanticOperation::Activate);
            Bool::YES
        }
        _ => Bool::NO,
    }
}
extern "C" fn increment(this: &AnyObject, _: Sel) {
    if let Some(n) = node_of(this).filter(|n| n.actions & ACTION_INCREMENT != 0) {
        send(n.key, SemanticOperation::Increment);
    }
}
extern "C" fn decrement(this: &AnyObject, _: Sel) {
    if let Some(n) = node_of(this).filter(|n| n.actions & ACTION_DECREMENT != 0) {
        send(n.key, SemanticOperation::Decrement);
    }
}
/// UIAccessibilityScrollDirection: right 1, left 2, up 3, down 4, next 5,
/// previous 6. Up and down name where the content moves, so "up" pages
/// towards the start.
extern "C" fn scroll(this: &AnyObject, _: Sel, direction: isize) -> Bool {
    let pages = match direction {
        4 | 5 => 1.,
        3 | 6 => -1.,
        _ => return Bool::NO,
    };
    let target = node_of(this).and_then(|n| {
        if n.role == AxRole::ScrollArea {
            Some(n.key)
        } else {
            n.scroller
        }
    });
    match target {
        Some(t) => {
            send(t, SemanticOperation::Scroll(pages));
            Bool::YES
        }
        None => Bool::NO,
    }
}
extern "C" fn escape(this: &AnyObject, _: Sel) -> Bool {
    match node_of(this) {
        Some(n) => {
            send(n.key, SemanticOperation::Escape);
            Bool::YES
        }
        None => Bool::NO,
    }
}
extern "C" fn focused(this: &AnyObject, _: Sel) {
    if let Some(n) = node_of(this) {
        send(n.key, SemanticOperation::FocusGained);
    }
}
extern "C" fn unfocused(this: &AnyObject, _: Sel) {
    if let Some(n) = node_of(this) {
        send(n.key, SemanticOperation::FocusLost);
    }
}

fn traits(n: &SemanticNode, toggle: Option<u64>) -> u64 {
    unsafe {
        let mut t = match n.role {
            AxRole::Button | AxRole::KeyBinding | AxRole::Dropdown | AxRole::Option => {
                UIAccessibilityTraitButton
            }
            AxRole::Slider => UIAccessibilityTraitAdjustable,
            AxRole::Toggle => toggle.unwrap_or(UIAccessibilityTraitButton),
            AxRole::Checkbox => UIAccessibilityTraitButton,
            AxRole::Text => UIAccessibilityTraitStaticText,
            AxRole::Image => UIAccessibilityTraitImage,
            AxRole::Progress => {
                UIAccessibilityTraitUpdatesFrequently | UIAccessibilityTraitStaticText
            }
            AxRole::ScrollArea | AxRole::Group => 0,
        };
        if n.flags & AX_HEADER != 0 {
            t |= UIAccessibilityTraitHeader;
        }
        if n.state & AX_SELECTED != 0 {
            t |= UIAccessibilityTraitSelected;
        }
        if n.state & AX_DISABLED != 0 {
            t |= UIAccessibilityTraitNotEnabled;
        }
        t
    }
}

#[derive(Clone, Copy)]
enum Text {
    Label,
    Value,
    Hint,
}

fn set_text(e: &AnyObject, which: Text, text: Option<&str>) {
    let s = text.and_then(ns_string);
    let s = s.as_deref();
    unsafe {
        let _: () = match which {
            Text::Label => msg_send![e, setAccessibilityLabel: s],
            Text::Value => msg_send![e, setAccessibilityValue: s],
            Text::Hint => msg_send![e, setAccessibilityHint: s],
        };
    }
}

impl Bridge {
    /// UIKit has no grouping element here: groups and scroll areas are
    /// flattened, their rows keep the scroll area for page scrolling.
    fn shown(n: &SemanticNode) -> bool {
        !matches!(n.role, AxRole::Group | AxRole::ScrollArea)
    }

    /// Update the elements in place and return what to post, after the
    /// borrow ends.
    fn apply(&mut self, d: Delivery) -> Vec<(u32, Option<Retained<AnyObject>>)> {
        let mut posts = Vec::new();
        if let Some(s) = d.snapshot {
            let plan = ax::plan(self.applied.as_deref(), &s);
            let Some(cls) = element_class() else {
                return posts;
            };
            let toggle = toggle_trait();
            let bounds: CGRect = unsafe { msg_send![&*self.view, bounds] };
            let old = self.applied.clone();
            for n in s.nodes.iter().filter(|n| Self::shown(n)) {
                let e = self.elements.entry(n.key).or_insert_with(|| unsafe {
                    let a: Allocated<AnyObject> = msg_send![cls, alloc];
                    let e: Retained<AnyObject> =
                        msg_send![a, initWithAccessibilityContainer: &*self.view];
                    set_key(&e, n.key);
                    let _: () = msg_send![&*e, setIsAccessibilityElement: Bool::YES];
                    e
                });
                let before = old.as_ref().and_then(|o| o.lookup(n.key));
                let same = |f: fn(&SemanticNode) -> Option<String>| before.map(f) == Some(f(n));
                if !same(|n| Some(n.label.to_string())) {
                    set_text(e, Text::Label, Some(&n.label));
                }
                if !same(SemanticNode::value_text) {
                    set_text(e, Text::Value, n.value_text().as_deref());
                }
                if !same(|n| n.hint.as_deref().map(str::to_owned)) {
                    set_text(e, Text::Hint, n.hint.as_deref());
                }
                let t = traits(n, toggle);
                let _: () = unsafe { msg_send![&**e, setAccessibilityTraits: t] };
                let view = [bounds.size.width, bounds.size.height];
                let origin = [bounds.origin.x, bounds.origin.y];
                if let Some([x, y, w, h]) = ax::logical_to_view(n.frame(), s.logical, origin, view)
                {
                    let r = CGRect {
                        origin: crate::apple_ui::CGPoint { x, y },
                        size: crate::apple_ui::CGSize {
                            width: w,
                            height: h,
                        },
                    };
                    let _: () =
                        unsafe { msg_send![&**e, setAccessibilityFrameInContainerSpace: r] };
                }
            }
            for k in &plan.removed {
                if let Some(e) = self.elements.remove(k) {
                    // A retained stale element now finds nothing and does nothing.
                    set_key(&e, NodeKey::default());
                }
            }
            if plan.order_changed || old.is_none() {
                let list: Vec<&AnyObject> = s
                    .nodes
                    .iter()
                    .filter(|n| Self::shown(n))
                    .filter_map(|n| self.elements.get(&n.key).map(|e| &**e))
                    .collect();
                unsafe {
                    let arr: Retained<AnyObject> = msg_send![
                        AnyClass::get(c"NSArray").expect("Foundation"),
                        arrayWithObjects: list.as_ptr(),
                        count: list.len()
                    ];
                    let _: () = msg_send![&*self.view, setAccessibilityElements: &*arr];
                }
            }
            let element = |k: Option<NodeKey>| k.and_then(|k| self.elements.get(&k).cloned());
            if let Some(to) = plan.screen_changed {
                posts.push((
                    unsafe { UIAccessibilityScreenChangedNotification },
                    element(to),
                ));
            } else if let Some(to) = plan.layout_changed {
                posts.push((
                    unsafe { UIAccessibilityLayoutChangedNotification },
                    element(to),
                ));
            }
            APPLIED.with(|a| *a.borrow_mut() = Some(s.clone()));
            self.applied = Some(s);
        }
        for a in d.announcements {
            if let Some(text) = ns_string(&a) {
                posts.push((
                    unsafe { UIAccessibilityAnnouncementNotification },
                    Some(text),
                ));
            }
        }
        posts
    }
}

/// VoiceOver owns a tvOS remote while it runs and accessible UI is shown.
fn refresh_owner() {
    let running = unsafe { UIAccessibilityIsVoiceOverRunning() }.as_bool();
    ax::set_capability(true, true, running);
    let (owns, hook) = BRIDGE.with(|b| {
        b.borrow().as_ref().map_or((false, None), |b| {
            let shown = b
                .applied
                .as_ref()
                .is_some_and(|s| s.nodes.iter().any(Bridge::shown));
            (running && shown, b.on_owner_change)
        })
    });
    if ax::set_owns_remote(owns) {
        if let Some(hook) = hook {
            hook(owns);
        }
    }
}

extern "C" fn voiceover_changed(_: &AnyObject, _: Sel, _: *const AnyObject) {
    refresh_owner();
}

fn observer() -> Option<Retained<AnyObject>> {
    let cls = match AnyClass::get(c"BloomVoiceOverObserver") {
        Some(c) => c,
        None => {
            let mut b = ClassBuilder::new(c"BloomVoiceOverObserver", AnyClass::get(c"NSObject")?)?;
            unsafe {
                b.add_method(
                    sel!(bloomVoiceOverChanged:),
                    voiceover_changed as extern "C" fn(_, _, _),
                );
            }
            b.register()
        }
    };
    unsafe {
        let obs: Retained<AnyObject> = msg_send![cls, new];
        let center: *const AnyObject =
            msg_send![AnyClass::get(c"NSNotificationCenter")?, defaultCenter];
        let _: () = msg_send![
            center,
            addObserver: &*obs,
            selector: sel!(bloomVoiceOverChanged:),
            name: UIAccessibilityVoiceOverStatusDidChangeNotification,
            object: std::ptr::null::<AnyObject>()
        ];
        Some(obs)
    }
}

extern "C" fn drain(context: *mut c_void) {
    let epoch = context as u64;
    let Some(d) = MAILBOX.take(epoch) else {
        return;
    };
    let posts = BRIDGE.with(|b| match b.borrow_mut().as_mut() {
        Some(b) if b.epoch == epoch => b.apply(d),
        _ => Vec::new(),
    });
    for (n, arg) in posts {
        let p = arg
            .as_deref()
            .map_or(std::ptr::null(), |a| a as *const AnyObject);
        unsafe { UIAccessibilityPostNotification(n, p) };
    }
    refresh_owner();
}

fn schedule(epoch: u64) {
    on_main(epoch as usize, drain);
}

/// Main thread: make the game view the container of the UI's elements and
/// start publishing. Repeated installs on the same view keep the bridge.
///
/// # Safety
/// `view` is a live UIView and this runs on the main thread.
pub unsafe fn install(view: &AnyObject, on_owner_change: Option<fn(bool)>) {
    if !crate::apple_ui::is_main_thread() || element_class().is_none() {
        return;
    }
    let same = BRIDGE.with(|b| {
        b.borrow()
            .as_ref()
            .is_some_and(|b| std::ptr::eq(&*b.view, view))
    });
    if same {
        return;
    }
    detach_now();
    let _: () = msg_send![view, setIsAccessibilityElement: Bool::NO];
    let observer = observer();
    let view = Retained::retain(view as *const AnyObject as *mut AnyObject).expect("view");
    let epoch = MAILBOX.attach(Some(schedule));
    BRIDGE.with(|b| {
        *b.borrow_mut() = Some(Bridge {
            epoch,
            view,
            applied: None,
            elements: HashMap::new(),
            observer,
            on_owner_change,
        })
    });
    refresh_owner();
}

fn detach_now() {
    let Some(b) = BRIDGE.with(|b| b.borrow_mut().take()) else {
        return;
    };
    MAILBOX.detach(b.epoch);
    APPLIED.with(|a| a.borrow_mut().take());
    for e in b.elements.values() {
        set_key(e, NodeKey::default());
    }
    unsafe {
        let _: () = msg_send![&*b.view, setAccessibilityElements: std::ptr::null::<AnyObject>()];
        if let (Some(obs), Some(center)) = (&b.observer, AnyClass::get(c"NSNotificationCenter")) {
            let center: *const AnyObject = msg_send![center, defaultCenter];
            let _: () = msg_send![center, removeObserver: &**obs];
        }
    }
    ax::set_capability(false, false, false);
    if ax::set_owns_remote(false) {
        if let Some(hook) = b.on_owner_change {
            hook(false);
        }
    }
}

extern "C" fn detach_on_main(_: *mut c_void) {
    detach_now();
}

/// Any thread: the view is closing. Publication stops at once; UIKit is
/// cleaned up on the main thread.
pub fn detach() {
    MAILBOX.detach(MAILBOX.epoch());
    if crate::apple_ui::is_main_thread() {
        detach_now();
    } else {
        on_main(0, detach_on_main);
    }
}
