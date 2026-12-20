//! VoiceOver on macOS: the runtime UI's snapshot as `NSAccessibilityElement`s
//! on the engine's content view, from the same snapshot, actions and focus
//! rules as UIKit (bloom_shared::accessibility).
//!
//! The game runs on the main thread here. AppKit calls the elements while
//! `bloom_begin_drawing` pumps events; they post ordered `Event::Semantic`s,
//! drained right after the pump. `pump` applies the frame's publication after
//! `end_frame`. No element holds a borrow or touches the engine.
#![allow(non_upper_case_globals)]
use bloom_shared::accessibility::{
    self as ax, AxRole, NodeKey, SemanticAction, SemanticNode, SemanticOperation, WindowSnapshot,
    ACTION_ACTIVATE, ACTION_DECREMENT, ACTION_INCREMENT, AX_DISABLED, AX_HEADER, AX_SELECTED,
    MAILBOX,
};
use bloom_shared::input_events::{post, Event};
use objc2::rc::{Allocated, Retained};
use objc2::runtime::{AnyClass, AnyObject, Bool, ClassBuilder, Sel};
use objc2::{msg_send, sel};
use objc2_foundation::{NSPoint, NSRect, NSSize};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;

#[link(name = "AppKit", kind = "framework")]
extern "C" {
    static NSAccessibilityButtonRole: *const AnyObject;
    static NSAccessibilityCheckBoxRole: *const AnyObject;
    static NSAccessibilitySliderRole: *const AnyObject;
    static NSAccessibilityPopUpButtonRole: *const AnyObject;
    static NSAccessibilityProgressIndicatorRole: *const AnyObject;
    static NSAccessibilityStaticTextRole: *const AnyObject;
    static NSAccessibilityImageRole: *const AnyObject;
    static NSAccessibilityLayoutChangedNotification: *const AnyObject;
    static NSAccessibilityValueChangedNotification: *const AnyObject;
    static NSAccessibilityFocusedUIElementChangedNotification: *const AnyObject;
    static NSAccessibilityAnnouncementRequestedNotification: *const AnyObject;
    static NSAccessibilityAnnouncementKey: *const AnyObject;
    static NSAccessibilityPriorityKey: *const AnyObject;
    static NSAccessibilityUIElementsKey: *const AnyObject;
    fn NSAccessibilityPostNotification(element: *const AnyObject, notification: *const AnyObject);
    fn NSAccessibilityPostNotificationWithUserInfo(
        element: *const AnyObject,
        notification: *const AnyObject,
        info: *const AnyObject,
    );
}

struct Bridge {
    epoch: u64,
    view: Retained<AnyObject>,
    applied: Option<Arc<WindowSnapshot>>,
    elements: HashMap<NodeKey, Retained<AnyObject>>,
    frames: u32,
}

thread_local! {
    static BRIDGE: RefCell<Option<Bridge>> = const { RefCell::new(None) };
    static APPLIED: RefCell<Option<Arc<WindowSnapshot>>> = const { RefCell::new(None) };
}

fn ns_string(s: &str) -> Option<Retained<AnyObject>> {
    let cls = AnyClass::get(c"NSString")?;
    unsafe {
        let a: Allocated<AnyObject> = msg_send![cls, alloc];
        msg_send![a, initWithBytes: s.as_ptr() as *const c_void, length: s.len(), encoding: 4usize]
    }
}

fn number(v: f64) -> Option<Retained<AnyObject>> {
    unsafe { msg_send![AnyClass::get(c"NSNumber")?, numberWithDouble: v] }
}

fn superclass() -> &'static AnyClass {
    AnyClass::get(c"NSAccessibilityElement").expect("AppKit")
}

fn element_class() -> Option<&'static AnyClass> {
    if let Some(c) = AnyClass::get(c"BloomMacAccessibilityElement") {
        return Some(c);
    }
    let mut b = ClassBuilder::new(c"BloomMacAccessibilityElement", superclass())?;
    b.add_ivar::<u64>(c"bloomContext");
    b.add_ivar::<u64>(c"bloomGeneration");
    b.add_ivar::<u32>(c"bloomId");
    unsafe {
        b.add_method(
            sel!(accessibilityPerformPress),
            press as extern "C" fn(_, _) -> _,
        );
        b.add_method(
            sel!(accessibilityPerformIncrement),
            increment as extern "C" fn(_, _) -> _,
        );
        b.add_method(
            sel!(accessibilityPerformDecrement),
            decrement as extern "C" fn(_, _) -> _,
        );
        b.add_method(
            sel!(accessibilityPerformCancel),
            cancel as extern "C" fn(_, _) -> _,
        );
        b.add_method(
            sel!(setAccessibilityFocused:),
            set_focused as extern "C" fn(_, _, _),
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
fn act(this: &AnyObject, mask: u8, op: SemanticOperation) -> Bool {
    match node_of(this) {
        Some(n) if n.actions & mask != 0 || mask == 0 => {
            send(n.key, op);
            Bool::YES
        }
        _ => Bool::NO,
    }
}

extern "C" fn press(this: &AnyObject, _: Sel) -> Bool {
    act(this, ACTION_ACTIVATE, SemanticOperation::Activate)
}
extern "C" fn increment(this: &AnyObject, _: Sel) -> Bool {
    act(this, ACTION_INCREMENT, SemanticOperation::Increment)
}
extern "C" fn decrement(this: &AnyObject, _: Sel) -> Bool {
    act(this, ACTION_DECREMENT, SemanticOperation::Decrement)
}
extern "C" fn cancel(this: &AnyObject, _: Sel) -> Bool {
    act(this, 0, SemanticOperation::Escape)
}
extern "C" fn set_focused(this: &AnyObject, _: Sel, focused: Bool) {
    unsafe {
        let _: () = msg_send![super(this, superclass()), setAccessibilityFocused: focused];
    }
    if let Some(n) = node_of(this) {
        send(
            n.key,
            if focused.as_bool() {
                SemanticOperation::FocusGained
            } else {
                SemanticOperation::FocusLost
            },
        );
    }
}

/// AppKit roles. Headings use the "AXHeading" role web content uses.
fn role(n: &SemanticNode) -> Option<Retained<AnyObject>> {
    if n.flags & AX_HEADER != 0 {
        return ns_string("AXHeading");
    }
    let p = unsafe {
        match n.role {
            AxRole::Button | AxRole::KeyBinding | AxRole::Option => NSAccessibilityButtonRole,
            AxRole::Toggle | AxRole::Checkbox => NSAccessibilityCheckBoxRole,
            AxRole::Slider => NSAccessibilitySliderRole,
            AxRole::Dropdown => NSAccessibilityPopUpButtonRole,
            AxRole::Progress => NSAccessibilityProgressIndicatorRole,
            AxRole::Text => NSAccessibilityStaticTextRole,
            AxRole::Image => NSAccessibilityImageRole,
            AxRole::ScrollArea | AxRole::Group => return None,
        }
    };
    unsafe { Retained::retain(p as *mut AnyObject) }
}

fn shown(n: &SemanticNode) -> bool {
    !matches!(n.role, AxRole::Group | AxRole::ScrollArea)
}

impl Bridge {
    fn apply(
        &mut self,
        s: Arc<WindowSnapshot>,
    ) -> Vec<(*const AnyObject, Option<Retained<AnyObject>>)> {
        let mut posts: Vec<(*const AnyObject, Option<Retained<AnyObject>>)> = Vec::new();
        let plan = ax::plan(self.applied.as_deref(), &s);
        let Some(cls) = element_class() else {
            return posts;
        };
        let bounds: NSRect = unsafe { msg_send![&*self.view, bounds] };
        let flipped: Bool = unsafe { msg_send![&*self.view, isFlipped] };
        for n in s.nodes.iter().filter(|n| shown(n)) {
            let e = self.elements.entry(n.key).or_insert_with(|| unsafe {
                let a: Allocated<AnyObject> = msg_send![cls, alloc];
                let e: Retained<AnyObject> = msg_send![a, init];
                set_key(&e, n.key);
                let _: () = msg_send![&*e, setAccessibilityParent: &*self.view];
                e
            });
            unsafe {
                let r = role(n);
                let _: () = msg_send![&**e, setAccessibilityRole: r.as_deref()];
                let label = ns_string(&n.label);
                let _: () = msg_send![&**e, setAccessibilityLabel: label.as_deref()];
                let help = n.hint.as_deref().and_then(ns_string);
                let _: () = msg_send![&**e, setAccessibilityHelp: help.as_deref()];
                let text = n.value_text().as_deref().and_then(ns_string);
                let value = match n.role {
                    AxRole::Toggle | AxRole::Checkbox => {
                        number((n.state & AX_SELECTED != 0) as u8 as f64)
                    }
                    AxRole::Slider | AxRole::Progress => number(n.number),
                    _ => text.clone(),
                };
                let _: () = msg_send![&**e, setAccessibilityValue: value.as_deref()];
                if matches!(n.role, AxRole::Slider | AxRole::Progress) {
                    let (lo, hi) = (number(n.min), number(n.max));
                    let _: () = msg_send![&**e, setAccessibilityMinValue: lo.as_deref()];
                    let _: () = msg_send![&**e, setAccessibilityMaxValue: hi.as_deref()];
                    let _: () = msg_send![&**e, setAccessibilityValueDescription: text.as_deref()];
                }
                let _: () =
                    msg_send![&**e, setAccessibilityEnabled: Bool::new(n.state & AX_DISABLED == 0)];
                let _: () = msg_send![&**e, setAccessibilitySelected: Bool::new(n.state & AX_SELECTED != 0)];
            }
            let size = [bounds.size.width, bounds.size.height];
            if let Some(mut r) = ax::logical_to_view(n.frame(), s.logical, [0., 0.], size) {
                if !flipped.as_bool() {
                    r = ax::flip_y(r, size[1]);
                }
                let r = NSRect::new(
                    NSPoint::new(bounds.origin.x + r[0], bounds.origin.y + r[1]),
                    NSSize::new(r[2], r[3]),
                );
                let _: () = unsafe { msg_send![&**e, setAccessibilityFrameInParentSpace: r] };
            }
        }
        for k in &plan.removed {
            if let Some(e) = self.elements.remove(k) {
                set_key(&e, NodeKey::default());
            }
        }
        if plan.order_changed || self.applied.is_none() {
            let list: Vec<&AnyObject> = s
                .nodes
                .iter()
                .filter(|n| shown(n))
                .filter_map(|n| self.elements.get(&n.key).map(|e| &**e))
                .collect();
            unsafe {
                let arr: Retained<AnyObject> = msg_send![
                    AnyClass::get(c"NSArray").expect("Foundation"),
                    arrayWithObjects: list.as_ptr(),
                    count: list.len()
                ];
                let _: () = msg_send![&*self.view, setAccessibilityChildren: &*arr];
            }
        }
        // AppKit has no screen change: a layout change naming the destination,
        // which also takes the accessibility focus.
        let to = plan.screen_changed.or(plan.layout_changed);
        if let Some(to) = to {
            let e = to.and_then(|k| self.elements.get(&k).cloned());
            if let Some(e) = &e {
                unsafe {
                    let _: () =
                        msg_send![super(&**e, superclass()), setAccessibilityFocused: Bool::YES];
                }
            }
            posts.push((
                unsafe { NSAccessibilityLayoutChangedNotification },
                e.clone(),
            ));
            if let Some(e) = e {
                posts.push((
                    unsafe { NSAccessibilityFocusedUIElementChangedNotification },
                    Some(e),
                ));
            }
        }
        for k in &plan.values {
            if let Some(e) = self.elements.get(k) {
                posts.push((
                    unsafe { NSAccessibilityValueChangedNotification },
                    Some(e.clone()),
                ));
            }
        }
        APPLIED.with(|a| *a.borrow_mut() = Some(s.clone()));
        self.applied = Some(s);
        posts
    }
}

/// Main thread: the content view holds the UI's elements from now on.
///
/// # Safety
/// `view` is a live NSView and this runs on the main thread.
pub unsafe fn install(view: &AnyObject) {
    if element_class().is_none() {
        return;
    }
    detach();
    let view = Retained::retain(view as *const AnyObject as *mut AnyObject).expect("view");
    let epoch = MAILBOX.attach(None);
    BRIDGE.with(|b| {
        *b.borrow_mut() = Some(Bridge {
            epoch,
            view,
            applied: None,
            elements: HashMap::new(),
            frames: 0,
        })
    });
    refresh_running();
}

fn refresh_running() {
    let running = unsafe {
        AnyClass::get(c"NSWorkspace").is_some_and(|ws| {
            let shared: *const AnyObject = msg_send![ws, sharedWorkspace];
            let responds: Bool = msg_send![shared, respondsToSelector: sel!(isVoiceOverEnabled)];
            responds.as_bool() && {
                let on: Bool = msg_send![shared, isVoiceOverEnabled];
                on.as_bool()
            }
        })
    };
    ax::set_capability(true, true, running);
}

/// After `end_frame`: apply what the frame published and speak its
/// announcements.
pub fn pump() {
    let Some(epoch) = BRIDGE.with(|b| {
        b.borrow_mut().as_mut().map(|b| {
            b.frames = b.frames.wrapping_add(1);
            (b.epoch, b.frames % 60 == 0)
        })
    }) else {
        return;
    };
    if epoch.1 {
        refresh_running();
    }
    let Some(d) = MAILBOX.take(epoch.0) else {
        return;
    };
    let (posts, view) = BRIDGE.with(|b| match b.borrow_mut().as_mut() {
        Some(b) => (
            d.snapshot.map(|s| b.apply(s)).unwrap_or_default(),
            Some(b.view.clone()),
        ),
        None => (Vec::new(), None),
    });
    let Some(view) = view else { return };
    for (name, element) in posts {
        unsafe {
            match &element {
                Some(e) if name == NSAccessibilityLayoutChangedNotification => {
                    let list: Retained<AnyObject> = msg_send![
                        AnyClass::get(c"NSArray").expect("Foundation"),
                        arrayWithObject: &**e
                    ];
                    let info: Retained<AnyObject> = msg_send![
                        AnyClass::get(c"NSDictionary").expect("Foundation"),
                        dictionaryWithObject: &*list,
                        forKey: NSAccessibilityUIElementsKey
                    ];
                    NSAccessibilityPostNotificationWithUserInfo(&*view, name, &*info);
                }
                Some(e) => NSAccessibilityPostNotification(&**e, name),
                None => NSAccessibilityPostNotification(&*view, name),
            }
        }
    }
    for a in d.announcements {
        let (Some(text), Some(high)) = (ns_string(&a), unsafe {
            msg_send![AnyClass::get(c"NSNumber").expect("Foundation"), numberWithInteger: 90isize]
        }) else {
            continue;
        };
        let high: Retained<AnyObject> = high;
        unsafe {
            let keys = [NSAccessibilityAnnouncementKey, NSAccessibilityPriorityKey];
            let values: [*const AnyObject; 2] = [&*text, &*high];
            let info: Retained<AnyObject> = msg_send![
                AnyClass::get(c"NSDictionary").expect("Foundation"),
                dictionaryWithObjects: values.as_ptr(),
                forKeys: keys.as_ptr(),
                count: 2usize
            ];
            let app: *const AnyObject = msg_send![
                AnyClass::get(c"NSApplication").expect("AppKit"),
                sharedApplication
            ];
            NSAccessibilityPostNotificationWithUserInfo(
                app,
                NSAccessibilityAnnouncementRequestedNotification,
                &*info,
            );
        }
    }
}

/// The window closes: no more publication, no elements.
pub fn detach() {
    let Some(b) = BRIDGE.with(|b| b.borrow_mut().take()) else {
        return;
    };
    MAILBOX.detach(b.epoch);
    APPLIED.with(|a| a.borrow_mut().take());
    for e in b.elements.values() {
        set_key(e, NodeKey::default());
    }
    unsafe {
        let _: () = msg_send![&*b.view, setAccessibilityChildren: std::ptr::null::<AnyObject>()];
    }
    ax::set_capability(false, false, false);
}
