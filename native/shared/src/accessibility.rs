//! The runtime UI's accessibility representation and its hand-over to a
//! platform bridge (VoiceOver through UIKit or AppKit).
//!
//! The game thread builds an owned, immutable [`WindowSnapshot`] after the UI
//! is declared and publishes it here. A platform adapter takes the latest one
//! on its own thread and never sees the UI arenas, Perry strings or a mutable
//! engine. Platform callbacks come back as [`SemanticAction`]s in the ordered
//! input queue (`input_events::post`), checked against the node generation on
//! the game thread.
//!
//! Nothing here touches a platform API: the mailbox, the notification plan,
//! the coordinate conversion and the remote gate are tested without a device.
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

/// One UI node's identity: its context handle (with its generation), its
/// game-chosen id and a generation that changes when the id is reused.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct NodeKey {
    pub context: u64,
    pub id: u32,
    pub generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SemanticOperation {
    /// Press a button, toggle, option, binding or dropdown.
    Activate,
    Increment,
    Decrement,
    /// A slider value; clamped and quantised against the published range.
    SetValue(f64),
    /// Pages of the scroll view's height, positive towards the end.
    Scroll(f32),
    /// One Back, as Escape or the remote's Menu would be.
    Escape,
    FocusGained,
    FocusLost,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SemanticAction {
    pub target: NodeKey,
    pub operation: SemanticOperation,
}

/// Platform-neutral roles. Adapters map them to UIKit traits or AppKit roles.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum AxRole {
    Button = 1,
    KeyBinding,
    Dropdown,
    Option,
    Slider,
    Toggle,
    Checkbox,
    Text,
    Image,
    Progress,
    ScrollArea,
    Group,
}

/// `uiAccessibility` flags (`UiAccessibility` in src/ui/index.ts).
pub const AX_HEADER: u8 = 1;
pub const AX_DECORATIVE: u8 = 2;
pub const AX_CHECKBOX: u8 = 4;

/// [`SemanticNode::state`] bits.
pub const AX_DISABLED: u8 = 1;
/// A toggle that is on, or the selected option of an open dropdown.
pub const AX_SELECTED: u8 = 2;
/// The node has the controller/keyboard focus (not VoiceOver's).
pub const AX_UI_FOCUSED: u8 = 4;
/// Fully clipped inside a scroll view: reachable by scrolling only.
pub const AX_OFFSCREEN: u8 = 8;

/// [`SemanticNode::actions`] bits, the same as `UiAction` in src/ui/index.ts.
pub const ACTION_ACTIVATE: u8 = 2 | 4;
pub const ACTION_DECREMENT: u8 = 8;
pub const ACTION_INCREMENT: u8 = 16;
pub const ACTION_SET_VALUE: u8 = 32;
pub const ACTION_SCROLL: u8 = 64;

/// A rectangle in the UI's logical pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AxRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}
impl AxRect {
    pub fn is_empty(&self) -> bool {
        self.w <= 0. || self.h <= 0.
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SemanticNode {
    pub key: NodeKey,
    /// The nearest exposed group or scroll area around it.
    pub parent: Option<NodeKey>,
    /// The nearest scroll area around it, for page scrolling.
    pub scroller: Option<NodeKey>,
    pub role: AxRole,
    pub label: Arc<str>,
    pub value: Option<Arc<str>>,
    pub hint: Option<Arc<str>>,
    /// `AX_HEADER` and the other `uiAccessibility` flags.
    pub flags: u8,
    pub state: u8,
    pub actions: u8,
    pub number: f64,
    pub min: f64,
    pub max: f64,
    pub step: f64,
    /// Where the node is, unclipped.
    pub bounds: AxRect,
    /// The part that is on screen; empty when it is scrolled out.
    pub visible: AxRect,
    pub scroll: f32,
    pub scroll_max: f32,
}

impl SemanticNode {
    /// The rectangle a screen reader should outline.
    pub fn frame(&self) -> AxRect {
        if self.visible.is_empty() {
            self.bounds
        } else {
            self.visible
        }
    }
    /// The spoken value: the game's text, else a number for sliders and
    /// progress. Never a texture handle, key code or scope scalar.
    pub fn value_text(&self) -> Option<String> {
        if let Some(v) = &self.value {
            return Some(v.to_string());
        }
        match self.role {
            AxRole::Slider => Some(format_number(self.number, self.step)),
            AxRole::Progress => Some(format!(
                "{}%",
                (self.number.clamp(0., 1.) * 100.).round() as i64
            )),
            _ => None,
        }
    }
}

/// A slider value with the step's precision: step 5 gives "45", step 0.1 "0.5".
pub fn format_number(v: f64, step: f64) -> String {
    let mut digits = 0;
    let mut s = step.abs();
    while digits < 6 && s > 0. && (s - s.round()).abs() > 1e-9 {
        s *= 10.;
        digits += 1;
    }
    format!("{v:.digits$}")
}

/// Everything a bridge shows for one window, in reading order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WindowSnapshot {
    /// Increases with every publication.
    pub publication: u64,
    /// The UI's logical size, which bridges map onto their view.
    pub logical: [f32; 2],
    pub nodes: Vec<SemanticNode>,
    /// The top modal scope, when one is open.
    pub modal: Option<NodeKey>,
    /// The game's idea of the accessibility focus.
    pub focus: Option<NodeKey>,
    /// Increases when the game moves the accessibility focus itself (an
    /// explicit request, a replacement for a removed node, modal restore).
    pub focus_serial: u64,
}

impl WindowSnapshot {
    pub fn lookup(&self, key: NodeKey) -> Option<&SemanticNode> {
        self.nodes.iter().find(|n| n.key == key)
    }
    fn first(&self) -> Option<NodeKey> {
        self.nodes
            .iter()
            .find(|n| n.role != AxRole::Group && n.role != AxRole::ScrollArea)
            .or(self.nodes.first())
            .map(|n| n.key)
    }
}

/// What a bridge posts after applying a snapshot. At most one structural
/// notification per update.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plan {
    /// A new screen (the first one, or a modal opened or closed): VoiceOver
    /// re-reads from the destination.
    pub screen_changed: Option<Option<NodeKey>>,
    /// The elements changed within a screen, optionally moving to one.
    pub layout_changed: Option<Option<NodeKey>>,
    pub inserted: Vec<NodeKey>,
    pub removed: Vec<NodeKey>,
    /// Same element, new label, value, state or frame: updated in place.
    pub updated: Vec<NodeKey>,
    /// Only the value moved (sliders, progress): no layout notification.
    pub values: Vec<NodeKey>,
    pub order_changed: bool,
}

/// Compare what a bridge last applied with the newest snapshot. `old` is
/// what the bridge applied, not what the game published last: a bridge can
/// skip snapshots.
pub fn plan(old: Option<&WindowSnapshot>, new: &WindowSnapshot) -> Plan {
    let empty = WindowSnapshot::default();
    let was = old.unwrap_or(&empty);
    let mut p = Plan::default();
    for n in &new.nodes {
        match was.lookup(n.key) {
            None => p.inserted.push(n.key),
            Some(o) if o != n => {
                let mut same = o.clone();
                same.number = n.number;
                same.value = n.value.clone();
                if &same == n {
                    p.values.push(n.key);
                } else {
                    p.updated.push(n.key);
                }
            }
            _ => {}
        }
    }
    for o in &was.nodes {
        if new.lookup(o.key).is_none() {
            p.removed.push(o.key);
        }
    }
    p.order_changed = was.nodes.len() != new.nodes.len()
        || was
            .nodes
            .iter()
            .zip(&new.nodes)
            .any(|(a, b)| a.key != b.key);
    let requested = (new.focus_serial != was.focus_serial)
        .then_some(new.focus)
        .flatten();
    let destination = || requested.or(new.focus).or_else(|| new.first());
    if new.nodes.is_empty() {
        if !was.nodes.is_empty() {
            p.screen_changed = Some(None);
        }
    } else if was.nodes.is_empty() || was.modal != new.modal {
        p.screen_changed = Some(destination());
    } else if p.order_changed
        || p.updated.iter().any(|k| moved(was, new, *k))
        || requested.is_some()
    {
        // The elements changed (added, removed, reordered, scrolled in or
        // out), or the game moved the focus: one layout change.
        p.layout_changed = Some(requested);
    }
    p
}

fn moved(old: &WindowSnapshot, new: &WindowSnapshot, k: NodeKey) -> bool {
    match (old.lookup(k), new.lookup(k)) {
        (Some(a), Some(b)) => a.role != b.role || a.state & AX_OFFSCREEN != b.state & AX_OFFSCREEN,
        _ => true,
    }
}

/// Map a logical rectangle onto a view of `view` size in points, with the
/// view's origin at `origin`. The safe area is already inside the logical
/// rectangle: it is never added again. None for a degenerate view or
/// non-finite geometry.
pub fn logical_to_view(
    r: AxRect,
    logical: [f32; 2],
    origin: [f64; 2],
    view: [f64; 2],
) -> Option<[f64; 4]> {
    let finite = [r.x, r.y, r.w, r.h, logical[0], logical[1]]
        .iter()
        .all(|v| v.is_finite())
        && view.iter().chain(&origin).all(|v| v.is_finite());
    if !finite || logical[0] <= 0. || logical[1] <= 0. || view[0] <= 0. || view[1] <= 0. {
        return None;
    }
    let sx = view[0] / logical[0] as f64;
    let sy = view[1] / logical[1] as f64;
    Some([
        origin[0] + r.x as f64 * sx,
        origin[1] + r.y as f64 * sy,
        r.w.max(0.) as f64 * sx,
        r.h.max(0.) as f64 * sy,
    ])
}

/// AppKit's unflipped views grow upwards: flip a top-down view rectangle.
pub fn flip_y(r: [f64; 4], view_height: f64) -> [f64; 4] {
    [r[0], view_height - r[1] - r[3], r[2], r[3]]
}

// ---- the mailbox --------------------------------------------------------------------

/// Spoken announcements waiting for the bridge; the oldest go first when a
/// game queues more than this.
pub const ANNOUNCEMENT_LIMIT: usize = 16;

/// The latest snapshot (latest wins), announcements in order, and one
/// scheduled main-thread drain at a time.
pub struct Mailbox {
    latest: Mutex<Option<Arc<WindowSnapshot>>>,
    announcements: Mutex<VecDeque<Arc<str>>>,
    scheduled: AtomicBool,
    attached: AtomicBool,
    epoch: AtomicU64,
    scheduler: Mutex<Option<fn(u64)>>,
    dropped: AtomicU64,
}

/// What a bridge takes in one drain.
#[derive(Default)]
pub struct Delivery {
    pub snapshot: Option<Arc<WindowSnapshot>>,
    pub announcements: Vec<Arc<str>>,
}

impl Default for Mailbox {
    fn default() -> Self {
        Self {
            latest: Mutex::new(None),
            announcements: Mutex::new(VecDeque::new()),
            scheduled: AtomicBool::new(false),
            attached: AtomicBool::new(false),
            epoch: AtomicU64::new(0),
            scheduler: Mutex::new(None),
            dropped: AtomicU64::new(0),
        }
    }
}

impl Mailbox {
    /// A bridge attaches to a view. `schedule` runs on the publishing
    /// thread and must only queue a drain (UIKit: `dispatch_async_f` to the
    /// main queue); None when the bridge drains by itself (AppKit's loop).
    /// Returns the view's epoch.
    pub fn attach(&self, schedule: Option<fn(u64)>) -> u64 {
        *self.scheduler.lock().unwrap() = schedule;
        let epoch = self.epoch.fetch_add(1, Ordering::SeqCst) + 1;
        self.latest.lock().unwrap().take();
        self.announcements.lock().unwrap().clear();
        self.scheduled.store(false, Ordering::SeqCst);
        self.attached.store(true, Ordering::SeqCst);
        epoch
    }
    /// The view is gone. Drains already queued for it find a newer epoch and
    /// do nothing.
    pub fn detach(&self, epoch: u64) {
        if self
            .epoch
            .compare_exchange(epoch, epoch + 1, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            self.attached.store(false, Ordering::SeqCst);
            *self.scheduler.lock().unwrap() = None;
            self.latest.lock().unwrap().take();
            self.announcements.lock().unwrap().clear();
        }
    }
    pub fn attached(&self) -> bool {
        self.attached.load(Ordering::Acquire)
    }
    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }
    pub fn publish(&self, snapshot: Arc<WindowSnapshot>) {
        if !self.attached() {
            return;
        }
        *self.latest.lock().unwrap() = Some(snapshot);
        self.wake();
    }
    pub fn announce(&self, message: &str) {
        if !self.attached() || message.trim().is_empty() {
            return;
        }
        {
            let mut q = self.announcements.lock().unwrap();
            if q.len() == ANNOUNCEMENT_LIMIT {
                q.pop_front();
                self.dropped.fetch_add(1, Ordering::Relaxed);
            }
            q.push_back(Arc::from(message));
        }
        self.wake();
    }
    fn wake(&self) {
        if !self.scheduled.swap(true, Ordering::AcqRel) {
            let schedule = *self.scheduler.lock().unwrap();
            if let Some(schedule) = schedule {
                schedule(self.epoch());
            }
        }
    }
    /// On the bridge's thread. The flag is cleared before taking, so a
    /// publication racing with this drain schedules another one instead of
    /// being lost. None when `epoch` is no longer the attached view's.
    pub fn take(&self, epoch: u64) -> Option<Delivery> {
        if epoch != self.epoch() || !self.attached() {
            return None;
        }
        self.scheduled.store(false, Ordering::SeqCst);
        let snapshot = self.latest.lock().unwrap().take();
        let announcements = self.announcements.lock().unwrap().drain(..).collect();
        Some(Delivery {
            snapshot,
            announcements,
        })
    }
    /// Announcements dropped because the queue was full.
    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }
}

pub static MAILBOX: LazyLock<Mailbox> = LazyLock::new(Mailbox::default);

// ---- capability -----------------------------------------------------------------------

static BRIDGE: AtomicBool = AtomicBool::new(false);
static DETECTS: AtomicBool = AtomicBool::new(false);
static RUNNING: AtomicBool = AtomicBool::new(false);
static REVISION: AtomicU32 = AtomicU32::new(0);
static OWNS_REMOTE: AtomicBool = AtomicBool::new(false);

/// Three separate facts, set by the platform on its main thread: a bridge is
/// installed, the platform can tell whether a screen reader runs, and one
/// runs now.
pub fn set_capability(bridge: bool, detects: bool, running: bool) {
    let a = BRIDGE.swap(bridge, Ordering::AcqRel);
    let b = DETECTS.swap(detects, Ordering::AcqRel);
    let c = RUNNING.swap(running && detects, Ordering::AcqRel);
    if (a, b, c) != (bridge, detects, running && detects) {
        REVISION.fetch_add(1, Ordering::AcqRel);
    }
}
pub fn screen_reader_running() -> bool {
    RUNNING.load(Ordering::Acquire)
}

/// `getAccessibilityPreference(field)`: the `AccessibilityPreference` fields
/// of src/ui/index.ts. Text scale, contrast and motion are not read from the
/// platform yet; they report their defaults with their capability clear.
pub fn preference(field: u32) -> f64 {
    let detects = DETECTS.load(Ordering::Acquire);
    let bridge = BRIDGE.load(Ordering::Acquire);
    match field {
        0 => REVISION.load(Ordering::Acquire) as f64,
        1 => ((detects as u32) * 8 + (bridge as u32) * 16) as f64,
        2 => 1.,
        5 => screen_reader_running().into(),
        6 => bridge.into(),
        _ => 0.,
    }
}

/// tvOS: VoiceOver runs and accessible UI is presented, so the Siri Remote's
/// directions and Select belong to VoiceOver. Set on the main thread by the
/// bridge, read by the press handlers and the pad poll.
pub fn set_owns_remote(owns: bool) -> bool {
    OWNS_REMOTE.swap(owns, Ordering::AcqRel) != owns
}
pub fn owns_remote() -> bool {
    OWNS_REMOTE.load(Ordering::Acquire)
}

/// The remote's pad frame while VoiceOver may own it: directions and Select
/// read neutral while it does, and after it gives the remote back until the
/// remote has been neutral once, so a held press never leaks into Bloom's
/// navigation. The pad stays connected throughout.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RemoteGate {
    #[default]
    Free,
    Owned,
    WaitNeutral,
}
impl RemoteGate {
    /// `dpad` and `select` are the raw remote; returns what Bloom may see.
    pub fn filter(&mut self, owned: bool, dpad: (f32, f32), select: f32) -> ((f32, f32), f32) {
        let neutral = dpad.0.abs() < 0.2 && dpad.1.abs() < 0.2 && select < 0.5;
        *self = match (*self, owned) {
            (_, true) => Self::Owned,
            (Self::Owned | Self::WaitNeutral, false) if !neutral => Self::WaitNeutral,
            _ => Self::Free,
        };
        if *self == Self::Free {
            (dpad, select)
        } else {
            ((0., 0.), 0.)
        }
    }
}

#[cfg(test)]
#[path = "accessibility_tests.rs"]
mod tests;
