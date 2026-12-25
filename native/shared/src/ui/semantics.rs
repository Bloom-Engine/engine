//! What the UI shows a screen reader: node generations, accessibility
//! metadata and focus, semantic actions, and the window snapshot published
//! to a platform bridge (`crate::accessibility`).
use super::*;
use crate::accessibility::{
    AxRect, AxRole, Mailbox, NodeKey, SemanticAction, SemanticNode, SemanticOperation,
    WindowSnapshot, AX_CHECKBOX, AX_DECORATIVE, AX_DISABLED, AX_OFFSCREEN, AX_SELECTED,
    AX_UI_FOCUSED,
};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

/// `uiAccessibility` metadata. Reset on every declaration, keeping capacity.
#[derive(Default)]
pub(super) struct AxMeta {
    pub label: String,
    pub value: String,
    pub hint: String,
    pub flags: u8,
}
impl AxMeta {
    pub fn reset(&mut self) {
        self.label.clear();
        self.value.clear();
        self.hint.clear();
        self.flags = 0;
    }
}

/// A key back and a screen reader's Escape this close together are one Back.
const BACK_WINDOW: f64 = 0.3;

#[derive(Default)]
pub(super) struct AxState {
    pub context: u64,
    next_generation: u64,
    /// Accessibility focus (id, generation): VoiceOver's, never the controller ring.
    pub focus: Option<(u32, u64)>,
    /// `uiAccessibilityFocus`, applied at the next uiEnd.
    pub request: u32,
    /// Increases when the game moves the accessibility focus itself.
    pub serial: u64,
    /// Scroll a node into view at the next layout (a focused, clipped node).
    pub reveal: u32,
    /// Accessibility focus before each open modal, innermost last.
    restore: Vec<(u32, Option<(u32, u64)>)>,
    last_back: Option<(f64, bool)>,
    /// A screen reader runs (read at `ui_begin`).
    pub reader: bool,
    /// While it runs: a key or pad drove this UI last, not the screen reader.
    navigated: bool,
    pub accepted: u32,
    pub rejected: u32,
}

impl AxState {
    /// Whether the controller focus is drawn. The screen reader draws its own
    /// frame, so while it drives the UI a second outline only misleads.
    pub fn ring_shown(&self) -> bool {
        !self.reader || self.navigated
    }
    /// A key or pad event this UI took: the person needs to see its focus.
    pub fn navigated(&mut self) {
        self.navigated = self.reader;
    }
    /// Before each poll, so that a reader starting later starts without a ring.
    pub fn poll_ring(&mut self) {
        self.navigated &= self.reader;
    }
    /// Zero is never a generation.
    pub fn generation(&mut self, keep: Option<u64>) -> u64 {
        match keep {
            Some(g) if g != 0 => g,
            _ => {
                self.next_generation += 1;
                self.next_generation
            }
        }
    }
    pub fn key(&self, n: &Node) -> NodeKey {
        NodeKey {
            context: self.context,
            id: n.id,
            generation: n.generation,
        }
    }
    /// True when this Back repeats one from the other source (a key or the
    /// remote's Menu, or the screen reader's Escape) within `BACK_WINDOW`.
    pub fn duplicate_back(&mut self, at: f64, semantic: bool) -> bool {
        if let Some((t, s)) = self.last_back {
            if s != semantic && (at - t).abs() < BACK_WINDOW {
                self.last_back = None;
                return true;
            }
        }
        self.last_back = Some((at, semantic));
        false
    }
    fn valid(f: &Frame, focus: (u32, u64)) -> bool {
        let i = f.index(focus.0);
        i != 0 && f.nodes[i].generation == focus.1 && f.exposed(i).is_some()
    }
    fn first(f: &Frame) -> Option<(u32, u64)> {
        let root = f.modal.max(1);
        (root..=f.count)
            .find(|&i| {
                f.exposed(i)
                    .is_some_and(|r| !matches!(r, AxRole::Group | AxRole::ScrollArea))
            })
            .map(|i| (f.nodes[i].id, f.nodes[i].generation))
    }
    fn set(&mut self, focus: Option<(u32, u64)>) {
        self.focus = focus;
        self.serial += 1;
    }

    /// After layout, before the swap: modal save and restore, explicit
    /// requests, and a replacement when the focused node went away.
    pub fn reconcile(&mut self, old: &Frame, f: &Frame) {
        let prior = old.nodes[old.modal].id;
        let top = f.nodes[f.modal].id;
        // A modal still declared as one is under a new one, not closed.
        let open = |id: u32| {
            let n = &f.nodes[f.index(id)];
            n.role == SCOPE && n.enabled() && n.step as u8 & focus::MODAL != 0
        };
        if prior != top {
            if old.modal != 0 && !open(prior) {
                if let Some(at) = self.restore.iter().rposition(|r| r.0 == prior) {
                    let (_, saved) = self.restore.remove(at);
                    self.restore.truncate(at);
                    let back = saved.filter(|s| Self::valid(f, *s));
                    self.set(back.or_else(|| Self::first(f)));
                }
            }
            if f.modal != 0 && !self.restore.iter().any(|r| r.0 == top) {
                self.restore.push((top, self.focus));
                let preferred = f.default_focus(0);
                let i = f.index(preferred);
                let into =
                    (i != 0 && f.exposed(i).is_some()).then(|| (preferred, f.nodes[i].generation));
                self.set(into.or_else(|| Self::first(f)));
            }
        }
        self.restore.retain(|r| f.index(r.0) != 0);
        if self.request != 0 {
            let i = f.index(std::mem::take(&mut self.request));
            if i != 0 && f.exposed(i).is_some() {
                self.set(Some((f.nodes[i].id, f.nodes[i].generation)));
                self.reveal = f.nodes[i].id;
            }
        }
        if let Some(focus) = self.focus.filter(|s| !Self::valid(f, *s)) {
            // The next surviving node after it, then its nearest surviving
            // ancestor, then the first node.
            let oi = old.index(focus.0);
            let survivor = |j: usize| {
                let c = &old.nodes[j];
                Some((c.id, c.generation)).filter(|s| Self::valid(f, *s))
            };
            let mut next = None;
            if oi != 0 {
                next = (oi + 1..=old.count).find_map(survivor);
                let mut p = old.nodes[oi].parent;
                while next.is_none() && p != 0 {
                    next = survivor(p);
                    p = old.nodes[p].parent;
                }
            }
            self.set(next.or_else(|| Self::first(f)));
        }
    }
}

impl Node {
    pub(super) fn ax_label(&self) -> &str {
        if self.ax.label.is_empty() {
            &self.label
        } else {
            &self.ax.label
        }
    }
}

fn ax_rect(r: Rect) -> AxRect {
    AxRect {
        x: r.pos[0],
        y: r.pos[1],
        w: r.size[0],
        h: r.size[1],
    }
}

impl Frame {
    /// The role a screen reader sees, or None when the node is not exposed:
    /// hidden, decorative, behind the top modal, clipped away outside any
    /// scroll view, an unlabelled text, image or structural container.
    pub(super) fn exposed(&self, i: usize) -> Option<AxRole> {
        let n = &self.nodes[i];
        if i == 0 || !n.visible() || n.ax.flags & AX_DECORATIVE != 0 || !self.inside(i, self.modal)
        {
            return None;
        }
        if n.rect.intersect(n.clip).empty() && (n.rect.empty() || self.scroll_parent(n.parent) == 0)
        {
            return None;
        }
        let labelled = !n.ax_label().is_empty();
        Some(match n.role {
            BUTTON => AxRole::Button,
            BINDING => AxRole::KeyBinding,
            DROPDOWN => AxRole::Dropdown,
            OPTION => AxRole::Option,
            SLIDER => AxRole::Slider,
            TOGGLE if n.ax.flags & AX_CHECKBOX != 0 => AxRole::Checkbox,
            TOGGLE => AxRole::Toggle,
            PROGRESS => AxRole::Progress,
            TEXT if labelled => AxRole::Text,
            IMAGE if labelled => AxRole::Image,
            SCROLL | LIST if n.limit > 0. && n.enabled() => AxRole::ScrollArea,
            COLUMN | ROW | OVERLAY | SCROLL | SCOPE | LIST if labelled => AxRole::Group,
            _ => return None,
        })
    }

    fn container(&self, mut i: usize) -> usize {
        while i != 0 {
            i = self.nodes[i].parent;
            if matches!(self.exposed(i), Some(AxRole::Group | AxRole::ScrollArea)) {
                return i;
            }
        }
        0
    }

    fn ax_state(&self, i: usize) -> u8 {
        let n = &self.nodes[i];
        let mut s = 0;
        if !n.enabled() {
            s |= AX_DISABLED;
        }
        if n.state & CHECKED != 0 {
            s |= AX_SELECTED;
        }
        if n.role == OPTION {
            let owner = &self.nodes[self.index(n.min as u32)];
            if owner.role == DROPDOWN && owner.value == n.value {
                s |= AX_SELECTED;
            }
        }
        if n.state & FOCUSED != 0 {
            s |= AX_UI_FOCUSED;
        }
        if n.rect.intersect(n.clip).empty() {
            s |= AX_OFFSCREEN;
        }
        s
    }

    /// Reading order is declaration order, the order of the semantic API.
    fn exposed_nodes(&self) -> impl Iterator<Item = (usize, AxRole)> + '_ {
        let root = self.modal.max(1);
        (root..=self.count).filter_map(move |i| self.exposed(i).map(|r| (i, r)))
    }

    /// Everything a snapshot would carry, hashed without allocating, so an
    /// unchanged UI publishes nothing.
    fn ax_hash(&self, ax: &AxState, h: &mut impl Hasher) {
        ax.context.hash(h);
        ax.serial.hash(h);
        ax.focus.hash(h);
        self.metrics.logical.hash(h);
        self.nodes[self.modal].id.hash(h);
        for (i, role) in self.exposed_nodes() {
            let n = &self.nodes[i];
            (
                n.id,
                n.generation,
                role as u8,
                n.ax_label(),
                &n.ax.value,
                &n.ax.hint,
            )
                .hash(h);
            // The raw parent: a changed exposed container shows up as a
            // node of its own appearing, changing or going.
            (
                n.ax.flags,
                self.ax_state(i),
                n.actions(),
                self.nodes[n.parent].id,
            )
                .hash(h);
            for v in [n.value, n.min, n.max, n.step] {
                v.to_bits().hash(h);
            }
            let visible = n.rect.intersect(n.clip);
            for v in [
                n.rect.pos,
                n.rect.size,
                visible.pos,
                visible.size,
                [n.scroll, n.limit],
            ] {
                v.map(f32::to_bits).hash(h);
            }
        }
    }

    pub(super) fn project(
        &self,
        ax: &AxState,
        prev: &HashMap<NodeKey, &SemanticNode>,
        out: &mut Vec<SemanticNode>,
    ) {
        let reuse = |s: &str, old: Option<&Arc<str>>| -> Arc<str> {
            match old {
                Some(o) if &**o == s => o.clone(),
                _ => Arc::from(s),
            }
        };
        let optional = |s: &str, old: Option<&Option<Arc<str>>>| {
            (!s.is_empty()).then(|| reuse(s, old.and_then(|o| o.as_ref())))
        };
        for (i, role) in self.exposed_nodes() {
            let n = &self.nodes[i];
            let key = ax.key(n);
            let old = prev.get(&key);
            let parent = self.container(i);
            let scroller = self.scroll_parent(n.parent);
            let scroller = self.index(scroller);
            out.push(SemanticNode {
                key,
                parent: (parent != 0).then(|| ax.key(&self.nodes[parent])),
                scroller: (scroller != 0 && self.exposed(scroller) == Some(AxRole::ScrollArea))
                    .then(|| ax.key(&self.nodes[scroller])),
                role,
                label: reuse(n.ax_label(), old.map(|o| &o.label)),
                value: optional(&n.ax.value, old.map(|o| &o.value)),
                hint: optional(&n.ax.hint, old.map(|o| &o.hint)),
                flags: n.ax.flags,
                state: self.ax_state(i),
                actions: n.actions(),
                number: n.value,
                min: n.min,
                max: n.max,
                step: n.step,
                bounds: ax_rect(n.rect),
                visible: ax_rect(n.rect.intersect(n.clip)),
                scroll: n.scroll,
                scroll_max: n.limit,
            });
        }
    }
}

impl Interaction {
    /// A screen reader's action, checked against the published tree: the
    /// context, the node and its generation, the top modal, and what the node
    /// allows now. A stale key is rejected, never retargeted.
    pub(super) fn semantic(&mut self, f: &Frame, a: SemanticAction) {
        let i = f.index(a.target.id);
        let n = &f.nodes[i];
        let role = f.exposed(i);
        let ok = a.target.context == self.ax.context
            && i != 0
            && n.generation == a.target.generation
            && role.is_some();
        let actions = n.actions();
        // The bridge also reports the focus this UI gave it (a modal opened
        // with a pad): an echo, not the person moving the screen reader.
        let echo = self.ax.focus == Some((n.id, n.generation));
        let applied = ok
            && match a.operation {
                SemanticOperation::Activate if actions & 6 != 0 => {
                    self.activate(f, n.id);
                    true
                }
                SemanticOperation::Increment | SemanticOperation::Decrement
                    if n.role == SLIDER && actions & 24 != 0 =>
                {
                    let d = if a.operation == SemanticOperation::Increment {
                        1.
                    } else {
                        -1.
                    };
                    self.slide(f, n.id, Slide::Step(d));
                    true
                }
                SemanticOperation::SetValue(v)
                    if n.role == SLIDER && actions & 32 != 0 && v.is_finite() =>
                {
                    self.slide(f, n.id, Slide::Set(v));
                    true
                }
                SemanticOperation::Scroll(pages) if actions & 64 != 0 && pages.is_finite() => {
                    let page = (n.rect.size[1] - 2. * n.pad()).max(1.);
                    self.scroll(f, n.id, (pages * page) as f64, false);
                    true
                }
                SemanticOperation::Escape => {
                    self.go_back(f, 0);
                    true
                }
                SemanticOperation::FocusGained => {
                    self.ax.focus = Some((n.id, n.generation));
                    self.ax.reveal = n.id;
                    true
                }
                SemanticOperation::FocusLost => {
                    if self.ax.focus == Some((n.id, n.generation)) {
                        self.ax.focus = None;
                    }
                    true
                }
                _ => false,
            };
        if applied {
            self.ax.accepted += 1;
            match a.operation {
                SemanticOperation::FocusLost | SemanticOperation::Escape => {}
                SemanticOperation::FocusGained if echo => {}
                _ => self.ax.navigated = false,
            }
        } else {
            self.ax.rejected += 1;
        }
    }
}

/// One slider change in arrival order (pointer drag, controller step,
/// screen reader step or value).
#[derive(Clone, Copy)]
pub(super) enum Slide {
    Drag(f64),
    Step(f64),
    Set(f64),
}

impl Interaction {
    pub(super) fn slide(&mut self, f: &Frame, id: u32, op: Slide) {
        let n = &f.nodes[f.index(id)];
        let (min, max, step) = (n.min, n.max.max(n.min), n.step);
        let quantise = |v: f64| {
            if step > 0. {
                min + ((v - min) / step).round() * step
            } else {
                v
            }
        };
        let published = n.value;
        let o = self.outcome(id);
        let current = o.slider.unwrap_or(published);
        let v = match op {
            Slide::Drag(t) => {
                let v = min + t * (max - min);
                if t < 1. {
                    quantise(v)
                } else {
                    v
                }
            }
            Slide::Step(d) => current + d * step.max(0.),
            Slide::Set(v) => quantise(v),
        };
        o.slider = Some(v.clamp(min, max));
    }
}

/// The window-level projection: the contexts drawn this frame, in draw
/// order, published once at the end of the frame while a bridge is attached.
#[derive(Default)]
pub struct AxPublisher {
    presented: Vec<f64>,
    hash: Option<(u64, u64)>,
    publication: u64,
    serials: Vec<(f64, u64)>,
    serial: u64,
    last: Option<Arc<WindowSnapshot>>,
}

impl AxPublisher {
    pub fn presented(&mut self, h: f64) {
        if !self.presented.contains(&h) {
            self.presented.push(h);
        }
    }

    /// Publish when what a screen reader would see changed. Returns whether
    /// it published.
    pub fn end_frame(
        &mut self,
        uis: &crate::handles::HandleRegistry<Ui>,
        mailbox: &Mailbox,
    ) -> bool {
        let presented = std::mem::take(&mut self.presented);
        let published = self.publish(&presented, uis, mailbox);
        self.presented = presented;
        self.presented.clear();
        published
    }

    fn publish(
        &mut self,
        drawn: &[f64],
        uis: &crate::handles::HandleRegistry<Ui>,
        mailbox: &Mailbox,
    ) -> bool {
        if !mailbox.attached() {
            self.hash = None;
            self.last = None;
            return false;
        }
        let live = || drawn.iter().filter_map(|&h| uis.get(h).map(|u| (h, u)));
        // A modal in the last drawn context that has one hides every other context.
        let top = live()
            .rev()
            .find(|(_, u)| u.front.modal != 0)
            .map(|(h, _)| h);
        let shown = || live().filter(|(h, _)| top.is_none_or(|t| t == *h));
        let mut hasher = Fx::default();
        for (_, u) in shown() {
            u.front.ax_hash(&u.input.ax, &mut hasher);
        }
        let hash = (mailbox.epoch(), hasher.finish());
        if self.hash == Some(hash) {
            return false;
        }
        self.hash = Some(hash);
        let serials: Vec<(f64, u64)> = shown().map(|(h, u)| (h, u.input.ax.serial)).collect();
        if serials.iter().any(|s| !self.serials.contains(s)) {
            self.serial += 1;
        }
        self.serials = serials;
        self.publication += 1;
        // Unchanged strings keep their storage.
        let prev: HashMap<NodeKey, &SemanticNode> = self
            .last
            .iter()
            .flat_map(|l| &l.nodes)
            .map(|n| (n.key, n))
            .collect();
        let mut snapshot = WindowSnapshot {
            publication: self.publication,
            focus_serial: self.serial,
            ..Default::default()
        };
        for (_, u) in shown() {
            let f = &u.front;
            if snapshot.logical == [0.; 2] {
                snapshot.logical = f.metrics.logical.map(|v| v as f32);
            }
            if f.modal != 0 {
                snapshot.modal = Some(u.input.ax.key(&f.nodes[f.modal]));
            }
            if snapshot.focus.is_none() {
                snapshot.focus = u.input.ax.focus.map(|(id, generation)| NodeKey {
                    context: u.input.ax.context,
                    id,
                    generation,
                });
            }
            f.project(&u.input.ax, &prev, &mut snapshot.nodes);
        }
        drop(prev);
        let snapshot = Arc::new(snapshot);
        self.last = Some(snapshot.clone());
        mailbox.publish(snapshot);
        true
    }
}

/// Change detection for the unchanged-frame test, not a map: each step is a
/// bijection of the state, so any one changed word changes the result.
#[derive(Default)]
struct Fx(u64);
impl Fx {
    fn add(&mut self, w: u64) {
        self.0 = (self.0.rotate_left(5) ^ w).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}
impl Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            self.add(u64::from_le_bytes(c.try_into().unwrap()));
        }
        let rest = chunks.remainder();
        if !rest.is_empty() {
            let mut w = [0; 8];
            w[..rest.len()].copy_from_slice(rest);
            self.add(u64::from_le_bytes(w) ^ ((rest.len() as u64) << 56));
        }
    }
    fn write_u8(&mut self, v: u8) {
        self.add(v.into())
    }
    fn write_u32(&mut self, v: u32) {
        self.add(v.into())
    }
    fn write_u64(&mut self, v: u64) {
        self.add(v)
    }
    fn write_usize(&mut self, v: usize) {
        self.add(v as u64)
    }
}
