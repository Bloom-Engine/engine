//! Runtime UI. Declaration writes one arena while input, drawing and semantic
//! queries read the other. The only publication point is the swap in end().
mod api;
mod focus;
mod input;
mod layout;
mod paint;
mod scroll;
mod semantics;
#[cfg(test)]
mod tests;

pub use semantics::AxPublisher;

use crate::{input::InputState, text_renderer::TextRenderer};
use input::Interaction;
use layout::{Metrics, Rect};
use std::collections::HashMap;
use std::ops::Range;

// Same values as UiRole in src/ui/index.ts. Zero is the implicit safe root.
const COLUMN: u8 = 1;
const ROW: u8 = 2;
const OVERLAY: u8 = 3;
const SCROLL: u8 = 4;
const TEXT: u8 = 5;
const IMAGE: u8 = 6;
const BUTTON: u8 = 7;
const TOGGLE: u8 = 8;
const SLIDER: u8 = 9;
const PROGRESS: u8 = 10;
const SCOPE: u8 = 11;
const LIST: u8 = 12;
const BINDING: u8 = 13;
const DROPDOWN: u8 = 14;
const OPTION: u8 = 15;
const DISABLED: u8 = 1;
const HIDDEN: u8 = 2;
const FOCUSED: u8 = 4;
const HOVERED: u8 = 8;
const PRESSED: u8 = 16;
const CHECKED: u8 = 32;

#[derive(Clone, Copy)]
struct Style {
    size: [f32; 2],
    min: [f32; 2],
    max: [f32; 2],
    offset: [f32; 2],
    padding: f32,
    margin: f32,
    gap: f32,
    grow: f32,
    align: u8,
    justify: u8,
    font: usize,
    em: f32,
    foreground: u32,
    background: Option<u32>,
    accent: u32,
    hover: u32,
    pressed: u32,
    scrim: u32,
    clip: bool,
}

impl Default for Style {
    fn default() -> Self {
        Self {
            size: [0.; 2],
            min: [0.; 2],
            max: [f32::INFINITY; 2],
            offset: [0.; 2],
            padding: 0.,
            margin: 0.,
            gap: 0.,
            grow: 0.,
            align: 3,
            justify: 0,
            font: 0,
            em: 20.,
            foreground: 0xf5f8ffff,
            background: None,
            accent: 0x64e4beff,
            hover: 0x365471ff,
            pressed: 0x42668aff,
            scrim: 0,
            clip: false,
        }
    }
}

#[derive(Default)]
struct Lines {
    key: Option<(usize, f32, f32)>,
    ranges: Vec<Range<usize>>,
}

#[derive(Default)]
struct Node {
    id: u32,
    role: u8,
    parent: usize,
    first: usize,
    last: usize,
    next: usize,
    style: Style,
    label: String,
    state: u8,
    neighbours: [u32; 4],
    value: f64,
    min: f64,
    max: f64,
    step: f64,
    rect: Rect,
    clip: Rect,
    scroll: f32,
    limit: f32,
    intrinsic: [f32; 2],
    lines: Lines,
    generation: u64,
    ax: semantics::AxMeta,
}
impl Node {
    fn visible(&self) -> bool {
        self.state & HIDDEN == 0
    }
    fn enabled(&self) -> bool {
        self.state & (DISABLED | HIDDEN) == 0
    }
    fn control(&self) -> bool {
        matches!(
            self.role,
            BUTTON | TOGGLE | SLIDER | BINDING | DROPDOWN | OPTION
        )
    }
    fn scrollable(&self) -> bool {
        matches!(self.role, SCROLL | LIST)
    }
    fn focusable(&self) -> bool {
        self.enabled() && self.control()
    }
    fn actions(&self) -> u8 {
        if !self.enabled() {
            return 0;
        }
        match self.role {
            BUTTON | BINDING | DROPDOWN | OPTION => 1 | 2,
            TOGGLE => 1 | 4,
            SLIDER => 1 | 8 | 16 | 32,
            SCROLL | LIST if self.limit > 0. => 64,
            _ => 0,
        }
    }
    fn pad(&self) -> f32 {
        self.style.padding
    }
    fn line_height(&self) -> f32 {
        self.style.em * 1.3
    }
}

struct Frame {
    nodes: Vec<Node>,
    ids: HashMap<u32, usize>,
    count: usize,
    modal: usize,
    metrics: Metrics,
}
impl Frame {
    fn new(capacity: usize) -> Self {
        let mut nodes = Vec::with_capacity(capacity + 1);
        nodes.resize_with(capacity + 1, Node::default);
        Self {
            nodes,
            ids: HashMap::with_capacity(capacity),
            count: 0,
            modal: 0,
            metrics: Metrics::default(),
        }
    }
    fn active(&self) -> &[Node] {
        &self.nodes[1..=self.count]
    }
    fn index(&self, id: u32) -> usize {
        self.ids.get(&id).copied().unwrap_or(0)
    }
    fn eligible(&self, id: u32) -> bool {
        self.nodes[self.index(id)].focusable()
    }
}

pub struct Ui {
    front: Frame,
    work: Frame,
    styles: Vec<Style>,
    parent: usize,
    skipped: usize,
    building: bool,
    errors: u32,
    input: Interaction,
    tv: bool,
    revision: u32,
}

impl Ui {
    // Even when the menu is closed and the game stops declaring its UI.
    pub(crate) fn release_buttons(&mut self, input: &InputState) {
        self.input.release(input);
    }

    fn new(capacity: usize, tv: bool) -> Self {
        Self {
            front: Frame::new(capacity),
            work: Frame::new(capacity),
            styles: vec![Style::default()],
            parent: 0,
            skipped: 0,
            building: false,
            errors: 0,
            input: Interaction::new(capacity),
            tv,
            revision: 0,
        }
    }
    fn begin(&mut self, mut metrics: Metrics, dt: f64, input: &mut InputState) {
        let old = self.front.metrics;
        metrics.revision = old.revision;
        self.input.poll(&self.front, dt, input, old == metrics);
        if old != metrics {
            metrics.revision = old.revision.wrapping_add(1);
        }
        self.work.metrics = metrics;
        self.work.ids.clear();
        self.work.count = 0;
        self.work.modal = 0;
        self.work.nodes[0] = Node::default();
        self.parent = 0;
        self.skipped = 0;
        self.errors = 0;
        self.building = true;
    }

    #[allow(clippy::too_many_arguments)]
    fn declare(
        &mut self,
        id: u32,
        role: u8,
        label: &str,
        style: usize,
        flags: u8,
        mut value: f64,
        min: f64,
        max: f64,
        step: f64,
    ) -> f64 {
        let container = matches!(role, COLUMN | ROW | OVERLAY | SCROLL | SCOPE | LIST);
        let f = &mut self.work;
        if !self.building
            || self.skipped != 0
            || id == 0
            || !(COLUMN..=OPTION).contains(&role)
            || f.count + 1 >= f.nodes.len()
            || f.ids.contains_key(&id)
        {
            self.errors += 1;
            if container {
                self.skipped += 1
            }
            return if role == BUTTON { 0. } else { value };
        }
        let i = f.count + 1;
        f.ids.insert(id, i);
        f.count = i;
        let parent = self.parent;
        let prev = f.nodes[parent].last;
        if prev == 0 {
            f.nodes[parent].first = i
        } else {
            f.nodes[prev].next = i
        }
        f.nodes[parent].last = i;
        let state = (flags | f.nodes[parent].state) & (DISABLED | HIDDEN);
        let mut s = self.styles.get(style).copied().unwrap_or_default();
        s.em = s.em.max(f.metrics.min_em);
        if f.nodes[parent].role == LIST {
            s.size[1] = f.nodes[parent].step as f32;
            s.min[1] = s.size[1];
            s.max[1] = s.size[1];
            s.margin = 0.;
            s.grow = 0.;
        }
        if role == LIST {
            s.gap = 0.;
            s.justify = 0;
        }
        let n = &mut f.nodes[i];
        // Reuse label storage and line breaks on unchanged declarations.
        if n.label != label {
            n.label.clear();
            n.label.push_str(label);
            n.lines.key = None;
        }
        let old = if i <= self.front.count && self.front.nodes[i].id == id {
            &self.front.nodes[i]
        } else {
            &self.front.nodes[self.front.index(id)]
        };
        let same = old.role == role;
        // Same id and role as in the previous tree: the same node to a
        // screen reader. New, reappearing or changed role: a new generation.
        let generation = self
            .input
            .ax
            .generation((same && old.id == id).then_some(old.generation));
        let active = same && state == 0;
        let result = if active { self.input.result(id) } else { None };
        let clicks = result.map_or(0, |r| r.clicks);
        let mut max = if role == OPTION { max } else { max.max(min) };
        let mut min = min;
        let mut step = step;
        if role == TOGGLE && clicks % 2 != 0 {
            value = if value == 0. { 1. } else { 0. };
        }
        if role == BINDING || role == DROPDOWN {
            value = result.and_then(|r| r.selection).unwrap_or(value);
        }
        if role == SLIDER || role == PROGRESS {
            // Drags, steps and set values were applied in arrival order.
            if let Some(v) = result.and_then(|r| r.slider) {
                value = v;
            }
            value = value.max(min).min(max);
        }
        if role == SCOPE {
            // A scope uses the scalar slots for its default child (value),
            // opener (min), dropdown owner (max) and scope flags (step).
            step = flags as f64;
            min = if same && old.enabled() {
                old.min
            } else {
                self.input.focus as f64
            };
            max = max.max(0.);
            if flags & focus::MODAL != 0 && state == 0 {
                f.modal = i;
            }
        }
        let scroll = if matches!(role, SCROLL | LIST) {
            self.input.motion(id).offset as f32
        } else {
            0.
        };
        *n = Node {
            id,
            role,
            parent,
            style: s,
            state,
            value,
            min,
            max,
            step,
            scroll,
            label: std::mem::take(&mut n.label),
            lines: std::mem::take(&mut n.lines),
            generation,
            ax: {
                let mut ax = std::mem::take(&mut n.ax);
                ax.reset();
                ax
            },
            ..Node::default()
        };
        if container {
            self.parent = i;
        }
        if role == LIST {
            let previous_height = if same { old.rect.size[1] } else { 0. };
            self.list_range(i, previous_height);
            return self.work.nodes[i].min;
        }
        if role == BUTTON || role == OPTION {
            f64::from(clicks != 0)
        } else {
            value
        }
    }
    fn pop(&mut self) {
        if self.skipped > 0 {
            self.skipped -= 1;
        } else if self.parent != 0 {
            self.parent = self.work.nodes[self.parent].parent;
        } else {
            self.errors += 1;
        }
    }
    fn end(&mut self, text: &mut TextRenderer) {
        if !self.building {
            return;
        }
        self.building = false;
        if self.parent != 0 || self.skipped != 0 {
            self.errors += 1;
        }
        let f = &mut self.work;
        let input = &mut self.input;
        input.reconcile(&self.front, f);
        let split = !input.modal_active && input.split.iter().any(|s| s.scope != 0);
        let pressed = input.pointers.iter().any(|p| p.capture != 0);
        for i in 1..=f.count {
            // Input was polled against the previous tree. Publish interaction
            // states only inside the current top modal, even after reparenting.
            let interactive = f.inside(i, f.modal);
            let n = &mut f.nodes[i];
            if n.role == TOGGLE && n.value != 0. {
                n.state |= CHECKED;
            }
            if interactive && n.focusable() {
                if input.focus == n.id {
                    n.state |= FOCUSED;
                    if input.confirm != 0 {
                        n.state |= PRESSED;
                    }
                }
                if split {
                    for seat in &input.split {
                        if seat.focus == n.id {
                            n.state |= FOCUSED;
                            if seat.confirm != 0 {
                                n.state |= PRESSED;
                            }
                        }
                    }
                }
                if input.hover == n.id {
                    n.state |= HOVERED;
                }
                if (pressed && input.pointers.iter().any(|p| p.capture == n.id))
                    || input.binding == n.id
                {
                    n.state |= PRESSED;
                }
            }
        }
        let mut reveal = [0; 6];
        reveal[5] = std::mem::take(&mut input.ax.reveal);
        for (i, s) in std::iter::once(&mut input.main)
            .chain(&mut input.split)
            .enumerate()
        {
            if s.reveal {
                reveal[i] = s.focus;
                s.reveal = false;
            }
        }
        f.layout(text, reveal);
        input.ax.reconcile(&self.front, f);
        input.motions.retain_mut(|m| {
            let n = &f.nodes[f.index(m.id)];
            if !n.scrollable() {
                return false;
            }
            if n.scroll != m.offset as f32 {
                m.offset = n.scroll as f64;
                m.stop();
            }
            true
        });
        self.revision = self.revision.wrapping_add(1);
        std::mem::swap(&mut self.front, &mut self.work);
    }
}
