use super::*;
use crate::input_events::{Phase, MOUSE};

#[derive(Default, Copy, Clone)]
pub(super) struct Pointer {
    pub owned: bool,
    pub released: bool,
    pub capture: u32,
    pub scroll: u32,
    start: f32,
    y: f32,
    time: f64,
    velocity: f64,
    dragging: bool,
}

#[derive(Default)]
pub(super) struct Motion {
    pub id: u32,
    pub offset: f64,
    pub velocity: f64,
    target: Option<f64>,
}
impl Motion {
    pub fn stop(&mut self) {
        self.velocity = 0.;
        self.target = None;
    }
    pub fn advance(&mut self, dt: f64, limit: f64, reduced: bool) {
        let dt = dt.max(0.);
        if let Some(target) = self.target {
            self.offset = target + (self.offset - target) * (-18. * dt).exp();
            if reduced || (self.offset - target).abs() < 0.01 {
                self.offset = target;
                self.stop();
            }
        } else if reduced {
            self.stop();
        } else if self.velocity != 0. {
            // Exact integral of dv/dt = -6v, independent of the frame subdivision.
            let decay = (-6. * dt).exp();
            self.offset += self.velocity * (1. - decay) / 6.;
            self.velocity *= decay;
        }
        let bounded = self.offset.clamp(0., limit);
        if bounded != self.offset {
            self.stop();
            self.offset = bounded;
        }
    }
}

impl Interaction {
    pub fn motion(&mut self, id: u32) -> &mut Motion {
        if let Some(i) = self.motions.iter().position(|m| m.id == id) {
            return &mut self.motions[i];
        }
        self.motions.push(Motion {
            id,
            ..Default::default()
        });
        self.motions.last_mut().unwrap()
    }
    pub fn advance_scroll(&mut self, f: &Frame, dt: f64) {
        for m in &mut self.motions {
            let i = f.index(m.id);
            if f.inside(i, f.modal) {
                m.advance(dt, f.nodes[i].limit as f64, self.reduced);
            }
        }
    }
    // Bubble any unused delta to an enclosing scroll view.
    pub fn scroll(&mut self, f: &Frame, mut id: u32, mut delta: f64, animate: bool) -> f64 {
        while id != 0 && delta != 0. {
            let i = f.index(id);
            if !f.inside(i, f.modal) {
                break;
            }
            let n = &f.nodes[i];
            let ease = animate && !self.reduced;
            let m = self.motion(id);
            let start = if ease {
                m.target.unwrap_or(m.offset)
            } else {
                m.offset
            };
            let next = (start + delta).clamp(0., n.limit as f64);
            m.stop();
            if ease {
                m.target = Some(next);
            } else {
                m.offset = next;
            }
            delta -= next - start;
            id = f.scroll_parent(n.parent);
        }
        delta
    }
    pub fn pointer(&mut self, f: &Frame, id: usize, phase: Phase, at: [f32; 2], time: f64) {
        let (hit, scroll) = f.hit(at);
        let mut p = self.pointers[id];
        let touch = id < MOUSE;
        let y = at[1];
        if id == MOUSE {
            self.hover = hit;
            self.wants_pointer |= scroll != 0;
        }
        if phase == Phase::Down {
            p = Pointer {
                owned: hit != 0 || scroll != 0 || f.modal != 0,
                capture: hit,
                scroll,
                start: y,
                y,
                time,
                ..Default::default()
            };
            if id > MOUSE {
                p.capture = 0;
            }
            if p.scroll != 0 {
                self.motion(scroll).stop();
            }
            if p.capture != 0 {
                let seat = self
                    .split
                    .iter_mut()
                    .find(|s| f.modal == 0 && s.scope != 0 && f.accepts(hit, s.scope));
                seat.unwrap_or(&mut self.main).set_focus(hit);
            }
        }
        if phase == Phase::Cancel {
            p.capture = 0;
            p.scroll = 0;
            p.released = true;
        } else if p.owned {
            let n = &f.nodes[f.index(p.capture)];
            if n.role == SLIDER && n.focusable() {
                let track = n.track();
                let t = ((at[0] - track.pos[0]) / track.size[0].max(1.)).clamp(0., 1.) as f64;
                self.slide(f, n.id, super::semantics::Slide::Drag(t));
            } else if touch && p.scroll != 0 && phase != Phase::Down {
                p.dragging |= (p.start - y).abs() > 6.;
                if p.dragging {
                    if self.focus == p.capture {
                        self.reveal = false;
                    }
                    p.capture = 0;
                    let delta = (p.y - y) as f64;
                    if delta != 0. {
                        self.scroll(f, p.scroll, delta, false);
                        p.velocity = (delta / (time - p.time).max(0.001)).clamp(-4000., 4000.);
                        p.time = time;
                        p.y = y;
                    }
                    if phase == Phase::Up && !self.reduced && time - p.time <= 0.1 {
                        self.motion(p.scroll).velocity = p.velocity;
                    }
                }
            }
            if phase == Phase::Up {
                if p.capture != 0 && p.capture == hit {
                    self.activate(f, hit);
                }
                p.capture = 0;
                p.scroll = 0;
                p.released = true;
            }
        }
        self.pointers[id] = p;
    }
}

impl Ui {
    pub fn list_range(&mut self, i: usize, previous_height: f32) {
        let n = &mut self.work.nodes[i];
        let height = if n.style.size[1] > 0. {
            n.style.size[1]
        } else if previous_height > 0. {
            previous_height
        } else {
            let h = self.work.metrics.root().size[1];
            if n.style.size[1] < 0. {
                h * (-n.style.size[1]) / 100.
            } else {
                h
            }
        };
        let view = (height - 2. * n.pad()).max(0.) as f64;
        n.step = n.step.max(1.);
        n.value = n.value.clamp(0., u32::MAX as f64).floor();
        let limit = (n.step * n.value - view).max(0.);
        let m = self.input.motion(n.id);
        m.offset = m.offset.clamp(0., limit);
        let mut offset = m.offset;
        for seat in std::iter::once(&self.input.main).chain(&self.input.split) {
            // When navigation reaches a guard row, shift the declaration
            // window now so another offscreen row is ready next frame.
            let previous = &self.front.nodes[self.front.index(seat.focus)];
            let parent = &self.front.nodes[previous.parent];
            if seat.reveal && parent.id == n.id && parent.role == LIST {
                let top = (previous.rect.pos[1] - parent.rect.pos[1] - parent.pad() + parent.scroll)
                    as f64;
                let top = (top / n.step).round() * n.step;
                offset = offset.max(top + n.step - view).min(top).clamp(0., limit);
            }
            if let Some((id, row)) = seat.row {
                if id == n.id && (row as f64) < n.value {
                    let top = row as f64 * n.step;
                    offset = offset.max(top + n.step - view).min(top);
                }
            }
        }
        let m = self.input.motion(n.id);
        if offset != m.offset {
            m.stop();
            m.offset = offset;
        }
        n.scroll = offset as f32;
        // Internal range is half open and includes one guard row on each side.
        n.min = ((offset / n.step).floor() - 1.).max(0.);
        n.max = ((offset + view) / n.step).ceil().min(n.value);
        n.max = (n.max + 1.).min(n.value);
    }
}
