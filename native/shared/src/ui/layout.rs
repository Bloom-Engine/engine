use super::*;
use crate::{device_class::DeviceClass, renderer::Renderer};

#[derive(Default, Clone, Copy, PartialEq, Debug)]
pub(super) struct Rect {
    pub pos: [f32; 2],
    pub size: [f32; 2],
}
impl Rect {
    pub fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self {
            pos: [x, y],
            size: [w.max(0.), h.max(0.)],
        }
    }
    pub fn end(self, a: usize) -> f32 {
        self.pos[a] + self.size[a]
    }
    pub fn inset(self, d: f32) -> Self {
        Self::new(
            self.pos[0] + d,
            self.pos[1] + d,
            self.size[0] - 2. * d,
            self.size[1] - 2. * d,
        )
    }
    pub fn intersect(self, b: Self) -> Self {
        let mut r = self;
        for a in 0..2 {
            r.pos[a] = self.pos[a].max(b.pos[a]);
            r.size[a] = (self.end(a).min(b.end(a)) - r.pos[a]).max(0.);
        }
        r
    }
    pub fn contains(self, p: [f32; 2]) -> bool {
        (0..2).all(|a| p[a] >= self.pos[a] && p[a] < self.end(a))
    }
    pub fn empty(self) -> bool {
        self.size[0] <= 0. || self.size[1] <= 0.
    }
    pub fn snap(mut self, scale: [f32; 2]) -> Self {
        for (a, d) in scale.into_iter().enumerate() {
            let end = (self.end(a) * d).round();
            self.pos[a] = (self.pos[a] * d).round();
            self.size[a] = (end - self.pos[a]) / d;
            self.pos[a] /= d;
        }
        self
    }
}

#[derive(Clone, Copy, Default, PartialEq)]
pub(super) struct Metrics {
    pub revision: u32,
    pub logical: [u32; 2],
    pub physical: [u32; 2],
    pub scale: [f32; 2],
    pub safe: [f32; 4],
    pub min_em: f32,
    pub ring: f32,
}
impl Metrics {
    pub fn read(r: &Renderer, tv: bool) -> Self {
        Self::new(
            [r.width(), r.height()],
            [r.physical_width(), r.physical_height()],
            std::array::from_fn(|i| crate::display::safe_area_inset(i) as f32),
            crate::device_class::device_class(),
            tv,
        )
    }
    pub fn new(
        logical: [u32; 2],
        physical: [u32; 2],
        mut safe: [f32; 4],
        class: DeviceClass,
        tv: bool,
    ) -> Self {
        let scale = std::array::from_fn(|i| physical[i].max(1) as f32 / logical[i].max(1) as f32);
        let [w, h] = logical.map(|v| v as f32);
        let (min_em, ring) = if tv {
            if safe == [0.; 4] {
                safe = [h * 0.05, w * 0.05, h * 0.05, w * 0.05];
            }
            ((h / 36.).max(24.), (h / 240.).max(4.))
        } else if class.is_mobile() {
            (16., 3.)
        } else {
            (12., 2.)
        };
        Self {
            logical,
            physical,
            safe,
            scale,
            min_em,
            ring,
            revision: 0,
        }
    }
    pub(super) fn root(self) -> Rect {
        let [t, r, b, l] = self.safe;
        Rect::new(
            l,
            t,
            self.logical[0] as f32 - l - r,
            self.logical[1] as f32 - t - b,
        )
    }
}

impl Node {
    fn main(&self, a: usize) -> bool {
        if a == 0 {
            self.role == ROW
        } else {
            matches!(self.role, COLUMN | SCROLL | LIST)
        }
    }
    fn clamp_size(&self, a: usize, v: f32) -> f32 {
        v.min(self.style.max[a]).max(self.style.min[a])
    }
    fn available(&self, a: usize) -> f32 {
        (self.rect.size[a] - 2. * self.pad()).max(0.)
    }
    // An indefinite percentage contributes its intrinsic size during measurement.
    fn measure(&self, a: usize, base: f32) -> f32 {
        self.clamp_size(
            a,
            if self.style.size[a] > 0. {
                self.style.size[a]
            } else {
                base + 2. * self.pad()
            },
        )
    }
}

fn align(mode: u8, free: f32) -> f32 {
    match mode {
        1 => free.max(0.) * 0.5,
        2 => free.max(0.),
        _ => 0.,
    }
}

impl Frame {
    // Width first so wrapped line counts determine intrinsic heights. Preorder
    // and sibling links avoid recursive layout and temporary child vectors.
    pub fn layout(&mut self, text: &mut TextRenderer, reveal: [u32; 5]) {
        self.nodes[0].rect = self.metrics.root();
        for a in 0..2 {
            for i in (1..=self.count).rev() {
                let n = &self.nodes[i];
                if !n.visible() {
                    continue;
                }
                let mut base = 0.;
                if n.role <= SCROLL || matches!(n.role, SCOPE | LIST) {
                    let mut j = n.first;
                    let mut any = false;
                    while j != 0 {
                        let child = &self.nodes[j];
                        if child.visible() {
                            let extent = child.intrinsic[a] + 2. * child.style.margin;
                            if n.main(a) {
                                if any {
                                    base += n.style.gap;
                                }
                                base += extent;
                            } else {
                                base = f32::max(base, extent);
                            }
                            any = true;
                        }
                        j = child.next;
                    }
                } else if n.role == IMAGE {
                    base = 48.;
                } else if a == 0 {
                    if n.style.size[0] == 0. {
                        base = text.ui_width(n.style.font, &n.label, n.style.em);
                        base += match n.role {
                            BUTTON | OPTION | BINDING | DROPDOWN => 32.,
                            TOGGLE => 88.,
                            SLIDER | PROGRESS => 160.,
                            _ => 0.,
                        };
                    }
                } else if n.role == TEXT {
                    let n = &mut self.nodes[i];
                    let width = n.available(0);
                    let key = (n.style.font, n.style.em, width);
                    if n.lines.key != Some(key) {
                        n.lines.key = Some(key);
                        // Changing counters reuse their range slot. Only build
                        // Unicode break opportunities when wrapping is needed.
                        if !n.label.contains(['\n', '\r'])
                            && text.ui_width(key.0, &n.label, key.1) <= width
                        {
                            n.lines.ranges.clear();
                            if !n.label.is_empty() {
                                n.lines.ranges.push(0..n.label.len());
                            }
                        } else {
                            n.lines.ranges = crate::text_wrap::wrap(&n.label, width, 0., |s| {
                                text.ui_width(key.0, s, key.1)
                            });
                        }
                    }
                    base = n.lines.ranges.len() as f32 * n.line_height();
                } else {
                    base = n.line_height() + 20.;
                }
                self.nodes[i].intrinsic[a] = self.nodes[i].measure(a, base);
            }
            for i in 0..=self.count {
                if self.nodes[i].first != 0 {
                    self.arrange(i, a);
                }
            }
        }
        self.position();
        // Bring a newly focused descendant into view, innermost first.
        for id in reveal {
            if id == 0 {
                continue;
            }
            let mut i = self.index(id);
            let mut target = self.nodes[i].rect;
            let mut changed = false;
            while i != 0 {
                i = self.nodes[i].parent;
                let n = &mut self.nodes[i];
                if n.scrollable() {
                    let view = n.rect.inset(n.pad());
                    let d = (target.end(1) - view.end(1))
                        .max(0.)
                        .min(target.pos[1] - view.pos[1]);
                    let next = (n.scroll + d).clamp(0., n.limit);
                    target.pos[1] -= next - n.scroll;
                    n.scroll = next;
                    changed = true;
                }
            }
            if changed {
                self.position();
            }
        }
        for i in 0..=self.count {
            let p = &self.nodes[self.nodes[i].parent];
            let clip = if i == 0 {
                p.rect.snap(self.metrics.scale)
            } else if p.scrollable() || p.style.clip {
                p.clip
                    .intersect(p.rect.inset(p.pad()).snap(self.metrics.scale))
            } else {
                p.clip
            };
            let n = &mut self.nodes[i];
            n.rect = n.rect.snap(self.metrics.scale);
            n.clip = clip;
        }
    }

    fn arrange(&mut self, i: usize, a: usize) {
        let p = &self.nodes[i];
        let main = p.main(a);
        let available = p.available(a);
        let s = p.style;
        let scroll = p.scrollable() && a == 1;
        let first = p.first;
        let mut j = first;
        let mut used = 0.;
        let mut count = 0;
        while j != 0 {
            let n = &mut self.nodes[j];
            if n.visible() {
                let spec = n.style.size[a];
                let basis = if spec < 0. {
                    available * (-spec / 100.)
                } else if spec == 0. && !main && s.align == 3 {
                    available - 2. * n.style.margin
                } else {
                    n.intrinsic[a]
                };
                n.rect.size[a] = n.clamp_size(a, basis);
                used += n.rect.size[a] + 2. * n.style.margin;
                if count > 0 {
                    used += s.gap;
                }
                count += 1;
            }
            j = n.next;
        }
        if !main {
            return;
        }
        if self.nodes[i].role == LIST && a == 1 {
            let n = &mut self.nodes[i];
            n.limit = (n.value as f32 * n.step as f32 - available).max(0.);
            n.scroll = n.scroll.clamp(0., n.limit);
            n.intrinsic[1] = 0.;
            return;
        }
        let mut free = available - used;
        // Redistribute leftover space when a flexible sibling hits a bound.
        let grow = free > 0.;
        let weight = |n: &Node| {
            if !n.visible() {
                return 0.;
            }
            if grow && n.rect.size[a] < n.style.max[a] {
                n.style.grow
            } else if !grow && n.style.size[a] == 0. && n.rect.size[a] > n.style.min[a] {
                n.intrinsic[a].max(1.)
            } else {
                0.
            }
        };
        if !scroll || grow {
            for _ in 0..count {
                if free.abs() < 0.001 {
                    break;
                }
                let mut sum = 0.;
                j = first;
                while j != 0 {
                    sum += weight(&self.nodes[j]);
                    j = self.nodes[j].next;
                }
                if sum == 0. {
                    break;
                }
                let unit = free / sum;
                let mut limited = false;
                j = first;
                while j != 0 {
                    let n = &mut self.nodes[j];
                    let raw = n.rect.size[a] + weight(n) * unit;
                    let size = n.clamp_size(a, raw);
                    limited |= size != raw;
                    free -= size - n.rect.size[a];
                    n.rect.size[a] = size;
                    j = n.next;
                }
                if !limited {
                    break;
                }
            }
        }
        if scroll {
            let p = &mut self.nodes[i];
            p.limit = (-free).max(0.);
            p.scroll = p.scroll.clamp(0., p.limit);
        }
        // Keep the remaining space for main-axis alignment.
        self.nodes[i].intrinsic[a] = free;
    }

    fn position(&mut self) {
        for i in 0..=self.count {
            let p = &self.nodes[i];
            if p.first == 0 {
                continue;
            }
            let s = p.style;
            let mut j = p.first;
            let axes = [p.main(0), p.main(1)];
            let origin = [
                p.rect.pos[0] + s.padding,
                p.rect.pos[1] + s.padding - p.scroll,
            ];
            let available = [p.available(0), p.available(1)];
            let mut cursor = p.intrinsic.map(|v| align(s.justify, v));
            if p.role == LIST {
                cursor[1] = (p.min * p.step) as f32;
            }
            while j != 0 {
                let n = &mut self.nodes[j];
                if n.visible() {
                    for a in 0..2 {
                        let extent = n.rect.size[a] + 2. * n.style.margin;
                        let offset = if axes[a] {
                            let at = cursor[a];
                            cursor[a] += extent + s.gap;
                            at
                        } else {
                            align(s.align, available[a] - extent)
                        };
                        n.rect.pos[a] = origin[a] + offset + n.style.margin + n.style.offset[a];
                    }
                }
                j = n.next;
            }
        }
    }
}
