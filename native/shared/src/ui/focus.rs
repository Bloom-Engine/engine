use super::*;

pub(super) const MODAL: u8 = 4;
pub(super) const RESTORE: u8 = 8;

impl Frame {
    pub fn inside(&self, mut i: usize, root: usize) -> bool {
        if root == 0 {
            return true;
        }
        while i > root {
            i = self.nodes[i].parent;
        }
        i == root
    }

    pub fn allowed(&self, i: usize, scope: u32) -> bool {
        self.inside(i, self.modal)
            && (scope == 0 || (self.ids.contains_key(&scope) && self.inside(i, self.index(scope))))
    }

    pub fn accepts(&self, id: u32, scope: u32) -> bool {
        let i = self.index(id);
        self.nodes[i].focusable() && self.allowed(i, scope)
    }

    pub fn default_focus(&self, scope: u32) -> u32 {
        let root = self.modal.max(self.index(scope));
        let preferred = self.nodes[root].value as u32;
        if self.accepts(preferred, scope) {
            return preferred;
        }
        for i in root.max(1)..=self.count {
            let n = &self.nodes[i];
            if !self.allowed(i, scope) {
                continue;
            }
            if n.role == SCOPE && n.enabled() && self.accepts(n.value as u32, n.id) {
                return n.value as u32;
            }
            if n.focusable() {
                return n.id;
            }
        }
        0
    }

    pub fn neighbour(&self, from: u32, d: usize) -> u32 {
        self.scoped_neighbour(from, d, 0)
    }
    pub fn scoped_neighbour(&self, from: u32, d: usize, scope: u32) -> u32 {
        let n = &self.nodes[self.index(from)];
        let explicit = n.neighbours[d];
        if self.accepts(explicit, scope) {
            return explicit;
        }
        let a = if d < 2 { 1 } else { 0 };
        let b = 1 - a;
        let center = |r: Rect, k: usize| r.pos[k] + r.size[k] * 0.5;
        let mut best = None;
        for (idx, c) in self.active().iter().enumerate() {
            if !self.allowed(idx + 1, scope) || !c.focusable() || c.id == from || c.rect.empty() {
                continue;
            }
            // A scroll ancestor may reveal an offscreen control. Other
            // fully clipped nodes are not navigation targets.
            if c.rect.intersect(c.clip).empty() && self.scroll_parent(c.parent) == 0 {
                continue;
            }
            let along = center(c.rect, a) - center(n.rect, a);
            if (if d % 2 == 0 { -along } else { along }) <= 0. {
                continue;
            }
            let cross = center(c.rect, b) - center(n.rect, b);
            let separated = c.rect.pos[b] >= n.rect.end(b) || n.rect.pos[b] >= c.rect.end(b);
            let score = (separated, along * along + cross * cross, c.id);
            if best.is_none_or(|old| score < old) {
                best = Some(score);
            }
        }
        best.map_or(from, |v| v.2)
    }
    pub fn scroll_parent(&self, mut i: usize) -> u32 {
        while i != 0 {
            let n = &self.nodes[i];
            if n.scrollable() && n.enabled() {
                return n.id;
            }
            i = n.parent;
        }
        0
    }
    pub(super) fn hit(&self, p: [f32; 2]) -> (u32, u32) {
        for (idx, n) in self.active().iter().enumerate().rev() {
            if !self.inside(idx + 1, self.modal)
                || !n.enabled()
                || !n.clip.contains(p)
                || !n.rect.contains(p)
            {
                continue;
            }
            if n.control() {
                return (n.id, self.scroll_parent(n.parent));
            }
            if n.scrollable() {
                return (0, n.id);
            }
        }
        (0, 0)
    }
}

impl Interaction {
    pub fn reconcile(&mut self, old: &Frame, f: &Frame) {
        let prior = &old.nodes[old.modal];
        let top = &f.nodes[f.modal];
        let changed = prior.id != top.id;
        self.modal_active = f.modal != 0;
        if changed {
            self.main.cancel();
            if old.modal != 0
                && (f.index(prior.id) == 0 || !f.nodes[f.index(prior.id)].enabled())
                && prior.step as u8 & RESTORE != 0
                && f.accepts(prior.min as u32, 0)
            {
                self.set_focus(prior.min as u32);
            }
            self.hover = 0;
        }
        let split = self.split.iter().any(|s| s.scope != 0);
        for (i, s) in std::iter::once(&mut self.main)
            .chain(&mut self.split)
            .enumerate()
        {
            if i > 0 && self.modal_active {
                // A global modal temporarily suspends split navigation.
                s.cancel();
                continue;
            }
            if i > 0 && s.scope == 0 {
                continue;
            }
            if let Some((id, row)) = s.row.take() {
                let list = &f.nodes[f.index(id)];
                if list.role == LIST && (row as f64) >= list.min && (row as f64) < list.max {
                    let mut j = list.first;
                    for _ in list.min as usize..row {
                        if j == 0 {
                            break;
                        }
                        j = f.nodes[j].next;
                    }
                    if j != 0 && f.accepts(f.nodes[j].id, s.scope) {
                        s.set_focus(f.nodes[j].id);
                    }
                }
            }
            if i == 0 && split && f.modal == 0 {
                s.focus = 0;
                s.cancel();
                continue;
            }
            if !f.accepts(s.focus, s.scope) {
                // Wheel/drag can recycle the focused row. Transfer to a
                // visible row without revealing the upper overscan row or
                // cancelling continuous right-stick motion.
                let old_parent = &old.nodes[old.nodes[old.index(s.focus)].parent];
                if old_parent.role == LIST {
                    let list = &f.nodes[f.index(old_parent.id)];
                    if list.role == LIST && list.first != 0 {
                        let mut j = list.first;
                        if list.min > 0. && f.nodes[j].next != 0 {
                            j = f.nodes[j].next;
                        }
                        if f.accepts(f.nodes[j].id, s.scope) {
                            s.focus = f.nodes[j].id;
                            s.reveal = false;
                            continue;
                        }
                    }
                }
                s.cancel();
                s.set_focus(f.default_focus(s.scope));
            }
        }
        self.wants_keyboard = self.focus != 0 || f.modal != 0;
        self.wants_pointer |= f.modal != 0;
        if !f.accepts(self.binding, 0) {
            self.binding = 0;
        }
        if !f.eligible(self.dropdown) {
            self.dropdown = 0;
        }
        for p in &mut self.pointers {
            if p.capture != 0 && !f.accepts(p.capture, 0) {
                p.capture = 0;
            }
            if p.scroll != 0 {
                let i = f.index(p.scroll);
                if !f.nodes[i].scrollable() || !f.inside(i, f.modal) {
                    p.scroll = 0;
                }
            }
        }
    }
}
