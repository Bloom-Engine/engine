//! Scalar transport shared by the Perry exports and wasm-bindgen.
use super::*;
use crate::engine::EngineState;

impl Ui {
    // Style creation is cold. Store a complete immutable copy on declaration.
    pub fn style(&mut self, index: usize, field: u32, v: f64) -> f64 {
        if field == 0 {
            self.styles.push(Style::default());
            return (self.styles.len() - 1) as f64;
        }
        if !v.is_finite() || index == 0 {
            return 0.;
        }
        let Some(s) = self.styles.get_mut(index) else {
            return 0.;
        };
        let x = v.clamp(-1e6, 1e6) as f32;
        let positive = x.max(0.);
        match field {
            1 => s.size[0] = x,
            2 => s.size[1] = x,
            3 => s.min[0] = positive,
            4 => s.min[1] = positive,
            5 => s.max[0] = positive,
            6 => s.max[1] = positive,
            7 => s.offset[0] = x,
            8 => s.offset[1] = x,
            9 => s.padding = positive,
            10 => s.margin = positive,
            11 => s.gap = positive,
            12 => s.grow = positive,
            13 => s.align = v as u8,
            14 => s.justify = v as u8,
            15 => s.font = v as usize,
            16 => s.em = positive.min(1024.),
            17 => s.foreground = v as u32,
            18 => s.background = Some(v as u32),
            19 => s.accent = v as u32,
            20 => s.hover = v as u32,
            21 => s.pressed = v as u32,
            22 => s.clip = v != 0.,
            23 => s.scrim = v as u32,
            _ => return 0.,
        }
        index as f64
    }

    pub fn neighbours(&mut self, ids: [u32; 4]) {
        if self.building && self.skipped == 0 && self.work.count != 0 {
            self.work.nodes[self.work.count].neighbours = ids;
        }
    }

    /// `uiAccessibility`: metadata for a node declared this frame.
    pub fn accessibility(&mut self, id: u32, label: &str, value: &str, hint: &str, flags: u8) {
        let i = if self.building && self.skipped == 0 {
            self.work.ids.get(&id).copied()
        } else {
            None
        };
        let Some(i) = i else {
            self.errors += 1;
            return;
        };
        let m = &mut self.work.nodes[i].ax;
        for (to, from) in [
            (&mut m.label, label),
            (&mut m.value, value),
            (&mut m.hint, hint),
        ] {
            to.clear();
            to.push_str(from);
        }
        m.flags = flags & 7;
    }

    pub fn label(&self, index: usize) -> &str {
        self.front.active().get(index).map_or("", |n| &n.label)
    }

    pub fn query(&self, field: u32, index: usize, button: usize) -> f64 {
        let f = &self.front;
        let m = if self.building {
            self.work.metrics
        } else {
            f.metrics
        };
        let input = &self.input;
        match field {
            0 => f.count as f64,
            1 => self.revision as f64,
            2 => self.errors as f64,
            3 => input.wants_pointer.into(),
            4 => input.wants_keyboard.into(),
            5 => input.consumed(index, button).into(),
            6 => input.key(index).into(),
            7 => input.back.into(),
            8 => input.seat.map_or(-1., |p| p as f64),
            9 => input.focus as f64,
            10 => m.revision as f64,
            11..=12 => m.logical[field as usize - 11] as f64,
            13..=14 => m.physical[field as usize - 13] as f64,
            15..=18 => m.safe[field as usize - 15] as f64,
            19 => m.min_em as f64,
            20 => m.ring as f64,
            21 => input.pointers.get(index).is_some_and(|p| p.owned).into(),
            22 => input.wheel,
            23 => input.result(index as u32).map_or(0., |r| r.clicks as f64),
            24 => input.back_scope as f64,
            25 => input.split.get(index).map_or(0., |s| s.focus as f64),
            26 => input.revision as f64,
            27 if self.building
                && self.skipped == 0
                && self.work.nodes[self.parent].role == LIST =>
            {
                self.work.nodes[self.parent].max
            }
            28 => input.overflow as f64,
            29 => input.binding as f64,
            45 => input.dropdown as f64,
            50 => input.ax.focus.map_or(0., |(id, _)| id as f64),
            _ => {
                let Some(n) = f.active().get(index) else {
                    return 0.;
                };
                match field {
                    30 => n.id as f64,
                    31 => f.nodes[n.parent].id as f64,
                    32 => n.role as f64,
                    33 => n.value,
                    34 => n.min,
                    35 => n.max,
                    36 => n.step,
                    37 => n.state as f64,
                    38 => n.actions() as f64,
                    39 => n.rect.pos[0] as f64,
                    40 => n.rect.pos[1] as f64,
                    41 => n.rect.size[0] as f64,
                    42 => n.rect.size[1] as f64,
                    43 => n.scroll as f64,
                    44 => n.limit as f64,
                    48 => n.generation as f64,
                    49 => (input.ax.focus == Some((n.id, n.generation))).into(),
                    _ => 0.,
                }
            }
        }
    }
}

impl EngineState {
    pub fn ui_create(&mut self, capacity: f64, tv: f64) -> f64 {
        let h = self.uis.alloc(Ui::new(
            capacity.clamp(1., 65536.) as usize,
            tv != 0. || cfg!(target_os = "tvos"),
        ));
        if let Some(ui) = self.uis.get_mut(h) {
            ui.input.ax.context = h as u64;
        }
        h
    }
    pub fn ui_destroy(&mut self, h: f64) {
        self.uis.free(h);
    }
    pub fn ui_begin(&mut self, h: f64, dt: f64) {
        if let Some(ui) = self.uis.get_mut(h) {
            ui.input.ax.reader = crate::accessibility::screen_reader_running();
            ui.begin(
                Metrics::read(&self.renderer, ui.tv),
                if dt < 0. { self.delta_time } else { dt },
                &mut self.input,
            );
        }
    }
    pub fn ui_end(&mut self, h: f64) {
        if let Some(ui) = self.uis.get_mut(h) {
            ui.end(&mut self.text);
        }
    }
    pub fn ui_draw(&mut self, h: f64) {
        if let Some(ui) = self.uis.get(h) {
            self.ax.presented(h);
            ui.front.draw(
                &mut self.renderer,
                &mut self.text,
                &self.textures,
                ui.input.debug,
                ui.input.ax.ring_shown(),
            );
        }
    }
    pub fn ui_pop(&mut self, h: f64) {
        if let Some(ui) = self.uis.get_mut(h) {
            ui.pop();
        }
    }
    pub fn ui_focus(&mut self, h: f64, id: f64) {
        if let Some(ui) = self.uis.get_mut(h) {
            ui.input.set_focus(id as u32);
        }
    }
    pub fn ui_style(&mut self, h: f64, index: f64, field: f64, v: f64) -> f64 {
        self.uis
            .get_mut(h)
            .map_or(0., |u| u.style(index as usize, field as u32, v))
    }
    pub fn ui_neighbours(&mut self, h: f64, up: f64, down: f64, left: f64, right: f64) {
        if let Some(ui) = self.uis.get_mut(h) {
            ui.neighbours([up, down, left, right].map(|v| v as u32));
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn ui_widget(
        &mut self,
        h: f64,
        id: f64,
        role: f64,
        label: &str,
        style: f64,
        flags: f64,
        value: f64,
        min: f64,
        max: f64,
        step: f64,
    ) -> f64 {
        self.uis.get_mut(h).map_or(value, |u| {
            u.declare(
                id as u32,
                role as u8,
                label,
                style as usize,
                flags as u8,
                value,
                min,
                max,
                step,
            )
        })
    }
    pub fn ui_command(&mut self, h: f64, op: f64, id: f64, arg: f64) {
        let Some(ui) = self.uis.get_mut(h) else {
            return;
        };
        let input = &mut ui.input;
        match op as u32 {
            1 => input.debug = id as u8,
            2 => input.reduced = id != 0.,
            3 if (0.0..4.0).contains(&arg) => {
                let scope = id as u32;
                for (i, s) in input.split.iter_mut().enumerate() {
                    if i == arg as usize && s.scope != scope {
                        *s = Default::default();
                        s.scope = scope;
                    } else if i != arg as usize && s.scope == scope {
                        *s = Default::default();
                    }
                }
            }
            4 => {
                let list = id as u32;
                let seat = input
                    .split
                    .iter_mut()
                    .find(|s| s.scope != 0 && ui.front.allowed(ui.front.index(list), s.scope));
                seat.unwrap_or(&mut input.main).row = Some((list, arg as usize));
            }
            5 => input.ax.request = id as u32,
            _ => ui.errors += 1,
        }
    }
    pub fn ui_query(&self, h: f64, field: f64, index: f64, button: f64) -> f64 {
        self.uis.get(h).map_or(0., |u| {
            let i = index as usize;
            let b = button as usize;
            match field as u32 {
                46 => (!u.input.key(i) && u.front.modal == 0 && self.input.is_key_down(i)).into(),
                47 => (!u.input.consumed(i, b)
                    && u.front.modal == 0
                    && self.input.gamepad_button_pressed_at(i, b))
                .into(),
                _ => u.query(field as u32, i, b),
            }
        })
    }
    pub fn ui_accessibility(
        &mut self,
        h: f64,
        id: f64,
        label: &str,
        value: &str,
        hint: &str,
        flags: f64,
    ) {
        if let Some(ui) = self.uis.get_mut(h) {
            ui.accessibility(id as u32, label, value, hint, flags as u8);
        }
    }
    /// Spoken by the screen reader in order, when a bridge is attached.
    pub fn ui_announce(&mut self, h: f64, message: &str) {
        if self.uis.get(h).is_some() {
            crate::accessibility::MAILBOX.announce(message);
        }
    }
    /// What `end_frame` does for screen readers, alone (benchmarks). True
    /// when it published.
    #[doc(hidden)]
    pub fn ui_publish_accessibility(&mut self) -> bool {
        self.ax.end_frame(&self.uis, &crate::accessibility::MAILBOX)
    }
    pub fn ui_label(&self, h: f64, index: f64) -> &str {
        self.uis.get(h).map_or("", |u| u.label(index as usize))
    }
}
