use super::*;
use crate::{
    renderer::{srgb_u8_to_linear, Renderer},
    textures::TextureManager,
};

fn color(rgba: u32, opacity: f32) -> [f32; 4] {
    let [r, g, b, a] = rgba.to_be_bytes();
    [
        srgb_u8_to_linear(r.into()),
        srgb_u8_to_linear(g.into()),
        srgb_u8_to_linear(b.into()),
        a as f32 / 255. * opacity,
    ]
}

impl Node {
    pub(super) fn track(&self) -> Rect {
        let r = self.rect.inset(self.pad());
        let x = if self.label.is_empty() {
            12.
        } else {
            r.size[0] * 0.5
        };
        Rect::new(
            r.pos[0] + x,
            r.pos[1] + r.size[1] * 0.5 - 3.,
            r.size[0] - x - 16.,
            6.,
        )
    }
}

struct Painter<'a> {
    r: &'a mut Renderer,
    text: &'a mut TextRenderer,
    atlas: u32,
    uv: f32,
    metrics: Metrics,
}
impl Painter<'_> {
    fn fill(&mut self, rect: Rect, rgba: u32, opacity: f32) {
        if rgba & 255 == 0 || rect.empty() {
            return;
        }
        let rect = rect.snap(self.metrics.scale);
        let [x, y] = rect.pos;
        let [w, h] = rect.size;
        let t = self.uv;
        self.r
            .draw_textured_quad(x, y, w, h, t, t, t, t, color(rgba, opacity), self.atlas);
    }
    fn border(&mut self, rect: Rect, d: f32, c: u32) {
        let [x, y] = rect.pos;
        let [w, h] = rect.size;
        for r in [
            Rect::new(x, y, w, d),
            Rect::new(x, y + h - d, w, d),
            Rect::new(x, y + d, d, h - 2. * d),
            Rect::new(x + w - d, y + d, d, h - 2. * d),
        ] {
            self.fill(r, c, 1.);
        }
    }
    fn paint(&mut self, n: &Node, textures: &TextureManager) {
        if !n.visible() || n.rect.intersect(n.clip).empty() {
            return;
        }
        let [sx, sy] = self.metrics.scale;
        let c = n.clip;
        if !self.r.clip_2d([
            (c.pos[0] * sx).round() as u32,
            (c.pos[1] * sy).round() as u32,
            (c.end(0) * sx).round() as u32,
            (c.end(1) * sy).round() as u32,
        ]) {
            return;
        }
        let s = n.style;
        let opacity = if n.enabled() { 1. } else { 0.52 };
        let bg = if n.state & PRESSED != 0 {
            s.pressed
        } else if n.state & HOVERED != 0 {
            s.hover
        } else {
            s.background
                .unwrap_or(if n.control() { 0x20324bff } else { 0 })
        };
        self.fill(n.rect, bg, opacity);
        let r = n.rect.inset(n.pad());
        let [x, y] = r.pos;
        let [w, h] = r.size;
        let mid = y + h * 0.5;
        let fg = color(s.foreground, opacity);
        match n.role {
            IMAGE => {
                if let Some(texture) = textures.get(n.value) {
                    self.r.draw_textured_quad(
                        x,
                        y,
                        w,
                        h,
                        0.,
                        0.,
                        1.,
                        1.,
                        [1., 1., 1., opacity],
                        texture.bind_group_idx,
                    );
                }
            }
            TOGGLE => {
                let on = n.state & CHECKED != 0;
                let side = (s.em * 1.1).min(h - 6.).max(0.);
                let left = r.end(0) - side * 2. - 16.;
                self.fill(
                    Rect::new(left, mid - side / 2., side * 2., side),
                    if on { s.accent } else { 0x60718aff },
                    opacity,
                );
                self.fill(
                    Rect::new(
                        if on { left + side } else { left },
                        mid - side / 2.,
                        side,
                        side,
                    )
                    .inset(3.),
                    if on { 0x102436ff } else { 0xffffffff },
                    opacity,
                );
            }
            SLIDER | PROGRESS => {
                let mut bar = n.track();
                self.fill(bar, 0x40536dff, opacity);
                let t = if n.max > n.min {
                    ((n.value - n.min) / (n.max - n.min)) as f32
                } else {
                    0.
                };
                bar.size[0] *= t;
                self.fill(bar, s.accent, opacity);
                if n.role == SLIDER {
                    self.fill(
                        Rect::new(bar.end(0) - 5., mid - 11., 10., 22.),
                        s.foreground,
                        opacity,
                    );
                }
            }
            _ => {}
        }
        if n.role == TEXT {
            for (i, line) in n.lines.ranges.iter().enumerate() {
                let at = [x, y + i as f32 * n.line_height()];
                self.text.ui_line(
                    self.r,
                    s.font,
                    &n.label[line.clone()],
                    at,
                    s.em,
                    self.metrics.scale,
                    fg,
                );
            }
        } else if n.role >= BUTTON && !n.label.is_empty() {
            self.text.ui_line(
                self.r,
                s.font,
                &n.label,
                [x + 16., mid - s.em * 0.62],
                s.em,
                self.metrics.scale,
                fg,
            );
        }
        if n.state & FOCUSED != 0 {
            let d = self.metrics.ring;
            self.border(n.rect, d, 0x080f1aff);
            self.border(n.rect.inset(d), d, 0xffffeeff);
        }
    }
}
impl Frame {
    pub fn draw(&self, r: &mut Renderer, text: &mut TextRenderer, textures: &TextureManager) {
        if self.count == 0 {
            return;
        }
        r.identity_2d(|r| {
            let (atlas, uv) = text.ui_white(r);
            let mut painter = Painter {
                r,
                text,
                atlas,
                uv,
                metrics: self.metrics,
            };
            for n in self.active() {
                painter.paint(n, textures);
            }
        });
    }
}
