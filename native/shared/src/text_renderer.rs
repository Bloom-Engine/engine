use crate::renderer::Renderer;
use crate::text_shaping::{font_of_one_glyph, has_ink, needs_shaping, ShapeCache, Shaped};
use fontdue::{Font, FontSettings};
use std::borrow::Cow;
use std::collections::HashMap;

pub(crate) static DEFAULT_FONT_DATA: &[u8] = include_bytes!("../assets/NotoSans-Regular.ttf");

struct GlyphInfo {
    atlas_x: u32,
    atlas_y: u32,
    width: u32,
    height: u32,
    advance: f32,
    x_offset: f32,
    y_offset: f32,
}

/// Generate a signed distance field from a bitmap glyph.
/// `bitmap` is the alpha channel, `w`/`h` are dimensions.
/// `spread` is the distance range in pixels.
/// Returns an RGBA SDF texture (white + SDF in alpha).
fn generate_sdf(bitmap: &[u8], w: u32, h: u32, spread: f32) -> Vec<u8> {
    let ww = w as i32;
    let hh = h as i32;
    let spread_i = spread as i32;
    let mut sdf = vec![0u8; (w * h * 4) as usize];

    for y in 0..hh {
        for x in 0..ww {
            let inside = bitmap[(y * ww + x) as usize] > 127;
            let mut min_dist = spread;

            // Search in a window around the pixel for the nearest edge
            let x0 = (x - spread_i).max(0);
            let x1 = (x + spread_i).min(ww - 1);
            let y0 = (y - spread_i).max(0);
            let y1 = (y + spread_i).min(hh - 1);

            for sy in y0..=y1 {
                for sx in x0..=x1 {
                    let other_inside = bitmap[(sy * ww + sx) as usize] > 127;
                    if other_inside != inside {
                        let dx = (sx - x) as f32;
                        let dy = (sy - y) as f32;
                        let dist = (dx * dx + dy * dy).sqrt();
                        if dist < min_dist {
                            min_dist = dist;
                        }
                    }
                }
            }

            let normalized = if inside {
                0.5 + 0.5 * (min_dist / spread)
            } else {
                0.5 - 0.5 * (min_dist / spread)
            };
            let alpha = (normalized.clamp(0.0, 1.0) * 255.0) as u8;
            let idx = ((y * ww + x) * 4) as usize;
            sdf[idx] = 255;
            sdf[idx + 1] = 255;
            sdf[idx + 2] = 255;
            sdf[idx + 3] = alpha;
        }
    }
    sdf
}

/// The SDF atlas keeps its size; the bitmap atlas grows (see `end_frame`).
const SDF_ATLAS_SIZE: u32 = 1024;
/// The bitmap atlas starts at 1024 and doubles up to this when a frame fills it.
const MAX_ATLAS_SIZE: u32 = 2048;

pub struct TextRenderer {
    fonts: Vec<Font>,
    /// Each font's file, for shaping (text_shaping.rs); the same indices as `fonts`.
    font_data: Vec<Cow<'static, [u8]>>,
    glyph_cache: HashMap<(usize, char, u32), GlyphInfo>,
    /// Glyphs of shaped runs, by glyph id (a shaped glyph needn't be any one character's).
    shaped_glyph_cache: HashMap<(usize, u16, u32), GlyphInfo>,
    shapes: ShapeCache,
    atlas_data: Vec<u8>,
    atlas_width: u32,
    atlas_height: u32,
    atlas_cursor_x: u32,
    atlas_cursor_y: u32,
    atlas_row_height: u32,
    atlas_bind_group_idx: Option<u32>,
    atlas_dirty: bool,
    /// One-shot guard for the atlas-full warning.
    atlas_overflow_warned: bool,
    /// A glyph didn't fit this frame: the atlas grows (or starts over) in `end_frame`.
    atlas_full: bool,
    /// Rows written since the last upload (`upload` sends only these), and whether the
    /// texture must be sent whole (new size, cleared).
    dirty_rows: Option<(u32, u32)>,
    atlas_resized: bool,
    /// Advances for measuring, without rasterizing (logical-size glyphs filled the atlas).
    advances: HashMap<(usize, char, u32), f32>,
    // SDF atlas (separate from bitmap atlas)
    sdf_glyph_cache: HashMap<(usize, char), GlyphInfo>,
    /// The same for shaped lines, by glyph id.
    sdf_shaped_glyph_cache: HashMap<(usize, u16), GlyphInfo>,
    sdf_atlas_data: Vec<u8>,
    sdf_atlas_cursor_x: u32,
    sdf_atlas_cursor_y: u32,
    sdf_atlas_row_height: u32,
    sdf_atlas_bind_group_idx: Option<u32>,
    sdf_atlas_dirty: bool,
}

impl TextRenderer {
    /// Cheap placeholder that allocates nothing. Used as a temporary swap target
    /// when we need to split borrows on EngineState (text + renderer).
    pub fn empty() -> Self {
        Self {
            fonts: Vec::new(),
            font_data: Vec::new(),
            glyph_cache: HashMap::new(),
            shaped_glyph_cache: HashMap::new(),
            shapes: ShapeCache::default(),
            atlas_data: Vec::new(),
            atlas_width: 0,
            atlas_height: 0,
            atlas_cursor_x: 0,
            atlas_cursor_y: 0,
            atlas_row_height: 0,
            atlas_bind_group_idx: None,
            atlas_dirty: false,
            atlas_overflow_warned: false,
            atlas_full: false,
            dirty_rows: None,
            atlas_resized: false,
            advances: HashMap::new(),
            sdf_glyph_cache: HashMap::new(),
            sdf_shaped_glyph_cache: HashMap::new(),
            sdf_atlas_data: Vec::new(),
            sdf_atlas_cursor_x: 0,
            sdf_atlas_cursor_y: 0,
            sdf_atlas_row_height: 0,
            sdf_atlas_bind_group_idx: None,
            sdf_atlas_dirty: false,
        }
    }

    pub fn new() -> Self {
        let default_font = Font::from_bytes(DEFAULT_FONT_DATA, FontSettings::default())
            .expect("Failed to load default font");

        let atlas_width = 1024;
        let atlas_height = 1024;

        let mut renderer = Self {
            fonts: vec![default_font],
            font_data: vec![Cow::Borrowed(DEFAULT_FONT_DATA)],
            glyph_cache: HashMap::new(),
            shaped_glyph_cache: HashMap::new(),
            shapes: ShapeCache::default(),
            atlas_data: vec![0u8; (atlas_width * atlas_height * 4) as usize],
            atlas_width,
            atlas_height,
            atlas_cursor_x: 0,
            atlas_cursor_y: 0,
            atlas_row_height: 0,
            atlas_bind_group_idx: None,
            atlas_dirty: true,
            atlas_overflow_warned: false,
            atlas_full: false,
            dirty_rows: None,
            atlas_resized: false,
            advances: HashMap::new(),
            sdf_glyph_cache: HashMap::new(),
            sdf_shaped_glyph_cache: HashMap::new(),
            sdf_atlas_data: vec![0u8; (atlas_width * atlas_height * 4) as usize],
            sdf_atlas_cursor_x: 0,
            sdf_atlas_cursor_y: 0,
            sdf_atlas_row_height: 0,
            sdf_atlas_bind_group_idx: None,
            sdf_atlas_dirty: true,
        };
        renderer.reserve_white();
        renderer
    }

    // A solid 4x4 tile surrounded by one unused texel. Keep the original
    // packing origin so non-UI text has identical UVs.
    fn reserve_white(&mut self) {
        for row in self.atlas_height - 5..self.atlas_height - 1 {
            let at = ((row * self.atlas_width + self.atlas_width - 5) * 4) as usize;
            self.atlas_data[at..at + 16].fill(255);
        }
    }

    pub(crate) fn ui_white(&mut self, r: &mut Renderer) -> (u32, f32) {
        self.ensure_atlas_uploaded(r);
        (
            self.atlas_bind_group_idx.unwrap(),
            1. - 3. / self.atlas_width as f32,
        )
    }

    pub(crate) fn ui_width(&mut self, font: usize, line: &str, em: f32) -> f32 {
        if line.is_empty() {
            return 0.;
        }
        let idx = if font < self.fonts.len() { font } else { 0 };
        self.shapes
            .get(idx, &self.font_data[idx], line)
            .width(em, 0.)
    }

    pub(crate) fn ui_line(
        &mut self,
        r: &mut Renderer,
        font: usize,
        line: &str,
        at: [f32; 2],
        em: f32,
        dpi: [f32; 2],
        color: [f32; 4],
    ) {
        let idx = if font < self.fonts.len() { font } else { 0 };
        let size = (em * dpi[1]).round().clamp(1., 1024.) as u32;
        let shaped = self.shapes.get(idx, &self.font_data[idx], line);
        for g in &shaped.glyphs {
            self.rasterize_glyph_id(idx, g.id, size);
        }
        let atlas = (self.atlas_width as f32, self.atlas_height as f32);
        draw_shaped_glyphs(
            r,
            &shaped,
            (at[0], at[1]),
            em,
            0.,
            1. / dpi[1],
            atlas,
            self.atlas_bind_group_idx.unwrap(),
            color,
            Some(dpi),
            |id| self.shaped_glyph_cache.get(&(idx, id, size)),
        );
    }

    pub fn load_font(&mut self, data: &[u8]) -> usize {
        let data = default_outlines_only(unicode_cmaps_only(data).into_owned());
        let font =
            Font::from_bytes(&data[..], FontSettings::default()).expect("Failed to load font");
        self.fonts.push(font);
        self.font_data.push(Cow::Owned(data));
        self.fonts.len() - 1
    }

    /// Rasterize a glyph into the atlas (cached). When it doesn't fit, nothing is stored this
    /// frame (the glyph isn't drawn once) and the atlas grows at the end of the frame: growing or
    /// clearing mid-frame would move glyphs the frame's earlier quads already point at.
    fn rasterize_glyph(&mut self, font_idx: usize, ch: char, size: u32) {
        let key = (font_idx, ch, size);
        if self.glyph_cache.contains_key(&key) || self.atlas_full {
            return;
        }

        let (metrics, bitmap) = self.fonts[font_idx].rasterize(ch, size as f32);
        if let Some(info) = self.place_in_atlas(&metrics, &bitmap) {
            self.glyph_cache.insert(key, info);
        }
    }

    /// Rasterize a glyph by its id (a shaped run's), like `rasterize_glyph`.
    fn rasterize_glyph_id(&mut self, font_idx: usize, id: u16, size: u32) {
        let key = (font_idx, id, size);
        if self.shaped_glyph_cache.contains_key(&key) || self.atlas_full {
            return;
        }
        let (metrics, bitmap) = self.rasterize_id(font_idx, id, size as f32);
        if let Some(info) = self.place_in_atlas(&metrics, &bitmap) {
            self.shaped_glyph_cache.insert(key, info);
        }
    }

    /// A glyph's bitmap by its id. fontdue doesn't load every glyph that shaping can ask for
    /// (`font_of_one_glyph` says which); one that comes out empty although the font has an outline
    /// for it is drawn from a font made for it alone. Rare, and once for each glyph and size.
    fn rasterize_id(&self, font_idx: usize, id: u16, size: f32) -> (fontdue::Metrics, Vec<u8>) {
        let drawn = self.fonts[font_idx].rasterize_indexed(id, size);
        let data = &self.font_data[font_idx];
        if drawn.0.width > 0 || !has_ink(data, id) {
            return drawn;
        }
        let settings = FontSettings {
            load_substitutions: false,
            ..FontSettings::default()
        };
        font_of_one_glyph(data, id)
            .and_then(|font| Font::from_bytes(font, settings).ok())
            .map_or(drawn, |font| font.rasterize_indexed(id, size))
    }

    /// Copy a rasterized glyph into the atlas: where it went, or None when the atlas is full
    /// (`atlas_full` is then set and the atlas grows at the end of the frame).
    fn place_in_atlas(&mut self, metrics: &fontdue::Metrics, bitmap: &[u8]) -> Option<GlyphInfo> {
        let gw = metrics.width as u32;
        let gh = metrics.height as u32;

        let mut cx = self.atlas_cursor_x;
        let mut cy = self.atlas_cursor_y;
        let mut row = self.atlas_row_height;
        if cx + gw > self.atlas_width {
            cx = 0;
            cy += row;
            row = 0;
        }
        if cy + gh > self.atlas_height
            || gw > self.atlas_width
            || (cy + gh > self.atlas_height - 6 && cx + gw > self.atlas_width - 6)
        {
            self.atlas_full = true;
            return None;
        }
        self.atlas_cursor_x = cx;
        self.atlas_cursor_y = cy;
        self.atlas_row_height = row;

        let ax = self.atlas_cursor_x;
        let ay = self.atlas_cursor_y;

        for row in 0..gh {
            for col in 0..gw {
                let src = (row * gw + col) as usize;
                let dst = (((ay + row) * self.atlas_width + ax + col) * 4) as usize;
                if src < bitmap.len() && dst + 3 < self.atlas_data.len() {
                    let alpha = bitmap[src];
                    self.atlas_data[dst] = 255;
                    self.atlas_data[dst + 1] = 255;
                    self.atlas_data[dst + 2] = 255;
                    self.atlas_data[dst + 3] = alpha;
                }
            }
        }

        let (r0, r1) = self.dirty_rows.unwrap_or((ay, ay + gh));
        self.dirty_rows = Some((r0.min(ay), r1.max(ay + gh)));
        self.atlas_cursor_x += gw + 1;
        if gh + 1 > self.atlas_row_height {
            self.atlas_row_height = gh + 1;
        }
        self.atlas_dirty = true;

        Some(GlyphInfo {
            atlas_x: ax,
            atlas_y: ay,
            width: gw,
            height: gh,
            advance: metrics.advance_width,
            x_offset: metrics.xmin as f32,
            y_offset: metrics.ymin as f32,
        })
    }

    /// A glyph's advance at a pixel size, from the font's metrics (cached; nothing rasterized).
    fn advance(&mut self, font_idx: usize, ch: char, size: u32) -> f32 {
        let key = (font_idx, ch, size);
        if let Some(a) = self.advances.get(&key) {
            return *a;
        }
        if self.advances.len() > 50_000 {
            self.advances.clear();
        }
        let a = self.fonts[font_idx].metrics(ch, size as f32).advance_width;
        self.advances.insert(key, a);
        a
    }

    /// Once a frame: a glyph that didn't fit doubles the atlas (up to MAX_ATLAS_SIZE), keeping
    /// what's in it; at the largest size it starts over. The next frame rasterizes what it needs.
    pub fn end_frame(&mut self) {
        self.shapes.end_frame();
        if !self.atlas_full {
            return;
        }
        self.atlas_full = false;
        self.atlas_dirty = true;
        if self.atlas_width < MAX_ATLAS_SIZE {
            let (ow, oh) = (self.atlas_width, self.atlas_height);
            let (nw, nh) = (ow * 2, oh * 2);
            let mut data = vec![0u8; (nw * nh * 4) as usize];
            for row in 0..oh {
                let src = (row * ow * 4) as usize;
                let dst = (row * nw * 4) as usize;
                data[dst..dst + (ow * 4) as usize]
                    .copy_from_slice(&self.atlas_data[src..src + (ow * 4) as usize]);
            }
            // Clear the old tile before those texels become glyph space.
            for row in oh - 6..oh {
                let end = ((row * nw + ow) * 4) as usize;
                data[end - 24..end].fill(0);
            }
            self.atlas_data = data;
            self.atlas_width = nw;
            self.atlas_height = nh;
            self.reserve_white();
            self.atlas_resized = true;
            eprintln!(
                "bloom text: glyph atlas grew to {nw}x{nh} ({} glyphs)",
                self.glyph_cache.len()
            );
            return;
        }
        if !self.atlas_overflow_warned {
            self.atlas_overflow_warned = true;
            eprintln!(
                "bloom text: glyph atlas ({}x{}) full; starting it over",
                self.atlas_width, self.atlas_height
            );
        }
        self.glyph_cache.clear();
        self.shaped_glyph_cache.clear();
        self.atlas_data.iter_mut().for_each(|b| *b = 0);
        self.reserve_white();
        self.atlas_cursor_x = 0;
        self.atlas_cursor_y = 0;
        self.atlas_row_height = 0;
        self.atlas_resized = true;
    }

    /// The atlas texture exists (the first draw registers it); its contents go up once a frame
    /// in `upload`, before the frame is drawn. Uploading on every draw call that added a glyph
    /// staged a full atlas copy each time, which ran an iPhone out of GPU memory.
    fn ensure_atlas_uploaded(&mut self, renderer: &mut Renderer) {
        if self.atlas_bind_group_idx.is_none() {
            let idx = renderer.register_texture_no_mips(
                self.atlas_width,
                self.atlas_height,
                &self.atlas_data,
            );
            self.atlas_bind_group_idx = Some(idx);
            self.atlas_dirty = false;
            self.dirty_rows = None;
            self.atlas_resized = false;
        }
    }

    /// Send this frame's new glyphs to the GPU: the changed rows, or the whole atlas after it
    /// grew or was cleared. Called once a frame before rendering.
    pub fn upload(&mut self, renderer: &mut Renderer) {
        let Some(idx) = self.atlas_bind_group_idx else {
            return;
        };
        if self.atlas_resized {
            renderer.replace_texture_no_mips(
                idx,
                self.atlas_width,
                self.atlas_height,
                &self.atlas_data,
            );
        } else if let Some((y0, y1)) = self.dirty_rows {
            let y1 = y1.min(self.atlas_height);
            if y1 > y0 {
                let row = (self.atlas_width * 4) as usize;
                renderer.write_texture_rows(
                    idx,
                    self.atlas_width,
                    y0,
                    y1 - y0,
                    &self.atlas_data[y0 as usize * row..y1 as usize * row],
                );
            }
        }
        self.atlas_resized = false;
        self.dirty_rows = None;
        self.atlas_dirty = false;
    }

    pub fn measure_text(&mut self, text: &str, size: u32) -> f64 {
        self.measure_text_ex(0, text, size, 0.0)
    }

    pub fn measure_text_ex(&mut self, font_idx: usize, text: &str, size: u32, spacing: f32) -> f64 {
        let idx = if font_idx < self.fonts.len() {
            font_idx
        } else {
            0
        };
        if needs_shaping(text) {
            let shaped = self.shapes.get(idx, &self.font_data[idx], text);
            return shaped.width(size as f32, spacing) as f64;
        }
        let mut width = 0.0f32;
        let mut first = true;
        for ch in text.chars() {
            if !first && spacing != 0.0 {
                width += spacing;
            }
            first = false;
            width += self.advance(idx, ch, size);
        }
        width as f64
    }

    /// `text`'s lines wrapped to `max_width` (text_wrap.rs), as measured in font `font_idx`.
    pub fn wrap_text(
        &mut self,
        font_idx: usize,
        text: &str,
        size: u32,
        spacing: f32,
        max_width: f32,
    ) -> Vec<std::ops::Range<usize>> {
        crate::text_wrap::wrap(text, max_width, spacing, |piece| {
            self.measure_text_ex(font_idx, piece, size, spacing) as f32
        })
    }

    /// `text` wrapped to `max_width`, a line every `line_height` down from `y`; returns how many
    /// lines.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_text_wrapped(
        &mut self,
        renderer: &mut Renderer,
        font_idx: usize,
        text: &str,
        (x, y): (f64, f64),
        size: u32,
        spacing: f32,
        (max_width, line_height): (f32, f64),
        (r, g, b, a): (f64, f64, f64, f64),
    ) -> usize {
        let lines = self.wrap_text(font_idx, text, size, spacing, max_width);
        for (n, line) in lines.iter().enumerate() {
            let line_y = y + n as f64 * line_height;
            let line = &text[line.clone()];
            self.draw_text_ex(
                renderer, font_idx, line, x, line_y, size, spacing, r, g, b, a,
            );
        }
        lines.len()
    }

    pub fn draw_text(
        &mut self,
        renderer: &mut Renderer,
        text: &str,
        x: f64,
        y: f64,
        size: u32,
        r: f64,
        g: f64,
        b: f64,
        a: f64,
    ) {
        self.draw_text_ex(renderer, 0, text, x, y, size, 0.0, r, g, b, a);
    }

    pub fn draw_text_ex(
        &mut self,
        renderer: &mut Renderer,
        font_idx: usize,
        text: &str,
        x: f64,
        y: f64,
        size: u32,
        spacing: f32,
        r: f64,
        g: f64,
        b: f64,
        a: f64,
    ) {
        let idx = if font_idx < self.fonts.len() {
            font_idx
        } else {
            0
        };

        // Round-2 audit F5: glyphs were rasterized at LOGICAL pixel size
        // and stretched ×dpi by the 2D projection — a soft, bilinear-
        // magnified HUD at 150% display scaling. Rasterize at PHYSICAL
        // size and divide the layout metrics back to logical. fontdue
        // advances are exactly linear in pixel size, so measureText
        // (which stays in logical units) remains consistent with the
        // drawn advances.
        let dpi = if renderer.logical_width > 0 {
            (renderer.surface_config.width as f32 / renderer.logical_width as f32).max(0.25)
        } else {
            1.0
        };
        let phys_size = (((size as f32) * dpi).round().max(1.0)) as u32;
        // Exact logical/physical ratio actually in use (phys_size is
        // rounded, so derive from it rather than from dpi).
        let inv_dpi = size as f32 / phys_size as f32;

        if needs_shaping(text) {
            let color = [
                crate::renderer::srgb_u8_to_linear(r),
                crate::renderer::srgb_u8_to_linear(g),
                crate::renderer::srgb_u8_to_linear(b),
                (a / 255.0) as f32,
            ];
            self.draw_shaped(
                renderer, idx, text, x as f32, y as f32, size, phys_size, spacing, color,
            );
            return;
        }

        // Ensure all glyphs are rasterized first
        for ch in text.chars() {
            self.rasterize_glyph(idx, ch, phys_size);
        }

        // Upload atlas if dirty
        self.ensure_atlas_uploaded(renderer);

        let atlas_bg = match self.atlas_bind_group_idx {
            Some(idx) => idx,
            None => return,
        };

        // sRGB-decode to linear like every other 2D vertex color — the
        // swapchain view's hardware encode expects linear shader output
        // (see renderer::srgb_u8_to_linear).
        let color = [
            crate::renderer::srgb_u8_to_linear(r),
            crate::renderer::srgb_u8_to_linear(g),
            crate::renderer::srgb_u8_to_linear(b),
            (a / 255.0) as f32,
        ];

        let aw = self.atlas_width as f32;
        let ah = self.atlas_height as f32;

        let mut cursor_x = x as f32;
        let mut first = true;
        for ch in text.chars() {
            if !first && spacing != 0.0 {
                cursor_x += spacing;
            }
            first = false;
            let key = (idx, ch, phys_size);
            if let Some(glyph) = self.glyph_cache.get(&key) {
                // Physical-res glyph metrics, scaled back to the logical
                // coordinate space the 2D pass works in. The projection's
                // ×dpi stretch then lands the bitmap 1:1 on physical
                // pixels instead of magnifying a logical-res raster.
                let gx = cursor_x + glyph.x_offset * inv_dpi;
                let gy = y as f32 - (glyph.y_offset + glyph.height as f32) * inv_dpi + size as f32;
                let gw = glyph.width as f32 * inv_dpi;
                let gh = glyph.height as f32 * inv_dpi;

                if gw > 0.0 && gh > 0.0 {
                    let u0 = glyph.atlas_x as f32 / aw;
                    let v0 = glyph.atlas_y as f32 / ah;
                    let u1 = (glyph.atlas_x + glyph.width) as f32 / aw;
                    let v1 = (glyph.atlas_y + glyph.height) as f32 / ah;

                    renderer.draw_textured_quad(gx, gy, gw, gh, u0, v0, u1, v1, color, atlas_bg);
                }

                cursor_x += glyph.advance * inv_dpi;
            } else {
                // not in the atlas this frame (it was full): keep the spacing
                cursor_x += self.advance(idx, ch, phys_size) * inv_dpi;
            }
        }
    }

    /// A shaped line (text_shaping.rs), from `x` to the right. Same atlas and conventions as
    /// `draw_text_ex`.
    #[allow(clippy::too_many_arguments)]
    fn draw_shaped(
        &mut self,
        renderer: &mut Renderer,
        idx: usize,
        text: &str,
        x: f32,
        y: f32,
        size: u32,
        phys_size: u32,
        spacing: f32,
        color: [f32; 4],
    ) {
        let shaped = self.shapes.get(idx, &self.font_data[idx], text);
        for glyph in &shaped.glyphs {
            self.rasterize_glyph_id(idx, glyph.id, phys_size);
        }
        self.ensure_atlas_uploaded(renderer);
        let Some(atlas_bg) = self.atlas_bind_group_idx else {
            return;
        };
        let atlas = (self.atlas_width as f32, self.atlas_height as f32);
        draw_shaped_glyphs(
            renderer,
            &shaped,
            (x, y),
            size as f32,
            spacing,
            size as f32 / phys_size as f32,
            atlas,
            atlas_bg,
            color,
            None,
            |id| self.shaped_glyph_cache.get(&(idx, id, phys_size)),
        );
    }

    pub fn unload_font(&mut self, font_idx: usize) {
        if font_idx > 0 && font_idx < self.fonts.len() {
            self.glyph_cache.retain(|k, _| k.0 != font_idx);
            self.shaped_glyph_cache.retain(|k, _| k.0 != font_idx);
            self.shapes.forget_font(font_idx);
            self.advances.retain(|k, _| k.0 != font_idx);
            self.sdf_glyph_cache.retain(|k, _| k.0 != font_idx);
            self.sdf_shaped_glyph_cache.retain(|k, _| k.0 != font_idx);
            self.font_data[font_idx] = Cow::Borrowed(&[]);
        }
    }

    // SDF text rendering: rasterize at a fixed large size, generate SDF, then render at any size

    const SDF_BASE_SIZE: u32 = 48;
    const SDF_SPREAD: f32 = 6.0;

    fn rasterize_sdf_glyph(&mut self, font_idx: usize, ch: char) {
        let key = (font_idx, ch);
        if self.sdf_glyph_cache.contains_key(&key) {
            return;
        }
        let (metrics, bitmap) = self.fonts[font_idx].rasterize(ch, Self::SDF_BASE_SIZE as f32);
        let info = self.place_in_sdf_atlas(&metrics, &bitmap);
        self.sdf_glyph_cache.insert(key, info);
    }

    /// The same for a glyph of a shaped line, by its id.
    fn rasterize_sdf_glyph_id(&mut self, font_idx: usize, id: u16) {
        let key = (font_idx, id);
        if self.sdf_shaped_glyph_cache.contains_key(&key) {
            return;
        }
        let (metrics, bitmap) = self.rasterize_id(font_idx, id, Self::SDF_BASE_SIZE as f32);
        let info = self.place_in_sdf_atlas(&metrics, &bitmap);
        self.sdf_shaped_glyph_cache.insert(key, info);
    }

    fn place_in_sdf_atlas(&mut self, metrics: &fontdue::Metrics, bitmap: &[u8]) -> GlyphInfo {
        let gw = metrics.width as u32;
        let gh = metrics.height as u32;

        // Generate SDF from bitmap
        let sdf_data = if gw > 0 && gh > 0 {
            generate_sdf(bitmap, gw, gh, Self::SDF_SPREAD)
        } else {
            Vec::new()
        };

        // Place in SDF atlas
        if self.sdf_atlas_cursor_x + gw > SDF_ATLAS_SIZE {
            self.sdf_atlas_cursor_x = 0;
            self.sdf_atlas_cursor_y += self.sdf_atlas_row_height;
            self.sdf_atlas_row_height = 0;
        }

        let ax = self.sdf_atlas_cursor_x;
        let ay = self.sdf_atlas_cursor_y;

        for row in 0..gh {
            for col in 0..gw {
                let src = ((row * gw + col) * 4) as usize;
                let dst = (((ay + row) * SDF_ATLAS_SIZE + ax + col) * 4) as usize;
                if src + 3 < sdf_data.len() && dst + 3 < self.sdf_atlas_data.len() {
                    self.sdf_atlas_data[dst] = sdf_data[src];
                    self.sdf_atlas_data[dst + 1] = sdf_data[src + 1];
                    self.sdf_atlas_data[dst + 2] = sdf_data[src + 2];
                    self.sdf_atlas_data[dst + 3] = sdf_data[src + 3];
                }
            }
        }

        self.sdf_atlas_cursor_x += gw + 1;
        if gh + 1 > self.sdf_atlas_row_height {
            self.sdf_atlas_row_height = gh + 1;
        }
        self.sdf_atlas_dirty = true;

        GlyphInfo {
            atlas_x: ax,
            atlas_y: ay,
            width: gw,
            height: gh,
            advance: metrics.advance_width,
            x_offset: metrics.xmin as f32,
            y_offset: metrics.ymin as f32,
        }
    }

    fn ensure_sdf_atlas_uploaded(&mut self, renderer: &mut Renderer) {
        if !self.sdf_atlas_dirty {
            return;
        }
        match self.sdf_atlas_bind_group_idx {
            None => {
                let idx =
                    renderer.register_texture(SDF_ATLAS_SIZE, SDF_ATLAS_SIZE, &self.sdf_atlas_data);
                self.sdf_atlas_bind_group_idx = Some(idx);
            }
            Some(idx) => {
                renderer.update_texture(idx, SDF_ATLAS_SIZE, SDF_ATLAS_SIZE, &self.sdf_atlas_data);
            }
        }
        self.sdf_atlas_dirty = false;
    }

    /// Draw text using SDF atlas. The text scales smoothly to any size.
    pub fn draw_text_sdf(
        &mut self,
        renderer: &mut Renderer,
        font_idx: usize,
        text: &str,
        x: f64,
        y: f64,
        size: u32,
        spacing: f32,
        r: f64,
        g: f64,
        b: f64,
        a: f64,
    ) {
        let idx = if font_idx < self.fonts.len() {
            font_idx
        } else {
            0
        };
        let scale = size as f32 / Self::SDF_BASE_SIZE as f32;

        if needs_shaping(text) {
            let shaped = self.shapes.get(idx, &self.font_data[idx], text);
            for glyph in &shaped.glyphs {
                self.rasterize_sdf_glyph_id(idx, glyph.id);
            }
            self.ensure_sdf_atlas_uploaded(renderer);
            let Some(atlas_bg) = self.sdf_atlas_bind_group_idx else {
                return;
            };
            draw_shaped_glyphs(
                renderer,
                &shaped,
                (x as f32, y as f32),
                size as f32,
                spacing * scale,
                scale,
                (SDF_ATLAS_SIZE as f32, SDF_ATLAS_SIZE as f32),
                atlas_bg,
                [
                    crate::renderer::srgb_u8_to_linear(r),
                    crate::renderer::srgb_u8_to_linear(g),
                    crate::renderer::srgb_u8_to_linear(b),
                    (a / 255.0) as f32,
                ],
                None,
                |id| self.sdf_shaped_glyph_cache.get(&(idx, id)),
            );
            return;
        }

        for ch in text.chars() {
            self.rasterize_sdf_glyph(idx, ch);
        }
        self.ensure_sdf_atlas_uploaded(renderer);

        let atlas_bg = match self.sdf_atlas_bind_group_idx {
            Some(idx) => idx,
            None => return,
        };

        // sRGB-decode to linear like every other 2D vertex color — the
        // swapchain view's hardware encode expects linear shader output
        // (see renderer::srgb_u8_to_linear).
        let color = [
            crate::renderer::srgb_u8_to_linear(r),
            crate::renderer::srgb_u8_to_linear(g),
            crate::renderer::srgb_u8_to_linear(b),
            (a / 255.0) as f32,
        ];

        let aw = SDF_ATLAS_SIZE as f32;
        let ah = SDF_ATLAS_SIZE as f32;

        let mut cursor_x = x as f32;
        let mut first = true;
        for ch in text.chars() {
            if !first && spacing != 0.0 {
                cursor_x += spacing * scale;
            }
            first = false;
            let key = (idx, ch);
            if let Some(glyph) = self.sdf_glyph_cache.get(&key) {
                let gx = cursor_x + glyph.x_offset * scale;
                let gy =
                    y as f32 - glyph.y_offset * scale - glyph.height as f32 * scale + size as f32;
                let gw = glyph.width as f32 * scale;
                let gh = glyph.height as f32 * scale;

                if gw > 0.0 && gh > 0.0 {
                    let u0 = glyph.atlas_x as f32 / aw;
                    let v0 = glyph.atlas_y as f32 / ah;
                    let u1 = (glyph.atlas_x + glyph.width) as f32 / aw;
                    let v1 = (glyph.atlas_y + glyph.height) as f32 / ah;
                    renderer.draw_textured_quad(gx, gy, gw, gh, u0, v0, u1, v1, color, atlas_bg);
                }

                cursor_x += glyph.advance * scale;
            }
        }
    }
}

/// The quads of a shaped line whose top left is `at`. `texel`: one pixel of the atlas's bitmaps, in the
/// units of `size`.
#[allow(clippy::too_many_arguments)]
fn draw_shaped_glyphs<'a>(
    renderer: &mut Renderer,
    shaped: &Shaped,
    at: (f32, f32),
    size: f32,
    spacing: f32,
    texel: f32,
    atlas: (f32, f32),
    atlas_bg: u32,
    color: [f32; 4],
    snap: Option<[f32; 2]>,
    glyph_of: impl Fn(u16) -> Option<&'a GlyphInfo>,
) {
    let scale = size / shaped.units_per_em;
    let mut pen = at.0;
    for placed in &shaped.glyphs {
        if placed.spaced {
            pen += spacing;
        }
        // (one that isn't in the atlas this frame, as it was full, keeps its place)
        if let Some(glyph) = glyph_of(placed.id).filter(|g| g.width > 0 && g.height > 0) {
            let (w, h) = (glyph.width as f32, glyph.height as f32);
            let (u, v) = (glyph.atlas_x as f32, glyph.atlas_y as f32);
            let mut x = pen + placed.x_offset * scale + glyph.x_offset * texel;
            let mut y = at.1 + size - placed.y_offset * scale - (glyph.y_offset + h) * texel;
            let mut width = w * texel;
            if let Some([sx, sy]) = snap {
                x = (x * sx).round() / sx;
                y = (y * sy).round() / sy;
                width = w / sx;
            }
            renderer.draw_textured_quad(
                x,
                y,
                width,
                h * texel,
                u / atlas.0,
                v / atlas.1,
                (u + w) / atlas.0,
                (v + h) / atlas.1,
                color,
                atlas_bg,
            );
        }
        pen += placed.x_advance * scale;
    }
}

/// The font with only its Unicode character maps (of the first face, in a .ttc). fontdue merges
/// every cmap subtable, later ones overwriting earlier ones, so a legacy Mac Roman table after the
/// Unicode ones (Menlo, the iOS/tvOS monospace font, has one) draws U+00FC "ü" as Mac Roman byte
/// 0xFC, the cedilla, and "ä" (0xE4) as "‰". Fonts without a Unicode map are left as they are.
fn unicode_cmaps_only(data: &[u8]) -> std::borrow::Cow<'_, [u8]> {
    use std::borrow::Cow;
    let u16_at = |i: usize| -> Option<usize> {
        Some(u16::from_be_bytes(data.get(i..i + 2)?.try_into().ok()?) as usize)
    };
    let u32_at = |i: usize| -> Option<usize> {
        Some(u32::from_be_bytes(data.get(i..i + 4)?.try_into().ok()?) as usize)
    };
    let edit = || -> Option<Vec<u8>> {
        let face = if data.get(0..4)? == b"ttcf" {
            u32_at(12)?
        } else {
            0
        };
        let cmap = (0..u16_at(face + 4)?)
            .map(|t| face + 12 + t * 16)
            .find(|&r| data.get(r..r + 4) == Some(b"cmap"))
            .and_then(|r| u32_at(r + 8))?;
        let count = u16_at(cmap + 2)?;
        let mut unicode = Vec::new();
        for k in 0..count {
            let rec = cmap + 4 + k * 8;
            let (platform, encoding) = (u16_at(rec)?, u16_at(rec + 2)?);
            if platform == 0 || (platform == 3 && matches!(encoding, 0 | 1 | 10)) {
                unicode.push(data.get(rec..rec + 8)?.to_vec());
            }
        }
        if unicode.is_empty() || unicode.len() == count {
            return None;
        }
        // the Unicode encoding records first, and the table count cut to them
        let mut out = data.to_vec();
        for (k, rec) in unicode.iter().enumerate() {
            out[cmap + 4 + k * 8..cmap + 12 + k * 8].copy_from_slice(rec);
        }
        out[cmap + 2..cmap + 4].copy_from_slice(&(unicode.len() as u16).to_be_bytes());
        Some(out)
    };
    match edit() {
        Some(out) => Cow::Owned(out),
        None => Cow::Borrowed(data),
    }
}

/// The font without its `gvar` table (its tag renamed to `gvaz`, which keeps the table directory
/// sorted), so glyphs are drawn from their default outlines in `glyf`. ttf-parser's
/// `variable-fonts` feature (rustybuzz turns it on) sends every outline of a font with `gvar`
/// through it, and for some fonts it gives nothing: macOS's SFNS.ttf, the system-ui font, drew
/// every letter empty. Bloom always draws a font's default instance, so nothing is lost.
fn default_outlines_only(mut data: Vec<u8>) -> Vec<u8> {
    let at = |d: &[u8], i: usize, n: usize| -> Option<usize> {
        Some(
            d.get(i..i + n)?
                .iter()
                .fold(0usize, |v, &b| (v << 8) | b as usize),
        )
    };
    let face = if data.get(0..4) == Some(b"ttcf") {
        at(&data, 12, 4).unwrap_or(0)
    } else {
        0
    };
    let tables = at(&data, face + 4, 2).unwrap_or(0);
    for t in 0..tables {
        let rec = face + 12 + t * 16;
        if data.get(rec..rec + 4) == Some(b"gvar") {
            data[rec + 3] = b'z';
        }
    }
    data
}

#[cfg(test)]
mod cmap_tests {
    use super::*;

    #[test]
    fn default_font_latin_and_symbol_coverage_and_advances() {
        let mut text = TextRenderer::new();
        let font = &text.fonts[0];
        for ch in (' '..='~')
            .chain('\u{a0}'..='\u{24f}') // includes İ and ı
            .chain('\u{1e00}'..='\u{1eff}') // includes ệ
            .chain("←↑→↓■▲●∞≤≠♠♥♪".chars())
        {
            assert_ne!(font.lookup_glyph_index(ch), 0, "U+{:04X}", ch as u32);
        }

        // Box Drawing and Block Elements share one cell width.
        let cell = font.metrics('─', 20.0).advance_width;
        assert!(cell > 0.0);
        for ch in '\u{2500}'..='\u{259f}' {
            assert_ne!(font.lookup_glyph_index(ch), 0, "U+{:04X}", ch as u32);
            let advance = font.metrics(ch, 20.0).advance_width;
            assert_eq!(advance, cell, "U+{:04X}", ch as u32);
        }
        assert!(text.measure_text("iii", 20) < text.measure_text("WWW", 20));
    }

    #[test]
    fn ui_white_tile_survives_growth_and_reset() {
        let mut t = TextRenderer::new();
        for size in [1024, 2048, 2048] {
            assert_eq!(t.atlas_width, size);
            for y in 0..6 {
                for x in 0..6 {
                    let p = (((size - 6 + y) * size + size - 6 + x) * 4) as usize;
                    let border = x == 0 || x == 5 || y == 0 || y == 5;
                    assert_eq!(&t.atlas_data[p..p + 4], &[if border { 0 } else { 255 }; 4]);
                }
            }
            t.atlas_full = true;
            t.end_frame();
        }
    }

    /// How many rows of ink a glyph has at 30 px.
    fn rows(font: &Font, ch: char) -> usize {
        font.rasterize(ch, 30.0).0.height
    }

    #[test]
    fn variable_font_draws_its_default_outlines() {
        // macOS's system-ui font: with ttf-parser's variable-fonts on, "E" came out 0x0
        let Ok(data) = std::fs::read("/System/Library/Fonts/SFNS.ttf") else {
            return;
        };
        let font =
            Font::from_bytes(&default_outlines_only(data)[..], FontSettings::default()).unwrap();
        assert!(rows(&font, 'E') > 10);
        assert!(rows(&font, ',') > 3);
    }

    #[test]
    fn mac_roman_cmap_does_not_override_unicode() {
        // macOS's Menlo has the same cmaps as the iOS/tvOS one (Unicode, then Mac Roman)
        let Ok(data) = std::fs::read("/System/Library/Fonts/Menlo.ttc") else {
            return;
        };
        let raw = Font::from_bytes(&data[..], FontSettings::default()).unwrap();
        let fixed =
            Font::from_bytes(&unicode_cmaps_only(&data)[..], FontSettings::default()).unwrap();
        // "ü" is a "u" with dots above it: taller than "u", not a small cedilla
        assert!(rows(&fixed, 'ü') > rows(&fixed, 'u'));
        assert!(rows(&fixed, 'ä') > rows(&fixed, 'a'));
        assert_ne!(fixed.lookup_glyph_index('ü'), fixed.lookup_glyph_index('¸'));
        // fontdue's own merge is what goes wrong (if this fails, fontdue no longer merges)
        assert!(rows(&raw, 'ü') < rows(&raw, 'u'));
    }
}
