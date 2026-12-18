import { Color, Font, Vec2 } from '../core/types';

// FFI declarations
declare function bloom_draw_text(text: number, x: number, y: number, size: number, r: number, g: number, b: number, a: number): void;
declare function bloom_measure_text(text: number, size: number): number;
declare function bloom_load_font(path: number, size: number): number;
declare function bloom_render_emoji(text: number, size: number, path: number): number;
declare function bloom_draw_text_ex(font: number, text: number, x: number, y: number, size: number, spacing: number, r: number, g: number, b: number, a: number): void;
declare function bloom_measure_text_ex(font: number, text: number, size: number, spacing: number): number;
declare function bloom_unload_font(font: number): void;

export function drawText(text: string, x: number, y: number, size: number, color: Color): void {
  bloom_draw_text(text as any, x, y, size, color.r, color.g, color.b, color.a);
}

/// RGBA variant of `drawText`. Prefer this over passing a `Color` object on
/// Android (aarch64): Perry 0.5.x miscompiles `color.r` field reads that feed
/// straight into an f64 FFI slot, producing NaN for all color components and
/// dropping the glyph quads. Passing raw numbers bypasses the object read.
export function drawTextRgba(text: string, x: number, y: number, size: number, r: number, g: number, b: number, a: number): void {
  bloom_draw_text(text as any, x, y, size, r, g, b, a);
}

declare function bloom_text_line_breaks(text: string): number;
declare function bloom_text_line_break_at(index: number): number;
declare function bloom_text_line_break_mandatory(index: number): number;

/** A place where a line of text may end: before the UTF-16 code unit `at` (as `text.slice` counts). */
export interface LineBreak {
  at: number;
  /** The line must end here: after a line feed. */
  mandatory: boolean;
}

/**
 * Every place inside `text` where a line may end, in order, by the Unicode line breaking rules:
 * after a space, between two Chinese, Japanese or Korean characters, after a hyphen; a line must end
 * after a line feed. The end of the text is not listed. To wrap, measure from the line's start to each
 * break and end the line at the last one that fits.
 *
 * Thai, Lao and Khmer write no space between words: put a zero-width space (U+200B) between the
 * words when preparing the texts, and a line may end there.
 */
export function lineBreaks(text: string): LineBreak[] {
  const count = bloom_text_line_breaks(text);
  const out: LineBreak[] = new Array(count);
  for (let i = 0; i < count; i++) {
    out[i] = { at: bloom_text_line_break_at(i), mandatory: bloom_text_line_break_mandatory(i) !== 0 };
  }
  return out;
}

declare function bloom_draw_text_wrapped(font: number, text: string, x: number, y: number, size: number, spacing: number, maxWidth: number, lineHeight: number, r: number, g: number, b: number, a: number): number;
declare function bloom_measure_text_wrapped(font: number, text: string, size: number, spacing: number, maxWidth: number): number;

/**
 * `text` wrapped to `maxWidth`, a line every `lineHeight` down from `y`; returns how many lines.
 * Lines end where `lineBreaks` allows, as late as still fits, and always after a line feed; a word
 * too wide for a line on its own is cut between characters. `maxWidth` 0 wraps only at line feeds.
 */
export function drawTextWrapped(text: string, x: number, y: number, size: number, maxWidth: number, lineHeight: number, color: Color): number {
  return bloom_draw_text_wrapped(0, text, x, y, size, 0, maxWidth, lineHeight, color.r, color.g, color.b, color.a);
}

/** As `drawTextWrapped`, in `font` with letter `spacing`. */
export function drawTextWrappedEx(font: Font, text: string, pos: Vec2, size: number, spacing: number, maxWidth: number, lineHeight: number, color: Color): number {
  return bloom_draw_text_wrapped(font.handle, text, pos.x, pos.y, size, spacing, maxWidth, lineHeight, color.r, color.g, color.b, color.a);
}

/** How many lines `drawTextWrapped` draws `text` in: its height is that many `lineHeight`s. */
export function measureTextWrapped(text: string, size: number, maxWidth: number): number {
  return bloom_measure_text_wrapped(0, text, size, 0, maxWidth);
}

/** As `measureTextWrapped`, in `font` with letter `spacing`. */
export function measureTextWrappedEx(font: Font, text: string, size: number, spacing: number, maxWidth: number): number {
  return bloom_measure_text_wrapped(font.handle, text, size, spacing, maxWidth);
}

export function measureText(text: string, size: number): number {
  return bloom_measure_text(text as any, size);
}

export function loadFont(path: string, size: number): Font {
  const handle = bloom_load_font(path as any, size);
  return { handle, size };
}

export function loadFontEx(path: string, size: number): Font {
  const handle = bloom_load_font(path as any, size);
  return { handle, size };
}

export function unloadFont(font: Font): void {
  bloom_unload_font(font.handle);
}

export function drawTextEx(font: Font, text: string, pos: Vec2, size: number, spacing: number, color: Color): void {
  bloom_draw_text_ex(font.handle, text as any, pos.x, pos.y, size, spacing, color.r, color.g, color.b, color.a);
}

export function measureTextEx(font: Font, text: string, size: number, spacing: number): Vec2 {
  const width = bloom_measure_text_ex(font.handle, text as any, size, spacing);
  return { x: width, y: size };
}

/**
 * Draw one emoji cluster (with its skin tone or ZWJ parts) at `size` pixels into a PNG at `path`,
 * with the system's renderer. Returns the baseline's distance from the image top in pixels, or 0
 * where the platform has no emoji renderer (only Apple platforms have one).
 */
export function renderEmoji(text: string, size: number, path: string): number {
  return bloom_render_emoji(text as any, size, path as any);
}
