declare function bloom_ui_create(capacity: number, tv: number): number;
declare function bloom_ui_destroy(h: number): void;
declare function bloom_ui_begin(h: number, dt: number): void;
declare function bloom_ui_end(h: number): void;
declare function bloom_ui_draw(h: number): void;
declare function bloom_ui_pop(h: number): void;
declare function bloom_ui_focus(h: number, id: number): void;
declare function bloom_ui_style(h: number, index: number, field: number, v: number): number;
declare function bloom_ui_neighbours(h: number, up: number, down: number, left: number, right: number): void;
declare function bloom_ui_widget(h: number, id: number, role: number, label: string, style: number, flags: number, value: number, min: number, max: number, step: number): number;
declare function bloom_ui_query(h: number, field: number, index: number, button: number): number;
declare function bloom_ui_label(h: number, index: number): string;

export const UiRole = {
  COLUMN: 1, ROW: 2, OVERLAY: 3, SCROLL: 4, TEXT: 5, IMAGE: 6,
  BUTTON: 7, TOGGLE: 8, SLIDER: 9, PROGRESS: 10,
} as const;
export const UiAlign = { START: 0, CENTER: 1, END: 2, STRETCH: 3 } as const;
export const UiState = { DISABLED: 1, HIDDEN: 2, FOCUSED: 4, HOVERED: 8, PRESSED: 16, CHECKED: 32 } as const;
export const UiAction = { FOCUS: 1, ACTIVATE: 2, TOGGLE: 4, DECREMENT: 8, INCREMENT: 16, SET_VALUE: 32, SCROLL: 64 } as const;
export const UiField = {
  ID: 30, PARENT: 31, ROLE: 32, VALUE: 33, MIN: 34, MAX: 35, STEP: 36, STATE: 37, ACTIONS: 38,
  X: 39, Y: 40, WIDTH: 41, HEIGHT: 42, SCROLL: 43, SCROLL_MAX: 44,
} as const;
export const UiMetric = {
  REVISION: 10, WIDTH: 11, HEIGHT: 12, OUTPUT_WIDTH: 13, OUTPUT_HEIGHT: 14,
  TOP: 15, RIGHT: 16, BOTTOM: 17, LEFT: 18, MIN_TEXT: 19, RING: 20,
} as const;

/** Register once per context. Dimensions are logical pixels, 0 auto, -100 full parent. Colours are 0xRRGGBBAA. */
export interface UiStyle {
  width?: number; height?: number; minWidth?: number; minHeight?: number;
  maxWidth?: number; maxHeight?: number; x?: number; y?: number;
  padding?: number; margin?: number; gap?: number; grow?: number;
  align?: number; justify?: number; font?: number; fontSize?: number;
  foreground?: number; background?: number; accent?: number; hover?: number; pressed?: number;
  clip?: boolean;
}

export function uiStyle(ui: number, style: UiStyle): number {
  const id = bloom_ui_style(ui, 0, 0, 0);
  if (style.width !== undefined) bloom_ui_style(ui, id, 1, style.width);
  if (style.height !== undefined) bloom_ui_style(ui, id, 2, style.height);
  if (style.minWidth !== undefined) bloom_ui_style(ui, id, 3, style.minWidth);
  if (style.minHeight !== undefined) bloom_ui_style(ui, id, 4, style.minHeight);
  if (style.maxWidth !== undefined) bloom_ui_style(ui, id, 5, style.maxWidth);
  if (style.maxHeight !== undefined) bloom_ui_style(ui, id, 6, style.maxHeight);
  if (style.x !== undefined) bloom_ui_style(ui, id, 7, style.x);
  if (style.y !== undefined) bloom_ui_style(ui, id, 8, style.y);
  if (style.padding !== undefined) bloom_ui_style(ui, id, 9, style.padding);
  if (style.margin !== undefined) bloom_ui_style(ui, id, 10, style.margin);
  if (style.gap !== undefined) bloom_ui_style(ui, id, 11, style.gap);
  if (style.grow !== undefined) bloom_ui_style(ui, id, 12, style.grow);
  if (style.align !== undefined) bloom_ui_style(ui, id, 13, style.align);
  if (style.justify !== undefined) bloom_ui_style(ui, id, 14, style.justify);
  if (style.font !== undefined) bloom_ui_style(ui, id, 15, style.font);
  if (style.fontSize !== undefined) bloom_ui_style(ui, id, 16, style.fontSize);
  if (style.foreground !== undefined) bloom_ui_style(ui, id, 17, style.foreground);
  if (style.background !== undefined) bloom_ui_style(ui, id, 18, style.background);
  if (style.accent !== undefined) bloom_ui_style(ui, id, 19, style.accent);
  if (style.hover !== undefined) bloom_ui_style(ui, id, 20, style.hover);
  if (style.pressed !== undefined) bloom_ui_style(ui, id, 21, style.pressed);
  if (style.clip) bloom_ui_style(ui, id, 22, 1);
  return id;
}

export function uiCreate(capacity: number = 512, tv: boolean = false): number {
  return bloom_ui_create(capacity, tv ? 1 : 0);
}
export function uiDestroy(ui: number): void { bloom_ui_destroy(ui); }
export function uiBegin(ui: number, dt: number = -1): void { bloom_ui_begin(ui, dt); }
export function uiEnd(ui: number): void { bloom_ui_end(ui); }
export function uiDraw(ui: number): void { bloom_ui_draw(ui); }
export function uiPop(ui: number): void { bloom_ui_pop(ui); }
export function uiFocus(ui: number, id: number): void { bloom_ui_focus(ui, id); }
/** Attach explicit neighbour IDs to the last declared control. Zero uses spatial navigation. */
export function uiNeighbours(ui: number, up: number, down: number, left: number, right: number): void {
  bloom_ui_neighbours(ui, up, down, left, right);
}

export function uiBeginColumn(ui: number, id: number, style: number = 0, flags: number = 0, label: string = ""): void {
  bloom_ui_widget(ui, id, 1, label, style, flags, 0, 0, 0, 0);
}

export function uiBeginRow(ui: number, id: number, style: number = 0, flags: number = 0, label: string = ""): void {
  bloom_ui_widget(ui, id, 2, label, style, flags, 0, 0, 0, 0);
}

export function uiBeginOverlay(ui: number, id: number, style: number = 0, flags: number = 0, label: string = ""): void {
  bloom_ui_widget(ui, id, 3, label, style, flags, 0, 0, 0, 0);
}

export function uiBeginScroll(ui: number, id: number, style: number = 0, flags: number = 0, label: string = ""): void {
  bloom_ui_widget(ui, id, 4, label, style, flags, 0, 0, 0, 0);
}

export function uiText(ui: number, id: number, label: string, style: number = 0, flags: number = 0): void {
  bloom_ui_widget(ui, id, 5, label, style, flags, 0, 0, 0, 0);
}

export function uiImage(ui: number, id: number, texture: number, style: number = 0, flags: number = 0, label: string = ""): void {
  bloom_ui_widget(ui, id, 6, label, style, flags, texture, 0, 0, 0);
}

export function uiButton(ui: number, id: number, label: string, style: number = 0, flags: number = 0): boolean {
  return bloom_ui_widget(ui, id, 7, label, style, flags, 0, 0, 0, 0) !== 0;
}

export function uiToggle(ui: number, id: number, label: string, checked: boolean, style: number = 0, flags: number = 0): boolean {
  return bloom_ui_widget(ui, id, 8, label, style, flags, checked ? 1 : 0, 0, 1, 1) !== 0;
}

export function uiSlider(ui: number, id: number, label: string, value: number, min: number, max: number, step: number, style: number = 0, flags: number = 0): number {
  return bloom_ui_widget(ui, id, 9, label, style, flags, value, min, max, step);
}

export function uiProgress(ui: number, id: number, label: string, value: number, style: number = 0, flags: number = 0): void {
  bloom_ui_widget(ui, id, 10, label, style, flags, value, 0, 1, 0);
}
export function uiSemanticCount(ui: number): number { return bloom_ui_query(ui, 0, 0, 0); }
export function uiSemanticRevision(ui: number): number { return bloom_ui_query(ui, 1, 0, 0); }
export function uiErrors(ui: number): number { return bloom_ui_query(ui, 2, 0, 0); }
export function uiWantsPointer(ui: number): boolean { return bloom_ui_query(ui, 3, 0, 0) !== 0; }
export function uiWantsKeyboard(ui: number): boolean { return bloom_ui_query(ui, 4, 0, 0) !== 0; }
export function uiButtonConsumed(ui: number, button: number, pad: number = 0): boolean { return bloom_ui_query(ui, 5, pad, button) !== 0; }
export function uiKeyConsumed(ui: number, key: number): boolean { return bloom_ui_query(ui, 6, key, 0) !== 0; }
export function uiBack(ui: number): boolean { return bloom_ui_query(ui, 7, 0, 0) !== 0; }
export function uiActiveSeat(ui: number): number { return bloom_ui_query(ui, 8, 0, 0); }
export function uiFocused(ui: number): number { return bloom_ui_query(ui, 9, 0, 0); }

export function uiMetric(ui: number, metric: number): number { return bloom_ui_query(ui, metric, 0, 0); }
export function uiSemantic(ui: number, index: number, field: number): number { return bloom_ui_query(ui, field, index, 0); }
export function uiSemanticLabel(ui: number, index: number): string { return bloom_ui_label(ui, index); }
