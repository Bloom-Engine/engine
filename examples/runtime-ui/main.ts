// Last Light. A single context and a single publication per frame.
import {
  initWindow, setTargetFPS, windowShouldClose, beginDrawing, endDrawing,
  clearBackground, closeWindow, getScreenWidth, getScreenHeight, setMenuButtonExits,
  getGamepadButtonLabel, Colors,
} from "bloom/core";
import { drawRect, drawCircle, drawTriangle } from "bloom/shapes";
import {
  uiCreate, uiDestroy, uiStyle, uiBegin, uiEnd, uiDraw, uiPop, uiBack, uiBackScope,
  uiBeginColumn, uiBeginScope, uiBeginScroll, uiText, uiProgress, uiButton,
  uiSlider, uiToggle, uiDropdown, uiDropdownOpen, uiDropdownPopup, uiKeyBinding, uiCapturing,
  uiSetReducedMotion, uiGameKeyDown, uiGamePadButtonPressed, UiScope, UiAlign,
} from "bloom/ui";

initWindow(1280, 720, "Last Light");
setTargetFPS(60);
const ui = uiCreate(48);
const phone = getScreenWidth() < getScreenHeight();
const gold = 0xffd18aff;
const ink = 0x0d1b32f5;
const modal = uiStyle(ui, { width: -100, height: -100, align: UiAlign.CENTER, background: 0x07132577 });
const overlay = uiStyle(ui, { width: -100, height: -100, align: UiAlign.CENTER, scrim: 0x020817b8 });
const panel = uiStyle(ui, { width: -92, maxWidth: 460, padding: 24, gap: 12, background: ink });
const title = uiStyle(ui, { width: -92, maxWidth: 460, x: phone ? 16 : 76, y: phone ? 314 : 172,
  padding: 24, gap: 12, background: ink });
const hud = uiStyle(ui, { width: 274, height: 202, x: 16, y: 16, padding: 16, gap: 8, background: ink });
const heading = uiStyle(ui, { fontSize: phone ? 34 : 40 });
const small = uiStyle(ui, { fontSize: 15, foreground: gold });
const copy = uiStyle(ui, { fontSize: 18, foreground: 0xc0d7eaff });
const button = uiStyle(ui, { height: 52, fontSize: 18, accent: gold });
const primary = uiStyle(ui, { height: 52, fontSize: 18, background: gold, foreground: 0x14223aff });
const modalAction = uiStyle(ui, { height: 52, fontSize: 22, background: gold, foreground: 0x000000ff });
const gauge = uiStyle(ui, { height: 28, fontSize: 16, accent: gold });
const scroll = uiStyle(ui, { height: 292, gap: 8 });
const popup = uiStyle(ui, { width: -80, maxWidth: 340, height: 212, padding: 20, gap: 8, background: 0x081329ff });
const sizes = ["Small", "Medium", "Large"];
const flags = UiScope.MODAL | UiScope.RESTORE_FOCUS;
const TITLE = 0, VOYAGE = 1, PAUSE = 2, SETTINGS = 3, DIALOGUE = 4;
let page = TITLE;
let previous = TITLE;
let music = 70;
let effects = 45;
let subtitles = true;
let reduced = false;
let size = 1;
let binding = 76;
let oil = 0.43;
let hull = 0.82;
let lantern = false;

function titleScreen(): void {
  uiBeginColumn(ui, 1, title);
  uiText(ui, 2, "THE  NORTHERN  PASSAGE", small);
  uiText(ui, 3, "Last Light", heading);
  uiText(ui, 4, "Carry the last flame to Cape Meridian before the tide turns.", copy);
  if (uiButton(ui, 5, "Begin voyage", primary)) page = DIALOGUE;
  if (uiButton(ui, 6, "Settings", button)) { previous = TITLE; page = SETTINGS; }
  uiPop(ui);
}

function voyage(): void {
  uiBeginColumn(ui, 10, hud);
  uiText(ui, 11, "03   /   CAPE  MERIDIAN", small);
  uiProgress(ui, 12, "Hull", hull, gauge);
  uiProgress(ui, 13, "Lamp oil", oil, gauge);
  if (uiButton(ui, 14, "Pause", button) || (page === VOYAGE && uiBack(ui))) page = PAUSE;
  uiPop(ui);
}

function pause(): void {
  uiBeginScope(ui, 20, flags, 24, overlay);
  uiBeginColumn(ui, 21, panel);
  uiText(ui, 22, "VOYAGE   /   03", small);
  uiText(ui, 23, "Paused", heading);
  if (uiButton(ui, 24, "Resume voyage", modalAction) || uiBackScope(ui) === 20) page = VOYAGE;
  if (uiButton(ui, 25, "Settings", button)) { previous = PAUSE; page = SETTINGS; }
  if (uiButton(ui, 26, "Return to title", button)) page = TITLE;
  uiPop(ui);
  uiPop(ui);
}

function bindingLabel(): string {
  if (uiCapturing(ui) === 50) return "Press a key or button...";
  if (binding === 76) return "Lantern     /     L";
  if (binding < 512) return "Lantern     /     Key " + binding.toString();
  return "Lantern     /     " + getGamepadButtonLabel(Math.floor((binding - 512) / 16), binding % 16);
}

function settings(): void {
  uiBeginScope(ui, 40, flags, 47, modal);
  uiBeginColumn(ui, 41, panel);
  uiText(ui, 42, "LAST  LIGHT   /   OPTIONS", small);
  uiText(ui, 43, "Settings", heading);
  uiBeginScroll(ui, 44, scroll);
  music = uiSlider(ui, 45, "Music", music, 0, 100, 5, button);
  effects = uiSlider(ui, 46, "Effects", effects, 0, 100, 5, button);
  subtitles = uiToggle(ui, 48, "Subtitles", subtitles, button);
  reduced = uiToggle(ui, 49, "Reduce motion", reduced, button);
  uiSetReducedMotion(ui, reduced);
  binding = uiKeyBinding(ui, 50, bindingLabel(), binding, button);
  size = uiDropdown(ui, 47, "Text size  /  " + sizes[size] + "  +", size, button);
  uiPop(ui);
  const backStyle = uiDropdownOpen(ui) === 47 ? button : primary;
  if (uiButton(ui, 51, "Back", backStyle) || uiBackScope(ui) === 40) page = previous;
  uiPop(ui);
  uiDropdownPopup(ui, 47, 60, size, sizes, overlay, popup, button);
  uiPop(ui);
}

const compact = uiStyle(ui, { fontSize: 16, foreground: 0xc0d7eaff });
const large = uiStyle(ui, { fontSize: 22, foreground: 0xc0d7eaff });
function dialogue(): void {
  uiBeginScope(ui, 30, flags, 35, modal);
  uiBeginColumn(ui, 31, panel);
  uiText(ui, 32, "LIGHTHOUSE   /   03", small);
  uiText(ui, 33, "The keeper", heading);
  uiText(ui, 34, "The outer channel is clear, but the fleet is still in the fog. Will you light the beacon or sail out to meet them?",
    size === 0 ? compact : size === 1 ? copy : large);
  if (uiButton(ui, 35, "Light the beacon", modalAction)) { oil = 0.43; hull = 0.82; page = VOYAGE; }
  if (uiButton(ui, 36, "Sail into the fog", button)) { oil = 0.78; hull = 0.61; page = VOYAGE; }
  if (uiBackScope(ui) === 30) page = TITLE;
  uiPop(ui);
  uiPop(ui);
}

function coast(w: number, h: number): void {
  const horizon = h * (w < h ? 0.39 : 0.64);
  const x = w * (w < h ? 0.68 : 0.73);
  for (let i = 0; i < 96; i++) {
    const t = i / 96;
    const u = t * t;
    drawRect(0, t * horizon, w, horizon / 96 + 1, { r: 19 + 216*u, g: 32 + 90*u, b: 67 + 43*u, a: 255 });
  }
  drawCircle(x, horizon * 0.57, w < h ? 50 : 86, { r: 255, g: 209, b: 138, a: 255 });
  for (let i = 0; i < 18; i++) {
    const at = w * i / 17;
    drawTriangle(at - w*0.24, horizon, at, horizon*(0.8 + 0.08*Math.sin(i*2.7)), at + w*0.24, horizon, { r: 29, g: 36, b: 69, a: 255 });
  }
  drawRect(0, horizon, w, h - horizon, { r: 20, g: 48, b: 77, a: 255 });
  drawTriangle(x - 64, horizon + 16, x + 80, horizon - 32, x + 180, horizon + 16, Colors.BLACK);
  drawRect(x + 70, horizon - 102, 20, 84, Colors.BLACK);
  drawRect(x + 73, horizon - 96, 14, 14, lantern ? Colors.WHITE : Colors.GOLD);
}

while (!windowShouldClose()) {
  beginDrawing();
  clearBackground(Colors.BLACK);
  coast(getScreenWidth(), getScreenHeight());
  setMenuButtonExits(page === TITLE);
  uiBegin(ui);
  if (page === TITLE) titleScreen();
  else if (page === SETTINGS) settings();
  else if (page === DIALOGUE) dialogue();
  else {
    voyage();
    if (page === PAUSE) pause();
  }
  uiEnd(ui);
  if (page === VOYAGE) {
    if (binding < 512) lantern = uiGameKeyDown(ui, binding);
    else if (uiGamePadButtonPressed(ui, binding % 16, Math.floor((binding - 512) / 16))) lantern = !lantern;
  }
  uiDraw(ui);
  endDrawing();
}
uiDestroy(ui);
closeWindow();
