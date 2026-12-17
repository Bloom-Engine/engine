// Gamepad test: shows what Bloom reads from each connected controller.
// Sticks, triggers and all 14 buttons for the selected pad; press A to rumble,
// LB/RB (or 1-4 on the keyboard) to switch which pad is shown.

import {
  initWindow, windowShouldClose, beginDrawing, endDrawing, clearBackground,
  setTargetFPS, closeWindow, isKeyPressed, Key, Colors,
  getGamepadCount, getGamepadKindAt, getGamepadAxisAt, isGamepadButtonDownAt,
  isGamepadButtonPressedAt, gamepadRumbleAt, isGamepadAvailable,
} from "bloom/core";
import { drawRect, drawRectLines, drawCircle, drawCircleLines, drawLine } from "bloom/shapes";
import { drawText } from "bloom/text";

const W = 960;
const H = 540;

const BUTTON_NAMES = [
  "A", "B", "X", "Y", "LB", "RB", "Back", "Start",
  "LS", "RS", "Up", "Down", "Left", "Right",
];
const KIND_NAMES = ["unknown", "Xbox", "PlayStation", "Nintendo", "other", "remote"];

let pad = 0;
let presses = 0;
let lastPressed = "-";

function drawStick(cx: number, cy: number, x: number, y: number, held: boolean, label: string): void {
  const r = 70;
  drawCircleLines(cx, cy, r, Colors.GRAY);
  drawLine(cx - r, cy, cx + r, cy, 1, Colors.DARKGRAY);
  drawLine(cx, cy - r, cx, cy + r, 1, Colors.DARKGRAY);
  drawCircle(cx + x * r, cy + y * r, 12, held ? Colors.GOLD : Colors.SKYBLUE);
  drawText(label + "  x " + x.toFixed(2) + "  y " + y.toFixed(2), cx - 80, cy + r + 12, 18, Colors.LIGHTGRAY);
}

function drawTrigger(x: number, y: number, v: number, label: string): void {
  const h = 140;
  drawRectLines(x, y, 30, h, 2, Colors.GRAY);
  drawRect(x + 2, y + 2 + (h - 4) * (1 - v), 26, (h - 4) * v, Colors.ORANGE);
  drawText(label + " " + v.toFixed(2), x - 8, y + h + 8, 18, Colors.LIGHTGRAY);
}

initWindow(W, H, "Bloom gamepad test");
setTargetFPS(60);

while (!windowShouldClose()) {
  if (isKeyPressed(Key.ONE)) pad = 0;
  if (isKeyPressed(Key.TWO)) pad = 1;
  if (isKeyPressed(Key.THREE)) pad = 2;
  if (isKeyPressed(Key.FOUR)) pad = 3;

  const connected = pad === 0 ? isGamepadAvailable() : isGamepadAvailable(pad);
  if (connected) {
    for (let b = 0; b < 14; b = b + 1) {
      if (isGamepadButtonPressedAt(pad, b)) {
        presses = presses + 1;
        lastPressed = BUTTON_NAMES[b];
      }
    }
    if (isGamepadButtonPressedAt(pad, 0)) gamepadRumbleAt(pad, 0.6, 0.6, 0.3);
    if (isGamepadButtonPressedAt(pad, 4)) pad = (pad + 3) % 4;
    else if (isGamepadButtonPressedAt(pad, 5)) pad = (pad + 1) % 4;
  }

  beginDrawing();
  clearBackground(Colors.BLACK);

  drawText("Bloom gamepad test", 24, 18, 28, Colors.WHITE);
  drawText("pads connected: " + getGamepadCount().toString(), 24, 54, 20, Colors.LIGHTGRAY);

  // Pad slots
  for (let p = 0; p < 4; p = p + 1) {
    const on = p === 0 ? isGamepadAvailable() : isGamepadAvailable(p);
    const x = 345 + p * 152;
    drawRectLines(x, 20, 144, 50, p === pad ? 3 : 1, p === pad ? Colors.GOLD : Colors.DARKGRAY);
    drawText("pad " + p.toString(), x + 10, 26, 18, on ? Colors.LIME : Colors.GRAY);
    drawText(on ? KIND_NAMES[getGamepadKindAt(p)] : "-", x + 10, 46, 16, Colors.LIGHTGRAY);
  }

  if (!connected) {
    drawText("pad " + pad.toString() + " not connected", 24, 240, 32, Colors.RED);
    drawText("press 1-4 to pick another slot", 24, 284, 20, Colors.GRAY);
  } else {
    drawStick(150, 230, getGamepadAxisAt(pad, 0), getGamepadAxisAt(pad, 1), isGamepadButtonDownAt(pad, 8), "L");
    drawStick(420, 230, getGamepadAxisAt(pad, 2), getGamepadAxisAt(pad, 3), isGamepadButtonDownAt(pad, 9), "R");
    drawTrigger(560, 160, getGamepadAxisAt(pad, 4), "LT");
    drawTrigger(650, 160, getGamepadAxisAt(pad, 5), "RT");

    for (let b = 0; b < 14; b = b + 1) {
      const col = b % 7;
      const row = (b - col) / 7;
      const x = 24 + col * 130;
      const y = 380 + row * 54;
      const down = isGamepadButtonDownAt(pad, b);
      if (down) drawRect(x, y, 120, 44, Colors.LIME);
      drawRectLines(x, y, 120, 44, 2, down ? Colors.LIME : Colors.DARKGRAY);
      drawText(BUTTON_NAMES[b], x + 12, y + 12, 20, down ? Colors.BLACK : Colors.LIGHTGRAY);
    }
    drawText("last: " + lastPressed, 740, 180, 18, Colors.LIGHTGRAY);
    drawText("presses: " + presses.toString(), 740, 204, 18, Colors.LIGHTGRAY);
    drawText("A = rumble", 740, 230, 18, Colors.GRAY);
    drawText("LB / RB = pad", 740, 256, 18, Colors.GRAY);
  }

  endDrawing();
}

closeWindow();
