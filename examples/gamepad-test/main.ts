// Gamepad test: shows what Bloom reads from each connected controller.
// Sticks, triggers and all 16 buttons for the selected pad, named as printed on
// that pad. South (A / Cross) rumbles, the bumpers or 1-4 on the keyboard switch
// which pad is shown, D toggles a 0.15 stick dead zone.

import {
  initWindow, windowShouldClose, beginDrawing, endDrawing, clearBackground,
  setTargetFPS, closeWindow, isKeyPressed, Key, Colors, getTime,
  getGamepadCount, getGamepadKindAt, getGamepadAxisAt, isGamepadButtonDownAt,
  isGamepadButtonPressedAt, gamepadRumbleAt, isGamepadAvailable,
  GamepadButton, GamepadAxis, getGamepadButtonLabel, setGamepadDeadzone,
  isGamepadJustConnected, isGamepadJustDisconnected,
} from "bloom/core";
import { drawRect, drawRectLines, drawCircle, drawCircleLines, drawLine } from "bloom/shapes";
import { drawText } from "bloom/text";

const W = 960;
const H = 540;

const KIND_NAMES = ["unknown", "Xbox", "PlayStation", "Nintendo", "other", "remote"];

let pad = 0;
let presses = 0;
let lastPressed = "-";
let deadzone = 0;
let notice = "";
let noticeUntil = 0;

function padOn(p: number): boolean {
  return p === 0 ? isGamepadAvailable() : isGamepadAvailable(p);
}

function drawStick(cx: number, cy: number, x: number, y: number, held: boolean, label: string): void {
  const r = 70;
  drawCircleLines(cx, cy, r, Colors.GRAY);
  if (deadzone > 0) drawCircleLines(cx, cy, r * deadzone, Colors.MAROON);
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
  if (isKeyPressed(Key.D)) {
    deadzone = deadzone > 0 ? 0 : 0.15;
    setGamepadDeadzone(deadzone);
  }

  for (let p = 0; p < 4; p = p + 1) {
    if (isGamepadJustConnected(p)) {
      notice = "pad " + p.toString() + " connected";
      noticeUntil = getTime() + 3;
    }
    if (isGamepadJustDisconnected(p)) {
      notice = "pad " + p.toString() + " disconnected";
      noticeUntil = getTime() + 3;
    }
  }

  const connected = padOn(pad);
  if (connected) {
    for (let b = 0; b < 16; b = b + 1) {
      if (isGamepadButtonPressedAt(pad, b)) {
        presses = presses + 1;
        lastPressed = getGamepadButtonLabel(pad, b);
      }
    }
    if (isGamepadButtonPressedAt(pad, GamepadButton.SOUTH)) gamepadRumbleAt(pad, 0.6, 0.6, 0.3);
    if (isGamepadButtonPressedAt(pad, GamepadButton.LEFT_BUMPER)) pad = (pad + 3) % 4;
    else if (isGamepadButtonPressedAt(pad, GamepadButton.RIGHT_BUMPER)) pad = (pad + 1) % 4;
  }

  beginDrawing();
  clearBackground(Colors.BLACK);

  drawText("Bloom gamepad test", 24, 18, 28, Colors.WHITE);
  drawText("pads connected: " + getGamepadCount().toString(), 24, 54, 20, Colors.LIGHTGRAY);

  for (let p = 0; p < 4; p = p + 1) {
    const on = padOn(p);
    const x = 345 + p * 152;
    drawRectLines(x, 20, 144, 50, p === pad ? 3 : 1, p === pad ? Colors.GOLD : Colors.DARKGRAY);
    drawText("pad " + p.toString(), x + 10, 26, 18, on ? Colors.LIME : Colors.GRAY);
    drawText(on ? KIND_NAMES[getGamepadKindAt(p)] : "-", x + 10, 46, 16, Colors.LIGHTGRAY);
  }

  if (getTime() < noticeUntil) drawText(notice, 24, 90, 20, Colors.GOLD);

  if (!connected) {
    drawText("pad " + pad.toString() + " not connected", 24, 240, 32, Colors.RED);
    drawText("press 1-4 to pick another slot", 24, 284, 20, Colors.GRAY);
  } else {
    drawStick(150, 230, getGamepadAxisAt(pad, GamepadAxis.LEFT_X), getGamepadAxisAt(pad, GamepadAxis.LEFT_Y),
      isGamepadButtonDownAt(pad, GamepadButton.LEFT_STICK), "L");
    drawStick(420, 230, getGamepadAxisAt(pad, GamepadAxis.RIGHT_X), getGamepadAxisAt(pad, GamepadAxis.RIGHT_Y),
      isGamepadButtonDownAt(pad, GamepadButton.RIGHT_STICK), "R");
    drawTrigger(560, 160, getGamepadAxisAt(pad, GamepadAxis.LEFT_TRIGGER), "LT");
    drawTrigger(650, 160, getGamepadAxisAt(pad, GamepadAxis.RIGHT_TRIGGER), "RT");

    for (let b = 0; b < 16; b = b + 1) {
      const col = b % 8;
      const row = (b - col) / 8;
      const x = 24 + col * 114;
      const y = 380 + row * 54;
      const down = isGamepadButtonDownAt(pad, b);
      if (down) drawRect(x, y, 106, 44, Colors.LIME);
      drawRectLines(x, y, 106, 44, 2, down ? Colors.LIME : Colors.DARKGRAY);
      drawText(getGamepadButtonLabel(pad, b), x + 10, y + 12, 18, down ? Colors.BLACK : Colors.LIGHTGRAY);
    }
    drawText("last: " + lastPressed, 740, 160, 18, Colors.LIGHTGRAY);
    drawText("presses: " + presses.toString(), 740, 184, 18, Colors.LIGHTGRAY);
    drawText(getGamepadButtonLabel(pad, GamepadButton.SOUTH) + " = rumble", 740, 220, 18, Colors.GRAY);
    drawText("bumpers = pad", 740, 246, 18, Colors.GRAY);
    drawText("D: dead zone " + (deadzone > 0 ? "0.15" : "off"), 740, 272, 18, Colors.GRAY);
  }

  endDrawing();
}

closeWindow();
