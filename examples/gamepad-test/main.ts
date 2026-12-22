// Gamepad test: shows what Bloom reads from each connected controller.
// Sticks, triggers and all 16 buttons for the selected pad, named as printed on
// that pad. South (A / Cross) rumbles, the bumpers or 1-4 on the keyboard switch
// which pad is shown, D toggles a 0.15 stick dead zone. E, or Start / Menu / Options on the pad, turns to
// the page of extras: light bar, player lights, trigger effects, motion and touchpad.

import {
  initWindow, windowShouldClose, beginDrawing, endDrawing, clearBackground,
  setTargetFPS, closeWindow, isKeyPressed, Key, Colors, getTime,
  getGamepadCount, getGamepadKindAt, getGamepadAxisAt, isGamepadButtonDownAt,
  isGamepadButtonPressedAt, gamepadRumbleAt, isGamepadAvailable,
  GamepadButton, GamepadAxis, getGamepadButtonLabel, setGamepadDeadzone,
  isGamepadJustConnected, isGamepadJustDisconnected,
  GamepadFeature, GamepadTrigger, GamepadTriggerEffect, GamepadMotionAxis, GamepadTilt, GamepadTouchPart,
  getGamepadFeatures, setGamepadLight, setGamepadPlayerLights, setGamepadTriggerEffect, setGamepadMotionEnabled,
  getGamepadTilt, getGamepadGyro, getGamepadAccel, getGamepadTouchCount, getGamepadTouch,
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

function drawTrigger(x: number, y: number, v: number, label: string, h: number): void {
  drawRectLines(x, y, 30, h, 2, Colors.GRAY);
  drawRect(x + 2, y + 2 + (h - 4) * (1 - v), 26, (h - 4) * v, Colors.ORANGE);
  drawText(label + " " + v.toFixed(2), x - 8, y + h + 8, 18, Colors.LIGHTGRAY);
}

// ---- the page of extras ----

const FEATURE_NAMES = ["light", "player lights", "trigger effects", "motion", "touchpad", "haptics"];
const FEATURE_BITS = [GamepadFeature.LIGHT, GamepadFeature.PLAYER_LIGHTS, GamepadFeature.TRIGGER_EFFECTS,
  GamepadFeature.MOTION, GamepadFeature.TOUCHPAD, GamepadFeature.HAPTICS];
const LIGHT_NAMES = ["not set", "red", "green", "blue", "white", "off"];
const LIGHT_R = [0, 255, 0, 0, 255, 0];
const LIGHT_G = [0, 0, 255, 0, 255, 0];
const LIGHT_B = [0, 0, 0, 255, 255, 0];
const EFFECT_NAMES = ["off", "resistance", "weapon", "vibration"];

let extrasPage = false;
let light = 0;
let player = 0;
let effect = 0;
let motionPad = -1; // the pad whose sensors are on

function extrasInput(): void {
  if (isGamepadButtonPressedAt(pad, GamepadButton.WEST)) {
    light = light >= 5 ? 1 : light + 1;
    setGamepadLight(pad, LIGHT_R[light], LIGHT_G[light], LIGHT_B[light]);
  }
  if (isGamepadButtonPressedAt(pad, GamepadButton.NORTH)) {
    player = (player + 1) % 5;
    setGamepadPlayerLights(pad, player);
  }
  if (isGamepadButtonPressedAt(pad, GamepadButton.EAST)) {
    effect = (effect + 1) % 4;
    setGamepadTriggerEffect(pad, GamepadTrigger.LEFT, effect, 0.3, 1, 0.6, 0.1);
    setGamepadTriggerEffect(pad, GamepadTrigger.RIGHT, effect, 0.3, 1, 0.6, 0.1);
  }
}

// The sensors are on only for the pad shown on this page.
function motionFor(p: number): void {
  if (p === motionPad) return;
  if (motionPad >= 0) setGamepadMotionEnabled(motionPad, false);
  motionPad = p;
  if (p >= 0) setGamepadMotionEnabled(p, true);
}

function drawBar(x: number, y: number, v: number, full: number, label: string): void {
  let part = v / full;
  if (part > 1) part = 1;
  if (part < -1) part = -1;
  drawRectLines(x, y, 200, 16, 1, Colors.DARKGRAY);
  if (part >= 0) drawRect(x + 100, y, 100 * part, 16, Colors.SKYBLUE);
  else drawRect(x + 100 + 100 * part, y, -100 * part, 16, Colors.ORANGE);
  drawText(label + "  " + v.toFixed(2), x + 210, y, 16, Colors.LIGHTGRAY);
}

function drawExtras(): void {
  const features = getGamepadFeatures(pad);
  for (let i = 0; i < 6; i = i + 1) {
    const has = (features & FEATURE_BITS[i]) !== 0;
    drawText((has ? "+ " : "- ") + FEATURE_NAMES[i], 24 + (i % 3) * 180, 118 + (i >= 3 ? 24 : 0), 18, has ? Colors.LIME : Colors.GRAY);
  }

  drawText(getGamepadButtonLabel(pad, GamepadButton.WEST) + ": light " + LIGHT_NAMES[light], 600, 90, 18, Colors.LIGHTGRAY);
  drawText(getGamepadButtonLabel(pad, GamepadButton.NORTH) + ": player lights " + player.toString(), 600, 114, 18, Colors.LIGHTGRAY);
  drawText(getGamepadButtonLabel(pad, GamepadButton.EAST) + ": triggers " + EFFECT_NAMES[effect], 600, 138, 18, Colors.LIGHTGRAY);

  // The pad seen from the player's end: the line leans as the pad does, the dot goes up with the top edge.
  const pitch = getGamepadTilt(pad, GamepadTilt.PITCH);
  const roll = getGamepadTilt(pad, GamepadTilt.ROLL);
  const cx = 130;
  const cy = 280;
  const dx = Math.cos(roll) * 80;
  const dy = Math.sin(roll) * 80;
  drawCircleLines(cx, cy, 90, Colors.GRAY);
  drawLine(cx - dx, cy + dy, cx + dx, cy - dy, 4, Colors.GOLD);
  drawCircle(cx, cy - pitch * 50, 6, Colors.SKYBLUE);
  drawText("pitch " + (pitch * 57.29578).toFixed(0) + " deg: + is top edge up", 24, 384, 16, Colors.LIGHTGRAY);
  drawText("roll " + (roll * 57.29578).toFixed(0) + " deg: + is left side down, right side up", 24, 406, 16, Colors.LIGHTGRAY);

  drawText("gyro, rad/s", 260, 186, 18, Colors.WHITE);
  drawBar(260, 212, getGamepadGyro(pad, GamepadMotionAxis.X), 6, "X  + top edge up");
  drawBar(260, 234, getGamepadGyro(pad, GamepadMotionAxis.Y), 6, "Y  + turned left");
  drawBar(260, 256, getGamepadGyro(pad, GamepadMotionAxis.Z), 6, "Z  + left side down");
  drawText("acceleration, g (lying face up: 0 1 0)", 260, 290, 18, Colors.WHITE);
  drawBar(260, 316, getGamepadAccel(pad, GamepadMotionAxis.X), 2, "X  right");
  drawBar(260, 338, getGamepadAccel(pad, GamepadMotionAxis.Y), 2, "Y  up");
  drawBar(260, 360, getGamepadAccel(pad, GamepadMotionAxis.Z), 2, "Z  towards you");

  const tx = 660;
  const ty = 212;
  const click = isGamepadButtonDownAt(pad, GamepadButton.MISC);
  drawText("touchpad: " + getGamepadTouchCount(pad).toString() + " fingers" + (click ? ", clicked" : ""), tx, 186, 18, Colors.WHITE);
  drawRectLines(tx, ty, 270, 150, 2, click ? Colors.LIME : Colors.GRAY);
  for (let f = 0; f < 2; f = f + 1) {
    if (getGamepadTouch(pad, f, GamepadTouchPart.ACTIVE) !== 0) {
      const x = getGamepadTouch(pad, f, GamepadTouchPart.X);
      const y = getGamepadTouch(pad, f, GamepadTouchPart.Y);
      drawCircle(tx + x * 270, ty + y * 150, 10, f === 0 ? Colors.GOLD : Colors.SKYBLUE);
      drawText(f.toString() + ": " + x.toFixed(2) + " " + y.toFixed(2), tx + f * 130, ty + 160, 16, Colors.LIGHTGRAY);
    }
  }

  drawTrigger(560, 420, getGamepadAxisAt(pad, GamepadAxis.LEFT_TRIGGER), "LT", 80);
  drawTrigger(640, 420, getGamepadAxisAt(pad, GamepadAxis.RIGHT_TRIGGER), "RT", 80);
  drawText(getGamepadButtonLabel(pad, GamepadButton.GUIDE) + " button: " +
    (isGamepadButtonDownAt(pad, GamepadButton.GUIDE) ? "down" : "up"), 740, 440, 18, Colors.LIGHTGRAY);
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

  if (isKeyPressed(Key.E)) extrasPage = !extrasPage;
  if (isGamepadButtonPressedAt(pad, GamepadButton.START)) extrasPage = !extrasPage;
  const shown = pad;

  const connected = padOn(pad);
  if (connected) {
    if (extrasPage) extrasInput();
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

  // A pad that went away has forgotten what it was asked, and so has this page.
  if (pad !== shown || isGamepadJustDisconnected(pad) || isGamepadJustConnected(pad)) {
    light = 0;
    player = 0;
    effect = 0;
  }
  if (motionPad >= 0 && !padOn(motionPad)) motionPad = -1;
  motionFor(extrasPage && padOn(pad) ? pad : -1);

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
  } else if (extrasPage) {
    drawExtras();
  } else {
    drawStick(150, 230, getGamepadAxisAt(pad, GamepadAxis.LEFT_X), getGamepadAxisAt(pad, GamepadAxis.LEFT_Y),
      isGamepadButtonDownAt(pad, GamepadButton.LEFT_STICK), "L");
    drawStick(420, 230, getGamepadAxisAt(pad, GamepadAxis.RIGHT_X), getGamepadAxisAt(pad, GamepadAxis.RIGHT_Y),
      isGamepadButtonDownAt(pad, GamepadButton.RIGHT_STICK), "R");
    drawTrigger(560, 160, getGamepadAxisAt(pad, GamepadAxis.LEFT_TRIGGER), "LT", 140);
    drawTrigger(650, 160, getGamepadAxisAt(pad, GamepadAxis.RIGHT_TRIGGER), "RT", 140);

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
    drawText("E or " + getGamepadButtonLabel(pad, GamepadButton.START) + ": extras", 740, 298, 18, Colors.GRAY);
  }

  endDrawing();
}

closeWindow();
