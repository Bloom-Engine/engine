// Pads 1..3 by number (re-exported by ./index; pad 0 is the id-less gamepad API there).

declare function bloom_get_gamepad_count(): number;
declare function bloom_get_gamepad_kind_at(pad: number): number;
declare function bloom_get_gamepad_axis_at(pad: number, axis: number): number;
declare function bloom_is_gamepad_button_down_at(pad: number, btn: number): number;
declare function bloom_is_gamepad_button_pressed_at(pad: number, btn: number): number;
declare function bloom_is_gamepad_button_released_at(pad: number, btn: number): number;
declare function bloom_gamepad_rumble_at(pad: number, low: number, high: number, seconds: number): void;

/** Connected pads (0..4). */
export function getGamepadCount(): number {
  return bloom_get_gamepad_count();
}

/** GAMEPAD_KIND_* of pad `pad` (0 when not connected). */
export function getGamepadKindAt(pad: number): number {
  return bloom_get_gamepad_kind_at(pad);
}

export function getGamepadAxisAt(pad: number, axis: number): number {
  return bloom_get_gamepad_axis_at(pad, axis);
}

export function isGamepadButtonDownAt(pad: number, button: number): boolean {
  return bloom_is_gamepad_button_down_at(pad, button) !== 0;
}

export function isGamepadButtonPressedAt(pad: number, button: number): boolean {
  return bloom_is_gamepad_button_pressed_at(pad, button) !== 0;
}

export function isGamepadButtonReleasedAt(pad: number, button: number): boolean {
  return bloom_is_gamepad_button_released_at(pad, button) !== 0;
}

/** Rumble one pad. Pad 0 is gamepadRumble; pads 1..3 vibrate on Windows (XInput) and are stored but not yet driven elsewhere. */
export function gamepadRumbleAt(pad: number, low: number, high: number, seconds: number): void {
  bloom_gamepad_rumble_at(pad, low, high, seconds);
}
