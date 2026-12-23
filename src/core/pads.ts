// Pads 1..3 by number (re-exported by ./index; pad 0 is the id-less gamepad API there).

declare function bloom_get_gamepad_count(): number;
declare function bloom_get_gamepad_kind_at(pad: number): number;
declare function bloom_get_gamepad_axis_at(pad: number, axis: number): number;
declare function bloom_is_gamepad_button_down_at(pad: number, btn: number): number;
declare function bloom_is_gamepad_button_pressed_at(pad: number, btn: number): number;
declare function bloom_is_gamepad_button_released_at(pad: number, btn: number): number;
declare function bloom_gamepad_rumble_at(pad: number, low: number, high: number, seconds: number): void;
declare function bloom_set_gamepad_deadzone(deadzone: number): void;
declare function bloom_gamepad_connected_at(pad: number): number;
declare function bloom_gamepad_disconnected_at(pad: number): number;
declare function bloom_get_gamepad_features(pad: number): number;
declare function bloom_set_gamepad_light(pad: number, r: number, g: number, b: number): void;
declare function bloom_set_gamepad_player_lights(pad: number, player: number): void;
declare function bloom_set_gamepad_trigger_effect(pad: number, trigger: number, mode: number, start: number, strength: number, end: number, frequency: number): void;
declare function bloom_set_gamepad_motion_enabled(pad: number, on: number): void;
declare function bloom_get_gamepad_gyro(pad: number, axis: number): number;
declare function bloom_get_gamepad_accel(pad: number, axis: number): number;
declare function bloom_get_gamepad_tilt(pad: number, axis: number): number;
declare function bloom_get_gamepad_touch_count(pad: number): number;
declare function bloom_get_gamepad_touch(pad: number, finger: number, part: number): number;
declare function bloom_inject_gamepad_motion(pad: number, gx: number, gy: number, gz: number, ax: number, ay: number, az: number): void;
declare function bloom_inject_gamepad_touch(pad: number, finger: number, x: number, y: number, active: number): void;

/**
 * Button numbers, the same on every platform and pad. Named by position, as on
 * an Xbox pad: SOUTH is A on Xbox, Cross on PlayStation and B on Nintendo. Use
 * getGamepadButtonLabel to show the name printed on the player's pad.
 */
export const GamepadButton = {
  SOUTH: 0, EAST: 1, WEST: 2, NORTH: 3,
  LEFT_BUMPER: 4, RIGHT_BUMPER: 5,
  /** Back / View / Create / Minus. */
  BACK: 6,
  /** Start / Menu / Options / Plus. */
  START: 7,
  LEFT_STICK: 8, RIGHT_STICK: 9,
  DPAD_UP: 10, DPAD_DOWN: 11, DPAD_LEFT: 12, DPAD_RIGHT: 13,
  /** Xbox / PS / Home button, where the platform lets a game read it. */
  GUIDE: 14,
  /** Touchpad click (PlayStation), Capture (Nintendo), Share (Xbox Series). */
  MISC: 15,
} as const;

/** Axis numbers. Sticks are -1..1 with Y positive DOWN; triggers 0..1. */
export const GamepadAxis = {
  LEFT_X: 0, LEFT_Y: 1, RIGHT_X: 2, RIGHT_Y: 3, LEFT_TRIGGER: 4, RIGHT_TRIGGER: 5,
} as const;

const LABELS_XBOX = ['A', 'B', 'X', 'Y', 'LB', 'RB', 'View', 'Menu', 'LS', 'RS', 'Up', 'Down', 'Left', 'Right', 'Xbox', 'Share'];
const LABELS_PLAYSTATION = ['Cross', 'Circle', 'Square', 'Triangle', 'L1', 'R1', 'Create', 'Options', 'L3', 'R3', 'Up', 'Down', 'Left', 'Right', 'PS', 'Touchpad'];
const LABELS_NINTENDO = ['B', 'A', 'Y', 'X', 'L', 'R', 'Minus', 'Plus', 'LS', 'RS', 'Up', 'Down', 'Left', 'Right', 'Home', 'Capture'];
const LABELS_GENERIC = ['A', 'B', 'X', 'Y', 'LB', 'RB', 'Back', 'Start', 'LS', 'RS', 'Up', 'Down', 'Left', 'Right', 'Guide', 'Misc'];

/**
 * The name printed on pad `pad` for button `button` (a GamepadButton number),
 * for prompts like "press Cross": by the pad's kind, Xbox-style names when the
 * kind is unknown. '' for a number outside 0..15.
 */
export function getGamepadButtonLabel(pad: number, button: number): string {
  if (button < 0 || button > 15) return '';
  const kind = bloom_get_gamepad_kind_at(pad);
  if (kind === 1) return LABELS_XBOX[button];
  if (kind === 2) return LABELS_PLAYSTATION[button];
  if (kind === 3) return LABELS_NINTENDO[button];
  return LABELS_GENERIC[button];
}

/**
 * Radial dead zone for both sticks on every pad, 0..0.95: tilts inside it read
 * 0, and the rest is rescaled so the edge of the dead zone reads 0 (no jump)
 * and full tilt still reads 1. 0, the default, reads the sticks raw. About
 * 0.15 hides the drift of a worn stick.
 */
export function setGamepadDeadzone(deadzone: number): void {
  bloom_set_gamepad_deadzone(deadzone);
}

/** True on the one frame pad `pad` connected (also for a pad present at launch). */
export function isGamepadJustConnected(pad: number): boolean {
  return bloom_gamepad_connected_at(pad) !== 0;
}

/** True on the one frame pad `pad` disconnected: pause the game, show "controller disconnected". */
export function isGamepadJustDisconnected(pad: number): boolean {
  return bloom_gamepad_disconnected_at(pad) !== 0;
}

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

/**
 * Rumble one pad; gamepadRumble is pad 0. Every pad with motors that the platform can drive vibrates (docs/gamepads.md,
 * "Platform status"); on the others the call does nothing.
 */
export function gamepadRumbleAt(pad: number, low: number, high: number, seconds: number): void {
  bloom_gamepad_rumble_at(pad, low, high, seconds);
}

// ---- Extras: what only some pads have (docs/gamepads.md). On a pad or platform without one, a
// request does nothing and a reading is 0. A pad that disconnects loses its requests: make them
// again when isGamepadJustConnected says it is back.

/** Bits of getGamepadFeatures. */
export const GamepadFeature = {
  /** A light bar: setGamepadLight. */
  LIGHT: 1,
  /** Lights that show the player's number: setGamepadPlayerLights. */
  PLAYER_LIGHTS: 2,
  /** Adaptive triggers: setGamepadTriggerEffect. */
  TRIGGER_EFFECTS: 4,
  /** Gyro and accelerometer: setGamepadMotionEnabled. */
  MOTION: 8,
  /** A touchpad that reports fingers: getGamepadTouch. */
  TOUCHPAD: 16,
  /** Motors of its own for gamepadRumbleAt. */
  HAPTICS: 32,
} as const;

export const GamepadTrigger = { LEFT: 0, RIGHT: 1 } as const;

/** Modes of setGamepadTriggerEffect. */
export const GamepadTriggerEffect = {
  OFF: 0,
  /** The same resistance from `start` on. */
  RESISTANCE: 1,
  /** Resistance from `start` that gives way at `end`, like a gun's trigger. */
  WEAPON: 2,
  /** The trigger shakes from `start` on. */
  VIBRATION: 3,
} as const;

/**
 * Axes of getGamepadGyro and getGamepadAccel, the same on every platform, for a pad lying in front of
 * the player: X points right, Y up out of the buttons, Z towards the player (right-handed, as in SDL).
 */
export const GamepadMotionAxis = { X: 0, Y: 1, Z: 2 } as const;

/** Axes of getGamepadTilt. */
export const GamepadTilt = { PITCH: 0, ROLL: 1 } as const;

/** Parts of getGamepadTouch. */
export const GamepadTouchPart = { X: 0, Y: 1, ACTIVE: 2 } as const;

/** What pad `pad` has beyond sticks and buttons: GamepadFeature bits, 0 when not connected. */
export function getGamepadFeatures(pad: number): number {
  return bloom_get_gamepad_features(pad);
}

/** Light bar colour, 0..255 a channel. Until the first call the light is left to the system. */
export function setGamepadLight(pad: number, r: number, g: number, b: number): void {
  bloom_set_gamepad_light(pad, r, g, b);
}

/** Show player number 1..4 on the pad's player lights; 0 turns them off. */
export function setGamepadPlayerLights(pad: number, player: number): void {
  bloom_set_gamepad_player_lights(pad, player);
}

/**
 * An adaptive trigger's effect, which stays until the next call. `trigger` is a GamepadTrigger, `mode` a
 * GamepadTriggerEffect; the rest is 0..1. `start` and `end` are places along the pull (`end` for WEAPON
 * only, always past `start`), `frequency` is for VIBRATION only. Strength 0 is OFF.
 */
export function setGamepadTriggerEffect(pad: number, trigger: number, mode: number, start: number = 0, strength: number = 1, end: number = 1, frequency: number = 0.15): void {
  bloom_set_gamepad_trigger_effect(pad, trigger, mode, start, strength, end, frequency);
}

/**
 * Switch the motion sensors on or off. They are off until a game asks, and drain the pad's battery while
 * on: switch them off when the game no longer reads them. Off, all motion and tilt reads 0.
 */
export function setGamepadMotionEnabled(pad: number, on: boolean): void {
  bloom_set_gamepad_motion_enabled(pad, on ? 1 : 0);
}

/**
 * How the pad is held, in radians, from gyro and accelerometer together. This is what to steer or
 * aim a slow thing with. 0 and 0 when it lies face up.
 *
 * PITCH: the top edge (cable, triggers) raised is positive, and PI/2 is upright, facing you; tipped down and
 * away is negative. ROLL (-PI/2..PI/2): left side down and right side up is positive, a steering
 * wheel's left turn, also when the pad is upright. Steering that counts right as positive is -ROLL.
 *
 * There is no yaw: a pad cannot feel which way it faces, so a yaw added up from the gyro drifts away.
 */
export function getGamepadTilt(pad: number, axis: number): number {
  return bloom_get_gamepad_tilt(pad, axis);
}

/**
 * How fast the pad turns about a GamepadMotionAxis, in rad/s, positive counter-clockwise seen from the
 * axis' positive end: X = top edge going up, Y = turning to the left, Z = left side going down and right side
 * up. For fast aiming; use getGamepadTilt for how the pad is held.
 */
export function getGamepadGyro(pad: number, axis: number): number {
  return bloom_get_gamepad_gyro(pad, axis);
}

/** What the accelerometer feels along a GamepadMotionAxis, in g, gravity included: a pad lying face up reads 0, 1, 0. */
export function getGamepadAccel(pad: number, axis: number): number {
  return bloom_get_gamepad_accel(pad, axis);
}

/** Fingers on the touchpad now (0..2). */
export function getGamepadTouchCount(pad: number): number {
  return bloom_get_gamepad_touch_count(pad);
}

/**
 * Finger 0 or 1 on the touchpad, by GamepadTouchPart: X and Y are 0..1 from the top left corner, ACTIVE is 1
 * while it touches. A finger keeps its number, so finger 1 can be down alone. The touchpad's click is GamepadButton.MISC.
 */
export function getGamepadTouch(pad: number, finger: number, part: number): number {
  return bloom_get_gamepad_touch(pad, finger, part);
}

/**
 * Test input: one motion sample (rad/s and g, in the GamepadMotionAxis axes), worth 1/60 s to the tilt. The
 * pad then has GamepadFeature.MOTION; it reads 0 until setGamepadMotionEnabled, as a real one does.
 */
export function injectGamepadMotion(pad: number, gx: number, gy: number, gz: number, ax: number, ay: number, az: number): void {
  bloom_inject_gamepad_motion(pad, gx, gy, gz, ax, ay, az);
}

/** Test input: a finger on the touchpad, x and y 0..1. The pad then has GamepadFeature.TOUCHPAD. */
export function injectGamepadTouch(pad: number, finger: number, x: number, y: number, active: boolean): void {
  bloom_inject_gamepad_touch(pad, finger, x, y, active ? 1 : 0);
}
