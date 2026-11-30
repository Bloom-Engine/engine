// App lifecycle, the durable key-value store and device gravity (re-exported by ./index).

declare function bloom_get_device_gravity(axis: number): number;
declare function bloom_get_app_state(): number;
declare function bloom_get_app_state_changes(): number;
declare function bloom_get_background_seconds(): number;
declare function bloom_kv_set(key: string, value: string): number;
declare function bloom_kv_get(key: string): string;
declare function bloom_kv_remove(key: string): number;
declare function bloom_kv_sync(): number;
declare function bloom_kv_set_cloud(on: number): number;
declare function bloom_kv_cloud_available(): number;
declare function bloom_kv_cloud_changes(): number;

/**
 * iOS: gravity along one of the device's own axes, in g (0 = x, toward the right edge of a portrait screen;
 * 1 = y, toward its top; 2 = z, out of the screen). All zero where there is no accelerometer.
 */
export function getDeviceGravity(axis: number): number { return bloom_get_device_gravity(axis); }

/** Values of `getAppState()`. */
export const AppState = { ACTIVE: 0, INACTIVE: 1, BACKGROUND: 2 } as const;

/**
 * Whether the app is in front: 0 active; 1 inactive (iOS/tvOS: a call, Notification Centre or the app switcher
 * over it; macOS: another app in front); 2 in the background (iOS/tvOS: off screen; macOS: hidden or minimized).
 * Always 0 where the platform does not report it. On iOS/tvOS the frame loop does not run in the background (the
 * engine holds the game thread in `beginDrawing` until the app is back), so a game sees state 2 mostly through
 * `getAppStateChanges()` once it returns.
 */
export function getAppState(): number { return bloom_get_app_state(); }

/** A counter that goes up on every app-state change; compare it once a frame to never miss a quick away-and-back. */
export function getAppStateChanges(): number { return bloom_get_app_state_changes(); }

/**
 * How long the last background period lasted, in seconds (it keeps counting while the device sleeps); while the
 * app is still in the background, how long so far. 0 before the first one.
 */
export function getBackgroundSeconds(): number { return bloom_get_background_seconds(); }

/**
 * A small durable key-value store for saves and settings. Apple platforms: NSUserDefaults (lasting on tvOS, where
 * Library/Caches may be purged); elsewhere one file per key in the app-data folder; the browser: localStorage.
 * Values are strings (a few KB each is fine). True when stored.
 */
export function kvSet(key: string, value: string): boolean { return bloom_kv_set(key, value) !== 0; }

/** The stored value, or "" when there is none. */
export function kvGet(key: string): string { return bloom_kv_get(key); }

export function kvRemove(key: string): boolean { return bloom_kv_remove(key) !== 0; }

/** Write pending values out now (the system also does it by itself, and when the app goes to the background). */
export function kvSync(): boolean { return bloom_kv_sync() !== 0; }

/**
 * Mirror the store into iCloud (Apple platforms, NSUbiquitousKeyValueStore). Turning it on copies what iCloud
 * holds into the local store (iCloud wins for keys both have, so a new device restores) and sends up the keys only
 * this device has; from then on every kvSet / kvRemove goes to both, and changes from the player's other devices
 * are copied in and counted by `kvCloudChanges()`. Turn it on before loading. Returns `kvCloudAvailable()`: false
 * without the app's iCloud key-value entitlement (then nothing is mirrored) and on other platforms.
 */
export function kvSetCloud(on: boolean): boolean { return bloom_kv_set_cloud(on ? 1 : 0) !== 0; }

/** Whether the iCloud key-value store accepted this app (it has the entitlement). Known after `kvSetCloud(true)`. */
export function kvCloudAvailable(): boolean { return bloom_kv_cloud_available() !== 0; }

/** Goes up each time values from iCloud were copied into the local store: reload what you read from it. */
export function kvCloudChanges(): number { return bloom_kv_cloud_changes(); }
