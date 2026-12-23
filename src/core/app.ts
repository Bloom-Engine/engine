// App lifecycle, the durable key-value store and device gravity (re-exported by ./index).

declare function bloom_get_device_gravity(axis: number): number;
declare function bloom_get_app_state(): number;
declare function bloom_get_device_metric(what: number): number;
declare function bloom_get_device_model(): string;
declare function bloom_set_gpu_frame_sampling(n: number): void;
declare function bloom_get_gpu_frame_ms(what: number): number;
declare function bloom_set_frame_pacing(fps: number): void;
declare function bloom_set_surface_scale(scale: number): void;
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

// ---- the device, for a game's own quality choice (opt-in: nothing runs until called)

/** The thermal state (NSProcessInfo): 0 nominal, 1 fair, 2 serious, 3 critical; -1 where the platform does not say. */
export function getThermalState(): number { return bloom_get_device_metric(0); }

/** Low Power Mode (iOS, iPadOS, macOS 12+): true while it is on. */
export function getLowPowerMode(): boolean { return bloom_get_device_metric(1) > 0.5; }

/** Physical memory in GiB; -1 where unknown. */
export function getDeviceMemoryGb(): number { return bloom_get_device_metric(2); }

/** Active processor cores; -1 where unknown. */
export function getDeviceCores(): number { return bloom_get_device_metric(3); }

/** The process's memory footprint in MiB (what the system's memory limit counts); -1 where unknown. */
export function getMemoryFootprintMb(): number { return bloom_get_device_metric(4); }

/** Memory still available to the process before the system's limit, in MiB (iOS, tvOS); -1 elsewhere. */
export function getMemoryAvailableMb(): number { return bloom_get_device_metric(5); }

/**
 * The system's memory pressure now: 1 normal, 2 warning, 4 critical; 0 where the platform does not say. Cheap
 * enough to log every frame: identical work can cost more while the system is short of memory.
 */
export function getMemoryPressure(): number { return bloom_get_device_metric(6); }

/**
 * The last frame's work, for a diagnostics readout: 0 draw calls, 1 triangles (direct draws), 2 render passes,
 * 3 compute passes (Apple platforms; -1 elsewhere), 4 the CPU time of its animUpdate calls in ms, 5 how many.
 */
export function getFrameCounter(what: number): number { return bloom_get_device_metric(10 + what); }

/**
 * GPU memory now, in MiB, for a diagnostics readout (Bloom's Metal; -1 on other backends): 0 everything the Metal
 * device has allocated for the process (currentAllocatedSize), 1 textures, 2 vertex buffers, 3 index buffers,
 * 4 uniform buffers, 5 other buffers (storage, indirect, copies), 6 the staging memory writes go through, 7 meshes'
 * acceleration structures (BLAS), 8 scenes' (TLAS). A buffer counts once, by the first of its usages in that order.
 * Freed memory leaves the count when the GPU is done with it. If 0 grows while 1 to 8 and 13 do not, the growth is
 * memory those kinds do not count (drawables, pipelines, the driver's own).
 * 13 render targets (what a pass draws into); 1 counts the textures besides them.
 * On every backend but the web: 14 vertices of meshes without a skin that take 96 bytes instead of 40, as a colour is
 * outside 0..1 or a normal longer than 1; near 0 is right. It looks at every model and node: for a readout.
 * On every backend, for setSceneHiddenResidency: 9 MiB of hidden nodes' geometry given back so far, 10 MiB uploaded
 * again when they showed, 11 nodes uploaded again last frame (thrash: 10 climbing while 11 is often above 0).
 * On every backend but the web, the static meshes' acceleration structures (setBlasCompactionBudget; 7 has the skinned
 * ones' too): 15 all of them, 16 the compacted ones among them, 17 what those took before, 18 how many (not MiB) wait.
 */
export function getGpuMemoryMb(what: number): number { return bloom_get_device_metric(20 + what); }

/**
 * The highest getGpuMemoryMb(what) has been since launch, in MiB, for what = 1 to 8 and 13; -1 for others and on backends that
 * don't count. It is looked at once a frame and before each mesh and picture an import uploads, so it also shows
 * what a game held while it loaded, before its first frame.
 */
export function getGpuMemoryHighestMb(what: number): number { return bloom_get_device_metric(40 + what); }

/**
 * Model and node geometry held on the CPU in MiB, including cached skin copies for rays. It looks at every
 * model and node: for a readout, not for every frame. Call it after initWindow; -1 on the web and on a watch.
 */
export function getCpuGeometryMb(): number { return bloom_get_device_metric(32); }

/** The hardware model: "iPad14,5", "iPhone16,1", "AppleTV14,1" (hw.machine), "MacBookPro18,2" (hw.model); "" unknown. */
export function getDeviceModel(): string { return bloom_get_device_model(); }

/**
 * Time one frame in `n` on the GPU (0 off, the default). That frame waits for the GPU to go idle before it submits
 * and for its own work to finish after, so the time is its GPU work alone, not the display's interval. Only that frame
 * is serialised: with vsync and any headroom it still makes its deadline. Read the result with `getGpuFrameMs`.
 */
export function setGpuFrameSampling(n: number): void { bloom_set_gpu_frame_sampling(n); }

/**
 * As setGpuFrameSampling, but the sampled frame does not wait for the frames before it, only for its own work: one
 * stall instead of two on a GPU that is behind (on an A12Z about 100 ms became one frame). With headroom the time is
 * the same; behind, it includes the queue, so take the smaller of it and the frame's wall time.
 */
export function setGpuFrameSamplingLight(n: number): void { bloom_set_gpu_frame_sampling(-n); }

/** The last sampled GPU frame time in ms (0 before the first sample). */
export function getGpuFrameMs(): number { return bloom_get_gpu_frame_ms(0); }

/** How many GPU frame samples have been taken (compare to see a new one). */
export function getGpuFrameSamples(): number { return bloom_get_gpu_frame_ms(1); }

/**
 * Hold each frame to at least 1/fps under vsync as well (0 off, the default: the display's own rate). A 120 Hz
 * (ProMotion) display then shows a 60 fps game on every second refresh, evenly, instead of spending twice the GPU.
 */
export function setFramePacing(fps: number): void { bloom_set_frame_pacing(fps); }

/**
 * The drawable's linear share of the display's pixels (0.4..1; 1 the default, the display's own). On a dense display
 * (an iPad's 5.6 million pixels) a smaller drawable, scaled to the screen by the system, makes every pass at the
 * surface's size cost that much less: the temporal upscale, the composite, the 2D overlay. getScreenWidth/Height, the
 * safe area, touches and getDisplayScale follow from the next frame. iOS, iPadOS and tvOS; ignored elsewhere.
 * Call it before initWindow: the first drawable and render targets then have that size at once. Called later it counts
 * from the next frame, and a game that loads before its first frame holds full-size targets (4K on a TV) until then.
 */
export function setSurfaceScale(scale: number): void { bloom_set_surface_scale(scale); }

// ---- download packs (opt-in) ----
declare function bloom_asset_pack_declare(id: string, prefixes: string, bytes: number): number;
declare function bloom_asset_pack_request(id: string): number;
declare function bloom_asset_pack_status(id: string, what: number): number;
declare function bloom_asset_pack_simulate(spec: string): number;

/** States of a download pack. */
export const PackState = { ABSENT: 0, DOWNLOADING: 1, READY: 2, FAILED: 3 } as const;
/** Why a pack failed (or, while it is downloading, NETWORK: paused, waiting for a connection). */
export const PackError = { NONE: 0, NETWORK: 1, SPACE: 2, NOT_FOUND: 3, OTHER: 4, UNSUPPORTED: 5 } as const;

/**
 * Declare a download pack: assets that are not in the app bundle but arrive after install (iOS / tvOS 26+: Apple-hosted
 * Background Assets, the app built with its downloader extension; see the engine's app_services/asset_packs.rs).
 * `prefixes`: the comma-separated asset paths it holds ("assets/town/,assets/x.glb"); `bytes`: its size. Returns its
 * state: READY when it is already on the device, and at once on platforms that keep every asset in the app (desktop).
 * While a pack is not READY its files are not there: fileExists is false and loadModel gives handle 0. Ask before
 * loading from it.
 */
export function assetPackDeclare(id: string, prefixes: string, bytes: number): number { return bloom_asset_pack_declare(id, prefixes, bytes); }
/** Start, or after a failure resume, a pack's download. Returns its state. */
export function assetPackRequest(id: string): number { return bloom_asset_pack_request(id); }
export function assetPackState(id: string): number { return bloom_asset_pack_status(id, 0); }
/** 0..1 of the pack's download. */
export function assetPackProgress(id: string): number { return bloom_asset_pack_status(id, 1); }
/** A PackError value. */
export function assetPackError(id: string): number { return bloom_asset_pack_status(id, 2); }
/** The pack's size in bytes (the download's, once the system has said). */
export function assetPackBytes(id: string): number { return bloom_asset_pack_status(id, 3); }
/**
 * Simulate download packs on any platform (tests, desktop runs), before declaring them: the files are local but hidden
 * until a pack's simulated download ends. spec: comma-separated "rate=<MB/s>", "fail=net@<fraction>" or "fail=space"
 * (the first attempt fails), "state=<file>" (progress kept there: a killed run resumes), "reset".
 */
export function assetPackSimulate(spec: string): boolean { return bloom_asset_pack_simulate(spec) !== 0; }
