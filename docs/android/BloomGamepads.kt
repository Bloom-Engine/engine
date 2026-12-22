// Reference for a game's own Android shell (BloomActivity + BloomGameBridge): gamepads. Copy this
// file next to the shell's BloomGameBridge.kt (package com.bloomengine.game) and make two changes:
//
// 1. In BloomGameBridge, next to its other natives:
//
//        @JvmStatic external fun nativeOnPadConnected(deviceId: Int, vendorId: Int, triggerAxes: Boolean)
//        @JvmStatic external fun nativeOnPadLost(deviceId: Int)
//        @JvmStatic external fun nativeOnPadKey(deviceId: Int, keyCode: Int, down: Boolean): Boolean
//        @JvmStatic external fun nativeOnPadAxes(
//            deviceId: Int, x: Float, y: Float, z: Float, rz: Float, hatX: Float, hatY: Float,
//            lTrigger: Float, rTrigger: Float, brake: Float, gas: Float,
//        )
//        @JvmStatic external fun nativeOnPadsReleased()
//        @JvmStatic external fun nativeOnPadFeatures(deviceId: Int, features: Int)
//        @JvmStatic external fun nativeOnPadMotion(
//            deviceId: Int, gyroX: Float, gyroY: Float, gyroZ: Float,
//            accelX: Float, accelY: Float, accelZ: Float,
//        )
//        @JvmStatic external fun nativePadOutput(deviceId: Int): Long
//
// 2. In BloomActivity, with the native library loaded before onResume:
//
//        private val gamepads by lazy { BloomGamepads(this) }
//        override fun onResume() { super.onResume(); gamepads.start() }
//        override fun onPause() { gamepads.stop(); super.onPause() }
//        override fun dispatchKeyEvent(event: KeyEvent) =
//            gamepads.key(event) || super.dispatchKeyEvent(event)
//        override fun dispatchGenericMotionEvent(event: MotionEvent) =
//            gamepads.motion(event) || super.dispatchGenericMotionEvent(event)
//
// The two dispatch overrides must come before anything else that handles keys: Android turns a
// pad's B that nobody handled into Back, which the shell then sends to the game as Escape or which
// leaves the app.
//
// Rumble needs <uses-permission android:name="android.permission.VIBRATE" /> in the manifest and Android 8 (API 26),
// lights and motion need Android 12 (API 31). They run on a thread of their own, only between onResume and onPause.
//
// Needs an engine that has native/android/src/pads.rs: with an older one the calls throw
// UnsatisfiedLinkError. A shell with an older copy of this file goes on working, without rumble, lights and motion.
//
// The contract: docs/gamepads.md. Not compiled by the engine's CI and not yet tried with a pad: a
// reference to copy, checked by hand against the signatures in native/android/src/pads.rs.
package com.bloomengine.game

import android.annotation.TargetApi
import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.hardware.input.InputManager
import android.hardware.lights.Light
import android.hardware.lights.LightState
import android.hardware.lights.LightsManager
import android.hardware.lights.LightsRequest
import android.os.Build
import android.os.CombinedVibration
import android.os.Handler
import android.os.HandlerThread
import android.os.VibrationEffect
import android.view.InputDevice
import android.view.KeyEvent
import android.view.MotionEvent

class BloomGamepads(context: Context) : InputManager.InputDeviceListener {
    private val input = context.getSystemService(Context.INPUT_SERVICE) as InputManager
    private val known = HashSet<Int>()
    private var extras: PadExtrasThread? = null

    /** From onResume. Finds the pads that came or went while the app was away. */
    fun start() {
        extras = PadExtrasThread()
        input.registerInputDeviceListener(this, null)
        val present = input.inputDeviceIds
        known.filter { it !in present }.forEach(::onInputDeviceRemoved)
        present.forEach(::onInputDeviceAdded)
    }

    /** From onPause. A button let go from here on may never be reported, so all are released. */
    fun stop() {
        input.unregisterInputDeviceListener(this)
        extras?.stop()
        extras = null
        BloomGameBridge.nativeOnPadsReleased()
    }

    /** True when the key was a pad's and the game has it. */
    fun key(event: KeyEvent): Boolean {
        if (event.action != KeyEvent.ACTION_DOWN && event.action != KeyEvent.ACTION_UP) return false
        if (event.deviceId !in known) return false
        return BloomGameBridge.nativeOnPadKey(
            event.deviceId, event.keyCode, event.action == KeyEvent.ACTION_DOWN,
        )
    }

    /** True when the motion was a pad's sticks, triggers or d-pad. */
    fun motion(event: MotionEvent): Boolean {
        if (!event.isFromSource(InputDevice.SOURCE_JOYSTICK)) return false
        if (event.action != MotionEvent.ACTION_MOVE || event.deviceId !in known) return false
        fun axis(axis: Int) = event.getAxisValue(axis)
        BloomGameBridge.nativeOnPadAxes(
            event.deviceId,
            axis(MotionEvent.AXIS_X), axis(MotionEvent.AXIS_Y),
            axis(MotionEvent.AXIS_Z), axis(MotionEvent.AXIS_RZ),
            axis(MotionEvent.AXIS_HAT_X), axis(MotionEvent.AXIS_HAT_Y),
            axis(MotionEvent.AXIS_LTRIGGER), axis(MotionEvent.AXIS_RTRIGGER),
            axis(MotionEvent.AXIS_BRAKE), axis(MotionEvent.AXIS_GAS),
        )
        return true
    }

    override fun onInputDeviceAdded(deviceId: Int) {
        val device = input.getInputDevice(deviceId) ?: return
        // Both: some phones have a button device that calls itself a gamepad, without sticks.
        val isPad = device.supportsSource(InputDevice.SOURCE_GAMEPAD) &&
            device.supportsSource(InputDevice.SOURCE_JOYSTICK)
        if (!isPad) return
        known.add(deviceId)
        val triggerAxes = device.getMotionRange(MotionEvent.AXIS_LTRIGGER) != null ||
            device.getMotionRange(MotionEvent.AXIS_BRAKE) != null
        BloomGameBridge.nativeOnPadConnected(deviceId, device.vendorId, triggerAxes)
        extras?.add(device)
    }

    override fun onInputDeviceChanged(deviceId: Int) = onInputDeviceAdded(deviceId)

    override fun onInputDeviceRemoved(deviceId: Int) {
        if (!known.remove(deviceId)) return
        extras?.remove(deviceId)
        BloomGameBridge.nativeOnPadLost(deviceId)
    }
}

/**
 * Rumble, lights and motion, on a thread of its own: each call goes to the system's input service and may take a while.
 * Sixty times a second it asks the engine what each pad shall play and show, and does what changed.
 */
private class PadExtrasThread {
    private val thread = HandlerThread("bloom-pad-extras").apply { start() }
    private val handler = Handler(thread.looper)
    private val pads = HashMap<Int, PadExtras>() // this thread's alone
    private val tick = object : Runnable {
        override fun run() {
            for ((id, pad) in pads) pad.show(BloomGameBridge.nativePadOutput(id))
            handler.postDelayed(this, 16)
        }
    }

    init {
        handler.post(tick)
    }

    /** Also for a pad that is known already: it is taken up anew. */
    fun add(device: InputDevice) {
        handler.post {
            pads.remove(device.id)?.show(0)
            val pad = when {
                Build.VERSION.SDK_INT >= 31 -> NewPadExtras(device, handler)
                Build.VERSION.SDK_INT >= 26 -> OldPadExtras(device)
                else -> return@post
            }
            pads[device.id] = pad
            BloomGameBridge.nativeOnPadFeatures(device.id, pad.features)
        }
    }

    fun remove(deviceId: Int) {
        handler.post { pads.remove(deviceId)?.show(0) }
    }

    /** Everything ends; what the game still asks for comes back with the next start. */
    fun stop() {
        handler.removeCallbacks(tick)
        handler.post {
            handler.removeCallbacks(tick) // it may have run in between and posted itself again
            pads.values.forEach { it.show(0) }
            pads.clear()
        }
        thread.quitSafely()
    }
}

/** One pad. The numbers are the engine's: FEATURE_* in native/shared/src/pad_extras.rs. */
private abstract class PadExtras {
    abstract val features: Int
    private var shown = 0L

    /** `output`: what nativePadOutput returned; its bits are explained in native/shared/src/android_pad_extras.rs. */
    fun show(output: Long) {
        val changed = output xor shown
        shown = output
        if (changed == 0L) return
        fun bits(at: Int, count: Int) = ((output shr at) and ((1L shl count) - 1)).toInt()
        fun differs(at: Int, count: Int) = (changed shr at) and ((1L shl count) - 1) != 0L
        attempt { if (differs(0, 16)) rumble(bits(0, 8), bits(8, 8)) }
        attempt {
            if (differs(16, 29)) {
                light(
                    if (bits(40, 1) == 1) bits(16, 24) else null,
                    if (bits(44, 1) == 1) bits(41, 3) else null,
                )
            }
        }
        attempt { if (differs(45, 1)) motion(bits(45, 1) == 1) }
    }

    /** A pad that has just left may throw; the next event takes it from the list. One that fails must not keep
     * the others from ending. */
    private fun attempt(what: () -> Unit) {
        try {
            what()
        } catch (ignored: RuntimeException) {
        }
    }

    /** The motors, 0..255, until the next call. */
    abstract fun rumble(low: Int, high: Int)
    open fun light(rgb: Int?, player: Int?) {}
    open fun motion(on: Boolean) {}

    /** Goes on until it is cancelled; the system also ends it when the app's process ends. */
    @TargetApi(26)
    protected fun endless(level: Int): VibrationEffect =
        VibrationEffect.createWaveform(longArrayOf(1000), intArrayOf(level), 0)

    companion object {
        const val LIGHT = 1
        const val PLAYER_LIGHTS = 2
        const val MOTION = 8
        const val HAPTICS = 32
    }
}

/** Android 8 to 11: one vibrator. */
@TargetApi(26)
@Suppress("DEPRECATION")
private class OldPadExtras(device: InputDevice) : PadExtras() {
    private val vibrator = device.vibrator
    override val features = if (vibrator.hasVibrator()) HAPTICS else 0

    override fun rumble(low: Int, high: Int) {
        val level = maxOf(low, high)
        if (level == 0) vibrator.cancel() else vibrator.vibrate(endless(level))
    }
}

/** Android 12 and later. */
@TargetApi(31)
private class NewPadExtras(device: InputDevice, private val handler: Handler) :
    PadExtras(), SensorEventListener {
    private val id = device.id
    private val vibrators = device.vibratorManager
    private val sensors = device.sensorManager
    private val lights = device.lightsManager
    private val colour = lights.lights.firstOrNull { it.type == Light.LIGHT_TYPE_INPUT && it.hasRgbControl() }
    private val player = lights.lights.firstOrNull { it.type == Light.LIGHT_TYPE_PLAYER_ID }
    private val gyro: Sensor? = sensors.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
    private val accelerometer: Sensor? = sensors.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
    private var session: LightsManager.LightsSession? = null
    private var playerBefore: LightState? = null
    private var acceleration: FloatArray? = null

    override val features =
        (if (vibrators.vibratorIds.isNotEmpty()) HAPTICS else 0) or
            (if (colour != null) LIGHT else 0) or
            (if (player != null) PLAYER_LIGHTS else 0) or
            (if (gyro != null && accelerometer != null) MOTION else 0)

    override fun rumble(low: Int, high: Int) {
        val ids = vibrators.vibratorIds
        // The heavy motor comes first (EventHub's FF_STRONG_MAGNITUDE_CHANNEL_IDX is 0).
        val levels = if (ids.size > 1) listOf(ids[0] to low, ids[1] to high)
        else ids.map { it to maxOf(low, high) }
        val effect = CombinedVibration.startParallel()
        val playing = levels.filter { (_, level) -> level > 0 }
        playing.forEach { (motor, level) -> effect.addVibrator(motor, endless(level)) }
        if (playing.isEmpty()) vibrators.cancel() else vibrators.vibrate(effect.combine())
    }

    override fun light(rgb: Int?, player: Int?) {
        // The player lights know 1 and up only: 0 (none lit) leaves them as they were.
        val number = player?.takeIf { it > 0 }
        val request = LightsRequest.Builder()
        if (colour != null) {
            // (the alpha is a brightness; nothing asked for is dark: nobody can say what the pad showed before)
            val argb = if (rgb != null) rgb or (0xFF shl 24) else 0
            request.addLight(colour, LightState.Builder().setColor(argb).build())
        }
        if (this.player != null && number != null) {
            if (playerBefore == null) playerBefore = lights.getLightState(this.player)
            request.addLight(this.player, LightState.Builder().setPlayerId(number).build())
        } else if (this.player != null) {
            playerBefore?.let { request.addLight(this.player, it) }
            playerBefore = null
        }
        val open = session ?: lights.openSession().also { session = it }
        open.requestLights(request.build())
        if (rgb == null && number == null) {
            open.close() // turns the session's lights off
            session = null
        }
    }

    override fun motion(on: Boolean) {
        sensors.unregisterListener(this)
        acceleration = null
        if (!on) return
        sensors.registerListener(this, accelerometer, SensorManager.SENSOR_DELAY_GAME, handler)
        sensors.registerListener(this, gyro, SensorManager.SENSOR_DELAY_GAME, handler)
    }

    override fun onSensorChanged(event: SensorEvent) {
        val v = event.values
        if (event.sensor.type == Sensor.TYPE_ACCELEROMETER) {
            acceleration = v.copyOf(3)
            return
        }
        val a = acceleration ?: return
        BloomGameBridge.nativeOnPadMotion(id, v[0], v[1], v[2], a[0], a[1], a[2])
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}
}
