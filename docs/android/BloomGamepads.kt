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
// Needs an engine that has native/android/src/pads.rs: with an older one the calls throw
// UnsatisfiedLinkError.
//
// The contract: docs/gamepads.md. Not compiled by the engine's CI and not yet tried with a pad: a
// reference to copy, checked by hand against the signatures in native/android/src/pads.rs.
package com.bloomengine.game

import android.content.Context
import android.hardware.input.InputManager
import android.view.InputDevice
import android.view.KeyEvent
import android.view.MotionEvent

class BloomGamepads(context: Context) : InputManager.InputDeviceListener {
    private val input = context.getSystemService(Context.INPUT_SERVICE) as InputManager
    private val known = HashSet<Int>()

    /** From onResume. Finds the pads that came or went while the app was away. */
    fun start() {
        input.registerInputDeviceListener(this, null)
        val present = input.inputDeviceIds
        known.filter { it !in present }.forEach(::onInputDeviceRemoved)
        present.forEach(::onInputDeviceAdded)
    }

    /** From onPause. A button let go from here on may never be reported, so all are released. */
    fun stop() {
        input.unregisterInputDeviceListener(this)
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
    }

    override fun onInputDeviceChanged(deviceId: Int) = onInputDeviceAdded(deviceId)

    override fun onInputDeviceRemoved(deviceId: Int) {
        if (known.remove(deviceId)) BloomGameBridge.nativeOnPadLost(deviceId)
    }
}
