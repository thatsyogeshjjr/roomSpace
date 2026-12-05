package dev.roomspace.capture.tracking

import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager

/**
 * Orientation-only fallback from the platform's fused rotation-vector sensor. Translation is never
 * estimated from the accelerometer: integrated drift grows too fast (spec §8.2).
 * GAME_ROTATION_VECTOR avoids magnetometer jumps; heading is arbitrary and fixed by host recentering.
 */
class RotationVectorPoseSource(private val sensors: SensorManager, front: Boolean = false) : PoseSource, SensorEventListener {
    // the host turns the view 180 deg for the selfie camera, which looks out of the screen
    override val name = if (front) "android_rotvec_front" else "android_rotvec"
    private var onPose: ((PoseSample) -> Unit)? = null

    override fun start(onPose: (PoseSample) -> Unit) {
        this.onPose = onPose
        val sensor = sensors.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR)
            ?: sensors.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)
            ?: error("no rotation-vector sensor on this device")
        sensors.registerListener(this, sensor, SensorManager.SENSOR_DELAY_GAME)
    }

    override fun stop() {
        sensors.unregisterListener(this)
        onPose = null
    }

    override fun onSensorChanged(event: SensorEvent) {
        val wxyz = FloatArray(4)
        SensorManager.getQuaternionFromVector(wxyz, event.values)
        // event.timestamp is elapsedRealtimeNanos-based, the same clock as CameraX frame timestamps
        onPose?.invoke(
            PoseSample(event.timestamp, floatArrayOf(wxyz[1], wxyz[2], wxyz[3], wxyz[0]), null, "tracking", name)
        )
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
}
