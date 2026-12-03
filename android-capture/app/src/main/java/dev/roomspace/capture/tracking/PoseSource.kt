package dev.roomspace.capture.tracking

/** One pose sample in the sender's coordinate frame (see host/ingest protocol). */
data class PoseSample(
    val timestampNs: Long,
    val q: FloatArray,          // x, y, z, w
    val p: FloatArray?,         // metres, null when the source has no translation
    val state: String,          // tracking | paused | lost
    val frame: String,          // arcore | android_rotvec
)

/** Adapter boundary so the app does not depend on a single tracking SDK (spec §8.2). */
interface PoseSource {
    val name: String
    fun start(onPose: (PoseSample) -> Unit)
    fun stop()
}
