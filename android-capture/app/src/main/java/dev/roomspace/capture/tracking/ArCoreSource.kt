package dev.roomspace.capture.tracking

import android.app.Activity
import android.content.Context
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.media.Image
import android.opengl.GLES11Ext
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import com.google.ar.core.ArCoreApk
import com.google.ar.core.Config
import com.google.ar.core.Session
import com.google.ar.core.TrackingState
import com.google.ar.core.exceptions.NotYetAvailableException
import dev.roomspace.capture.camera.Jpeg
import dev.roomspace.capture.camera.upright
import java.io.ByteArrayOutputStream
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

/**
 * Optional ARCore path (proprietary SDK, spec §6/§8.2). ARCore owns the camera, so it supplies both the
 * pose (display-oriented, OpenGL axes) and the CPU camera image. Needs a GL thread: [glView] drives it.
 */
class ArCoreSource(private val activity: Activity, private val glView: GLSurfaceView) : PoseSource, GLSurfaceView.Renderer {
    override val name = "arcore"
    private var session: Session? = null
    private var onPose: ((PoseSample) -> Unit)? = null
    var onFrame: ((Long, ByteArray) -> Unit)? = null
    private var sensorDegrees = 90
    private var lastFrameNs = 0L
    var frameIntervalNs = 66_000_000L  // ~15 FPS to the host

    companion object {
        fun isSupported(context: Context): Boolean =
            ArCoreApk.getInstance().checkAvailability(context).isSupported
    }

    override fun start(onPose: (PoseSample) -> Unit) {
        this.onPose = onPose
        val s = Session(activity)
        s.configure(Config(s).apply {
            updateMode = Config.UpdateMode.LATEST_CAMERA_IMAGE
            focusMode = Config.FocusMode.AUTO
        })
        val cm = activity.getSystemService(CameraManager::class.java)
        sensorDegrees = cm.getCameraCharacteristics(s.cameraConfig.cameraId)
            .get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
        session = s
        glView.setEGLContextClientVersion(2)
        glView.setRenderer(this)
        s.resume()
        glView.onResume()
    }

    override fun stop() {
        glView.onPause()
        session?.pause()
        session?.close()
        session = null
        onPose = null
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        val tex = IntArray(1)
        GLES20.glGenTextures(1, tex, 0)
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, tex[0])
        session?.setCameraTextureName(tex[0])
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        GLES20.glViewport(0, 0, width, height)
        @Suppress("DEPRECATION")
        session?.setDisplayGeometry(activity.windowManager.defaultDisplay.rotation, width, height)
    }

    override fun onDrawFrame(gl: GL10?) {
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT)
        val s = session ?: return
        val frame = runCatching { s.update() }.getOrNull() ?: return
        val cam = frame.camera
        val state = when (cam.trackingState) {
            TrackingState.TRACKING -> "tracking"
            TrackingState.PAUSED -> "paused"
            else -> "lost"
        }
        val pose = cam.displayOrientedPose
        onPose?.invoke(PoseSample(frame.timestamp, pose.rotationQuaternion, pose.translation, state, name))

        val listener = onFrame ?: return
        if (frame.timestamp - lastFrameNs < frameIntervalNs) return
        try {
            frame.acquireCameraImage().use { image ->
                lastFrameNs = frame.timestamp
                val jpg = nv21Jpeg(image)
                val bmp = upright(BitmapFactory.decodeByteArray(jpg, 0, jpg.size), sensorDegrees)
                listener(frame.timestamp, Jpeg.encode(bmp))
            }
        } catch (_: NotYetAvailableException) {
        }
    }
}

/** YUV_420_888 -> JPEG through NV21 and the platform YuvImage encoder. */
internal fun nv21Jpeg(image: Image): ByteArray {
    val w = image.width
    val h = image.height
    val nv21 = ByteArray(w * h * 3 / 2)
    val (yP, uP, vP) = image.planes
    var pos = 0
    for (row in 0 until h) {
        yP.buffer.position(row * yP.rowStride)
        yP.buffer.get(nv21, pos, w)
        pos += w
    }
    for (row in 0 until h / 2) {
        for (col in 0 until w / 2) {
            val vi = row * vP.rowStride + col * vP.pixelStride
            val ui = row * uP.rowStride + col * uP.pixelStride
            nv21[pos++] = vP.buffer.get(vi)
            nv21[pos++] = uP.buffer.get(ui)
        }
    }
    return ByteArrayOutputStream().also {
        YuvImage(nv21, ImageFormat.NV21, w, h, null).compressToJpeg(Rect(0, 0, w, h), 80, it)
    }.toByteArray()
}
