package dev.roomspace.capture

import android.Manifest
import android.content.pm.PackageManager
import android.hardware.SensorManager
import android.opengl.GLSurfaceView
import android.os.Build
import android.os.Bundle
import android.text.InputType
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import dev.roomspace.capture.camera.CameraXSource
import dev.roomspace.capture.tracking.ArCoreSource
import dev.roomspace.capture.tracking.PoseSource
import dev.roomspace.capture.tracking.RotationVectorPoseSource
import dev.roomspace.capture.transport.HostConnection

/**
 * Camera + pose sender. Enter the host URL (ws://127.0.0.1:8765 with `adb reverse tcp:8765 tcp:8765`, or
 * ws://<pc-ip>:8765 when the host runs with --lan) and the session token printed by the host.
 */
class MainActivity : AppCompatActivity() {
    private lateinit var url: EditText
    private lateinit var token: EditText
    private lateinit var useArCore: CheckBox
    private lateinit var status: TextView
    private lateinit var glView: GLSurfaceView
    private lateinit var container: LinearLayout
    private var connection: HostConnection? = null
    private var pose: PoseSource? = null
    private var camera: CameraXSource? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val prefs = getPreferences(MODE_PRIVATE)
        url = EditText(this).apply { hint = "ws://127.0.0.1:8765"; setText(prefs.getString("url", "ws://127.0.0.1:8765")) }
        token = EditText(this).apply {
            hint = "session token from the host"
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
        }
        val arSupported = ArCoreSource.isSupported(this)
        useArCore = CheckBox(this).apply {
            text = if (arSupported) "Use ARCore tracking (rotation + translation)" else "ARCore not supported: orientation only"
            isChecked = arSupported
            isEnabled = arSupported
        }
        status = TextView(this).apply { text = "idle" }
        val start = Button(this).apply { text = "Start" }
        val stop = Button(this).apply { text = "Stop" }
        glView = GLSurfaceView(this)
        start.setOnClickListener {
            prefs.edit().putString("url", url.text.toString()).apply()
            if (hasCamera()) begin() else ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.CAMERA), 1)
        }
        stop.setOnClickListener { end() }
        container = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(32, 48, 32, 32)
            listOf(url, token, useArCore, start, stop, status).forEach { addView(it) }
            addView(glView, glParams())
        }
        setContentView(container)
    }

    // ARCore needs a GL thread, not a visible camera preview
    private fun glParams() = LinearLayout.LayoutParams(MATCH_PARENT, 4)

    private fun hasCamera() =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (hasCamera()) begin() else status.text = "camera permission is required"
    }

    private fun begin() {
        end()
        val conn = HostConnection(url.text.toString(), token.text.toString().trim()) { s -> runOnUiThread { status.text = s } }
        connection = conn
        val source: PoseSource = if (useArCore.isChecked) {
            // a GLSurfaceView accepts setRenderer only once, so each session gets a fresh one
            container.removeView(glView)
            glView = GLSurfaceView(this).also { container.addView(it, glParams()) }
            ArCoreSource(this, glView).also { it.onFrame = conn::sendFrame }
        } else {
            camera = CameraXSource(this, this).also { it.start(1280, 720, conn::sendFrame) }
            RotationVectorPoseSource(getSystemService(SensorManager::class.java))
        }
        conn.open("${Build.MANUFACTURER} ${Build.MODEL}", source.name)
        try {
            source.start(conn::sendPose)
            pose = source
        } catch (e: Exception) {
            status.text = "tracking failed (${e.message}); falling back to orientation only"
            camera = CameraXSource(this, this).also { it.start(1280, 720, conn::sendFrame) }
            pose = RotationVectorPoseSource(getSystemService(SensorManager::class.java)).also { it.start(conn::sendPose) }
        }
    }

    private fun end() {
        pose?.stop()
        camera?.stop()
        connection?.close()
        pose = null
        camera = null
        connection = null
    }

    override fun onPause() {
        super.onPause()
        end()
        status.text = "stopped (app in background)"
    }
}
