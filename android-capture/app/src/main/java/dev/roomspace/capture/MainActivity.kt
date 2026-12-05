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
import android.widget.RadioButton
import android.widget.RadioGroup
import android.widget.ScrollView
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
    private lateinit var selfie: RadioButton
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
        val help = TextView(this).apply {
            text = "RoomSpace Capture ${BuildConfig.VERSION_NAME}\n\n" +
                "1. On the PC run: python -m host.app --lan (Wi-Fi) or use USB with adb reverse.\n" +
                "2. Enter the PC address and the session token shown in the RoomSpace page.\n" +
                "3. Pick the camera, press Start, then 'Recenter phone view' on the PC.\n"
        }
        url = EditText(this).apply {
            hint = "ws://192.168.x.x:8765"
            inputType = InputType.TYPE_TEXT_VARIATION_URI
            setText(prefs.getString("url", "ws://127.0.0.1:8765"))
        }
        token = EditText(this).apply {
            hint = "session token from the host"
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
            setText(prefs.getString("token", ""))
        }
        selfie = RadioButton(this).apply { text = "Front camera (selfie, you face the phone)"; id = 1 }
        val back = RadioButton(this).apply { text = "Back camera (someone else films you)"; id = 2 }
        val cameraGroup = RadioGroup(this).apply {
            addView(selfie)
            addView(back)
            check(if (prefs.getBoolean("selfie", true)) 1 else 2)
        }
        // checkAvailability can be transiently UNKNOWN; treat anything but "supported" as unsupported
        val arSupported = runCatching { ArCoreSource.isSupported(this) }.getOrDefault(false)
        useArCore = CheckBox(this).apply {
            text = if (arSupported) "ARCore tracking (back camera only: adds movement parallax)"
            else "ARCore not available on this phone: orientation tracking only"
            isChecked = arSupported && !prefs.getBoolean("selfie", true)
            isEnabled = arSupported && cameraGroup.checkedRadioButtonId == 2
        }
        cameraGroup.setOnCheckedChangeListener { _, id ->
            useArCore.isEnabled = arSupported && id == 2
            if (id == 1) useArCore.isChecked = false
        }
        status = TextView(this).apply { text = "idle" }
        val start = Button(this).apply { text = "Start" }
        val stop = Button(this).apply { text = "Stop" }
        glView = GLSurfaceView(this)
        start.setOnClickListener {
            val u = url.text.toString().trim()
            if (!(u.startsWith("ws://") || u.startsWith("wss://"))) {
                status.text = "address must start with ws:// (e.g. ws://192.168.1.20:8765)"
                return@setOnClickListener
            }
            if (token.text.isBlank()) {
                status.text = "enter the session token shown on the PC"
                return@setOnClickListener
            }
            prefs.edit().putString("url", u).putString("token", token.text.toString().trim())
                .putBoolean("selfie", selfie.isChecked).apply()
            if (hasCamera()) begin() else ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.CAMERA), 1)
        }
        stop.setOnClickListener { end(); status.text = "stopped" }
        container = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(32, 48, 32, 32)
            listOf(help, url, token, cameraGroup, useArCore, start, stop, status).forEach { addView(it) }
            addView(glView, glParams())
        }
        setContentView(ScrollView(this).apply { addView(container) })
    }

    // ARCore needs a GL thread, not a visible camera preview
    private fun glParams() = LinearLayout.LayoutParams(MATCH_PARENT, 4)

    private fun hasCamera() =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (hasCamera()) begin() else status.text = "camera permission is required"
    }

    private fun orientationOnly(conn: HostConnection, front: Boolean): PoseSource {
        camera = CameraXSource(this, this).also { it.start(1280, 720, front, conn::sendFrame) }
        return RotationVectorPoseSource(getSystemService(SensorManager::class.java), front)
    }

    private fun begin() {
        end()
        val front = selfie.isChecked
        val conn = HostConnection(url.text.toString().trim(), token.text.toString().trim()) { s -> runOnUiThread { status.text = s } }
        connection = conn
        val source: PoseSource = if (useArCore.isChecked && !front) {
            // a GLSurfaceView accepts setRenderer only once, so each session gets a fresh one
            container.removeView(glView)
            glView = GLSurfaceView(this).also { container.addView(it, glParams()) }
            ArCoreSource(this, glView).also { it.onFrame = conn::sendFrame }
        } else {
            orientationOnly(conn, front)
        }
        conn.open("${Build.MANUFACTURER} ${Build.MODEL}", source.name)
        try {
            source.start(conn::sendPose)
            pose = source
        } catch (e: Exception) {
            // e.g. ARCore services missing/outdated, or no rotation sensor: keep streaming video
            status.text = "tracking failed (${e.message}); using orientation only"
            pose = runCatching { orientationOnly(conn, front).also { it.start(conn::sendPose) } }.getOrNull()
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
