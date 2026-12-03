package dev.roomspace.capture.transport

import dev.roomspace.capture.tracking.PoseSample
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString.Companion.toByteString
import org.json.JSONArray
import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.TimeUnit

/**
 * WebSocket sender for the host protocol (host/ingest). Frames are skipped instead of queued when the
 * socket backs up, so latency stays bounded (spec §8.4).
 */
class HostConnection(
    private val url: String,
    private val token: String,
    private val onStatus: (String) -> Unit,
) : WebSocketListener() {
    private val client = OkHttpClient.Builder().pingInterval(5, TimeUnit.SECONDS).build()
    private var ws: WebSocket? = null
    @Volatile var connected = false
        private set
    var skipped = 0
        private set

    fun open(device: String, poseSource: String) {
        val u = url.trimEnd('/') + "/ws/phone?token=" + token
        ws = client.newWebSocket(Request.Builder().url(u).build(), this)
        ws?.send(JSONObject().put("type", "hello").put("device", device).put("pose_source", poseSource).toString())
    }

    fun close() {
        ws?.close(1000, "bye")
        ws = null
    }

    fun sendFrame(timestampNs: Long, jpeg: ByteArray) {
        val socket = ws ?: return
        if (!connected || socket.queueSize() > MAX_QUEUE_BYTES) {
            skipped++
            return
        }
        val buf = ByteBuffer.allocate(8 + jpeg.size).order(ByteOrder.LITTLE_ENDIAN)
        buf.putLong(timestampNs).put(jpeg)
        socket.send(buf.array().toByteString())
    }

    fun sendPose(s: PoseSample) {
        if (!connected) return
        val msg = JSONObject()
            .put("type", "pose").put("t", s.timestampNs)
            .put("q", JSONArray(s.q.map { it.toDouble() }))
            .put("p", s.p?.let { p -> JSONArray(p.map { it.toDouble() }) } ?: JSONObject.NULL)
            .put("state", s.state).put("frame", s.frame)
        ws?.send(msg.toString())
    }

    override fun onOpen(webSocket: WebSocket, response: Response) {
        connected = true
        onStatus("connected")
    }

    override fun onMessage(webSocket: WebSocket, text: String) {
        val m = runCatching { JSONObject(text) }.getOrNull() ?: return
        if (m.optString("type") == "status") {
            onStatus("host: ${m.optInt("frames")} frames, tracking ${m.optString("tracking")}, skipped $skipped")
        }
    }

    override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
        connected = false
        onStatus("closed: $reason")
    }

    override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
        connected = false
        onStatus(if (response?.code == 403) "rejected: wrong session token" else "connection failed: ${t.message}")
    }

    private companion object {
        const val MAX_QUEUE_BYTES = 512 * 1024
    }
}
