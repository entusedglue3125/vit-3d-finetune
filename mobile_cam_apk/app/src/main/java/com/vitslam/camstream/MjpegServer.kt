package com.vitslam.camstream

import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.InputStream
import java.io.OutputStream
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.HttpURLConnection
import java.net.Inet4Address
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.NetworkInterface
import java.net.ServerSocket
import java.net.Socket
import java.net.URL
import java.util.Locale
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * Single-port HTTP MJPEG + IMU Motion + Two-Way Remote SLAM Control Server (:8080)
 * paired with UDP auto-discovery beacon & probe responder (:8081).
 */
class MjpegServer(
    private val imu: ImuMotionStreamer,
    private val port: Int = 8080,
    private val discoveryPort: Int = 8081,
) {

    data class FrameEnvelope(
        val seq: Long,
        val jpeg: ByteArray,
        val timestampNs: Long,
        val rotDeg: Int,
        val facing: String,
        val imuSample: ImuMotionStreamer.ImuSample,
    )

    private val running = AtomicBoolean(false)
    private var serverSocket: ServerSocket? = null
    private var discoverySocket: DatagramSocket? = null

    private val acceptExecutor = Executors.newSingleThreadExecutor()
    private val clientExecutor = Executors.newCachedThreadPool()
    private val udpBeaconExecutor = Executors.newSingleThreadExecutor()
    private val udpListenExecutor = Executors.newSingleThreadExecutor()
    private val pcPushExecutor = Executors.newSingleThreadExecutor()

    private val frameLock = Object()
    @Volatile
    private var latestFrame: FrameEnvelope? = null
    @Volatile
    private var frameSeq: Long = 0L

    private val clientCount = AtomicInteger(0)
    private val activeSockets = CopyOnWriteArrayList<Socket>()

    @Volatile
    var streamEnabled: Boolean = true
    @Volatile
    var cameraFacing: String = "back"
    @Volatile
    var resolutionLabel: String = "640x480"
    @Volatile
    var cameraFps: Double = 0.0

    @Volatile
    var remoteMappingRequested: Boolean = false
    @Volatile
    var remoteCmdSeq: Long = 0L
    @Volatile
    var remoteResetSeq: Long = 0L

    @Volatile
    var pcUrl: String? = null
    @Volatile
    var pcLastSeenMs: Long = 0L
    @Volatile
    var pcMappingActive: Boolean = false
    @Volatile
    var pcKeyframes: Int = 0
    @Volatile
    var pcPoints: Int = 0
    @Volatile
    var pcStatus: String = "STANDBY"

    var onStateChanged: (() -> Unit)? = null

    val connectedClients: Int
        get() = clientCount.get()

    val isRunning: Boolean
        get() = running.get()

    val isPcLinked: Boolean
        get() = pcUrl != null && (System.currentTimeMillis() - pcLastSeenMs) < 8000L

    fun start() {
        if (!running.compareAndSet(false, true)) return
        acceptExecutor.execute { runHttpAcceptLoop() }
        udpListenExecutor.execute { runUdpDiscoveryListener() }
        udpBeaconExecutor.execute { runUdpBeaconLoop() }
    }

    private fun runHttpAcceptLoop() {
        try {
            val ss = ServerSocket().apply {
                reuseAddress = true
                bind(InetSocketAddress(port))
            }
            serverSocket = ss
            while (running.get()) {
                val client = try {
                    ss.accept()
                } catch (_: Exception) {
                    break
                }
                clientExecutor.execute { handleClient(client) }
            }
        } catch (_: Exception) {
            running.set(false)
        }
    }

    private fun runUdpBeaconLoop() {
        var sock: DatagramSocket? = null
        try {
            sock = DatagramSocket().apply { broadcast = true }
            while (running.get()) {
                val payload = buildStatusJson().toString().toByteArray(Charsets.UTF_8)
                for (bcast in getBroadcastAddresses()) {
                    try {
                        val pkt = DatagramPacket(payload, payload.size, bcast, discoveryPort)
                        sock.send(pkt)
                    } catch (_: Exception) {
                    }
                }
                Thread.sleep(1000L)
            }
        } catch (_: Exception) {
        } finally {
            try {
                sock?.close()
            } catch (_: Exception) {
            }
        }
    }

    private fun runUdpDiscoveryListener() {
        try {
            val ds = DatagramSocket(null).apply {
                reuseAddress = true
                broadcast = true
                bind(InetSocketAddress(discoveryPort))
            }
            discoverySocket = ds
            val buf = ByteArray(1024)
            while (running.get()) {
                val pkt = DatagramPacket(buf, buf.size)
                try {
                    ds.receive(pkt)
                } catch (_: Exception) {
                    break
                }
                val msg = String(pkt.data, 0, pkt.length, Charsets.UTF_8).trim()
                if (msg.startsWith("DISCOVER_VIT_SLAM")) {
                    val parts = msg.split("|")
                    val pcPort = parts.getOrNull(1)?.toIntOrNull() ?: 8500
                    val senderIp = pkt.address?.hostAddress
                    if (!senderIp.isNullOrBlank() && senderIp != "127.0.0.1") {
                        if (pcUrl == null) {
                            pcUrl = "http://$senderIp:$pcPort"
                        }
                        pcLastSeenMs = System.currentTimeMillis()
                    }
                    val reply = buildStatusJson().toString().toByteArray(Charsets.UTF_8)
                    try {
                        ds.send(DatagramPacket(reply, reply.size, pkt.address, pkt.port))
                    } catch (_: Exception) {
                    }
                }
            }
        } catch (_: Exception) {
        }
    }

    fun updateFrame(jpegBytes: ByteArray, timestampNs: Long, rotDeg: Int, facing: String) {
        val imuSnap = imu.latestSample()
        synchronized(frameLock) {
            frameSeq++
            latestFrame = FrameEnvelope(
                seq = frameSeq,
                jpeg = jpegBytes,
                timestampNs = timestampNs,
                rotDeg = rotDeg,
                facing = facing,
                imuSample = imuSnap,
            )
            frameLock.notifyAll()
        }
    }

    fun triggerRemoteMapping(enabled: Boolean) {
        remoteMappingRequested = enabled
        remoteCmdSeq++
        onStateChanged?.invoke()
        pushRemoteCommandToPc(if (enabled) "start" else "stop")
    }

    fun triggerRemoteReset() {
        remoteResetSeq++
        onStateChanged?.invoke()
        pushRemoteCommandToPc("reset")
    }

    private fun pushRemoteCommandToPc(action: String) {
        val targetBase = pcUrl ?: return
        pcPushExecutor.execute {
            try {
                val url = URL("${targetBase.trimEnd('/')}/api/remote/command")
                val conn = (url.openConnection() as HttpURLConnection).apply {
                    requestMethod = "POST"
                    connectTimeout = 1200
                    readTimeout = 1500
                    doOutput = true
                    setRequestProperty("Content-Type", "application/json")
                }
                val body = JSONObject().apply {
                    put("action", action)
                    put("cmd_seq", remoteCmdSeq)
                    put("reset_seq", remoteResetSeq)
                    put("mapping_requested", remoteMappingRequested)
                    put("source_port", port)
                }.toString().toByteArray(Charsets.UTF_8)
                conn.outputStream.use { it.write(body) }
                conn.responseCode
                conn.disconnect()
            } catch (_: Exception) {
                // ADB or unreachable firewall fallback relies on PC polling /status
            }
        }
    }

    private fun readHttpRequest(input: InputStream): Triple<String, String, ByteArray>? {
        val hdrBuf = ByteArrayOutputStream()
        var match = 0
        while (hdrBuf.size() < 16384) {
            val b = input.read()
            if (b == -1) return null
            hdrBuf.write(b)
            match = when {
                (match == 0 && b == '\r'.code) -> 1
                (match == 1 && b == '\n'.code) -> 2
                (match == 2 && b == '\r'.code) -> 3
                (match == 3 && b == '\n'.code) -> 4
                (b == '\r'.code) -> 1
                else -> 0
            }
            if (match == 4) break
        }
        if (match != 4) return null

        val headerText = hdrBuf.toString(Charsets.US_ASCII.name())
        val lines = headerText.split("\r\n")
        val reqLine = lines.firstOrNull() ?: return null
        val reqParts = reqLine.split(" ")
        val method = reqParts.getOrNull(0)?.uppercase(Locale.US) ?: "GET"
        val rawPath = reqParts.getOrNull(1) ?: "/"

        var contentLen = 0
        for (i in 1 until lines.size) {
            val ln = lines[i]
            val idx = ln.indexOf(':')
            if (idx > 0 && ln.substring(0, idx).trim().equals("Content-Length", ignoreCase = true)) {
                contentLen = ln.substring(idx + 1).trim().toIntOrNull()?.coerceIn(0, 1024 * 1024) ?: 0
            }
        }
        val body = if (contentLen > 0) {
            val arr = ByteArray(contentLen)
            var off = 0
            while (off < contentLen) {
                val n = input.read(arr, off, contentLen - off)
                if (n <= 0) break
                off += n
            }
            if (off == contentLen) arr else arr.copyOf(off)
        } else {
            ByteArray(0)
        }
        return Triple(method, rawPath, body)
    }

    private fun handleClient(socket: Socket) {
        activeSockets.add(socket)
        try {
            socket.tcpNoDelay = true
            socket.soTimeout = 5000
            val req = readHttpRequest(socket.getInputStream()) ?: return
            val method = req.first
            val rawPath = req.second
            val bodyBytes = req.third
            val path = rawPath.substringBefore("?")
            val query = rawPath.substringAfter("?", "")
            val out = socket.getOutputStream()

            when {
                path == "/video" || path == "/mjpegfeed" || path == "/videofeed" -> streamMjpeg(socket, out)
                path == "/shot.jpg" -> sendSingleJpeg(out)
                path == "/motion" -> sendMotionBatch(out, query)
                path == "/info" || path == "/status" -> sendJson(out, buildStatusJson())
                path == "/pc/link" && method == "POST" -> handlePcLink(socket, out, bodyBytes)
                path == "/pc/state" && method == "POST" -> handlePcState(socket, out, bodyBytes)
                path == "/remote/mapping" && method == "POST" -> handleRemoteMappingPost(out, bodyBytes)
                else -> sendHtmlLanding(out)
            }
        } catch (_: Exception) {
        } finally {
            activeSockets.remove(socket)
            try {
                socket.close()
            } catch (_: Exception) {
            }
        }
    }

    private fun handlePcLink(socket: Socket, out: OutputStream, bodyBytes: ByteArray) {
        val bodyText = bodyBytes.toString(Charsets.UTF_8)
        val obj = try {
            if (bodyText.isNotBlank()) JSONObject(bodyText) else JSONObject()
        } catch (_: Exception) {
            JSONObject()
        }
        val explicitUrl = obj.optString("pc_url", "").trim()
        val pcPort = obj.optInt("pc_port", 8500)
        val remoteIp = socket.inetAddress?.hostAddress
        val resolved = when {
            explicitUrl.isNotEmpty() -> explicitUrl
            !remoteIp.isNullOrBlank() -> "http://$remoteIp:$pcPort"
            else -> null
        }
        if (resolved != null) {
            pcUrl = resolved
        }
        pcLastSeenMs = System.currentTimeMillis()
        onStateChanged?.invoke()
        sendJson(out, buildStatusJson().apply { put("linked", true) })
    }

    private fun handlePcState(socket: Socket, out: OutputStream, bodyBytes: ByteArray) {
        val bodyText = bodyBytes.toString(Charsets.UTF_8)
        val obj = try {
            if (bodyText.isNotBlank()) JSONObject(bodyText) else JSONObject()
        } catch (_: Exception) {
            JSONObject()
        }
        if (obj.has("mapping_active")) {
            val active = obj.optBoolean("mapping_active", false)
            pcMappingActive = active
            if (obj.optBoolean("sync_toggle", false)) {
                remoteMappingRequested = active
            }
        }
        if (obj.has("keyframes")) pcKeyframes = obj.optInt("keyframes", pcKeyframes)
        if (obj.has("points")) pcPoints = obj.optInt("points", pcPoints)
        if (obj.has("status")) pcStatus = obj.optString("status", pcStatus)
        if (obj.has("pc_url")) {
            val u = obj.optString("pc_url", "").trim()
            if (u.isNotEmpty()) pcUrl = u
        } else if (pcUrl == null) {
            socket.inetAddress?.hostAddress?.let { ip ->
                pcUrl = "http://$ip:8500"
            }
        }
        pcLastSeenMs = System.currentTimeMillis()
        onStateChanged?.invoke()
        sendJson(out, buildStatusJson().apply { put("ok", true) })
    }

    private fun handleRemoteMappingPost(out: OutputStream, bodyBytes: ByteArray) {
        val bodyText = bodyBytes.toString(Charsets.UTF_8)
        val obj = try {
            if (bodyText.isNotBlank()) JSONObject(bodyText) else JSONObject()
        } catch (_: Exception) {
            JSONObject()
        }
        if (obj.has("enabled")) {
            triggerRemoteMapping(obj.optBoolean("enabled", false))
        } else if (obj.optBoolean("reset", false)) {
            triggerRemoteReset()
        } else {
            triggerRemoteMapping(!remoteMappingRequested)
        }
        sendJson(out, buildStatusJson())
    }

    private fun streamMjpeg(socket: Socket, out: OutputStream) {
        socket.soTimeout = 0
        val header = (
            "HTTP/1.1 200 OK\r\n" +
                "Content-Type: multipart/x-mixed-replace; boundary=frame\r\n" +
                "Cache-Control: no-cache, no-store, must-revalidate\r\n" +
                "Pragma: no-cache\r\n" +
                "Connection: close\r\n\r\n"
            ).toByteArray(Charsets.US_ASCII)
        out.write(header)
        out.flush()

        clientCount.incrementAndGet()
        try {
            var lastSentSeq = -1L
            while (running.get() && !socket.isClosed) {
                val frame: FrameEnvelope?
                synchronized(frameLock) {
                    while (running.get() && (latestFrame == null || frameSeq == lastSentSeq)) {
                        frameLock.wait(1000L)
                    }
                    if (!running.get()) return
                    frame = latestFrame
                    lastSentSeq = frameSeq
                }
                val env = frame ?: continue
                val s = env.imuSample
                val partHdr = StringBuilder()
                    .append("--frame\r\n")
                    .append("Content-Type: image/jpeg\r\n")
                    .append("Content-Length: ").append(env.jpeg.size).append("\r\n")
                    .append("X-Frame-Seq: ").append(env.seq).append("\r\n")
                    .append("X-Timestamp-Ns: ").append(env.timestampNs).append("\r\n")
                    .append("X-Rot-Deg: ").append(env.rotDeg).append("\r\n")
                    .append("X-Facing: ").append(env.facing).append("\r\n")
                    .append(
                        String.format(
                            Locale.US,
                            "X-IMU-Quat: %.6f,%.6f,%.6f,%.6f\r\n",
                            s.qx, s.qy, s.qz, s.qw
                        )
                    )
                    .append(
                        String.format(
                            Locale.US,
                            "X-IMU-Gyro: %.5f,%.5f,%.5f\r\n",
                            s.gx, s.gy, s.gz
                        )
                    )
                    .append(
                        String.format(
                            Locale.US,
                            "X-IMU-Accel: %.4f,%.4f,%.4f\r\n",
                            s.ax, s.ay, s.az
                        )
                    )
                    .append(
                        String.format(
                            Locale.US,
                            "X-IMU-Gravity: %.4f,%.4f,%.4f\r\n",
                            s.grx, s.gry, s.grz
                        )
                    )
                    .append("\r\n")
                    .toString()
                    .toByteArray(Charsets.US_ASCII)
                out.write(partHdr)
                out.write(env.jpeg)
                out.write("\r\n".toByteArray(Charsets.US_ASCII))
                out.flush()
            }
        } finally {
            clientCount.decrementAndGet()
        }
    }

    private fun sendMotionBatch(out: OutputStream, query: String) {
        val sinceParam = query.split("&")
            .firstOrNull { it.startsWith("since=") }
            ?.substringAfter("=")
            ?.toLongOrNull() ?: 0L
        val samples = imu.getSamplesSince(sinceParam, 256)
        val arr = StringBuilder("[")
        for (i in samples.indices) {
            if (i > 0) arr.append(",")
            arr.append(samples[i].toJsonArrayString())
        }
        arr.append("]")
        val payload = (
            "{\"imu_available\":${imu.isAvailable}," +
                "\"imu_hz\":${String.format(Locale.US, "%.1f", imu.currentHz)}," +
                "\"latest_seq\":${imu.latestSeq()}," +
                "\"samples\":$arr}"
            ).toByteArray(Charsets.UTF_8)
        sendRawHttp(out, "200 OK", "application/json; charset=utf-8", payload)
    }

    private fun sendSingleJpeg(out: OutputStream) {
        val bytes = latestFrame?.jpeg
        if (bytes == null) {
            out.write("HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\n\r\n".toByteArray())
            out.flush()
            return
        }
        sendRawHttp(out, "200 OK", "image/jpeg", bytes)
    }

    private fun sendJson(out: OutputStream, obj: JSONObject) {
        sendRawHttp(out, "200 OK", "application/json; charset=utf-8", obj.toString().toByteArray(Charsets.UTF_8))
    }

    private fun sendHtmlLanding(out: OutputStream) {
        val html = (
            "<!DOCTYPE html><html><body style='background:#0d1117;color:#e6edf3;font-family:sans-serif;text-align:center'>" +
                "<h3>ViT SLAM Cam v2.0</h3>" +
                "<p>Video: <code>/video</code> | Motion IMU: <code>/motion</code> | Status: <code>/status</code></p>" +
                "<img src='/video' style='max-width:95vw;border:1px solid #30363d'/>" +
                "</body></html>"
            ).toByteArray(Charsets.UTF_8)
        sendRawHttp(out, "200 OK", "text/html; charset=utf-8", html)
    }

    private fun sendRawHttp(out: OutputStream, status: String, contentType: String, body: ByteArray) {
        val hdr = (
            "HTTP/1.1 $status\r\n" +
                "Content-Type: $contentType\r\n" +
                "Content-Length: ${body.size}\r\n" +
                "Cache-Control: no-cache\r\n" +
                "Access-Control-Allow-Origin: *\r\n" +
                "Connection: close\r\n\r\n"
            ).toByteArray(Charsets.US_ASCII)
        out.write(hdr)
        out.write(body)
        out.flush()
    }

    private fun buildStatusJson(): JSONObject {
        val ipsArr = JSONArray()
        for (ip in getLocalIpv4Addresses()) ipsArr.put(ip)
        val s = imu.latestSample()
        return JSONObject().apply {
            put("app", "vit-slam-cam")
            put("version", "2.0")
            put("port", port)
            put("ips", ipsArr)
            put("stream_enabled", streamEnabled)
            put("camera_facing", cameraFacing)
            put("resolution", resolutionLabel)
            put("fps", cameraFps)
            put("clients", connectedClients)
            put("imu_available", imu.isAvailable)
            put("imu_hz", imu.currentHz.toDouble())
            put("imu_latest_seq", imu.latestSeq())
            put("imu_quat", JSONArray(listOf(s.qx.toDouble(), s.qy.toDouble(), s.qz.toDouble(), s.qw.toDouble())))
            put("imu_gyro", JSONArray(listOf(s.gx.toDouble(), s.gy.toDouble(), s.gz.toDouble())))
            put("remote_mapping_requested", remoteMappingRequested)
            put("remote_cmd_seq", remoteCmdSeq)
            put("remote_reset_seq", remoteResetSeq)
            put("pc_linked", isPcLinked)
            put("pc_url", pcUrl ?: "")
            put("pc_mapping_active", pcMappingActive)
            put("pc_kfs", pcKeyframes)
            put("pc_points", pcPoints)
            put("pc_status", pcStatus)
        }
    }

    fun stop() {
        running.set(false)
        synchronized(frameLock) {
            frameLock.notifyAll()
        }
        try {
            serverSocket?.close()
        } catch (_: Exception) {
        }
        serverSocket = null
        try {
            discoverySocket?.close()
        } catch (_: Exception) {
        }
        discoverySocket = null
        for (s in activeSockets) {
            try {
                s.close()
            } catch (_: Exception) {
            }
        }
        activeSockets.clear()
    }

    companion object {
        fun getLocalIpv4Addresses(): List<String> {
            val preferred = mutableListOf<String>()
            val others = mutableListOf<String>()
            try {
                val ifaces = NetworkInterface.getNetworkInterfaces() ?: return listOf("127.0.0.1")
                for (iface in ifaces) {
                    if (!iface.isUp || iface.isLoopback) continue
                    val name = iface.name.lowercase(Locale.US)
                    for (addr in iface.inetAddresses) {
                        if (addr is Inet4Address && !addr.isLoopbackAddress) {
                            val ip = addr.hostAddress ?: continue
                            if (name.startsWith("wlan") || name.startsWith("ap") || ip.startsWith("192.168.")) {
                                preferred.add(ip)
                            } else {
                                others.add(ip)
                            }
                        }
                    }
                }
            } catch (_: Exception) {
            }
            val result = preferred + others
            return if (result.isNotEmpty()) result else listOf("127.0.0.1")
        }

        fun getBroadcastAddresses(): List<InetAddress> {
            val out = LinkedHashSet<InetAddress>()
            try {
                val ifaces = NetworkInterface.getNetworkInterfaces()
                while (ifaces != null && ifaces.hasMoreElements()) {
                    val iface = ifaces.nextElement()
                    if (!iface.isUp || iface.isLoopback) continue
                    for (ifAddr in iface.interfaceAddresses) {
                        val bcast = ifAddr.broadcast
                        if (bcast != null) out.add(bcast)
                    }
                }
            } catch (_: Exception) {
            }
            try {
                out.add(InetAddress.getByName("255.255.255.255"))
            } catch (_: Exception) {
            }
            return out.toList()
        }
    }
}
