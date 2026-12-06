package com.vitslam.camstream

import java.io.BufferedReader
import java.io.InputStreamReader
import java.io.OutputStream
import java.net.Inet4Address
import java.net.InetSocketAddress
import java.net.NetworkInterface
import java.net.ServerSocket
import java.net.Socket
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * Lightweight HTTP MJPEG + snapshot server compatible with OpenCV VideoCapture and web browsers.
 * Routes:
 *   GET /video (or /mjpegfeed, /videofeed) -> multipart/x-mixed-replace; boundary=frame
 *   GET /shot.jpg -> single JPEG frame
 *   GET / -> live browser preview page
 */
class MjpegServer(private val port: Int = 8080) {

    private val running = AtomicBoolean(false)
    private var serverSocket: ServerSocket? = null
    private val acceptExecutor = Executors.newSingleThreadExecutor()
    private val clientExecutor = Executors.newCachedThreadPool()

    private val frameLock = Object()
    @Volatile
    private var latestJpeg: ByteArray? = null
    @Volatile
    private var frameSeq: Long = 0L

    private val clientCount = AtomicInteger(0)
    private val activeSockets = CopyOnWriteArrayList<Socket>()

    val connectedClients: Int
        get() = clientCount.get()

    val isRunning: Boolean
        get() = running.get()

    fun start() {
        if (!running.compareAndSet(false, true)) return
        acceptExecutor.execute {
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
    }

    fun updateFrame(jpegBytes: ByteArray) {
        synchronized(frameLock) {
            latestJpeg = jpegBytes
            frameSeq++
            frameLock.notifyAll()
        }
    }

    private fun handleClient(socket: Socket) {
        activeSockets.add(socket)
        try {
            socket.tcpNoDelay = true
            socket.soTimeout = 5000
            val reader = BufferedReader(InputStreamReader(socket.getInputStream()))
            val reqLine = reader.readLine() ?: return
            while (true) {
                val hdr = reader.readLine() ?: break
                if (hdr.isEmpty()) break
            }
            val path = reqLine.split(" ").getOrNull(1)?.substringBefore("?") ?: "/"
            val out = socket.getOutputStream()

            when (path) {
                "/video", "/mjpegfeed", "/videofeed" -> streamMjpeg(socket, out)
                "/shot.jpg" -> sendSingleJpeg(out)
                else -> sendHtmlLanding(out)
            }
        } catch (_: Exception) {
            // Client disconnected normally
        } finally {
            activeSockets.remove(socket)
            try {
                socket.close()
            } catch (_: Exception) {
            }
        }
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
                var bytes: ByteArray? = null
                synchronized(frameLock) {
                    while (running.get() && frameSeq == lastSentSeq) {
                        frameLock.wait(1000L)
                    }
                    if (!running.get()) return
                    bytes = latestJpeg
                    lastSentSeq = frameSeq
                }
                val frame = bytes ?: continue
                val partHdr = (
                    "--frame\r\n" +
                        "Content-Type: image/jpeg\r\n" +
                        "Content-Length: ${frame.size}\r\n\r\n"
                    ).toByteArray(Charsets.US_ASCII)
                out.write(partHdr)
                out.write(frame)
                out.write("\r\n".toByteArray(Charsets.US_ASCII))
                out.flush()
            }
        } finally {
            clientCount.decrementAndGet()
        }
    }

    private fun sendSingleJpeg(out: OutputStream) {
        val bytes = latestJpeg
        if (bytes == null) {
            out.write("HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\n\r\n".toByteArray())
            out.flush()
            return
        }
        val hdr = (
            "HTTP/1.1 200 OK\r\n" +
                "Content-Type: image/jpeg\r\n" +
                "Content-Length: ${bytes.size}\r\n" +
                "Connection: close\r\n\r\n"
            ).toByteArray(Charsets.US_ASCII)
        out.write(hdr)
        out.write(bytes)
        out.flush()
    }

    private fun sendHtmlLanding(out: OutputStream) {
        val html = (
            "<!DOCTYPE html><html><body style='background:#111;color:#eee;font-family:sans-serif;text-align:center'>" +
                "<h3>ViT SLAM Camera Stream</h3>" +
                "<p>Stream URL: <code>/video</code></p>" +
                "<img src='/video' style='max-width:95vw;border:1px solid #333'/>" +
                "</body></html>"
            ).toByteArray(Charsets.UTF_8)
        val hdr = (
            "HTTP/1.1 200 OK\r\n" +
                "Content-Type: text/html; charset=utf-8\r\n" +
                "Content-Length: ${html.size}\r\n" +
                "Connection: close\r\n\r\n"
            ).toByteArray(Charsets.US_ASCII)
        out.write(hdr)
        out.write(html)
        out.flush()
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
                    val name = iface.name.lowercase()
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
    }
}
