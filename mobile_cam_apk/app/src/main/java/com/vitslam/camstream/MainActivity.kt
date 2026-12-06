package com.vitslam.camstream

import android.Manifest
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Matrix
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Size
import android.view.WindowManager
import android.widget.Button
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import java.io.ByteArrayOutputStream
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var statusBadge: TextView
    private lateinit var pcLinkBadge: TextView
    private lateinit var urlText: TextView
    private lateinit var infoText: TextView
    private lateinit var btnRemoteMap: Button
    private lateinit var btnRemoteReset: Button
    private lateinit var btnToggleStream: Button
    private lateinit var btnSwitchCam: Button
    private lateinit var btnResolution: Button

    private lateinit var imuStreamer: ImuMotionStreamer
    private lateinit var server: MjpegServer
    private lateinit var cameraExecutor: ExecutorService
    private val uiHandler = Handler(Looper.getMainLooper())

    private var useBackCamera = true
    private var highRes = false
    private var streamEnabled = true

    @Volatile
    private var framesSinceTick = 0
    @Volatile
    private var currentFps = 0.0
    @Volatile
    private var lastFrameDims = "640x480"

    private val permLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            startCameraAndServer()
        } else {
            statusBadge.text = "Camera permission required"
        }
    }

    private val uiTicker = object : Runnable {
        override fun run() {
            currentFps = framesSinceTick * 2.0
            framesSinceTick = 0
            server.cameraFps = currentFps
            refreshUiLabels()
            uiHandler.postDelayed(this, 500L)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        setContentView(R.layout.activity_main)

        previewView = findViewById(R.id.previewView)
        statusBadge = findViewById(R.id.statusBadge)
        pcLinkBadge = findViewById(R.id.pcLinkBadge)
        urlText = findViewById(R.id.urlText)
        infoText = findViewById(R.id.infoText)
        btnRemoteMap = findViewById(R.id.btnRemoteMap)
        btnRemoteReset = findViewById(R.id.btnRemoteReset)
        btnToggleStream = findViewById(R.id.btnToggleStream)
        btnSwitchCam = findViewById(R.id.btnSwitchCam)
        btnResolution = findViewById(R.id.btnResolution)

        imuStreamer = ImuMotionStreamer(this)
        server = MjpegServer(imuStreamer, PORT)
        server.onStateChanged = {
            runOnUiThread { refreshUiLabels() }
        }
        cameraExecutor = Executors.newSingleThreadExecutor()

        btnRemoteMap.setOnClickListener {
            val next = !server.remoteMappingRequested
            server.triggerRemoteMapping(next)
            refreshUiLabels()
        }

        btnRemoteReset.setOnClickListener {
            server.triggerRemoteReset()
            refreshUiLabels()
        }

        btnToggleStream.setOnClickListener {
            streamEnabled = !streamEnabled
            server.streamEnabled = streamEnabled
            if (streamEnabled) {
                server.start()
                btnToggleStream.text = "Stop Stream"
            } else {
                server.stop()
                btnToggleStream.text = "Start Stream"
            }
            refreshUiLabels()
        }

        btnSwitchCam.setOnClickListener {
            useBackCamera = !useBackCamera
            server.cameraFacing = if (useBackCamera) "back" else "front"
            btnSwitchCam.text = if (useBackCamera) "Back Cam" else "Front Cam"
            bindCamera()
        }

        btnResolution.setOnClickListener {
            highRes = !highRes
            btnResolution.text = if (highRes) "720p" else "480p"
            bindCamera()
        }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        ) {
            startCameraAndServer()
        } else {
            permLauncher.launch(Manifest.permission.CAMERA)
        }
        uiHandler.postDelayed(uiTicker, 500L)
    }

    private fun startCameraAndServer() {
        imuStreamer.start()
        if (streamEnabled) server.start()
        bindCamera()
        refreshUiLabels()
    }

    private fun bindCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            val provider = providerFuture.get()
            val targetSize = if (highRes) Size(1280, 720) else Size(640, 480)

            val preview = Preview.Builder()
                .build()
                .also { it.setSurfaceProvider(previewView.surfaceProvider) }

            @Suppress("DEPRECATION")
            val analysis = ImageAnalysis.Builder()
                .setTargetResolution(targetSize)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()

            analysis.setAnalyzer(cameraExecutor) { image ->
                processFrame(image)
            }

            val selector = if (useBackCamera) {
                CameraSelector.DEFAULT_BACK_CAMERA
            } else {
                CameraSelector.DEFAULT_FRONT_CAMERA
            }

            try {
                provider.unbindAll()
                provider.bindToLifecycle(this, selector, preview, analysis)
            } catch (e: Exception) {
                runOnUiThread { statusBadge.text = "Camera bind error: ${e.message}" }
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun processFrame(image: ImageProxy) {
        try {
            if (!streamEnabled || !server.isRunning) return
            val tsNs = image.imageInfo.timestamp
            val rotDeg = image.imageInfo.rotationDegrees
            val rawBmp = image.toBitmap()
            val upright = if (rotDeg != 0) {
                val m = Matrix().apply { postRotate(rotDeg.toFloat()) }
                val rotated = Bitmap.createBitmap(rawBmp, 0, 0, rawBmp.width, rawBmp.height, m, false)
                rawBmp.recycle()
                rotated
            } else {
                rawBmp
            }
            val dims = "${upright.width}x${upright.height}"
            lastFrameDims = dims
            server.resolutionLabel = dims
            val baos = ByteArrayOutputStream(32 * 1024)
            upright.compress(Bitmap.CompressFormat.JPEG, JPEG_QUALITY, baos)
            upright.recycle()
            server.updateFrame(
                jpegBytes = baos.toByteArray(),
                timestampNs = tsNs,
                rotDeg = rotDeg,
                facing = if (useBackCamera) "back" else "front",
            )
            framesSinceTick++
        } finally {
            image.close()
        }
    }

    private fun refreshUiLabels() {
        val ips = MjpegServer.getLocalIpv4Addresses()
        val primaryIp = ips.firstOrNull() ?: "127.0.0.1"
        urlText.text = ips.joinToString("\n") { "http://$it:$PORT/video" }
        statusBadge.text = if (streamEnabled && server.isRunning) {
            "LIVE  http://$primaryIp:$PORT/video"
        } else {
            "PAUSED"
        }

        val imuRate = String.format(Locale.US, "%.0f", imuStreamer.currentHz)
        val imuTag = if (imuStreamer.isAvailable) "IMU $imuRate Hz" else "No IMU"
        infoText.text = String.format(
            Locale.US,
            "Clients: %d | %s | %.1f FPS | %s",
            server.connectedClients,
            lastFrameDims,
            currentFps,
            imuTag,
        )

        val linked = server.isPcLinked
        val mappingActive = server.pcMappingActive
        pcLinkBadge.text = if (linked) {
            val mapStr = if (mappingActive) "MAPPING ${server.pcStatus}" else "STANDBY"
            "PC Linked | $mapStr | KFs: ${server.pcKeyframes} | Pts: ${server.pcPoints} | $imuTag"
        } else {
            "PC Studio: Auto-discovering (UDP/ADB) | $imuTag"
        }
        pcLinkBadge.setTextColor(
            Color.parseColor(
                when {
                    mappingActive -> "#34D399"
                    linked -> "#2DD4BF"
                    else -> "#E2E8F0"
                }
            )
        )

        val mapOn = server.remoteMappingRequested
        btnRemoteMap.text = if (mapOn) "Remote Mapping: ON" else "Remote Mapping: OFF"
        btnRemoteMap.backgroundTintList = ColorStateList.valueOf(
            Color.parseColor(if (mapOn) "#0F766E" else "#1E293B")
        )
    }

    override fun onDestroy() {
        super.onDestroy()
        uiHandler.removeCallbacks(uiTicker)
        imuStreamer.stop()
        server.stop()
        cameraExecutor.shutdown()
    }

    companion object {
        private const val PORT = 8080
        private const val JPEG_QUALITY = 80
    }
}
