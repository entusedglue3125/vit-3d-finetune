package com.vitslam.camstream

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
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
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var statusBadge: TextView
    private lateinit var urlText: TextView
    private lateinit var infoText: TextView
    private lateinit var btnToggleStream: Button
    private lateinit var btnSwitchCam: Button
    private lateinit var btnResolution: Button

    private val server = MjpegServer(PORT)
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
            currentFps = framesSinceTick * 1.0
            framesSinceTick = 0
            refreshUiLabels()
            uiHandler.postDelayed(this, 1000L)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        setContentView(R.layout.activity_main)

        previewView = findViewById(R.id.previewView)
        statusBadge = findViewById(R.id.statusBadge)
        urlText = findViewById(R.id.urlText)
        infoText = findViewById(R.id.infoText)
        btnToggleStream = findViewById(R.id.btnToggleStream)
        btnSwitchCam = findViewById(R.id.btnSwitchCam)
        btnResolution = findViewById(R.id.btnResolution)

        cameraExecutor = Executors.newSingleThreadExecutor()

        btnToggleStream.setOnClickListener {
            streamEnabled = !streamEnabled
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
        uiHandler.postDelayed(uiTicker, 1000L)
    }

    private fun startCameraAndServer() {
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
            val rawBmp = image.toBitmap()
            val rotDeg = image.imageInfo.rotationDegrees
            val upright = if (rotDeg != 0) {
                val m = Matrix().apply { postRotate(rotDeg.toFloat()) }
                val rotated = Bitmap.createBitmap(rawBmp, 0, 0, rawBmp.width, rawBmp.height, m, false)
                rawBmp.recycle()
                rotated
            } else {
                rawBmp
            }
            lastFrameDims = "${upright.width}x${upright.height}"
            val baos = ByteArrayOutputStream(32 * 1024)
            upright.compress(Bitmap.CompressFormat.JPEG, JPEG_QUALITY, baos)
            upright.recycle()
            server.updateFrame(baos.toByteArray())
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
        infoText.text = "Clients: ${server.connectedClients} | Stream: $lastFrameDims | %.1f FPS".format(currentFps)
    }

    override fun onDestroy() {
        super.onDestroy()
        uiHandler.removeCallbacks(uiTicker)
        server.stop()
        cameraExecutor.shutdown()
    }

    companion object {
        private const val PORT = 8080
        private const val JPEG_QUALITY = 80
    }
}
