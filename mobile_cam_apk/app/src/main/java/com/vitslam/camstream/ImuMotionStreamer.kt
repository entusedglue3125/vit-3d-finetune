package com.vitslam.camstream

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import kotlin.math.sqrt

/**
 * High-rate IMU capture (`TYPE_GAME_ROTATION_VECTOR`, `TYPE_GYROSCOPE`,
 * `TYPE_LINEAR_ACCELERATION`, `TYPE_GRAVITY`) sharing Android's monotonic sensor clock
 * (`SystemClock.elapsedRealtimeNanos` / `ImageProxy.imageInfo.timestamp`).
 */
class ImuMotionStreamer(context: Context) : SensorEventListener {

    data class ImuSample(
        val seq: Long,
        val tsNs: Long,
        val qx: Float,
        val qy: Float,
        val qz: Float,
        val qw: Float,
        val gx: Float,
        val gy: Float,
        val gz: Float,
        val ax: Float,
        val ay: Float,
        val az: Float,
        val grx: Float,
        val gry: Float,
        val grz: Float,
    ) {
        fun toJsonArrayString(): String {
            return "[$seq,$tsNs,$qx,$qy,$qz,$qw,$gx,$gy,$gz,$ax,$ay,$az,$grx,$gry,$grz]"
        }
    }

    private val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val rotSensor: Sensor? = sensorManager.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR)
        ?: sensorManager.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)
    private val gyroSensor: Sensor? = sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
    private val linAccSensor: Sensor? = sensorManager.getDefaultSensor(Sensor.TYPE_LINEAR_ACCELERATION)
    private val gravSensor: Sensor? = sensorManager.getDefaultSensor(Sensor.TYPE_GRAVITY)
    private val accelSensor: Sensor? = if (gravSensor == null) sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER) else null

    val isAvailable: Boolean
        get() = gyroSensor != null || rotSensor != null

    private val lock = Object()
    private val ring = ArrayDeque<ImuSample>(RING_CAPACITY)
    private var seqCounter = 0L

    private var qx = 0f
    private var qy = 0f
    private var qz = 0f
    private var qw = 1f
    private var gx = 0f
    private var gy = 0f
    private var gz = 0f
    private var ax = 0f
    private var ay = 0f
    private var az = 0f
    private var grx = 0f
    private var gry = 9.81f
    private var grz = 0f

    private val qBuf = FloatArray(4)

    @Volatile
    var currentHz: Float = 0f
        private set

    private var rateWindowStartNs = 0L
    private var rateWindowCount = 0

    @Volatile
    private var started = false

    fun start() {
        if (started) return
        started = true
        val delay = SensorManager.SENSOR_DELAY_GAME
        rotSensor?.let { sensorManager.registerListener(this, it, delay) }
        gyroSensor?.let { sensorManager.registerListener(this, it, delay) }
        linAccSensor?.let { sensorManager.registerListener(this, it, delay) }
        gravSensor?.let { sensorManager.registerListener(this, it, delay) }
        accelSensor?.let { sensorManager.registerListener(this, it, delay) }
    }

    fun stop() {
        if (!started) return
        started = false
        sensorManager.unregisterListener(this)
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {
        // No action required
    }

    override fun onSensorChanged(event: SensorEvent) {
        val tsNs = event.timestamp
        synchronized(lock) {
            when (event.sensor.type) {
                Sensor.TYPE_GAME_ROTATION_VECTOR, Sensor.TYPE_ROTATION_VECTOR -> {
                    SensorManager.getQuaternionFromVector(qBuf, event.values)
                    // getQuaternionFromVector returns [w, x, y, z]
                    val norm = sqrt(
                        (qBuf[0] * qBuf[0] + qBuf[1] * qBuf[1] + qBuf[2] * qBuf[2] + qBuf[3] * qBuf[3]).toDouble()
                    ).toFloat().coerceAtLeast(1e-6f)
                    qw = qBuf[0] / norm
                    qx = qBuf[1] / norm
                    qy = qBuf[2] / norm
                    qz = qBuf[3] / norm
                    appendSampleLocked(tsNs)
                }

                Sensor.TYPE_GYROSCOPE -> {
                    gx = event.values[0]
                    gy = event.values[1]
                    gz = event.values[2]
                    appendSampleLocked(tsNs)
                }

                Sensor.TYPE_LINEAR_ACCELERATION -> {
                    ax = event.values[0]
                    ay = event.values[1]
                    az = event.values[2]
                }

                Sensor.TYPE_GRAVITY -> {
                    grx = event.values[0]
                    gry = event.values[1]
                    grz = event.values[2]
                }

                Sensor.TYPE_ACCELEROMETER -> {
                    // Fallback low-pass gravity estimate if dedicated gravity sensor missing
                    val alpha = 0.8f
                    grx = alpha * grx + (1f - alpha) * event.values[0]
                    gry = alpha * gry + (1f - alpha) * event.values[1]
                    grz = alpha * grz + (1f - alpha) * event.values[2]
                }
            }
        }
    }

    private fun appendSampleLocked(tsNs: Long) {
        seqCounter++
        val sample = ImuSample(
            seq = seqCounter,
            tsNs = tsNs,
            qx = qx,
            qy = qy,
            qz = qz,
            qw = qw,
            gx = gx,
            gy = gy,
            gz = gz,
            ax = ax,
            ay = ay,
            az = az,
            grx = grx,
            gry = gry,
            grz = grz,
        )
        if (ring.size >= RING_CAPACITY) {
            ring.removeFirst()
        }
        ring.addLast(sample)

        if (rateWindowStartNs == 0L) {
            rateWindowStartNs = tsNs
            rateWindowCount = 0
        } else {
            rateWindowCount++
            val elapsedNs = tsNs - rateWindowStartNs
            if (elapsedNs >= 1_000_000_000L) {
                currentHz = (rateWindowCount * 1e9f) / elapsedNs.toFloat()
                rateWindowStartNs = tsNs
                rateWindowCount = 0
            }
        }
    }

    fun latestSample(): ImuSample {
        synchronized(lock) {
            return ring.lastOrNull() ?: ImuSample(
                seq = seqCounter,
                tsNs = 0L,
                qx = qx,
                qy = qy,
                qz = qz,
                qw = qw,
                gx = gx,
                gy = gy,
                gz = gz,
                ax = ax,
                ay = ay,
                az = az,
                grx = grx,
                gry = gry,
                grz = grz,
            )
        }
    }

    fun latestSeq(): Long {
        synchronized(lock) {
            return seqCounter
        }
    }

    fun getSamplesSince(sinceSeq: Long, limit: Int = 256): List<ImuSample> {
        synchronized(lock) {
            if (ring.isEmpty()) return emptyList()
            val out = ArrayList<ImuSample>(minOf(limit, ring.size))
            for (s in ring) {
                if (s.seq > sinceSeq) {
                    out.add(s)
                    if (out.size >= limit) break
                }
            }
            return out
        }
    }

    companion object {
        private const val RING_CAPACITY = 512
    }
}
