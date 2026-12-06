import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class ImuSample:
    """Single synchronized smartphone IMU sample in Android device sensor frame."""

    seq: int
    ts_ns: int
    quat: np.ndarray      # [4] float64 (qx, qy, qz, qw) device -> ENU world
    gyro: np.ndarray      # [3] float64 rad/s (gx, gy, gz) in device frame
    lin_acc: np.ndarray   # [3] float64 m/s^2 linear accel (no gravity) in device frame
    gravity: np.ndarray   # [3] float64 m/s^2 gravity reaction vector in device frame


@dataclass
class ImuFrameDelta:
    """Motion delta between previous SLAM frame and current SLAM frame in camera coordinates."""

    valid: bool
    dt_s: float
    dR_cam: np.ndarray           # [3, 3] rotation from prev_cam to cur_cam (R_w_c_cur = R_w_c_prev @ dR_cam)
    angular_speed_rad_s: float   # instantaneous gyro magnitude rad/s
    gyro_cam: np.ndarray         # [3] rad/s in camera frame
    lin_acc_cam: np.ndarray      # [3] m/s^2 in camera frame
    gravity_cam: np.ndarray      # [3] m/s^2 upward gravity reaction in camera frame
    rpy_deg: Tuple[float, float, float]  # (roll, pitch, yaw) relative to world horizontal
    imu_hz: float
    source: str                  # "quat_slerp", "gyro_int", or "none"


def quat_to_rotmat(q_xyzw: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [qx, qy, qz, qw] to 3x3 rotation matrix."""
    x, y, z, w = [float(v) for v in q_xyzw]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-8:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / n, y / n, z / n, w / n
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def slerp_quat(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation of [qx, qy, qz, qw] quaternions on shortest arc."""
    q0 = np.asarray(q0, dtype=np.float64)
    q1 = np.asarray(q1, dtype=np.float64)
    n0 = np.linalg.norm(q0)
    n1 = np.linalg.norm(q1)
    if n0 < 1e-8 or n1 < 1e-8:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    q0 = q0 / n0
    q1 = q1 / n1
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        out = q0 + t * (q1 - q0)
        return out / np.linalg.norm(out)
    theta_0 = math.acos(min(1.0, max(-1.0, dot)))
    sin_0 = math.sin(theta_0)
    theta = theta_0 * t
    s0 = math.cos(theta) - dot * math.sin(theta) / sin_0
    s1 = math.sin(theta) / sin_0
    return s0 * q0 + s1 * q1


def so3_exp(omega_dt: np.ndarray) -> np.ndarray:
    """Rodrigues exponential map on SO(3) from axis-angle vector."""
    theta = float(np.linalg.norm(omega_dt))
    if theta < 1e-8:
        kx, ky, kz = omega_dt
        return np.array(
            [[1.0, -kz, ky], [kz, 1.0, -kx], [-ky, kx, 1.0]],
            dtype=np.float64,
        )
    k = omega_dt / theta
    K = np.array(
        [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def device_to_camera_matrix(facing: str = "back", extra_rotate_deg: int = 0) -> np.ndarray:
    """Return R_dc mapping upright camera vectors into Android device sensor frame.

    Android device frame: +X right edge, +Y top edge, +Z out of screen toward viewer.
    Upright OpenCV camera frame: +X right in image, +Y down in image, +Z forward along optical axis.
    """
    if facing == "front":
        R_base = np.array(
            [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
    else:
        R_base = np.array(
            [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
            dtype=np.float64,
        )
    if extra_rotate_deg % 360 != 0:
        rad = math.radians(float(extra_rotate_deg))
        c, s = math.cos(rad), math.sin(rad)
        Rz = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        return R_base @ Rz
    return R_base


def compute_gravity_alignment_rotation(gravity_cam: np.ndarray) -> np.ndarray:
    """Compute minimal SO(3) rotation R_w_c0 aligning camera-frame upward gravity to [0, -1, 0]."""
    g = np.asarray(gravity_cam, dtype=np.float64)
    norm = float(np.linalg.norm(g))
    if norm < 2.0:
        return np.eye(3, dtype=np.float64)
    up_cam = g / norm
    target_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    v = np.cross(up_cam, target_up)
    c = float(np.clip(np.dot(up_cam, target_up), -1.0, 1.0))
    s = float(np.linalg.norm(v))
    if s < 1e-6:
        if c > 0.0:
            return np.eye(3, dtype=np.float64)
        # Upside down 180 deg around Z
        return np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    K = np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + K + (K @ K) * ((1.0 - c) / (s * s))


def _rotmat_to_rpy_deg(R_w_c: np.ndarray) -> Tuple[float, float, float]:
    """Compute human-friendly roll, pitch, yaw (deg) of camera relative to leveled world."""
    sy = -float(R_w_c[1, 2])
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, sy))))
    roll = math.degrees(math.atan2(float(R_w_c[1, 0]), float(R_w_c[1, 1])))
    yaw = math.degrees(math.atan2(float(R_w_c[0, 2]), float(R_w_c[2, 2])))
    return roll, pitch, yaw


class ImuMotionFusion:
    """Thread-safe IMU sample ring + timestamp-aligned rotation & gravity pre-integration."""

    def __init__(self, max_samples: int = 1024) -> None:
        self._samples: Deque[ImuSample] = deque(maxlen=max_samples)
        self._last_seq: int = 0
        self._imu_hz: float = 0.0
        self._prev_frame_ts_ns: Optional[int] = None
        self._prev_R_wd: Optional[np.ndarray] = None
        self._last_sample: Optional[ImuSample] = None

    @property
    def last_seq(self) -> int:
        return self._last_seq

    @property
    def imu_hz(self) -> float:
        return self._imu_hz

    @property
    def latest_sample(self) -> Optional[ImuSample]:
        return self._last_sample

    def reset_tracking_state(self) -> None:
        self._prev_frame_ts_ns = None
        self._prev_R_wd = None

    def clear(self) -> None:
        self._samples.clear()
        self._last_seq = 0
        self._imu_hz = 0.0
        self._prev_frame_ts_ns = None
        self._prev_R_wd = None
        self._last_sample = None

    def push_batch(self, raw_samples: Sequence[Sequence[float]], imu_hz: Optional[float] = None) -> None:
        if imu_hz is not None:
            self._imu_hz = float(imu_hz)
        for row in raw_samples:
            if len(row) < 15:
                continue
            seq = int(row[0])
            if seq <= self._last_seq:
                continue
            sample = ImuSample(
                seq=seq,
                ts_ns=int(row[1]),
                quat=np.array(row[2:6], dtype=np.float64),
                gyro=np.array(row[6:9], dtype=np.float64),
                lin_acc=np.array(row[9:12], dtype=np.float64),
                gravity=np.array(row[12:15], dtype=np.float64),
            )
            self._samples.append(sample)
            self._last_seq = seq
            self._last_sample = sample

    def push_frame_fallback_sample(
        self,
        ts_ns: int,
        quat: Sequence[float],
        gyro: Sequence[float],
        lin_acc: Sequence[float],
        gravity: Sequence[float],
    ) -> ImuSample:
        seq = self._last_seq + 1
        sample = ImuSample(
            seq=seq,
            ts_ns=int(ts_ns),
            quat=np.asarray(quat, dtype=np.float64),
            gyro=np.asarray(gyro, dtype=np.float64),
            lin_acc=np.asarray(lin_acc, dtype=np.float64),
            gravity=np.asarray(gravity, dtype=np.float64),
        )
        if not self._samples or ts_ns > self._samples[-1].ts_ns:
            self._samples.append(sample)
            self._last_seq = seq
        self._last_sample = sample
        return sample

    def _sample_at_timestamp(self, ts_ns: int) -> Optional[ImuSample]:
        if not self._samples:
            return None
        if ts_ns <= 0:
            return self._samples[-1]
        arr = list(self._samples)
        if ts_ns <= arr[0].ts_ns:
            return arr[0]
        if ts_ns >= arr[-1].ts_ns:
            return arr[-1]
        for i in range(len(arr) - 1, 0, -1):
            s1 = arr[i]
            s0 = arr[i - 1]
            if s0.ts_ns <= ts_ns <= s1.ts_ns:
                span = s1.ts_ns - s0.ts_ns
                alpha = float(ts_ns - s0.ts_ns) / float(span) if span > 0 else 0.0
                return ImuSample(
                    seq=s1.seq,
                    ts_ns=ts_ns,
                    quat=slerp_quat(s0.quat, s1.quat, alpha),
                    gyro=(1.0 - alpha) * s0.gyro + alpha * s1.gyro,
                    lin_acc=(1.0 - alpha) * s0.lin_acc + alpha * s1.lin_acc,
                    gravity=(1.0 - alpha) * s0.gravity + alpha * s1.gravity,
                )
        return arr[-1]

    def _integrate_gyro_delta(self, t0_ns: int, t1_ns: int) -> Optional[np.ndarray]:
        if not self._samples or t1_ns <= t0_ns:
            return None
        sub = [s for s in self._samples if t0_ns <= s.ts_ns <= t1_ns]
        if len(sub) < 2:
            return None
        R = np.eye(3, dtype=np.float64)
        for i in range(1, len(sub)):
            dt = (sub[i].ts_ns - sub[i - 1].ts_ns) * 1e-9
            if 0.0 < dt < 0.25:
                omega_mid = 0.5 * (sub[i - 1].gyro + sub[i].gyro)
                R = R @ so3_exp(omega_mid * dt)
        return R

    def compute_frame_delta(
        self,
        ts_ns: int,
        facing: str = "back",
        extra_rotate_deg: int = 0,
        fallback_headers: Optional[Dict[str, Sequence[float]]] = None,
    ) -> ImuFrameDelta:
        """Compute delta camera rotation & telemetry at frame timestamp `ts_ns`."""
        R_dc = device_to_camera_matrix(facing=facing, extra_rotate_deg=extra_rotate_deg)
        R_cd = R_dc.T

        sample = self._sample_at_timestamp(ts_ns)
        if sample is None and fallback_headers is not None:
            sample = self.push_frame_fallback_sample(
                ts_ns=ts_ns,
                quat=fallback_headers.get("quat", [0.0, 0.0, 0.0, 1.0]),
                gyro=fallback_headers.get("gyro", [0.0, 0.0, 0.0]),
                lin_acc=fallback_headers.get("accel", [0.0, 0.0, 0.0]),
                gravity=fallback_headers.get("gravity", [0.0, 9.81, 0.0]),
            )

        if sample is None:
            return ImuFrameDelta(
                valid=False,
                dt_s=0.0,
                dR_cam=np.eye(3, dtype=np.float64),
                angular_speed_rad_s=0.0,
                gyro_cam=np.zeros(3, dtype=np.float64),
                lin_acc_cam=np.zeros(3, dtype=np.float64),
                gravity_cam=np.array([0.0, -9.81, 0.0], dtype=np.float64),
                rpy_deg=(0.0, 0.0, 0.0),
                imu_hz=self._imu_hz,
                source="none",
            )

        R_wd_cur = quat_to_rotmat(sample.quat)
        gyro_cam = R_cd @ sample.gyro
        lin_acc_cam = R_cd @ sample.lin_acc
        gravity_cam = R_cd @ sample.gravity
        ang_speed = float(np.linalg.norm(gyro_cam))

        dR_cam = np.eye(3, dtype=np.float64)
        dt_s = 0.0
        source = "quat_slerp"
        if self._prev_R_wd is not None and self._prev_frame_ts_ns is not None and ts_ns > self._prev_frame_ts_ns:
            dt_s = (ts_ns - self._prev_frame_ts_ns) * 1e-9
            if dt_s < 1.5:
                dR_dev = self._prev_R_wd.T @ R_wd_cur
                dR_gyro = self._integrate_gyro_delta(self._prev_frame_ts_ns, ts_ns)
                # Prefer Game Rotation Vector delta unless quaternion was zero-initialized; check validity
                if np.linalg.norm(sample.quat) > 0.5:
                    dR_cam = R_cd @ dR_dev @ R_dc
                    source = "quat_slerp"
                elif dR_gyro is not None:
                    dR_cam = R_cd @ dR_gyro @ R_dc
                    source = "gyro_int"

        self._prev_R_wd = R_wd_cur
        self._prev_frame_ts_ns = ts_ns if ts_ns > 0 else (sample.ts_ns if sample.ts_ns > 0 else 1)

        R_wc_enu = R_wd_cur @ R_dc
        rpy_deg = _rotmat_to_rpy_deg(R_wc_enu)
        return ImuFrameDelta(
            valid=True,
            dt_s=dt_s,
            dR_cam=dR_cam,
            angular_speed_rad_s=ang_speed,
            gyro_cam=gyro_cam,
            lin_acc_cam=lin_acc_cam,
            gravity_cam=gravity_cam,
            rpy_deg=rpy_deg,
            imu_hz=self._imu_hz,
            source=source,
        )
