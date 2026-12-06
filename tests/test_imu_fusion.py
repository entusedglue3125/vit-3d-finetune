import math
import unittest

import numpy as np

from slam.imu_fusion import (
    ImuFrameDelta,
    ImuMotionFusion,
    compute_gravity_alignment_rotation,
    device_to_camera_matrix,
    quat_to_rotmat,
    slerp_quat,
)
from slam.odometry import HybridRGBDSLAMTracker, _rotation_angle_deg


def _axis_angle_quat(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    s = math.sin(angle_rad * 0.5)
    c = math.cos(angle_rad * 0.5)
    return np.array([a[0] * s, a[1] * s, a[2] * s, c], dtype=np.float64)


class TestImuFusion(unittest.TestCase):
    def test_slerp_midpoint_quaternion(self) -> None:
        q0 = np.array([0.0, 0.0, 0.0, 1.0])
        q1 = _axis_angle_quat(np.array([0.0, 1.0, 0.0]), math.radians(60.0))
        qm = slerp_quat(q0, q1, 0.5)
        Rm = quat_to_rotmat(qm)
        R_expected = quat_to_rotmat(_axis_angle_quat(np.array([0.0, 1.0, 0.0]), math.radians(30.0)))
        self.assertLess(np.linalg.norm(Rm - R_expected), 1e-6)

    def test_device_to_camera_proper_so3(self) -> None:
        for facing in ("back", "front"):
            for rot in (0, 90, 180, 270):
                R = device_to_camera_matrix(facing=facing, extra_rotate_deg=rot)
                self.assertAlmostEqual(np.linalg.det(R), 1.0, places=6)
                self.assertLess(np.linalg.norm(R.T @ R - np.eye(3)), 1e-6)

    def test_gravity_alignment_levels_tilted_camera(self) -> None:
        # Phone tilted forward 30 deg downward around +X_cam -> upward gravity in cam tilts toward -Z_cam
        # Wait: portrait upright up_cam is [0, -1, 0]. Pitch camera forward (down): +Y_cam tilts backward (+Z_cam),
        # so -Y_cam (true up) acquires +Z_cam or -Z_cam component. Verify mapped vector aligns to [0, -1, 0].
        theta = math.radians(30.0)
        up_cam = np.array([0.0, -math.cos(theta), math.sin(theta)]) * 9.81
        R_w_c0 = compute_gravity_alignment_rotation(up_cam)
        self.assertAlmostEqual(np.linalg.det(R_w_c0), 1.0, places=6)
        mapped = R_w_c0 @ (up_cam / np.linalg.norm(up_cam))
        self.assertLess(np.linalg.norm(mapped - np.array([0.0, -1.0, 0.0])), 1e-6)

    def test_imu_yaw_delta_and_tracker_hold(self) -> None:
        fusion = ImuMotionFusion()
        # Simulate device turning left +20 deg around +Y_dev (top edge) in ENU frame
        q0 = np.array([0.0, 0.0, 0.0, 1.0])
        q1 = _axis_angle_quat(np.array([0.0, 1.0, 0.0]), math.radians(20.0))
        fusion.push_batch(
            [
                [1, 1_000_000_000, q0[0], q0[1], q0[2], q0[3], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.81, 0.0],
                [2, 1_100_000_000, q1[0], q1[1], q1[2], q1[3], 0.0, 3.49, 0.0, 0.0, 0.0, 0.0, 0.0, 9.81, 0.0],
            ],
            imu_hz=100.0,
        )
        d0 = fusion.compute_frame_delta(1_000_000_000, facing="back")
        d1 = fusion.compute_frame_delta(1_100_000_000, facing="back")
        self.assertTrue(d0.valid and d1.valid)
        self.assertAlmostEqual(_rotation_angle_deg(d1.dR_cam), 20.0, places=2)

        # Verify HybridRGBDSLAMTracker gravity alignment + IMU hold on textureless frames
        tracker = HybridRGBDSLAMTracker(img_size=224, fx=200.0, fy=200.0, cx=112.0, cy=112.0, enable_loop_closure=False)
        rng = np.random.default_rng(42)
        textured = rng.integers(30, 225, (224, 224, 3), dtype=np.uint8)
        depth = np.full((224, 224), 2.0, dtype=np.float32)

        pose0, kf0, _, st0 = tracker.step(0, textured, depth, imu_delta=d0)
        self.assertTrue(kf0)
        self.assertEqual(st0, "VIO_TRACKING")
        self.assertLess(np.linalg.norm(pose0[:3, :3] - np.eye(3)), 1e-5)

        # Blank wall should transition to VIO_IMU_HOLD instead of failing LOST and preserve ~20 deg rotation
        blank = np.full((224, 224, 3), 120, dtype=np.uint8)
        pose1, _, _, st1 = tracker.step(1, blank, depth, imu_delta=d1)
        self.assertEqual(st1, "VIO_IMU_HOLD")
        self.assertAlmostEqual(_rotation_angle_deg(pose1[:3, :3]), 20.0, places=1)


if __name__ == "__main__":
    unittest.main()
