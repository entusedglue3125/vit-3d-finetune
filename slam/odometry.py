from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
import open3d as o3d


@dataclass
class Keyframe:
    idx: int
    frame_id: int
    rgb_u8: np.ndarray
    depth_clean: np.ndarray
    gray: np.ndarray
    pose_w_c: np.ndarray  # 4x4 camera-to-world
    orb_kp_pts: np.ndarray  # [N, 2] float32
    orb_kp_P3d: np.ndarray  # [N, 3] float64 in keyframe camera coords
    orb_desc: Optional[np.ndarray]  # [N, 32] uint8
    pcd_local: o3d.geometry.PointCloud


def depth_to_pointcloud(
    depth_clean: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    subsample: int = 2,
    min_depth: float = 0.2,
    max_depth: float = 7.5,
) -> o3d.geometry.PointCloud:
    """Back-project edge-filtered depth map into an oriented Open3D PointCloud."""
    h, w = depth_clean.shape
    ys, xs = np.mgrid[0:h:subsample, 0:w:subsample]
    z = depth_clean[ys, xs]
    mask = (z > min_depth) & (z < max_depth)
    if not np.any(mask):
        return o3d.geometry.PointCloud()
    pts = np.stack(
        [(xs[mask] - cx) * z[mask] / fx, (ys[mask] - cy) * z[mask] / fy, z[mask]],
        axis=-1,
    )
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.16, max_nn=16))
    return pcd


def _rotation_angle_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))))


class HybridRGBDSLAMTracker:
    """Hybrid KLT+ORB PnP-RANSAC tracker + Point-to-Plane ICP + ORB Loop Closure PoseGraph."""

    def __init__(
        self,
        img_size: int,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        enable_loop_closure: bool = True,
        kf_min_trans: float = 0.14,
        kf_min_rot_deg: float = 7.5,
    ) -> None:
        self.img_size = int(img_size)
        self.fx = float(fx)
        self.fy = float(fy)
        self.cx = float(cx)
        self.cy = float(cy)
        self.K = np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self.enable_loop_closure = bool(enable_loop_closure)
        self.kf_min_trans = float(kf_min_trans)
        self.kf_min_rot_deg = float(kf_min_rot_deg)

        self.orb = cv2.ORB_create(nfeatures=500, fastThreshold=12)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        self.keyframes: List[Keyframe] = []
        self.pose_graph = o3d.pipelines.registration.PoseGraph()
        self.trajectory_poses: List[np.ndarray] = []

        self.active_kf_idx: int = -1
        self.T_w_c: np.ndarray = np.eye(4, dtype=np.float64)
        self.T_kf_cur: np.ndarray = np.eye(4, dtype=np.float64)
        self.prev_gray: Optional[np.ndarray] = None
        self.klt_prev_pts: Optional[np.ndarray] = None
        self.klt_kf_P3d: Optional[np.ndarray] = None
        self.lost_streak: int = 0
        self.loop_closures_count: int = 0
        self.last_tracked_pts: np.ndarray = np.empty((0, 2), dtype=np.float32)
        self.status: str = "INIT"

    def reset(self) -> None:
        self.keyframes.clear()
        self.pose_graph = o3d.pipelines.registration.PoseGraph()
        self.trajectory_poses.clear()
        self.active_kf_idx = -1
        self.T_w_c = np.eye(4, dtype=np.float64)
        self.T_kf_cur = np.eye(4, dtype=np.float64)
        self.prev_gray = None
        self.klt_prev_pts = None
        self.klt_kf_P3d = None
        self.lost_streak = 0
        self.loop_closures_count = 0
        self.last_tracked_pts = np.empty((0, 2), dtype=np.float32)
        self.status = "INIT"

    def _lift_uv(self, uv: np.ndarray, depth_clean: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h, w = depth_clean.shape
        u = np.clip(np.round(uv[:, 0]).astype(int), 0, w - 1)
        v = np.clip(np.round(uv[:, 1]).astype(int), 0, h - 1)
        z = depth_clean[v, u]
        ok = (z > 0.25) & (z < 7.5)
        uv_ok = uv[ok]
        z_ok = z[ok]
        P3 = np.stack(
            [(uv_ok[:, 0] - self.cx) * z_ok / self.fx, (uv_ok[:, 1] - self.cy) * z_ok / self.fy, z_ok],
            axis=-1,
        ).astype(np.float64)
        return ok, P3

    def _extract_klt_features(self, gray: np.ndarray, depth_clean: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        pts = cv2.goodFeaturesToTrack(gray, maxCorners=400, qualityLevel=0.01, minDistance=6)
        if pts is None or len(pts) == 0:
            return np.empty((0, 1, 2), dtype=np.float32), np.empty((0, 3), dtype=np.float64)
        ok, P3 = self._lift_uv(pts.reshape(-1, 2), depth_clean)
        return pts[ok], P3

    def _extract_orb(self, gray: np.ndarray, depth_clean: Optional[np.ndarray] = None):
        kps, desc = self.orb.detectAndCompute(gray, None)
        if not kps or desc is None or len(kps) == 0:
            return np.empty((0, 2), dtype=np.float32), np.empty((0, 3), dtype=np.float64), None
        uv = np.array([kp.pt for kp in kps], dtype=np.float32)
        if depth_clean is None:
            return uv, np.empty((0, 3), dtype=np.float64), desc
        ok, P3 = self._lift_uv(uv, depth_clean)
        return uv[ok], P3, desc[ok]

    def _match_orb_pnp(
        self, kf: Keyframe, orb_uv: np.ndarray, orb_desc: Optional[np.ndarray], reproj: float = 3.0
    ) -> Tuple[Optional[np.ndarray], int]:
        if kf.orb_desc is None or orb_desc is None or len(kf.orb_desc) < 12 or len(orb_desc) < 12:
            return None, 0
        knn = self.matcher.knnMatch(kf.orb_desc, orb_desc, k=2)
        good_matches = []
        for pair in knn:
            if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance:
                good_matches.append(pair[0])
        if len(good_matches) < 14:
            return None, 0
        P3 = np.array([kf.orb_kp_P3d[m.queryIdx] for m in good_matches], dtype=np.float64)
        p2 = np.array([orb_uv[m.trainIdx] for m in good_matches], dtype=np.float64)
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            P3, p2, self.K, None, iterationsCount=200, reprojectionError=reproj, flags=cv2.SOLVEPNP_EPNP
        )
        if not ok or inl is None or len(inl) < 14:
            return None, 0
        inl_idx = inl.ravel()
        rvec, tvec = cv2.solvePnPRefineLM(P3[inl_idx], p2[inl_idx], self.K, None, rvec, tvec)
        R, _ = cv2.Rodrigues(rvec)
        T_cur_kf = np.eye(4, dtype=np.float64)
        T_cur_kf[:3, :3] = R
        T_cur_kf[:3, 3] = tvec.ravel()
        return np.linalg.inv(T_cur_kf), len(inl_idx)

    def _add_keyframe(
        self, frame_id: int, rgb_u8: np.ndarray, depth_clean: np.ndarray, gray: np.ndarray, T_w_c: np.ndarray
    ) -> Tuple[bool, bool]:
        """Register new keyframe, run ICP polish vs prev KF, and check loop closure.
        Returns (kf_added, loop_closed).
        """
        pcd = depth_to_pointcloud(depth_clean, self.fx, self.fy, self.cx, self.cy, subsample=2)
        orb_uv, orb_P3, orb_desc = self._extract_orb(gray, depth_clean)
        kf_idx = len(self.keyframes)

        T_w_c_refined = T_w_c.copy()
        if kf_idx > 0:
            prev_kf = self.keyframes[self.active_kf_idx]
            T_prev_cur = np.linalg.inv(prev_kf.pose_w_c) @ T_w_c_refined
            if len(pcd.points) > 150 and len(prev_kf.pcd_local.points) > 150:
                icp = o3d.pipelines.registration.registration_icp(
                    pcd,
                    prev_kf.pcd_local,
                    0.08,
                    T_prev_cur,
                    o3d.pipelines.registration.TransformationEstimationPointToPlane(
                        o3d.pipelines.registration.TukeyLoss(k=0.05)
                    ),
                    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=15),
                )
                delta_t = np.linalg.norm(icp.transformation[:3, 3] - T_prev_cur[:3, 3])
                delta_r = _rotation_angle_deg(icp.transformation[:3, :3].T @ T_prev_cur[:3, :3])
                if icp.fitness > 0.45 and delta_t < 0.08 and delta_r < 8.0:
                    T_prev_cur = icp.transformation
                    T_w_c_refined = prev_kf.pose_w_c @ T_prev_cur

            # Open3D PoseGraphEdge(s, t, T) expects T_t_s = inv(pose_t) @ pose_s
            T_cur_prev = np.linalg.inv(T_prev_cur)
            info = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
                prev_kf.pcd_local, pcd, 0.12, T_cur_prev
            )
            self.pose_graph.nodes.append(o3d.pipelines.registration.PoseGraphNode(T_w_c_refined))
            self.pose_graph.edges.append(
                o3d.pipelines.registration.PoseGraphEdge(
                    self.active_kf_idx, kf_idx, T_cur_prev, info, uncertain=False
                )
            )
        else:
            self.pose_graph.nodes.append(o3d.pipelines.registration.PoseGraphNode(T_w_c_refined))

        kf = Keyframe(
            idx=kf_idx,
            frame_id=frame_id,
            rgb_u8=rgb_u8,
            depth_clean=depth_clean,
            gray=gray,
            pose_w_c=T_w_c_refined,
            orb_kp_pts=orb_uv,
            orb_kp_P3d=orb_P3,
            orb_desc=orb_desc,
            pcd_local=pcd,
        )
        self.keyframes.append(kf)
        self.active_kf_idx = kf_idx
        self.T_w_c = T_w_c_refined.copy()
        self.T_kf_cur = np.eye(4, dtype=np.float64)

        self.klt_prev_pts, self.klt_kf_P3d = self._extract_klt_features(gray, depth_clean)
        self.prev_gray = gray

        loop_closed = False
        if self.enable_loop_closure and kf_idx >= 12 and (kf_idx % 4 == 0):
            loop_closed = self._try_loop_closure(kf)
        return True, loop_closed

    def _try_loop_closure(self, cur_kf: Keyframe) -> bool:
        if len(cur_kf.pcd_local.points) < 150:
            return False
        best_match: Optional[Tuple[int, np.ndarray, np.ndarray, int]] = None
        for cand in self.keyframes[:-10]:
            # Only consider spatial proximity candidates (< 1.5m under current estimate) to reject false rooms
            if np.linalg.norm(cand.pose_w_c[:3, 3] - cur_kf.pose_w_c[:3, 3]) > 1.5:
                continue
            T_cand_cur, inl = self._match_orb_pnp(cand, cur_kf.orb_kp_pts, cur_kf.orb_desc, reproj=2.8)
            if T_cand_cur is None or inl < 24:
                continue
            icp = o3d.pipelines.registration.registration_icp(
                cur_kf.pcd_local,
                cand.pcd_local,
                0.08,
                T_cand_cur,
                o3d.pipelines.registration.TransformationEstimationPointToPlane(
                    o3d.pipelines.registration.TukeyLoss(k=0.05)
                ),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=20),
            )
            if icp.fitness >= 0.55 and icp.inlier_rmse < 0.050:
                if best_match is None or inl > best_match[3]:
                    info = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
                        cur_kf.pcd_local, cand.pcd_local, 0.12, icp.transformation
                    )
                    best_match = (cand.idx, icp.transformation, info, inl)

        if best_match is None:
            return False

        cand_idx, T_cand_cur, info, _ = best_match
        # source=cur_kf.idx, target=cand_idx -> transformation = T_cand_cur = inv(pose_cand) @ pose_cur
        self.pose_graph.edges.append(
            o3d.pipelines.registration.PoseGraphEdge(
                cur_kf.idx, cand_idx, T_cand_cur, info, uncertain=True
            )
        )
        option = o3d.pipelines.registration.GlobalOptimizationOption(
            max_correspondence_distance=0.10,
            edge_prune_threshold=0.25,
            reference_node=0,
        )
        o3d.pipelines.registration.global_optimization(
            self.pose_graph,
            o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt(),
            o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria(),
            option,
        )
        for idx, node in enumerate(self.pose_graph.nodes):
            self.keyframes[idx].pose_w_c = node.pose.copy()
        self.T_w_c = self.keyframes[self.active_kf_idx].pose_w_c.copy()
        self.loop_closures_count += 1
        return True

    def step(
        self, frame_id: int, rgb_u8: np.ndarray, depth_clean: np.ndarray
    ) -> Tuple[np.ndarray, bool, bool, str]:
        """Track current frame -> (T_w_c, new_kf_added, loop_closed, status)."""
        gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)

        if not self.keyframes:
            self._add_keyframe(frame_id, rgb_u8, depth_clean, gray, np.eye(4, dtype=np.float64))
            self.trajectory_poses.append(self.T_w_c.copy())
            self.status = "TRACKING"
            self.last_tracked_pts = self.klt_prev_pts.reshape(-1, 2) if self.klt_prev_pts is not None else np.empty((0, 2))
            return self.T_w_c.copy(), True, False, self.status

        tracked = False
        inlier_count = 0
        T_kf_cur_new = self.T_kf_cur.copy()

        # 1. Primary tracker: KLT sparse optical flow + 3D-2D PnP-RANSAC vs active keyframe
        if self.klt_prev_pts is not None and len(self.klt_prev_pts) >= 16 and self.prev_gray is not None:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, gray, self.klt_prev_pts, None, winSize=(21, 21), maxLevel=3
            )
            p0b, stb, _ = cv2.calcOpticalFlowPyrLK(
                gray, self.prev_gray, p1, None, winSize=(21, 21), maxLevel=3
            )
            fb = np.linalg.norm((self.klt_prev_pts - p0b).reshape(-1, 2), axis=1)
            good = (st.ravel() == 1) & (stb.ravel() == 1) & (fb < 1.8)
            if int(good.sum()) >= 14:
                P3_g = self.klt_kf_P3d[good]
                p2_g = p1.reshape(-1, 2)[good]
                ok, rvec, tvec, inl = cv2.solvePnPRansac(
                    P3_g, p2_g, self.K, None, iterationsCount=150, reprojectionError=2.5, flags=cv2.SOLVEPNP_EPNP
                )
                if ok and inl is not None and len(inl) >= 12:
                    inl_idx = inl.ravel()
                    rvec, tvec = cv2.solvePnPRefineLM(P3_g[inl_idx], p2_g[inl_idx], self.K, None, rvec, tvec)
                    R, _ = cv2.Rodrigues(rvec)
                    T_cur_kf = np.eye(4, dtype=np.float64)
                    T_cur_kf[:3, :3] = R
                    T_cur_kf[:3, 3] = tvec.ravel()
                    cand = np.linalg.inv(T_cur_kf)
                    step_t = np.linalg.norm(cand[:3, 3] - self.T_kf_cur[:3, 3])
                    step_r = _rotation_angle_deg(cand[:3, :3].T @ self.T_kf_cur[:3, :3])
                    if step_t < 0.65 and step_r < 35.0:
                        T_kf_cur_new = cand
                        inlier_count = len(inl_idx)
                        self.klt_prev_pts = p1[good].reshape(-1, 1, 2)
                        self.klt_kf_P3d = P3_g
                        self.last_tracked_pts = p2_g[inl_idx]
                        tracked = True

        # 2. Fallback: ORB matching vs active KF or global relocalization across keyframes
        if not tracked:
            orb_uv, _, orb_desc = self._extract_orb(gray, None)
            active_kf = self.keyframes[self.active_kf_idx]
            T_rel, inl_orb = self._match_orb_pnp(active_kf, orb_uv, orb_desc, reproj=3.0)
            if T_rel is not None and inl_orb >= 16:
                T_kf_cur_new = T_rel
                inlier_count = inl_orb
                tracked = True
            else:
                # Search recent + older keyframes for relocalization
                for kf in reversed(self.keyframes):
                    T_rel, inl_orb = self._match_orb_pnp(kf, orb_uv, orb_desc, reproj=3.2)
                    if T_rel is not None and inl_orb >= 20:
                        self.active_kf_idx = kf.idx
                        T_kf_cur_new = T_rel
                        inlier_count = inl_orb
                        tracked = True
                        break

        if not tracked:
            self.lost_streak += 1
            self.prev_gray = gray
            self.last_tracked_pts = np.empty((0, 2), dtype=np.float32)
            self.status = "LOST (Relocalizing)"
            return self.T_w_c.copy(), False, False, self.status

        self.lost_streak = 0
        self.T_kf_cur = T_kf_cur_new
        active_kf = self.keyframes[self.active_kf_idx]
        self.T_w_c = active_kf.pose_w_c @ self.T_kf_cur
        self.prev_gray = gray
        self.status = "TRACKING"

        trans_d = float(np.linalg.norm(self.T_kf_cur[:3, 3]))
        rot_d = _rotation_angle_deg(self.T_kf_cur[:3, :3])
        need_kf = trans_d >= self.kf_min_trans or rot_d >= self.kf_min_rot_deg or inlier_count < 38
        kf_added, loop_closed = False, False
        if need_kf:
            kf_added, loop_closed = self._add_keyframe(frame_id, rgb_u8, depth_clean, gray, self.T_w_c)

        self.trajectory_poses.append(self.T_w_c.copy())
        return self.T_w_c.copy(), kf_added, loop_closed, self.status
