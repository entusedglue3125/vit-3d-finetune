import os
from typing import Optional, Sequence, Tuple

import cv2
import matplotlib
import numpy as np
import open3d as o3d


class LiveSLAMVisualizer:
    """Real-time 3-panel OpenCV HUD (RGB + Depth + Top-Down Map) & non-blocking 3D viewer."""

    def __init__(
        self,
        panel_size: int = 360,
        show_2d: bool = True,
        show_3d: bool = False,
        save_video_path: Optional[str] = None,
        video_fps: float = 20.0,
    ) -> None:
        self.panel_size = int(panel_size)
        self.show_2d = bool(show_2d)
        self.show_3d = bool(show_3d)
        self.cmap = matplotlib.colormaps["turbo"]

        self._writer: Optional[cv2.VideoWriter] = None
        self.save_video_path = save_video_path
        self.video_fps = float(video_fps)

        self._vis3d: Optional[o3d.visualization.Visualizer] = None
        self._pcd_geom: Optional[o3d.geometry.PointCloud] = None
        self._traj_geom: Optional[o3d.geometry.LineSet] = None
        self._frustum_geom: Optional[o3d.geometry.LineSet] = None
        self._added_pcd = False
        self._added_traj = False
        self._added_frustum = False
        self._view_reset_done = False

        if self.show_3d:
            self._init_3d_viewer()

    def _init_3d_viewer(self) -> None:
        try:
            vis = o3d.visualization.Visualizer()
            if not vis.create_window(window_name="Live ViT Metric SLAM 3D Map", width=960, height=720):
                self.show_3d = False
                return
            opt = vis.get_render_option()
            opt.background_color = np.array([0.07, 0.08, 0.11])
            opt.point_size = 2.0
            self._pcd_geom = o3d.geometry.PointCloud()
            self._traj_geom = o3d.geometry.LineSet()
            self._frustum_geom = o3d.geometry.LineSet()
            self._vis3d = vis
        except Exception:
            self.show_3d = False
            self._vis3d = None

    def _render_topdown_panel(
        self,
        pcd: o3d.geometry.PointCloud,
        poses: Sequence[np.ndarray],
    ) -> np.ndarray:
        s = self.panel_size
        canvas = np.full((s, s, 3), (22, 19, 17), dtype=np.uint8)  # dark BGR background
        if not poses:
            return canvas

        pts = np.asarray(pcd.points) if len(pcd.points) > 0 else np.empty((0, 3))
        cols = np.asarray(pcd.colors) if len(pcd.colors) > 0 else np.empty((0, 3))
        cam_xyz = np.array([p[:3, 3] for p in poses], dtype=np.float32)

        # In camera-0 world frame: X=right, Y=down, Z=forward -> Top-down floor map uses (X, Z)
        if len(pts) > 20:
            # Exclude high ceiling slice (-Y > +0.9m) so room floor/furniture stay clear
            y_cam0 = -pts[:, 1]
            keep = y_cam0 < np.percentile(y_cam0, 82)
            pts_k = pts[keep]
            cols_k = cols[keep] if len(cols) == len(pts) else None
            step = max(1, len(pts_k) // 18000)
            pts_s = pts_k[::step]
            cols_s = cols_k[::step] if cols_k is not None else None
            all_x = np.concatenate([pts_s[:, 0], cam_xyz[:, 0]])
            all_z = np.concatenate([pts_s[:, 2], cam_xyz[:, 2]])
        else:
            pts_s = np.empty((0, 3), dtype=np.float32)
            cols_s = None
            all_x = cam_xyz[:, 0]
            all_z = cam_xyz[:, 2]

        cx_m = float((all_x.min() + all_x.max()) * 0.5)
        cz_m = float((all_z.min() + all_z.max()) * 0.5)
        half_span = max(2.0, float(max(all_x.max() - all_x.min(), all_z.max() - all_z.min())) * 0.62)

        def world_to_px(xs: np.ndarray, zs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            px_x = ((xs - cx_m) / (2.0 * half_span) + 0.5) * (s - 24) + 12
            px_y = (0.5 - (zs - cz_m) / (2.0 * half_span)) * (s - 24) + 12
            return np.clip(np.round(px_x).astype(int), 0, s - 1), np.clip(np.round(px_y).astype(int), 0, s - 1)

        if len(pts_s) > 0:
            ux, uy = world_to_px(pts_s[:, 0], pts_s[:, 2])
            if cols_s is not None and len(cols_s) == len(pts_s):
                bgr = np.clip(cols_s[:, ::-1] * 255.0, 0, 255).astype(np.uint8)
                canvas[uy, ux] = bgr
            else:
                canvas[uy, ux] = (170, 170, 170)

        tx, ty = world_to_px(cam_xyz[:, 0], cam_xyz[:, 2])
        for i in range(1, len(tx)):
            cv2.line(canvas, (int(tx[i - 1]), int(ty[i - 1])), (int(tx[i]), int(ty[i])), (255, 220, 40), 2)
        cv2.circle(canvas, (int(tx[0]), int(ty[0])), 4, (60, 240, 80), -1)
        cv2.circle(canvas, (int(tx[-1]), int(ty[-1])), 5, (60, 80, 255), -1)
        cv2.putText(canvas, f"Top-Down XZ ({2*half_span:.1f}m)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
        return canvas

    def _update_3d_viewer(self, pcd: o3d.geometry.PointCloud, poses: Sequence[np.ndarray]) -> None:
        if self._vis3d is None or self._pcd_geom is None or self._traj_geom is None or self._frustum_geom is None:
            return
        if len(pcd.points) > 0:
            self._pcd_geom.points = pcd.points
            self._pcd_geom.colors = pcd.colors
            if not self._added_pcd:
                self._vis3d.add_geometry(self._pcd_geom)
                self._added_pcd = True
            else:
                self._vis3d.update_geometry(self._pcd_geom)

        if len(poses) >= 2:
            cam_pts = np.array([p[:3, 3] for p in poses], dtype=np.float64)
            lines = np.column_stack([np.arange(len(cam_pts) - 1), np.arange(1, len(cam_pts))])
            self._traj_geom.points = o3d.utility.Vector3dVector(cam_pts)
            self._traj_geom.lines = o3d.utility.Vector2iVector(lines)
            self._traj_geom.colors = o3d.utility.Vector3dVector(np.tile([[0.1, 0.9, 1.0]], (len(lines), 1)))
            if not self._added_traj:
                self._vis3d.add_geometry(self._traj_geom)
                self._added_traj = True
            else:
                self._vis3d.update_geometry(self._traj_geom)

        if poses:
            T = poses[-1]
            w, h, z = 0.12, 0.09, 0.20
            local = np.array([[0, 0, 0], [-w, -h, z], [w, -h, z], [w, h, z], [-w, h, z]], dtype=np.float64)
            world = (local @ T[:3, :3].T) + T[:3, 3]
            self._frustum_geom.points = o3d.utility.Vector3dVector(world)
            self._frustum_geom.lines = o3d.utility.Vector2iVector([[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]])
            self._frustum_geom.colors = o3d.utility.Vector3dVector(np.tile([[0.2, 1.0, 0.3]], (8, 1)))
            if not self._added_frustum:
                self._vis3d.add_geometry(self._frustum_geom)
                self._added_frustum = True
            else:
                self._vis3d.update_geometry(self._frustum_geom)

        if not self._view_reset_done and len(pcd.points) > 50:
            self._vis3d.reset_view_point(True)
            self._view_reset_done = True
        self._vis3d.poll_events()
        self._vis3d.update_renderer()

    def render(
        self,
        rgb_u8: np.ndarray,
        depth_raw: np.ndarray,
        tracked_pts: np.ndarray,
        pcd: o3d.geometry.PointCloud,
        poses: Sequence[np.ndarray],
        fps: float,
        n_keyframes: int,
        n_loops: int,
        status: str,
        update_3d: bool = True,
    ) -> Optional[str]:
        """Build 3-panel HUD, display windows, record video, and return user key action ('quit'/'reset'/None)."""
        s = self.panel_size
        bgr_panel = cv2.resize(cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR), (s, s), interpolation=cv2.INTER_LINEAR)
        scale_pt = float(s) / float(rgb_u8.shape[1])
        for pt in tracked_pts:
            cv2.circle(bgr_panel, (int(pt[0] * scale_pt), int(pt[1] * scale_pt)), 2, (80, 255, 80), -1)

        vmax = max(3.5, float(np.percentile(depth_raw, 98)))
        d_norm = np.clip(depth_raw / vmax, 0.0, 1.0)
        d_rgb = (self.cmap(d_norm)[:, :, :3] * 255.0).astype(np.uint8)
        depth_panel = cv2.resize(cv2.cvtColor(d_rgb, cv2.COLOR_RGB2BGR), (s, s), interpolation=cv2.INTER_NEAREST)

        map_panel = self._render_topdown_panel(pcd, poses)
        hud = np.hstack([bgr_panel, depth_panel, map_panel])

        # Clean top status bar
        bar = np.zeros((34, hud.shape[1], 3), dtype=np.uint8)
        bar[:] = (28, 25, 22)
        color_st = (80, 240, 100) if status == "TRACKING" else (60, 120, 255)
        txt = f"[{status}]  FPS: {fps:.1f}  |  KFs: {n_keyframes}  |  Loops: {n_loops}  |  Map Pts: {len(pcd.points):,}  |  [Q] Quit  [R] Reset"
        cv2.putText(bar, txt, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.54, color_st, 1, cv2.LINE_AA)
        cv2.putText(hud, "Live RGB + Tracks", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(hud, f"ViT Metric Depth (0-{vmax:.1f}m)", (s + 10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        frame_out = np.vstack([bar, hud])

        if self.save_video_path:
            if self._writer is None:
                os.makedirs(os.path.dirname(self.save_video_path) or ".", exist_ok=True)
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                self._writer = cv2.VideoWriter(self.save_video_path, fourcc, self.video_fps, (frame_out.shape[1], frame_out.shape[0]))
            self._writer.write(frame_out)

        if self.show_3d and update_3d:
            self._update_3d_viewer(pcd, poses)

        if self.show_2d:
            cv2.imshow("Live ViT Metric SLAM", frame_out)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                return "quit"
            if key in (ord("r"), ord("R")):
                return "reset"
        return None

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if self.show_2d:
            cv2.destroyAllWindows()
        if self._vis3d is not None:
            self._vis3d.destroy_window()
            self._vis3d = None
