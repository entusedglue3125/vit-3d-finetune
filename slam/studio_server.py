import asyncio
import base64
from contextlib import asynccontextmanager
import gc
import glob
import json
import math
import os
import struct
import threading
import time
from typing import Dict, List, Optional, Set, Tuple

import cv2
import matplotlib
import numpy as np
import open3d as o3d
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from slam.depth_estimator import ViTDepthEstimator
from slam.imu_fusion import ImuFrameDelta
from slam.mapper import TSDFMapBuilder, densify_mesh_to_points
from slam.odometry import HybridRGBDSLAMTracker
from slam.phone_link import DiscoveredPhone, PhoneAutoDiscovery
from slam.video_source import LiveVideoSource, compute_crop_intrinsics, preprocess_bgr_frame


WEB_UI_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "web_ui"))


def pack_pointcloud_binary(
    points_xyz: np.ndarray,
    colors_rgb01: Optional[np.ndarray] = None,
    max_points: int = 240000,
) -> bytes:
    """Pack [N,3] float32 XYZ + [N,3] uint8 RGB into compact WebSocket binary payload."""
    n = len(points_xyz)
    if n == 0:
        return struct.pack("<BBHI", 0x56, 0x01, 0, 0)
    if n > max_points:
        # Uniform random index selection prevents ordered-grid stripe holes
        rng = np.random.default_rng(1234)
        idx = rng.choice(n, size=max_points, replace=False)
        idx.sort()
        points_xyz = points_xyz[idx]
        if colors_rgb01 is not None and len(colors_rgb01) >= n:
            colors_rgb01 = colors_rgb01[idx]
        n = len(points_xyz)

    xyz_f32 = np.ascontiguousarray(points_xyz, dtype=np.float32)
    if colors_rgb01 is not None and len(colors_rgb01) == n:
        c = colors_rgb01
        if c.max() <= 1.5:
            rgb_u8 = np.clip(c * 255.0, 0, 255).astype(np.uint8)
        else:
            rgb_u8 = np.clip(c, 0, 255).astype(np.uint8)
    else:
        rgb_u8 = np.full((n, 3), 200, dtype=np.uint8)
    rgb_u8 = np.ascontiguousarray(rgb_u8, dtype=np.uint8)

    header = struct.pack("<BBHI", 0x56, 0x01, 0, n)  # magic 'V', type 1 = pcd, reserved, count
    return header + xyz_f32.tobytes() + rgb_u8.tobytes()


class ConnectRequest(BaseModel):
    source: str = "auto"
    preset: str = "mobile"
    rotate: int = 0
    hfov: Optional[float] = None


class LoadMapRequest(BaseModel):
    folder: str


class RemoteCommandRequest(BaseModel):
    action: str
    cmd_seq: int = 0
    reset_seq: int = 0
    mapping_requested: Optional[bool] = None
    source_port: int = 8080


class ImuToggleRequest(BaseModel):
    enabled: Optional[bool] = None


class SlamStudioEngine:
    """Unified background engine for auto-linked VIO SLAM + 2D/3D WebSocket streaming."""

    def __init__(
        self,
        config_path: str = "configs/iter8.yaml",
        checkpoint_path: str = "checkpoints/iter8/best.pt",
        pc_port: int = 8500,
        output_root: str = "live_slam_outputs",
        auto_connect: bool = True,
        auto_map: bool = False,
        disable_model_load: bool = False,
        use_imu: bool = True,
    ) -> None:
        self.config_path = config_path
        self.checkpoint_path = checkpoint_path
        self.pc_port = int(pc_port)
        self.output_root = output_root
        self.auto_connect = bool(auto_connect)
        self.auto_map_on_connect = bool(auto_map)
        self.disable_model_load = bool(disable_model_load)
        self.use_imu_fusion: bool = bool(use_imu)

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._ws_clients: Set[WebSocket] = set()
        self._ws_lock = threading.Lock()

        self.estimator: Optional[ViTDepthEstimator] = None
        self.model_ready = False
        self.model_error: Optional[str] = None
        self.cmap = matplotlib.colormaps["turbo"]

        self.source: Optional[LiveVideoSource] = None
        self.tracker: Optional[HybridRGBDSLAMTracker] = None
        self.mapper: Optional[TSDFMapBuilder] = None
        self.current_source_str: str = ""
        self.current_preset: str = "mobile"
        self.current_rotate: int = 0
        self._manual_disconnect = False

        self.mapping_active: bool = False
        self.status_label: str = "DISCONNECTED"
        self.last_saved_dir: Optional[str] = None
        self.last_save_summary: Optional[dict] = None
        self.last_error: Optional[str] = None

        self._latest_telemetry: dict = {}
        self._latest_cloud_bin: Optional[bytes] = None
        self._cloud_seq: int = 0
        self._synced_num_points: int = 0
        self._synced_kfs: int = 0
        self._synced_loops: int = 0
        self._last_pc_sync_time: float = 0.0
        self._last_remote_cmd_seq: int = 0
        self._last_remote_reset_seq: int = 0

        self.discovery = PhoneAutoDiscovery(
            pc_port=self.pc_port,
            on_phone_discovered=self._on_phone_discovered,
            on_remote_command=self._on_remote_command,
        )

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self.discovery.start()
        if not self.disable_model_load:
            threading.Thread(target=self._load_model_worker, daemon=True).start()
        self._worker_thread = threading.Thread(target=self._slam_loop, daemon=True)
        self._worker_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self.disconnect_source(save_if_mapping=True)
        self.discovery.stop()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=3.0)
        with self._lock:
            self.mapper = None
            self.tracker = None
            self.estimator = None
            self._latest_cloud_bin = None
        gc.collect()
        try:
            if hasattr(o3d.core, "cuda") and hasattr(o3d.core.cuda, "release_cache"):
                o3d.core.cuda.release_cache()
        except Exception:
            pass

    def _load_model_worker(self) -> None:
        try:
            est = ViTDepthEstimator(self.config_path, self.checkpoint_path, ema_alpha=0.25)
            with self._lock:
                self.estimator = est
                self.model_ready = True
                self.model_error = None
        except Exception as e:
            with self._lock:
                self.model_error = str(e)

    def _on_phone_discovered(self, phone: DiscoveredPhone) -> None:
        self.discovery.push_pc_link(phone.base_url, phone.ip)
        with self._lock:
            already_connected = self.source is not None
            manual_off = self._manual_disconnect
            cur_mode = self.mapping_active
        if phone.remote_cmd_seq > 0 and phone.remote_mapping_requested and not cur_mode:
            self._last_remote_cmd_seq = phone.remote_cmd_seq
            with self._lock:
                self.mapping_active = True
        if self.auto_connect and not already_connected and not manual_off:
            def _auto_connect_worker() -> None:
                try:
                    self.connect_source(phone.video_url, preset="mobile", rotate=0)
                    if self.auto_map_on_connect:
                        self.start_mapping()
                except Exception as e:
                    with self._lock:
                        self.last_error = str(e)

            threading.Thread(target=_auto_connect_worker, daemon=True).start()

    def _on_remote_command(self, action: str, cmd_seq: int, reset_seq: int, mapping_requested: bool) -> None:
        if reset_seq > self._last_remote_reset_seq:
            self._last_remote_reset_seq = reset_seq
        if cmd_seq > self._last_remote_cmd_seq:
            self._last_remote_cmd_seq = cmd_seq
        if action == "reset":
            self.reset_mapping()
        elif action == "start":
            self.start_mapping(from_remote=True)
        elif action == "stop":
            self.stop_mapping(from_remote=True)

    def handle_remote_http_command(self, req: RemoteCommandRequest) -> dict:
        if req.reset_seq > self._last_remote_reset_seq and req.action != "reset":
            self._last_remote_reset_seq = req.reset_seq
        if req.action == "reset":
            if req.reset_seq > 0 and req.reset_seq <= self._last_remote_reset_seq:
                return self.get_state_dict()
            self._last_remote_reset_seq = max(self._last_remote_reset_seq, req.reset_seq)
            self.reset_mapping()
            return self.get_state_dict()
        if req.cmd_seq > 0 and req.cmd_seq <= self._last_remote_cmd_seq:
            return self.get_state_dict()
        self._last_remote_cmd_seq = max(self._last_remote_cmd_seq, req.cmd_seq)
        if req.action == "start":
            self.start_mapping(from_remote=True)
        elif req.action == "stop":
            self.stop_mapping(from_remote=True)
        elif req.action == "toggle":
            if self.mapping_active:
                self.stop_mapping(from_remote=True)
            else:
                self.start_mapping(from_remote=True)
        return self.get_state_dict()

    def connect_source(self, source_str: str = "auto", preset: str = "mobile", rotate: int = 0, hfov: Optional[float] = None) -> dict:
        target = source_str.strip()
        if target.lower() in ("", "auto"):
            linked = self.discovery.get_linked_phone()
            if linked is None:
                phones = self.discovery.scan_now()
                if not phones:
                    raise RuntimeError("No ViT SLAM Cam phone found on Wi-Fi or USB ADB.")
                target = phones[0]["video_url"]
            else:
                target = linked.video_url

        new_src = LiveVideoSource(target, width=640, height=480, rotate_deg=int(rotate))
        img_size = self.estimator.image_size if self.estimator else 224
        fov_deg = float(hfov) if hfov is not None else (68.0 if preset == "mobile" else 62.0)
        fx_ovr, fy_ovr, cx_ovr, cy_ovr = (None, None, None, None)
        if preset == "replica":
            fx_ovr, fy_ovr, cx_ovr, cy_ovr = 600.0, 600.0, 599.5, 339.5
        fx, fy, cx, cy = compute_crop_intrinsics(
            new_src.orig_w,
            new_src.orig_h,
            img_size,
            hfov_deg=fov_deg,
            fx=fx_ovr,
            fy=fy_ovr,
            cx=cx_ovr,
            cy=cy_ovr,
            use_max_dim_fov=(preset == "mobile"),
        )
        new_tracker = HybridRGBDSLAMTracker(img_size=img_size, fx=fx, fy=fy, cx=cx, cy=cy, enable_loop_closure=True)
        new_mapper = TSDFMapBuilder(
            img_size=img_size, fx=fx, fy=fy, cx=cx, cy=cy,
            voxel_size=0.012, trunc_voxel_multiplier=5.0, block_count=65000,
        )

        old_src: Optional[LiveVideoSource]
        with self._lock:
            old_src = self.source
            self.source = new_src
            self.tracker = new_tracker
            self.mapper = new_mapper
            self.current_source_str = new_src.resolved_source
            self.current_preset = preset
            self.current_rotate = int(rotate)
            self._manual_disconnect = False
            self.last_error = None
            self.status_label = "VIO_TRACKING" if self.mapping_active else "STANDBY"
            self._latest_cloud_bin = pack_pointcloud_binary(np.empty((0, 3), dtype=np.float32))
            self._cloud_seq += 1
            self._synced_num_points = 0
            self._synced_kfs = 0
            self._synced_loops = 0

        if old_src is not None:
            old_src.close()

        self.discovery.set_linked_url(new_src.resolved_source)
        linked = self.discovery.get_linked_phone()
        if linked is not None:
            self.discovery.push_pc_link(linked.base_url, linked.ip)
        self._push_phone_state(sync_toggle=False)
        self._broadcast_state_async(include_cloud=True)
        return self.get_state_dict()

    def disconnect_source(self, save_if_mapping: bool = True) -> dict:
        if save_if_mapping and self.mapping_active:
            self.stop_mapping(from_remote=False)
        old_src: Optional[LiveVideoSource]
        with self._lock:
            old_src = self.source
            self.source = None
            self.mapping_active = False
            self._manual_disconnect = True
            self.status_label = "DISCONNECTED"
        if old_src is not None:
            old_src.close()
        self._broadcast_state_async()
        return self.get_state_dict()

    def start_mapping(self, from_remote: bool = False) -> dict:
        with self._lock:
            if self.source is None:
                self._manual_disconnect = False
                linked = self.discovery.get_linked_phone()
                if linked is not None:
                    self.mapping_active = True
                    # Reconnect cleanly outside critical lock below
                else:
                    raise RuntimeError("Connect a phone camera, webcam, or video source first.")
            self.mapping_active = True
            self.status_label = "TRACKING"
        if self.source is None:
            self.connect_source("auto")
        self._push_phone_state(sync_toggle=not from_remote)
        self._broadcast_state_async()
        return self.get_state_dict()

    def stop_mapping(self, from_remote: bool = False, auto_save: bool = True) -> dict:
        saved_summary = None
        with self._lock:
            was_active = self.mapping_active
            self.mapping_active = False
            self.status_label = "STANDBY" if self.source is not None else "DISCONNECTED"
            if auto_save and was_active and self.mapper is not None and self.tracker is not None and len(self.tracker.keyframes) > 0:
                saved_summary = self._save_current_map_locked()
        self._push_phone_state(sync_toggle=not from_remote)
        self._broadcast_state_async()
        out = self.get_state_dict()
        if saved_summary:
            out["saved"] = saved_summary
        return out

    def reset_mapping(self) -> dict:
        with self._lock:
            if self.estimator is not None:
                self.estimator.reset_temporal()
            if self.source is not None:
                self.source.imu_fusion.reset_tracking_state()
            if self.tracker is not None:
                self.tracker.reset()
            if self.mapper is not None:
                self.mapper.reset()
            self._latest_cloud_bin = pack_pointcloud_binary(np.empty((0, 3), dtype=np.float32))
            self._cloud_seq += 1
            self._synced_num_points = 0
            self._synced_kfs = 0
            self._synced_loops = 0
            if self.source is not None:
                self.status_label = "TRACKING" if self.mapping_active else "STANDBY"
        self._push_phone_state(sync_toggle=False)
        self._broadcast_state_async(include_cloud=True)
        return self.get_state_dict()

    def save_current_map(self) -> dict:
        with self._lock:
            if self.mapper is None or self.tracker is None or len(self.tracker.keyframes) == 0:
                raise RuntimeError("No active keyframes mapped yet to save.")
            summary = self._save_current_map_locked()
        self._broadcast_state_async()
        return summary

    def _save_current_map_locked(self) -> dict:
        assert self.mapper is not None and self.tracker is not None
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_dir = os.path.join(self.output_root, f"session_{ts}")
        stats = self.mapper.save_outputs(out_dir, self.tracker.trajectory_poses)
        self.last_saved_dir = out_dir
        self.last_save_summary = stats
        return stats

    def list_saved_maps(self) -> List[dict]:
        items = []
        seen = set()
        for pat in (
            os.path.join(self.output_root, "**", "slam_map_mesh.ply"),
            os.path.join(self.output_root, "**", "slam_map_points.ply"),
        ):
            for p in sorted(glob.glob(pat, recursive=True)):
                folder = os.path.dirname(p)
                if folder in seen:
                    continue
                seen.add(folder)
                st = os.stat(p)
                items.append(
                    {
                        "name": os.path.relpath(folder, self.output_root),
                        "folder": folder,
                        "mtime": st.st_mtime,
                        "size_mb": round(st.st_size / (1024.0 * 1024.0), 2),
                    }
                )
        items.sort(key=lambda x: -x["mtime"])
        return items

    def load_saved_map(self, folder: str) -> dict:
        if self.mapping_active:
            self.stop_mapping(auto_save=False)

        abs_root = os.path.abspath(self.output_root)
        abs_folder = os.path.abspath(folder)
        if os.path.commonpath([abs_root, abs_folder]) != abs_root:
            raise ValueError("Map folder must reside under output_root.")

        pts_path = os.path.join(folder, "slam_map_points.ply")
        mesh_path = os.path.join(folder, "slam_map_mesh.ply")
        traj_path = os.path.join(folder, "trajectory_c2w.txt")

        pts_xyz = np.empty((0, 3), dtype=np.float32)
        cols = np.empty((0, 3), dtype=np.float32)
        if os.path.isfile(mesh_path):
            mesh = o3d.io.read_triangle_mesh(mesh_path)
            pts_xyz, cols = densify_mesh_to_points(mesh, target_min_points=200000)
        if os.path.isfile(pts_path):
            pcd = o3d.io.read_point_cloud(pts_path)
            p_arr = np.asarray(pcd.points, dtype=np.float32)
            c_arr = np.asarray(pcd.colors, dtype=np.float32)
            if len(pts_xyz) == 0:
                pts_xyz, cols = p_arr, c_arr
            elif len(p_arr) > 0 and len(pts_xyz) < 220000:
                pts_xyz = np.concatenate([pts_xyz, p_arr], axis=0)
                if len(c_arr) == len(p_arr) and len(cols) > 0:
                    cols = np.concatenate([cols, c_arr], axis=0)
        if len(pts_xyz) == 0:
            raise FileNotFoundError(f"No slam_map_points.ply or slam_map_mesh.ply inside {folder!r}")

        traj_xyz: List[List[float]] = []
        if os.path.isfile(traj_path):
            arr = np.loadtxt(traj_path, dtype=np.float64)
            if arr.ndim == 1 and len(arr) == 16:
                arr = arr.reshape(1, 16)
            if arr.ndim == 2 and arr.shape[1] == 16:
                poses = arr.reshape(-1, 4, 4)
                traj_xyz = [[round(float(p[0, 3]), 4), round(float(p[1, 3]), 4), round(float(p[2, 3]), 4)] for p in poses]

        packed = pack_pointcloud_binary(pts_xyz, cols, max_points=240000)
        with self._lock:
            self._latest_cloud_bin = packed
            self._cloud_seq += 1
            self._synced_num_points = int(len(pts_xyz))
            self._synced_kfs = int(len(traj_xyz))
            self._synced_loops = 0
            self.last_saved_dir = folder
            self.status_label = f"VIEWING_SAVED ({os.path.basename(folder)})"
            self._latest_telemetry = {
                "type": "telemetry",
                "mapping_active": False,
                "status": self.status_label,
                "tracking_mode": "SAVED_PLY",
                "num_points": int(len(pts_xyz)),
                "keyframes": int(len(traj_xyz)),
                "loops": 0,
                "fps": 0.0,
                "traj_xyz": traj_xyz,
                "pose": np.eye(4).reshape(-1).tolist() if not traj_xyz else None,
                "cloud_seq": self._cloud_seq,
                "loaded_folder": folder,
            }
        self._broadcast_state_async(include_cloud=True)
        return self.get_state_dict()

    def _push_phone_state(self, sync_toggle: bool = False) -> None:
        linked = self.discovery.get_linked_phone()
        if linked is None:
            return
        kfs = len(self.tracker.keyframes) if self.tracker else 0
        pts = len(self.mapper.cached_pcd.points) if self.mapper else 0
        threading.Thread(
            target=self.discovery.push_pc_state,
            args=(linked.base_url, self.mapping_active, kfs, pts, self.status_label, sync_toggle),
            daemon=True,
        ).start()

    def set_imu_fusion(self, enabled: Optional[bool] = None) -> dict:
        with self._lock:
            new_val = (not self.use_imu_fusion) if enabled is None else bool(enabled)
            if new_val and not self.use_imu_fusion and self.source is not None:
                self.source.imu_fusion.reset_tracking_state()
            self.use_imu_fusion = new_val
        self._broadcast_state_async()
        return self.get_state_dict()

    def get_state_dict(self) -> dict:
        with self._lock:
            kfs = self._synced_kfs
            loops = self._synced_loops
            pts = self._synced_num_points
            return {
                "type": "state",
                "model_ready": self.model_ready,
                "model_error": self.model_error,
                "source_connected": self.source is not None,
                "source": self.current_source_str,
                "preset": self.current_preset,
                "rotate": self.current_rotate,
                "mapping_active": self.mapping_active,
                "use_imu_fusion": self.use_imu_fusion,
                "status": self.status_label,
                "keyframes": kfs,
                "loops": loops,
                "num_points": pts,
                "last_saved_dir": self.last_saved_dir,
                "last_error": self.last_error,
                "linked_phone": self.discovery.get_linked_phone().to_dict() if self.discovery.get_linked_phone() else None,
                "phones": self.discovery.list_phones(),
                "saved_maps": self.list_saved_maps(),
            }

    def _encode_jpg_b64(self, img_bgr: np.ndarray, size: int = 360) -> str:
        if img_bgr.shape[1] != size or img_bgr.shape[0] != size:
            img_bgr = cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_LINEAR)
        ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 76])
        if not ok:
            return ""
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def _slam_loop(self) -> None:
        fps_smooth = 0.0
        last_ui_push = 0.0
        while not self._stop_event.is_set():
            with self._lock:
                src = self.source
                est = self.estimator
                trk = self.tracker
                mp = self.mapper

            if src is None:
                time.sleep(0.08)
                continue

            try:
                for frame_id, frame_bgr, imu_delta in src.frames_with_imu():
                    if self._stop_event.is_set():
                        break
                    with self._lock:
                        if self.source is not src:
                            break
                        est = self.estimator
                        trk = self.tracker
                        mp = self.mapper
                        active = self.mapping_active
                        imu_enabled = self.use_imu_fusion

                    t0 = time.perf_counter()
                    if est is None:
                        # Still loading ViT weights; send raw RGB preview cleanly
                        h, w = frame_bgr.shape[:2]
                        crop = min(h, w)
                        rgb_crop = frame_bgr[(h - crop) // 2 : (h + crop) // 2, (w - crop) // 2 : (w + crop) // 2]
                        now = time.time()
                        if now - last_ui_push > 0.08:
                            last_ui_push = now
                            self._emit_telemetry(
                                rgb_bgr=rgb_crop,
                                depth_raw=None,
                                tracked_pts=np.empty((0, 2)),
                                imu_delta=imu_delta if imu_enabled else None,
                                imu_enabled=imu_enabled,
                                pose=np.eye(4),
                                traj_poses=[],
                                pcd=None,
                                fps=0.0,
                                n_kfs=0,
                                n_loops=0,
                                status="LOADING_VIT",
                                mode="INIT",
                                mapping_active=active,
                                cloud_updated=False,
                            )
                        time.sleep(0.03)
                        continue

                    active_imu = imu_delta if imu_enabled else None
                    rgb_u8, px_tensor = preprocess_bgr_frame(frame_bgr, est.image_size, est.mean, est.std)
                    motion_rad_s = active_imu.angular_speed_rad_s if (active_imu and active_imu.valid) else 0.0
                    depth_raw, depth_clean = est.predict(px_tensor, rgb_u8, motion_rad_s=motion_rad_s)

                    cloud_updated = False
                    if active and trk is not None and mp is not None:
                        _, kf_added, loop_closed, status = trk.step(frame_id, rgb_u8, depth_clean, imu_delta=active_imu)
                        if loop_closed:
                            pcd = mp.rebuild_from_keyframes(trk.keyframes)
                            cloud_updated = True
                        elif kf_added:
                            pcd = mp.integrate_keyframe(trk.keyframes[-1], refresh_pcd=True)
                            cloud_updated = True
                        else:
                            pcd = mp.cached_pcd
                        mode = trk.tracking_mode
                        pose = trk.T_w_c
                        traj = trk.trajectory_poses
                        tracked_pts = trk.last_tracked_pts
                        n_kfs = len(trk.keyframes)
                        n_loops = trk.loop_closures_count
                        with self._lock:
                            self.status_label = status
                    else:
                        status = "STANDBY"
                        mode = "VISUAL_ONLY" if not imu_enabled else ("VIO_READY" if (active_imu and active_imu.valid) else "PREVIEW")
                        pose = trk.T_w_c if trk else np.eye(4)
                        traj = trk.trajectory_poses if trk else []
                        pcd = mp.cached_pcd if mp else None
                        tracked_pts = np.empty((0, 2))
                        n_kfs = len(trk.keyframes) if trk else 0
                        n_loops = trk.loop_closures_count if trk else 0
                        with self._lock:
                            self.status_label = status
                        time.sleep(0.025)

                    dt = max(time.perf_counter() - t0, 1e-6)
                    inst_fps = 1.0 / dt
                    fps_smooth = inst_fps if fps_smooth == 0.0 else 0.85 * fps_smooth + 0.15 * inst_fps

                    rgb_bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
                    now = time.time()
                    if cloud_updated or (now - last_ui_push) >= 0.065:
                        last_ui_push = now
                        self._emit_telemetry(
                            rgb_bgr=rgb_bgr,
                            depth_raw=depth_raw,
                            tracked_pts=tracked_pts,
                            imu_delta=active_imu,
                            imu_enabled=imu_enabled,
                            pose=pose,
                            traj_poses=traj,
                            pcd=pcd,
                            fps=fps_smooth,
                            n_kfs=n_kfs,
                            n_loops=n_loops,
                            status=status,
                            mode=mode,
                            mapping_active=active,
                            cloud_updated=cloud_updated,
                        )
                    if now - self._last_pc_sync_time >= 0.6:
                        self._last_pc_sync_time = now
                        self._push_phone_state(sync_toggle=False)
            except Exception as e:
                with self._lock:
                    self.last_error = str(e)
                    self.status_label = "STREAM_RETRY"
                time.sleep(0.4)

    def _emit_telemetry(
        self,
        rgb_bgr: np.ndarray,
        depth_raw: Optional[np.ndarray],
        tracked_pts: np.ndarray,
        imu_delta: Optional[ImuFrameDelta],
        pose: np.ndarray,
        traj_poses: List[np.ndarray],
        pcd: Optional[o3d.geometry.PointCloud],
        fps: float,
        n_kfs: int,
        n_loops: int,
        status: str,
        mode: str,
        mapping_active: bool,
        cloud_updated: bool,
        imu_enabled: bool = True,
    ) -> None:
        rgb_vis = rgb_bgr.copy()
        s = 320
        rgb_vis = cv2.resize(rgb_vis, (s, s), interpolation=cv2.INTER_LINEAR)
        if len(tracked_pts) > 0 and rgb_bgr.shape[1] > 0:
            sc = float(s) / float(rgb_bgr.shape[1])
            for pt in tracked_pts[:200]:
                cv2.circle(rgb_vis, (int(pt[0] * sc), int(pt[1] * sc)), 2, (80, 240, 140), -1)

        depth_b64 = ""
        vmax = 4.0
        if depth_raw is not None:
            vmax = max(3.0, float(np.percentile(depth_raw, 98)))
            d_norm = np.clip(depth_raw / vmax, 0.0, 1.0)
            d_rgb = (self.cmap(d_norm)[:, :, :3] * 255.0).astype(np.uint8)
            d_bgr = cv2.cvtColor(d_rgb, cv2.COLOR_RGB2BGR)
            depth_b64 = self._encode_jpg_b64(d_bgr, s)

        n_pts_actual = len(pcd.points) if pcd is not None else 0
        packed_new: Optional[bytes] = None
        if cloud_updated and pcd is not None and n_pts_actual > 0:
            pts = np.asarray(pcd.points, dtype=np.float32)
            cols = np.asarray(pcd.colors, dtype=np.float32) if pcd.has_colors() else None
            packed_new = pack_pointcloud_binary(pts, cols, max_points=240000)

        with self._lock:
            if packed_new is not None:
                self._latest_cloud_bin = packed_new
                self._cloud_seq += 1
            self._synced_num_points = n_pts_actual
            self._synced_kfs = n_kfs
            self._synced_loops = n_loops
            cloud_seq_now = self._cloud_seq

        traj_xyz = [[round(float(p[0, 3]), 4), round(float(p[1, 3]), 4), round(float(p[2, 3]), 4)] for p in traj_poses[-800:]]
        imu_dict = {
            "enabled": imu_enabled,
            "valid": bool(imu_enabled and imu_delta and imu_delta.valid),
            "hz": round(float(imu_delta.imu_hz), 1) if (imu_enabled and imu_delta) else 0.0,
            "ang_deg_s": round(math.degrees(imu_delta.angular_speed_rad_s), 1) if (imu_enabled and imu_delta) else 0.0,
            "rpy_deg": [round(v, 1) for v in imu_delta.rpy_deg] if (imu_enabled and imu_delta) else [0.0, 0.0, 0.0],
            "lin_acc": [round(float(v), 2) for v in imu_delta.lin_acc_cam] if (imu_enabled and imu_delta) else [0.0, 0.0, 0.0],
            "gravity": [round(float(v), 2) for v in imu_delta.gravity_cam] if (imu_enabled and imu_delta) else [0.0, -9.81, 0.0],
            "source": "disabled" if not imu_enabled else (imu_delta.source if imu_delta else "none"),
        }
        payload = {
            "type": "telemetry",
            "mapping_active": mapping_active,
            "use_imu_fusion": imu_enabled,
            "status": status,
            "tracking_mode": mode,
            "fps": round(fps, 1),
            "keyframes": n_kfs,
            "loops": n_loops,
            "num_points": n_pts_actual,
            "depth_vmax": round(vmax, 1),
            "rgb_b64": self._encode_jpg_b64(rgb_vis, s),
            "depth_b64": depth_b64,
            "pose": [round(float(v), 5) for v in pose.reshape(-1)],
            "traj_xyz": traj_xyz,
            "imu": imu_dict,
            "cloud_seq": cloud_seq_now,
        }
        with self._lock:
            self._latest_telemetry = payload
        self._broadcast_payload_async(payload, packed_new)

    def _broadcast_state_async(self, include_cloud: bool = False) -> None:
        state_msg = self.get_state_dict()
        cloud_bin = self._latest_cloud_bin if include_cloud else None
        self._broadcast_payload_async(state_msg, cloud_bin)

    def _broadcast_payload_async(self, json_obj: dict, binary_payload: Optional[bytes]) -> None:
        if self._loop is None:
            return
        with self._ws_lock:
            clients = list(self._ws_clients)
        if not clients:
            return
        text_msg = json.dumps(json_obj)

        async def _send_all() -> None:
            dead: List[WebSocket] = []
            for ws in clients:
                try:
                    await ws.send_text(text_msg)
                    if binary_payload is not None:
                        await ws.send_bytes(binary_payload)
                except Exception:
                    dead.append(ws)
            if dead:
                with self._ws_lock:
                    for ws in dead:
                        self._ws_clients.discard(ws)

        try:
            asyncio.run_coroutine_threadsafe(_send_all(), self._loop)
        except Exception:
            pass

    def register_ws(self, ws: WebSocket) -> None:
        with self._ws_lock:
            self._ws_clients.add(ws)

    def unregister_ws(self, ws: WebSocket) -> None:
        with self._ws_lock:
            self._ws_clients.discard(ws)


def create_studio_app(engine: SlamStudioEngine) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        engine.start(asyncio.get_running_loop())
        try:
            yield
        finally:
            engine.stop()

    app = FastAPI(title="ViT SLAM Studio", version="2.0", lifespan=lifespan)

    static_dir = os.path.join(WEB_UI_DIR, "static")
    if os.path.isdir(static_dir):
        app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(os.path.join(WEB_UI_DIR, "index.html"))

    @app.get("/api/state")
    async def api_state() -> dict:
        return engine.get_state_dict()

    @app.get("/api/maps")
    async def api_maps() -> dict:
        return {"maps": engine.list_saved_maps()}

    @app.post("/api/maps/load")
    async def api_load_map(req: LoadMapRequest) -> dict:
        try:
            return engine.load_saved_map(req.folder)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/discover")
    async def api_discover() -> dict:
        phones = await asyncio.to_thread(engine.discovery.scan_now)
        return {"phones": phones, "state": engine.get_state_dict()}

    @app.post("/api/connect")
    async def api_connect(req: ConnectRequest) -> dict:
        try:
            return await asyncio.to_thread(engine.connect_source, req.source, req.preset, req.rotate, req.hfov)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/disconnect")
    async def api_disconnect() -> dict:
        return await asyncio.to_thread(engine.disconnect_source, True)

    @app.post("/api/mapping/start")
    async def api_mapping_start() -> dict:
        try:
            return await asyncio.to_thread(engine.start_mapping, False)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/mapping/stop")
    async def api_mapping_stop() -> dict:
        return await asyncio.to_thread(engine.stop_mapping, False, True)

    @app.post("/api/mapping/reset")
    async def api_mapping_reset() -> dict:
        return await asyncio.to_thread(engine.reset_mapping)

    @app.post("/api/mapping/save")
    async def api_mapping_save() -> dict:
        try:
            return await asyncio.to_thread(engine.save_current_map)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/remote/command")
    async def api_remote_command(req: RemoteCommandRequest) -> dict:
        return engine.handle_remote_http_command(req)

    @app.post("/api/imu/toggle")
    async def api_imu_toggle(req: Optional[ImuToggleRequest] = None) -> dict:
        enabled = req.enabled if req is not None else None
        return engine.set_imu_fusion(enabled)

    @app.websocket("/ws/stream")
    async def ws_stream(ws: WebSocket) -> None:
        await ws.accept()
        engine.register_ws(ws)
        try:
            await ws.send_text(json.dumps(engine.get_state_dict()))
            with engine._lock:
                telem = dict(engine._latest_telemetry) if engine._latest_telemetry else None
                cloud_bin = engine._latest_cloud_bin
            if telem:
                await ws.send_text(json.dumps(telem))
            if cloud_bin:
                await ws.send_bytes(cloud_bin)

            while True:
                msg = await ws.receive_text()
                if msg == "ping":
                    await ws.send_text(json.dumps({"type": "pong"}))
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            engine.unregister_ws(ws)

    return app
