import glob
import math
import os
import threading
import time
from typing import Iterator, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torchvision.transforms.functional as TF


def compute_crop_intrinsics(
    orig_w: int,
    orig_h: int,
    image_size: int,
    hfov_deg: float = 62.0,
    fx: Optional[float] = None,
    fy: Optional[float] = None,
    cx: Optional[float] = None,
    cy: Optional[float] = None,
) -> Tuple[float, float, float, float]:
    """Compute exact pinhole intrinsics after center-square crop and resize to image_size."""
    crop_side = min(orig_w, orig_h)
    scale = float(image_size) / float(crop_side)

    if fx is None:
        fx_orig = (orig_w * 0.5) / math.tan(math.radians(hfov_deg) * 0.5)
    else:
        fx_orig = float(fx)
    fy_orig = float(fy) if fy is not None else fx_orig

    crop_left = (orig_w - crop_side) * 0.5
    crop_top = (orig_h - crop_side) * 0.5
    cx_orig = float(cx) if cx is not None else (orig_w * 0.5 - 0.5)
    cy_orig = float(cy) if cy is not None else (orig_h * 0.5 - 0.5)

    fx_out = fx_orig * scale
    fy_out = fy_orig * scale
    cx_out = (cx_orig - crop_left) * scale
    cy_out = (cy_orig - crop_top) * scale
    return fx_out, fy_out, cx_out, cy_out


def preprocess_bgr_frame(
    frame_bgr: np.ndarray,
    image_size: int,
    mean: Sequence[float],
    std: Sequence[float],
) -> Tuple[np.ndarray, torch.Tensor]:
    """Center-square-crop BGR camera frame -> (rgb_u8 [H,W,3], normalized tensor [1,3,H,W])."""
    h, w = frame_bgr.shape[:2]
    crop_side = min(w, h)
    left = (w - crop_side) // 2
    top = (h - crop_side) // 2
    crop_bgr = frame_bgr[top : top + crop_side, left : left + crop_side]
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    resized_rgb = np.array(
        Image.fromarray(crop_rgb).resize((image_size, image_size), Image.Resampling.BILINEAR),
        copy=True,
    )
    tensor = TF.to_tensor(resized_rgb)
    tensor = TF.normalize(tensor, mean=list(mean), std=list(std))
    return resized_rgb, tensor.unsqueeze(0)


class LiveVideoSource:
    """Unified source for webcams (/dev/video*), RTSP/HTTP streams, video files, or image folders."""

    def __init__(
        self,
        source: str,
        width: int = 640,
        height: int = 480,
        stride: int = 1,
        max_frames: int = 0,
        target_fps: float = 0.0,
    ) -> None:
        self.source_raw = str(source)
        self.stride = max(1, int(stride))
        self.max_frames = int(max_frames)
        self.target_fps = float(target_fps)
        self.is_live_camera = False
        self.is_folder = False

        self._cap: Optional[cv2.VideoCapture] = None
        self._image_paths: list[str] = []
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_seq = 0

        if os.path.isdir(self.source_raw):
            self.is_folder = True
            exts = ("frame*.jpg", "frame*.png", "*.jpg", "*.jpeg", "*.png")
            for pat in exts:
                hits = sorted(glob.glob(os.path.join(self.source_raw, pat)))
                if hits:
                    self._image_paths = hits[:: self.stride]
                    break
            if not self._image_paths:
                raise FileNotFoundError(f"No image frames found under directory {self.source_raw!r}")
            sample = cv2.imread(self._image_paths[0])
            if sample is None:
                raise IOError(f"Failed to read first image {self._image_paths[0]!r}")
            self.orig_h, self.orig_w = sample.shape[:2]
        else:
            src_arg: int | str = int(self.source_raw) if self.source_raw.isdigit() else self.source_raw
            self.is_live_camera = isinstance(src_arg, int) or self.source_raw.startswith(("rtsp://", "http://", "https://"))
            self._cap = cv2.VideoCapture(src_arg)
            if not self._cap.isOpened():
                raise RuntimeError(f"Unable to open video source {self.source_raw!r}")
            if isinstance(src_arg, int):
                self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ret, first = self._cap.read()
            if not ret or first is None:
                self._cap.release()
                raise RuntimeError(f"Failed to read initial frame from {self.source_raw!r}")
            self.orig_h, self.orig_w = first.shape[:2]
            self._latest_frame = first
            self._frame_seq = 1
            if self.is_live_camera:
                self._thread = threading.Thread(target=self._grab_loop, daemon=True)
                self._thread.start()

    def _grab_loop(self) -> None:
        assert self._cap is not None
        while not self._stop_event.is_set():
            ret, frame = self._cap.read()
            if not ret or frame is None:
                time.sleep(0.005)
                continue
            with self._lock:
                self._latest_frame = frame
                self._frame_seq += 1

    def frames(self) -> Iterator[Tuple[int, np.ndarray]]:
        """Yield (frame_index, frame_bgr) cleanly without stale webcam backlog."""
        count = 0
        last_seen_seq = -1
        t_prev = time.perf_counter()

        if self.is_folder:
            for path in self._image_paths:
                if self.max_frames > 0 and count >= self.max_frames:
                    break
                frame = cv2.imread(path)
                if frame is None:
                    continue
                yield count, frame
                count += 1
                if self.target_fps > 0:
                    dt = time.perf_counter() - t_prev
                    delay = (1.0 / self.target_fps) - dt
                    if delay > 0:
                        time.sleep(delay)
                    t_prev = time.perf_counter()
            return

        if self.is_live_camera:
            while not self._stop_event.is_set():
                if self.max_frames > 0 and count >= self.max_frames:
                    break
                frame = None
                with self._lock:
                    if self._latest_frame is not None and self._frame_seq != last_seen_seq:
                        frame = self._latest_frame.copy()
                        last_seen_seq = self._frame_seq
                if frame is None:
                    time.sleep(0.003)
                    continue
                yield count, frame
                count += 1
                if self.target_fps > 0:
                    dt = time.perf_counter() - t_prev
                    delay = (1.0 / self.target_fps) - dt
                    if delay > 0:
                        time.sleep(delay)
                    t_prev = time.perf_counter()
            return

        # Finite video file: yield sequentially respecting stride
        assert self._cap is not None
        raw_idx = 0
        if self._latest_frame is not None:
            yield 0, self._latest_frame
            count = 1
            raw_idx = 1
        while True:
            if self.max_frames > 0 and count >= self.max_frames:
                break
            ret, frame = self._cap.read()
            if not ret or frame is None:
                break
            if raw_idx % self.stride == 0:
                yield count, frame
                count += 1
                if self.target_fps > 0:
                    dt = time.perf_counter() - t_prev
                    delay = (1.0 / self.target_fps) - dt
                    if delay > 0:
                        time.sleep(delay)
                    t_prev = time.perf_counter()
            raw_idx += 1

    def close(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self._cap is not None:
            self._cap.release()
