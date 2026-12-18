import math
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import yaml

from data.datasets import _load_image_norm_params
from models.inference_utils import guided_upsample_depth, predict_with_tta
from models.vit_model import build_model
from train import get_amp_dtype


class ViTDepthEstimator:
    """Real-time fine-tuned ViT metric depth predictor with optional flip-TTA, EMA & guided upsampling."""

    def __init__(
        self,
        config_path: str,
        checkpoint_path: str,
        ema_alpha: float = 0.25,
        edge_grad_thresh: float = 0.095,
        min_depth: float = 0.2,
        max_depth: float = 8.0,
        use_tta: bool = False,
        use_guided_upsample: bool = False,
        scale_multiplier: float = 1.0,
    ) -> None:
        with open(config_path, "r") as f:
            self.cfg = yaml.safe_load(f)

        self.image_size = int(self.cfg["model"]["image_size"])
        self.mean, self.std = _load_image_norm_params(self.cfg["model"]["backbone"])
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_amp, self.amp_dtype = get_amp_dtype(self.cfg["training"].get("precision", "bf16"))

        self.model = build_model(self.cfg).to(self.device).eval()
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"], strict=True)

        self.ema_alpha = float(np.clip(ema_alpha, 0.0, 0.85))
        self.edge_grad_thresh = float(edge_grad_thresh)
        self.min_depth = float(min_depth)
        self.max_depth = float(max_depth)
        self.use_tta = bool(use_tta)
        self.use_guided_upsample = bool(use_guided_upsample)
        self.scale_multiplier = float(scale_multiplier)

        self._prev_depth: Optional[np.ndarray] = None
        self._prev_gray: Optional[np.ndarray] = None

    def reset_temporal(self) -> None:
        self._prev_depth = None
        self._prev_gray = None

    @torch.inference_mode()
    def predict(
        self,
        pixel_tensor: torch.Tensor,
        rgb_u8: np.ndarray,
        motion_rad_s: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict raw metric depth [H,W] (meters) and boundary-filtered clean depth [H,W]."""
        px = pixel_tensor.to(self.device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=self.amp_dtype):
            pred = predict_with_tta(self.model, px, use_tta=self.use_tta)
        depth = pred[0, 0].float().cpu().numpy() * self.scale_multiplier
        if self.use_guided_upsample and rgb_u8 is not None:
            depth = guided_upsample_depth(
                depth,
                cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR),
                out_hw=rgb_u8.shape[:2],
                min_depth=self.min_depth,
                max_depth=self.max_depth,
                use_guided=True,
            )

        gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
        eff_alpha = self.ema_alpha
        if motion_rad_s > 0.0:
            # Suppress temporal depth trailing when IMU reports fast rotation
            eff_alpha = eff_alpha * math.exp(-((float(motion_rad_s) / 0.45) ** 2))
        if eff_alpha > 0.02 and self._prev_depth is not None and self._prev_gray is not None:
            # Blend temporally only on static pixels so camera panning never ghosts depth
            diff = np.abs(gray - self._prev_gray) / 18.0
            static_w = np.exp(-diff * diff) * eff_alpha
            depth = (1.0 - static_w) * depth + static_w * self._prev_depth

        self._prev_depth = depth
        self._prev_gray = gray

        # Zero-mask sharp depth discontinuity cliffs without carving sloped surfaces
        gx = np.abs(np.diff(depth, axis=1, prepend=depth[:, :1]))
        gy = np.abs(np.diff(depth, axis=0, prepend=depth[:1, :]))
        rel_jump = np.maximum(gx, gy) / np.maximum(depth, 0.2)
        edge_mask = rel_jump > self.edge_grad_thresh
        valid = (~edge_mask) & (depth >= self.min_depth) & (depth <= self.max_depth)
        depth_clean = np.where(valid, depth, 0.0).astype(np.float32)
        return depth, depth_clean
