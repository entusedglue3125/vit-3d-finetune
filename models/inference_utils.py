from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn


def predict_with_tta(
    model: nn.Module,
    pixel_values: torch.Tensor,
    use_tta: bool = False,
) -> torch.Tensor:
    """Run single-pass or batched horizontal-flip TTA inference (geometric mean in log-depth)."""
    if not use_tta:
        return model(pixel_values)
    flipped = torch.flip(pixel_values, dims=[-1])
    stacked = torch.cat([pixel_values, flipped], dim=0)
    preds = model(stacked)
    b = pixel_values.shape[0]
    d_orig = preds[:b].float().clamp_min(1e-4)
    d_flip = torch.flip(preds[b:], dims=[-1]).float().clamp_min(1e-4)
    return torch.exp(0.5 * (torch.log(d_orig) + torch.log(d_flip)))


def _fast_guided_filter(
    guide_gray_f32: np.ndarray,
    src_f32: np.ndarray,
    radius: int = 6,
    eps: float = 1e-3,
) -> np.ndarray:
    """Closed-form O(N) He et al. Guided Filter using OpenCV boxFilter (no contrib dependency)."""
    ksize = (2 * radius + 1, 2 * radius + 1)
    mean_i = cv2.boxFilter(guide_gray_f32, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(src_f32, cv2.CV_32F, ksize)
    mean_ip = cv2.boxFilter(guide_gray_f32 * src_f32, cv2.CV_32F, ksize)
    cov_ip = mean_ip - mean_i * mean_p

    mean_ii = cv2.boxFilter(guide_gray_f32 * guide_gray_f32, cv2.CV_32F, ksize)
    var_i = np.maximum(mean_ii - mean_i * mean_i, 0.0)

    a = cov_ip / (var_i + float(eps))
    b = mean_p - a * mean_i

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)
    return mean_a * guide_gray_f32 + mean_b


def guided_upsample_depth(
    depth_hw: np.ndarray,
    rgb_or_bgr_guide: np.ndarray,
    out_hw: Tuple[int, int],
    min_depth: float = 0.1,
    max_depth: float = 10.0,
    use_guided: bool = True,
    radius: int = 6,
    eps: float = 2e-3,
) -> np.ndarray:
    """Upsample metric depth (float32, meters) to out_hw with optional RGB-guided edge filtering."""
    out_h, out_w = int(out_hw[0]), int(out_hw[1])
    d_f32 = np.asarray(depth_hw, dtype=np.float32)
    if d_f32.shape[:2] != (out_h, out_w):
        d_up = cv2.resize(d_f32, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    else:
        d_up = d_f32.copy()

    if not use_guided or rgb_or_bgr_guide is None:
        return np.clip(d_up, min_depth, max_depth).astype(np.float32)

    guide = rgb_or_bgr_guide
    if guide.shape[:2] != (out_h, out_w):
        guide = cv2.resize(guide, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    if guide.ndim == 3:
        gray = cv2.cvtColor(guide, cv2.COLOR_BGR2GRAY)
    else:
        gray = guide
    gray_f = gray.astype(np.float32)
    if gray_f.max() > 1.5:
        gray_f = gray_f / 255.0

    # Filter in log-depth space to preserve metric ratios across near & far ranges
    log_d = np.log(np.clip(d_up, min_depth, max_depth))
    log_filt = _fast_guided_filter(gray_f, log_d, radius=radius, eps=eps)
    d_filt = np.exp(log_filt)
    return np.clip(d_filt, min_depth, max_depth).astype(np.float32)
