from abc import ABC, abstractmethod
from glob import glob
import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from transformers import AutoImageProcessor


def _load_image_norm_params(backbone: str) -> Tuple[List[float], List[float]]:
    """Load mean/std from the backbone's Hugging Face image processor with safe fallback."""
    try:
        proc = AutoImageProcessor.from_pretrained(backbone)
        return list(proc.image_mean), list(proc.image_std)
    except Exception:
        return [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class BaseRGBDDataset(Dataset, ABC):
    """Abstract lazy-loading RGB-D + Pose dataset for ViT fine-tuning."""

    def __init__(
        self,
        root: str,
        scenes: Sequence[str],
        backbone: str,
        image_size: int = 224,
        depth_scale: float = 6553.5,
        min_depth: float = 0.1,
        max_depth: float = 10.0,
        augment: bool = False,
        random_crop: bool = False,
        color_jitter: Optional[Dict[str, float]] = None,
        scale_range: Optional[Sequence[float]] = None,
        scale_prob: float = 0.7,
        scale_log_uniform: bool = False,
        return_pair: bool = False,
        pair_max_gap: int = 2,
    ) -> None:
        super().__init__()
        self.root = root
        self.scenes = list(scenes)
        self.image_size = int(image_size)
        self.depth_scale = float(depth_scale)
        self.min_depth = float(min_depth)
        self.max_depth = float(max_depth)
        self.augment = augment
        self.random_crop = bool(random_crop) and self.augment
        self.scale_range: Optional[Tuple[float, float]] = None
        if self.augment and scale_range is not None and len(scale_range) == 2:
            s_min, s_max = float(scale_range[0]), float(scale_range[1])
            if 0.2 <= s_min <= s_max <= 2.0:
                self.scale_range = (s_min, s_max)
        self.scale_prob = float(scale_prob)
        self.scale_log_uniform = bool(scale_log_uniform)
        self.return_pair = bool(return_pair) and self.augment
        self.pair_max_gap = max(1, int(pair_max_gap))
        self.color_jitter = None
        if self.augment and isinstance(color_jitter, dict):
            b = float(color_jitter.get("brightness", 0.0))
            c = float(color_jitter.get("contrast", 0.0))
            s = float(color_jitter.get("saturation", 0.0))
            h = float(color_jitter.get("hue", 0.0))
            if any(v > 0.0 for v in (b, c, s, h)):
                self.color_jitter = T.ColorJitter(brightness=b, contrast=c, saturation=s, hue=h)
        self.mean, self.std = _load_image_norm_params(backbone)
        self.samples: List[Dict[str, Any]] = self._discover_samples()
        if not self.samples:
            raise FileNotFoundError(
                f"No samples found for scenes={self.scenes} under root={self.root!r}"
            )
        # Map each scene to its sample index range for adjacent temporal pair sampling
        self._scene_bounds: Dict[str, Tuple[int, int]] = {}
        for i, smp in enumerate(self.samples):
            sc = smp["scene"]
            if sc not in self._scene_bounds:
                self._scene_bounds[sc] = (i, i)
            else:
                self._scene_bounds[sc] = (self._scene_bounds[sc][0], i)

    @abstractmethod
    def _discover_samples(self) -> List[Dict[str, Any]]:
        """Return lightweight sample metadata dicts (paths/indices only, no images in RAM)."""

    @abstractmethod
    def _load_frame(self, sample: Dict[str, Any]) -> Tuple[Image.Image, np.ndarray, np.ndarray]:
        """Lazily read (rgb_pil, depth_meters_hw, pose_4x4) for a single sample."""

    def __len__(self) -> int:
        return len(self.samples)

    def _transform_frame(
        self,
        rgb_pil: Image.Image,
        depth_m: np.ndarray,
        geom_params: Tuple[int, float, int, int, int, int, int, int, int, int, bool],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        crop_side, actual_scale, left, take_w, pad_l, pad_r, top, take_h, pad_t, pad_b, do_flip = geom_params

        if pad_l == 0 and pad_r == 0 and pad_t == 0 and pad_b == 0:
            rgb_crop = rgb_pil.crop((left, top, left + crop_side, top + crop_side))
            depth_crop = depth_m[top : top + crop_side, left : left + crop_side]
        else:
            rgb_np = np.asarray(rgb_pil)[top : top + take_h, left : left + take_w]
            depth_sub = depth_m[top : top + take_h, left : left + take_w]
            rgb_padded = cv2.copyMakeBorder(rgb_np, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
            rgb_crop = Image.fromarray(rgb_padded)
            depth_crop = cv2.copyMakeBorder(
                depth_sub, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=0.0
            )

        rgb_resized = rgb_crop.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        depth_resized = cv2.resize(
            depth_crop, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST
        )
        if actual_scale != 1.0:
            # Pinhole perspective invariance: zooming in by 1/s scales metric depth by s
            depth_resized = depth_resized * actual_scale

        if do_flip:
            rgb_resized = TF.hflip(rgb_resized)
            depth_resized = np.ascontiguousarray(depth_resized[:, ::-1])

        if self.color_jitter is not None:
            rgb_resized = self.color_jitter(rgb_resized)

        img_tensor = TF.to_tensor(rgb_resized)  # [3, H, W] in [0, 1]
        img_tensor = TF.normalize(img_tensor, mean=self.mean, std=self.std)

        depth_tensor = torch.from_numpy(depth_resized).float().unsqueeze(0)  # [1, H, W]
        valid_mask = (
            torch.isfinite(depth_tensor)
            & (depth_tensor >= self.min_depth)
            & (depth_tensor <= self.max_depth)
        )
        depth_tensor = torch.where(valid_mask, depth_tensor, torch.zeros_like(depth_tensor))
        return img_tensor, depth_tensor, valid_mask

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        rgb_pil, depth_m, pose = self._load_frame(sample)

        # Square crop (optional canonical pinhole scale zoom + random offset during training, else center)
        w, h = rgb_pil.size
        base_side = min(w, h)
        scale = 1.0
        if self.scale_range is not None and torch.rand(1).item() < self.scale_prob:
            s_min, s_max = self.scale_range
            if self.scale_log_uniform:
                log_s = float(torch.empty(1).uniform_(math.log(s_min), math.log(s_max)).item())
                scale = math.exp(log_s)
            else:
                scale = float(torch.empty(1).uniform_(s_min, s_max).item())
        crop_side = max(32, int(round(base_side * scale)))
        actual_scale = crop_side / float(base_side)

        def _span_and_pad(dim_size: int) -> Tuple[int, int, int, int]:
            if dim_size >= crop_side:
                extra = dim_size - crop_side
                off = int(torch.randint(0, extra + 1, (1,)).item()) if (self.random_crop and extra > 0) else extra // 2
                return off, crop_side, 0, 0
            extra = crop_side - dim_size
            pad_a = int(torch.randint(0, extra + 1, (1,)).item()) if (self.random_crop and extra > 0) else extra // 2
            return 0, dim_size, pad_a, extra - pad_a

        left, take_w, pad_l, pad_r = _span_and_pad(w)
        top, take_h, pad_t, pad_b = _span_and_pad(h)
        do_flip = bool(self.augment and torch.rand(1).item() < 0.5)
        geom_params = (crop_side, actual_scale, left, take_w, pad_l, pad_r, top, take_h, pad_t, pad_b, do_flip)

        img_tensor, depth_tensor, valid_mask = self._transform_frame(rgb_pil, depth_m, geom_params)
        out: Dict[str, Any] = {
            "pixel_values": img_tensor,
            "depth": depth_tensor,
            "valid_mask": valid_mask,
            "pose": torch.from_numpy(pose).float(),
            "scene": sample["scene"],
            "frame_id": sample["frame_id"],
        }

        if self.return_pair:
            lo, hi = self._scene_bounds[sample["scene"]]
            gap = int(torch.randint(1, self.pair_max_gap + 1, (1,)).item())
            next_idx = idx + gap if (idx + gap) <= hi else max(lo, idx - gap)
            rgb_next, depth_next, _ = self._load_frame(self.samples[next_idx])
            px_next, d_next, m_next = self._transform_frame(rgb_next, depth_next, geom_params)
            out["pixel_values_next"] = px_next
            out["depth_next"] = d_next
            out["valid_mask_next"] = m_next

        return out


class ReplicaDataset(BaseRGBDDataset):
    """Replica dataset loader (results/frame*.jpg, results/depth*.png, traj.txt)."""

    def _discover_samples(self) -> List[Dict[str, Any]]:
        samples: List[Dict[str, Any]] = []
        for scene in self.scenes:
            scene_dir = os.path.join(self.root, scene)
            rgb_paths = sorted(glob(os.path.join(scene_dir, "results", "frame*.jpg")))
            depth_paths = sorted(glob(os.path.join(scene_dir, "results", "depth*.png")))
            traj_path = os.path.join(scene_dir, "traj.txt")

            poses: Optional[np.ndarray] = None
            if os.path.isfile(traj_path):
                raw_poses = np.loadtxt(traj_path, dtype=np.float32)
                if raw_poses.ndim == 1:
                    raw_poses = raw_poses[None, :]
                poses = raw_poses.reshape(-1, 4, 4)

            n = min(len(rgb_paths), len(depth_paths))
            for i in range(n):
                pose = poses[i] if poses is not None and i < len(poses) else np.eye(4, dtype=np.float32)
                samples.append(
                    {
                        "scene": scene,
                        "frame_id": os.path.splitext(os.path.basename(rgb_paths[i]))[0],
                        "rgb_path": rgb_paths[i],
                        "depth_path": depth_paths[i],
                        "pose": pose,
                    }
                )
        return samples

    def _load_frame(self, sample: Dict[str, Any]) -> Tuple[Image.Image, np.ndarray, np.ndarray]:
        rgb = Image.open(sample["rgb_path"]).convert("RGB")
        depth_raw = cv2.imread(sample["depth_path"], cv2.IMREAD_UNCHANGED)
        if depth_raw is None:
            raise IOError(f"Failed to read depth image: {sample['depth_path']}")
        depth_m = depth_raw.astype(np.float32) / self.depth_scale
        return rgb, depth_m, sample["pose"]


class ScanNetppDataset(BaseRGBDDataset):
    """Phase 2 adapter for ScanNet++ v2 (iphone/rgb, iphone/depth, iphone/pose_intrinsic_imu.json)."""

    def _discover_samples(self) -> List[Dict[str, Any]]:
        samples: List[Dict[str, Any]] = []
        for scene in self.scenes:
            scene_dir = os.path.join(self.root, scene, "iphone")
            rgb_paths = sorted(glob(os.path.join(scene_dir, "rgb", "*.jpg")))
            depth_dir = os.path.join(scene_dir, "depth")
            pose_json = os.path.join(scene_dir, "pose_intrinsic_imu.json")
            pose_map = {}
            if os.path.isfile(pose_json):
                with open(pose_json, "r") as f:
                    pose_map = json.load(f)

            for rgb_p in rgb_paths:
                stem = os.path.splitext(os.path.basename(rgb_p))[0]
                depth_p = os.path.join(depth_dir, f"{stem}.png")
                if not os.path.isfile(depth_p):
                    continue
                pose = np.array(
                    pose_map.get(stem, {}).get("aligned_pose", np.eye(4)), dtype=np.float32
                ).reshape(4, 4)
                samples.append(
                    {
                        "scene": scene,
                        "frame_id": stem,
                        "rgb_path": rgb_p,
                        "depth_path": depth_p,
                        "pose": pose,
                    }
                )
        return samples

    def _load_frame(self, sample: Dict[str, Any]) -> Tuple[Image.Image, np.ndarray, np.ndarray]:
        rgb = Image.open(sample["rgb_path"]).convert("RGB")
        depth_raw = cv2.imread(sample["depth_path"], cv2.IMREAD_UNCHANGED)
        if depth_raw is None:
            raise IOError(f"Failed to read depth image: {sample['depth_path']}")
        # ScanNet++ iPhone depth is stored in millimeters (uint16)
        depth_m = depth_raw.astype(np.float32) / 1000.0
        return rgb, depth_m, sample["pose"]


DATASET_REGISTRY = {
    "replica": ReplicaDataset,
    "scannetpp": ScanNetppDataset,
}


def build_dataset(cfg: Dict[str, Any], split: str = "train") -> BaseRGBDDataset:
    """Instantiate train or val dataset from config."""
    ds_cfg = cfg["dataset"]
    name = ds_cfg["name"].lower()
    if name not in DATASET_REGISTRY:
        raise ValueError(f"Unknown dataset '{name}'. Available: {list(DATASET_REGISTRY)}")

    scenes = ds_cfg["train_scenes"] if split == "train" else ds_cfg["val_scenes"]
    aug_cfg = (ds_cfg.get("augmentations") or ds_cfg) if split == "train" else {}
    return DATASET_REGISTRY[name](
        root=ds_cfg["root"],
        scenes=scenes,
        backbone=cfg["model"]["backbone"],
        image_size=cfg["model"]["image_size"],
        depth_scale=ds_cfg.get("depth_scale", 6553.5),
        min_depth=ds_cfg.get("min_depth", 0.1),
        max_depth=ds_cfg.get("max_depth", 10.0),
        augment=(split == "train"),
        random_crop=bool(aug_cfg.get("random_crop", False)),
        color_jitter=aug_cfg.get("color_jitter"),
        scale_range=aug_cfg.get("scale_range"),
        scale_prob=float(aug_cfg.get("scale_prob", 0.7)),
        scale_log_uniform=bool(aug_cfg.get("scale_log_uniform", False)),
        return_pair=bool(cfg.get("training", {}).get("temporal_weight", 0.0) > 0.0 and split == "train"),
        pair_max_gap=int(cfg.get("training", {}).get("temporal_max_gap", 2)),
    )


def create_synthetic_replica_smoke_data(
    root: str,
    scenes: Sequence[str] = ("room0", "office0"),
    num_frames: int = 8,
    height: int = 240,
    width: int = 320,
    depth_scale: float = 6553.5,
) -> str:
    """Create a tiny Replica-formatted synthetic RGB-D dataset for smoke testing."""
    rng = np.random.default_rng(42)
    yy, xx = np.meshgrid(np.linspace(0, 1, height), np.linspace(0, 1, width), indexing="ij")
    for scene in scenes:
        res_dir = os.path.join(root, scene, "results")
        os.makedirs(res_dir, exist_ok=True)
        poses = []
        for idx in range(num_frames):
            phase = idx * 0.25
            r = np.clip((0.5 + 0.4 * np.sin(xx * 6.0 + phase)) * 255, 0, 255).astype(np.uint8)
            g = np.clip((0.5 + 0.4 * np.cos(yy * 5.0 - phase)) * 255, 0, 255).astype(np.uint8)
            b = np.clip((0.4 + 0.3 * np.sin((xx + yy) * 4.0)) * 255, 0, 255).astype(np.uint8)
            rgb = np.stack([r, g, b], axis=-1)
            Image.fromarray(rgb).save(os.path.join(res_dir, f"frame{idx:06d}.jpg"))

            depth_m = 1.5 + 2.0 * yy + 0.5 * np.sin(xx * 3.14 + phase) + rng.normal(0, 0.02, (height, width))
            depth_m = np.clip(depth_m, 0.3, 8.0)
            depth_u16 = (depth_m * depth_scale).astype(np.uint16)
            cv2.imwrite(os.path.join(res_dir, f"depth{idx:06d}.png"), depth_u16)

            pose = np.eye(4, dtype=np.float32)
            pose[0, 3] = idx * 0.05
            poses.append(pose.reshape(-1))
        np.savetxt(os.path.join(root, scene, "traj.txt"), np.stack(poses, axis=0))
    return root
