import argparse
import os
import struct

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from data.datasets import build_dataset
from models.vit_model import build_model
from train import get_amp_dtype


def write_ply(path: str, points: np.ndarray, colors: np.ndarray) -> None:
    """Save XYZ (float32) + RGB (uint8) point cloud as binary little-endian PLY."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pts = np.asarray(points, dtype=np.float32)
    cols = np.clip(np.asarray(colors), 0, 255).astype(np.uint8)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(pts)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")

    dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("r", "u1"),
            ("g", "u1"),
            ("b", "u1"),
        ]
    )
    arr = np.empty(len(pts), dtype=dtype)
    arr["x"] = pts[:, 0]
    arr["y"] = pts[:, 1]
    arr["z"] = pts[:, 2]
    arr["r"] = cols[:, 0]
    arr["g"] = cols[:, 1]
    arr["b"] = cols[:, 2]
    with open(path, "wb") as f:
        f.write(header)
        arr.tofile(f)


def unproject_depth(
    depth_hw: np.ndarray,
    rgb_hw3: np.ndarray,
    c2w: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    valid_mask: np.ndarray | None = None,
    subsample: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Back-project depth map into world coordinates using OpenCV pinhole + c2w pose."""
    h, w = depth_hw.shape
    ys = np.arange(0, h, subsample)
    xs = np.arange(0, w, subsample)
    u, v = np.meshgrid(xs, ys)

    z = depth_hw[v, u]
    mask = np.isfinite(z) & (z > 0.1) & (z < 10.0)
    if valid_mask is not None:
        mask = mask & valid_mask[v, u]

    z = z[mask]
    u_v = u[mask].astype(np.float32)
    v_v = v[mask].astype(np.float32)

    x_c = (u_v - cx) * z / fx
    y_c = (v_v - cy) * z / fy
    pts_cam = np.stack([x_c, y_c, z], axis=-1)
    pts_world = (pts_cam @ c2w[:3, :3].T) + c2w[:3, 3]
    cols = (rgb_hw3[v, u][mask] * 255.0).astype(np.uint8)
    return pts_world, cols


def denormalize_rgb(tensor: torch.Tensor, mean, std) -> np.ndarray:
    img = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    img = img * np.array(std, dtype=np.float32) + np.array(mean, dtype=np.float32)
    return np.clip(img, 0.0, 1.0)


def voxel_downsample(pts: np.ndarray, cols: np.ndarray, voxel_size: float = 0.03) -> tuple[np.ndarray, np.ndarray]:
    """Simple numpy voxel grid filter to keep SLAM point clouds crisp and compact."""
    if len(pts) == 0:
        return pts, cols
    q = np.floor(pts / voxel_size).astype(np.int64)
    _, unique_idx = np.unique(q, axis=0, return_index=True)
    return pts[unique_idx], cols[unique_idx]


def render_single_frame_3d(
    rgb: np.ndarray,
    gt_pts: np.ndarray,
    gt_cols: np.ndarray,
    init_pts: np.ndarray,
    init_cols: np.ndarray,
    ft_pts: np.ndarray,
    ft_cols: np.ndarray,
    out_path: str,
    frame_id: str,
    ft_label: str = "Fine-Tuned",
) -> None:
    fig = plt.figure(figsize=(18, 4.8))
    ax0 = fig.add_subplot(1, 4, 1)
    ax0.imshow(rgb)
    ax0.set_title(f"Sample Input RGB\n({frame_id})")
    ax0.axis("off")

    all_pts = np.concatenate([gt_pts, ft_pts], axis=0)
    center = np.median(all_pts, axis=0)
    span = np.percentile(np.abs(all_pts - center), 95) * 1.15

    panels = [
        ("Ground Truth 3D Point Cloud", gt_pts, gt_cols, 2),
        ("Initial Un-tuned 3D Output", init_pts, init_cols, 3),
        (f"{ft_label} 3D Output", ft_pts, ft_cols, 4),
    ]
    for title, pts, cols, slot in panels:
        ax = fig.add_subplot(1, 4, slot, projection="3d")
        step = max(1, len(pts) // 8000)
        p = pts[::step]
        c = cols[::step] / 255.0
        # Camera frame view: x right, z forward (depth), -y up
        ax.scatter(p[:, 0], p[:, 2], -p[:, 1], c=c, s=1.5, depthshade=False)
        ax.set_xlim(center[0] - span, center[0] + span)
        ax.set_ylim(0.0, max(4.5, center[2] + span))
        ax.set_zlim(-center[1] - span, -center[1] + span)
        ax.view_init(elev=22, azim=-65)
        ax.set_title(title)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Depth Z (m)")
        ax.set_zlabel("-Y (m)")

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def render_slam_maps(
    gt_pts: np.ndarray,
    gt_cols: np.ndarray,
    init_pts: np.ndarray,
    init_cols: np.ndarray,
    ft_pts: np.ndarray,
    ft_cols: np.ndarray,
    cam_positions: np.ndarray,
    out_path: str,
    ft_label: str = "Fine-Tuned",
) -> None:
    """Render top-down (XY) and 3D perspective SLAM maps side by side."""
    # Replica office0 Z is vertical up in world frame
    x_min, x_max = np.percentile(gt_pts[:, 0], [1, 99])
    y_min, y_max = np.percentile(gt_pts[:, 1], [1, 99])
    pad = 0.6
    xlim = (x_min - pad, x_max + pad)
    ylim = (y_min - pad, y_max + pad)

    fig = plt.figure(figsize=(18, 10))
    entries = [
        ("Ground Truth SLAM Map", gt_pts, gt_cols, 1),
        ("Initial Un-tuned SLAM Map", init_pts, init_cols, 2),
        (f"{ft_label} SLAM Map", ft_pts, ft_cols, 3),
    ]

    for title, pts, cols, col_idx in entries:
        # Row 1: Top-down 2D SLAM map (X vs Y) + camera trajectory
        ax_top = fig.add_subplot(2, 3, col_idx)
        # Sort by Z so ceiling doesn't occlude furniture/walls in top-down plot
        z_mask = pts[:, 2] < np.percentile(gt_pts[:, 2], 82)
        p = pts[z_mask]
        c = cols[z_mask] / 255.0
        step = max(1, len(p) // 45000)
        order = np.argsort(p[::step, 2])
        p_s = p[::step][order]
        c_s = c[::step][order]
        ax_top.scatter(p_s[:, 0], p_s[:, 1], c=c_s, s=1.0, alpha=0.85, rasterized=True)
        ax_top.plot(
            cam_positions[:, 0],
            cam_positions[:, 1],
            color="cyan",
            linewidth=2.0,
            label="Camera Trajectory",
        )
        ax_top.scatter(cam_positions[0, 0], cam_positions[0, 1], color="lime", s=45, zorder=5, label="Start")
        ax_top.set_xlim(*xlim)
        ax_top.set_ylim(*ylim)
        ax_top.set_aspect("equal")
        ax_top.set_facecolor("#111318")
        ax_top.set_title(f"{title} (Top-Down)")
        ax_top.set_xlabel("World X (m)")
        ax_top.set_ylabel("World Y (m)")
        ax_top.legend(loc="upper right", fontsize=8)

        # Row 2: 3D oblique SLAM view
        ax_3d = fig.add_subplot(2, 3, col_idx + 3, projection="3d")
        step3 = max(1, len(p) // 25000)
        p3 = p[::step3]
        c3 = c[::step3]
        ax_3d.scatter(p3[:, 0], p3[:, 1], p3[:, 2], c=c3, s=0.8, depthshade=False, rasterized=True)
        ax_3d.plot(cam_positions[:, 0], cam_positions[:, 1], cam_positions[:, 2], color="cyan", linewidth=1.8)
        ax_3d.set_xlim(*xlim)
        ax_3d.set_ylim(*ylim)
        ax_3d.set_zlim(np.percentile(gt_pts[:, 2], 1) - 0.2, np.percentile(gt_pts[:, 2], 95) + 0.2)
        ax_3d.view_init(elev=35, azim=-55)
        ax_3d.set_title(f"{title} (3D View)")
        ax_3d.set_xlabel("X (m)")
        ax_3d.set_ylabel("Y (m)")
        ax_3d.set_zlabel("Z (m)")

    plt.tight_layout()
    plt.savefig(out_path, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SLAM 3D maps for Initial vs Fine-Tuned models")
    parser.add_argument("--config", type=str, default="configs/iter8.yaml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/iter8/best.pt")
    parser.add_argument("--label", type=str, default="Fine-Tuned (Iter 8)")
    parser.add_argument("--output-dir", type=str, default="slam_outputs")
    parser.add_argument("--sample-idx", type=int, default=0)
    parser.add_argument("--num-slam-frames", type=int, default=50)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_ds = build_dataset(cfg, split="val")
    use_amp, amp_dtype = get_amp_dtype(cfg["training"].get("precision", "bf16"))

    # Replica 1200x680 (fx=fy=600, cx=599.5, cy=339.5) center-cropped to 680x680 & resized to image_size
    img_size = int(cfg["model"]["image_size"])
    scale = img_size / 680.0
    fx = 600.0 * scale
    fy = 600.0 * scale
    cx = img_size / 2.0
    cy = img_size / 2.0

    m_init = build_model(cfg).to(device).eval()
    m_ft = build_model(cfg).to(device).eval()
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    m_ft.load_state_dict(ckpt["model_state_dict"])

    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Single sample image 3D point cloud comparison (in camera frame: c2w = I)
    sample = val_ds[args.sample_idx]
    px = sample["pixel_values"].unsqueeze(0).to(device)
    gt_d = sample["depth"][0].numpy()
    gt_mask = sample["valid_mask"][0].numpy()
    rgb = denormalize_rgb(sample["pixel_values"], val_ds.mean, val_ds.std)

    with torch.inference_mode():
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            init_d = m_init(px)[0, 0].float().cpu().numpy()
            ft_d = m_ft(px)[0, 0].float().cpu().numpy()

    eye = np.eye(4, dtype=np.float32)
    s_gt_pts, s_gt_cols = unproject_depth(gt_d, rgb, eye, fx, fy, cx, cy, gt_mask, subsample=1)
    s_init_pts, s_init_cols = unproject_depth(init_d, rgb, eye, fx, fy, cx, cy, None, subsample=1)
    s_ft_pts, s_ft_cols = unproject_depth(ft_d, rgb, eye, fx, fy, cx, cy, None, subsample=1)

    fid = sample["frame_id"]
    write_ply(os.path.join(args.output_dir, f"single_{fid}_gt.ply"), s_gt_pts, s_gt_cols)
    write_ply(os.path.join(args.output_dir, f"single_{fid}_initial.ply"), s_init_pts, s_init_cols)
    write_ply(os.path.join(args.output_dir, f"single_{fid}_finetuned.ply"), s_ft_pts, s_ft_cols)
    render_single_frame_3d(
        rgb,
        s_gt_pts,
        s_gt_cols,
        s_init_pts,
        s_init_cols,
        s_ft_pts,
        s_ft_cols,
        os.path.join(args.output_dir, f"single_{fid}_3d_compare.png"),
        fid,
        ft_label=args.label,
    )

    # 2. Multi-frame SLAM map across office0 trajectory
    slam_indices = np.linspace(0, len(val_ds) - 1, args.num_slam_frames, dtype=int)
    gt_pts_all, gt_cols_all = [], []
    init_pts_all, init_cols_all = [], []
    ft_pts_all, ft_cols_all = [], []
    cam_positions = []

    with torch.inference_mode():
        for idx in slam_indices:
            item = val_ds[int(idx)]
            px_i = item["pixel_values"].unsqueeze(0).to(device)
            rgb_i = denormalize_rgb(item["pixel_values"], val_ds.mean, val_ds.std)
            c2w = item["pose"].numpy()
            cam_positions.append(c2w[:3, 3])

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                init_d_i = m_init(px_i)[0, 0].float().cpu().numpy()
                ft_d_i = m_ft(px_i)[0, 0].float().cpu().numpy()

            gp, gc = unproject_depth(
                item["depth"][0].numpy(), rgb_i, c2w, fx, fy, cx, cy, item["valid_mask"][0].numpy(), subsample=2
            )
            ip, ic = unproject_depth(init_d_i, rgb_i, c2w, fx, fy, cx, cy, None, subsample=2)
            fp, fc = unproject_depth(ft_d_i, rgb_i, c2w, fx, fy, cx, cy, None, subsample=2)

            gt_pts_all.append(gp)
            gt_cols_all.append(gc)
            init_pts_all.append(ip)
            init_cols_all.append(ic)
            ft_pts_all.append(fp)
            ft_cols_all.append(fc)

    gt_pts, gt_cols = voxel_downsample(np.concatenate(gt_pts_all), np.concatenate(gt_cols_all), 0.025)
    init_pts, init_cols = voxel_downsample(np.concatenate(init_pts_all), np.concatenate(init_cols_all), 0.025)
    ft_pts, ft_cols = voxel_downsample(np.concatenate(ft_pts_all), np.concatenate(ft_cols_all), 0.025)
    cam_positions = np.stack(cam_positions, axis=0)

    write_ply(os.path.join(args.output_dir, "slam_map_gt.ply"), gt_pts, gt_cols)
    write_ply(os.path.join(args.output_dir, "slam_map_initial.ply"), init_pts, init_cols)
    write_ply(os.path.join(args.output_dir, "slam_map_finetuned.ply"), ft_pts, ft_cols)
    render_slam_maps(
        gt_pts,
        gt_cols,
        init_pts,
        init_cols,
        ft_pts,
        ft_cols,
        cam_positions,
        os.path.join(args.output_dir, "slam_map_comparison.png"),
        ft_label=args.label,
    )

    print(f"Single-frame 3D clouds saved for {fid}: GT={len(s_gt_pts)}, Initial={len(s_init_pts)}, FineTuned={len(s_ft_pts)}")
    print(f"SLAM map ({args.num_slam_frames} posed frames, 2.5cm voxels): GT={len(gt_pts)}, Initial={len(init_pts)}, FineTuned={len(ft_pts)}")
    print(f"Saved outputs to {args.output_dir!r}")


if __name__ == "__main__":
    main()
