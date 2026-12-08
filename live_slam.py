import argparse
import os
import time

import numpy as np

from slam.depth_estimator import ViTDepthEstimator
from slam.mapper import TSDFMapBuilder
from slam.odometry import HybridRGBDSLAMTracker
from slam.video_source import LiveVideoSource, compute_crop_intrinsics, preprocess_bgr_frame
from slam.visualizer import LiveSLAMVisualizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time Live Video to 3D Metric SLAM using Fine-Tuned ViT")
    parser.add_argument("--source", type=str, default="0", help="Camera index (0), mobile HTTP/RTSP URL, 'adb' (USB Android), video.mp4, or image directory")
    parser.add_argument("--config", type=str, default="configs/iter8.yaml", help="Model config path")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/iter8/best.pt", help="Fine-tuned checkpoint path")
    parser.add_argument("--output-dir", type=str, default="live_slam_outputs", help="Directory for PLY map, mesh & trajectory")
    parser.add_argument("--preset", type=str, default=None, choices=["replica", "mobile"], help="Camera preset intrinsics (mobile=68deg wide-edge FOV)")
    parser.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270], help="Rotate incoming frames clockwise (deg) for portrait/mounted phone")
    parser.add_argument("--hfov", type=float, default=None, help="Horizontal/wide-edge FOV (deg) if fx/fy not specified")
    parser.add_argument("--fx", type=float, default=None, help="Original camera fx in pixels")
    parser.add_argument("--fy", type=float, default=None, help="Original camera fy in pixels")
    parser.add_argument("--cx", type=float, default=None, help="Original camera cx in pixels")
    parser.add_argument("--cy", type=float, default=None, help="Original camera cy in pixels")
    parser.add_argument("--width", type=int, default=640, help="Requested webcam capture width")
    parser.add_argument("--height", type=int, default=480, help="Requested webcam capture height")
    parser.add_argument("--stride", type=int, default=1, help="Frame stride for video files / image directories")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop cleanly after N frames (0 = run until stream ends or Q)")
    parser.add_argument("--target-fps", type=float, default=0.0, help="Optional pacing cap in FPS (0 = max speed)")
    parser.add_argument("--voxel-size", type=float, default=0.015, help="TSDF voxel size in meters")
    parser.add_argument("--ema", type=float, default=0.25, help="Motion-gated temporal depth EMA strength [0..0.85]")
    parser.add_argument("--no-loop-closure", action="store_true", help="Disable ORB loop closure + pose graph optimization")
    parser.add_argument("--no-imu", action="store_true", help="Disable phone IMU motion fusion (visual-only tracking)")
    parser.add_argument("--show-3d", action="store_true", help="Open interactive non-blocking Open3D 3D map window")
    parser.add_argument("--headless", action="store_true", help="Disable GUI windows (useful over SSH/automated runs)")
    parser.add_argument("--save-video", action="store_true", help="Record HUD preview video to output_dir/hud_preview.mp4")
    args = parser.parse_args()

    estimator = ViTDepthEstimator(args.config, args.checkpoint, ema_alpha=args.ema)
    source = LiveVideoSource(
        args.source,
        width=args.width,
        height=args.height,
        stride=args.stride,
        max_frames=args.max_frames,
        target_fps=args.target_fps,
        rotate_deg=args.rotate,
    )

    if args.preset == "replica":
        args.fx = 600.0
        args.fy = 600.0
        args.cx = 599.5
        args.cy = 339.5
    fov_deg = args.hfov if args.hfov is not None else (68.0 if args.preset == "mobile" else 62.0)

    fx, fy, cx, cy = compute_crop_intrinsics(
        source.orig_w,
        source.orig_h,
        estimator.image_size,
        hfov_deg=fov_deg,
        fx=args.fx,
        fy=args.fy,
        cx=args.cx,
        cy=args.cy,
        use_max_dim_fov=(args.preset == "mobile"),
    )
    print(f"Live SLAM initialized | source={source.resolved_source!r} ({source.orig_w}x{source.orig_h}) -> crop {estimator.image_size}x{estimator.image_size} | fx={fx:.1f}, fy={fy:.1f}")

    tracker = HybridRGBDSLAMTracker(
        img_size=estimator.image_size,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        enable_loop_closure=not args.no_loop_closure,
    )
    mapper = TSDFMapBuilder(
        img_size=estimator.image_size,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        voxel_size=args.voxel_size,
    )
    save_vid = os.path.join(args.output_dir, "hud_preview.mp4") if args.save_video else None
    vis = LiveSLAMVisualizer(
        panel_size=360,
        show_2d=not args.headless,
        show_3d=args.show_3d and not args.headless,
        save_video_path=save_vid,
    )

    fps_smooth = 0.0
    processed = 0
    t_start = time.perf_counter()

    try:
        for frame_id, frame_bgr, raw_imu_delta in source.frames_with_imu():
            t0 = time.perf_counter()
            imu_delta = None if args.no_imu else raw_imu_delta
            rgb_u8, px_tensor = preprocess_bgr_frame(frame_bgr, estimator.image_size, estimator.mean, estimator.std)
            motion_rad_s = imu_delta.angular_speed_rad_s if (imu_delta is not None and imu_delta.valid) else 0.0
            depth_raw, depth_clean = estimator.predict(px_tensor, rgb_u8, motion_rad_s=motion_rad_s)

            _, kf_added, loop_closed, status = tracker.step(frame_id, rgb_u8, depth_clean, imu_delta=imu_delta)
            if loop_closed:
                pcd = mapper.rebuild_from_keyframes(tracker.keyframes)
            elif kf_added:
                pcd = mapper.integrate_keyframe(tracker.keyframes[-1], refresh_pcd=True)
            else:
                pcd = mapper.cached_pcd

            dt = max(time.perf_counter() - t0, 1e-6)
            inst_fps = 1.0 / dt
            fps_smooth = inst_fps if fps_smooth == 0.0 else 0.85 * fps_smooth + 0.15 * inst_fps
            processed += 1

            action = vis.render(
                rgb_u8=rgb_u8,
                depth_raw=depth_raw,
                tracked_pts=tracker.last_tracked_pts,
                pcd=pcd,
                poses=tracker.trajectory_poses,
                fps=fps_smooth,
                n_keyframes=len(tracker.keyframes),
                n_loops=tracker.loop_closures_count,
                status=status,
                update_3d=kf_added or loop_closed or (processed % 3 == 0),
            )
            if action == "quit":
                break
            if action == "reset":
                estimator.reset_temporal()
                source.imu_fusion.reset_tracking_state()
                tracker.reset()
                mapper.reset()
                print("[Live SLAM] Map & trajectory reset.")
    except KeyboardInterrupt:
        print("\nInterrupted by user; saving SLAM outputs...")
    finally:
        total_dt = max(time.perf_counter() - t_start, 1e-6)
        vis.close()
        source.close()
        stats = mapper.save_outputs(args.output_dir, tracker.trajectory_poses)
        print(
            f"Live SLAM finished: {processed} frames in {total_dt:.1f}s ({processed/total_dt:.1f} FPS) | "
            f"Keyframes={len(tracker.keyframes)} | LoopClosures={tracker.loop_closures_count}\n"
            f"Saved 3D map: {stats['num_points']:,} pts -> {stats['pcd_path']!r}\n"
            f"Saved 3D mesh: {stats['num_vertices']:,} verts / {stats['num_triangles']:,} tris -> {stats['mesh_path']!r}\n"
            f"Saved trajectory: {stats['traj_path']!r}"
        )


if __name__ == "__main__":
    main()
