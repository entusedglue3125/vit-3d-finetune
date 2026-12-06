# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Browser Web Studio (FastAPI + WebSocket + Three.js 3D & 2D Canvas, auto-opened in browser), paired with native Android CameraX + SensorManager companion APK (`mobile_cam_apk/`).

## Users

Computer-vision and robotics practitioner scanning indoor rooms with a handheld smartphone connected to a CUDA-enabled Linux PC running ViT metric SLAM.

## Product Purpose

Provide a unified live mapping workbench where the PC automatically discovers and links to the phone camera APK, fuses synchronized smartphone IMU motion data with fine-tuned ViT metric depth for stable 6-DoF tracking and gravity-aligned TSDF reconstruction, visualizes live 2D and 3D maps simultaneously, and allows Start/Stop/Reset Mapping control from either the PC studio or the phone's Remote Mapping toggle.

## Positioning

Combines single-port (`:8080`) synchronized MJPEG video + high-rate Android motion telemetry (`GAME_ROTATION_VECTOR`, `GYROSCOPE`, `LINEAR_ACCELERATION`, `GRAVITY`) with zero-config UDP/LAN/ADB auto-linking and bidirectional Phone ↔ PC remote mapping synchronization.

## Operating Context

Indoor scanning sessions over local Wi-Fi, mobile hotspot, or USB `adb` debugging. The operator holds or walks with the phone while viewing the PC screen (and optionally toggling mapping directly from the phone UI while away from the keyboard).

## Capabilities and Constraints

- Automatic phone discovery via UDP beacon/probe (`:8081`), USB `adb` forwarding (`:8080`), local subnet probe, or manual URL fallback.
- Synchronized bidirectional Remote Mapping ON / OFF & Reset controls between Phone APK and PC Web Studio.
- Visual-Inertial SLAM fusion using frame timestamps (`ns`) and Android `SensorManager` motion data for rotation priors, gravity alignment, fast-pan blur/EMA gating, and textureless pan hold.
- Dual live 2D (RGB + ORB/KLT tracks, metric depth heatmap, interactive XZ top-down floor map, IMU orientation/angular-rate readout) and 3D (Three.js interactive point cloud, trajectory ribbon, camera frustum, saved `.ply` mesh/point cloud loading).
- Local-only runtime (vendored Three.js assets served from FastAPI; no external cloud/CDN requirement).

## Evidence on Hand

- Fine-tuned ViT metric depth model at `configs/iter8.yaml` and `checkpoints/iter8/best.pt`.
- Existing SLAM modules under `slam/` (`depth_estimator.py`, `odometry.py`, `mapper.py`, `video_source.py`, `visualizer.py`) and saved scans under `live_slam_outputs/` (`webcam_test`, `mobile_mjpeg_test`, `replica_full`, `mp4_test`).
- Existing Android APK source under `mobile_cam_apk/` (`com.vitslam.camstream`).

## Product Principles

1. Zero manual IP setup when phone and PC share Wi-Fi or USB.
2. Phone motion data improves robustness without breaking visual-only sources (`0` webcam, `.mp4`, folders).
3. Both 2D operational clarity and interactive 3D spatial understanding remain visible together without hunting through tabs.
4. Mapping state stays strictly synchronized whether triggered on PC or remotely from the phone.
