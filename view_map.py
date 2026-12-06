import argparse
import glob
import os
from typing import List, Optional, Tuple

import numpy as np
import open3d as o3d


def _discover_available_maps(root: str = "live_slam_outputs") -> List[str]:
    candidates = sorted(glob.glob(os.path.join(root, "**", "slam_map_mesh.ply"), recursive=True))
    return [os.path.dirname(p) for p in candidates]


def _resolve_target(target: str, use_points: bool) -> Tuple[str, Optional[str]]:
    if os.path.isdir(target):
        primary = "slam_map_points.ply" if use_points else "slam_map_mesh.ply"
        fallback = "slam_map_mesh.ply" if use_points else "slam_map_points.ply"
        geom_path = os.path.join(target, primary)
        if not os.path.isfile(geom_path):
            geom_path = os.path.join(target, fallback)
        traj_path = os.path.join(target, "trajectory_c2w.txt")
        return geom_path, traj_path if os.path.isfile(traj_path) else None

    parent_traj = os.path.join(os.path.dirname(target), "trajectory_c2w.txt")
    return target, parent_traj if os.path.isfile(parent_traj) else None


def _build_trajectory_lines(traj_path: str) -> Optional[o3d.geometry.LineSet]:
    arr = np.loadtxt(traj_path, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if len(arr) < 2 or arr.shape[1] != 16:
        return None
    poses = arr.reshape(-1, 4, 4)
    cam_pts = poses[:, :3, 3]
    lines = np.column_stack([np.arange(len(cam_pts) - 1), np.arange(1, len(cam_pts))])
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(cam_pts)
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.colors = o3d.utility.Vector3dVector(np.tile([[0.15, 0.9, 1.0]], (len(lines), 1)))
    return line_set


def _load_geometry(geom_path: str, force_points: bool) -> o3d.geometry.Geometry:
    if not force_points:
        mesh = o3d.io.read_triangle_mesh(geom_path)
        if len(mesh.vertices) > 0 and len(mesh.triangles) > 0:
            if not mesh.has_vertex_normals():
                mesh.compute_vertex_normals()
            return mesh
    pcd = o3d.io.read_point_cloud(geom_path)
    if len(pcd.points) == 0:
        raise RuntimeError(f"Loaded empty geometry from '{geom_path}'.")
    return pcd


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Open3D viewer for saved ViT SLAM 3D maps.")
    parser.add_argument(
        "target",
        nargs="?",
        default="live_slam_outputs/webcam_test",
        help="Output folder or .ply file path (default: live_slam_outputs/webcam_test)",
    )
    parser.add_argument("--points", action="store_true", help="View point cloud instead of triangle mesh")
    parser.add_argument("--snapshot", type=str, default=None, help="Save preview PNG and exit")
    args = parser.parse_args()

    geom_path, traj_path = _resolve_target(args.target, use_points=args.points)
    if not os.path.isfile(geom_path):
        avail = _discover_available_maps()
        hint = "\n  ".join(avail) if avail else "(none found yet — run live_slam.py first)"
        raise SystemExit(f"3D map file not found: '{geom_path}'\nAvailable map folders:\n  {hint}")

    main_geom = _load_geometry(geom_path, force_points=args.points)
    geoms: List[o3d.geometry.Geometry] = [main_geom]
    if traj_path is not None:
        traj_lines = _build_trajectory_lines(traj_path)
        if traj_lines is not None:
            geoms.append(traj_lines)
    geoms.append(o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.25, origin=[0.0, 0.0, 0.0]))

    vis = o3d.visualization.Visualizer()
    if not vis.create_window(
        window_name=f"ViT SLAM 3D Map — {geom_path}",
        width=1100,
        height=800,
        visible=args.snapshot is None,
    ):
        raise RuntimeError("Failed to create Open3D window (check DISPLAY).")

    opt = vis.get_render_option()
    opt.background_color = np.array([0.07, 0.08, 0.11])
    opt.mesh_show_back_face = True
    opt.point_size = 2.5

    for g in geoms:
        vis.add_geometry(g)

    ctr = vis.get_view_control()
    ctr.set_lookat(main_geom.get_center())
    ctr.set_front([0.15, -0.12, -0.98])
    ctr.set_up([0.0, -1.0, 0.0])
    ctr.set_zoom(0.75)

    if args.snapshot:
        vis.poll_events()
        vis.update_renderer()
        vis.capture_screen_image(args.snapshot, do_render=True)
        vis.destroy_window()
        print(f"Saved preview to {args.snapshot}")
        return

    print(f"Opened {geom_path} (drag to rotate, scroll to zoom, Ctrl+drag to pan, Q/Esc to close)")
    vis.run()
    vis.destroy_window()


if __name__ == "__main__":
    main()
