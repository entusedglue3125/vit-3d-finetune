import os
from typing import Sequence, Tuple

import numpy as np
import open3d as o3d

from slam.odometry import Keyframe


def densify_mesh_to_points(
    mesh: o3d.geometry.TriangleMesh,
    target_min_points: int = 160000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized barycentric triangle subdivision producing dense surface points + RGB."""
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    tris = np.asarray(mesh.triangles, dtype=np.int64)
    if len(verts) == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.float32)
    if mesh.has_vertex_colors():
        cols = np.asarray(mesh.vertex_colors, dtype=np.float32)
        if cols.max() > 1.5:
            cols = cols / 255.0
        cols = np.clip(cols, 0.0, 1.0)
    else:
        cols = np.full((len(verts), 3), 0.78, dtype=np.float32)

    if len(tris) == 0:
        return verts, cols

    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    c0, c1, c2 = cols[tris[:, 0]], cols[tris[:, 1]], cols[tris[:, 2]]

    pts_parts = [
        verts,
        0.5 * (v0 + v1),
        0.5 * (v1 + v2),
        0.5 * (v2 + v0),
        (v0 + v1 + v2) / 3.0,
    ]
    col_parts = [
        cols,
        0.5 * (c0 + c1),
        0.5 * (c1 + c2),
        0.5 * (c2 + c0),
        (c0 + c1 + c2) / 3.0,
    ]

    cur_count = len(verts) + 4 * len(tris)
    if cur_count < target_min_points and len(tris) > 0:
        # Add 3 interior barycentric samples per triangle for tight continuous fill
        pts_parts.extend([
            0.6 * v0 + 0.2 * v1 + 0.2 * v2,
            0.2 * v0 + 0.6 * v1 + 0.2 * v2,
            0.2 * v0 + 0.2 * v1 + 0.6 * v2,
        ])
        col_parts.extend([
            0.6 * c0 + 0.2 * c1 + 0.2 * c2,
            0.2 * c0 + 0.6 * c1 + 0.2 * c2,
            0.2 * c0 + 0.2 * c1 + 0.6 * c2,
        ])

    cur_count2 = cur_count + (3 * len(tris) if cur_count < target_min_points else 0)
    if cur_count2 < target_min_points and len(tris) > 0:
        # Second edge-third pass for smaller scans (e.g. single-angle webcam captures)
        pts_parts.extend([
            (2.0 * v0 + v1) / 3.0,
            (v0 + 2.0 * v1) / 3.0,
            (2.0 * v1 + v2) / 3.0,
            (v1 + 2.0 * v2) / 3.0,
            (2.0 * v2 + v0) / 3.0,
            (v2 + 2.0 * v0) / 3.0,
        ])
        col_parts.extend([
            (2.0 * c0 + c1) / 3.0,
            (c0 + 2.0 * c1) / 3.0,
            (2.0 * c1 + c2) / 3.0,
            (c1 + 2.0 * c2) / 3.0,
            (2.0 * c2 + c0) / 3.0,
            (c2 + 2.0 * c0) / 3.0,
        ])

    return np.concatenate(pts_parts, axis=0), np.concatenate(col_parts, axis=0)


class TSDFMapBuilder:
    """Real-time GPU-accelerated VoxelBlockGrid TSDF 3D mapper with loop-closure rebuild."""

    def __init__(
        self,
        img_size: int,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        voxel_size: float = 0.012,
        trunc_voxel_multiplier: float = 5.0,
        depth_trunc: float = 7.5,
        block_count: int = 65000,
    ) -> None:
        self.img_size = int(img_size)
        K = np.array(
            [[float(fx), 0.0, float(cx)], [0.0, float(fy), float(cy)], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self.intrinsic_t = o3d.core.Tensor(K, o3d.core.float64, o3d.core.Device("CPU:0"))
        self.device = (
            o3d.core.Device("CUDA:0") if o3d.core.cuda.is_available() else o3d.core.Device("CPU:0")
        )
        self.voxel_size = float(voxel_size)
        self.trunc_voxel_multiplier = float(trunc_voxel_multiplier)
        self.depth_trunc = float(depth_trunc)
        self.block_count = int(block_count)

        self.vbg = self._new_volume()
        self.cached_pcd = o3d.geometry.PointCloud()

    def _new_volume(self) -> o3d.t.geometry.VoxelBlockGrid:
        return o3d.t.geometry.VoxelBlockGrid(
            attr_names=("tsdf", "weight", "color"),
            attr_dtypes=(o3d.core.float32, o3d.core.float32, o3d.core.float32),
            attr_channels=((1,), (1,), (3,)),
            voxel_size=self.voxel_size,
            block_resolution=8,
            block_count=self.block_count,
            device=self.device,
        )

    def reset(self) -> None:
        self.vbg = self._new_volume()
        self.cached_pcd = o3d.geometry.PointCloud()

    def integrate_keyframe(self, kf: Keyframe, refresh_pcd: bool = True) -> o3d.geometry.PointCloud:
        d_mm = np.clip(kf.depth_clean * 1000.0, 0, 65535).astype(np.uint16)
        d_t = o3d.t.geometry.Image(np.ascontiguousarray(d_mm)).to(self.device)
        c_t = o3d.t.geometry.Image(np.ascontiguousarray(kf.rgb_u8)).to(self.device)
        extrinsic_c_w = np.linalg.inv(kf.pose_w_c)
        ext_t = o3d.core.Tensor(extrinsic_c_w, o3d.core.float64, o3d.core.Device("CPU:0"))

        frustum_coords = self.vbg.compute_unique_block_coordinates(
            d_t, self.intrinsic_t, ext_t, 1000.0, self.depth_trunc
        )
        if len(frustum_coords) > 0:
            self.vbg.integrate(
                frustum_coords,
                d_t,
                c_t,
                self.intrinsic_t,
                ext_t,
                1000.0,
                self.depth_trunc,
                self.trunc_voxel_multiplier,
            )
        if refresh_pcd:
            self.cached_pcd = self.extract_dense_pcd(weight_threshold=0.20)
        return self.cached_pcd

    def extract_legacy_pcd(self, weight_threshold: float = 0.25) -> o3d.geometry.PointCloud:
        try:
            tpcd = self.vbg.extract_point_cloud(weight_threshold=float(weight_threshold))
            if len(tpcd.point.positions) == 0:
                return o3d.geometry.PointCloud()
            pcd = tpcd.to_legacy()
            if pcd.has_colors():
                cols = np.asarray(pcd.colors)
                if cols.max() > 1.5:
                    cols = cols / 255.0
                pcd.colors = o3d.utility.Vector3dVector(np.clip(cols, 0.0, 1.0))
            return pcd
        except Exception:
            return o3d.geometry.PointCloud()

    def extract_dense_pcd(self, weight_threshold: float = 0.20, target_min_points: int = 160000) -> o3d.geometry.PointCloud:
        """Extract dense surface-filled point cloud by subdividing TSDF triangles + voxel surface."""
        try:
            tmesh = self.vbg.extract_triangle_mesh(weight_threshold=float(weight_threshold))
            if len(tmesh.vertex.positions) > 0:
                mesh = tmesh.to_legacy()
                pts, cols = densify_mesh_to_points(mesh, target_min_points=target_min_points)
                if len(pts) > 0:
                    out = o3d.geometry.PointCloud()
                    out.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
                    out.colors = o3d.utility.Vector3dVector(cols.astype(np.float64))
                    return out
        except Exception:
            pass
        return self.extract_legacy_pcd(weight_threshold=weight_threshold)

    def rebuild_from_keyframes(self, keyframes: Sequence[Keyframe]) -> o3d.geometry.PointCloud:
        """Rebuild TSDF cleanly from updated pose-graph keyframes after a loop closure."""
        self.vbg = self._new_volume()
        for kf in keyframes:
            self.integrate_keyframe(kf, refresh_pcd=False)
        self.cached_pcd = self.extract_dense_pcd(weight_threshold=0.20)
        return self.cached_pcd

    def save_outputs(self, output_dir: str, trajectory_poses: Sequence[np.ndarray]) -> dict:
        os.makedirs(output_dir, exist_ok=True)
        pcd = self.extract_dense_pcd(weight_threshold=0.20)
        pcd_path = os.path.join(output_dir, "slam_map_points.ply")
        mesh_path = os.path.join(output_dir, "slam_map_mesh.ply")
        traj_path = os.path.join(output_dir, "trajectory_c2w.txt")

        if len(pcd.points) > 0:
            o3d.io.write_point_cloud(pcd_path, pcd)

        n_verts, n_tris = 0, 0
        try:
            tmesh = self.vbg.extract_triangle_mesh(weight_threshold=0.5)
            if len(tmesh.vertex.positions) == 0:
                tmesh = self.vbg.extract_triangle_mesh(weight_threshold=0.2)
            if len(tmesh.vertex.positions) > 0:
                mesh = tmesh.to_legacy()
                if mesh.has_vertex_colors():
                    vcols = np.asarray(mesh.vertex_colors)
                    if vcols.max() > 1.5:
                        vcols = vcols / 255.0
                    mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(vcols, 0.0, 1.0))
                mesh.compute_vertex_normals()
                o3d.io.write_triangle_mesh(mesh_path, mesh)
                n_verts = len(mesh.vertices)
                n_tris = len(mesh.triangles)
        except Exception:
            pass

        if trajectory_poses:
            arr = np.stack([p.reshape(-1) for p in trajectory_poses], axis=0)
            np.savetxt(traj_path, arr, fmt="%.6f")

        return {
            "num_points": len(pcd.points),
            "num_vertices": n_verts,
            "num_triangles": n_tris,
            "pcd_path": pcd_path,
            "mesh_path": mesh_path,
            "traj_path": traj_path,
        }
