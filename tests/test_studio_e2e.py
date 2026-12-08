import asyncio
import gc
import http.server
import json
import math
import os
import socket
import struct
import threading
import time
import unittest
import urllib.request

import cv2
import numpy as np
import uvicorn
import websockets

from slam.phone_link import PhoneAutoDiscovery
from slam.studio_server import SlamStudioEngine, create_studio_app


def _pick_free_port(sock_type: int = socket.SOCK_STREAM) -> int:
    with socket.socket(socket.AF_INET, sock_type) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _MockPhoneState:
    def __init__(self, http_port: int) -> None:
        self.http_port = http_port
        self.pc_linked_payloads = []
        self.pc_state_payloads = []
        self.remote_mapping_requested = False
        self.remote_cmd_seq = 0
        self.remote_reset_seq = 0
        self.t0_ns = time.monotonic_ns()
        self.frame_idx = 0
        self.motion_seq = 0

        # Pre-generate rich textured synthetic room frame so KLT/ORB tracks solidly
        rng = np.random.default_rng(7)
        img = rng.integers(35, 220, (240, 320, 3), dtype=np.uint8)
        cv2.rectangle(img, (40, 30), (140, 180), (220, 190, 90), 3)
        cv2.circle(img, (220, 120), 42, (80, 210, 240), 3)
        _, jpg = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        self.base_jpeg = jpg.tobytes()


class _MockPhoneServer:
    def __init__(self, http_port: int, udp_port: int) -> None:
        self.state = _MockPhoneState(http_port)
        self.http_port = http_port
        self.udp_port = udp_port
        self._stop = threading.Event()
        self._httpd = None
        self._threads = []

    def start(self) -> None:
        state = self.state

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                path = self.path.split("?")[0]
                if path in ("/info", "/status"):
                    body = json.dumps(
                        {
                            "app": "vit-slam-cam",
                            "version": "2.0",
                            "port": state.http_port,
                            "ips": ["127.0.0.1"],
                            "stream_enabled": True,
                            "camera_facing": "back",
                            "resolution": "320x240",
                            "fps": 25.0,
                            "imu_available": True,
                            "imu_hz": 100.0,
                            "remote_mapping_requested": state.remote_mapping_requested,
                            "remote_cmd_seq": state.remote_cmd_seq,
                            "remote_reset_seq": state.remote_reset_seq,
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif path == "/motion":
                    since = 0
                    if "since=" in self.path:
                        try:
                            since = int(self.path.split("since=", 1)[1].split("&")[0])
                        except ValueError:
                            since = 0
                    now_ns = time.monotonic_ns()
                    samples = []
                    for i in range(since + 1, since + 4):
                        angle = 0.002 * i
                        qz = math.sin(angle * 0.5)
                        qw = math.cos(angle * 0.5)
                        samples.append([i, now_ns + i * 10_000_000, 0.0, qz, 0.0, qw, 0.0, 0.2, 0.0, 0.01, 0.0, 0.02, 0.0, 9.81, 0.0])
                    state.motion_seq = max(state.motion_seq, since + 3)
                    body = json.dumps(
                        {
                            "imu_available": True,
                            "imu_hz": 100.0,
                            "latest_seq": state.motion_seq,
                            "samples": samples,
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif path == "/video":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    while not self_outer._stop.is_set():
                        state.frame_idx += 1
                        ts_ns = time.monotonic_ns()
                        hdr = (
                            f"--frame\r\n"
                            f"Content-Type: image/jpeg\r\n"
                            f"Content-Length: {len(state.base_jpeg)}\r\n"
                            f"X-Frame-Seq: {state.frame_idx}\r\n"
                            f"X-Timestamp-Ns: {ts_ns}\r\n"
                            f"X-Rot-Deg: 90\r\n"
                            f"X-Facing: back\r\n"
                            f"X-IMU-Quat: 0.000000,0.010000,0.000000,0.999950\r\n"
                            f"X-IMU-Gyro: 0.00000,0.12000,0.00000\r\n"
                            f"X-IMU-Accel: 0.0100,0.0000,0.0200\r\n"
                            f"X-IMU-Gravity: 0.0000,9.8100,0.0000\r\n\r\n"
                        ).encode("ascii")
                        try:
                            self.wfile.write(hdr)
                            self.wfile.write(state.base_jpeg)
                            self.wfile.write(b"\r\n")
                            self.wfile.flush()
                        except Exception:
                            break
                        time.sleep(0.04)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length) if length > 0 else b"{}"
                data = json.loads(raw.decode("utf-8") or "{}")
                path = self.path.split("?")[0]
                if path == "/pc/link":
                    state.pc_linked_payloads.append(data)
                elif path == "/pc/state":
                    state.pc_state_payloads.append(data)
                resp = json.dumps({"ok": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        self_outer = self
        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", self.http_port), Handler)
        t_http = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        t_http.start()
        self._threads.append(t_http)

        def udp_beacon() -> None:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
                while not self._stop.is_set():
                    pkt = json.dumps(
                        {
                            "app": "vit-slam-cam",
                            "version": "2.0",
                            "port": self.http_port,
                            "ips": ["127.0.0.1"],
                            "imu_available": True,
                            "imu_hz": 100.0,
                            "remote_mapping_requested": self.state.remote_mapping_requested,
                            "remote_cmd_seq": self.state.remote_cmd_seq,
                        }
                    ).encode("utf-8")
                    try:
                        s.sendto(pkt, ("127.0.0.1", self.udp_port))
                    except Exception:
                        pass
                    self._stop.wait(0.25)

        t_udp = threading.Thread(target=udp_beacon, daemon=True)
        t_udp.start()
        self._threads.append(t_udp)

    def stop(self) -> None:
        self._stop.set()
        if self._httpd:
            self._httpd.shutdown()
            self._httpd.server_close()


class TestSlamStudioE2E(unittest.TestCase):
    def test_autolink_remote_sync_imu_and_saved_maps(self) -> None:
        phone_http_port = _pick_free_port()
        udp_port = _pick_free_port(socket.SOCK_DGRAM)
        pc_port = _pick_free_port()
        out_root = "/home/chakradhar/.gemini/antigravity/brain/a2fd2f4c-e0ad-458f-bc46-b038e1965c12/scratch/e2e_test_out"
        os.makedirs(out_root, exist_ok=True)

        mock_phone = _MockPhoneServer(http_port=phone_http_port, udp_port=udp_port)
        mock_phone.start()

        engine = SlamStudioEngine(
            config_path="configs/iter8.yaml",
            checkpoint_path="checkpoints/iter8/best.pt",
            pc_port=pc_port,
            output_root=out_root,
            auto_connect=True,
            auto_map=False,
        )
        # Bind test-isolated UDP discovery + HTTP port matching mock phone
        engine.discovery.udp_port = udp_port
        engine.discovery.phone_http_port = phone_http_port

        app = create_studio_app(engine)
        cfg = uvicorn.Config(app, host="127.0.0.1", port=pc_port, log_level="error")
        srv = uvicorn.Server(cfg)
        t_srv = threading.Thread(target=srv.run, daemon=True)
        t_srv.start()

        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        base = f"http://127.0.0.1:{pc_port}"
        try:
            # 1. Wait for ViT model ready + automatic UDP phone discovery + /pc/link + live connection
            deadline = time.time() + 18.0
            st = {}
            while time.time() < deadline:
                try:
                    with opener.open(f"{base}/api/state", timeout=1.0) as r:
                        st = json.loads(r.read().decode("utf-8"))
                    if st.get("model_ready") and st.get("source_connected") and st.get("linked_phone"):
                        break
                except Exception:
                    pass
                time.sleep(0.25)

            self.assertTrue(st.get("model_ready"), f"ViT model failed to load: {st}")
            self.assertTrue(st.get("source_connected"), f"Engine did not auto-connect to mock phone: {st}")
            self.assertIsNotNone(st.get("linked_phone"))
            self.assertGreater(len(mock_phone.state.pc_linked_payloads), 0, "Phone did not receive /pc/link handshake")

            # 2. Simulate Remote Mapping ON from phone /status polling
            mock_phone.state.remote_mapping_requested = True
            mock_phone.state.remote_cmd_seq = 1
            t_end = time.time() + 5.0
            while time.time() < t_end:
                with opener.open(f"{base}/api/state", timeout=1.0) as r:
                    st = json.loads(r.read().decode("utf-8"))
                if st.get("mapping_active") and st.get("keyframes", 0) >= 1 and st.get("num_points", 0) > 100:
                    break
                time.sleep(0.2)

            self.assertTrue(st.get("mapping_active"), "Remote Mapping ON from phone did not activate mapping on PC")
            self.assertGreaterEqual(st.get("keyframes", 0), 1)
            self.assertGreater(st.get("num_points", 0), 100)

            # Verify phone receives synced /pc/state telemetry (mapping_active=True, points>0)
            self.assertTrue(any(p.get("mapping_active") is True for p in mock_phone.state.pc_state_payloads))

            # Verify live telemetry captured IMU + frames
            with engine._lock:
                telem = dict(engine._latest_telemetry)
                cloud_bin = engine._latest_cloud_bin
            self.assertTrue(telem.get("imu", {}).get("valid"), f"IMU was not fused: {telem.get('imu')}")
            self.assertIsNotNone(cloud_bin)
            magic, kind, _, cnt = struct.unpack("<BBHI", cloud_bin[:8])
            self.assertEqual((magic, kind), (0x56, 0x01))
            self.assertGreater(cnt, 100)

            # 3. Stop mapping via PC REST API -> auto-saves PLY + notifies phone sync_toggle=True
            req = urllib.request.Request(f"{base}/api/mapping/stop", data=b"{}", method="POST", headers={"Content-Type": "application/json"})
            with opener.open(req, timeout=5.0) as r:
                stop_res = json.loads(r.read().decode("utf-8"))
            self.assertFalse(stop_res.get("mapping_active"))
            self.assertTrue(stop_res.get("saved", {}).get("pcd_path", "").endswith("slam_map_points.ply"))
            self.assertTrue(os.path.isfile(stop_res["saved"]["pcd_path"]))

            # 4. Also test Remote Command POST endpoint directly (/api/remote/command)
            req_rem = urllib.request.Request(
                f"{base}/api/remote/command",
                data=json.dumps({"action": "start", "cmd_seq": 99, "mapping_requested": True}).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with opener.open(req_rem, timeout=3.0) as r:
                rem_res = json.loads(r.read().decode("utf-8"))
            self.assertTrue(rem_res.get("mapping_active"))

            # 4b. Test disabling IMU fusion via /api/imu/toggle -> falls back cleanly to VISUAL tracking
            req_imu_off = urllib.request.Request(
                f"{base}/api/imu/toggle",
                data=json.dumps({"enabled": False}).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with opener.open(req_imu_off, timeout=3.0) as r:
                imu_off_res = json.loads(r.read().decode("utf-8"))
            self.assertFalse(imu_off_res.get("use_imu_fusion"))

            t_wait = time.time() + 4.0
            visual_ok = False
            while time.time() < t_wait:
                with engine._lock:
                    cur_t = dict(engine._latest_telemetry)
                if cur_t.get("use_imu_fusion") is False and cur_t.get("tracking_mode") == "VISUAL" and cur_t.get("imu", {}).get("source") == "disabled":
                    visual_ok = True
                    break
                time.sleep(0.08)
            self.assertTrue(visual_ok, f"Expected VISUAL tracking when IMU disabled, got {cur_t}")

            # Toggle IMU fusion back ON cleanly
            req_imu_on = urllib.request.Request(
                f"{base}/api/imu/toggle",
                data=json.dumps({"enabled": True}).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with opener.open(req_imu_on, timeout=3.0) as r:
                imu_on_res = json.loads(r.read().decode("utf-8"))
            self.assertTrue(imu_on_res.get("use_imu_fusion"))

            # 5. Load saved session map + verify dense triangle fill + WebSocket JSON & binary stream
            st_loaded = engine.load_saved_map(os.path.join(out_root, os.path.basename(stop_res["last_saved_dir"])))
            self.assertIn("VIEWING_SAVED", st_loaded.get("status", ""))
            if os.path.isfile("live_slam_outputs/webcam_test/slam_map_mesh.ply"):
                import open3d as o3d
                from slam.mapper import densify_mesh_to_points
                w_mesh = o3d.io.read_triangle_mesh("live_slam_outputs/webcam_test/slam_map_mesh.ply")
                d_pts, _ = densify_mesh_to_points(w_mesh, target_min_points=160000)
                self.assertGreater(len(d_pts), 150000)

            async def _check_ws():
                async with websockets.connect(f"ws://127.0.0.1:{pc_port}/ws/stream", max_size=16 * 1024 * 1024) as ws:
                    got_telem = False
                    got_bin = False
                    for _ in range(10):
                        msg = await asyncio.wait_for(ws.recv(), timeout=3.0)
                        if isinstance(msg, bytes):
                            m, k, _, c = struct.unpack("<BBHI", msg[:8])
                            self.assertEqual((m, k), (0x56, 0x01))
                            self.assertGreater(c, 100)
                            got_bin = True
                        else:
                            obj = json.loads(msg)
                            if obj.get("type") == "telemetry":
                                got_telem = True
                        if got_telem and got_bin:
                            break
                    self.assertTrue(got_telem and got_bin)

            asyncio.run(_check_ws())
        finally:
            srv.should_exit = True
            t_srv.join(timeout=5.0)
            engine.stop()
            mock_phone.stop()
            del engine, app, srv
            gc.collect()


if __name__ == "__main__":
    unittest.main()
