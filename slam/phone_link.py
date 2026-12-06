import ipaddress
import json
import os
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional


@dataclass
class DiscoveredPhone:
    key: str
    base_url: str
    video_url: str
    transport: str  # "wifi" or "adb"
    ip: str
    port: int
    version: str = "2.0"
    camera_facing: str = "back"
    resolution: str = "640x480"
    fps: float = 0.0
    imu_available: bool = False
    imu_hz: float = 0.0
    remote_mapping_requested: bool = False
    remote_cmd_seq: int = 0
    remote_reset_seq: int = 0
    last_seen: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["age_s"] = round(max(0.0, time.time() - self.last_seen), 2)
        return d


def _local_ipv4_networks() -> List[tuple[str, ipaddress.IPv4Network]]:
    """Return list of (local_ip, /24 IPv4Network) for active non-loopback interfaces."""
    results: List[tuple[str, ipaddress.IPv4Network]] = []
    seen = set()
    # Quick route socket probe for primary interface IP
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.168.1.1", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                net = ipaddress.IPv4Network(f"{ip}/24", strict=False)
                results.append((ip, net))
                seen.add(str(net))
    except Exception:
        pass
    try:
        out = subprocess.check_output(["ip", "-4", "-o", "addr", "show", "up"], text=True, timeout=2.0)
        for line in out.splitlines():
            parts = line.split()
            for tok in parts:
                if "/" in tok and not tok.startswith("127.") and not tok.startswith("172.17."):
                    try:
                        iface = ipaddress.IPv4Interface(tok)
                        net = iface.network.supernet(new_prefix=24) if iface.network.prefixlen > 24 else ipaddress.IPv4Network(f"{iface.ip}/24", strict=False)
                        if str(net) not in seen:
                            results.append((str(iface.ip), net))
                            seen.add(str(net))
                    except Exception:
                        pass
    except Exception:
        pass
    return results


class PhoneAutoDiscovery:
    """Automatic Wi-Fi (UDP beacon + LAN scan) & USB ADB discovery + Phone ↔ PC remote sync."""

    def __init__(
        self,
        pc_port: int = 8500,
        udp_port: int = 8081,
        phone_http_port: int = 8080,
        on_phone_discovered: Optional[Callable[[DiscoveredPhone], None]] = None,
        on_remote_command: Optional[Callable[[str, int, int, bool], None]] = None,
    ) -> None:
        self.pc_port = int(pc_port)
        self.udp_port = int(udp_port)
        self.phone_http_port = int(phone_http_port)
        self.on_phone_discovered = on_phone_discovered
        self.on_remote_command = on_remote_command

        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._lock = threading.Lock()
        self._phones: Dict[str, DiscoveredPhone] = {}
        self._stop_event = threading.Event()
        self._threads: List[threading.Thread] = []

        self._linked_key: Optional[str] = None
        self._last_cmd_seq: int = 0
        self._last_reset_seq: int = 0

    def start(self) -> None:
        if self._threads:
            return
        self._stop_event.clear()
        for fn in (self._udp_listen_loop, self._udp_probe_loop, self._adb_poll_loop, self._status_sync_loop):
            t = threading.Thread(target=fn, daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self) -> None:
        self._stop_event.set()
        for t in self._threads:
            if t.is_alive():
                t.join(timeout=1.0)
        self._threads.clear()

    def list_phones(self) -> List[dict]:
        now = time.time()
        with self._lock:
            stale = [k for k, v in self._phones.items() if (now - v.last_seen) > 12.0]
            for k in stale:
                del self._phones[k]
                if self._linked_key == k:
                    self._linked_key = None
            return [p.to_dict() for p in sorted(self._phones.values(), key=lambda x: (-int(x.transport == "adb"), -x.last_seen))]

    def get_linked_phone(self) -> Optional[DiscoveredPhone]:
        with self._lock:
            if self._linked_key and self._linked_key in self._phones:
                return self._phones[self._linked_key]
            return None

    def set_linked_url(self, base_or_video_url: str) -> None:
        base = base_or_video_url.split("/video")[0].split("/mjpegfeed")[0].split("/videofeed")[0].rstrip("/")
        with self._lock:
            for k, p in self._phones.items():
                if p.base_url == base:
                    self._linked_key = k
                    self._last_cmd_seq = max(self._last_cmd_seq, p.remote_cmd_seq)
                    self._last_reset_seq = max(self._last_reset_seq, p.remote_reset_seq)
                    return

    def register_manual_phone(self, info: dict, base_url: str, transport: str = "wifi") -> DiscoveredPhone:
        ip = base_url.split("://")[-1].split(":")[0]
        port = int(info.get("port", self.phone_http_port))
        return self._upsert_phone(info, base_url=base_url, ip=ip, port=port, transport=transport)

    def _upsert_phone(self, payload: dict, base_url: str, ip: str, port: int, transport: str) -> DiscoveredPhone:
        key = f"{transport}:{ip}:{port}"
        is_new = False
        with self._lock:
            existing = self._phones.get(key)
            is_new = existing is None
            phone = DiscoveredPhone(
                key=key,
                base_url=base_url,
                video_url=f"{base_url}/video",
                transport=transport,
                ip=ip,
                port=port,
                version=str(payload.get("version", "1.0")),
                camera_facing=str(payload.get("camera_facing", "back")),
                resolution=str(payload.get("resolution", "640x480")),
                fps=float(payload.get("fps", 0.0) or 0.0),
                imu_available=bool(payload.get("imu_available", False)),
                imu_hz=float(payload.get("imu_hz", 0.0) or 0.0),
                remote_mapping_requested=bool(payload.get("remote_mapping_requested", False)),
                remote_cmd_seq=int(payload.get("remote_cmd_seq", 0) or 0),
                remote_reset_seq=int(payload.get("remote_reset_seq", 0) or 0),
                last_seen=time.time(),
            )
            self._phones[key] = phone
            if is_new:
                self._linked_key = self._linked_key or key
        if is_new and self.on_phone_discovered:
            try:
                self.on_phone_discovered(phone)
            except Exception:
                pass
        return phone

    def scan_now(self) -> List[dict]:
        """Perform active UDP broadcast, ADB forward check, and parallel /24 Wi-Fi port-8080 probe."""
        self.send_udp_probe()
        self._check_adb_once()
        nets = _local_ipv4_networks()
        candidates: List[str] = []
        for own_ip, net in nets:
            for host in net.hosts():
                h_str = str(host)
                if h_str != own_ip:
                    candidates.append(h_str)

        def probe_ip(ip_str: str) -> None:
            try:
                with socket.create_connection((ip_str, self.phone_http_port), timeout=0.22):
                    pass
                info = self._fetch_json(f"http://{ip_str}:{self.phone_http_port}/info", timeout=0.8)
                if info and info.get("app") == "vit-slam-cam":
                    self._upsert_phone(info, f"http://{ip_str}:{self.phone_http_port}", ip_str, self.phone_http_port, "wifi")
            except Exception:
                pass

        if candidates:
            with ThreadPoolExecutor(max_workers=64) as pool:
                list(pool.map(probe_ip, candidates))
        return self.list_phones()

    def send_udp_probe(self) -> None:
        msg = f"DISCOVER_VIT_SLAM|{self.pc_port}".encode("utf-8")
        targets = {"255.255.255.255"}
        for _, net in _local_ipv4_networks():
            targets.add(str(net.broadcast_address))
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
                for tgt in targets:
                    try:
                        sock.sendto(msg, (tgt, self.udp_port))
                    except Exception:
                        pass
        except Exception:
            pass

    def _fetch_json(self, url: str, timeout: float = 1.0) -> Optional[dict]:
        try:
            req = urllib.request.Request(url, method="GET")
            with self._opener.open(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            return None

    def _post_json(self, url: str, body: dict, timeout: float = 1.0) -> Optional[dict]:
        try:
            data = json.dumps(body).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=data,
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with self._opener.open(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            return None

    def push_pc_link(self, phone_base_url: str, phone_ip: Optional[str] = None) -> None:
        pc_ip = "127.0.0.1"
        if phone_ip and phone_ip != "127.0.0.1":
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                    s.connect((phone_ip, self.phone_http_port))
                    pc_ip = s.getsockname()[0]
            except Exception:
                nets = _local_ipv4_networks()
                if nets:
                    pc_ip = nets[0][0]
        self._post_json(
            f"{phone_base_url.rstrip('/')}/pc/link",
            {"pc_url": f"http://{pc_ip}:{self.pc_port}", "pc_port": self.pc_port},
        )

    def push_pc_state(
        self,
        phone_base_url: str,
        mapping_active: bool,
        keyframes: int,
        points: int,
        status: str,
        sync_toggle: bool = False,
    ) -> None:
        self._post_json(
            f"{phone_base_url.rstrip('/')}/pc/state",
            {
                "mapping_active": bool(mapping_active),
                "keyframes": int(keyframes),
                "points": int(points),
                "status": str(status),
                "sync_toggle": bool(sync_toggle),
            },
            timeout=0.7,
        )

    def _udp_listen_loop(self) -> None:
        sock = None
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            sock.settimeout(1.0)
            sock.bind(("0.0.0.0", self.udp_port))
            while not self._stop_event.is_set():
                try:
                    data, addr = sock.recvfrom(4096)
                except socket.timeout:
                    continue
                except Exception:
                    break
                text = data.decode("utf-8", errors="ignore").strip()
                if not text.startswith("{"):
                    continue
                try:
                    obj = json.loads(text)
                except Exception:
                    continue
                if obj.get("app") != "vit-slam-cam":
                    continue
                sender_ip = addr[0]
                if not sender_ip or sender_ip.startswith("127."):
                    ips = obj.get("ips") or []
                    if ips:
                        sender_ip = str(ips[0])
                port = int(obj.get("port", self.phone_http_port))
                self._upsert_phone(obj, f"http://{sender_ip}:{port}", sender_ip, port, "wifi")
        except Exception:
            pass
        finally:
            if sock is not None:
                try:
                    sock.close()
                except Exception:
                    pass

    def _udp_probe_loop(self) -> None:
        while not self._stop_event.is_set():
            self.send_udp_probe()
            self._stop_event.wait(2.5)

    def _check_adb_once(self) -> None:
        adb_bin = shutil.which("adb") or os.path.expanduser("~/.local/bin/adb")
        if not adb_bin or not os.path.isfile(adb_bin):
            return
        try:
            out = subprocess.check_output([adb_bin, "devices"], text=True, timeout=2.0)
            attached = [ln for ln in out.splitlines()[1:] if ln.strip().endswith("device")]
            if not attached:
                return
            subprocess.run(
                [adb_bin, "forward", f"tcp:{self.phone_http_port}", f"tcp:{self.phone_http_port}"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
            )
            info = self._fetch_json(f"http://127.0.0.1:{self.phone_http_port}/info", timeout=0.9)
            if info and info.get("app") == "vit-slam-cam":
                self._upsert_phone(info, f"http://127.0.0.1:{self.phone_http_port}", "127.0.0.1", self.phone_http_port, "adb")
        except Exception:
            pass

    def _adb_poll_loop(self) -> None:
        while not self._stop_event.is_set():
            self._check_adb_once()
            self._stop_event.wait(3.0)

    def _status_sync_loop(self) -> None:
        while not self._stop_event.is_set():
            phone = self.get_linked_phone()
            if phone is not None:
                info = self._fetch_json(f"{phone.base_url}/status", timeout=0.9)
                if info and info.get("app") == "vit-slam-cam":
                    updated = self._upsert_phone(info, phone.base_url, phone.ip, phone.port, phone.transport)
                    cmd_seq = updated.remote_cmd_seq
                    rst_seq = updated.remote_reset_seq
                    if rst_seq > self._last_reset_seq:
                        self._last_reset_seq = rst_seq
                        if self.on_remote_command:
                            self.on_remote_command("reset", cmd_seq, rst_seq, updated.remote_mapping_requested)
                    if cmd_seq > self._last_cmd_seq:
                        self._last_cmd_seq = cmd_seq
                        if self.on_remote_command:
                            action = "start" if updated.remote_mapping_requested else "stop"
                            self.on_remote_command(action, cmd_seq, rst_seq, updated.remote_mapping_requested)
            self._stop_event.wait(0.22)
