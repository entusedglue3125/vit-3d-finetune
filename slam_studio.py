import argparse
import os
import shutil
import subprocess
import threading
import time
import urllib.request
import webbrowser

import uvicorn

from slam.studio_server import SlamStudioEngine, create_studio_app


def _open_studio_browser(url: str) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(40):
        try:
            with opener.open(f"{url}/api/state", timeout=0.5) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(0.15)

    for browser_bin in ("google-chrome", "brave-browser", "chromium", "chromium-browser"):
        exe = shutil.which(browser_bin)
        if exe:
            try:
                subprocess.Popen(
                    [exe, f"--app={url}", "--window-size=1440,900"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return
            except Exception:
                pass
    try:
        webbrowser.open(url)
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="ViT SLAM Studio — Unified 2D/3D Phone VIO SLAM Application")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Server bind host")
    parser.add_argument("--port", type=int, default=8500, help="HTTP/WebSocket server port")
    parser.add_argument("--config", type=str, default="configs/iter8.yaml", help="ViT depth model config")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/iter8/best.pt", help="ViT depth checkpoint")
    parser.add_argument("--output-root", type=str, default="live_slam_outputs", help="Directory for saved SLAM maps")
    parser.add_argument("--no-auto-connect", action="store_true", help="Do not auto-connect immediately on phone discovery")
    parser.add_argument("--auto-map", action="store_true", help="Start mapping automatically when phone connects")
    parser.add_argument("--no-imu", action="store_true", help="Disable IMU motion fusion (run visual-only SLAM)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser window")
    args = parser.parse_args()

    engine = SlamStudioEngine(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        pc_port=args.port,
        output_root=args.output_root,
        auto_connect=not args.no_auto_connect,
        auto_map=args.auto_map,
        use_imu=not args.no_imu,
    )
    app = create_studio_app(engine)

    local_url = f"http://127.0.0.1:{args.port}"
    print(f"ViT SLAM Studio running at {local_url} (UDP/ADB auto-discovery active)")
    if not args.no_browser and os.environ.get("DISPLAY"):
        threading.Thread(target=_open_studio_browser, args=(local_url,), daemon=True).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", ws_max_size=33554432)


if __name__ == "__main__":
    main()
