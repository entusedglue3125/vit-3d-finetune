#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:${PATH:-}"

PROJECT_DIR="/home/chakradhar/.gemini/antigravity/scratch/vit-3d-finetune"
STATE_DIR="$HOME/.local/state"
LOG_FILE="$STATE_DIR/vit-slam-studio.log"
URL="http://127.0.0.1:8500"

mkdir -p "$STATE_DIR"

is_studio_up() {
    "$PROJECT_DIR/.venv/bin/python" -c "
import urllib.request
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with opener.open('$URL/api/state', timeout=0.6) as r:
    raise SystemExit(0 if r.status == 200 else 1)
" >/dev/null 2>&1
}

if ! is_studio_up; then
    cd "$PROJECT_DIR"
    nohup "$PROJECT_DIR/.venv/bin/python" slam_studio.py --no-browser >"$LOG_FILE" 2>&1 &
    for _ in $(seq 1 40); do
        if is_studio_up; then
            break
        fi
        sleep 0.2
    done
fi

for BROWSER in brave-browser google-chrome chromium chromium-browser; do
    if command -v "$BROWSER" >/dev/null 2>&1; then
        nohup "$BROWSER" "--app=$URL" "--class=ViTSlamStudio" "--window-size=1440,900" >/dev/null 2>&1 &
        exit 0
    fi
done

exec xdg-open "$URL"
