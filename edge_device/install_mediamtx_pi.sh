#!/bin/bash
# SmartWork AI - Install & Start MediaMTX on Raspberry Pi (CSI Ribbon Camera -> WebRTC + RTSP)
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
MTX_DIR="/opt/mediamtx"
MTX_VERSION="${MTX_VERSION:-v1.11.3}"

ARCH="$(uname -m)"
case "$ARCH" in
    aarch64|arm64) MTX_ARCH="linux_arm64" ;;
    armv7l|armhf)  MTX_ARCH="linux_armv7" ;;
    *)
        echo "[ERROR] Unsupported Raspberry Pi architecture: $ARCH"
        exit 1
        ;;
esac

echo "[INFO] Checking runtime dependencies..."
if ! command -v curl >/dev/null 2>&1 || ! command -v tar >/dev/null 2>&1; then
    sudo apt-get update && sudo apt-get install -y curl tar
fi
sudo apt-get install -y libfreetype6 || true

# Resolve latest MediaMTX tag from GitHub API, falling back to MTX_VERSION
LATEST_TAG="$(curl -fsSL https://api.github.com/repos/bluenviron/mediamtx/releases/latest | grep -oE '"tag_name":\s*"v[^"]+"' | head -n1 | cut -d'"' -f4 || true)"
if [ -n "$LATEST_TAG" ]; then
    MTX_VERSION="$LATEST_TAG"
fi

TAR_NAME="mediamtx_${MTX_VERSION}_${MTX_ARCH}.tar.gz"
URL="https://github.com/bluenviron/mediamtx/releases/download/${MTX_VERSION}/${TAR_NAME}"

echo "[INFO] Downloading MediaMTX ${MTX_VERSION} (${MTX_ARCH})..."
TMP_DIR="$(mktemp -d)"
curl -fL "$URL" -o "${TMP_DIR}/${TAR_NAME}"
tar -xzf "${TMP_DIR}/${TAR_NAME}" -C "$TMP_DIR"

sudo mkdir -p "$MTX_DIR"
sudo install -m 755 "${TMP_DIR}/mediamtx" "${MTX_DIR}/mediamtx"
sudo cp "${SCRIPT_DIR}/mediamtx.yml" "${MTX_DIR}/mediamtx.yml"
rm -rf "$TMP_DIR"

sudo tee /etc/systemd/system/mediamtx.service > /dev/null <<EOF
[Unit]
Description=MediaMTX Raspberry Pi Camera WebRTC & RTSP Server
After=network.target

[Service]
Type=simple
User=$USER
WorkingDirectory=$MTX_DIR
ExecStart=$MTX_DIR/mediamtx $MTX_DIR/mediamtx.yml
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable mediamtx
sudo systemctl restart mediamtx

echo "[OK] MediaMTX is running!"
echo "     WebRTC (WHEP): http://$(hostname -I | awk '{print $1}'):8889/cam/whep"
echo "     Local RTSP:    rtsp://127.0.0.1:8554/cam"
