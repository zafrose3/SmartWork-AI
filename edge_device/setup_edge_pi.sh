#!/bin/bash
# SmartWork AI - Raspberry Pi Full Server & AI Models Setup Script
set -e

echo "==============================================="
echo "   SmartWork AI: Raspberry Pi Setup & Deploy   "
echo "==============================================="

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
cd "$REPO_DIR"

# 1. Ensure >= 2GB swap on Raspberry Pi 3B (1GB RAM) so pip & AI models do not OOM
SWAP_MB=$(free -m | awk '/^Swap:/ {print $2}')
if [ "${SWAP_MB:-0}" -lt 1500 ] && [ ! -f /swapfile ]; then
    echo "[INFO] Creating 2GB swapfile for Pi 3B..."
    sudo fallocate -l 2G /swapfile || sudo dd if=/dev/zero of=/swapfile bs=1M count=2048
    sudo chmod 600 /swapfile
    sudo mkswap /swapfile
    sudo swapon /swapfile
    grep -q '/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
fi

# 2. System dependencies
sudo apt update && sudo apt install -y python3-pip python3-venv python3-opencv libgl1 libglib2.0-0 curl v4l-utils

# 2. Virtual environment
python3 -m venv ~/smartwork_env --system-site-packages
source ~/smartwork_env/bin/activate

# 3. Python packages
pip install --upgrade pip
pip install -r "$REPO_DIR/requirements.txt"

# 4. Create systemd autostart service for full server (run_server.py)
sudo tee /etc/systemd/system/smartwork-server.service > /dev/null <<EOF
[Unit]
Description=SmartWork AI Full Server & Edge AI Models
After=network.target

[Service]
Type=simple
User=$USER
WorkingDirectory=$REPO_DIR
Environment=CCTV_USE_NCNN=1
Environment=SMARTWORK_LAZY_MODELS=1
Environment=OMP_NUM_THREADS=2
Environment=OPENBLAS_NUM_THREADS=2
ExecStart=$(eval echo ~$USER)/smartwork_env/bin/python $REPO_DIR/run_server.py
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
echo "[INFO] Systemd service created: smartwork-server.service"

if [ -f "$SCRIPT_DIR/install_mediamtx_pi.sh" ]; then
    echo "[INFO] Installing MediaMTX for Raspberry Pi WebRTC/RTSP video streaming..."
    bash "$SCRIPT_DIR/install_mediamtx_pi.sh" || echo "[WARN] MediaMTX install skipped/failed; run bash edge_device/install_mediamtx_pi.sh manually."
fi

echo "[INFO] To enable at boot: sudo systemctl enable smartwork-server"
echo "[INFO] To start now:    sudo systemctl start smartwork-server"
echo "[INFO] Or run manually: source ~/smartwork_env/bin/activate && python run_server.py"
echo "Setup complete!"
