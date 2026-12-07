#!/usr/bin/env bash
# ============================================================
#  Keystroke Recorder — Setup Script
#  Run once on the laptop before starting the server.
# ============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CERTS_DIR="$SCRIPT_DIR/certs"

echo ""
echo "============================================================"
echo "  Keystroke Recorder — Setup"
echo "============================================================"

# ── 1. Python dependencies ───────────────────────────────────
echo ""
echo "[1/3] Installing Python dependencies..."
"$SCRIPT_DIR/.venv/bin/python" -m pip install -r "$SCRIPT_DIR/requirements.txt" --quiet
echo "      Done."

# ── 2. mkcert ────────────────────────────────────────────────
echo ""
echo "[2/3] Setting up locally trusted TLS certificate (mkcert)..."

if ! command -v mkcert &>/dev/null; then
  echo ""
  echo "  mkcert is not installed. Install it with one of:"
  echo ""
  echo "    macOS:   brew install mkcert"
  echo "    Ubuntu:  sudo apt install mkcert   (or snap install mkcert)"
  echo "    Arch:    sudo pacman -S mkcert"
  echo "    Windows: choco install mkcert  (or winget install mkcert)"
  echo ""
  echo "  After installing, re-run this script."
  exit 1
fi

# Install mkcert root CA into the system trust store
mkcert -install

# Find this machine's LAN IP(s) so the cert covers them
LAN_IPS=()
# Try ip (Linux) then ifconfig (macOS)
if command -v ip &>/dev/null; then
  while IFS= read -r line; do
    LAN_IPS+=("$line")
  done < <(ip -4 addr show scope global | awk '/inet /{print $2}' | cut -d/ -f1)
elif command -v ifconfig &>/dev/null; then
  while IFS= read -r line; do
    LAN_IPS+=("$line")
  done < <(ifconfig | awk '/inet /{print $2}' | grep -v 127.0.0.1)
fi

echo "  Detected LAN IPs: ${LAN_IPS[*]:-none}"

mkdir -p "$CERTS_DIR"

# Build subject alt names for mkcert
DOMAINS=("localhost" "127.0.0.1")
for ip in "${LAN_IPS[@]}"; do
  DOMAINS+=("$ip")
done

echo "  Generating cert for: ${DOMAINS[*]}"

# mkcert writes cert.pem + key.pem in current directory
cd "$CERTS_DIR"
mkcert -cert-file cert.pem -key-file key.pem "${DOMAINS[@]}"
cd "$SCRIPT_DIR"

echo "  Certificate written to $CERTS_DIR/"

# ── 3. Data directory ────────────────────────────────────────
echo ""
echo "[3/3] Creating data directory..."
mkdir -p "$SCRIPT_DIR/personal/data/raw"
echo "      $SCRIPT_DIR/personal/data/raw"

# ── Done ─────────────────────────────────────────────────────
echo ""
echo "============================================================"
echo "  Setup complete!"
echo ""
echo "  To start the server, run:"
echo "    python3 $SCRIPT_DIR/app.py"
echo ""
echo "  Then open the shown HTTPS URL on your Android phone"
echo "  (both devices must be on the same Wi-Fi network)."
echo ""
echo "  IMPORTANT — Android Chrome trust:"
echo "  mkcert installs its root CA into Chrome on this laptop"
echo "  automatically, but NOT on your Android phone."
echo "  To trust the cert on Android:"
echo ""
echo "    Option A (easiest): Use Tailscale or a USB reverse proxy"
echo "    Option B: Send the mkcert root CA to your phone"
echo "      1. Find the CA file:"
echo "         mkcert -CAROOT"
echo "      2. Copy rootCA.pem to your phone (ADB, email, USB, etc.)"
echo "      3. On Android: Settings → Security → Install a certificate"
echo "         → CA certificate → select rootCA.pem"
echo "      4. In Chrome (Android), go to:"
echo "         Settings → Privacy → Trusted credentials"
echo "         and confirm the certificate is listed."
echo ""
echo "  After trusting, the microphone will work in Android Chrome."
echo "============================================================"
echo ""
