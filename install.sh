#!/usr/bin/env bash
set -euo pipefail

# Global installer for AIEcosystem Python SDK
# Installs only runtime package files into /opt/aiecosystem-python and registers
# the library globally in system Python (root-level site-packages).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_DIR="${INSTALL_DIR:-/opt/aiecosystem-python}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

usage() {
    cat <<'EOF'
Usage: sudo ./install.sh [--uninstall] [--prefix /opt/aiecosystem-python] [--python python3]

Options:
  --prefix DIR    Target installation directory (default: /opt/aiecosystem-python)
  --python BIN    Python interpreter to register with (default: python3)
  --uninstall     Remove installed files from prefix and uninstall Python package
  -h, --help      Show this help message
EOF
}

UNINSTALL=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --prefix)
            INSTALL_DIR="$2"
            shift 2
            ;;
        --python)
            PYTHON_BIN="$2"
            shift 2
            ;;
        --uninstall)
            UNINSTALL=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "Error: Python interpreter '$PYTHON_BIN' not found." >&2
    exit 1
fi

if [[ "$UNINSTALL" -eq 1 ]]; then
    echo "[aiecosystem] Uninstalling Python package..."
    if "$PYTHON_BIN" -m pip help uninstall >/dev/null 2>&1; then
        "$PYTHON_BIN" -m pip uninstall -y --break-system-packages aiecosystem 2>/dev/null \
            || "$PYTHON_BIN" -m pip uninstall -y aiecosystem 2>/dev/null || true
    fi
    PURELIB="$("$PYTHON_BIN" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
    rm -f "$PURELIB/aiecosystem.pth"
    if [[ -d "$INSTALL_DIR" ]]; then
        echo "[aiecosystem] Removing $INSTALL_DIR..."
        rm -rf "$INSTALL_DIR"
    fi
    echo "[aiecosystem] Uninstalled cleanly."
    exit 0
fi

if [[ ! -d "$SCRIPT_DIR/aiecosystem" ]] || [[ ! -f "$SCRIPT_DIR/pyproject.toml" ]]; then
    echo "Error: Run install.sh from the aiecosystem-python repository root." >&2
    exit 1
fi

echo "[aiecosystem] Installing runtime files into $INSTALL_DIR (excluding docs/tests/.git)..."
rm -rf "$INSTALL_DIR"
mkdir -p "$INSTALL_DIR/aiecosystem"

# Copy only necessary runtime package files
cp -a "$SCRIPT_DIR/aiecosystem/." "$INSTALL_DIR/aiecosystem/"
find "$INSTALL_DIR/aiecosystem" -type d -name "__pycache__" -exec rm -rf {} +
find "$INSTALL_DIR/aiecosystem" -type f -name "*.pyc" -delete

cp -a "$SCRIPT_DIR/pyproject.toml" "$INSTALL_DIR/pyproject.toml"
[[ -f "$SCRIPT_DIR/README.md" ]] && cp -a "$SCRIPT_DIR/README.md" "$INSTALL_DIR/README.md"
[[ -f "$SCRIPT_DIR/LICENSE" ]] && cp -a "$SCRIPT_DIR/LICENSE" "$INSTALL_DIR/LICENSE"
[[ -f "$SCRIPT_DIR/MANIFEST.in" ]] && cp -a "$SCRIPT_DIR/MANIFEST.in" "$INSTALL_DIR/MANIFEST.in"

chmod -R a+rX "$INSTALL_DIR"

echo "[aiecosystem] Registering globally with $PYTHON_BIN..."
if "$PYTHON_BIN" -m pip --version >/dev/null 2>&1 && "$PYTHON_BIN" -c "import setuptools" >/dev/null 2>&1; then
    if "$PYTHON_BIN" -m pip install --help | grep -q -- "--break-system-packages"; then
        "$PYTHON_BIN" -m pip install --no-build-isolation --no-deps --break-system-packages "$INSTALL_DIR"
    else
        "$PYTHON_BIN" -m pip install --no-build-isolation --no-deps "$INSTALL_DIR"
    fi
else
    # Pure-stdlib fallback when pip or setuptools is not installed: register via .pth in purelib
    PURELIB="$("$PYTHON_BIN" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
    mkdir -p "$PURELIB"
    printf '%s\n' "$INSTALL_DIR" > "$PURELIB/aiecosystem.pth"
    chmod 0644 "$PURELIB/aiecosystem.pth"
fi

echo "[aiecosystem] Verifying global import..."
(cd /tmp && "$PYTHON_BIN" -c "import aiecosystem; print('Installed:', aiecosystem.__file__)")
echo "[aiecosystem] Done."
