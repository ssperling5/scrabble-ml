#!/usr/bin/env bash
# Phase 0 Workstation Setup for scrabble-ml inside WSL 2 (Ubuntu or AlmaLinux/RHEL-family)
# Installs: C++20 toolchain (g++, cmake, ninja, gdb), ENABLE1 public-domain dictionary,
#           and Python venv with PyTorch CUDA 12.8+ (for RTX 5060 Ti Blackwell sm_120).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== [1/5] Installing C++20 & Linux build tools ==="
PYTHON_BIN="python3"
if command -v apt-get >/dev/null 2>&1; then
    sudo apt-get update
    sudo apt-get install -y build-essential g++ cmake ninja-build gdb git curl python3 python3-venv python3-dev
elif command -v dnf >/dev/null 2>&1; then
    # On AlmaLinux / RHEL 9, enable CRB for ninja-build and install Python 3.12
    # (system python3 is 3.9, which is too old for PyTorch CUDA 12.8 wheels).
    sudo dnf install -y dnf-plugins-core || true
    sudo dnf config-manager --set-enabled crb || true
    sudo dnf install -y gcc-c++ cmake ninja-build gdb git curl python3.12 python3.12-pip python3.12-devel
    PYTHON_BIN="python3.12"
else
    echo "Unsupported package manager. Please install g++, cmake, ninja, git, curl, and python3.12 manually."
    exit 1
fi

echo ""
echo "=== [2/5] Checking NVIDIA GPU passthrough in WSL 2 ==="
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
else
    echo "WARNING: nvidia-smi not found inside WSL 2. Ensure Windows NVIDIA driver is up to date."
fi

echo ""
echo "=== [3/5] Downloading public-domain ENABLE1 Scrabble dictionary ==="
mkdir -p data
if [[ ! -f data/enable1.txt ]]; then
    curl -fsSL "https://raw.githubusercontent.com/dolph/dictionary/master/enable1.txt" -o data/enable1.txt
    echo "Downloaded data/enable1.txt ($(wc -l < data/enable1.txt) words)"
else
    echo "data/enable1.txt already exists ($(wc -l < data/enable1.txt) words)"
fi

echo ""
echo "=== [4/5] Setting up Python venv + PyTorch (CUDA 12.8 for RTX 5060 Ti) ==="
"$PYTHON_BIN" -m venv python/.venv
# shellcheck disable=SC1091
source python/.venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r python/requirements.txt

echo ""
echo "=== [5/5] Verifying PyTorch CUDA on GPU ==="
python -c "
import torch
print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('Device:', torch.cuda.get_device_name(0))
    x = torch.randn(512, 512, device='cuda')
    y = x @ x
    print('GPU MatMul smoke test OK, norm:', float(y.norm()))
"

echo ""
echo "Setup complete! Next, build and test the C++20 engine:"
echo "  cmake -S cpp -B cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release"
echo "  cmake --build cpp/build"
echo "  ctest --test-dir cpp/build --output-on-failure"
