#!/bin/bash
# ============================================================
#  One-time setup: install the right CUDA toolkit for WSL
#  Supports drivers that report CUDA 11.x or 12.x max.
#
#  Run from project root:  bash setup_cuda11_wsl.sh
#  Needs sudo password.
# ============================================================

set -e

echo "=========================================="
echo "  CUDA Toolkit Setup for WSL – Group 03"
echo "=========================================="

# ── 1. Check nvidia-smi ─────────────────────────────────────────────────────
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo ""
    echo "ERROR: nvidia-smi not found."
    echo "  → Update your Windows NVIDIA driver first, then retry."
    echo "  → Download from: https://www.nvidia.com/Download/index.aspx"
    exit 1
fi

DRV=$(nvidia-smi 2>/dev/null \
      | sed -n 's/.*CUDA Version: \([0-9][0-9]*\.[0-9]\).*/\1/p' \
      | head -1)
DRV_MAJ=${DRV%%.*}
echo "Driver reports max CUDA: $DRV  (major: $DRV_MAJ)"

GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
SM=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null \
     | head -1 | tr -d ' ')
echo "GPU: $GPU  (compute cap: $SM)"

# ── 2. Choose which toolkit to install ──────────────────────────────────────
if [ -z "$DRV_MAJ" ]; then
    echo "WARNING: Could not parse driver CUDA version, defaulting to CUDA 11.8"
    DRV_MAJ=11
fi

if [ "$DRV_MAJ" -le 11 ] 2>/dev/null; then
    TARGET_CUDA="11.8"
    TARGET_DIR="/usr/local/cuda-11.8"
    REPO_DEB="cuda-repo-wsl-ubuntu-11-8-local_11.8.0-1_amd64.deb"
    REPO_URL="https://developer.download.nvidia.com/compute/cuda/11.8.0/local_installers/${REPO_DEB}"
    PIN_URL="https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-wsl-ubuntu.pin"
    # Use individual packages instead of cuda-toolkit-11-8 to avoid the
    # nsight-systems → libtinfo5 dependency that breaks on Ubuntu 24.04+
    TOOLKIT_PKG="cuda-nvcc-11-8 cuda-cudart-dev-11-8 cuda-libraries-dev-11-8 cuda-driver-dev-11-8"
elif [ "$DRV_MAJ" -le 12 ] 2>/dev/null; then
    TARGET_CUDA="12.4"
    TARGET_DIR="/usr/local/cuda-12.4"
    REPO_DEB="cuda-repo-wsl-ubuntu-12-4-local_12.4.1-1_amd64.deb"
    REPO_URL="https://developer.download.nvidia.com/compute/cuda/12.4.1/local_installers/${REPO_DEB}"
    PIN_URL="https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-wsl-ubuntu.pin"
    # Use individual packages to avoid libtinfo5 issues on Ubuntu 24.04+
    TOOLKIT_PKG="cuda-nvcc-12-4 cuda-cudart-dev-12-4 cuda-libraries-dev-12-4 cuda-driver-dev-12-4"
else
    echo ""
    echo "ERROR: Driver max CUDA is $DRV – no suitable toolkit recipe available."
    echo "  → Update your Windows NVIDIA driver to get CUDA 12.x support."
    exit 1
fi

# ── 3. Skip if already installed ────────────────────────────────────────────
if [ -x "${TARGET_DIR}/bin/nvcc" ]; then
    echo ""
    echo "CUDA ${TARGET_CUDA} is already installed at ${TARGET_DIR}"
    "${TARGET_DIR}/bin/nvcc" --version
    echo ""
    echo "You can now run:  bash compile_run.sh"
    exit 0
fi

echo ""
echo "Will install CUDA ${TARGET_CUDA} toolkit (matches your driver)..."
echo ""

# ── 4. Install ──────────────────────────────────────────────────────────────
WORKDIR=$(mktemp -d)
cd "$WORKDIR"

echo "Downloading CUDA ${TARGET_CUDA} packages (this may take a few minutes)..."
wget --progress=bar:force -O cuda-wsl-ubuntu.pin "$PIN_URL" 2>&1 | tail -3
wget --progress=bar:force -O "$REPO_DEB" "$REPO_URL" 2>&1 | tail -3

echo ""
echo "Installing (sudo required)..."
sudo mv cuda-wsl-ubuntu.pin /etc/apt/preferences.d/cuda-repository-pin-600
sudo dpkg -i "$REPO_DEB"

# Copy the keyring that dpkg placed in the repo directory
KEYRING=$(ls /var/cuda-repo-wsl-ubuntu-*/cuda-*-keyring.gpg 2>/dev/null | head -1)
if [ -n "$KEYRING" ]; then
    sudo cp "$KEYRING" /usr/share/keyrings/
    echo "Keyring installed: $KEYRING"
else
    echo "WARNING: Keyring file not found – apt-get update may fail."
fi

sudo apt-get update -q
sudo apt-get install -y $TOOLKIT_PKG

# ── 5. Update ~/.bashrc ──────────────────────────────────────────────────────
CUDA_BIN="${TARGET_DIR}/bin"
CUDA_LIB="${TARGET_DIR}/lib64"

if ! grep -q "${TARGET_DIR}/bin" "$HOME/.bashrc" 2>/dev/null; then
    {
        echo ''
        echo "# CUDA ${TARGET_CUDA} for HPC project (WSL) – added by setup_cuda11_wsl.sh"
        echo "export PATH=${CUDA_BIN}:\$PATH"
        echo "export LD_LIBRARY_PATH=${CUDA_LIB}:\${LD_LIBRARY_PATH:-}"
    } >> "$HOME/.bashrc"
    echo "Added CUDA ${TARGET_CUDA} to ~/.bashrc"
fi

export PATH="${CUDA_BIN}:$PATH"
export LD_LIBRARY_PATH="${CUDA_LIB}:${LD_LIBRARY_PATH:-}"

echo ""
echo "=========================================="
echo "  CUDA ${TARGET_CUDA} install complete!"
echo "=========================================="
"${TARGET_DIR}/bin/nvcc" --version 2>/dev/null || nvcc --version
echo ""
echo "Now run:  bash compile_run.sh"

rm -rf "$WORKDIR"
