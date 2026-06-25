#!/usr/bin/env bash
# ==============================================================================
# LiDARGuard AI — Automated Environment Setup Script
# Platform  : Google Colab (Ubuntu 22.04, CUDA 11.8/12.x, Python 3.10)
# Author    : LiDARGuard AI Team
# Usage     : bash setup_env.sh
#
# IMPORTANT: Run this script ONCE per Colab session. It installs the full
#            MMDetection3D ecosystem using OpenMMLab's MIM installer, which
#            handles CUDA version detection and pre-compiled wheel selection
#            automatically — avoiding the "mmcv CUDA mismatch" pitfall.
# ==============================================================================

set -e          # Exit immediately on any error
set -o pipefail # Catch errors in piped commands

# ── Color helpers ─────────────────────────────────────────────────────────────
RED='\033[0;31m'; YELLOW='\033[1;33m'; GREEN='\033[0;32m'
CYAN='\033[0;36m'; BOLD='\033[1m'; NC='\033[0m'

log_info()    { echo -e "${CYAN}[INFO]${NC}  $1"; }
log_success() { echo -e "${GREEN}[OK]${NC}    $1"; }
log_warn()    { echo -e "${YELLOW}[WARN]${NC}  $1"; }
log_error()   { echo -e "${RED}[ERROR]${NC} $1"; exit 1; }

# ── Banner ────────────────────────────────────────────────────────────────────
echo -e "${BOLD}"
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║         🛡️  LiDARGuard AI — Environment Installer           ║"
echo "║         Platform: Google Colab  |  CUDA Auto-Detect         ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo -e "${NC}"

# ── Detect environment ────────────────────────────────────────────────────────
PYTHON_VERSION=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
CUDA_VERSION=$(python3 -c "import torch; v=torch.version.cuda; print(v if v else 'cpu')" 2>/dev/null || echo "unknown")
TORCH_VERSION=$(python3 -c "import torch; print(torch.__version__)" 2>/dev/null || echo "not installed")

log_info "Python  : ${PYTHON_VERSION}"
log_info "PyTorch : ${TORCH_VERSION}"
log_info "CUDA    : ${CUDA_VERSION}"

# ── Step 1: System-level dependencies ─────────────────────────────────────────
log_info "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
log_info "Step 1/7 — System packages (libGL, libSM, etc.)"
log_info "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
apt-get update -qq
apt-get install -y -q \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 \
    libgomp1 \
    ffmpeg           # required for imageio-ffmpeg (video export)
log_success "System packages installed."

# ── Step 2: Upgrade pip + base Python packages ─────────────────────────────────
log_info "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
log_info "Step 2/7 — Upgrading pip and base packages"
log_info "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
pip install -q --upgrade pip setuptools wheel
pip install -q numpy==1.24.4 scipy==1.11.1 numba==0.57.1 addict pyyaml==6.0.1
log_success "Base packages ready."

# ── Step 3: Install OpenMIM ────────────────────────────────────────────────────
log_info "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
log_info "Step 3/7 — Installing OpenMIM (OpenMMLab Install Manager)"
log_info "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
pip install -q openmim
log_success "MIM installed: $(mim --version 2>/dev/null || echo 'ok')"

# ── Step 4: MMDetection3D ecosystem via MIM ────────────────────────────────────
# RATIONALE: mim install selects the correct pre-compiled mmcv-full wheel that
# matches both the installed PyTorch version AND the system CUDA version. This
# is the ONLY reliable way to install mmcv-full in Colab without triggering
# CUDA Op extension build failures.
log_info "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
log_info "Step 4/7 — Installing MMDetection3D ecosystem via MIM"
log_info "         (mmcv-full → mmdet → mmsegmentation → mmdet3d)"
log_info "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

log_info "  Installing mmcv-full==1.7.2 ..."
mim install "mmcv-full==1.7.2" -q && log_success "  mmcv-full installed." \
    || log_error "mmcv-full installation failed. Check CUDA/PyTorch compatibility."

log_info "  Installing mmdet==2.28.2 ..."
mim install "mmdet==2.28.2" -q && log_success "  mmdet installed."

log_info "  Installing mmsegmentation==0.30.0 ..."
mim install "mmsegmentation==0.30.0" -q && log_success "  mmsegmentation installed."

log_info "  Installing mmdet3d==1.0.0 ..."
mim install "mmdet3d==1.0.0" -q && log_success "  mmdet3d installed."

# ── Step 5: Visualization & UI packages ────────────────────────────────────────
log_info "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
log_info "Step 5/7 — Visualization & UI packages"
log_info "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
pip install -q \
    open3d==0.17.0 \
    opencv-python-headless==4.8.0.76 \
    Pillow==10.0.0 \
    matplotlib==3.7.2 \
    plotly==5.15.0 \
    ipywidgets==8.0.7 \
    imageio==2.31.1 \
    imageio-ffmpeg==0.4.8 \
    tqdm==4.65.0 \
    termcolor==2.3.0 \
    einops==0.6.1 \
    pandas==2.0.3
log_success "Visualization packages installed."

# ── Step 6: Download KITTI mini-sample data ────────────────────────────────────
log_info "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
log_info "Step 6/7 — Downloading KITTI mini sample dataset"
log_info "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
mkdir -p data/kitti/velodyne
# Download the official KITTI mini sample (a few .bin frames) from MMDet3D
KITTI_SAMPLE_URL="https://download.openmmlab.com/mmdetection3d/data/kitti/kitti_mini.tar.gz"
if wget -q --show-progress -O /tmp/kitti_mini.tar.gz "${KITTI_SAMPLE_URL}"; then
    tar -xzf /tmp/kitti_mini.tar.gz -C data/kitti/ --strip-components=1
    log_success "KITTI mini-sample extracted to data/kitti/"
else
    log_warn "Could not download KITTI sample. Synthetic demo data will be used."
    # Generate a minimal synthetic .bin for demo purposes
    python3 - <<'PYEOF'
import numpy as np, os
os.makedirs("data/kitti/velodyne", exist_ok=True)
rng = np.random.default_rng(42)
# Simulate a street scene: ~25 000 points, (x, y, z, intensity)
n = 25000
x = rng.uniform(0, 60, n).astype(np.float32)
y = rng.uniform(-20, 20, n).astype(np.float32)
z = rng.uniform(-2, 1, n).astype(np.float32)
i = rng.uniform(0, 1, n).astype(np.float32)
pts = np.stack([x, y, z, i], axis=1)
pts.tofile("data/kitti/velodyne/000000.bin")
print("  Synthetic point cloud written → data/kitti/velodyne/000000.bin")
PYEOF
fi

# ── Step 7: Download pretrained PointPillars checkpoint ───────────────────────
log_info "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
log_info "Step 7/7 — Downloading pretrained PointPillars checkpoint"
log_info "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
mkdir -p checkpoints
CKPT_URL="https://download.openmmlab.com/mmdetection3d/v0.1.0_models/pointpillars/hv_pointpillars_secfpn_6x8_160e_kitti-3d-3class_20200620_230421-aa0f3adb.pth"
CKPT_PATH="checkpoints/pointpillars_kitti_3class.pth"
if [ ! -f "${CKPT_PATH}" ]; then
    if wget -q --show-progress -O "${CKPT_PATH}" "${CKPT_URL}"; then
        log_success "Checkpoint saved → ${CKPT_PATH}"
    else
        log_warn "Checkpoint download failed. You can manually place a .pth file at ${CKPT_PATH}"
    fi
else
    log_success "Checkpoint already exists → ${CKPT_PATH}"
fi

# ── Verification ──────────────────────────────────────────────────────────────
echo ""
echo -e "${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${BOLD}Environment Verification${NC}"
echo -e "${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
python3 - <<'PYEOF'
import sys
checks = [
    ("torch",          lambda: __import__("torch").__version__),
    ("mmcv",           lambda: __import__("mmcv").__version__),
    ("mmdet",          lambda: __import__("mmdet").__version__),
    ("mmdet3d",        lambda: __import__("mmdet3d").__version__),
    ("open3d",         lambda: __import__("open3d").__version__),
    ("numpy",          lambda: __import__("numpy").__version__),
    ("cv2",            lambda: __import__("cv2").__version__),
]
ok = True
for name, getter in checks:
    try:
        ver = getter()
        print(f"  ✅  {name:<18} {ver}")
    except Exception as e:
        print(f"  ❌  {name:<18} NOT FOUND — {e}")
        ok = False
import torch
cuda_ok = torch.cuda.is_available()
print(f"\n  {'✅' if cuda_ok else '⚠️ '}  CUDA available    : {cuda_ok}")
if cuda_ok:
    print(f"  ✅  GPU device       : {torch.cuda.get_device_name(0)}")
print()
if ok:
    print("  🎉  All packages verified. LiDARGuard AI is ready!")
else:
    print("  ⚠️   Some packages failed. Re-run setup_env.sh or check logs.")
PYEOF

echo ""
echo -e "${GREEN}${BOLD}╔══════════════════════════════════════════════════════════════╗${NC}"
echo -e "${GREEN}${BOLD}║       ✅  LiDARGuard AI setup complete — Happy Detecting!    ║${NC}"
echo -e "${GREEN}${BOLD}╚══════════════════════════════════════════════════════════════╝${NC}"
