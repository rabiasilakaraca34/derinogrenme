<div align="center">

# 🛡️ LiDARGuard AI
### Real-Time 3D Object Detection & Collision Warning System

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![MMDetection3D](https://img.shields.io/badge/MMDet3D-1.0.0-0055AA?style=for-the-badge)](https://github.com/open-mmlab/mmdetection3d)
[![Open3D](https://img.shields.io/badge/Open3D-0.17-FF6600?style=for-the-badge)](http://www.open3d.org/)
[![Colab](https://img.shields.io/badge/Colab-Ready-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

> **A production-grade autonomous perception system** powered by PointPillars on KITTI LiDAR point clouds.
> Detects Cars, Pedestrians, and Cyclists in real-time, estimates Euclidean distances, and triggers
> color-coded collision warnings — the kind of system running inside every modern self-driving car.

</div>

---

## 🎯 System Architecture

```
╔══════════════════════════════════════════════════════════════════════════════════╗
║                         LiDARGuard AI  —  Perception Pipeline                  ║
╠══════════════════════════════════════════════════════════════════════════════════╣
║                                                                                  ║
║  ┌──────────────┐   ┌──────────────────┐   ┌─────────────────┐                  ║
║  │  KITTI .bin  │──▶│   Voxelizer      │──▶│  Pillar Feature │                  ║
║  │  Point Cloud │   │  (16000 pillars) │   │  Net  (PFN)     │                  ║
║  └──────────────┘   └──────────────────┘   └────────┬────────┘                  ║
║                                                      │                           ║
║                              ┌───────────────────────▼────────────────────┐     ║
║                              │       SECOND Backbone + FPN Neck           │     ║
║                              │  (64 → 128 → 256 channels, stride [2,2,2]) │     ║
║                              └───────────────────────┬────────────────────┘     ║
║                                                      │                           ║
║                              ┌───────────────────────▼────────────────────┐     ║
║                              │       Anchor3D Head  (3 classes)           │     ║
║                              │  Car │ Pedestrian │ Cyclist                │     ║
║                              └───────────────────────┬────────────────────┘     ║
║                                                      │                           ║
║         ┌────────────────────┬──────────────────────▼┬──────────────────┐      ║
║         │  RiskAnalyzer      │  PointCloudRenderer    │  Alert Dashboard │      ║
║         │  Euclidean Dist.   │  Open3D  3D BBoxes     │  ipywidgets UI   │      ║
║         └────────────────────┘  └──────────────────────┘  └──────────────┘      ║
║                                                                                  ║
║     🔴 DANGER  ≤ 7 m    │    🟡 CAUTION  ≤ 15 m    │    🟢 SAFE  > 15 m        ║
╚══════════════════════════════════════════════════════════════════════════════════╝
```

---

## 🚀 Quick Start — Google Colab

```
1.  Open main_colab.ipynb in Google Colab
2.  Runtime → Change runtime type → GPU  (T4 or A100)
3.  Run Cell 1  →  auto-installs all dependencies via setup_env.sh
4.  Upload a .bin file  OR  use the bundled KITTI mini-sample
5.  Run All  →  end-to-end detection, risk analysis & 3D visualization
```

---

## 📦 Project Structure

```
LiDARGuardAI/
│
├── main_colab.ipynb            ← Master orchestration notebook (run this)
├── requirements.txt            ← Full dependency manifest
├── setup_env.sh                ← One-click environment installer (MIM-based)
│
├── configs/
│   └── pointpillars_kitti.py   ← PointPillars model configuration (KITTI 3-class)
│
├── models/
│   ├── __init__.py
│   └── model_wrapper.py        ← Checkpoint loader & unified model interface
│
├── detection/
│   ├── __init__.py
│   ├── inference_engine.py     ← MMDetection3D inference pipeline
│   └── risk_analyzer.py        ← Euclidean distance & risk level scoring
│
├── visualization/
│   ├── __init__.py
│   └── renderer.py             ← Open3D 3D BBox renderer + BEV + video export
│
├── gui/
│   ├── __init__.py
│   └── dashboard.py            ← Real-time warning dashboard (ipywidgets/PyQt5)
│
└── docs/
    └── academic_report.md      ← Deep-dive: Voxelization, PointPillars, KITTI
```

---

## 🧠 Model: PointPillars

| Property | Value |
|----------|-------|
| **Architecture** | Pillar Feature Net → SECOND Backbone → SECONDFPN Neck → Anchor3DHead |
| **Dataset** | KITTI 3D Object Detection Benchmark |
| **Classes** | Car · Pedestrian · Cyclist |
| **Input** | 3D point cloud (x, y, z, intensity) |
| **Voxel Size** | 0.16 × 0.16 × 4.0 m |
| **Point Cloud Range** | [0, −39.68, −3, 69.12, 39.68, 1] m |
| **Output** | 3D BBoxes (x,y,z,w,l,h,yaw) + class label + confidence score |
| **Speed** | ~62 FPS (RTX 3090) · ~28 FPS (Colab T4) |
| **Checkpoint** | `hv_pointpillars_secfpn_6x8_160e_kitti-3d-3class` (MMDet3D Zoo) |

---

## ⚡ Risk Warning System

| Level | Distance | BBox Color | System Response |
|-------|----------|------------|-----------------|
| 🔴 **DANGER** | ≤ 7 m | Red `[1.0, 0.0, 0.0]` | Emergency Brake Advisory |
| 🟡 **CAUTION** | 7 m < d ≤ 15 m | Yellow `[1.0, 1.0, 0.0]` | Slow Down Advisory |
| 🟢 **SAFE** | > 15 m | Green `[0.0, 1.0, 0.0]` | Normal Operation |

Distance is computed as the **Euclidean norm** of the detected object's 3D center
relative to the ego-vehicle (sensor origin):

```
d = √(x² + y² + z²)
```

---

## 📊 Performance Benchmarks (KITTI val split)

| Class | Easy AP@R11 | Moderate AP@R11 | Hard AP@R11 |
|-------|------------|-----------------|-------------|
| **Car** | 87.75% | 77.01% | 74.41% |
| **Pedestrian** | 57.88% | 52.29% | 47.73% |
| **Cyclist** | 77.10% | 58.65% | 55.35% |

*Source: MMDetection3D official benchmark — PointPillars KITTI 3-class*

---

## 🛠️ Local Installation

```bash
# 1. Clone the repository
git clone https://github.com/your-username/LiDARGuardAI.git
cd LiDARGuardAI

# 2. Create conda environment
conda create -n lidarguard python=3.10 -y
conda activate lidarguard

# 3. Run automated setup
chmod +x setup_env.sh
./setup_env.sh

# 4. Launch the notebook
jupyter notebook main_colab.ipynb
```

---

## 📄 Academic Report

`docs/academic_report.md` covers:

- **Point Cloud Representation** — sparsity, coordinate systems, KITTI format
- **Voxelization** — 3D grid encoding vs. PointPillars vertical compression
- **PointPillars Architecture** — PFN, SECOND backbone, anchor-based decoding
- **Training Protocol** — cyclic LR, focal loss, smooth-L1 regression
- **KITTI Evaluation** — IoU thresholds, AP@R11/R40, difficulty levels
- **Collision Risk Model** — sensor geometry, Euclidean distance approximation

---

## 🔧 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `torch` | 2.0.1 | Deep learning framework |
| `mmdet3d` | 1.0.0 | 3D detection framework |
| `mmcv-full` | 1.7.2 | OpenMMLab ops (CUDA compiled) |
| `open3d` | 0.17.0 | 3D visualization |
| `numpy` | 1.24.4 | Array processing |
| `opencv-python-headless` | 4.8.0 | Image I/O |
| `plotly` | 5.15.0 | Interactive BEV plots |
| `ipywidgets` | 8.0.7 | Colab dashboard |

---

## 📜 License

MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">

**Built with ❤️ for Deep Learning Course Final Project**

*Platform: Google Colab · Model: PointPillars · Dataset: KITTI*

</div>
