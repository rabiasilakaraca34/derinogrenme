"""
==============================================================================
LiDARGuard AI — ModelWrapper
==============================================================================
Provides a clean, framework-agnostic interface for loading and querying the
PointPillars model.  Decouples the rest of the codebase from MMDetection3D's
internal API so that a future model swap (e.g. CenterPoint, VoxelNeXt) only
requires changes here.

Public API
----------
wrapper = ModelWrapper(config_path, checkpoint_path, device="cuda:0")
result  = wrapper.forward(point_cloud_path)   # → DetectionResult namedtuple
info    = wrapper.model_info()                # → dict with architecture details
==============================================================================
"""

import os
import logging
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Data container returned by ModelWrapper.forward() ─────────────────────────

@dataclass
class DetectionResult:
    """Structured container for a single-frame detection output.

    Attributes
    ----------
    boxes_3d : np.ndarray, shape (N, 7)
        Each row is [x, y, z, dx, dy, dz, heading_rad] in the LiDAR frame.
        (x, y, z) is the 3D box centre; (dx, dy, dz) are full extents.
    scores   : np.ndarray, shape (N,)
        Confidence scores in [0, 1].
    labels   : np.ndarray, shape (N,)  — integer class indices
        Mapping is model-dependent; default KITTI: 0=Pedestrian, 1=Cyclist, 2=Car.
    class_names : List[str]
        Human-readable names indexed by `labels`.
    """
    boxes_3d:    np.ndarray
    scores:      np.ndarray
    labels:      np.ndarray
    class_names: List[str] = field(default_factory=lambda: ['Pedestrian', 'Cyclist', 'Car'])

    def __len__(self) -> int:
        return len(self.scores)

    def filter_by_score(self, threshold: float) -> "DetectionResult":
        """Return a new DetectionResult keeping only detections above `threshold`."""
        mask = self.scores >= threshold
        return DetectionResult(
            boxes_3d=self.boxes_3d[mask],
            scores=self.scores[mask],
            labels=self.labels[mask],
            class_names=self.class_names,
        )


# ── Main wrapper ───────────────────────────────────────────────────────────────

class ModelWrapper:
    """
    Thin wrapper around MMDetection3D's init_model / inference_detector.

    Falls back to **DEMO mode** automatically when MMDetection3D is not
    installed, generating synthetic but visually plausible detections.
    This allows the full LiDARGuard AI pipeline to run end-to-end in
    environments that cannot compile CUDA extensions (CPU-only CI, etc.).

    Parameters
    ----------
    config_path      : path to the MMDetection3D .py config file
    checkpoint_path  : path to the pretrained .pth checkpoint
    device           : 'cuda:0' | 'cpu'
    score_threshold  : minimum confidence to keep after inference
    demo_mode        : force synthetic detections even if mmdet3d is available
    """

    # Default KITTI class names (index must match checkpoint training order)
    DEFAULT_CLASS_NAMES = ['Pedestrian', 'Cyclist', 'Car']

    def __init__(
        self,
        config_path: str,
        checkpoint_path: str,
        device: str = "cuda:0",
        score_threshold: float = 0.3,
        demo_mode: bool = False,
    ) -> None:
        self.config_path      = config_path
        self.checkpoint_path  = checkpoint_path
        self.device           = device
        self.score_threshold  = score_threshold
        self._demo_mode       = demo_mode
        self._model           = None          # lazy-loaded MMDet3D model
        self._mmdet3d_ok      = False

        self._initialize()

    # ── Initialization ─────────────────────────────────────────────────────────

    def _initialize(self) -> None:
        """Attempt to load the MMDetection3D model; fall back to demo mode."""
        if self._demo_mode:
            logger.info("ModelWrapper: demo_mode=True — using synthetic detections.")
            return

        try:
            from mmdet3d.apis import init_model  # noqa: F401
            self._mmdet3d_ok = True
        except ImportError:
            logger.warning(
                "MMDetection3D is not installed. Falling back to DEMO mode.\n"
                "Run setup_env.sh to install the full stack."
            )
            self._demo_mode = True
            return

        if not os.path.isfile(self.config_path):
            raise FileNotFoundError(
                f"Config not found: {self.config_path}\n"
                "Check configs/pointpillars_kitti.py exists."
            )
        if not os.path.isfile(self.checkpoint_path):
            raise FileNotFoundError(
                f"Checkpoint not found: {self.checkpoint_path}\n"
                "Run setup_env.sh to download the pretrained weights."
            )

        from mmdet3d.apis import init_model
        logger.info(f"Loading PointPillars from checkpoint: {self.checkpoint_path}")
        self._model = init_model(
            self.config_path,
            self.checkpoint_path,
            device=self.device,
        )
        logger.info("PointPillars model loaded successfully.")

    # ── Inference ──────────────────────────────────────────────────────────────

    def forward(self, point_cloud_path: str) -> DetectionResult:
        """
        Run inference on a single KITTI .bin file.

        Parameters
        ----------
        point_cloud_path : path to a .bin file (float32, N×4 layout: x,y,z,i)

        Returns
        -------
        DetectionResult with boxes, scores, labels.
        """
        if self._demo_mode:
            return self._generate_demo_detections(point_cloud_path)

        if self._model is None:
            raise RuntimeError("Model not loaded. Call _initialize() first.")

        from mmdet3d.apis import inference_detector

        result, _ = inference_detector(self._model, point_cloud_path)

        # Extract tensors from MMDetection3D result dict
        pts_bbox = result[0].get("pts_bbox", result[0])
        boxes_3d = pts_bbox["boxes_3d"].tensor.cpu().numpy()   # (N, 7)
        scores   = pts_bbox["scores_3d"].cpu().numpy()          # (N,)
        labels   = pts_bbox["labels_3d"].cpu().numpy()          # (N,)

        detection = DetectionResult(
            boxes_3d=boxes_3d,
            scores=scores,
            labels=labels,
            class_names=self.DEFAULT_CLASS_NAMES,
        )
        return detection.filter_by_score(self.score_threshold)

    # ── Demo mode — synthetic detections ──────────────────────────────────────

    def _generate_demo_detections(
        self,
        point_cloud_path: Optional[str] = None,
    ) -> DetectionResult:
        """
        Generate a deterministic synthetic scene for demonstration purposes.
        Produces 8 objects at varying distances covering all 3 risk levels.
        """
        rng = np.random.default_rng(seed=2024)

        # Pre-defined representative objects (distance varies across risk zones)
        objects = [
            # [x,    y,    z,   dx,  dy,   dz,  yaw]  label  score
            [  5.0,  0.5, -1.5, 1.6, 3.9, 1.56, 0.1,    2,   0.92],  # Car   — DANGER
            [  6.5, -1.2, -1.5, 1.6, 3.9, 1.56, 0.0,    2,   0.88],  # Car   — DANGER
            [ 10.0,  3.0, -0.6, 0.6, 0.8, 1.73, 1.2,    0,   0.74],  # Ped   — CAUTION
            [ 12.5, -4.5, -0.6, 0.6, 1.76,1.73, 0.3,    1,   0.68],  # Cyc   — CAUTION
            [ 20.0,  1.0, -1.5, 1.6, 3.9, 1.56, 0.0,    2,   0.95],  # Car   — SAFE
            [ 30.0, -8.0, -1.5, 1.6, 3.9, 1.56, 0.2,    2,   0.81],  # Car   — SAFE
            [ 40.0,  5.0, -0.6, 0.6, 0.8, 1.73, 0.5,    0,   0.60],  # Ped   — SAFE
            [ 55.0, -2.0, -1.5, 1.6, 3.9, 1.56, 0.0,    2,   0.73],  # Car   — SAFE
        ]
        data   = np.array(objects, dtype=np.float32)
        boxes  = data[:, :7]
        labels = data[:, 7].astype(np.int32)
        scores = data[:, 8].astype(np.float32)

        # Add small random jitter for visual variety each run
        boxes[:, :3] += rng.normal(0, 0.1, (len(boxes), 3)).astype(np.float32)

        return DetectionResult(
            boxes_3d=boxes,
            scores=scores,
            labels=labels,
            class_names=self.DEFAULT_CLASS_NAMES,
        )

    # ── Utilities ──────────────────────────────────────────────────────────────

    def model_info(self) -> dict:
        """Return a summary dict of the loaded model configuration."""
        info = {
            "framework":    "MMDetection3D" if self._mmdet3d_ok else "DEMO",
            "architecture": "PointPillars (SECOND + FPN + Anchor3DHead)",
            "dataset":      "KITTI 3D Object Detection",
            "classes":      self.DEFAULT_CLASS_NAMES,
            "device":       self.device,
            "config":       self.config_path,
            "checkpoint":   self.checkpoint_path,
            "demo_mode":    self._demo_mode,
        }
        if self._model is not None:
            total_params = sum(p.numel() for p in self._model.parameters())
            info["total_parameters"] = f"{total_params / 1e6:.2f} M"
        return info

    def __repr__(self) -> str:
        mode = "DEMO" if self._demo_mode else "MMDet3D"
        return (
            f"ModelWrapper(arch=PointPillars, mode={mode}, "
            f"device={self.device}, score_thr={self.score_threshold})"
        )
