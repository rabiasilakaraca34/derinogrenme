"""
==============================================================================
LiDARGuard AI — InferenceEngine
==============================================================================
High-level orchestration layer that glues together:
  1. ModelWrapper  — loads PointPillars and runs MMDetection3D inference
  2. RiskAnalyzer  — enriches raw detections with distance + risk level
  3. (Optional) batch processing of multiple .bin files

The InferenceEngine is the single entry-point that the Colab notebook and the
GUI dashboard call.  It intentionally has NO dependency on visualization code.

Usage
-----
    engine = InferenceEngine(
        config_path     = "configs/pointpillars_kitti.py",
        checkpoint_path = "checkpoints/pointpillars_kitti_3class.pth",
        device          = "cuda:0",
        score_threshold = 0.3,
    )
    results = engine.run("data/kitti/velodyne/000000.bin")
    for r in results:
        print(r.label_name, r.distance_m, r.risk_level.name)
==============================================================================
"""

import os
import time
import logging
from pathlib import Path
from typing import List, Optional, Union

import numpy as np

from models.model_wrapper import ModelWrapper, DetectionResult
from detection.risk_analyzer import RiskAnalyzer, RiskRecord

logger = logging.getLogger(__name__)


class InferenceEngine:
    """
    End-to-end PointPillars inference pipeline with integrated risk analysis.

    Parameters
    ----------
    config_path      : Path to the MMDetection3D .py config file.
    checkpoint_path  : Path to the pretrained .pth checkpoint.
    device           : Torch device string — 'cuda:0' or 'cpu'.
    score_threshold  : Discard detections with confidence < threshold.
    demo_mode        : If True, uses synthetic detections (no GPU required).
    danger_dist      : Euclidean distance (m) at or below which → DANGER.
    caution_dist     : Euclidean distance (m) at or below which → CAUTION.
    """

    def __init__(
        self,
        config_path: str          = "configs/pointpillars_kitti.py",
        checkpoint_path: str      = "checkpoints/pointpillars_kitti_3class.pth",
        device: str               = "cuda:0",
        score_threshold: float    = 0.3,
        demo_mode: bool           = False,
        danger_dist: float        = 7.0,
        caution_dist: float       = 15.0,
    ) -> None:

        self.config_path      = config_path
        self.checkpoint_path  = checkpoint_path
        self.device           = device
        self.score_threshold  = score_threshold
        self.demo_mode        = demo_mode

        # ── Sub-components ────────────────────────────────────────────────────
        self._model = ModelWrapper(
            config_path     = config_path,
            checkpoint_path = checkpoint_path,
            device          = device,
            score_threshold = score_threshold,
            demo_mode       = demo_mode,
        )

        self._analyzer = RiskAnalyzer(
            danger_dist  = danger_dist,
            caution_dist = caution_dist,
        )

        # ── Runtime stats ─────────────────────────────────────────────────────
        self._total_frames     = 0
        self._total_latency_ms = 0.0

        logger.info(
            "InferenceEngine initialized | device=%s | demo=%s | "
            "score_thr=%.2f | danger=%.1fm | caution=%.1fm",
            device, demo_mode, score_threshold, danger_dist, caution_dist,
        )

    # ── Primary API ───────────────────────────────────────────────────────────

    def run(
        self,
        bin_path: Union[str, Path],
        verbose: bool = True,
    ) -> List[RiskRecord]:
        """
        Run the full pipeline on a single KITTI .bin point cloud file.

        Parameters
        ----------
        bin_path : path to a .bin file (float32, columns: x y z intensity)
        verbose  : if True, print a formatted detection table to stdout

        Returns
        -------
        List[RiskRecord]  — one record per detected object, sorted by distance
        """
        bin_path = str(bin_path)

        # ── Validate input ────────────────────────────────────────────────────
        if not self.demo_mode and not os.path.isfile(bin_path):
            raise FileNotFoundError(
                f"Point cloud file not found: {bin_path}\n"
                "Provide a valid KITTI .bin file or use demo_mode=True."
            )

        # ── Inference timing ──────────────────────────────────────────────────
        t_start = time.perf_counter()
        detection: DetectionResult = self._model.forward(bin_path)
        t_infer_ms = (time.perf_counter() - t_start) * 1000.0

        # ── Risk analysis ─────────────────────────────────────────────────────
        records: List[RiskRecord] = self._analyzer.analyze(detection)

        # ── Sort by distance (nearest first = highest priority) ────────────────
        records.sort(key=lambda r: r.distance_m)

        # ── Update stats ──────────────────────────────────────────────────────
        self._total_frames     += 1
        self._total_latency_ms += t_infer_ms

        if verbose:
            self._print_results_table(bin_path, records, t_infer_ms)

        return records

    def run_batch(
        self,
        bin_paths: List[Union[str, Path]],
        verbose: bool = True,
    ) -> List[List[RiskRecord]]:
        """
        Run inference on a list of .bin files sequentially.

        Parameters
        ----------
        bin_paths : list of paths to .bin files
        verbose   : print per-frame summary tables

        Returns
        -------
        List of List[RiskRecord] — one inner list per input file
        """
        all_results = []
        for i, path in enumerate(bin_paths):
            logger.info("Processing frame %d/%d: %s", i + 1, len(bin_paths), path)
            results = self.run(path, verbose=verbose)
            all_results.append(results)
        return all_results

    # ── Raw access ────────────────────────────────────────────────────────────

    def get_raw_detections(
        self,
        bin_path: Union[str, Path],
    ) -> DetectionResult:
        """
        Run inference and return the raw DetectionResult without risk analysis.
        Useful for custom downstream processing.
        """
        return self._model.forward(str(bin_path))

    def load_point_cloud(self, bin_path: Union[str, Path]) -> np.ndarray:
        """
        Load a KITTI .bin file and return an (N, 4) float32 array [x,y,z,i].

        Parameters
        ----------
        bin_path : path to .bin file

        Returns
        -------
        np.ndarray of shape (N, 4)
        """
        pts = np.fromfile(str(bin_path), dtype=np.float32).reshape(-1, 4)
        logger.debug("Loaded %d points from %s", len(pts), bin_path)
        return pts

    # ── Diagnostics ───────────────────────────────────────────────────────────

    def stats(self) -> dict:
        """Return runtime performance statistics."""
        if self._total_frames == 0:
            return {"frames": 0, "avg_latency_ms": 0.0, "fps": 0.0}
        avg_ms = self._total_latency_ms / self._total_frames
        return {
            "frames":          self._total_frames,
            "total_latency_ms": self._total_latency_ms,
            "avg_latency_ms":  avg_ms,
            "fps":             1000.0 / avg_ms if avg_ms > 0 else 0.0,
        }

    def model_info(self) -> dict:
        """Delegate to ModelWrapper.model_info()."""
        return self._model.model_info()

    # ── Pretty Printing ───────────────────────────────────────────────────────

    @staticmethod
    def _print_results_table(
        bin_path: str,
        records: List[RiskRecord],
        latency_ms: float,
    ) -> None:
        """Print a formatted detection table to stdout."""
        file_name = os.path.basename(bin_path)
        print(f"\n{'─'*65}")
        print(f" 🛡️  LiDARGuard AI  |  Frame: {file_name}  |  ⏱ {latency_ms:.1f} ms")
        print(f"{'─'*65}")

        if not records:
            print("  ⚠️  No objects detected above score threshold.")
            print(f"{'─'*65}\n")
            return

        # Header
        print(f"  {'#':<3} {'Class':<12} {'Score':>6}  {'Dist':>7}  {'Risk':<12}  {'Box (x,y,z)'}")
        print(f"  {'─'*3} {'─'*12} {'─'*6}  {'─'*7}  {'─'*12}  {'─'*24}")

        # Rows
        for i, rec in enumerate(records):
            icon = {"DANGER": "🔴", "CAUTION": "🟡", "SAFE": "🟢"}[rec.risk_level.name]
            xyz  = f"({rec.box_3d[0]:+.1f}, {rec.box_3d[1]:+.1f}, {rec.box_3d[2]:+.1f})"
            print(
                f"  {i:<3} {rec.label_name:<12} {rec.score:>6.3f}  "
                f"{rec.distance_m:>6.2f}m  {icon} {rec.risk_level.name:<10}  {xyz}"
            )

        # Summary
        n_danger  = sum(1 for r in records if r.risk_level.name == "DANGER")
        n_caution = sum(1 for r in records if r.risk_level.name == "CAUTION")
        n_safe    = sum(1 for r in records if r.risk_level.name == "SAFE")
        print(f"{'─'*65}")
        print(
            f"  Total: {len(records)} objects  |  "
            f"🔴 {n_danger} DANGER  🟡 {n_caution} CAUTION  🟢 {n_safe} SAFE"
        )
        print(f"{'─'*65}\n")

    def __repr__(self) -> str:
        return (
            f"InferenceEngine(device={self.device}, "
            f"demo={self.demo_mode}, frames_processed={self._total_frames})"
        )
