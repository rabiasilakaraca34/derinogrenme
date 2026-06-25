"""
==============================================================================
LiDARGuard AI — RiskAnalyzer
==============================================================================
Converts raw 3D bounding box detections into actionable risk assessments.

Algorithm
---------
For each detected object:
  1. Compute Euclidean distance from sensor origin to box centre:
         d = √(x² + y² + z²)
  2. Classify the distance into one of three RiskLevel buckets.
  3. Assign an RGB colour for Open3D bounding box rendering.
  4. Package everything into a RiskRecord dataclass.

Risk thresholds (configurable at construction):
  - DANGER  : d ≤ danger_dist  (default  7 m)  →  🔴  [1.0, 0.0, 0.0]
  - CAUTION : d ≤ caution_dist (default 15 m)  →  🟡  [1.0, 1.0, 0.0]
  - SAFE    : d  > caution_dist                →  🟢  [0.0, 0.9, 0.2]
==============================================================================
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Tuple

import numpy as np

from models.model_wrapper import DetectionResult

logger = logging.getLogger(__name__)


# ── Risk enumeration ──────────────────────────────────────────────────────────

class RiskLevel(Enum):
    """Ordered risk levels. Higher ordinal value = more dangerous."""
    SAFE    = auto()
    CAUTION = auto()
    DANGER  = auto()


# ── Per-object result container ───────────────────────────────────────────────

@dataclass
class RiskRecord:
    """
    Enriched detection result for a single object.

    Attributes
    ----------
    box_3d      : np.ndarray(7,) — [x, y, z, dx, dy, dz, heading_rad]
    score       : float          — detection confidence in [0, 1]
    label_idx   : int            — raw class index from model
    label_name  : str            — human-readable class name
    distance_m  : float          — Euclidean distance from sensor (metres)
    risk_level  : RiskLevel      — SAFE / CAUTION / DANGER
    bbox_color  : Tuple[float,float,float]  — RGB for Open3D rendering
    """
    box_3d:     np.ndarray
    score:      float
    label_idx:  int
    label_name: str
    distance_m: float
    risk_level: RiskLevel
    bbox_color: Tuple[float, float, float]

    # ── Convenience properties ─────────────────────────────────────────────

    @property
    def center(self) -> np.ndarray:
        """3D centre coordinates [x, y, z]."""
        return self.box_3d[:3]

    @property
    def dimensions(self) -> np.ndarray:
        """Box dimensions [dx, dy, dz] (full extents, not half-extents)."""
        return self.box_3d[3:6]

    @property
    def heading_rad(self) -> float:
        """Yaw angle in radians (rotation around the Z-axis)."""
        return float(self.box_3d[6])

    @property
    def is_dangerous(self) -> bool:
        return self.risk_level == RiskLevel.DANGER

    def to_dict(self) -> dict:
        """Serialise to a plain Python dict (useful for JSON export / logging)."""
        return {
            "label":      self.label_name,
            "score":      round(float(self.score), 4),
            "x":          round(float(self.box_3d[0]), 3),
            "y":          round(float(self.box_3d[1]), 3),
            "z":          round(float(self.box_3d[2]), 3),
            "dx":         round(float(self.box_3d[3]), 3),
            "dy":         round(float(self.box_3d[4]), 3),
            "dz":         round(float(self.box_3d[5]), 3),
            "yaw_rad":    round(float(self.box_3d[6]), 4),
            "distance_m": round(self.distance_m, 3),
            "risk":       self.risk_level.name,
        }


# ── RiskAnalyzer ──────────────────────────────────────────────────────────────

class RiskAnalyzer:
    """
    Stateless analyzer that enriches DetectionResult with risk metadata.

    Parameters
    ----------
    danger_dist  : objects at or below this distance (m) → DANGER  (default 7 m)
    caution_dist : objects at or below this distance (m) → CAUTION (default 15 m)
    """

    # ── Colour palette for 3D BBox rendering (RGB in [0, 1]) ─────────────────
    COLORS: Dict[RiskLevel, Tuple[float, float, float]] = {
        RiskLevel.DANGER:  (1.0, 0.0,  0.0),    # vivid red
        RiskLevel.CAUTION: (1.0, 0.85, 0.0),    # amber-yellow
        RiskLevel.SAFE:    (0.0, 0.9,  0.2),    # fresh green
    }

    # ── Warning messages printed to the dashboard ─────────────────────────────
    ALERTS: Dict[RiskLevel, str] = {
        RiskLevel.DANGER:  "⚠️  COLLISION RISK — EMERGENCY BRAKE",
        RiskLevel.CAUTION: "⚠️  Object in range — REDUCE SPEED",
        RiskLevel.SAFE:    "✅  All clear — normal operation",
    }

    def __init__(
        self,
        danger_dist:  float = 7.0,
        caution_dist: float = 15.0,
    ) -> None:
        if danger_dist >= caution_dist:
            raise ValueError(
                f"danger_dist ({danger_dist}) must be < caution_dist ({caution_dist})."
            )
        self.danger_dist  = danger_dist
        self.caution_dist = caution_dist

    # ── Core public method ────────────────────────────────────────────────────

    def analyze(self, detection: DetectionResult) -> List[RiskRecord]:
        """
        Convert a DetectionResult into a list of RiskRecords.

        Parameters
        ----------
        detection : DetectionResult from ModelWrapper.forward()

        Returns
        -------
        List[RiskRecord] — same length as number of detections
        """
        records: List[RiskRecord] = []

        for i in range(len(detection)):
            box    = detection.boxes_3d[i]       # (7,) array
            score  = float(detection.scores[i])
            label  = int(detection.labels[i])

            # Resolve class name safely
            if 0 <= label < len(detection.class_names):
                label_name = detection.class_names[label]
            else:
                label_name = f"Class_{label}"

            # Euclidean distance from sensor origin to box centre
            dist = self.euclidean_distance(box[:3])

            # Classify into risk level
            risk  = self.classify_distance(dist)
            color = self.COLORS[risk]

            records.append(RiskRecord(
                box_3d     = box,
                score      = score,
                label_idx  = label,
                label_name = label_name,
                distance_m = dist,
                risk_level = risk,
                bbox_color = color,
            ))

        logger.debug(
            "Analyzed %d detections: %d DANGER, %d CAUTION, %d SAFE",
            len(records),
            sum(1 for r in records if r.risk_level == RiskLevel.DANGER),
            sum(1 for r in records if r.risk_level == RiskLevel.CAUTION),
            sum(1 for r in records if r.risk_level == RiskLevel.SAFE),
        )
        return records

    # ── Distance computation ──────────────────────────────────────────────────

    @staticmethod
    def euclidean_distance(center: np.ndarray) -> float:
        """
        Compute Euclidean distance from the sensor origin to a 3D point.

        d = √(x² + y² + z²)

        Note: In KITTI LiDAR coordinates the sensor is at the origin.
              The z-component is typically small (≤ 3 m) so the 2D
              ground-plane approximation √(x² + y²) is also common but
              the full 3D norm is more accurate for elevated pedestrians.
        """
        return float(np.linalg.norm(center[:3]))

    @staticmethod
    def ground_plane_distance(center: np.ndarray) -> float:
        """
        Alternative: 2D ground-plane distance (ignores altitude).
        d_2d = √(x² + y²)
        Preferred when z-axis consistency is poor (e.g. UAV sensors).
        """
        return float(np.linalg.norm(center[:2]))

    def classify_distance(self, distance_m: float) -> RiskLevel:
        """
        Map a distance in metres to a RiskLevel.

        Thresholds
        ----------
        distance ≤ danger_dist  → DANGER
        distance ≤ caution_dist → CAUTION
        distance  > caution_dist→ SAFE
        """
        if distance_m <= self.danger_dist:
            return RiskLevel.DANGER
        elif distance_m <= self.caution_dist:
            return RiskLevel.CAUTION
        else:
            return RiskLevel.SAFE

    # ── Aggregate helpers ─────────────────────────────────────────────────────

    def get_nearest(self, records: List[RiskRecord]) -> RiskRecord | None:
        """Return the closest detected object, or None if list is empty."""
        return min(records, key=lambda r: r.distance_m, default=None)

    def get_highest_risk(self, records: List[RiskRecord]) -> RiskLevel:
        """Return the most critical RiskLevel across all records."""
        if not records:
            return RiskLevel.SAFE
        return max((r.risk_level for r in records), key=lambda x: x.value)

    def summary(self, records: List[RiskRecord]) -> dict:
        """
        Produce a concise statistical summary of a detection batch.

        Returns
        -------
        dict with keys: total, by_risk, by_class, nearest_m, highest_risk
        """
        by_risk: Dict[str, int] = {lvl.name: 0 for lvl in RiskLevel}
        by_class: Dict[str, int] = {}

        for rec in records:
            by_risk[rec.risk_level.name] += 1
            by_class[rec.label_name] = by_class.get(rec.label_name, 0) + 1

        nearest   = self.get_nearest(records)
        top_risk  = self.get_highest_risk(records)
        alert_msg = self.ALERTS[top_risk]

        return {
            "total":        len(records),
            "by_risk":      by_risk,
            "by_class":     by_class,
            "nearest_m":    round(nearest.distance_m, 2) if nearest else None,
            "highest_risk": top_risk.name,
            "alert":        alert_msg,
        }

    # ── Threshold update (for real-time UI sliders) ───────────────────────────

    def update_thresholds(
        self,
        danger_dist:  float | None = None,
        caution_dist: float | None = None,
    ) -> None:
        """
        Dynamically update the risk thresholds without re-instantiating.
        Useful when the GUI exposes threshold sliders.
        """
        new_d = danger_dist  if danger_dist  is not None else self.danger_dist
        new_c = caution_dist if caution_dist is not None else self.caution_dist
        if new_d >= new_c:
            raise ValueError(
                f"danger_dist ({new_d}) must be strictly less than "
                f"caution_dist ({new_c})."
            )
        self.danger_dist  = new_d
        self.caution_dist = new_c
        logger.info(
            "RiskAnalyzer thresholds updated: DANGER≤%.1fm, CAUTION≤%.1fm",
            self.danger_dist, self.caution_dist,
        )

    def __repr__(self) -> str:
        return (
            f"RiskAnalyzer(danger_dist={self.danger_dist}m, "
            f"caution_dist={self.caution_dist}m)"
        )
