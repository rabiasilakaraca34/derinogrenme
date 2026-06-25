"""
==============================================================================
LiDARGuard AI — PointCloudRenderer
==============================================================================
Handles all 3D and 2D visualization for LiDARGuard AI.

Capabilities
------------
1. render_3d()      — Open3D offscreen scene (Colab-compatible PNG save)
2. render_bev()     — Bird's Eye View 2D plot with Matplotlib / Plotly
3. render_video()   — Compile a sequence of BEV frames into an .mp4
4. render_overlay() — Annotated 2D intensity image (pseudo-camera)

Open3D Colab Compatibility
--------------------------
Colab does not support an X display, so o3d.visualization.Visualizer must
run in headless/offscreen mode.  We set the environment variable
DISPLAY=:99 (handled by the notebook preamble) and use OffscreenRenderer
when available (Open3D ≥ 0.13).

Coordinate System (KITTI LiDAR)
---------------------------------
  X  →  forward (vehicle travel direction)
  Y  →  left
  Z  ↑  up
  Sensor origin = (0, 0, 0)
==============================================================================
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Lazy imports — guard against missing optional packages
try:
    import open3d as o3d
    _O3D_AVAILABLE = True
except ImportError:
    _O3D_AVAILABLE = False
    logger.warning("open3d not installed — 3D rendering disabled.")

try:
    import matplotlib
    matplotlib.use("Agg")         # non-interactive backend for Colab
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.patches import FancyArrowPatch
    _MPL_AVAILABLE = True
except ImportError:
    _MPL_AVAILABLE = False

try:
    import cv2
    _CV2_AVAILABLE = True
except ImportError:
    _CV2_AVAILABLE = False

try:
    import plotly.graph_objects as go
    import plotly.io as pio
    _PLOTLY_AVAILABLE = True
except ImportError:
    _PLOTLY_AVAILABLE = False
    logger.warning("plotly not installed — interactive 3D disabled.")


from detection.risk_analyzer import RiskRecord, RiskLevel


class PointCloudRenderer:
    """
    Multi-modal renderer for LiDARGuard AI.

    Parameters
    ----------
    point_size   : size of each point in Open3D (default 1.5)
    bg_color     : background colour for 3D view (default near-black)
    figsize      : matplotlib figure size for BEV plots
    max_points   : downsample to at most this many points for speed
    """

    # ── Class-level colour map (matches RiskAnalyzer) ─────────────────────────
    RISK_COLORS: dict = {
        "DANGER":  (1.0,  0.0,  0.0),
        "CAUTION": (1.0,  0.85, 0.0),
        "SAFE":    (0.0,  0.9,  0.2),
    }

    MATPLOTLIB_RISK_COLORS: dict = {
        "DANGER":  "#FF2222",
        "CAUTION": "#FFD700",
        "SAFE":    "#00E64D",
    }

    CLASS_ICONS: dict = {
        "Car":        "🚗",
        "Pedestrian": "🚶",
        "Cyclist":    "🚲",
    }

    def __init__(
        self,
        point_size: float        = 1.5,
        bg_color:   Tuple        = (0.05, 0.05, 0.05),
        figsize:    Tuple        = (14, 10),
        max_points: int          = 50_000,
    ) -> None:
        self.point_size = point_size
        self.bg_color   = bg_color
        self.figsize    = figsize
        self.max_points = max_points

    # =========================================================================
    # 1.  POINT CLOUD LOADING
    # =========================================================================

    def load_point_cloud(
        self,
        bin_path: str,
    ) -> Tuple[Optional[object], np.ndarray]:
        """
        Load a KITTI .bin file and build an Open3D PointCloud object.

        The intensity channel is mapped to a red-heat colormap so bright
        (high-reflectance) returns appear white-red and distant/dark returns
        appear deep red-black.

        Returns
        -------
        (o3d.geometry.PointCloud | None, raw_array_N×4)
        """
        raw = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)

        # Optional downsampling for large scans
        if len(raw) > self.max_points:
            idx = np.random.choice(len(raw), self.max_points, replace=False)
            raw = raw[idx]

        if not _O3D_AVAILABLE:
            return None, raw

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(raw[:, :3])

        # Intensity-based coloring: map to hot colormap (dark → bright)
        intensity    = raw[:, 3]
        norm_int     = (intensity - intensity.min()) / (intensity.max() - intensity.min() + 1e-6)
        colors       = np.zeros((len(raw), 3), dtype=np.float32)
        colors[:, 0] = norm_int                         # R channel
        colors[:, 1] = norm_int * 0.4                  # G channel (tinted)
        pcd.colors   = o3d.utility.Vector3dVector(colors)

        return pcd, raw

    # =========================================================================
    # 2.  3D BOUNDING BOX CREATION
    # =========================================================================

    def _build_oriented_bbox(
        self,
        box_7d: np.ndarray,
        color:  Tuple[float, float, float],
    ) -> Optional[object]:
        """
        Build an Open3D OrientedBoundingBox from a 7-DOF box [x,y,z,dx,dy,dz,yaw].

        The box is coloured according to its RiskLevel and rendered as a
        wireframe (no fill) so point cloud is visible through the box.
        """
        if not _O3D_AVAILABLE:
            return None

        center  = box_7d[:3].astype(np.float64)
        extents = box_7d[3:6].astype(np.float64)
        yaw     = float(box_7d[6])

        # Rotation around Z-axis (KITTI convention: yaw = rotation about Z)
        Rz = np.array([
            [ np.cos(yaw), -np.sin(yaw), 0.0],
            [ np.sin(yaw),  np.cos(yaw), 0.0],
            [ 0.0,          0.0,         1.0],
        ], dtype=np.float64)

        bbox       = o3d.geometry.OrientedBoundingBox()
        bbox.center = center
        bbox.extent = extents
        bbox.R      = Rz
        bbox.color  = np.array(color, dtype=np.float64)
        return bbox

    # =========================================================================
    # 3.  OPEN3D OFFSCREEN RENDER → PNG
    # =========================================================================

    def render_3d(
        self,
        bin_path:   str,
        records:    List[RiskRecord],
        save_path:  str = "output/scene_3d.png",
        width:      int = 1280,
        height:     int = 720,
    ) -> str:
        """
        Render the 3D point cloud with colour-coded bounding boxes
        and save to a PNG file (Colab-compatible offscreen rendering).

        Parameters
        ----------
        bin_path  : path to .bin file
        records   : list of RiskRecord (from InferenceEngine.run())
        save_path : output PNG path
        width/height : render resolution

        Returns
        -------
        save_path (str) — path of the saved image
        """
        if not _O3D_AVAILABLE:
            logger.warning("Open3D not available — skipping 3D render.")
            return save_path

        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

        # Load geometry
        pcd, _ = self.load_point_cloud(bin_path)
        geometries = [pcd]

        # Build bounding boxes
        for rec in records:
            bbox = self._build_oriented_bbox(rec.box_3d, rec.bbox_color)
            if bbox is not None:
                geometries.append(bbox)

        # ── Offscreen renderer (Open3D ≥ 0.13) ────────────────────────────────
        try:
            render = o3d.visualization.rendering.OffscreenRenderer(width, height)
            mat    = o3d.visualization.rendering.MaterialRecord()
            mat.shader = "defaultUnlit"

            for j, geom in enumerate(geometries):
                render.scene.add_geometry(f"obj_{j}", geom, mat)

            render.scene.set_background(list(self.bg_color) + [1.0])

            # Top-down angled view (isometric perspective)
            bounds = pcd.get_axis_aligned_bounding_box()
            render.setup_camera(60.0, bounds, bounds.get_center())

            img = render.render_to_image()
            o3d.io.write_image(save_path, img)
            logger.info("3D scene saved → %s", save_path)

        except AttributeError:
            # Fallback for older Open3D without OffscreenRenderer
            logger.warning(
                "OffscreenRenderer not available (Open3D < 0.13). "
                "Saving BEV plot instead."
            )
            save_path = save_path.replace(".png", "_bev.png")
            self.render_bev(bin_path, records, save_path=save_path)

        return save_path

    # =========================================================================
    # 4.  BIRD'S EYE VIEW (BEV) — matplotlib
    # =========================================================================

    def render_bev(
        self,
        bin_path:        str,
        records:         List[RiskRecord],
        save_path:       str  = "output/bev.png",
        x_range:         Tuple[float, float] = (0, 70),
        y_range:         Tuple[float, float] = (-40, 40),
        show_grid:       bool = True,
        show_dist_rings: bool = True,
    ) -> str:
        """
        Render a top-down Bird's Eye View of the scene.

        Includes:
        - Point cloud scatter (coloured by intensity)
        - Rotated bounding boxes per detected object
        - Distance rings at 7 m and 15 m (risk thresholds)
        - Class labels and risk colour coding

        Returns
        -------
        save_path (str)
        """
        if not _MPL_AVAILABLE:
            logger.warning("matplotlib not available — skipping BEV render.")
            return save_path

        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

        # Load raw points
        if not os.path.isfile(bin_path) or os.path.getsize(bin_path) < 16:
            logger.warning(f"BEV: .bin file missing or empty: {bin_path} — generating placeholder.")
            rng = np.random.default_rng(0)
            N = 20_000
            raw = np.stack([
                rng.uniform(1, 65, N).astype(np.float32),
                rng.uniform(-20, 20, N).astype(np.float32),
                np.full(N, -1.73, np.float32),
                rng.uniform(0.1, 0.4, N).astype(np.float32),
            ], axis=1)
        else:
            raw = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)

        if len(raw) > self.max_points:
            idx = np.random.choice(len(raw), self.max_points, replace=False)
            raw = raw[idx]

        fig, ax = plt.subplots(figsize=self.figsize, facecolor="#0A0A0F")
        ax.set_facecolor("#0A0A0F")

        # ── Point cloud (X forward = horizontal, Y left = vertical) ───────────
        intensity    = raw[:, 3]
        int_min, int_max = float(intensity.min()), float(intensity.max())
        norm_int     = (intensity - int_min) / (int_max - int_min + 1e-6)
        ax.scatter(
            raw[:, 0], raw[:, 1],      # x=forward, y=lateral
            c=norm_int,
            cmap="hot",
            s=0.4,
            alpha=0.6,
            zorder=1,
        )

        # ── Distance threshold rings ───────────────────────────────────────────
        if show_dist_rings:
            for r_m, color, label in [
                (7,  "#FF4444", "DANGER  ≤7m"),
                (15, "#FFD700", "CAUTION ≤15m"),
            ]:
                circle = plt.Circle(
                    (0, 0), r_m, color=color,
                    fill=False, linestyle="--", linewidth=1.2, alpha=0.7
                )
                ax.add_patch(circle)
                ax.text(
                    r_m * 0.707, r_m * 0.707, label,
                    color=color, fontsize=7, ha="left", va="bottom",
                    fontfamily="monospace",
                )

        # ── Grid ──────────────────────────────────────────────────────────────
        if show_grid:
            ax.grid(True, color="#222233", linewidth=0.5, alpha=0.5)

        # ── Ego-vehicle marker ─────────────────────────────────────────────────
        ax.plot(0, 0, marker="^", markersize=12, color="#00CFFF",
                zorder=10, label="Ego Vehicle")
        ax.annotate("EGO", (0, 0), xytext=(1.0, 1.5), color="#00CFFF",
                    fontsize=7, fontfamily="monospace")

        # ── Detected bounding boxes ────────────────────────────────────────────
        for rec in records:
            x, y     = rec.box_3d[0], rec.box_3d[1]
            dx, dy   = rec.box_3d[3], rec.box_3d[4]    # width, length
            yaw      = rec.box_3d[6]
            color_hex = self.MATPLOTLIB_RISK_COLORS[rec.risk_level.name]
            icon      = self.CLASS_ICONS.get(rec.label_name, "?")

            # Rotate corners
            corners = self._box_corners_2d(x, y, dx, dy, yaw)
            patch   = plt.Polygon(
                corners, closed=True,
                edgecolor=color_hex, facecolor="none",
                linewidth=2.0, zorder=5,
            )
            ax.add_patch(patch)

            # Label: icon + class + dist
            ax.text(
                x, y + dy / 2 + 1.0,
                f"{icon} {rec.label_name}\n{rec.distance_m:.1f}m",
                color=color_hex,
                fontsize=7,
                ha="center",
                va="bottom",
                fontfamily="monospace",
                fontweight="bold",
                zorder=6,
            )

        # ── Legend ─────────────────────────────────────────────────────────────
        legend_patches = [
            mpatches.Patch(color="#FF2222", label="🔴 DANGER  (≤7m)"),
            mpatches.Patch(color="#FFD700", label="🟡 CAUTION (≤15m)"),
            mpatches.Patch(color="#00E64D", label="🟢 SAFE    (>15m)"),
        ]
        ax.legend(
            handles=legend_patches,
            loc="upper right",
            facecolor="#111122",
            edgecolor="#334466",
            labelcolor="white",
            fontsize=8,
        )

        # ── Axis decoration ────────────────────────────────────────────────────
        ax.set_xlim(x_range)
        ax.set_ylim(y_range)
        ax.set_xlabel("X — Forward (m)", color="#8899AA", fontsize=9)
        ax.set_ylabel("Y — Lateral (m)", color="#8899AA", fontsize=9)
        ax.tick_params(colors="#8899AA")
        ax.set_title(
            "🛡️  LiDARGuard AI  —  Bird's Eye View",
            color="white", fontsize=13, fontweight="bold", pad=10,
        )
        for spine in ax.spines.values():
            spine.set_edgecolor("#334466")

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="#0A0A0F")
        plt.close(fig)
        logger.info("BEV image saved → %s", save_path)
        return save_path

    # =========================================================================
    # 5.  VIDEO EXPORT (sequence of BEV frames → MP4)
    # =========================================================================

    def render_video(
        self,
        bin_paths:   List[str],
        records_seq: List[List[RiskRecord]],
        save_path:   str = "output/lidarguard_demo.mp4",
        fps:         int = 5,
    ) -> str:
        """
        Compile a sequence of BEV frames into an .mp4 video.

        Parameters
        ----------
        bin_paths   : list of .bin file paths (one per frame)
        records_seq : list of RiskRecord lists (parallel to bin_paths)
        save_path   : output video path
        fps         : frames per second

        Returns
        -------
        save_path (str)
        """
        try:
            import imageio
        except ImportError:
            logger.error("imageio not installed — cannot export video.")
            return save_path

        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        frame_paths = []

        for i, (bp, recs) in enumerate(zip(bin_paths, records_seq)):
            frame_path = f"/tmp/lidarguard_frame_{i:04d}.png"
            self.render_bev(bp, recs, save_path=frame_path)
            frame_paths.append(frame_path)

        if frame_paths:
            with imageio.get_writer(save_path, fps=fps, macro_block_size=1) as writer:
                for fp in frame_paths:
                    img = imageio.imread(fp)
                    writer.append_data(img)
            logger.info("Video saved → %s  (%d frames @ %d fps)", save_path, len(frame_paths), fps)

        return save_path

    # =========================================================================
    # 5b. INTERACTIVE 3D — PLOTLY
    # =========================================================================

    def render_3d_interactive(
        self,
        bin_path:   str,
        records:    list,
        save_html:  Optional[str] = None,
        max_points: int           = 25_000,
        title:      str           = "LiDARGuard AI — Interactive 3D Scene",
    ):
        """
        Render an interactive Plotly 3D scene with:
        - Point cloud coloured by height (z)
        - 3D bounding boxes coloured by risk level
        - Object labels (class + distance)

        Returns
        -------
        plotly.graph_objects.Figure  (also saved as .html if save_html given)
        """
        if not _PLOTLY_AVAILABLE:
            logger.error("plotly is required for interactive 3D. Install with: pip install plotly")
            return None

        # ── Load & downsample point cloud ─────────────────────────────────────
        if not os.path.isfile(bin_path) or os.path.getsize(bin_path) < 16:
            rng = np.random.default_rng(0)
            N   = max_points
            raw = np.stack([
                rng.uniform(1, 65, N).astype(np.float32),
                rng.uniform(-20, 20, N).astype(np.float32),
                np.full(N, -1.73, np.float32) + rng.normal(0, 0.15, N).astype(np.float32),
                rng.uniform(0.1, 0.4, N).astype(np.float32),
            ], axis=1)
        else:
            raw = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)

        if len(raw) > max_points:
            idx = np.random.choice(len(raw), max_points, replace=False)
            raw = raw[idx]

        # ── Colour by height ──────────────────────────────────────────────────
        z_min, z_max = float(raw[:, 2].min()), float(raw[:, 2].max())
        z_norm = (raw[:, 2] - z_min) / (z_max - z_min + 1e-6)

        traces: list = []

        # ── Point cloud trace ─────────────────────────────────────────────────
        traces.append(go.Scatter3d(
            x=raw[:, 0], y=raw[:, 1], z=raw[:, 2],
            mode="markers",
            marker=dict(
                size=1.2,
                color=z_norm,
                colorscale="Hot",
                opacity=0.55,
                showscale=False,
            ),
            name="LiDAR Points",
            hoverinfo="skip",
        ))

        # ── Bounding boxes ────────────────────────────────────────────────────
        PLOTLY_RISK_COLORS = {
            "DANGER":  "#FF3333",
            "CAUTION": "#FFD700",
            "SAFE":    "#00E64D",
        }

        box_legend_added: set = set()

        for rec in records:
            cx, cy, cz = float(rec.box_3d[0]), float(rec.box_3d[1]), float(rec.box_3d[2])
            l,  w,  h  = float(rec.box_3d[3]), float(rec.box_3d[4]), float(rec.box_3d[5])
            yaw        = float(rec.box_3d[6]) if len(rec.box_3d) > 6 else 0.0
            risk_name  = rec.risk_level.name
            color      = PLOTLY_RISK_COLORS.get(risk_name, "#FFFFFF")

            corners = self._box_corners_3d(cx, cy, cz, l, w, h, yaw)

            # 12 edges of the box
            edges = [
                (0,1),(1,2),(2,3),(3,0),   # bottom face
                (4,5),(5,6),(6,7),(7,4),   # top face
                (0,4),(1,5),(2,6),(3,7),   # verticals
            ]
            for i, (a, b) in enumerate(edges):
                show = (risk_name not in box_legend_added) and (i == 0)
                if show:
                    box_legend_added.add(risk_name)
                traces.append(go.Scatter3d(
                    x=[corners[a, 0], corners[b, 0]],
                    y=[corners[a, 1], corners[b, 1]],
                    z=[corners[a, 2], corners[b, 2]],
                    mode="lines",
                    line=dict(color=color, width=4),
                    name=f"{risk_name}" if show else None,
                    legendgroup=risk_name,
                    showlegend=show,
                    hoverinfo="skip",
                ))

            # ── Label at top-centre of box ────────────────────────────────────
            icon = self.CLASS_ICONS.get(rec.label_name, "")
            traces.append(go.Scatter3d(
                x=[cx], y=[cy], z=[cz + h / 2 + 0.35],
                mode="text",
                text=[f"{icon} {rec.label_name}<br>{rec.distance_m:.1f}m"],
                textfont=dict(color=color, size=9, family="monospace"),
                legendgroup=risk_name,
                showlegend=False,
                hovertemplate=(
                    f"<b>{rec.label_name}</b><br>"
                    f"Score: {rec.score:.2f}<br>"
                    f"Dist: {rec.distance_m:.1f} m<br>"
                    f"Risk: {risk_name}<extra></extra>"
                ),
            ))

        # ── Ego vehicle marker ────────────────────────────────────────────────
        traces.append(go.Scatter3d(
            x=[0], y=[0], z=[0],
            mode="markers+text",
            marker=dict(size=6, color="#00CCFF", symbol="diamond"),
            text=["EGO"],
            textfont=dict(color="#00CCFF", size=10),
            name="EGO",
            showlegend=True,
        ))

        # ── Layout ────────────────────────────────────────────────────────────
        fig = go.Figure(data=traces)
        fig.update_layout(
            paper_bgcolor="#0D1117",
            plot_bgcolor="#0D1117",
            font=dict(color="white"),
            title=dict(
                text=title,
                font=dict(color="white", size=14),
                x=0.5,
            ),
            legend=dict(
                bgcolor="#161B22",
                bordercolor="#334466",
                borderwidth=1,
                font=dict(color="white"),
            ),
            scene=dict(
                bgcolor="#0D1117",
                xaxis=dict(
                    title="X — Forward (m)",
                    gridcolor="#222244",
                    zerolinecolor="#334466",
                    color="#8899AA",
                ),
                yaxis=dict(
                    title="Y — Lateral (m)",
                    gridcolor="#222244",
                    zerolinecolor="#334466",
                    color="#8899AA",
                ),
                zaxis=dict(
                    title="Z — Height (m)",
                    gridcolor="#222244",
                    zerolinecolor="#334466",
                    color="#8899AA",
                ),
                camera=dict(
                    eye=dict(x=0.6, y=-2.2, z=1.2),
                    up=dict(x=0, y=0, z=1),
                ),
                aspectmode="manual",
                aspectratio=dict(x=2.5, y=1.2, z=0.35),
            ),
            margin=dict(l=0, r=0, t=50, b=0),
            height=680,
        )

        if save_html:
            os.makedirs(os.path.dirname(save_html) or ".", exist_ok=True)
            fig.write_html(save_html, include_plotlyjs="cdn")
            logger.info("Interactive 3D saved → %s", save_html)

        return fig

    # =========================================================================
    # 6.  HELPERS
    # =========================================================================

    @staticmethod
    def _box_corners_3d(
        cx: float, cy: float, cz: float,
        l: float,  w: float,  h: float,
        yaw: float,
    ) -> np.ndarray:
        """
        Compute 8 corners of a 3D oriented bounding box.

        Returns
        -------
        np.ndarray of shape (8, 3) — corners in world frame
        """
        hl, hw, hh = l / 2.0, w / 2.0, h / 2.0
        # 8 corners in local (box-centred) frame, z origin = box bottom
        local = np.array([
            [-hl, -hw, 0],
            [ hl, -hw, 0],
            [ hl,  hw, 0],
            [-hl,  hw, 0],
            [-hl, -hw, h],
            [ hl, -hw, h],
            [ hl,  hw, h],
            [-hl,  hw, h],
        ], dtype=np.float64)
        # Yaw rotation (CCW around z)
        c, s = np.cos(yaw), np.sin(yaw)
        R = np.array([[c, -s, 0],
                      [s,  c, 0],
                      [0,  0, 1]], dtype=np.float64)
        # Place box bottom at cz - h/2
        origin = np.array([cx, cy, cz - hh])
        return (R @ local.T).T + origin

    @staticmethod
    def _box_corners_2d(
        cx: float, cy: float,
        dx: float, dy: float,
        yaw: float,
    ) -> np.ndarray:
        """
        Compute the 4 corner positions of a 2D rotated rectangle.

        Parameters
        ----------
        cx, cy : centre (x-forward, y-lateral)
        dx, dy : full extents (dx = width along x, dy = length along y)
        yaw    : rotation in radians (CCW positive)

        Returns
        -------
        np.ndarray of shape (4, 2)
        """
        hw, hl = dx / 2.0, dy / 2.0
        corners_local = np.array([
            [ hw,  hl],
            [-hw,  hl],
            [-hw, -hl],
            [ hw, -hl],
        ], dtype=np.float64)

        c, s = np.cos(yaw), np.sin(yaw)
        R    = np.array([[c, -s], [s, c]])
        corners_world = (R @ corners_local.T).T + np.array([cx, cy])
        return corners_world

    def __repr__(self) -> str:
        return (
            f"PointCloudRenderer("
            f"point_size={self.point_size}, "
            f"max_points={self.max_points})"
        )
