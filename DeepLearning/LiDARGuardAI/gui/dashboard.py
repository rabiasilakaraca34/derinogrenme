"""
==============================================================================
LiDARGuard AI — Dashboard
==============================================================================
Real-time collision warning dashboard.

Two render modes:
  - COLAB mode  : ipywidgets + matplotlib, rendered inline in the notebook
  - LOCAL mode  : falls back to a rich terminal summary (PyQt5 optional)

The dashboard is driven by the InferenceEngine and RiskAnalyzer outputs and
is designed to refresh each time a new .bin file is processed.

Usage (Colab notebook)
----------------------
    dash = LiDARGuardDashboard(engine, renderer)
    dash.display()              # renders the ipywidgets panel
    dash.update("frame.bin")    # call per frame to refresh display
==============================================================================
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# ── Optional imports —– dashboard degrades gracefully if packages missing ─────
try:
    import ipywidgets as widgets
    from IPython.display import display, clear_output, HTML, Image
    _WIDGETS_AVAILABLE = True
except ImportError:
    _WIDGETS_AVAILABLE = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    _MPL_AVAILABLE = True
except ImportError:
    _MPL_AVAILABLE = False

from detection.risk_analyzer import RiskRecord, RiskLevel
from detection.inference_engine import InferenceEngine
from visualization.renderer import PointCloudRenderer


# ── CSS / HTML templates ──────────────────────────────────────────────────────

_CSS = """
<style>
  .lg-card      { background:#0D1117; border:1px solid #30363D; border-radius:8px;
                  padding:12px 16px; margin:6px 0; font-family:monospace; }
  .lg-title     { color:#58A6FF; font-size:22px; font-weight:bold; }
  .lg-subtitle  { color:#8B949E; font-size:12px; }
  .lg-danger    { color:#FF4444; font-weight:bold; font-size:16px; }
  .lg-caution   { color:#FFD700; font-weight:bold; font-size:16px; }
  .lg-safe      { color:#3FB950; font-weight:bold; font-size:16px; }
  .lg-value     { color:#E6EDF3; }
  .lg-label     { color:#8B949E; font-size:11px; }
  .lg-row       { display:flex; gap:16px; margin:4px 0; }
  .lg-metric    { background:#161B22; border:1px solid #21262D; border-radius:6px;
                  padding:8px 12px; flex:1; text-align:center; }
  .lg-alert-box { border-radius:6px; padding:10px 14px; font-size:14px;
                  font-weight:bold; text-align:center; margin:8px 0; }
  .danger-box   { background:#3D1010; border:2px solid #FF4444; color:#FF6666; }
  .caution-box  { background:#3D3010; border:2px solid #FFD700; color:#FFE44D; }
  .safe-box     { background:#0D3D1A; border:2px solid #3FB950; color:#56D364; }
</style>
"""

_BANNER_HTML = """
<div class="lg-card">
  <div class="lg-title">🛡️ LiDARGuard AI</div>
  <div class="lg-subtitle">Real-Time 3D Object Detection &amp; Collision Warning</div>
  <div class="lg-subtitle">Model: PointPillars (KITTI) | Platform: Google Colab</div>
</div>
"""


def _risk_class(risk_name: str) -> str:
    return {"DANGER": "danger-box", "CAUTION": "caution-box", "SAFE": "safe-box"}[risk_name]


def _alert_msg(risk_name: str) -> str:
    return {
        "DANGER":  "⚠️  COLLISION RISK — EMERGENCY BRAKE ADVISORY",
        "CAUTION": "⚠️  Object in proximity — REDUCE SPEED",
        "SAFE":    "✅  All clear — Normal operation",
    }[risk_name]


class LiDARGuardDashboard:
    """
    Interactive collision-warning dashboard.

    Parameters
    ----------
    engine   : InferenceEngine instance
    renderer : PointCloudRenderer instance
    output_dir : directory to save rendered frames
    """

    def __init__(
        self,
        engine:     InferenceEngine,
        renderer:   PointCloudRenderer,
        output_dir: str = "output",
    ) -> None:
        self.engine     = engine
        self.renderer   = renderer
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # State
        self._current_records: List[RiskRecord] = []
        self._frame_count  = 0
        self._last_bin_path = ""

        # Widget placeholders (initialized in display())
        self._alert_widget  = None
        self._stats_widget  = None
        self._table_widget  = None
        self._image_widget  = None
        self._out_widget    = None

    # =========================================================================
    # PUBLIC API
    # =========================================================================

    def display(self) -> None:
        """
        Build and display the full dashboard panel in a Colab/Jupyter cell.
        Call once to initialize the UI; then call update() per frame.
        """
        if not _WIDGETS_AVAILABLE:
            logger.warning("ipywidgets not available — using terminal mode.")
            return

        from IPython.display import display as ipy_display, HTML

        # Static banner
        ipy_display(HTML(_CSS + _BANNER_HTML))

        # Dynamic widgets
        self._alert_widget = widgets.HTML(value=self._render_alert_html(RiskLevel.SAFE))
        self._stats_widget = widgets.HTML(value=self._render_stats_html([]))
        self._table_widget = widgets.HTML(value="<p style='color:#555'>Awaiting first frame...</p>")
        self._image_widget = widgets.HTML(value="")

        panel = widgets.VBox([
            self._alert_widget,
            self._stats_widget,
            self._table_widget,
            self._image_widget,
        ], layout=widgets.Layout(width="100%"))

        ipy_display(panel)

    def update(
        self,
        bin_path: str,
        save_bev: bool = True,
    ) -> List[RiskRecord]:
        """
        Process a new point cloud frame and refresh the dashboard.

        Parameters
        ----------
        bin_path : path to KITTI .bin file
        save_bev : if True, saves BEV image and embeds it in the dashboard

        Returns
        -------
        List[RiskRecord] — detection results for this frame
        """
        self._last_bin_path = bin_path
        self._frame_count  += 1

        # ── Run inference ─────────────────────────────────────────────────────
        records = self.engine.run(bin_path, verbose=False)
        self._current_records = records

        # ── Update widgets ─────────────────────────────────────────────────────
        if _WIDGETS_AVAILABLE and self._alert_widget is not None:
            top_risk = self.engine._analyzer.get_highest_risk(records)
            self._alert_widget.value  = self._render_alert_html(top_risk)
            self._stats_widget.value  = self._render_stats_html(records)
            self._table_widget.value  = self._render_table_html(records)

            if save_bev and _MPL_AVAILABLE:
                bev_path = os.path.join(self.output_dir, f"bev_{self._frame_count:04d}.png")
                self.renderer.render_bev(bin_path, records, save_path=bev_path)
                self._image_widget.value = self._embed_image_html(bev_path)
        else:
            # Terminal fallback
            self._terminal_print(records)

        return records

    def run_demo(
        self,
        bin_paths: List[str],
        pause_sec: float = 0.5,
    ) -> None:
        """
        Animate through a list of .bin files, updating the dashboard per frame.

        Parameters
        ----------
        bin_paths : list of .bin files to process sequentially
        pause_sec : sleep between frames (simulates real-time streaming)
        """
        self.display()
        for bp in bin_paths:
            self.update(bp)
            time.sleep(pause_sec)

    # =========================================================================
    # HTML RENDERING HELPERS
    # =========================================================================

    def _render_alert_html(self, top_risk: RiskLevel) -> str:
        risk_name = top_risk.name
        css_class = _risk_class(risk_name)
        message   = _alert_msg(risk_name)
        return (
            f'<div class="lg-alert-box {css_class}">'
            f'{message}'
            f'</div>'
        )

    def _render_stats_html(self, records: List[RiskRecord]) -> str:
        n_total   = len(records)
        n_danger  = sum(1 for r in records if r.risk_level == RiskLevel.DANGER)
        n_caution = sum(1 for r in records if r.risk_level == RiskLevel.CAUTION)
        n_safe    = sum(1 for r in records if r.risk_level == RiskLevel.SAFE)

        nearest = min((r.distance_m for r in records), default=None)
        nearest_str = f"{nearest:.1f} m" if nearest is not None else "—"

        stats_info  = self.engine.stats()
        fps_str     = f"{stats_info['fps']:.1f}" if stats_info['fps'] > 0 else "—"
        latency_str = f"{stats_info['avg_latency_ms']:.0f} ms"

        return f"""
        <div class='lg-card'>
          <div class='lg-row'>
            <div class='lg-metric'>
              <div class='lg-label'>OBJECTS</div>
              <div class='lg-value' style='font-size:20px'>{n_total}</div>
            </div>
            <div class='lg-metric'>
              <div class='lg-label'>🔴 DANGER</div>
              <div class='lg-danger' style='font-size:20px'>{n_danger}</div>
            </div>
            <div class='lg-metric'>
              <div class='lg-label'>🟡 CAUTION</div>
              <div class='lg-caution' style='font-size:20px'>{n_caution}</div>
            </div>
            <div class='lg-metric'>
              <div class='lg-label'>🟢 SAFE</div>
              <div class='lg-safe' style='font-size:20px'>{n_safe}</div>
            </div>
            <div class='lg-metric'>
              <div class='lg-label'>NEAREST</div>
              <div class='lg-value' style='font-size:18px'>{nearest_str}</div>
            </div>
            <div class='lg-metric'>
              <div class='lg-label'>FPS</div>
              <div class='lg-value' style='font-size:18px'>{fps_str}</div>
            </div>
            <div class='lg-metric'>
              <div class='lg-label'>LATENCY</div>
              <div class='lg-value' style='font-size:18px'>{latency_str}</div>
            </div>
          </div>
        </div>
        """

    def _render_table_html(self, records: List[RiskRecord]) -> str:
        if not records:
            return "<div class='lg-card' style='color:#555'>No objects detected.</div>"

        rows = ""
        for i, rec in enumerate(records):
            color = {
                "DANGER":  "#FF4444",
                "CAUTION": "#FFD700",
                "SAFE":    "#3FB950",
            }[rec.risk_level.name]
            icon = {"Car": "🚗", "Pedestrian": "🚶", "Cyclist": "🚲"}.get(rec.label_name, "●")
            rows += f"""
            <tr>
              <td style='color:#8B949E'>{i+1}</td>
              <td>{icon} {rec.label_name}</td>
              <td style='color:{color};font-weight:bold'>{rec.risk_level.name}</td>
              <td>{rec.distance_m:.2f} m</td>
              <td>{rec.score:.3f}</td>
              <td>({rec.box_3d[0]:+.1f}, {rec.box_3d[1]:+.1f}, {rec.box_3d[2]:+.1f})</td>
            </tr>
            """

        return f"""
        <div class='lg-card'>
          <table style='width:100%;border-collapse:collapse;font-family:monospace;font-size:12px;color:#E6EDF3'>
            <thead>
              <tr style='color:#58A6FF;border-bottom:1px solid #30363D'>
                <th style='text-align:left;padding:4px'>#</th>
                <th style='text-align:left;padding:4px'>Class</th>
                <th style='text-align:left;padding:4px'>Risk</th>
                <th style='text-align:left;padding:4px'>Distance</th>
                <th style='text-align:left;padding:4px'>Score</th>
                <th style='text-align:left;padding:4px'>Centre (x,y,z)</th>
              </tr>
            </thead>
            <tbody>{rows}</tbody>
          </table>
        </div>
        """

    @staticmethod
    def _embed_image_html(img_path: str) -> str:
        """Embed a PNG as a base64 data-URI in HTML (Colab-safe)."""
        try:
            import base64
            with open(img_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
            return (
                f'<div class="lg-card">'
                f'<img src="data:image/png;base64,{b64}" '
                f'style="width:100%;border-radius:6px;"/>'
                f'</div>'
            )
        except Exception as e:
            return f'<p style="color:#555">Image unavailable: {e}</p>'

    # =========================================================================
    # TERMINAL FALLBACK
    # =========================================================================

    def _terminal_print(self, records: List[RiskRecord]) -> None:
        """Rich terminal output when running outside Jupyter."""
        print(f"\n{'═'*60}")
        print(f"  🛡️  LiDARGuard AI  |  Frame #{self._frame_count}")
        print(f"{'═'*60}")

        if not records:
            print("  ⚠️  No detections above threshold.")
        else:
            for rec in records:
                icon = {"DANGER": "🔴", "CAUTION": "🟡", "SAFE": "🟢"}[rec.risk_level.name]
                print(
                    f"  {icon} {rec.label_name:<12} "
                    f"dist={rec.distance_m:.2f}m  "
                    f"score={rec.score:.3f}  "
                    f"risk={rec.risk_level.name}"
                )

        top_risk = self.engine._analyzer.get_highest_risk(records)
        print(f"\n  {_alert_msg(top_risk.name)}")
        print(f"{'═'*60}\n")

    def __repr__(self) -> str:
        return (
            f"LiDARGuardDashboard("
            f"frames={self._frame_count}, "
            f"output_dir={self.output_dir!r})"
        )
