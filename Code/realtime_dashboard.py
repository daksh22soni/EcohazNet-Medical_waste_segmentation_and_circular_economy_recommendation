"""OpenCV live dashboard for structured EcoHazNet real-time results."""

from __future__ import annotations

import logging
from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Deque, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from realtime_inference import RealtimeFrameResult


LOGGER = logging.getLogger("realtime_dashboard")


@dataclass(frozen=True)
class RealtimeDashboardConfig:
    """Visual and persistence configuration for the live dashboard."""

    canvas_width: int = 1600
    canvas_height: int = 900
    history_length: int = 300
    maximum_object_rows: int = 9
    snapshot_directory: Path = Path("runs/realtime/snapshots")

    def validate(self) -> None:
        """Validate dimensions and bounded-history settings."""
        if self.canvas_width < 1500 or self.canvas_height < 900:
            raise ValueError("Dashboard canvas must be at least 1500x900 pixels.")
        if self.history_length <= 1:
            raise ValueError("history_length must be greater than one.")
        if self.maximum_object_rows <= 0:
            raise ValueError("maximum_object_rows must be positive.")


class RealtimeDashboard:
    """Render Phase 2A–6 results without performing model inference."""

    _BACKGROUND = (20, 24, 31)
    _PANEL = (31, 38, 48)
    _BORDER = (66, 77, 91)
    _TEXT = (235, 239, 244)
    _MUTED = (158, 169, 184)
    _ACCENT = (78, 205, 196)
    _RISK = (80, 100, 245)
    _UNCERTAINTY = (235, 170, 70)

    def __init__(self, config: Optional[RealtimeDashboardConfig] = None) -> None:
        self._config = config or RealtimeDashboardConfig()
        self._config.validate()
        self._risk_history: Deque[Tuple[int, float]] = deque(
            maxlen=self._config.history_length
        )
        self._uncertainty_history: Deque[Tuple[int, float]] = deque(
            maxlen=self._config.history_length
        )
        self._carbon_history: Deque[Tuple[int, float]] = deque(
            maxlen=self._config.history_length
        )

    def reset(self) -> None:
        """Clear bounded graphs while keeping the active session running."""
        self._risk_history.clear()
        self._uncertainty_history.clear()
        self._carbon_history.clear()
        LOGGER.info("Live dashboard graph history reset.")

    def save_snapshot(self, dashboard_bgr: np.ndarray, frame_index: int) -> Path:
        """Save the displayed dashboard canvas, not the unannotated raw frame."""
        self._config.snapshot_directory.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_path = self._config.snapshot_directory / (
            f"ecohaznet_frame_{frame_index:06d}_{timestamp}.png"
        )
        if not cv2.imwrite(str(output_path), dashboard_bgr):
            raise OSError(f"OpenCV failed to save snapshot '{output_path}'.")
        LOGGER.info("Saved realtime dashboard snapshot to '%s'.", output_path)
        return output_path

    def render(
        self,
        frame_bgr: np.ndarray,
        frame_result: RealtimeFrameResult,
        session_elapsed_seconds: float,
        frames_processed: int,
    ) -> np.ndarray:
        """Build a complete live dashboard canvas from one structured result."""
        self._update_histories(frame_result)
        canvas = np.full(
            (self._config.canvas_height, self._config.canvas_width, 3),
            self._BACKGROUND,
            dtype=np.uint8,
        )
        self._draw_header(canvas, frame_result, session_elapsed_seconds, frames_processed)
        annotated = self._annotate_frame(frame_bgr, frame_result)
        self._place_letterboxed(canvas, annotated, (20, 105, 1030, 550))
        self._draw_graphs(canvas)
        self._draw_sidebar(canvas, frame_result)
        self._put_text(
            canvas,
            "Q/ESC Stop   P Pause/Resume   R Reset graphs   S Save snapshot",
            (20, self._config.canvas_height - 14),
            0.52,
            self._MUTED,
        )
        return canvas

    def _update_histories(self, result: RealtimeFrameResult) -> None:
        """Record actual values; periodic cached values are not duplicated."""
        self._risk_history.append(
            (result.frame_index, float(result.scene_risk_result.scene_risk_score))
        )
        if result.uncertainty_updated and result.uncertainty_result is not None:
            self._uncertainty_history.append(
                (
                    result.frame_index,
                    float(result.uncertainty_result.average_uncertainty_score),
                )
            )
        if result.carbon_updated and result.carbon_result is not None:
            self._carbon_history.append(
                (
                    result.frame_index,
                    float(
                        result.carbon_result.total_object_carbon_footprint_kg_co2e
                    ),
                )
            )

    def _draw_header(
        self,
        canvas: np.ndarray,
        result: RealtimeFrameResult,
        elapsed: float,
        frames_processed: int,
    ) -> None:
        """Render title and truthful top-line live metrics."""
        self._put_text(canvas, "ECOHAZNET LIVE", (20, 34), 0.82, self._TEXT, 2)
        metrics = [
            ("FPS", f"{result.smoothed_fps:.1f}"),
            ("FRAME", str(result.frame_index)),
            ("OBJECTS", str(result.standardized_prediction.object_count)),
            ("RISK", result.scene_risk_result.scene_risk_level.value),
            (
                "UNCERTAINTY",
                self._format_optional(
                    result.uncertainty_result.average_uncertainty_score
                    if result.uncertainty_result is not None
                    else None,
                    3,
                ),
            ),
            (
                "CARBON kg CO2e",
                self._format_optional(
                    result.carbon_result.total_object_carbon_footprint_kg_co2e
                    if result.carbon_result is not None
                    else None,
                    4,
                ),
            ),
            ("ELAPSED", self._format_duration(elapsed)),
            ("PROCESSED", str(frames_processed)),
        ]
        metric_width = (self._config.canvas_width - 40) // len(metrics)
        for index, (label, value) in enumerate(metrics):
            x_pos = 20 + index * metric_width
            self._put_text(canvas, label, (x_pos, 61), 0.35, self._MUTED)
            self._put_text(canvas, value, (x_pos, 85), 0.55, self._ACCENT, 1)

    def _annotate_frame(
        self, frame_bgr: np.ndarray, result: RealtimeFrameResult
    ) -> np.ndarray:
        """Draw existing masks, boxes, labels, confidence, and hazards."""
        annotated = frame_bgr.copy()
        overlay = annotated.copy()
        severity_colors = {
            "Low": (70, 190, 80),
            "Moderate": (30, 185, 245),
            "High": (30, 100, 245),
            "Critical": (55, 55, 235),
        }
        for record in result.standardized_prediction.objects:
            color = severity_colors.get(record.hazard_severity, self._ACCENT)
            if record.segmentation_polygon:
                polygon = np.asarray(record.segmentation_polygon, dtype=np.int32)
                cv2.fillPoly(overlay, [polygon], color)
                cv2.polylines(annotated, [polygon], True, color, 2)
            x_min, y_min, x_max, y_max = (
                int(round(value)) for value in record.bounding_box_xyxy
            )
            cv2.rectangle(annotated, (x_min, y_min), (x_max, y_max), color, 2)
            label = (
                f"{record.class_name} {record.detection_confidence:.2f} | "
                f"{record.hazard_severity}"
            )
            self._put_text(
                annotated,
                label,
                (x_min, max(18, y_min - 7)),
                0.45,
                color,
                1,
            )
        return cv2.addWeighted(overlay, 0.22, annotated, 0.78, 0.0)

    def _draw_graphs(self, canvas: np.ndarray) -> None:
        """Draw bounded risk, uncertainty, and carbon histories."""
        graph_top = 670
        graph_height = 185
        graph_width = 330
        self._draw_line_graph(
            canvas,
            list(self._risk_history),
            (20, graph_top, graph_width, graph_height),
            "Risk Score Over Time",
            self._RISK,
            fixed_range=(0.0, 1.0),
        )
        self._draw_line_graph(
            canvas,
            list(self._uncertainty_history),
            (365, graph_top, graph_width, graph_height),
            "Model Uncertainty Over Time",
            self._UNCERTAINTY,
            fixed_range=(0.0, 1.0),
        )
        self._draw_line_graph(
            canvas,
            list(self._carbon_history),
            (710, graph_top, graph_width, graph_height),
            "Per-Evaluation Carbon Estimate",
            self._ACCENT,
            fixed_range=None,
        )

    def _draw_sidebar(self, canvas: np.ndarray, result: RealtimeFrameResult) -> None:
        """Render object, contamination, carbon, and decision panels."""
        x_pos, width = 1060, self._config.canvas_width - 1080
        self._panel(canvas, (x_pos, 105, width, 275), "DETECTED OBJECTS")
        row_y = 140
        objects = result.standardized_prediction.objects
        if not objects:
            self._put_text(canvas, "No detections", (x_pos + 14, row_y), 0.46, self._MUTED)
        for index, record in enumerate(objects[: self._config.maximum_object_rows]):
            text = (
                f"{index + 1:02d}  {record.class_name[:23]:23s} "
                f"{record.detection_confidence:.2f}  {record.hazard_severity}"
            )
            self._put_text(canvas, text, (x_pos + 14, row_y), 0.40, self._TEXT)
            row_y += 24
        if len(objects) > self._config.maximum_object_rows:
            self._put_text(
                canvas,
                f"+ {len(objects) - self._config.maximum_object_rows} more object(s)",
                (x_pos + 14, row_y),
                0.40,
                self._MUTED,
            )

        self._panel(canvas, (x_pos, 395, width, 135), "HAZARD / SCENE RISK")
        risk = result.scene_risk_result
        contamination = result.contamination_result
        risk_lines = [
            f"Risk level: {risk.scene_risk_level.value}",
            f"Risk score: {risk.scene_risk_score:.3f}",
            f"Contamination: {contamination.scene_contamination_severity.value}",
            "Segregation breaches: "
            f"{sum(e.is_segregation_breach for e in contamination.interaction_edges)}",
        ]
        self._draw_lines(canvas, risk_lines, x_pos + 14, 430)

        self._panel(canvas, (x_pos, 545, width, 130), "CARBON INTELLIGENCE")
        carbon = result.carbon_result
        if carbon is None:
            carbon_lines = ["Carbon analysis: N/A"]
        else:
            carbon_lines = [
                f"Footprint: {carbon.total_object_carbon_footprint_kg_co2e:.4f} kg CO2e",
                "Estimated avoided emissions: "
                f"{carbon.total_estimated_avoided_emissions_kg_co2e:.4f} kg CO2e",
                f"Mapped objects: {len(carbon.object_records)}",
            ]
        self._draw_lines(canvas, carbon_lines, x_pos + 14, 580)

        self._panel(canvas, (x_pos, 690, width, 165), "CIRCULAR ECONOMY")
        decision = result.circular_economy_result
        if decision is None:
            decision_lines = ["Decision analysis: N/A"]
        else:
            pathways = Counter(decision.primary_pathway_distribution)
            dominant = pathways.most_common(1)[0][0] if pathways else "N/A"
            decision_lines = [
                f"Dominant route: {dominant}",
                f"Sustainability score: {decision.scene_average_sustainability_score:.3f}",
                f"Decision confidence: {decision.scene_average_decision_confidence:.3f}",
                f"Updated this frame: {'Yes' if result.decision_updated else 'Cached'}",
            ]
        self._draw_lines(canvas, decision_lines, x_pos + 14, 725)

        if result.optional_phase_errors:
            error_text = " | ".join(result.optional_phase_errors)
            self._put_text(
                canvas,
                f"Optional phase warning: {error_text}",
                (1060, 881),
                0.34,
                self._RISK,
            )

    def _draw_line_graph(
        self,
        canvas: np.ndarray,
        values: Sequence[Tuple[int, float]],
        rectangle: Tuple[int, int, int, int],
        title: str,
        color: Tuple[int, int, int],
        fixed_range: Optional[Tuple[float, float]],
    ) -> None:
        """Render one compact line graph without inventing missing points."""
        x_pos, y_pos, width, height = rectangle
        self._panel(canvas, rectangle, title)
        if not values:
            self._put_text(canvas, "No observations", (x_pos + 12, y_pos + 75), 0.42, self._MUTED)
            return
        plot_left, plot_top = x_pos + 35, y_pos + 35
        plot_width, plot_height = width - 50, height - 55
        x_values = [item[0] for item in values]
        y_values = [item[1] for item in values]
        x_min, x_max = min(x_values), max(x_values)
        if fixed_range is None:
            y_min, y_max = min(y_values), max(y_values)
            if abs(y_max - y_min) < 1e-12:
                padding = max(abs(y_max) * 0.1, 0.01)
                y_min, y_max = y_min - padding, y_max + padding
        else:
            y_min, y_max = fixed_range
        points: List[Tuple[int, int]] = []
        for frame_index, value in values:
            x_fraction = 0.0 if x_max == x_min else (frame_index - x_min) / (x_max - x_min)
            y_fraction = (value - y_min) / max(y_max - y_min, 1e-12)
            x_coord = int(plot_left + x_fraction * plot_width)
            y_coord = int(plot_top + plot_height - np.clip(y_fraction, 0.0, 1.0) * plot_height)
            points.append((x_coord, y_coord))
        if len(points) > 1:
            cv2.polylines(canvas, [np.asarray(points, dtype=np.int32)], False, color, 2)
        else:
            cv2.circle(canvas, points[0], 3, color, -1)
        self._put_text(canvas, f"{y_max:.3f}", (x_pos + 3, plot_top + 4), 0.30, self._MUTED)
        self._put_text(
            canvas,
            f"{y_min:.3f}",
            (x_pos + 3, plot_top + plot_height),
            0.30,
            self._MUTED,
        )

    def _panel(
        self, canvas: np.ndarray, rectangle: Tuple[int, int, int, int], title: str
    ) -> None:
        """Draw a consistently styled dashboard panel."""
        x_pos, y_pos, width, height = rectangle
        cv2.rectangle(canvas, (x_pos, y_pos), (x_pos + width, y_pos + height), self._PANEL, -1)
        cv2.rectangle(canvas, (x_pos, y_pos), (x_pos + width, y_pos + height), self._BORDER, 1)
        self._put_text(canvas, title, (x_pos + 10, y_pos + 23), 0.46, self._ACCENT, 1)

    @staticmethod
    def _place_letterboxed(
        canvas: np.ndarray,
        image: np.ndarray,
        rectangle: Tuple[int, int, int, int],
    ) -> None:
        """Fit an image into a rectangle without distorting aspect ratio."""
        x_pos, y_pos, width, height = rectangle
        scale = min(width / image.shape[1], height / image.shape[0])
        resized_width = max(1, int(image.shape[1] * scale))
        resized_height = max(1, int(image.shape[0] * scale))
        resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
        left = x_pos + (width - resized_width) // 2
        top = y_pos + (height - resized_height) // 2
        canvas[top : top + resized_height, left : left + resized_width] = resized

    def _draw_lines(self, canvas: np.ndarray, lines: Sequence[str], x_pos: int, y_pos: int) -> None:
        """Render clipped text rows inside a panel."""
        for line in lines:
            self._put_text(canvas, line[:58], (x_pos, y_pos), 0.40, self._TEXT)
            y_pos += 23

    @staticmethod
    def _put_text(
        image: np.ndarray,
        text: str,
        origin: Tuple[int, int],
        scale: float,
        color: Tuple[int, int, int],
        thickness: int = 1,
    ) -> None:
        """Draw anti-aliased OpenCV text."""
        cv2.putText(
            image,
            str(text),
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )

    @staticmethod
    def _format_optional(value: Optional[float], decimals: int) -> str:
        """Represent missing values explicitly rather than as a fake zero."""
        return "N/A" if value is None else f"{float(value):.{decimals}f}"

    @staticmethod
    def _format_duration(seconds: float) -> str:
        """Format an actual elapsed duration as HH:MM:SS."""
        total_seconds = max(0, int(seconds))
        hours, remainder = divmod(total_seconds, 3600)
        minutes, secs = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
