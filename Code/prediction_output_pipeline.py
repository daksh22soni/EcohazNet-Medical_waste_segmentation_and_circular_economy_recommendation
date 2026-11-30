"""
prediction_output_pipeline.py

Phase 2C — Prediction Export and Standardized Output Pipeline
EcoHazNet: A YOLO-Based Intelligent Framework for Medical Waste Segmentation,
Hazard Assessment, Carbon Credit Estimation, and Sustainable Recycling
Decision Support.

Purpose
-------
Phase 2A (`perception_engine.py`) and Phase 2B (`hazard_prediction.py`)
already provide per-image JSON export, per-image visualization, and
per-image standardized output objects. This module does NOT duplicate
those. Instead, it fills the genuine gaps needed before Phase 3 can begin:

    1. `StandardizedFrameOutput` / `StandardizedObjectRecord` — a single,
       flat per-image record merging Phase 2A + Phase 2B data, so Phase 3
       depends on only this module, not on `perception_engine.py` or
       `hazard_prediction.py` internals.
    2. Spatial metadata (centroid, pixel area, normalized center) that
       Phase 3's spatial relationship / density analysis will need,
       computed once here.
    3. `AggregatedRunSummary` — run/batch-level statistics across many
       images, which neither prior phase computes.
    4. CSV export (a new format; both prior phases only export JSON).
    5. Human-readable prediction formatting (not implemented anywhere yet).
    6. A combined visualizer drawing detection + hazard information in a
       single pass (2A's and 2B's visualizers each independently draw the
       same bounding box; calling both would double-draw).

No Modifications to Phase 2A / 2B
-----------------------------------
`perception_engine.py` and `hazard_prediction.py` are unchanged. This
module only imports and composes their public interfaces.

Dependency Note
-----------------
This module imports from `perception_engine.py` (Phase 2A) and
`hazard_prediction.py` (Phase 2B), and transitively from
`dataset_verification.py` (Phase 1). All four files must sit in the same
directory.

Usage
-----
Standalone:
    python prediction_output_pipeline.py --image path/to/image.jpg --output-dir runs/
    python prediction_output_pipeline.py --folder path/to/images/ --output-dir runs/

As a library (used by Phase 3):
    from prediction_output_pipeline import PredictionOutputPipeline

    output_pipeline = PredictionOutputPipeline()
    frame_output = output_pipeline.standardize(hazard_result)
"""

# ======================================================================
# 1. IMPORTS
# ======================================================================

from __future__ import annotations

# --- Python Standard Library ---
import argparse
import csv
import json
import logging
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# --- Third-Party Libraries ---
import cv2
import numpy as np
from tqdm import tqdm

try:
    from rich.console import Console
    from rich.table import Table
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False

# --- Project Imports (Phase 1 via Phase 2A / Phase 2B) ---
from dataset_verification import configure_logging
from perception_engine import (
    ModelConfig,
    PerceptionConfig,
    PerceptionEngine,
    resolve_class_names_from_phase_one,
)
from hazard_prediction import (
    HazardAnnotatedDetection,
    HazardAssessedPerceptionResult,
    HazardPredictionBranch,
    SEVERITY_WEIGHT,
)


# ======================================================================
# 2. GLOBAL CONSTANTS
# ======================================================================

# Default output directory name used when no explicit directory is given.
DEFAULT_OUTPUT_DIRECTORY_NAME: str = "ecohaznet_outputs"

# Default filenames for exported artifacts.
DEFAULT_PREDICTIONS_JSON_FILENAME: str = "predictions.json"
DEFAULT_PREDICTIONS_CSV_FILENAME: str = "predictions.csv"

# Severity-to-color mapping for the combined visualizer. This intentionally
# mirrors the palette used in `hazard_prediction.HazardVisualizer` for
# visual consistency across phases, without reaching into that module's
# internal (underscore-prefixed) attribute.
SEVERITY_DISPLAY_COLORS: Dict[str, Tuple[int, int, int]] = {
    "Low": (0, 200, 0),
    "Moderate": (0, 165, 255),
    "High": (0, 69, 255),
    "Critical": (0, 0, 255),
}

# CSV column order for object-level export.
CSV_OBJECT_FIELD_NAMES: Tuple[str, ...] = (
    "image_path",
    "class_id",
    "class_name",
    "detection_confidence",
    "bounding_box_x_min",
    "bounding_box_y_min",
    "bounding_box_x_max",
    "bounding_box_y_max",
    "centroid_x",
    "centroid_y",
    "normalized_center_x",
    "normalized_center_y",
    "bounding_box_area",
    "who_hazard_category",
    "hazard_severity",
    "hazard_severity_weight",
    "hazard_confidence",
    "hazard_rationale",
)

# Module-level logger.
LOGGER: logging.Logger = logging.getLogger("prediction_output_pipeline")


# ======================================================================
# 3. CONFIGURATION
# ======================================================================

@dataclass(frozen=True)
class OutputPipelineConfig:
    """
    Configuration for the Phase 2C output pipeline.

    Attributes:
        output_directory: Directory that exported artifacts are written to.
        export_json: Whether `export()` writes a JSON export.
        export_csv: Whether `export()` writes a CSV export.
    """

    output_directory: Path = field(
        default_factory=lambda: Path(DEFAULT_OUTPUT_DIRECTORY_NAME)
    )
    export_json: bool = True
    export_csv: bool = True


# ----------------------------------------------------------------------
# Output Contract Dataclasses
# ----------------------------------------------------------------------
# These are the ONLY objects Phase 3 should depend on. Phase 3 does not
# need to import anything from perception_engine.py or hazard_prediction.py.
# ----------------------------------------------------------------------

@dataclass
class StandardizedObjectRecord:
    """
    Flat, self-contained record for one detected and hazard-assessed
    object, combining Phase 2A and Phase 2B data plus spatial metadata
    that Phase 3's spatial relationship and density analysis will need.

    Attributes:
        class_id: Integer class identifier.
        class_name: Human-readable class name.
        detection_confidence: Detection confidence in [0, 1].
        bounding_box_xyxy: (x_min, y_min, x_max, y_max) in pixel coordinates.
        segmentation_polygon: Polygon vertices in pixel coordinates, or None.
        bounding_box_centroid_xy: (x, y) pixel-space bounding box center.
        bounding_box_normalized_center_xy: (x, y) bounding box center
            normalized to [0, 1] by image width/height, for comparing
            object positions across differently sized images.
        bounding_box_area: Bounding box area in square pixels.
        who_hazard_category: WHO hazard category name.
        hazard_severity: Hazard severity name.
        hazard_severity_weight: Numeric ordering of severity (higher = worse).
        hazard_confidence: Combined hazard assignment confidence in [0, 1].
        hazard_rationale: Human-readable hazard assignment justification.
    """

    class_id: int
    class_name: str
    detection_confidence: float
    bounding_box_xyxy: Tuple[float, float, float, float]
    segmentation_polygon: Optional[List[Tuple[float, float]]]
    bounding_box_centroid_xy: Tuple[float, float]
    bounding_box_normalized_center_xy: Tuple[float, float]
    bounding_box_area: float
    who_hazard_category: str
    hazard_severity: str
    hazard_severity_weight: int
    hazard_confidence: float
    hazard_rationale: str


@dataclass
class StandardizedFrameOutput:
    """
    Phase 2C's final standardized per-image record. Phase 3 should
    consume this, not Phase 2A's `PerceptionResult` or Phase 2B's
    `HazardAssessedPerceptionResult` directly.

    Attributes:
        image_path: Source image path, if any.
        image_width: Original image width in pixels.
        image_height: Original image height in pixels.
        object_count: Number of objects in `objects`.
        objects: All standardized object records for this image.
        knowledge_base_version: Hazard knowledge base version used.
        inference_time_seconds: Phase 2A model inference wall-clock time.
        model_variant: Identifier of the detection weights used.
        frame_index: Optional zero-based stream frame index.
        timestamp_seconds: Optional stream timestamp in seconds.
    """

    image_path: Optional[Path]
    image_width: int
    image_height: int
    object_count: int
    objects: List[StandardizedObjectRecord]
    knowledge_base_version: str
    inference_time_seconds: float
    model_variant: str
    frame_index: Optional[int] = None
    timestamp_seconds: Optional[float] = None


@dataclass
class AggregatedRunSummary:
    """
    Run/batch-level statistics across an entire set of processed images.
    Neither Phase 2A nor Phase 2B computes anything beyond a single image.

    Attributes:
        total_images: Number of images processed in this run.
        total_objects_detected: Total object count across all images.
        average_objects_per_image: Mean objects detected per image.
        hazard_category_distribution: WHO category name -> total count.
        severity_distribution: Severity name -> total count.
        highest_severity_observed: The single highest severity seen in the
            run, or None if no objects were detected.
        total_inference_time_seconds: Sum of per-image inference times.
    """

    total_images: int
    total_objects_detected: int
    average_objects_per_image: float
    hazard_category_distribution: Dict[str, int]
    severity_distribution: Dict[str, int]
    highest_severity_observed: Optional[str]
    total_inference_time_seconds: float


# ======================================================================
# 4. LOGGER INITIALIZATION
# ======================================================================
# Logging configuration is reused from Phase 1 (`configure_logging`) via
# Phase 2A/2B's existing import chain, not duplicated here. See `main()`.
# ======================================================================


# ======================================================================
# 5. UTILITY FUNCTIONS
# ======================================================================

def compute_bounding_box_centroid(
    bounding_box_xyxy: Tuple[float, float, float, float]
) -> Tuple[float, float]:
    """
    Compute the pixel-space center point of a bounding box.

    Args:
        bounding_box_xyxy: (x_min, y_min, x_max, y_max).

    Returns:
        (center_x, center_y) in pixel coordinates.
    """
    x_min, y_min, x_max, y_max = bounding_box_xyxy
    return ((x_min + x_max) / 2.0, (y_min + y_max) / 2.0)


def compute_bounding_box_area(
    bounding_box_xyxy: Tuple[float, float, float, float]
) -> float:
    """
    Compute the pixel area of a bounding box.

    Args:
        bounding_box_xyxy: (x_min, y_min, x_max, y_max).

    Returns:
        Area in square pixels. Returns 0.0 for degenerate boxes.
    """
    x_min, y_min, x_max, y_max = bounding_box_xyxy
    width = max(0.0, x_max - x_min)
    height = max(0.0, y_max - y_min)
    return width * height


def compute_normalized_center(
    bounding_box_xyxy: Tuple[float, float, float, float],
    image_width: int,
    image_height: int,
) -> Tuple[float, float]:
    """
    Compute a bounding box's center normalized to [0, 1] by image
    dimensions, so object positions are comparable across images of
    different sizes.

    Args:
        bounding_box_xyxy: (x_min, y_min, x_max, y_max).
        image_width: Original image width in pixels.
        image_height: Original image height in pixels.

    Returns:
        (normalized_center_x, normalized_center_y), or (0.0, 0.0) if the
        image dimensions are non-positive.
    """
    if image_width <= 0 or image_height <= 0:
        return (0.0, 0.0)

    center_x, center_y = compute_bounding_box_centroid(bounding_box_xyxy)
    return (center_x / image_width, center_y / image_height)


# ======================================================================
# 6. DATASET PROCESSING
# ======================================================================
# Not applicable. Dataset ownership remains with Phase 1; this phase only
# transforms already-computed Phase 2A/2B outputs.
# ======================================================================


# ======================================================================
# 7. CORE CLASSES
# ======================================================================

class StandardizedOutputBuilder:
    """
    Converts Phase 2B's `HazardAssessedPerceptionResult` into Phase 2C's
    flat `StandardizedFrameOutput`, computing spatial metadata along the
    way.
    """

    @staticmethod
    def build_object_record(
        annotated_detection: HazardAnnotatedDetection,
        image_width: int,
        image_height: int,
    ) -> StandardizedObjectRecord:
        """
        Build a single standardized object record.

        Args:
            annotated_detection: A Phase 2B hazard-annotated detection.
            image_width: Width of the source image, for normalization.
            image_height: Height of the source image, for normalization.

        Returns:
            A `StandardizedObjectRecord`.
        """
        bounding_box = annotated_detection.bounding_box_xyxy
        hazard_prediction = annotated_detection.hazard_prediction

        return StandardizedObjectRecord(
            class_id=annotated_detection.class_id,
            class_name=annotated_detection.class_name,
            detection_confidence=annotated_detection.detection_confidence,
            bounding_box_xyxy=bounding_box,
            segmentation_polygon=annotated_detection.segmentation_polygon,
            bounding_box_centroid_xy=compute_bounding_box_centroid(bounding_box),
            bounding_box_normalized_center_xy=compute_normalized_center(
                bounding_box, image_width, image_height
            ),
            bounding_box_area=compute_bounding_box_area(bounding_box),
            who_hazard_category=hazard_prediction.who_category.value,
            hazard_severity=hazard_prediction.severity.value,
            hazard_severity_weight=SEVERITY_WEIGHT[hazard_prediction.severity],
            hazard_confidence=hazard_prediction.hazard_confidence,
            hazard_rationale=hazard_prediction.rationale,
        )

    @staticmethod
    def build_frame_output(
        hazard_result: HazardAssessedPerceptionResult,
    ) -> StandardizedFrameOutput:
        """
        Build a complete standardized frame output for one image.

        Args:
            hazard_result: A Phase 2B hazard-assessed perception result.

        Returns:
            A `StandardizedFrameOutput`.
        """
        perception_result = hazard_result.perception_result

        object_records = [
            StandardizedOutputBuilder.build_object_record(
                annotated_detection,
                perception_result.image_width,
                perception_result.image_height,
            )
            for annotated_detection in hazard_result.hazard_annotated_detections
        ]

        return StandardizedFrameOutput(
            image_path=perception_result.image_path,
            image_width=perception_result.image_width,
            image_height=perception_result.image_height,
            object_count=len(object_records),
            objects=object_records,
            knowledge_base_version=hazard_result.knowledge_base_version,
            inference_time_seconds=perception_result.inference_time_seconds,
            model_variant=perception_result.model_variant,
            frame_index=perception_result.frame_index,
            timestamp_seconds=perception_result.timestamp_seconds,
        )


# ======================================================================
# 8. TRAINING FUNCTIONS
# ======================================================================
# Not applicable. Phase 2C is a deterministic data transformation and
# export layer with no trainable component.
# ======================================================================


# ======================================================================
# 9. VALIDATION FUNCTIONS
# ======================================================================
# Not applicable for the same reason as Section 8.
# ======================================================================


# ======================================================================
# 10. TESTING FUNCTIONS
# ======================================================================

def verify_standardization_consistency(
    hazard_result: HazardAssessedPerceptionResult,
    frame_output: StandardizedFrameOutput,
) -> bool:
    """
    Confirm a `StandardizedFrameOutput` faithfully represents its source
    `HazardAssessedPerceptionResult` (same object count, same order,
    matching class IDs). This is a pipeline correctness check, not a
    statistical accuracy metric.

    Args:
        hazard_result: The Phase 2B source result.
        frame_output: The Phase 2C standardized result built from it.

    Returns:
        True if consistent; False otherwise (details are logged).
    """
    source_detections = hazard_result.hazard_annotated_detections

    if len(source_detections) != len(frame_output.objects):
        LOGGER.error(
            "Standardization mismatch: %d source detection(s) but %d "
            "standardized object record(s).",
            len(source_detections),
            len(frame_output.objects),
        )
        return False

    for source_detection, object_record in zip(source_detections, frame_output.objects):
        if source_detection.class_id != object_record.class_id:
            LOGGER.error(
                "Standardization mismatch: class ID %d became %d.",
                source_detection.class_id,
                object_record.class_id,
            )
            return False

    return True


# ======================================================================
# 11. INFERENCE FUNCTIONS
# ======================================================================

class RunAggregator:
    """Computes run/batch-level statistics across multiple standardized
    frame outputs."""

    @staticmethod
    def aggregate(frame_outputs: List[StandardizedFrameOutput]) -> AggregatedRunSummary:
        """
        Aggregate statistics across every frame output in a run.

        Args:
            frame_outputs: Standardized outputs for every processed image.

        Returns:
            An `AggregatedRunSummary`.
        """
        total_images = len(frame_outputs)
        total_objects = sum(frame.object_count for frame in frame_outputs)
        total_inference_time = sum(
            frame.inference_time_seconds for frame in frame_outputs
        )

        category_distribution: Counter = Counter()
        severity_distribution: Counter = Counter()
        highest_severity_weight = 0
        highest_severity_name: Optional[str] = None

        for frame_output in frame_outputs:
            for object_record in frame_output.objects:
                category_distribution[object_record.who_hazard_category] += 1
                severity_distribution[object_record.hazard_severity] += 1

                if object_record.hazard_severity_weight > highest_severity_weight:
                    highest_severity_weight = object_record.hazard_severity_weight
                    highest_severity_name = object_record.hazard_severity

        average_objects_per_image = (
            total_objects / total_images if total_images > 0 else 0.0
        )

        return AggregatedRunSummary(
            total_images=total_images,
            total_objects_detected=total_objects,
            average_objects_per_image=average_objects_per_image,
            hazard_category_distribution=dict(category_distribution),
            severity_distribution=dict(severity_distribution),
            highest_severity_observed=highest_severity_name,
            total_inference_time_seconds=total_inference_time,
        )


# ======================================================================
# 12. VISUALIZATION FUNCTIONS
# ======================================================================

class CombinedVisualizer:
    """
    Draws combined detection + hazard annotations in a single pass over
    a `StandardizedFrameOutput`.

    Phase 2A's `PerceptionVisualizer` and Phase 2B's `HazardVisualizer`
    each independently draw a bounding box for the same object; calling
    both on one image would draw every box twice. This class produces one
    clean overlay showing class, detection confidence, hazard category,
    and severity together.
    """

    def draw(self, image: np.ndarray, frame_output: StandardizedFrameOutput) -> np.ndarray:
        """
        Render every object in a `StandardizedFrameOutput` onto a copy of
        the original image.

        Args:
            image: Original (H, W, 3) RGB image.
            frame_output: The standardized frame output to visualize.

        Returns:
            An annotated copy of the input image.
        """
        annotated_image = image.copy()

        for object_record in frame_output.objects:
            x_min, y_min, x_max, y_max = [
                int(round(value)) for value in object_record.bounding_box_xyxy
            ]
            color = SEVERITY_DISPLAY_COLORS.get(
                object_record.hazard_severity, (255, 255, 255)
            )

            cv2.rectangle(
                annotated_image, (x_min, y_min), (x_max, y_max), color, thickness=2
            )

            detection_label = (
                f"{object_record.class_name} {object_record.detection_confidence:.2f}"
            )
            hazard_label = (
                f"{object_record.who_hazard_category} [{object_record.hazard_severity}]"
            )

            cv2.putText(
                annotated_image, detection_label, (x_min, max(y_min - 22, 0)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, thickness=1,
            )
            cv2.putText(
                annotated_image, hazard_label, (x_min, max(y_min - 6, 0)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, thickness=1,
            )

            if object_record.segmentation_polygon:
                polygon_points = np.array(
                    object_record.segmentation_polygon, dtype=np.int32
                )
                cv2.polylines(
                    annotated_image, [polygon_points], isClosed=True,
                    color=color, thickness=2,
                )

        return annotated_image


class RunSummaryPrinter:
    """Renders an `AggregatedRunSummary` as readable console output."""

    def __init__(self, use_rich: bool = True) -> None:
        """
        Args:
            use_rich: Whether to use the `rich` library for formatted
                tables. Falls back to plain logging if unavailable.
        """
        self._use_rich = use_rich and RICH_AVAILABLE
        self._console = Console() if self._use_rich else None

    def print_summary(self, summary: AggregatedRunSummary) -> None:
        """
        Print a run-wide summary.

        Args:
            summary: The `AggregatedRunSummary` to display.
        """
        if not self._use_rich:
            LOGGER.info(
                "Run summary: images=%d objects=%d avg_objects_per_image=%.2f "
                "highest_severity=%s total_inference_time=%.4fs",
                summary.total_images,
                summary.total_objects_detected,
                summary.average_objects_per_image,
                summary.highest_severity_observed or "N/A",
                summary.total_inference_time_seconds,
            )
            return

        overview_table = Table(title="EcoHazNet Run Summary")
        overview_table.add_column("Metric")
        overview_table.add_column("Value", justify="right")
        overview_table.add_row("Total Images", str(summary.total_images))
        overview_table.add_row(
            "Total Objects Detected", str(summary.total_objects_detected)
        )
        overview_table.add_row(
            "Average Objects / Image", f"{summary.average_objects_per_image:.2f}"
        )
        overview_table.add_row(
            "Highest Severity Observed", summary.highest_severity_observed or "N/A"
        )
        overview_table.add_row(
            "Total Inference Time (s)",
            f"{summary.total_inference_time_seconds:.4f}",
        )
        self._console.print(overview_table)

        category_table = Table(title="Hazard Category Distribution (Run-Wide)")
        category_table.add_column("WHO Hazard Category")
        category_table.add_column("Count", justify="right")
        for category_name, count in sorted(
            summary.hazard_category_distribution.items(),
            key=lambda item: item[1],
            reverse=True,
        ):
            category_table.add_row(category_name, str(count))
        self._console.print(category_table)


# ======================================================================
# 13. CHECKPOINT FUNCTIONS
# ======================================================================
# For this phase, "checkpoint" is repurposed as durable export of
# standardized prediction data (JSON for structured consumption, CSV for
# tabular/statistical analysis), and formatted text for human review.
# ======================================================================

class PredictionExporter:
    """
    Exports `StandardizedFrameOutput` records to JSON and CSV, and formats
    them as human-readable text. Operates on Phase 2C's flat standardized
    records, not Phase 2A/2B's richer internal objects.
    """

    @staticmethod
    def frame_to_dict(frame_output: StandardizedFrameOutput) -> Dict[str, Any]:
        """
        Convert a `StandardizedFrameOutput` into a JSON-serializable dict.

        Args:
            frame_output: The standardized frame output to convert.

        Returns:
            A nested dictionary representation.
        """
        return {
            "image_path": (
                str(frame_output.image_path) if frame_output.image_path else None
            ),
            "image_width": frame_output.image_width,
            "image_height": frame_output.image_height,
            "object_count": frame_output.object_count,
            "knowledge_base_version": frame_output.knowledge_base_version,
            "inference_time_seconds": frame_output.inference_time_seconds,
            "model_variant": frame_output.model_variant,
            "frame_index": frame_output.frame_index,
            "timestamp_seconds": frame_output.timestamp_seconds,
            "objects": [
                {
                    "class_id": object_record.class_id,
                    "class_name": object_record.class_name,
                    "detection_confidence": object_record.detection_confidence,
                    "bounding_box_xyxy": list(object_record.bounding_box_xyxy),
                    "bounding_box_centroid_xy": list(
                        object_record.bounding_box_centroid_xy
                    ),
                    "bounding_box_normalized_center_xy": list(
                        object_record.bounding_box_normalized_center_xy
                    ),
                    "bounding_box_area": object_record.bounding_box_area,
                    "segmentation_polygon": (
                        [list(point) for point in object_record.segmentation_polygon]
                        if object_record.segmentation_polygon
                        else None
                    ),
                    "who_hazard_category": object_record.who_hazard_category,
                    "hazard_severity": object_record.hazard_severity,
                    "hazard_severity_weight": object_record.hazard_severity_weight,
                    "hazard_confidence": object_record.hazard_confidence,
                    "hazard_rationale": object_record.hazard_rationale,
                }
                for object_record in frame_output.objects
            ],
        }

    @staticmethod
    def export_frames_to_json(
        frame_outputs: List[StandardizedFrameOutput], output_path: Path
    ) -> None:
        """
        Export standardized frame outputs to a JSON file.

        Args:
            frame_outputs: Frame outputs to export.
            output_path: Destination file path.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        serializable_frames = [
            PredictionExporter.frame_to_dict(frame_output)
            for frame_output in frame_outputs
        ]

        with output_path.open("w", encoding="utf-8") as file_handle:
            json.dump(serializable_frames, file_handle, indent=2)

        LOGGER.info(
            "Exported %d standardized frame output(s) to '%s'.",
            len(frame_outputs),
            output_path,
        )

    @staticmethod
    def export_objects_to_csv(
        frame_outputs: List[StandardizedFrameOutput], output_path: Path
    ) -> None:
        """
        Export one row per detected object, across all frames, to a CSV
        file suited for spreadsheet or statistical analysis.

        Args:
            frame_outputs: Frame outputs to export.
            output_path: Destination file path.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open("w", newline="", encoding="utf-8") as file_handle:
            csv_writer = csv.DictWriter(file_handle, fieldnames=list(CSV_OBJECT_FIELD_NAMES))
            csv_writer.writeheader()

            for frame_output in frame_outputs:
                image_path_string = (
                    str(frame_output.image_path) if frame_output.image_path else ""
                )
                for object_record in frame_output.objects:
                    x_min, y_min, x_max, y_max = object_record.bounding_box_xyxy
                    centroid_x, centroid_y = object_record.bounding_box_centroid_xy
                    normalized_x, normalized_y = (
                        object_record.bounding_box_normalized_center_xy
                    )
                    csv_writer.writerow(
                        {
                            "image_path": image_path_string,
                            "class_id": object_record.class_id,
                            "class_name": object_record.class_name,
                            "detection_confidence": object_record.detection_confidence,
                            "bounding_box_x_min": x_min,
                            "bounding_box_y_min": y_min,
                            "bounding_box_x_max": x_max,
                            "bounding_box_y_max": y_max,
                            "centroid_x": centroid_x,
                            "centroid_y": centroid_y,
                            "normalized_center_x": normalized_x,
                            "normalized_center_y": normalized_y,
                            "bounding_box_area": object_record.bounding_box_area,
                            "who_hazard_category": object_record.who_hazard_category,
                            "hazard_severity": object_record.hazard_severity,
                            "hazard_severity_weight": object_record.hazard_severity_weight,
                            "hazard_confidence": object_record.hazard_confidence,
                            "hazard_rationale": object_record.hazard_rationale,
                        }
                    )

        LOGGER.info("Exported object-level CSV to '%s'.", output_path)

    @staticmethod
    def format_frame_as_text(frame_output: StandardizedFrameOutput) -> str:
        """
        Produce a human-readable, report-friendly summary of one frame.

        Args:
            frame_output: The standardized frame output to format.

        Returns:
            A multi-line formatted string.
        """
        summary_lines = [
            f"Image: {frame_output.image_path}",
            f"Objects detected: {frame_output.object_count}",
        ]

        for object_index, object_record in enumerate(frame_output.objects, start=1):
            summary_lines.append(
                f"  [{object_index}] {object_record.class_name} "
                f"(confidence={object_record.detection_confidence:.2f}) -> "
                f"{object_record.who_hazard_category} / {object_record.hazard_severity} "
                f"(hazard_confidence={object_record.hazard_confidence:.2f})"
            )

        return "\n".join(summary_lines)


# ======================================================================
# 14. PIPELINE CONTROLLER CLASS
# ======================================================================

class PredictionOutputPipeline:
    """
    Public entry point for Phase 2C. Phase 3 (Scene-Level Contamination
    Intelligence) should depend only on this class and the
    `StandardizedFrameOutput` / `StandardizedObjectRecord` /
    `AggregatedRunSummary` output contract.
    """

    def __init__(self, config: Optional[OutputPipelineConfig] = None) -> None:
        """
        Args:
            config: Output pipeline configuration. Defaults are used if
                omitted.
        """
        self._config = config or OutputPipelineConfig()
        self._visualizer = CombinedVisualizer()
        self._run_summary_printer = RunSummaryPrinter()

    def standardize(
        self, hazard_result: HazardAssessedPerceptionResult
    ) -> StandardizedFrameOutput:
        """
        Convert one Phase 2B hazard-assessed result into a standardized
        frame output.

        Args:
            hazard_result: A Phase 2B hazard-assessed perception result.

        Returns:
            A `StandardizedFrameOutput`.
        """
        return StandardizedOutputBuilder.build_frame_output(hazard_result)

    def standardize_batch(
        self, hazard_results: List[HazardAssessedPerceptionResult]
    ) -> List[StandardizedFrameOutput]:
        """
        Convert multiple Phase 2B hazard-assessed results into
        standardized frame outputs.

        Args:
            hazard_results: Phase 2B results, typically from
                `HazardPredictionBranch.assess_batch()`.

        Returns:
            A list of `StandardizedFrameOutput`, in the same order.
        """
        return [
            self.standardize(hazard_result)
            for hazard_result in tqdm(hazard_results, desc="Standardizing outputs")
        ]

    def aggregate(
        self, frame_outputs: List[StandardizedFrameOutput]
    ) -> AggregatedRunSummary:
        """
        Compute run-wide statistics across standardized frame outputs.

        Args:
            frame_outputs: Standardized outputs to aggregate.

        Returns:
            An `AggregatedRunSummary`.
        """
        return RunAggregator.aggregate(frame_outputs)

    def export(
        self,
        frame_outputs: List[StandardizedFrameOutput],
        run_summary: Optional[AggregatedRunSummary] = None,
    ) -> None:
        """
        Export standardized frame outputs according to this pipeline's
        configuration, and print a run summary if provided.

        Args:
            frame_outputs: Standardized outputs to export.
            run_summary: Optional run summary to print to the console.
        """
        self._config.output_directory.mkdir(parents=True, exist_ok=True)

        if self._config.export_json:
            PredictionExporter.export_frames_to_json(
                frame_outputs,
                self._config.output_directory / DEFAULT_PREDICTIONS_JSON_FILENAME,
            )

        if self._config.export_csv:
            PredictionExporter.export_objects_to_csv(
                frame_outputs,
                self._config.output_directory / DEFAULT_PREDICTIONS_CSV_FILENAME,
            )

        if run_summary is not None:
            self._run_summary_printer.print_summary(run_summary)

    def visualize(
        self, image: np.ndarray, frame_output: StandardizedFrameOutput
    ) -> np.ndarray:
        """
        Produce a combined detection+hazard annotated copy of an image.

        Args:
            image: Original (H, W, 3) RGB image.
            frame_output: The standardized frame output to visualize.

        Returns:
            An annotated (H, W, 3) RGB image.
        """
        return self._visualizer.draw(image, frame_output)


# ======================================================================
# 15. MAIN FUNCTION
# ======================================================================

def parse_command_line_arguments() -> argparse.Namespace:
    """Parse and return command-line arguments for standalone execution."""
    parser = argparse.ArgumentParser(
        description=(
            "Phase 2C - Prediction Export and Standardized Output Pipeline "
            "for EcoHazNet."
        )
    )
    parser.add_argument("--image", type=Path, default=None, help="Path to a single image.")
    parser.add_argument("--folder", type=Path, default=None, help="Path to a folder of images.")
    parser.add_argument(
        "--weights", type=Path, default=None,
        help="Path to a fine-tuned Phase 2A checkpoint.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path(DEFAULT_OUTPUT_DIRECTORY_NAME),
        help="Directory that JSON/CSV exports are written to.",
    )
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


def main() -> None:
    """
    Standalone entry point: run Phase 2A + 2B on a single image or a
    folder of images, standardize and aggregate the results, print a run
    summary, and export JSON/CSV.
    """
    arguments = parse_command_line_arguments()
    configure_logging(arguments.log_level)

    LOGGER.info("Starting Phase 2C prediction output pipeline.")

    if arguments.image is None and arguments.folder is None:
        LOGGER.error("Provide either --image or --folder to run the pipeline.")
        sys.exit(1)

    try:
        class_names_override = resolve_class_names_from_phase_one()

        perception_config = PerceptionConfig(
            model=ModelConfig(custom_weights_path=arguments.weights)
        )
        perception_engine = PerceptionEngine(
            perception_config, class_names_override=class_names_override
        )
        hazard_branch = HazardPredictionBranch()
        output_pipeline = PredictionOutputPipeline(
            OutputPipelineConfig(output_directory=arguments.output_dir)
        )

        if arguments.image is not None:
            perception_results = [perception_engine.run_on_image(arguments.image)]
        else:
            perception_results = perception_engine.run_on_folder(arguments.folder)

        hazard_results = hazard_branch.assess_batch(perception_results)
        frame_outputs = output_pipeline.standardize_batch(hazard_results)

        for hazard_result, frame_output in zip(hazard_results, frame_outputs):
            if not verify_standardization_consistency(hazard_result, frame_output):
                LOGGER.warning(
                    "Standardization consistency check failed for '%s'.",
                    frame_output.image_path,
                )
            LOGGER.info(PredictionExporter.format_frame_as_text(frame_output))

        run_summary = output_pipeline.aggregate(frame_outputs)
        output_pipeline.export(frame_outputs, run_summary=run_summary)

        LOGGER.info("Phase 2C prediction output pipeline completed successfully.")

    except FileNotFoundError as error:
        LOGGER.error("File location error: %s", error)
        sys.exit(1)
    except ImportError as error:
        LOGGER.error("Missing dependency: %s", error)
        sys.exit(1)
    except ValueError as error:
        LOGGER.error("Configuration error: %s", error)
        sys.exit(1)
    except Exception as error:  # noqa: BLE001 - top-level safety net
        LOGGER.error(
            "Unexpected error during prediction output pipeline execution: %s",
            error,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
