"""
uncertainty_analysis.py

Phase 4 — Trustworthy AI and Uncertainty Analysis
EcoHazNet: A YOLO-Based Intelligent Framework for Medical Waste Segmentation,
Hazard Assessment, Carbon Credit Estimation, and Sustainable Recycling
Decision Support.

Purpose
-------
This module estimates how much to trust Phase 2A's detections by running
repeated stochastic inference and measuring how stable each detection is:

    1. Repeated stochastic inference via Monte Carlo Dropout or
       Test-Time Augmentation (pluggable, both fully implemented).
    2. Per-object uncertainty: detection stability, confidence variance,
       and spatial (bounding box) variance across passes.
    3. An uncertainty map: a per-pixel heatmap of prediction instability.
    4. Trust indicators: Trusted / Review Recommended / Unreliable, per
       object, derived from the uncertainty score.
    5. Confidence calibration metrics (ECE, Brier Score, NLL) -- fully
       and correctly implemented, but only computed when ground-truth
       correctness labels are supplied (see "Honesty Note" below).
    6. A reliability report combining all of the above, standardized for
       Phase 5.

A Real Architecture Limitation, Handled Honestly
----------------------------------------------------
Monte Carlo Dropout requires the underlying network to contain `Dropout`
layers that remain stochastic at inference time. Standard YOLOv8-seg
architectures (wrapped by Phase 2A) typically contain zero Dropout layers
in their backbone/neck/head. `MonteCarloDropoutEstimator` correctly
implements the technique (toggling only `nn.Dropout` submodules to train
mode) but explicitly detects and logs when no such layers exist, rather
than silently reporting fabricated variance. `TestTimeAugmentationEstimator`
is a second, always-functional technique (flip + brightness jitter across
repeated passes) and is this module's default.

Honesty Note on Confidence Calibration
------------------------------------------
Expected Calibration Error, Brier Score, and Negative Log-Likelihood all
require ground-truth correctness labels (was each detection actually a
true positive?). No such labels exist yet -- Phase 2's held-out test-set
evaluation remains deferred (see `perception_engine.py`, Sections 8-10).
`CalibrationMetricsCalculator` is fully and correctly implemented, ready
for use the instant such labels exist, but `ReliabilityReport.calibration_
metrics` is `None` unless a caller explicitly supplies correctness labels,
and the generated verdict states this plainly rather than fabricating
numbers.

One Additive Change to Phase 2A
-----------------------------------
Monte Carlo Dropout needs direct access to the underlying PyTorch model to
toggle Dropout layers. Rather than reach into `PerceptionEngine`'s private
`_model` attribute from this file, one new read-only public property,
`PerceptionEngine.model`, was added to `perception_engine.py`. No existing
method, signature, or behavior in that file was changed.

No Other Modifications to Prior Phases
------------------------------------------
`dataset_verification.py`, `hazard_prediction.py`,
`prediction_output_pipeline.py`, `spatial_relationship_analysis.py`, and
`contamination_modeling.py` are unchanged.

Usage
-----
Standalone (single image; repeated inference makes batch folders expensive):
    python uncertainty_analysis.py --image path/to/image.jpg --technique tta

As a library (used by Phase 5):
    from uncertainty_analysis import UncertaintyEstimationEngine

    engine = UncertaintyEstimationEngine(perception_engine)
    report = engine.analyze(image_path)
"""

# ======================================================================
# 1. IMPORTS
# ======================================================================

from __future__ import annotations

# --- Python Standard Library ---
import argparse
import json
import logging
import math
import statistics
import sys
import tempfile
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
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

# --- Project Imports (Phase 1 through Phase 3C) ---
from dataset_verification import configure_logging
from perception_engine import (
    DEFAULT_RANDOM_SEED,
    DetectedObject,
    ModelConfig,
    PerceptionConfig,
    PerceptionEngine,
    PerceptionResult,
    resolve_class_names_from_phase_one,
    set_random_seed,
)
from hazard_prediction import HazardPredictionBranch
from prediction_output_pipeline import (
    OutputPipelineConfig,
    PredictionOutputPipeline,
    compute_bounding_box_centroid,
)
from spatial_relationship_analysis import (
    SpatialRelationshipAnalysisEngine,
    compute_bounding_box_iou,
)
from contamination_modeling import ContaminationModelingEngine
from scene_risk_assessment import SceneRiskAssessmentEngine


# ======================================================================
# 2. GLOBAL CONSTANTS
# ======================================================================

# Module-level logger.
LOGGER: logging.Logger = logging.getLogger("uncertainty_analysis")

# Default filename for reliability report JSON export.
DEFAULT_RELIABILITY_JSON_FILENAME: str = "reliability_reports.json"


class UncertaintyEstimationTechnique(str, Enum):
    """Pluggable repeated-stochastic-inference technique."""

    MONTE_CARLO_DROPOUT = "Monte Carlo Dropout"
    TEST_TIME_AUGMENTATION = "Test-Time Augmentation"


class TrustIndicator(str, Enum):
    """Per-object trust classification derived from its uncertainty score."""

    TRUSTED = "Trusted"
    REVIEW_RECOMMENDED = "Review Recommended"
    UNRELIABLE = "Unreliable"


# Default weight of each uncertainty component in the combined per-object
# uncertainty score. Must sum to roughly 1.0. Documented engineering
# defaults, not empirically calibrated.
DEFAULT_UNCERTAINTY_SCORE_WEIGHTS: Dict[str, float] = {
    "instability": 0.50,
    "confidence_variability": 0.25,
    "spatial_variability": 0.25,
}

# Default ascending thresholds mapping an uncertainty score to a trust
# indicator. Documented engineering defaults.
DEFAULT_TRUST_THRESHOLDS: Tuple[Tuple[float, TrustIndicator], ...] = (
    (0.0, TrustIndicator.TRUSTED),
    (0.35, TrustIndicator.REVIEW_RECOMMENDED),
    (0.65, TrustIndicator.UNRELIABLE),
)

# Display colors for trust indicators, mirroring the palette pattern used
# elsewhere in the project.
TRUST_INDICATOR_DISPLAY_COLORS: Dict[str, Tuple[int, int, int]] = {
    TrustIndicator.TRUSTED.value: (0, 200, 0),
    TrustIndicator.REVIEW_RECOMMENDED.value: (0, 165, 255),
    TrustIndicator.UNRELIABLE.value: (0, 0, 255),
}


# ======================================================================
# 3. CONFIGURATION
# ======================================================================

@dataclass(frozen=True)
class UncertaintyEstimationConfig:
    """
    Configuration for Phase 4 uncertainty estimation.

    Attributes:
        estimation_technique: Which repeated-stochastic-inference
            technique to use. Defaults to Test-Time Augmentation, since
            it works regardless of whether the loaded model architecture
            contains Dropout layers (see this module's docstring).
        num_stochastic_passes: Number of repeated inference passes to run.
        iou_match_threshold: Minimum IoU for a detection in a later pass
            to be considered a match for a reference-pass detection.
        random_seed: Seed applied before each `analyze()` call for
            reproducibility of the stochastic pass sequence.
        brightness_jitter_range: (min, max) fractional brightness jitter
            applied per Test-Time Augmentation pass.
        uncertainty_score_weights: Weight of each of the three
            uncertainty components ("instability", "confidence_
            variability", "spatial_variability") in the combined score.
        trust_thresholds: Ascending (score, TrustIndicator) breakpoints.
    """

    estimation_technique: UncertaintyEstimationTechnique = (
        UncertaintyEstimationTechnique.TEST_TIME_AUGMENTATION
    )
    num_stochastic_passes: int = 8
    iou_match_threshold: float = 0.5
    random_seed: int = DEFAULT_RANDOM_SEED
    brightness_jitter_range: Tuple[float, float] = (-0.15, 0.15)
    uncertainty_score_weights: Dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_UNCERTAINTY_SCORE_WEIGHTS)
    )
    trust_thresholds: Tuple[Tuple[float, TrustIndicator], ...] = DEFAULT_TRUST_THRESHOLDS


# ----------------------------------------------------------------------
# Output Contract Dataclasses
# ----------------------------------------------------------------------
# These are the objects Phase 5 must depend on.
# ----------------------------------------------------------------------

@dataclass
class PerObjectUncertainty:
    """
    Uncertainty assessment for a single detected object, aggregated
    across every stochastic inference pass.

    Attributes:
        reference_object: The canonical (first-pass) detection this
            uncertainty assessment describes.
        detection_stability: Fraction of stochastic passes in which a
            matching detection was found (1.0 = detected in every pass).
        confidence_mean: Mean confidence across matched passes.
        confidence_std_deviation: Standard deviation of confidence across
            matched passes.
        centroid_std_deviation_pixels: Combined (x, y) standard deviation
            of the bounding box centroid across matched passes, in pixels.
        uncertainty_score: Combined uncertainty in [0, 1], higher = less
            reliable.
        trust_indicator: Categorical trust classification derived from
            `uncertainty_score`.
    """

    reference_object: DetectedObject
    detection_stability: float
    confidence_mean: float
    confidence_std_deviation: float
    centroid_std_deviation_pixels: float
    uncertainty_score: float
    trust_indicator: TrustIndicator

    @property
    def class_id(self) -> int:
        """Pass-through to the reference object's class ID."""
        return self.reference_object.class_id

    @property
    def class_name(self) -> str:
        """Pass-through to the reference object's class name."""
        return self.reference_object.class_name


@dataclass
class CalibrationMetrics:
    """
    Standard confidence calibration metrics, computed only when
    ground-truth correctness labels are available.

    Attributes:
        expected_calibration_error: Weighted average gap between
            confidence and empirical accuracy across confidence bins.
        brier_score: Mean squared error between confidence and
            correctness (0 = perfect, 1 = worst).
        negative_log_likelihood: Mean negative log-likelihood of the
            true outcome under the predicted confidence.
        num_samples: Number of (confidence, correctness) pairs used.
    """

    expected_calibration_error: float
    brier_score: float
    negative_log_likelihood: float
    num_samples: int


@dataclass
class ReliabilityReport:
    """
    Phase 4's standardized output for a single image. Phase 5 (Carbon
    Intelligence) should consume this alongside Phase 3C's
    `SceneRiskAssessment`.

    Attributes:
        image_path: Source image path, if any.
        image_width: Original image width in pixels.
        image_height: Original image height in pixels.
        estimation_technique: Technique used to produce this report.
        num_stochastic_passes: Number of stochastic passes performed.
        dropout_layers_detected: Number of `nn.Dropout` submodules found
            in the model (only meaningful for Monte Carlo Dropout; 0 for
            Test-Time Augmentation or when no Dropout layers exist).
        per_object_uncertainty: Uncertainty assessment for every detected
            object.
        average_uncertainty_score: Mean uncertainty score across objects.
        trust_indicator_distribution: Trust indicator name -> object count.
        calibration_metrics: Calibration metrics, or None if no
            ground-truth correctness labels were supplied.
        overall_reliability_verdict: Human-readable summary.
        associated_scene_risk_level: Optional pass-through of Phase 3C's
            scene risk level, for traceability.
        knowledge_base_version: Optional pass-through for end-to-end
            traceability.
    """

    image_path: Optional[Path]
    image_width: int
    image_height: int
    estimation_technique: UncertaintyEstimationTechnique
    num_stochastic_passes: int
    dropout_layers_detected: int
    per_object_uncertainty: List[PerObjectUncertainty]
    average_uncertainty_score: float
    trust_indicator_distribution: Dict[str, int]
    calibration_metrics: Optional[CalibrationMetrics]
    overall_reliability_verdict: str
    associated_scene_risk_level: Optional[str]
    knowledge_base_version: Optional[str]


@dataclass(frozen=True)
class RealtimeUncertaintyObservation:
    """Compact, JSON-safe Phase 4 observation for session analytics.

    A record is created only when Phase 4 actually ran. Cached reports
    displayed between scheduled executions must not be added again.
    """

    frame_index: int
    timestamp_seconds: float
    average_uncertainty_score: float
    average_model_confidence: Optional[float]
    unreliable_object_count: int
    review_recommended_object_count: int
    estimation_technique: str


def build_realtime_uncertainty_observation(
    report: Optional[ReliabilityReport],
    frame_index: int,
    timestamp_seconds: float,
    newly_calculated: bool,
) -> Optional[RealtimeUncertaintyObservation]:
    """Extract one fresh Phase 4 observation for cross-frame analytics.

    Args:
        report: Latest reliability report, if available.
        frame_index: Stream frame index associated with the report.
        timestamp_seconds: Stream timestamp associated with the report.
        newly_calculated: Whether the report was computed for this frame.

    Returns:
        A compact observation, or ``None`` for cached/missing reports.
    """
    if report is None or not newly_calculated:
        return None
    confidences = [
        item.confidence_mean for item in report.per_object_uncertainty
    ]
    average_confidence = (
        statistics.mean(confidences) if confidences else None
    )
    return RealtimeUncertaintyObservation(
        frame_index=int(frame_index),
        timestamp_seconds=float(timestamp_seconds),
        average_uncertainty_score=float(report.average_uncertainty_score),
        average_model_confidence=(
            float(average_confidence) if average_confidence is not None else None
        ),
        unreliable_object_count=int(
            report.trust_indicator_distribution.get(
                TrustIndicator.UNRELIABLE.value, 0
            )
        ),
        review_recommended_object_count=int(
            report.trust_indicator_distribution.get(
                TrustIndicator.REVIEW_RECOMMENDED.value, 0
            )
        ),
        estimation_technique=report.estimation_technique.value,
    )


# ======================================================================
# 4. LOGGER INITIALIZATION
# ======================================================================
# Logging configuration is reused from Phase 1 (`configure_logging`) via
# the existing import chain, not duplicated here. See `main()`.
# ======================================================================


# ======================================================================
# 5. UTILITY FUNCTIONS
# ======================================================================

def enable_mc_dropout(torch_module: Any) -> int:
    """
    Set every Dropout submodule within a PyTorch model to training mode
    while leaving all other layers (BatchNorm, etc.) in evaluation mode --
    the standard Monte Carlo Dropout technique.

    Args:
        torch_module: The PyTorch `nn.Module` to modify in place.

    Returns:
        The number of Dropout submodules found and enabled. A value of 0
        means this model architecture has no Dropout layers, so Monte
        Carlo Dropout cannot introduce any stochasticity.
    """
    import torch.nn as nn

    torch_module.eval()
    dropout_layer_count = 0

    for submodule in torch_module.modules():
        if isinstance(submodule, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            submodule.train()
            dropout_layer_count += 1

    return dropout_layer_count


def match_detections_to_reference(
    reference_objects: List[DetectedObject],
    candidate_objects: List[DetectedObject],
    iou_match_threshold: float,
) -> Dict[int, DetectedObject]:
    """
    Greedily match candidate detections to reference detections by class
    and bounding box IoU.

    Args:
        reference_objects: The canonical detections to match against.
        candidate_objects: Detections from another stochastic pass.
        iou_match_threshold: Minimum IoU required for a match.

    Returns:
        A mapping from reference object index to its best-matching
        candidate `DetectedObject`. Reference objects with no adequate
        match are omitted.
    """
    matches: Dict[int, DetectedObject] = {}
    used_candidate_indices: set = set()

    for reference_index, reference_object in enumerate(reference_objects):
        best_iou = 0.0
        best_candidate_index: Optional[int] = None

        for candidate_index, candidate_object in enumerate(candidate_objects):
            if candidate_index in used_candidate_indices:
                continue
            if candidate_object.class_id != reference_object.class_id:
                continue

            iou = compute_bounding_box_iou(
                reference_object.bounding_box_xyxy, candidate_object.bounding_box_xyxy
            )
            if iou > best_iou:
                best_iou = iou
                best_candidate_index = candidate_index

        if best_candidate_index is not None and best_iou >= iou_match_threshold:
            matches[reference_index] = candidate_objects[best_candidate_index]
            used_candidate_indices.add(best_candidate_index)

    return matches


def classify_trust_indicator(
    uncertainty_score: float,
    trust_thresholds: Tuple[Tuple[float, TrustIndicator], ...],
) -> TrustIndicator:
    """
    Map an uncertainty score to a categorical `TrustIndicator` using
    ascending thresholds.

    Args:
        uncertainty_score: The numeric uncertainty score to classify.
        trust_thresholds: Ascending (score, TrustIndicator) breakpoints,
            with the first entry's score expected to be 0.0.

    Returns:
        The highest `TrustIndicator` whose threshold does not exceed
        `uncertainty_score`.
    """
    selected_indicator = trust_thresholds[0][1]
    for threshold_value, indicator in trust_thresholds:
        if uncertainty_score >= threshold_value:
            selected_indicator = indicator
        else:
            break
    return selected_indicator


# ======================================================================
# 6. DATASET PROCESSING
# ======================================================================
# Not applicable. This phase re-runs Phase 2A's perception engine on
# already-verified Phase 1 images; it does not process the dataset itself.
# ======================================================================


# ======================================================================
# 7. CORE CLASSES
# ======================================================================

class UncertaintyEstimatorBase(ABC):
    """
    Abstract interface for repeated-stochastic-inference techniques, so
    Monte Carlo Dropout and Test-Time Augmentation (or a future technique)
    can be swapped without changing any caller code.
    """

    @abstractmethod
    def run_stochastic_passes(
        self,
        perception_engine: PerceptionEngine,
        image_path: Path,
        num_passes: int,
    ) -> Tuple[List[PerceptionResult], Dict[str, Any]]:
        """
        Run repeated stochastic inference over one image.

        Args:
            perception_engine: The Phase 2A perception engine to reuse.
            image_path: Path to the image to run inference on.
            num_passes: Number of stochastic passes to perform.

        Returns:
            A tuple of (list of `PerceptionResult`, technique-specific
            metadata dict).
        """
        raise NotImplementedError

    @abstractmethod
    def run_stochastic_frame_passes(
        self,
        perception_engine: PerceptionEngine,
        frame_bgr: np.ndarray,
        num_passes: int,
        frame_index: Optional[int] = None,
        timestamp_seconds: Optional[float] = None,
    ) -> Tuple[List[PerceptionResult], Dict[str, Any]]:
        """Run repeated stochastic inference on an in-memory BGR frame.

        Args:
            perception_engine: The Phase 2A perception engine to reuse.
            frame_bgr: OpenCV-compatible BGR uint8 frame.
            num_passes: Number of stochastic passes to perform.
            frame_index: Optional stream frame index for traceability.
            timestamp_seconds: Optional stream timestamp for traceability.

        Returns:
            A tuple containing perception results and technique metadata.
        """
        raise NotImplementedError


class MonteCarloDropoutEstimator(UncertaintyEstimatorBase):
    """
    Monte Carlo Dropout: repeatedly runs inference with the model's
    Dropout layers active, so multiple passes over the same image yield
    different stochastic predictions.

    See this module's docstring: this technique is a no-op (produces
    numerically identical passes) for architectures with zero Dropout
    layers, which is common for standard YOLOv8-seg checkpoints. This
    class detects and logs that condition rather than fabricating variance.
    """

    def run_stochastic_passes(
        self,
        perception_engine: PerceptionEngine,
        image_path: Path,
        num_passes: int,
    ) -> Tuple[List[PerceptionResult], Dict[str, Any]]:
        """
        Run `num_passes` inference passes with Dropout layers active.

        Args:
            perception_engine: The Phase 2A perception engine to reuse.
            image_path: Path to the image to run inference on.
            num_passes: Number of stochastic passes to perform.

        Returns:
            A tuple of (list of `PerceptionResult`, metadata dict with key
            `"dropout_layers_detected"`).
        """
        underlying_model = perception_engine.model
        torch_module = underlying_model.engine.model
        dropout_layer_count = enable_mc_dropout(torch_module)

        if dropout_layer_count == 0:
            LOGGER.warning(
                "No Dropout layers found in model '%s'. Monte Carlo "
                "Dropout cannot introduce stochasticity for this "
                "architecture; all %d passes will be numerically "
                "identical. Consider using TEST_TIME_AUGMENTATION instead.",
                underlying_model.model_variant,
                num_passes,
            )

        results = [
            perception_engine.run_on_image(image_path)
            for _ in tqdm(range(num_passes), desc="Monte Carlo Dropout passes")
        ]

        torch_module.eval()  # restore full evaluation mode afterward

        return results, {"dropout_layers_detected": dropout_layer_count}

    def run_stochastic_frame_passes(
        self,
        perception_engine: PerceptionEngine,
        frame_bgr: np.ndarray,
        num_passes: int,
        frame_index: Optional[int] = None,
        timestamp_seconds: Optional[float] = None,
    ) -> Tuple[List[PerceptionResult], Dict[str, Any]]:
        """Run Monte Carlo Dropout passes directly on one memory frame."""
        underlying_model = perception_engine.model
        torch_module = underlying_model.engine.model
        dropout_layer_count = enable_mc_dropout(torch_module)

        if dropout_layer_count == 0:
            LOGGER.warning(
                "No Dropout layers found in model '%s'; in-memory Monte "
                "Carlo passes may be identical.",
                underlying_model.model_variant,
            )

        try:
            results = [
                perception_engine.run_on_frame(
                    frame_bgr,
                    frame_index=frame_index,
                    timestamp_seconds=timestamp_seconds,
                )
                for _ in tqdm(
                    range(num_passes),
                    desc="Monte Carlo Dropout frame passes",
                    leave=False,
                )
            ]
        finally:
            torch_module.eval()

        return results, {"dropout_layers_detected": dropout_layer_count}


class TestTimeAugmentationEstimator(UncertaintyEstimatorBase):
    """
    Test-Time Augmentation: repeatedly runs inference on lightly perturbed
    copies of the same image (brightness jitter, alternating horizontal
    flip), measuring how much detections shift under perturbation. Works
    regardless of model architecture.
    """

    def __init__(self, config: UncertaintyEstimationConfig) -> None:
        """
        Args:
            config: Uncertainty estimation configuration, used for the
                brightness jitter range and random seed.
        """
        self._config = config
        self._random_generator = np.random.default_rng(config.random_seed)

    def run_stochastic_passes(
        self,
        perception_engine: PerceptionEngine,
        image_path: Path,
        num_passes: int,
    ) -> Tuple[List[PerceptionResult], Dict[str, Any]]:
        """
        Run `num_passes` inference passes on perturbed image variants.

        Args:
            perception_engine: The Phase 2A perception engine to reuse.
            image_path: Path to the image to run inference on.
            num_passes: Number of stochastic passes to perform.

        Returns:
            A tuple of (list of `PerceptionResult`, metadata dict with key
            `"dropout_layers_detected"` fixed at 0).

        Raises:
            ValueError: If the image cannot be read for augmentation.
        """
        original_image_bgr = cv2.imread(str(image_path))
        if original_image_bgr is None:
            raise ValueError(
                f"Failed to read image at '{image_path}' for test-time "
                "augmentation."
            )

        results: List[PerceptionResult] = []

        with tempfile.TemporaryDirectory() as temp_directory_name:
            temp_directory = Path(temp_directory_name)

            for pass_index in tqdm(
                range(num_passes), desc="Test-Time Augmentation passes"
            ):
                apply_horizontal_flip = pass_index % 2 == 1
                perturbed_image = self._apply_brightness_jitter(original_image_bgr)
                if apply_horizontal_flip:
                    perturbed_image = cv2.flip(perturbed_image, 1)

                temp_image_path = temp_directory / f"tta_pass_{pass_index:03d}.jpg"
                cv2.imwrite(str(temp_image_path), perturbed_image)

                perception_result = perception_engine.run_on_image(temp_image_path)

                if apply_horizontal_flip:
                    perception_result = self._unflip_perception_result(
                        perception_result, perturbed_image.shape[1]
                    )

                results.append(perception_result)

        return results, {"dropout_layers_detected": 0}

    def run_stochastic_frame_passes(
        self,
        perception_engine: PerceptionEngine,
        frame_bgr: np.ndarray,
        num_passes: int,
        frame_index: Optional[int] = None,
        timestamp_seconds: Optional[float] = None,
    ) -> Tuple[List[PerceptionResult], Dict[str, Any]]:
        """Run test-time augmentation directly on an in-memory BGR frame.

        No temporary image is created. Each perturbed NumPy array is sent
        through Phase 2A's existing ``run_on_frame`` interface.
        """
        if not isinstance(frame_bgr, np.ndarray):
            raise TypeError("frame_bgr must be a NumPy array.")
        if frame_bgr.dtype != np.uint8:
            raise TypeError("frame_bgr must use uint8 pixel values.")
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("frame_bgr must have shape (height, width, 3).")

        results: List[PerceptionResult] = []
        for pass_index in tqdm(
            range(num_passes),
            desc="Test-Time Augmentation frame passes",
            leave=False,
        ):
            apply_horizontal_flip = pass_index % 2 == 1
            perturbed_frame = self._apply_brightness_jitter(frame_bgr)
            if apply_horizontal_flip:
                perturbed_frame = cv2.flip(perturbed_frame, 1)

            perception_result = perception_engine.run_on_frame(
                perturbed_frame,
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
            )
            if apply_horizontal_flip:
                perception_result = self._unflip_perception_result(
                    perception_result, perturbed_frame.shape[1]
                )
            results.append(perception_result)

        return results, {"dropout_layers_detected": 0}

    def _apply_brightness_jitter(self, image_bgr: np.ndarray) -> np.ndarray:
        """Apply a random brightness scaling within the configured range."""
        jitter_low, jitter_high = self._config.brightness_jitter_range
        brightness_factor = 1.0 + self._random_generator.uniform(jitter_low, jitter_high)
        jittered_image = np.clip(image_bgr.astype(np.float32) * brightness_factor, 0, 255)
        return jittered_image.astype(np.uint8)

    @staticmethod
    def _unflip_perception_result(
        perception_result: PerceptionResult, flipped_image_width: int
    ) -> PerceptionResult:
        """
        Build a new `PerceptionResult` with every bounding box and polygon
        mirrored back into the original (unflipped) coordinate space.
        """
        unflipped_objects: List[DetectedObject] = []

        for detected_object in perception_result.detected_objects:
            x_min, y_min, x_max, y_max = detected_object.bounding_box_xyxy
            unflipped_box = (
                flipped_image_width - x_max,
                y_min,
                flipped_image_width - x_min,
                y_max,
            )
            unflipped_polygon = (
                [
                    (flipped_image_width - x, y)
                    for x, y in detected_object.segmentation_polygon
                ]
                if detected_object.segmentation_polygon
                else None
            )

            unflipped_objects.append(
                DetectedObject(
                    class_id=detected_object.class_id,
                    class_name=detected_object.class_name,
                    confidence=detected_object.confidence,
                    bounding_box_xyxy=unflipped_box,
                    segmentation_polygon=unflipped_polygon,
                    hazard_level=detected_object.hazard_level,
                )
            )

        return PerceptionResult(
            image_path=perception_result.image_path,
            image_width=perception_result.image_width,
            image_height=perception_result.image_height,
            detected_objects=unflipped_objects,
            inference_time_seconds=perception_result.inference_time_seconds,
            model_variant=perception_result.model_variant,
            frame_index=perception_result.frame_index,
            timestamp_seconds=perception_result.timestamp_seconds,
        )


# ======================================================================
# 8. TRAINING FUNCTIONS
# ======================================================================
# Not applicable. Uncertainty estimation via repeated stochastic inference
# has no trainable component of its own; it re-runs the already-loaded
# Phase 2A model.
# ======================================================================


# ======================================================================
# 9. VALIDATION FUNCTIONS
# ======================================================================
# Confidence calibration is, conceptually, validation of predicted
# confidence against ground truth -- placed here rather than in
# "Inference Functions" for that reason.
# ======================================================================

class CalibrationMetricsCalculator:
    """
    Computes standard confidence calibration metrics. Requires ground
    truth correctness labels (was each detection actually a true
    positive?), which do not yet exist in this project -- see this
    module's docstring. Fully and correctly implemented, ready for use
    the moment such labels exist.
    """

    @staticmethod
    def compute_expected_calibration_error(
        confidences: List[float], correctness_labels: List[bool], num_bins: int = 10
    ) -> float:
        """
        Compute the Expected Calibration Error (ECE).

        Args:
            confidences: Predicted confidence for each sample, in [0, 1].
            correctness_labels: Whether each corresponding sample was
                actually correct.
            num_bins: Number of equal-width confidence bins.

        Returns:
            The ECE value (lower is better calibrated).

        Raises:
            ValueError: If `confidences` and `correctness_labels` differ
                in length.
        """
        if len(confidences) != len(correctness_labels):
            raise ValueError(
                "confidences and correctness_labels must be the same length."
            )
        if not confidences:
            return 0.0

        bin_edges = [bin_index / num_bins for bin_index in range(num_bins + 1)]
        total_sample_count = len(confidences)
        expected_calibration_error = 0.0

        for bin_index in range(num_bins):
            bin_lower_edge = bin_edges[bin_index]
            bin_upper_edge = bin_edges[bin_index + 1]

            bin_members = [
                (confidence, is_correct)
                for confidence, is_correct in zip(confidences, correctness_labels)
                if (bin_lower_edge < confidence <= bin_upper_edge)
                or (bin_index == 0 and confidence == 0.0)
            ]
            if not bin_members:
                continue

            bin_confidence_mean = statistics.mean(
                confidence for confidence, _ in bin_members
            )
            bin_accuracy = statistics.mean(
                float(is_correct) for _, is_correct in bin_members
            )
            bin_weight = len(bin_members) / total_sample_count
            expected_calibration_error += bin_weight * abs(bin_accuracy - bin_confidence_mean)

        return expected_calibration_error

    @staticmethod
    def compute_brier_score(
        confidences: List[float], correctness_labels: List[bool]
    ) -> float:
        """
        Compute the Brier Score (mean squared error between confidence
        and correctness).

        Args:
            confidences: Predicted confidence for each sample, in [0, 1].
            correctness_labels: Whether each corresponding sample was
                actually correct.

        Returns:
            The Brier Score (0.0 is perfect, 1.0 is worst).

        Raises:
            ValueError: If `confidences` and `correctness_labels` differ
                in length.
        """
        if len(confidences) != len(correctness_labels):
            raise ValueError(
                "confidences and correctness_labels must be the same length."
            )
        if not confidences:
            return 0.0

        return statistics.mean(
            (confidence - float(is_correct)) ** 2
            for confidence, is_correct in zip(confidences, correctness_labels)
        )

    @staticmethod
    def compute_negative_log_likelihood(
        confidences: List[float],
        correctness_labels: List[bool],
        numerical_stability_epsilon: float = 1e-7,
    ) -> float:
        """
        Compute the mean Negative Log-Likelihood of the true outcome
        under the predicted confidence.

        Args:
            confidences: Predicted confidence for each sample, in [0, 1].
            correctness_labels: Whether each corresponding sample was
                actually correct.
            numerical_stability_epsilon: Small value confidences are
                clamped by, to avoid taking log(0).

        Returns:
            The mean negative log-likelihood (lower is better calibrated).

        Raises:
            ValueError: If `confidences` and `correctness_labels` differ
                in length.
        """
        if len(confidences) != len(correctness_labels):
            raise ValueError(
                "confidences and correctness_labels must be the same length."
            )
        if not confidences:
            return 0.0

        total_negative_log_likelihood = 0.0
        for confidence, is_correct in zip(confidences, correctness_labels):
            clamped_confidence = min(
                max(confidence, numerical_stability_epsilon),
                1.0 - numerical_stability_epsilon,
            )
            probability_of_true_label = (
                clamped_confidence if is_correct else (1.0 - clamped_confidence)
            )
            total_negative_log_likelihood -= math.log(probability_of_true_label)

        return total_negative_log_likelihood / len(confidences)

    @staticmethod
    def compute_all_metrics(
        confidences: List[float], correctness_labels: List[bool], num_bins: int = 10
    ) -> CalibrationMetrics:
        """
        Compute every supported calibration metric at once.

        Args:
            confidences: Predicted confidence for each sample, in [0, 1].
            correctness_labels: Whether each corresponding sample was
                actually correct.
            num_bins: Number of bins used for the ECE computation.

        Returns:
            A `CalibrationMetrics` instance.
        """
        return CalibrationMetrics(
            expected_calibration_error=(
                CalibrationMetricsCalculator.compute_expected_calibration_error(
                    confidences, correctness_labels, num_bins
                )
            ),
            brier_score=CalibrationMetricsCalculator.compute_brier_score(
                confidences, correctness_labels
            ),
            negative_log_likelihood=(
                CalibrationMetricsCalculator.compute_negative_log_likelihood(
                    confidences, correctness_labels
                )
            ),
            num_samples=len(confidences),
        )


# ======================================================================
# 10. TESTING FUNCTIONS
# ======================================================================

def verify_reliability_report_integrity(report: ReliabilityReport) -> bool:
    """
    Run deterministic self-checks confirming a reliability report is
    internally consistent. This is a pipeline correctness check, not a
    statistical accuracy metric.

    Args:
        report: The reliability report to verify.

    Returns:
        True if every check passed; False otherwise (details are logged).
    """
    all_checks_passed = True

    if report.num_stochastic_passes <= 0:
        LOGGER.error("Reliability report has non-positive num_stochastic_passes.")
        all_checks_passed = False

    for object_uncertainty in report.per_object_uncertainty:
        if not (0.0 <= object_uncertainty.detection_stability <= 1.0 + 1e-9):
            LOGGER.error(
                "Detection stability out of range for class '%s'.",
                object_uncertainty.class_name,
            )
            all_checks_passed = False

        if not (0.0 <= object_uncertainty.uncertainty_score <= 1.0 + 1e-9):
            LOGGER.error(
                "Uncertainty score out of range for class '%s'.",
                object_uncertainty.class_name,
            )
            all_checks_passed = False

        if not isinstance(object_uncertainty.trust_indicator, TrustIndicator):
            LOGGER.error(
                "Invalid trust indicator type for class '%s'.",
                object_uncertainty.class_name,
            )
            all_checks_passed = False

    return all_checks_passed


# ======================================================================
# 11. INFERENCE FUNCTIONS
# ======================================================================

class PerObjectUncertaintyAnalyzer:
    """
    Aggregates a set of stochastic-pass `PerceptionResult` objects into
    per-object uncertainty assessments, using the first pass as the
    canonical reference for matching.
    """

    def __init__(self, config: UncertaintyEstimationConfig) -> None:
        """
        Args:
            config: Uncertainty estimation configuration.
        """
        self._config = config

    def analyze(
        self, stochastic_results: List[PerceptionResult]
    ) -> List[PerObjectUncertainty]:
        """
        Compute uncertainty for every object detected in the reference
        (first) pass.

        Args:
            stochastic_results: All stochastic-pass perception results,
                in the order they were generated.

        Returns:
            A list of `PerObjectUncertainty`, one per reference-pass
            detected object.
        """
        if not stochastic_results:
            return []

        reference_result = stochastic_results[0]
        subsequent_results = stochastic_results[1:]
        total_pass_count = len(stochastic_results)

        image_diagonal_pixels = math.hypot(
            reference_result.image_width, reference_result.image_height
        )

        per_object_uncertainty: List[PerObjectUncertainty] = []

        for reference_object in reference_result.detected_objects:
            matched_confidences = [reference_object.confidence]
            matched_centroids = [
                compute_bounding_box_centroid(reference_object.bounding_box_xyxy)
            ]
            matched_pass_count = 1  # the reference pass itself

            for candidate_result in subsequent_results:
                matches = match_detections_to_reference(
                    [reference_object],
                    candidate_result.detected_objects,
                    self._config.iou_match_threshold,
                )
                matched_object = matches.get(0)
                if matched_object is not None:
                    matched_confidences.append(matched_object.confidence)
                    matched_centroids.append(
                        compute_bounding_box_centroid(matched_object.bounding_box_xyxy)
                    )
                    matched_pass_count += 1

            detection_stability = matched_pass_count / total_pass_count

            confidence_mean = statistics.mean(matched_confidences)
            confidence_std_deviation = (
                statistics.pstdev(matched_confidences)
                if len(matched_confidences) > 1
                else 0.0
            )

            centroid_x_values = [centroid[0] for centroid in matched_centroids]
            centroid_y_values = [centroid[1] for centroid in matched_centroids]
            centroid_std_deviation_pixels = math.hypot(
                statistics.pstdev(centroid_x_values) if len(centroid_x_values) > 1 else 0.0,
                statistics.pstdev(centroid_y_values) if len(centroid_y_values) > 1 else 0.0,
            )

            normalized_spatial_variability = (
                min(1.0, centroid_std_deviation_pixels / (image_diagonal_pixels * 0.05))
                if image_diagonal_pixels > 0
                else 0.0
            )
            normalized_confidence_variability = min(1.0, confidence_std_deviation / 0.25)

            weights = self._config.uncertainty_score_weights
            uncertainty_score = (
                weights.get("instability", 0.0) * (1.0 - detection_stability)
                + weights.get("confidence_variability", 0.0) * normalized_confidence_variability
                + weights.get("spatial_variability", 0.0) * normalized_spatial_variability
            )
            uncertainty_score = min(1.0, max(0.0, uncertainty_score))

            trust_indicator = classify_trust_indicator(
                uncertainty_score, self._config.trust_thresholds
            )

            per_object_uncertainty.append(
                PerObjectUncertainty(
                    reference_object=reference_object,
                    detection_stability=detection_stability,
                    confidence_mean=confidence_mean,
                    confidence_std_deviation=confidence_std_deviation,
                    centroid_std_deviation_pixels=centroid_std_deviation_pixels,
                    uncertainty_score=uncertainty_score,
                    trust_indicator=trust_indicator,
                )
            )

        return per_object_uncertainty


class UncertaintyMapBuilder:
    """Builds a per-pixel uncertainty heatmap from per-object uncertainty."""

    @staticmethod
    def build(
        image_width: int,
        image_height: int,
        per_object_uncertainty: List[PerObjectUncertainty],
    ) -> np.ndarray:
        """
        Build a per-pixel uncertainty map by filling each object's
        bounding box region with its uncertainty score.

        Args:
            image_width: Width of the source image in pixels.
            image_height: Height of the source image in pixels.
            per_object_uncertainty: Per-object uncertainty assessments.

        Returns:
            A float32 array of shape (image_height, image_width) with
            values in [0, 1].
        """
        uncertainty_map = np.zeros((image_height, image_width), dtype=np.float32)

        for object_uncertainty in per_object_uncertainty:
            x_min, y_min, x_max, y_max = [
                int(round(value))
                for value in object_uncertainty.reference_object.bounding_box_xyxy
            ]
            x_min = max(0, min(x_min, image_width - 1))
            x_max = max(0, min(x_max, image_width))
            y_min = max(0, min(y_min, image_height - 1))
            y_max = max(0, min(y_max, image_height))

            if x_max <= x_min or y_max <= y_min:
                continue

            existing_region = uncertainty_map[y_min:y_max, x_min:x_max]
            uncertainty_map[y_min:y_max, x_min:x_max] = np.maximum(
                existing_region, object_uncertainty.uncertainty_score
            )

        return uncertainty_map


# ======================================================================
# 12. VISUALIZATION FUNCTIONS
# ======================================================================

class UncertaintyVisualizer:
    """Draws per-object trust indicators and the uncertainty heatmap."""

    def draw_trust_boxes(
        self, image: np.ndarray, per_object_uncertainty: List[PerObjectUncertainty]
    ) -> np.ndarray:
        """
        Render every object's trust indicator and uncertainty score onto
        a copy of the original image.

        Args:
            image: Original (H, W, 3) RGB image.
            per_object_uncertainty: Per-object uncertainty assessments.

        Returns:
            An annotated copy of the input image.
        """
        annotated_image = image.copy()

        for object_uncertainty in per_object_uncertainty:
            x_min, y_min, x_max, y_max = [
                int(round(value))
                for value in object_uncertainty.reference_object.bounding_box_xyxy
            ]
            color = TRUST_INDICATOR_DISPLAY_COLORS.get(
                object_uncertainty.trust_indicator.value, (255, 255, 255)
            )

            cv2.rectangle(
                annotated_image, (x_min, y_min), (x_max, y_max), color, thickness=2
            )

            label_text = (
                f"{object_uncertainty.class_name} "
                f"unc={object_uncertainty.uncertainty_score:.2f} "
                f"[{object_uncertainty.trust_indicator.value}]"
            )
            cv2.putText(
                annotated_image, label_text, (x_min, max(y_min - 8, 0)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, thickness=1,
            )

        return annotated_image

    def draw_uncertainty_heatmap(
        self, image: np.ndarray, uncertainty_map: np.ndarray, blend_alpha: float = 0.45
    ) -> np.ndarray:
        """
        Overlay a colorized uncertainty heatmap onto a copy of the
        original image.

        Args:
            image: Original (H, W, 3) RGB image.
            uncertainty_map: A float32 array in [0, 1], same width/height
                as `image`.
            blend_alpha: Blend weight of the heatmap over the original
                image.

        Returns:
            A blended (H, W, 3) image.
        """
        normalized_map = np.clip(uncertainty_map * 255.0, 0, 255).astype(np.uint8)
        heatmap_color = cv2.applyColorMap(normalized_map, cv2.COLORMAP_JET)
        return cv2.addWeighted(image, 1.0 - blend_alpha, heatmap_color, blend_alpha, 0)


class ReliabilitySummaryPrinter:
    """Renders a `ReliabilityReport` as readable console output."""

    def __init__(self, use_rich: bool = True) -> None:
        """
        Args:
            use_rich: Whether to use the `rich` library for formatted
                tables. Falls back to plain logging if unavailable.
        """
        self._use_rich = use_rich and RICH_AVAILABLE
        self._console = Console() if self._use_rich else None

    def print_summary(self, report: ReliabilityReport) -> None:
        """
        Print a reliability report summary.

        Args:
            report: The reliability report to display.
        """
        if not self._use_rich:
            LOGGER.info(
                "Reliability report for '%s': technique=%s passes=%d "
                "dropout_layers=%d avg_uncertainty=%.3f "
                "trust_distribution=%s verdict=%s",
                report.image_path,
                report.estimation_technique.value,
                report.num_stochastic_passes,
                report.dropout_layers_detected,
                report.average_uncertainty_score,
                report.trust_indicator_distribution,
                report.overall_reliability_verdict,
            )
            return

        table = Table(title=f"Reliability Report: {report.image_path}")
        table.add_column("Metric")
        table.add_column("Value", justify="right")
        table.add_row("Estimation Technique", report.estimation_technique.value)
        table.add_row("Stochastic Passes", str(report.num_stochastic_passes))
        table.add_row("Dropout Layers Detected", str(report.dropout_layers_detected))
        table.add_row(
            "Average Uncertainty Score", f"{report.average_uncertainty_score:.3f}"
        )
        for indicator_name, count in report.trust_indicator_distribution.items():
            table.add_row(f"  {indicator_name}", str(count))
        self._console.print(table)
        self._console.print(f"[bold]Verdict:[/bold] {report.overall_reliability_verdict}")


# ======================================================================
# 13. CHECKPOINT FUNCTIONS
# ======================================================================
# For this phase, "checkpoint" is repurposed as durable export of
# reliability report data (JSON) and the uncertainty map (as a colorized
# image), since there is no trainable model state to persist.
# ======================================================================

class ReliabilityReportExporter:
    """Exports `ReliabilityReport` objects for Phase 5 and reporting."""

    @staticmethod
    def to_serializable_dict(report: ReliabilityReport) -> Dict[str, Any]:
        """
        Convert a `ReliabilityReport` into a JSON-serializable dict.

        Args:
            report: The reliability report to convert.

        Returns:
            A nested dictionary representation.
        """
        return {
            "image_path": str(report.image_path) if report.image_path else None,
            "image_width": report.image_width,
            "image_height": report.image_height,
            "estimation_technique": report.estimation_technique.value,
            "num_stochastic_passes": report.num_stochastic_passes,
            "dropout_layers_detected": report.dropout_layers_detected,
            "average_uncertainty_score": report.average_uncertainty_score,
            "trust_indicator_distribution": report.trust_indicator_distribution,
            "overall_reliability_verdict": report.overall_reliability_verdict,
            "associated_scene_risk_level": report.associated_scene_risk_level,
            "knowledge_base_version": report.knowledge_base_version,
            "calibration_metrics": (
                {
                    "expected_calibration_error": report.calibration_metrics.expected_calibration_error,
                    "brier_score": report.calibration_metrics.brier_score,
                    "negative_log_likelihood": report.calibration_metrics.negative_log_likelihood,
                    "num_samples": report.calibration_metrics.num_samples,
                }
                if report.calibration_metrics is not None
                else None
            ),
            "per_object_uncertainty": [
                {
                    "class_id": object_uncertainty.class_id,
                    "class_name": object_uncertainty.class_name,
                    "detection_stability": object_uncertainty.detection_stability,
                    "confidence_mean": object_uncertainty.confidence_mean,
                    "confidence_std_deviation": object_uncertainty.confidence_std_deviation,
                    "centroid_std_deviation_pixels": object_uncertainty.centroid_std_deviation_pixels,
                    "uncertainty_score": object_uncertainty.uncertainty_score,
                    "trust_indicator": object_uncertainty.trust_indicator.value,
                }
                for object_uncertainty in report.per_object_uncertainty
            ],
        }

    @staticmethod
    def export_to_json(reports: List[ReliabilityReport], output_path: Path) -> None:
        """
        Export multiple reliability reports to a JSON file.

        Args:
            reports: Reliability reports to export.
            output_path: Destination file path.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        serializable_reports = [
            ReliabilityReportExporter.to_serializable_dict(report) for report in reports
        ]

        with output_path.open("w", encoding="utf-8") as file_handle:
            json.dump(serializable_reports, file_handle, indent=2)

        LOGGER.info(
            "Exported %d reliability report(s) to '%s'.", len(reports), output_path
        )


class UncertaintyMapExporter:
    """Exports uncertainty maps as colorized image files."""

    @staticmethod
    def export_as_image(uncertainty_map: np.ndarray, output_path: Path) -> None:
        """
        Save an uncertainty map as a colorized PNG image.

        Args:
            uncertainty_map: A float32 array in [0, 1].
            output_path: Destination file path.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        normalized_map = np.clip(uncertainty_map * 255.0, 0, 255).astype(np.uint8)
        heatmap_color = cv2.applyColorMap(normalized_map, cv2.COLORMAP_JET)
        cv2.imwrite(str(output_path), heatmap_color)
        LOGGER.info("Exported uncertainty map image to '%s'.", output_path)


# ======================================================================
# 14. PIPELINE CONTROLLER CLASS
# ======================================================================

class UncertaintyEstimationEngine:
    """
    Public entry point for Phase 4. Phase 5 (Carbon Intelligence) should
    depend only on this class and the `ReliabilityReport` /
    `PerObjectUncertainty` / `CalibrationMetrics` output contract.
    """

    def __init__(
        self,
        perception_engine: PerceptionEngine,
        config: Optional[UncertaintyEstimationConfig] = None,
    ) -> None:
        """
        Args:
            perception_engine: The Phase 2A perception engine to reuse
                for every stochastic inference pass.
            config: Uncertainty estimation configuration. Defaults are
                used if omitted.
        """
        self._perception_engine = perception_engine
        self._config = config or UncertaintyEstimationConfig()
        self._estimator = self._build_estimator(self._config)
        self._analyzer = PerObjectUncertaintyAnalyzer(self._config)
        self._visualizer = UncertaintyVisualizer()
        self._summary_printer = ReliabilitySummaryPrinter()

    @staticmethod
    def _build_estimator(config: UncertaintyEstimationConfig) -> UncertaintyEstimatorBase:
        """Instantiate the configured uncertainty estimation technique."""
        if config.estimation_technique == UncertaintyEstimationTechnique.MONTE_CARLO_DROPOUT:
            return MonteCarloDropoutEstimator()
        return TestTimeAugmentationEstimator(config)

    def analyze(
        self,
        image_path: Path,
        associated_scene_risk_level: Optional[str] = None,
        knowledge_base_version: Optional[str] = None,
        ground_truth_correctness_labels: Optional[List[bool]] = None,
    ) -> ReliabilityReport:
        """
        Produce a full reliability report for a single image.

        Args:
            image_path: Path to the image to analyze.
            associated_scene_risk_level: Optional Phase 3C scene risk
                level, carried through for traceability.
            knowledge_base_version: Optional pass-through for end-to-end
                traceability.
            ground_truth_correctness_labels: Optional per-object
                correctness labels (True/False), one per reference-pass
                detected object, in the same order. If provided,
                calibration metrics are computed; if omitted (the
                default), `calibration_metrics` will be None.

        Returns:
            A `ReliabilityReport`.
        """
        set_random_seed(self._config.random_seed)

        stochastic_results, technique_metadata = self._estimator.run_stochastic_passes(
            self._perception_engine, image_path, self._config.num_stochastic_passes
        )

        return self._build_reliability_report(
            stochastic_results=stochastic_results,
            technique_metadata=technique_metadata,
            associated_scene_risk_level=associated_scene_risk_level,
            knowledge_base_version=knowledge_base_version,
            ground_truth_correctness_labels=ground_truth_correctness_labels,
        )

    def analyze_frame(
        self,
        frame_bgr: np.ndarray,
        frame_index: Optional[int] = None,
        timestamp_seconds: Optional[float] = None,
        associated_scene_risk_level: Optional[str] = None,
        knowledge_base_version: Optional[str] = None,
        ground_truth_correctness_labels: Optional[List[bool]] = None,
    ) -> ReliabilityReport:
        """Produce a reliability report directly from an in-memory frame.

        Args:
            frame_bgr: OpenCV-compatible BGR uint8 frame.
            frame_index: Optional stream frame index for traceability.
            timestamp_seconds: Optional stream timestamp for traceability.
            associated_scene_risk_level: Optional Phase 3C risk level.
            knowledge_base_version: Optional knowledge-base version.
            ground_truth_correctness_labels: Optional correctness labels
                used for confidence calibration.

        Returns:
            A Phase 4 ``ReliabilityReport`` with ``image_path=None``.
        """
        set_random_seed(self._config.random_seed)
        stochastic_results, technique_metadata = (
            self._estimator.run_stochastic_frame_passes(
                self._perception_engine,
                frame_bgr,
                self._config.num_stochastic_passes,
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
            )
        )
        return self._build_reliability_report(
            stochastic_results=stochastic_results,
            technique_metadata=technique_metadata,
            associated_scene_risk_level=associated_scene_risk_level,
            knowledge_base_version=knowledge_base_version,
            ground_truth_correctness_labels=ground_truth_correctness_labels,
        )

    def _build_reliability_report(
        self,
        stochastic_results: List[PerceptionResult],
        technique_metadata: Dict[str, Any],
        associated_scene_risk_level: Optional[str],
        knowledge_base_version: Optional[str],
        ground_truth_correctness_labels: Optional[List[bool]],
    ) -> ReliabilityReport:
        """Build one report from already-computed stochastic passes."""
        if not stochastic_results:
            raise ValueError(
                "Uncertainty analysis produced no stochastic inference results."
            )

        per_object_uncertainty = self._analyzer.analyze(stochastic_results)
        reference_result = stochastic_results[0]

        average_uncertainty_score = (
            statistics.mean(
                object_uncertainty.uncertainty_score
                for object_uncertainty in per_object_uncertainty
            )
            if per_object_uncertainty
            else 0.0
        )
        trust_distribution = Counter(
            object_uncertainty.trust_indicator.value
            for object_uncertainty in per_object_uncertainty
        )

        calibration_metrics: Optional[CalibrationMetrics] = None
        if ground_truth_correctness_labels is not None:
            if len(ground_truth_correctness_labels) == len(per_object_uncertainty):
                calibration_metrics = CalibrationMetricsCalculator.compute_all_metrics(
                    [
                        object_uncertainty.confidence_mean
                        for object_uncertainty in per_object_uncertainty
                    ],
                    ground_truth_correctness_labels,
                )
            else:
                LOGGER.warning(
                    "Ground truth correctness labels length (%d) does not "
                    "match detected object count (%d); skipping "
                    "calibration metrics for this image.",
                    len(ground_truth_correctness_labels),
                    len(per_object_uncertainty),
                )

        overall_verdict = self._generate_overall_verdict(
            average_uncertainty_score, trust_distribution, calibration_metrics
        )

        return ReliabilityReport(
            image_path=reference_result.image_path,
            image_width=reference_result.image_width,
            image_height=reference_result.image_height,
            estimation_technique=self._config.estimation_technique,
            num_stochastic_passes=self._config.num_stochastic_passes,
            dropout_layers_detected=technique_metadata.get("dropout_layers_detected", 0),
            per_object_uncertainty=per_object_uncertainty,
            average_uncertainty_score=average_uncertainty_score,
            trust_indicator_distribution=dict(trust_distribution),
            calibration_metrics=calibration_metrics,
            overall_reliability_verdict=overall_verdict,
            associated_scene_risk_level=associated_scene_risk_level,
            knowledge_base_version=knowledge_base_version,
        )

    @staticmethod
    def _generate_overall_verdict(
        average_uncertainty_score: float,
        trust_distribution: Counter,
        calibration_metrics: Optional[CalibrationMetrics],
    ) -> str:
        """Build a human-readable reliability verdict string."""
        unreliable_count = trust_distribution.get(TrustIndicator.UNRELIABLE.value, 0)
        review_count = trust_distribution.get(TrustIndicator.REVIEW_RECOMMENDED.value, 0)

        verdict_sentences = [
            f"Average object uncertainty: {average_uncertainty_score:.2f}."
        ]

        if unreliable_count > 0:
            verdict_sentences.append(
                f"{unreliable_count} object(s) flagged Unreliable and should "
                "be manually reviewed before downstream use."
            )
        if review_count > 0:
            verdict_sentences.append(
                f"{review_count} object(s) flagged for review."
            )
        if unreliable_count == 0 and review_count == 0:
            verdict_sentences.append(
                "All detections are within expected stability bounds."
            )

        if calibration_metrics is None:
            verdict_sentences.append(
                "Confidence calibration metrics unavailable: no "
                "ground-truth correctness labels were supplied for this run."
            )
        else:
            verdict_sentences.append(
                "Expected Calibration Error: "
                f"{calibration_metrics.expected_calibration_error:.4f}."
            )

        return " ".join(verdict_sentences)

    def build_uncertainty_map(self, report: ReliabilityReport) -> np.ndarray:
        """
        Build a per-pixel uncertainty map for a reliability report.

        Args:
            report: The reliability report to build a map from.

        Returns:
            A float32 array of shape (image_height, image_width).
        """
        return UncertaintyMapBuilder.build(
            report.image_width, report.image_height, report.per_object_uncertainty
        )

    def print_summary(self, report: ReliabilityReport) -> None:
        """
        Print a reliability report summary.

        Args:
            report: The reliability report to display.
        """
        self._summary_printer.print_summary(report)

    def visualize_trust(self, image: np.ndarray, report: ReliabilityReport) -> np.ndarray:
        """
        Produce an annotated copy of an image showing per-object trust
        indicators.

        Args:
            image: Original (H, W, 3) RGB image.
            report: The reliability report to visualize.

        Returns:
            An annotated (H, W, 3) RGB image.
        """
        return self._visualizer.draw_trust_boxes(image, report.per_object_uncertainty)

    def visualize_uncertainty_map(
        self, image: np.ndarray, uncertainty_map: np.ndarray
    ) -> np.ndarray:
        """
        Produce a copy of an image with the uncertainty heatmap overlaid.

        Args:
            image: Original (H, W, 3) RGB image.
            uncertainty_map: A float32 array in [0, 1].

        Returns:
            A blended (H, W, 3) image.
        """
        return self._visualizer.draw_uncertainty_heatmap(image, uncertainty_map)


# ======================================================================
# 15. MAIN FUNCTION
# ======================================================================

def parse_command_line_arguments() -> argparse.Namespace:
    """Parse and return command-line arguments for standalone execution."""
    parser = argparse.ArgumentParser(
        description="Phase 4 - Trustworthy AI and Uncertainty Analysis for EcoHazNet."
    )
    parser.add_argument(
        "--image", type=Path, required=True,
        help="Path to a single image. Phase 4 operates on one image at a "
        "time, since repeated stochastic inference makes whole-folder "
        "processing expensive.",
    )
    parser.add_argument(
        "--weights", type=Path, default=None,
        help="Path to a fine-tuned Phase 2A checkpoint.",
    )
    parser.add_argument(
        "--technique", type=str, default="tta", choices=["tta", "mc_dropout"],
        help="Uncertainty estimation technique: 'tta' (Test-Time "
        "Augmentation, recommended default) or 'mc_dropout' (Monte Carlo "
        "Dropout, only meaningful if the loaded model has Dropout layers).",
    )
    parser.add_argument("--num-passes", type=int, default=8)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("ecohaznet_outputs"),
        help="Directory that the reliability report JSON and uncertainty "
        "map image are written to.",
    )
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


def main() -> None:
    """
    Standalone entry point: run the full Phase 2A-3C pipeline on a single
    image, then perform Phase 4 uncertainty analysis, print a summary,
    and export the reliability report JSON and uncertainty map image.
    """
    arguments = parse_command_line_arguments()
    configure_logging(arguments.log_level)

    LOGGER.info("Starting Phase 4 trustworthy AI and uncertainty analysis.")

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
        spatial_engine = SpatialRelationshipAnalysisEngine()
        contamination_engine = ContaminationModelingEngine()
        scene_risk_engine = SceneRiskAssessmentEngine()

        estimation_technique = (
            UncertaintyEstimationTechnique.MONTE_CARLO_DROPOUT
            if arguments.technique == "mc_dropout"
            else UncertaintyEstimationTechnique.TEST_TIME_AUGMENTATION
        )
        uncertainty_config = UncertaintyEstimationConfig(
            estimation_technique=estimation_technique,
            num_stochastic_passes=arguments.num_passes,
        )
        uncertainty_engine = UncertaintyEstimationEngine(perception_engine, uncertainty_config)

        perception_result = perception_engine.run_on_image(arguments.image)
        hazard_result = hazard_branch.assess(perception_result)
        frame_output = output_pipeline.standardize(hazard_result)
        scene_graph = spatial_engine.analyze(frame_output)
        contamination_assessment = contamination_engine.assess(scene_graph)
        risk_assessment = scene_risk_engine.assess(scene_graph, contamination_assessment)

        reliability_report = uncertainty_engine.analyze(
            arguments.image,
            associated_scene_risk_level=risk_assessment.scene_risk_level.value,
            knowledge_base_version=risk_assessment.knowledge_base_version,
        )

        if not verify_reliability_report_integrity(reliability_report):
            LOGGER.warning(
                "Reliability report integrity check failed for '%s'.",
                reliability_report.image_path,
            )

        uncertainty_engine.print_summary(reliability_report)

        ReliabilityReportExporter.export_to_json(
            [reliability_report],
            arguments.output_dir / DEFAULT_RELIABILITY_JSON_FILENAME,
        )

        uncertainty_map = uncertainty_engine.build_uncertainty_map(reliability_report)
        UncertaintyMapExporter.export_as_image(
            uncertainty_map,
            arguments.output_dir / f"uncertainty_map_{arguments.image.stem}.png",
        )

        LOGGER.info(
            "Phase 4 trustworthy AI and uncertainty analysis completed successfully."
        )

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
            "Unexpected error during uncertainty analysis: %s", error
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
