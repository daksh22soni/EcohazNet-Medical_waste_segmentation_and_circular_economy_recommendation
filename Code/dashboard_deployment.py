"""
dashboard_deployment.py

Phase 7 — Dashboard, Visualization & Deployment
EcoHazNet: A YOLO-Based Intelligent Framework for Medical Waste Segmentation,
Hazard Assessment, Carbon Credit Estimation, and Sustainable Recycling
Decision Support.

Purpose
-------
This module is the final, presentation-only layer of EcoHazNet. It
computes display-ready analytics from Phase 6's standardized decision
outputs and renders them:

    1. Detection            -- original image, segmentation, boxes,
                                labels, confidence scores.
    2. Object Analytics      -- object counts, waste composition, class
                                distribution.
    3. Hazard Analytics      -- hazard category/level distribution, scene
                                risk, contamination analysis (see gap
                                note below).
    4. Trust Analytics       -- detection confidence, Phase 4 uncertainty.
    5. Environmental Analytics -- carbon footprint, carbon reduction,
                                    carbon credits, energy recovery,
                                    sustainability score.
    6. Decision Analytics    -- recycling recommendation, preferred
                                treatment, disposal pathway/cost,
                                regulatory category.
    7. Executive Summary     -- a synthesized narrative.
    8. Export-ready Reports  -- a formatted text report and a CSV ledger.

Strictest Import Discipline in the Project
-----------------------------------------------
This module's core logic imports ONLY `SceneDecisionSummary`,
`ObjectDecisionRecord`, `RecommendationVerdict`, and `CircularEconomyTier`
from `circular_economy_decision.py` (Phase 6), plus `configure_logging`
from Phase 1. It does NOT import anything from `carbon_intelligence.py`,
any MWKB class, or any earlier phase. There is no code path in this
module's core logic capable of reloading the MWKB, recomputing carbon
values, or regenerating recommendations. Only `main()` (a CLI
demonstration entry point, not part of Phase 7's actual dashboard logic)
imports the full upstream chain, purely to produce a `SceneDecisionSummary`
to feed in.

Two Honest Gaps in What Phase 6 Passes Forward
----------------------------------------------------
Tracing `SceneDecisionSummary`'s actual fields (not assuming) surfaced two
things this dashboard is asked to display that Phase 6's output contract
does not carry:

    1. Detailed contamination analysis (hotspots, segregation breaches
       from Phase 3B) -- only the final `associated_scene_risk_level`
       string survives into Phase 6's output. The Hazard Analytics panel
       displays what's available and states this gap explicitly rather
       than reaching back into Phase 3B directly (which would violate
       "consume ONLY Phase 6 outputs") or fabricating contamination
       detail that isn't there.
    2. Phase 5's scene-level `WasteCompositionStatistics` (material
       distribution, disposal cost totals) -- not passed through Phase 6.
       The one aggregation this module performs to fill this gap --
       summing already-final per-object `unit_weight_kg *
       disposal_cost_per_kg` -- is an economic (not carbon) total,
       computed from values already reachable through Phase 6's own
       embedded object graph (`ObjectDecisionRecord.carbon_record.
       mwkb_record`), which Phase 6 chose to expose rather than strip.
       This is display-time aggregation of existing values, not
       recomputing carbon values or reopening the MWKB file.

Deployment Interfaces
---------------------
Static image/folder processing retains the existing `rich` console report
and export workflow. Webcam/video processing is routed to the OpenCV visual
dashboard in `realtime_dashboard.py` through the reusable Phase 2A–6
orchestrator in `realtime_inference.py`. The core dashboard analytics in
this file remain presentation-only and do not contain AI logic.

No JSON or YAML Anywhere in This File
------------------------------------------
Exports are a formatted plain-text executive report (`.txt`) and a CSV
master ledger (`.csv`) -- artifact types no prior phase produces. The
`json` module is never imported here.

Backward Compatibility
----------------------
The original `--image`, `--folder`, and custom `--weights` paths remain
available. Real-time mode adds `--webcam` and `--video` without changing
the static reporting contracts.

Usage
-----
Standalone:
    python dashboard_deployment.py --image path/to/image.jpg
    python dashboard_deployment.py --folder path/to/images/ --output-dir runs/
    python dashboard_deployment.py --webcam 0 --weights runs/training/run/weights/best.pt
    python dashboard_deployment.py --video path/to/video.mp4 --weights runs/training/run/weights/best.pt

As a library:
    from dashboard_deployment import EcoHazNetDashboardEngine

    dashboard = EcoHazNetDashboardEngine()
    dashboard_data = dashboard.build_dashboard_data(decision_summary)
    dashboard.render(dashboard_data)
"""

# ======================================================================
# 1. IMPORTS
# ======================================================================

from __future__ import annotations

# --- Python Standard Library ---
import argparse
import logging
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

# --- Third-Party Libraries ---
import cv2
import numpy as np
from tqdm import tqdm

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False

# --- Project Imports ---
# Deliberately limited to Phase 6's data contracts and Phase 1's logging
# utility only. See this module's docstring: no other phase is imported
# by the core dashboard logic below.
from dataset_verification import configure_logging
from circular_economy_decision import (
    CircularEconomyTier,
    ObjectDecisionRecord,
    RecommendationVerdict,
    SceneDecisionSummary,
)


# ======================================================================
# 2. GLOBAL CONSTANTS
# ======================================================================

# Module-level logger.
LOGGER: logging.Logger = logging.getLogger("dashboard_deployment")

# Default filenames for dashboard exports. Deliberately .txt and .csv
# only -- this module never generates JSON or YAML.
DEFAULT_DASHBOARD_CSV_FILENAME: str = "dashboard_master_ledger.csv"

# Detection box display color.
DETECTION_BOX_COLOR: tuple = (0, 200, 0)


# ======================================================================
# 3. CONFIGURATION
# ======================================================================

@dataclass(frozen=True)
class DashboardReportConfig:
    """
    Configuration for the Phase 7 dashboard.

    Attributes:
        output_directory: Directory that exported reports are written to.
        export_text_report: Whether to export a per-image executive
            text report.
        export_csv_ledger: Whether to export a combined master CSV ledger
            across all processed images.
    """

    output_directory: Path = field(default_factory=lambda: Path("ecohaznet_outputs"))
    export_text_report: bool = True
    export_csv_ledger: bool = True


# ----------------------------------------------------------------------
# Dashboard Data Structures
# ----------------------------------------------------------------------
# These are computed FROM Phase 6's output for display purposes only.
# They are not a phase output contract (Phase 7 is the final phase).
# ----------------------------------------------------------------------

@dataclass
class ObjectAnalyticsSummary:
    """
    Object-level analytics for a scene.

    Attributes:
        total_object_count: Number of objects in the scene.
        class_distribution: Class name -> object count.
        material_distribution: Primary material -> object count.
    """

    total_object_count: int
    class_distribution: Dict[str, int]
    material_distribution: Dict[str, int]


@dataclass
class HazardAnalyticsSummary:
    """
    Hazard-related analytics for a scene.

    Attributes:
        mwkb_hazard_category_distribution: MWKB hazard category -> count.
        mwkb_hazard_level_distribution: MWKB hazard level -> count.
        phase2b_hazard_category_distribution: Phase 2B WHO hazard
            category -> count.
        scene_risk_level: Phase 3C scene risk level, passed through Phase
            5 and 6.
        hazard_classification_conflict_count: Number of objects where the
            MWKB and Phase 2B hazard classifications disagree.
        contamination_analysis_note: Honest disclosure of what
            contamination detail is and is not available at this layer.
            See this module's docstring.
    """

    mwkb_hazard_category_distribution: Dict[str, int]
    mwkb_hazard_level_distribution: Dict[str, int]
    phase2b_hazard_category_distribution: Dict[str, int]
    scene_risk_level: Optional[str]
    hazard_classification_conflict_count: int
    contamination_analysis_note: str


@dataclass
class TrustAnalyticsSummary:
    """
    Trust and uncertainty analytics for a scene.

    Attributes:
        average_detection_confidence: Mean Phase 2A detection confidence.
        trust_indicator_distribution: Phase 4 trust indicator -> count,
            counting only objects where Phase 4 uncertainty data exists.
        average_uncertainty_score: Mean Phase 4 uncertainty score, or
            None if no object in the scene has uncertainty data (Phase 4
            was not run for this image).
        objects_with_uncertainty_data: Number of objects with Phase 4
            data available.
        total_objects: Total object count in the scene.
    """

    average_detection_confidence: float
    trust_indicator_distribution: Dict[str, int]
    average_uncertainty_score: Optional[float]
    objects_with_uncertainty_data: int
    total_objects: int


@dataclass
class EnvironmentalAnalyticsSummary:
    """
    Environmental analytics for a scene.

    Attributes:
        total_carbon_footprint_kg_co2e: Passed through from Phase 5/6.
        total_estimated_avoided_emissions_kg_co2e: Passed through from
            Phase 5/6 -- an estimated savings figure, not a certified
            carbon credit (see `carbon_intelligence.py`'s docstring).
        energy_recovery_verdict_distribution: Phase 6 energy recovery
            verdict -> count.
        average_sustainability_score: Passed through from Phase 6.
    """

    total_carbon_footprint_kg_co2e: float
    total_estimated_avoided_emissions_kg_co2e: float
    energy_recovery_verdict_distribution: Dict[str, int]
    average_sustainability_score: float


@dataclass
class DecisionAnalyticsSummary:
    """
    Decision analytics for a scene.

    Attributes:
        recycling_verdict_distribution: Phase 6 recycling verdict -> count.
        primary_pathway_distribution: Passed through from Phase 6.
        total_disposal_cost: Sum of already-final per-object
            `unit_weight_kg * disposal_cost_per_kg`. See this module's
            docstring for why this display-time aggregation is not
            "recomputing carbon values."
        regulatory_category_distribution: MWKB regulatory category -> count.
        average_decision_confidence: Passed through from Phase 6.
    """

    recycling_verdict_distribution: Dict[str, int]
    primary_pathway_distribution: Dict[str, int]
    total_disposal_cost: float
    regulatory_category_distribution: Dict[str, int]
    average_decision_confidence: float


@dataclass
class ExecutiveSummary:
    """
    A synthesized, scene-level executive summary.

    Attributes:
        image_path: Source image path, if any.
        total_objects: Total object count.
        scene_risk_level: Scene risk level, if available.
        total_carbon_footprint_kg_co2e: Passed through.
        total_estimated_avoided_emissions_kg_co2e: Passed through.
        average_sustainability_score: Passed through.
        average_decision_confidence: Passed through.
        dominant_primary_pathway: The most common primary pathway, or
            None if no objects were detected.
        hazard_classification_conflict_count: Passed through.
        headline_narrative: A short, human-readable summary paragraph.
    """

    image_path: Optional[Path]
    total_objects: int
    scene_risk_level: Optional[str]
    total_carbon_footprint_kg_co2e: float
    total_estimated_avoided_emissions_kg_co2e: float
    average_sustainability_score: float
    average_decision_confidence: float
    dominant_primary_pathway: Optional[str]
    hazard_classification_conflict_count: int
    headline_narrative: str


@dataclass
class DashboardData:
    """
    Complete, display-ready dashboard data for a single scene.

    Attributes:
        decision_summary: The unmodified Phase 6 input this was computed
            from.
        object_analytics: Object Analytics panel data.
        hazard_analytics: Hazard Analytics panel data.
        trust_analytics: Trust Analytics panel data.
        environmental_analytics: Environmental Analytics panel data.
        decision_analytics: Decision Analytics panel data.
        executive_summary: Executive Summary panel data.
    """

    decision_summary: SceneDecisionSummary
    object_analytics: ObjectAnalyticsSummary
    hazard_analytics: HazardAnalyticsSummary
    trust_analytics: TrustAnalyticsSummary
    environmental_analytics: EnvironmentalAnalyticsSummary
    decision_analytics: DecisionAnalyticsSummary
    executive_summary: ExecutiveSummary


# ======================================================================
# 4. LOGGER INITIALIZATION
# ======================================================================
# Logging configuration is reused from Phase 1 (`configure_logging`), not
# duplicated here. See `main()`.
# ======================================================================


# ======================================================================
# 5. UTILITY FUNCTIONS
# ======================================================================

def load_image_for_display(image_path: Path) -> np.ndarray:
    """
    Load an image from disk as an RGB array, purely for display. This is
    file I/O, not a recomputation of any upstream value.

    Args:
        image_path: Path to the image file.

    Returns:
        An (H, W, 3) RGB NumPy array.

    Raises:
        FileNotFoundError: If the image file does not exist.
        ValueError: If the image cannot be decoded.
    """
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found at '{image_path}'.")

    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise ValueError(f"Failed to read image at '{image_path}'.")

    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def generate_executive_narrative(
    object_analytics: ObjectAnalyticsSummary,
    hazard_analytics: HazardAnalyticsSummary,
    environmental_analytics: EnvironmentalAnalyticsSummary,
    decision_analytics: DecisionAnalyticsSummary,
    dominant_primary_pathway: Optional[str],
) -> str:
    """
    Build a short, human-readable executive narrative from already-final
    analytics values.

    Args:
        object_analytics: Object Analytics panel data.
        hazard_analytics: Hazard Analytics panel data.
        environmental_analytics: Environmental Analytics panel data.
        decision_analytics: Decision Analytics panel data.
        dominant_primary_pathway: The most common primary pathway, if any.

    Returns:
        A multi-sentence narrative string.
    """
    narrative_sentences = [
        f"{object_analytics.total_object_count} object(s) were detected "
        "and processed through the full EcoHazNet pipeline."
    ]

    if hazard_analytics.scene_risk_level:
        narrative_sentences.append(
            f"Overall scene risk level: {hazard_analytics.scene_risk_level}."
        )

    narrative_sentences.append(
        f"Estimated total carbon footprint: "
        f"{environmental_analytics.total_carbon_footprint_kg_co2e:.2f} kg CO2e, "
        f"with an estimated "
        f"{environmental_analytics.total_estimated_avoided_emissions_kg_co2e:.2f} "
        "kg CO2e in potential avoided emissions through recommended "
        "treatment pathways."
    )

    if dominant_primary_pathway:
        narrative_sentences.append(
            f"The most common recommended pathway across detected objects "
            f"is: {dominant_primary_pathway}."
        )

    narrative_sentences.append(
        f"Average sustainability score: "
        f"{environmental_analytics.average_sustainability_score:.2f}. "
        f"Average decision confidence: "
        f"{decision_analytics.average_decision_confidence:.2f}."
    )

    if hazard_analytics.hazard_classification_conflict_count > 0:
        narrative_sentences.append(
            f"{hazard_analytics.hazard_classification_conflict_count} "
            "object(s) show a hazard classification disagreement between "
            "the MWKB and the WHO-based Phase 2 pipeline; manual review is "
            "recommended for these items."
        )

    return " ".join(narrative_sentences)


# ======================================================================
# 6. DATASET PROCESSING
# ======================================================================
# Not applicable. Phase 7 consumes only Phase 6's already-computed
# output -- see this module's docstring.
# ======================================================================


# ======================================================================
# 7. CORE CLASSES
# ======================================================================

class ObjectAnalyticsEngine:
    """Computes Object Analytics panel data from a Phase 6 scene decision summary."""

    @staticmethod
    def compute(decision_summary: SceneDecisionSummary) -> ObjectAnalyticsSummary:
        """
        Args:
            decision_summary: A Phase 6 scene decision summary.

        Returns:
            An `ObjectAnalyticsSummary`.
        """
        object_decisions = decision_summary.object_decisions

        class_distribution = Counter(record.class_name for record in object_decisions)
        material_distribution = Counter(
            record.carbon_record.mwkb_record.primary_material for record in object_decisions
        )

        return ObjectAnalyticsSummary(
            total_object_count=len(object_decisions),
            class_distribution=dict(class_distribution),
            material_distribution=dict(material_distribution),
        )


class HazardAnalyticsEngine:
    """Computes Hazard Analytics panel data from a Phase 6 scene decision summary."""

    _CONTAMINATION_ANALYSIS_NOTE: str = (
        "Detailed contamination hotspot and segregation-breach data "
        "(computed in Phase 3B) is not part of Phase 6's standardized "
        "output contract and is therefore not available at this "
        "presentation layer. Only the final scene risk level is shown."
    )

    @staticmethod
    def compute(decision_summary: SceneDecisionSummary) -> HazardAnalyticsSummary:
        """
        Args:
            decision_summary: A Phase 6 scene decision summary.

        Returns:
            A `HazardAnalyticsSummary`.
        """
        object_decisions = decision_summary.object_decisions

        mwkb_category_distribution = Counter(
            record.carbon_record.mwkb_record.hazard_category for record in object_decisions
        )
        mwkb_level_distribution = Counter(
            record.carbon_record.mwkb_record.hazard_level for record in object_decisions
        )
        phase2b_category_distribution = Counter(
            record.carbon_record.source_object.who_hazard_category
            for record in object_decisions
        )
        conflict_count = sum(
            1
            for record in object_decisions
            if record.carbon_record.hazard_classification_conflict
        )

        return HazardAnalyticsSummary(
            mwkb_hazard_category_distribution=dict(mwkb_category_distribution),
            mwkb_hazard_level_distribution=dict(mwkb_level_distribution),
            phase2b_hazard_category_distribution=dict(phase2b_category_distribution),
            scene_risk_level=decision_summary.associated_scene_risk_level,
            hazard_classification_conflict_count=conflict_count,
            contamination_analysis_note=HazardAnalyticsEngine._CONTAMINATION_ANALYSIS_NOTE,
        )


class TrustAnalyticsEngine:
    """Computes Trust Analytics panel data from a Phase 6 scene decision summary."""

    @staticmethod
    def compute(decision_summary: SceneDecisionSummary) -> TrustAnalyticsSummary:
        """
        Args:
            decision_summary: A Phase 6 scene decision summary.

        Returns:
            A `TrustAnalyticsSummary`.
        """
        object_decisions = decision_summary.object_decisions
        total_objects = len(object_decisions)

        average_detection_confidence = (
            sum(
                record.carbon_record.source_object.detection_confidence
                for record in object_decisions
            )
            / total_objects
            if total_objects > 0
            else 0.0
        )

        trust_indicator_values = [
            record.carbon_record.trust_indicator
            for record in object_decisions
            if record.carbon_record.trust_indicator is not None
        ]
        trust_indicator_distribution = Counter(trust_indicator_values)

        uncertainty_score_values = [
            record.carbon_record.uncertainty_score
            for record in object_decisions
            if record.carbon_record.uncertainty_score is not None
        ]
        average_uncertainty_score = (
            sum(uncertainty_score_values) / len(uncertainty_score_values)
            if uncertainty_score_values
            else None
        )

        return TrustAnalyticsSummary(
            average_detection_confidence=average_detection_confidence,
            trust_indicator_distribution=dict(trust_indicator_distribution),
            average_uncertainty_score=average_uncertainty_score,
            objects_with_uncertainty_data=len(uncertainty_score_values),
            total_objects=total_objects,
        )


class EnvironmentalAnalyticsEngine:
    """Computes Environmental Analytics panel data from a Phase 6 scene decision summary."""

    @staticmethod
    def compute(decision_summary: SceneDecisionSummary) -> EnvironmentalAnalyticsSummary:
        """
        Args:
            decision_summary: A Phase 6 scene decision summary.

        Returns:
            An `EnvironmentalAnalyticsSummary`.
        """
        energy_recovery_verdict_distribution = Counter(
            record.energy_recovery_recommendation.verdict.value
            for record in decision_summary.object_decisions
        )

        return EnvironmentalAnalyticsSummary(
            total_carbon_footprint_kg_co2e=decision_summary.total_object_carbon_footprint_kg_co2e,
            total_estimated_avoided_emissions_kg_co2e=decision_summary.total_estimated_avoided_emissions_kg_co2e,
            energy_recovery_verdict_distribution=dict(energy_recovery_verdict_distribution),
            average_sustainability_score=decision_summary.scene_average_sustainability_score,
        )


class DecisionAnalyticsEngine:
    """Computes Decision Analytics panel data from a Phase 6 scene decision summary."""

    @staticmethod
    def compute(decision_summary: SceneDecisionSummary) -> DecisionAnalyticsSummary:
        """
        Args:
            decision_summary: A Phase 6 scene decision summary.

        Returns:
            A `DecisionAnalyticsSummary`.
        """
        object_decisions = decision_summary.object_decisions

        recycling_verdict_distribution = Counter(
            record.recycling_recommendation.verdict.value for record in object_decisions
        )
        regulatory_category_distribution = Counter(
            record.carbon_record.mwkb_record.regulatory_category for record in object_decisions
        )
        total_disposal_cost = sum(
            record.carbon_record.mwkb_record.unit_weight_kg
            * record.carbon_record.mwkb_record.disposal_cost_per_kg
            for record in object_decisions
        )

        return DecisionAnalyticsSummary(
            recycling_verdict_distribution=dict(recycling_verdict_distribution),
            primary_pathway_distribution=decision_summary.primary_pathway_distribution,
            total_disposal_cost=total_disposal_cost,
            regulatory_category_distribution=dict(regulatory_category_distribution),
            average_decision_confidence=decision_summary.scene_average_decision_confidence,
        )


class ExecutiveSummaryEngine:
    """Computes the Executive Summary panel data from the other five panels' output."""

    @staticmethod
    def compute(
        decision_summary: SceneDecisionSummary,
        object_analytics: ObjectAnalyticsSummary,
        hazard_analytics: HazardAnalyticsSummary,
        environmental_analytics: EnvironmentalAnalyticsSummary,
        decision_analytics: DecisionAnalyticsSummary,
    ) -> ExecutiveSummary:
        """
        Args:
            decision_summary: The Phase 6 scene decision summary.
            object_analytics: Object Analytics panel data.
            hazard_analytics: Hazard Analytics panel data.
            environmental_analytics: Environmental Analytics panel data.
            decision_analytics: Decision Analytics panel data.

        Returns:
            An `ExecutiveSummary`.
        """
        dominant_primary_pathway: Optional[str] = None
        if decision_analytics.primary_pathway_distribution:
            dominant_primary_pathway = max(
                decision_analytics.primary_pathway_distribution.items(),
                key=lambda item: item[1],
            )[0]

        headline_narrative = generate_executive_narrative(
            object_analytics,
            hazard_analytics,
            environmental_analytics,
            decision_analytics,
            dominant_primary_pathway,
        )

        return ExecutiveSummary(
            image_path=decision_summary.image_path,
            total_objects=object_analytics.total_object_count,
            scene_risk_level=hazard_analytics.scene_risk_level,
            total_carbon_footprint_kg_co2e=environmental_analytics.total_carbon_footprint_kg_co2e,
            total_estimated_avoided_emissions_kg_co2e=environmental_analytics.total_estimated_avoided_emissions_kg_co2e,
            average_sustainability_score=environmental_analytics.average_sustainability_score,
            average_decision_confidence=decision_analytics.average_decision_confidence,
            dominant_primary_pathway=dominant_primary_pathway,
            hazard_classification_conflict_count=hazard_analytics.hazard_classification_conflict_count,
            headline_narrative=headline_narrative,
        )


# ======================================================================
# 8. TRAINING FUNCTIONS
# ======================================================================
# Not applicable. Phase 7 is a pure presentation layer with no trainable
# component.
# ======================================================================


# ======================================================================
# 9. VALIDATION FUNCTIONS
# ======================================================================

def validate_dashboard_config(config: DashboardReportConfig) -> bool:
    """
    Verify a `DashboardReportConfig` is usable.

    Args:
        config: The configuration to validate.

    Returns:
        True (always) -- logs a warning if no export is enabled, since
        that is a valid but likely unintended configuration.
    """
    if not config.export_text_report and not config.export_csv_ledger:
        LOGGER.warning(
            "Dashboard configuration has both export_text_report and "
            "export_csv_ledger disabled; no report files will be written."
        )
    return True


# ======================================================================
# 10. TESTING FUNCTIONS
# ======================================================================

def verify_dashboard_data_integrity(dashboard_data: DashboardData) -> bool:
    """
    Run deterministic self-checks confirming dashboard data is internally
    consistent with its source Phase 6 summary. This is a pipeline
    correctness check, not a statistical accuracy metric.

    Args:
        dashboard_data: The dashboard data to verify.

    Returns:
        True if every check passed; False otherwise (details are logged).
    """
    all_checks_passed = True
    object_count = len(dashboard_data.decision_summary.object_decisions)

    if dashboard_data.object_analytics.total_object_count != object_count:
        LOGGER.error(
            "Object analytics count (%d) does not match source object "
            "count (%d).",
            dashboard_data.object_analytics.total_object_count,
            object_count,
        )
        all_checks_passed = False

    if dashboard_data.trust_analytics.total_objects != object_count:
        LOGGER.error(
            "Trust analytics count (%d) does not match source object "
            "count (%d).",
            dashboard_data.trust_analytics.total_objects,
            object_count,
        )
        all_checks_passed = False

    if not (0.0 <= dashboard_data.environmental_analytics.average_sustainability_score <= 1.0 + 1e-9):
        LOGGER.error("Average sustainability score out of range in dashboard data.")
        all_checks_passed = False

    if not (0.0 <= dashboard_data.decision_analytics.average_decision_confidence <= 1.0 + 1e-9):
        LOGGER.error("Average decision confidence out of range in dashboard data.")
        all_checks_passed = False

    if dashboard_data.decision_analytics.total_disposal_cost < 0.0:
        LOGGER.error("Negative total disposal cost in dashboard data.")
        all_checks_passed = False

    return all_checks_passed


# ======================================================================
# 11. INFERENCE FUNCTIONS
# ======================================================================
# Dashboard analytics computation is performed by the Section 7 engine
# classes (`ObjectAnalyticsEngine`, `HazardAnalyticsEngine`, etc.). No
# additional standalone inference functions are needed.
# ======================================================================


# ======================================================================
# 12. VISUALIZATION FUNCTIONS
# ======================================================================

class DetectionVisualizer:
    """
    Renders the Detection panel: the original image annotated with
    segmentation, bounding boxes, class labels, and confidence scores --
    all read directly from Phase 6's embedded object graph. Nothing is
    recomputed; every value drawn was already computed by Phase 2A/2B.
    """

    def render(self, image: np.ndarray, decision_summary: SceneDecisionSummary) -> np.ndarray:
        """
        Args:
            image: Original (H, W, 3) RGB image.
            decision_summary: A Phase 6 scene decision summary.

        Returns:
            An annotated copy of the input image.
        """
        annotated_image = image.copy()

        for decision_record in decision_summary.object_decisions:
            source_object = decision_record.carbon_record.source_object
            x_min, y_min, x_max, y_max = [
                int(round(value)) for value in source_object.bounding_box_xyxy
            ]

            cv2.rectangle(
                annotated_image, (x_min, y_min), (x_max, y_max),
                DETECTION_BOX_COLOR, thickness=2,
            )

            label_text = f"{source_object.class_name} {source_object.detection_confidence:.2f}"
            cv2.putText(
                annotated_image, label_text, (x_min, max(y_min - 8, 0)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, DETECTION_BOX_COLOR, thickness=1,
            )

            if source_object.segmentation_polygon:
                polygon_points = np.array(source_object.segmentation_polygon, dtype=np.int32)
                cv2.polylines(
                    annotated_image, [polygon_points], isClosed=True,
                    color=DETECTION_BOX_COLOR, thickness=2,
                )

        return annotated_image


class DashboardConsoleRenderer:
    """Renders all six analytics panels plus the executive summary to the console."""

    def __init__(self, use_rich: bool = True) -> None:
        """
        Args:
            use_rich: Whether to use the `rich` library for formatted
                panels and tables. Falls back to plain logging if
                unavailable.
        """
        self._use_rich = use_rich and RICH_AVAILABLE
        self._console = Console() if self._use_rich else None

    def render(self, dashboard_data: DashboardData) -> None:
        """
        Render every dashboard panel for one scene.

        Args:
            dashboard_data: The dashboard data to render.
        """
        if not self._use_rich:
            self._render_plain(dashboard_data)
            return

        self._render_executive_summary(dashboard_data.executive_summary)
        self._render_object_analytics(dashboard_data.object_analytics)
        self._render_hazard_analytics(dashboard_data.hazard_analytics)
        self._render_trust_analytics(dashboard_data.trust_analytics)
        self._render_environmental_analytics(dashboard_data.environmental_analytics)
        self._render_decision_analytics(dashboard_data.decision_analytics)

    def _render_plain(self, dashboard_data: DashboardData) -> None:
        """Fallback rendering via plain logging when `rich` is unavailable."""
        LOGGER.info("=== Executive Summary: %s ===", dashboard_data.executive_summary.image_path)
        LOGGER.info(dashboard_data.executive_summary.headline_narrative)
        LOGGER.info("Object analytics: %s", dashboard_data.object_analytics)
        LOGGER.info("Hazard analytics: %s", dashboard_data.hazard_analytics)
        LOGGER.info("Trust analytics: %s", dashboard_data.trust_analytics)
        LOGGER.info("Environmental analytics: %s", dashboard_data.environmental_analytics)
        LOGGER.info("Decision analytics: %s", dashboard_data.decision_analytics)

    def _render_executive_summary(self, summary: ExecutiveSummary) -> None:
        """Render the Executive Summary panel."""
        self._console.print(
            Panel(
                summary.headline_narrative,
                title=f"Executive Summary: {summary.image_path}",
                border_style="bold cyan",
            )
        )

    def _render_object_analytics(self, analytics: ObjectAnalyticsSummary) -> None:
        """Render the Object Analytics panel."""
        table = Table(title="Object Analytics")
        table.add_column("Class")
        table.add_column("Count", justify="right")
        for class_name, count in sorted(
            analytics.class_distribution.items(), key=lambda item: item[1], reverse=True
        ):
            table.add_row(class_name, str(count))
        self._console.print(table)

        material_table = Table(title="Waste Composition (Material)")
        material_table.add_column("Material")
        material_table.add_column("Count", justify="right")
        for material_name, count in sorted(
            analytics.material_distribution.items(), key=lambda item: item[1], reverse=True
        ):
            material_table.add_row(material_name, str(count))
        self._console.print(material_table)

    def _render_hazard_analytics(self, analytics: HazardAnalyticsSummary) -> None:
        """Render the Hazard Analytics panel."""
        table = Table(title="Hazard Analytics")
        table.add_column("Metric")
        table.add_column("Value", justify="right")
        table.add_row("Scene Risk Level", analytics.scene_risk_level or "N/A")
        table.add_row(
            "Hazard Classification Conflicts",
            str(analytics.hazard_classification_conflict_count),
        )
        self._console.print(table)

        category_table = Table(title="MWKB Hazard Category Distribution")
        category_table.add_column("Category")
        category_table.add_column("Count", justify="right")
        for category_name, count in sorted(
            analytics.mwkb_hazard_category_distribution.items(),
            key=lambda item: item[1], reverse=True,
        ):
            category_table.add_row(category_name, str(count))
        self._console.print(category_table)

        level_table = Table(title="MWKB Hazard Level Distribution")
        level_table.add_column("Level")
        level_table.add_column("Count", justify="right")
        for level_name, count in sorted(
            analytics.mwkb_hazard_level_distribution.items(),
            key=lambda item: item[1], reverse=True,
        ):
            level_table.add_row(level_name, str(count))
        self._console.print(level_table)

        self._console.print(
            f"[dim]Contamination analysis note: {analytics.contamination_analysis_note}[/dim]"
        )

    def _render_trust_analytics(self, analytics: TrustAnalyticsSummary) -> None:
        """Render the Trust Analytics panel."""
        table = Table(title="Trust Analytics")
        table.add_column("Metric")
        table.add_column("Value", justify="right")
        table.add_row(
            "Average Detection Confidence", f"{analytics.average_detection_confidence:.3f}"
        )
        if analytics.average_uncertainty_score is not None:
            table.add_row(
                "Average Uncertainty Score", f"{analytics.average_uncertainty_score:.3f}"
            )
            table.add_row(
                "Objects with Uncertainty Data",
                f"{analytics.objects_with_uncertainty_data}/{analytics.total_objects}",
            )
        else:
            table.add_row(
                "Uncertainty Data",
                "Not available (Phase 4 uncertainty analysis was not run for this image)",
            )
        self._console.print(table)

        if analytics.trust_indicator_distribution:
            trust_table = Table(title="Trust Indicator Distribution")
            trust_table.add_column("Indicator")
            trust_table.add_column("Count", justify="right")
            for indicator_name, count in analytics.trust_indicator_distribution.items():
                trust_table.add_row(indicator_name, str(count))
            self._console.print(trust_table)

    def _render_environmental_analytics(self, analytics: EnvironmentalAnalyticsSummary) -> None:
        """Render the Environmental Analytics panel."""
        table = Table(title="Environmental Analytics")
        table.add_column("Metric")
        table.add_column("Value", justify="right")
        table.add_row(
            "Total Carbon Footprint (kg CO2e)",
            f"{analytics.total_carbon_footprint_kg_co2e:.3f}",
        )
        table.add_row(
            "Estimated Carbon Reduction / Avoided Emissions (kg CO2e)",
            f"{analytics.total_estimated_avoided_emissions_kg_co2e:.3f}",
        )
        table.add_row(
            "Average Sustainability Score", f"{analytics.average_sustainability_score:.3f}"
        )
        self._console.print(table)

        energy_table = Table(title="Energy Recovery Verdict Distribution")
        energy_table.add_column("Verdict")
        energy_table.add_column("Count", justify="right")
        for verdict_name, count in analytics.energy_recovery_verdict_distribution.items():
            energy_table.add_row(verdict_name, str(count))
        self._console.print(energy_table)

    def _render_decision_analytics(self, analytics: DecisionAnalyticsSummary) -> None:
        """Render the Decision Analytics panel."""
        table = Table(title="Decision Analytics")
        table.add_column("Metric")
        table.add_column("Value", justify="right")
        table.add_row(
            "Average Decision Confidence", f"{analytics.average_decision_confidence:.3f}"
        )
        table.add_row("Total Disposal Cost", f"{analytics.total_disposal_cost:.2f}")
        self._console.print(table)

        recycling_table = Table(title="Recycling Verdict Distribution")
        recycling_table.add_column("Verdict")
        recycling_table.add_column("Count", justify="right")
        for verdict_name, count in analytics.recycling_verdict_distribution.items():
            recycling_table.add_row(verdict_name, str(count))
        self._console.print(recycling_table)

        pathway_table = Table(title="Primary Pathway Distribution")
        pathway_table.add_column("Pathway")
        pathway_table.add_column("Count", justify="right")
        for pathway_name, count in analytics.primary_pathway_distribution.items():
            pathway_table.add_row(pathway_name, str(count))
        self._console.print(pathway_table)

        regulatory_table = Table(title="Regulatory Category Distribution")
        regulatory_table.add_column("Category")
        regulatory_table.add_column("Count", justify="right")
        for category_name, count in analytics.regulatory_category_distribution.items():
            regulatory_table.add_row(category_name, str(count))
        self._console.print(regulatory_table)


# ======================================================================
# 13. CHECKPOINT FUNCTIONS
# ======================================================================
# For this phase, "checkpoint" is repurposed as durable export of
# human-readable reports: a formatted text executive report and a CSV
# master ledger. No JSON or YAML is generated anywhere in this module.
# ======================================================================

class ExecutiveReportExporter:
    """Builds and exports a formatted plain-text executive report."""

    @staticmethod
    def build_text_report(dashboard_data: DashboardData) -> str:
        """
        Build a formatted, human-readable executive report.

        Args:
            dashboard_data: The dashboard data to report on.

        Returns:
            A multi-line report string.
        """
        summary = dashboard_data.executive_summary
        separator = "=" * 72
        subseparator = "-" * 72

        report_lines: List[str] = [
            separator,
            "ECOHAZNET EXECUTIVE REPORT",
            separator,
            f"Image: {summary.image_path}",
            "",
            "EXECUTIVE SUMMARY",
            subseparator,
            summary.headline_narrative,
            "",
            "OBJECT ANALYTICS",
            subseparator,
            f"Total objects: {dashboard_data.object_analytics.total_object_count}",
            "Class distribution:",
        ]
        for class_name, count in dashboard_data.object_analytics.class_distribution.items():
            report_lines.append(f"  - {class_name}: {count}")
        report_lines.append("Material distribution:")
        for material_name, count in dashboard_data.object_analytics.material_distribution.items():
            report_lines.append(f"  - {material_name}: {count}")

        report_lines += [
            "",
            "HAZARD ANALYTICS",
            subseparator,
            f"Scene risk level: {dashboard_data.hazard_analytics.scene_risk_level or 'N/A'}",
            f"Hazard classification conflicts: "
            f"{dashboard_data.hazard_analytics.hazard_classification_conflict_count}",
            "MWKB hazard category distribution:",
        ]
        for category_name, count in dashboard_data.hazard_analytics.mwkb_hazard_category_distribution.items():
            report_lines.append(f"  - {category_name}: {count}")
        report_lines.append(
            f"Note: {dashboard_data.hazard_analytics.contamination_analysis_note}"
        )

        report_lines += [
            "",
            "TRUST ANALYTICS",
            subseparator,
            f"Average detection confidence: "
            f"{dashboard_data.trust_analytics.average_detection_confidence:.3f}",
        ]
        if dashboard_data.trust_analytics.average_uncertainty_score is not None:
            report_lines.append(
                f"Average uncertainty score: "
                f"{dashboard_data.trust_analytics.average_uncertainty_score:.3f} "
                f"({dashboard_data.trust_analytics.objects_with_uncertainty_data}/"
                f"{dashboard_data.trust_analytics.total_objects} objects)"
            )
        else:
            report_lines.append(
                "Uncertainty data: not available (Phase 4 was not run for this image)"
            )

        report_lines += [
            "",
            "ENVIRONMENTAL ANALYTICS",
            subseparator,
            f"Total carbon footprint: "
            f"{dashboard_data.environmental_analytics.total_carbon_footprint_kg_co2e:.3f} kg CO2e",
            f"Estimated carbon reduction / avoided emissions: "
            f"{dashboard_data.environmental_analytics.total_estimated_avoided_emissions_kg_co2e:.3f} kg CO2e",
            f"Average sustainability score: "
            f"{dashboard_data.environmental_analytics.average_sustainability_score:.3f}",
            "",
            "DECISION ANALYTICS",
            subseparator,
            f"Average decision confidence: "
            f"{dashboard_data.decision_analytics.average_decision_confidence:.3f}",
            f"Total disposal cost: {dashboard_data.decision_analytics.total_disposal_cost:.2f}",
            "Primary pathway distribution:",
        ]
        for pathway_name, count in dashboard_data.decision_analytics.primary_pathway_distribution.items():
            report_lines.append(f"  - {pathway_name}: {count}")

        report_lines += ["", separator]

        return "\n".join(report_lines)

    @staticmethod
    def export_to_text_file(dashboard_data: DashboardData, output_path: Path) -> None:
        """
        Export a formatted executive report to a text file.

        Args:
            dashboard_data: The dashboard data to report on.
            output_path: Destination file path.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        report_text = ExecutiveReportExporter.build_text_report(dashboard_data)
        output_path.write_text(report_text, encoding="utf-8")
        LOGGER.info("Exported executive report to '%s'.", output_path)


class DashboardCSVExporter:
    """Exports a combined, per-object master ledger CSV across all scenes."""

    @staticmethod
    def export_master_ledger_to_csv(
        dashboard_data_list: List[DashboardData], output_path: Path
    ) -> None:
        """
        Export one row per object, across every processed scene, spanning
        detection, hazard, trust, environmental, and decision fields.

        Args:
            dashboard_data_list: Dashboard data for every processed scene.
            output_path: Destination file path.
        """
        import csv

        output_path.parent.mkdir(parents=True, exist_ok=True)
        field_names = [
            "image_path", "class_id", "class_name", "detection_confidence",
            "mwkb_hazard_category", "mwkb_hazard_level", "phase2b_hazard_category",
            "hazard_classification_conflict", "trust_indicator", "uncertainty_score",
            "object_carbon_footprint_kg_co2e", "estimated_avoided_emissions_kg_co2e",
            "primary_recommended_pathway", "sustainability_score", "decision_confidence",
            "recycling_verdict", "mandated_treatment", "mandated_pathway",
            "disposal_cost_per_kg", "regulatory_category", "scene_risk_level",
        ]

        with output_path.open("w", newline="", encoding="utf-8") as file_handle:
            csv_writer = csv.DictWriter(file_handle, fieldnames=field_names)
            csv_writer.writeheader()

            for dashboard_data in dashboard_data_list:
                summary = dashboard_data.decision_summary
                image_path_string = str(summary.image_path) if summary.image_path else ""

                for record in summary.object_decisions:
                    csv_writer.writerow(
                        {
                            "image_path": image_path_string,
                            "class_id": record.class_id,
                            "class_name": record.class_name,
                            "detection_confidence": record.carbon_record.source_object.detection_confidence,
                            "mwkb_hazard_category": record.carbon_record.mwkb_record.hazard_category,
                            "mwkb_hazard_level": record.carbon_record.mwkb_record.hazard_level,
                            "phase2b_hazard_category": record.carbon_record.source_object.who_hazard_category,
                            "hazard_classification_conflict": record.carbon_record.hazard_classification_conflict,
                            "trust_indicator": record.carbon_record.trust_indicator,
                            "uncertainty_score": record.carbon_record.uncertainty_score,
                            "object_carbon_footprint_kg_co2e": record.carbon_record.object_carbon_footprint_kg_co2e,
                            "estimated_avoided_emissions_kg_co2e": record.carbon_record.estimated_avoided_emissions_kg_co2e,
                            "primary_recommended_pathway": record.primary_recommended_pathway.value,
                            "sustainability_score": record.sustainability_score,
                            "decision_confidence": record.decision_confidence,
                            "recycling_verdict": record.recycling_recommendation.verdict.value,
                            "mandated_treatment": record.disposal_recommendation.mandated_treatment,
                            "mandated_pathway": record.disposal_recommendation.mandated_pathway,
                            "disposal_cost_per_kg": record.carbon_record.mwkb_record.disposal_cost_per_kg,
                            "regulatory_category": record.carbon_record.mwkb_record.regulatory_category,
                            "scene_risk_level": summary.associated_scene_risk_level,
                        }
                    )

        LOGGER.info("Exported dashboard master ledger CSV to '%s'.", output_path)


# ======================================================================
# 14. PIPELINE CONTROLLER CLASS
# ======================================================================

class EcoHazNetDashboardEngine:
    """
    Public entry point for Phase 7, and EcoHazNet's final pipeline stage.
    There is no Phase 8 to hand an output contract to; this class's job
    is to compute display-ready analytics from Phase 6's
    `SceneDecisionSummary`, render them to the console, and export
    human-readable reports. It never reloads the MWKB, never recomputes
    carbon values, and never regenerates recommendations -- every number
    displayed traces back to a value already computed by an earlier
    phase and reachable through Phase 6's own output object graph.
    """

    def __init__(self, config: Optional[DashboardReportConfig] = None) -> None:
        """
        Args:
            config: Dashboard configuration. Defaults are used if omitted.
        """
        self._config = config or DashboardReportConfig()
        validate_dashboard_config(self._config)
        self._renderer = DashboardConsoleRenderer()
        self._detection_visualizer = DetectionVisualizer()

    def build_dashboard_data(self, decision_summary: SceneDecisionSummary) -> DashboardData:
        """
        Compute all dashboard panel data for one scene.

        Args:
            decision_summary: A Phase 6 scene decision summary. This is
                the ONLY input this method reads.

        Returns:
            A `DashboardData` instance.
        """
        object_analytics = ObjectAnalyticsEngine.compute(decision_summary)
        hazard_analytics = HazardAnalyticsEngine.compute(decision_summary)
        trust_analytics = TrustAnalyticsEngine.compute(decision_summary)
        environmental_analytics = EnvironmentalAnalyticsEngine.compute(decision_summary)
        decision_analytics = DecisionAnalyticsEngine.compute(decision_summary)

        executive_summary = ExecutiveSummaryEngine.compute(
            decision_summary,
            object_analytics,
            hazard_analytics,
            environmental_analytics,
            decision_analytics,
        )

        return DashboardData(
            decision_summary=decision_summary,
            object_analytics=object_analytics,
            hazard_analytics=hazard_analytics,
            trust_analytics=trust_analytics,
            environmental_analytics=environmental_analytics,
            decision_analytics=decision_analytics,
            executive_summary=executive_summary,
        )

    def build_dashboard_data_batch(
        self, decision_summaries: List[SceneDecisionSummary]
    ) -> List[DashboardData]:
        """
        Compute dashboard data for multiple scenes.

        Args:
            decision_summaries: Phase 6 scene decision summaries.

        Returns:
            A list of `DashboardData`, in the same order.
        """
        return [
            self.build_dashboard_data(decision_summary)
            for decision_summary in tqdm(decision_summaries, desc="Building dashboard analytics")
        ]

    def render(self, dashboard_data: DashboardData) -> None:
        """
        Render all dashboard panels for one scene to the console.

        Args:
            dashboard_data: The dashboard data to render.
        """
        self._renderer.render(dashboard_data)

    def visualize_detection(
        self, image: np.ndarray, decision_summary: SceneDecisionSummary
    ) -> np.ndarray:
        """
        Render the Detection panel image.

        Args:
            image: Original (H, W, 3) RGB image.
            decision_summary: A Phase 6 scene decision summary.

        Returns:
            An annotated (H, W, 3) RGB image.
        """
        return self._detection_visualizer.render(image, decision_summary)

    def export_reports(self, dashboard_data_list: List[DashboardData]) -> None:
        """
        Export human-readable reports for every processed scene, per this
        engine's configuration.

        Args:
            dashboard_data_list: Dashboard data for every processed scene.
        """
        self._config.output_directory.mkdir(parents=True, exist_ok=True)

        if self._config.export_text_report:
            for index, dashboard_data in enumerate(dashboard_data_list):
                image_path = dashboard_data.decision_summary.image_path
                file_stem = image_path.stem if image_path else f"scene_{index}"
                report_path = self._config.output_directory / f"executive_report_{file_stem}.txt"
                ExecutiveReportExporter.export_to_text_file(dashboard_data, report_path)

        if self._config.export_csv_ledger:
            DashboardCSVExporter.export_master_ledger_to_csv(
                dashboard_data_list,
                self._config.output_directory / DEFAULT_DASHBOARD_CSV_FILENAME,
            )


# ======================================================================
# 15. MAIN FUNCTION
# ======================================================================

def parse_command_line_arguments() -> argparse.Namespace:
    """Parse and return command-line arguments for standalone execution."""
    parser = argparse.ArgumentParser(
        description="Phase 7 - Dashboard, Visualization & Deployment for EcoHazNet."
    )
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--image", type=Path, default=None, help="Path to a single image."
    )
    source_group.add_argument(
        "--folder", type=Path, default=None, help="Path to a folder of images."
    )
    source_group.add_argument(
        "--webcam", type=int, default=None, metavar="INDEX",
        help="Webcam index for complete Phase 2A-6 realtime inference.",
    )
    source_group.add_argument(
        "--video", type=Path, default=None,
        help="Prerecorded video for complete Phase 2A-6 realtime inference.",
    )
    parser.add_argument(
        "--weights", type=Path, default=None,
        help="Path to a fine-tuned Phase 2A checkpoint.",
    )
    parser.add_argument(
        "--mwkb-path", type=Path, default=None,
        help="Explicit path to the MWKB spreadsheet, passed through to "
        "Phase 5 for this CLI demonstration only.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("ecohaznet_outputs"),
        help="Directory that the executive report(s) and master CSV "
        "ledger are written to.",
    )
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    parser.add_argument(
        "--device", type=str, default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="Realtime inference device preference.",
    )
    parser.add_argument("--camera-width", type=int, default=None)
    parser.add_argument("--camera-height", type=int, default=None)
    parser.add_argument("--camera-fps", type=float, default=None)
    parser.add_argument("--uncertainty-every", type=int, default=5)
    parser.add_argument("--environment-every", type=int, default=5)
    parser.add_argument("--decision-every", type=int, default=5)
    parser.add_argument("--uncertainty-passes", type=int, default=8)
    parser.add_argument("--history-length", type=int, default=300)
    parser.add_argument(
        "--snapshot-dir", type=Path, default=Path("runs/realtime/snapshots")
    )
    return parser.parse_args()


def main() -> None:
    """
    Standalone entry point: run Phases 2A-6 on a single image or a folder
    of images to produce Phase 6 decision summaries, then run Phase 7's
    dashboard on those summaries, render the console dashboard, and
    export the executive text report(s) and master CSV ledger.

    Note: the full Phase 2A-6 chain is imported here, inside `main()`,
    purely to produce the `SceneDecisionSummary` inputs this
    demonstration needs. Phase 7's actual dashboard logic (everything
    above this function) never imports any of it.
    """
    arguments = parse_command_line_arguments()
    configure_logging(arguments.log_level)

    LOGGER.info("Starting Phase 7 dashboard, visualization, and deployment.")

    if all(
        source is None
        for source in (
            arguments.image,
            arguments.folder,
            arguments.webcam,
            arguments.video,
        )
    ):
        LOGGER.error(
            "Provide one input source: --image, --folder, --webcam, or --video."
        )
        sys.exit(1)

    try:
        if arguments.webcam is not None or arguments.video is not None:
            from realtime_dashboard import (
                RealtimeDashboard,
                RealtimeDashboardConfig,
            )
            from realtime_inference import (
                CaptureSourceConfig,
                RealtimeInferencePipeline,
                RealtimePipelineConfig,
                RealtimeSessionRunner,
            )
            from session_summary import (
                SessionAccumulator,
                SessionSummaryGenerator,
            )

            device_preference = (
                ("cuda", "mps", "cpu")
                if arguments.device == "auto"
                else (arguments.device,)
            )
            realtime_pipeline = RealtimeInferencePipeline(
                RealtimePipelineConfig(
                    weights_path=arguments.weights,
                    mwkb_path=arguments.mwkb_path,
                    output_directory=arguments.output_dir,
                    device_preference=device_preference,
                    uncertainty_every=arguments.uncertainty_every,
                    environment_every=arguments.environment_every,
                    decision_every=arguments.decision_every,
                    uncertainty_passes=arguments.uncertainty_passes,
                )
            )
            realtime_dashboard = RealtimeDashboard(
                RealtimeDashboardConfig(
                    history_length=arguments.history_length,
                    snapshot_directory=arguments.snapshot_dir,
                )
            )
            source_config = CaptureSourceConfig(
                webcam_index=arguments.webcam,
                video_path=arguments.video,
                requested_width=arguments.camera_width,
                requested_height=arguments.camera_height,
                requested_fps=arguments.camera_fps,
            )
            input_source = (
                f"webcam:{arguments.webcam}"
                if arguments.webcam is not None
                else f"video:{arguments.video}"
            )
            session_accumulator = SessionAccumulator(
                input_source=input_source
            )
            session_result = RealtimeSessionRunner(
                realtime_pipeline,
                source_config,
                realtime_dashboard,
            ).run(frame_consumer=session_accumulator.update)
            session_summary = session_accumulator.finalize_realtime_session(
                session_result
            )
            summary_paths = SessionSummaryGenerator().export(
                session_summary
            )
            LOGGER.info(
                "Realtime deployment completed: %d frame(s), %.2f seconds.",
                session_result.frames_processed,
                session_result.duration_seconds,
            )
            LOGGER.info(
                "Session summary generated: PNG='%s', JSON='%s', CSV='%s'.",
                summary_paths["png"],
                summary_paths["json"],
                summary_paths["csv"],
            )
            return

        from perception_engine import (
            ModelConfig,
            PerceptionConfig,
            PerceptionEngine,
            resolve_class_names_from_phase_one,
        )
        from hazard_prediction import HazardPredictionBranch
        from prediction_output_pipeline import OutputPipelineConfig, PredictionOutputPipeline
        from spatial_relationship_analysis import SpatialRelationshipAnalysisEngine
        from contamination_modeling import ContaminationModelingEngine
        from scene_risk_assessment import SceneRiskAssessmentEngine
        from carbon_intelligence import CarbonIntelligenceConfig, CarbonIntelligenceEngine
        from circular_economy_decision import CircularEconomyDecisionEngine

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
        carbon_engine = CarbonIntelligenceEngine(
            CarbonIntelligenceConfig(mwkb_path_override=arguments.mwkb_path)
        )
        decision_engine = CircularEconomyDecisionEngine()
        dashboard_engine = EcoHazNetDashboardEngine(
            DashboardReportConfig(output_directory=arguments.output_dir)
        )

        if arguments.image is not None:
            image_paths = [arguments.image]
            perception_results = [perception_engine.run_on_image(arguments.image)]
        else:
            image_paths = sorted(
                path for path in arguments.folder.iterdir()
                if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
            )
            perception_results = perception_engine.run_on_folder(arguments.folder)

        hazard_results = hazard_branch.assess_batch(perception_results)
        frame_outputs = output_pipeline.standardize_batch(hazard_results)
        scene_graphs = spatial_engine.analyze_batch(frame_outputs)
        contamination_assessments = contamination_engine.assess_batch(scene_graphs)
        risk_assessments = scene_risk_engine.assess_batch(
            scene_graphs, contamination_assessments
        )

        carbon_summaries = [
            carbon_engine.enrich_frame(
                frame_output,
                associated_scene_risk_level=risk_assessment.scene_risk_level.value,
                knowledge_base_version=risk_assessment.knowledge_base_version,
            )
            for frame_output, risk_assessment in zip(frame_outputs, risk_assessments)
        ]

        decision_summaries = decision_engine.decide_batch(carbon_summaries)
        dashboard_data_list = dashboard_engine.build_dashboard_data_batch(decision_summaries)

        for image_path, decision_summary, dashboard_data in zip(
            image_paths, decision_summaries, dashboard_data_list
        ):
            if not verify_dashboard_data_integrity(dashboard_data):
                LOGGER.warning(
                    "Dashboard data integrity check failed for '%s'.",
                    dashboard_data.decision_summary.image_path,
                )
            dashboard_engine.render(dashboard_data)

        dashboard_engine.export_reports(dashboard_data_list)

        LOGGER.info("Phase 7 dashboard, visualization, and deployment completed successfully.")

    except FileNotFoundError as error:
        LOGGER.error("File location error: %s", error)
        sys.exit(1)
    except ImportError as error:
        LOGGER.error("Missing dependency: %s", error)
        sys.exit(1)
    except ValueError as error:
        LOGGER.error("Configuration or validation error: %s", error)
        sys.exit(1)
    except Exception as error:  # noqa: BLE001 - top-level safety net
        LOGGER.error("Unexpected error during dashboard processing: %s", error)
        sys.exit(1)


if __name__ == "__main__":
    main()
