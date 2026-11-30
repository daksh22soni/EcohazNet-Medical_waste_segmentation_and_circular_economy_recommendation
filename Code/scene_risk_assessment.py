"""
scene_risk_assessment.py

Phase 3C — Scene Risk Assessment
EcoHazNet: A YOLO-Based Intelligent Framework for Medical Waste Segmentation,
Hazard Assessment, Carbon Credit Estimation, and Sustainable Recycling
Decision Support.

Purpose
-------
This module integrates every prior Phase 3 output into a final scene-level
risk categorization:

    1. Spatial relationships (Phase 3A: `SpatialSceneGraph`).
    2. Contamination analysis (Phase 3B: `ContaminationAssessment`).
    3. Hazard categories (Phase 2B, carried through 3A's node data).
    4. Object density (object count relative to a configurable saturation
       point).
    5. Hazard interactions (hazard-to-hazard spatial edges and WHO
       segregation breaches).
    6. Scene composition (hazard category distribution, dominant category,
       high-severity object ratio).

Reuse, Not Reimplementation, of the WHO Hazard Knowledge Base
----------------------------------------------------------------
Phase 2B (`hazard_prediction.py`) already implements a modular, versioned,
updatable WHO Hazard Knowledge Base (`HazardKnowledgeBase`,
`WHOHazardCategory`, `HazardSeverity`), mapping all 38 dataset classes to
WHO healthcare waste hazard categories. This module does NOT reimplement
it. Doing so would create two competing sources of truth for hazard
categorization. Instead, this module consumes the hazard data that already
flows through Phase 3A's `SpatialSceneGraph` nodes (which trace back to
Phase 2B's knowledge base), using it as the foundation for scene-level risk
scoring, exactly as required -- via reuse rather than duplication.

Terminology Note
-----------------
Phase 2B's `HazardSeverity` (per-object/contamination severity) uses
Low/Moderate/High/Critical. This module defines a separate
`SceneRiskLevel` enum using Low/Medium/High/Critical for the final
scene-wide categorization, so the two tiers -- object-level severity and
scene-level risk -- are never confusable in code or output.

Rule-Based, Not Learned
-------------------------
No scene-level risk-labeled dataset (e.g., verified incident outcomes)
exists. This module implements a deterministic, multi-factor rule-based
scorer, not a trained classifier. All factor weights and thresholds are
documented engineering defaults, explicitly not empirically calibrated,
and fully configurable via `SceneRiskAssessmentConfig`.

Modularity for a Future Learned Model
----------------------------------------
`SceneRiskModelBase` is an abstract interface. `RuleBasedSceneRiskModel` is
the current, fully functional implementation. `LearnedSceneRiskModel` is an
intentionally unimplemented extension point for a future data-driven model,
once a scene risk-labeled dataset exists.

No Modifications to Prior Phases
----------------------------------
All six prior files are unchanged. This module only imports and composes
their public interfaces.

Usage
-----
Standalone:
    python scene_risk_assessment.py --image path/to/image.jpg
    python scene_risk_assessment.py --folder path/to/images/ --output-dir runs/

As a library (used by Phase 4):
    from scene_risk_assessment import SceneRiskAssessmentEngine

    engine = SceneRiskAssessmentEngine()
    risk_assessment = engine.assess(scene_graph, contamination_assessment)
"""

# ======================================================================
# 1. IMPORTS
# ======================================================================

from __future__ import annotations

# --- Python Standard Library ---
import argparse
import json
import logging
import sys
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

# --- Project Imports (Phase 1 through Phase 3B) ---
from dataset_verification import configure_logging
from perception_engine import ModelConfig, PerceptionConfig, PerceptionEngine, resolve_class_names_from_phase_one
from hazard_prediction import HazardPredictionBranch, HazardSeverity, WHOHazardCategory, SEVERITY_WEIGHT
from prediction_output_pipeline import OutputPipelineConfig, PredictionOutputPipeline
from spatial_relationship_analysis import (
    SceneGraphAnalytics,
    SpatialRelationshipAnalysisEngine,
    SpatialSceneGraph,
)
from contamination_modeling import (
    ContaminationAnalytics,
    ContaminationAssessment,
    ContaminationModelingEngine,
)


# ======================================================================
# 2. GLOBAL CONSTANTS
# ======================================================================

# Module-level logger.
LOGGER: logging.Logger = logging.getLogger("scene_risk_assessment")

# Default filename for scene risk assessment JSON export.
DEFAULT_SCENE_RISK_JSON_FILENAME: str = "scene_risk_assessments.json"


class SceneRiskLevel(str, Enum):
    """
    Final scene-wide risk categorization. Deliberately distinct from
    Phase 2B's `HazardSeverity` (which uses "Moderate") to keep
    object-level severity and scene-level risk unambiguous.
    """

    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"
    CRITICAL = "Critical"


# Numeric ordering for scene risk level, analogous to Phase 2B's
# SEVERITY_WEIGHT but kept separate to avoid conflating the two vocabularies.
SCENE_RISK_LEVEL_WEIGHT: Dict[SceneRiskLevel, int] = {
    SceneRiskLevel.LOW: 1,
    SceneRiskLevel.MEDIUM: 2,
    SceneRiskLevel.HIGH: 3,
    SceneRiskLevel.CRITICAL: 4,
}

# Default weight of each risk factor in the composite score. Must sum to
# 1.0. Documented engineering defaults, not empirically calibrated.
DEFAULT_RISK_FACTOR_WEIGHTS: Dict[str, float] = {
    "contamination": 0.35,
    "hazard_composition": 0.25,
    "density": 0.15,
    "interaction": 0.15,
    "connectivity": 0.10,
}

# Default ascending thresholds mapping a composite risk score to a
# categorical `SceneRiskLevel`. Documented engineering defaults.
DEFAULT_SCENE_RISK_THRESHOLDS: Tuple[Tuple[float, SceneRiskLevel], ...] = (
    (0.0, SceneRiskLevel.LOW),
    (0.35, SceneRiskLevel.MEDIUM),
    (0.55, SceneRiskLevel.HIGH),
    (0.75, SceneRiskLevel.CRITICAL),
)

# Default object count at which the density factor saturates to 1.0.
DEFAULT_DENSITY_SATURATION_OBJECT_COUNT: int = 15

# Human-readable descriptions for each risk factor, used when generating
# the natural-language risk explanation.
RISK_FACTOR_DESCRIPTIONS: Dict[str, str] = {
    "contamination": "contamination severity carried over from Phase 3B",
    "hazard_composition": "proportion of high/critical-severity objects present",
    "density": "overall object density in the scene",
    "interaction": "hazard-to-hazard interactions and WHO segregation breaches",
    "connectivity": "spatial connectivity between detected objects",
}

# Display colors for scene risk level, mirroring the palette used
# elsewhere in the project for visual consistency.
SCENE_RISK_DISPLAY_COLORS: Dict[str, Tuple[int, int, int]] = {
    SceneRiskLevel.LOW.value: (0, 200, 0),
    SceneRiskLevel.MEDIUM.value: (0, 165, 255),
    SceneRiskLevel.HIGH.value: (0, 69, 255),
    SceneRiskLevel.CRITICAL.value: (0, 0, 255),
}


# ======================================================================
# 3. CONFIGURATION
# ======================================================================

@dataclass(frozen=True)
class SceneRiskAssessmentConfig:
    """
    Configuration for rule-based scene risk assessment.

    Attributes:
        density_saturation_object_count: Object count at which the
            density factor reaches its maximum value of 1.0.
        factor_weights: Weight of each of the five risk factors
            ("contamination", "hazard_composition", "density",
            "interaction", "connectivity") in the composite score. Should
            sum to 1.0.
        risk_thresholds: Ascending (score, SceneRiskLevel) breakpoints
            used to categorize the composite risk score.
    """

    density_saturation_object_count: int = DEFAULT_DENSITY_SATURATION_OBJECT_COUNT
    factor_weights: Dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_RISK_FACTOR_WEIGHTS)
    )
    risk_thresholds: Tuple[Tuple[float, SceneRiskLevel], ...] = (
        DEFAULT_SCENE_RISK_THRESHOLDS
    )


# ----------------------------------------------------------------------
# Output Contract Dataclasses
# ----------------------------------------------------------------------
# These are the objects Phase 4 must depend on.
# ----------------------------------------------------------------------

@dataclass
class RiskFactorContribution:
    """
    A single risk factor's contribution to the composite scene risk score.

    Attributes:
        factor_name: Short identifier for this factor.
        raw_value: The factor's own value in [0, 1] before weighting.
        weight: The configured weight applied to this factor.
        weighted_contribution: `raw_value * weight`.
        description: Human-readable description of what this factor
            represents.
    """

    factor_name: str
    raw_value: float
    weight: float
    weighted_contribution: float
    description: str


@dataclass
class SceneCompositionSummary:
    """
    Summary of a scene's hazard category composition.

    Attributes:
        total_object_count: Number of detected objects in the scene.
        hazard_category_counts: WHO hazard category name -> object count.
        dominant_hazard_category: The most frequent WHO hazard category
            name, or None if the scene has no objects.
        dominant_hazard_category_ratio: Fraction of objects belonging to
            the dominant category.
        high_severity_object_ratio: Fraction of objects with High or
            Critical hazard severity.
    """

    total_object_count: int
    hazard_category_counts: Dict[str, int]
    dominant_hazard_category: Optional[str]
    dominant_hazard_category_ratio: float
    high_severity_object_ratio: float


@dataclass
class SceneRiskAssessment:
    """
    Phase 3C's standardized output for a single image. Phase 4
    (Trustworthy AI & Uncertainty Analysis) should consume this alongside
    Phase 3A's `SpatialSceneGraph` and Phase 3B's `ContaminationAssessment`.

    Attributes:
        image_path: Source image path, if any.
        image_width: Original image width in pixels.
        image_height: Original image height in pixels.
        scene_risk_level: The final categorical scene risk level.
        scene_risk_score: The composite numeric risk score in [0, 1] that
            produced `scene_risk_level`.
        factor_contributions: Breakdown of every risk factor's
            contribution to `scene_risk_score`.
        risk_explanation: Human-readable justification for the assigned
            risk level.
        scene_composition: Hazard category composition summary.
        knowledge_base_version: Passed through for end-to-end traceability.
    """

    image_path: Optional[Path]
    image_width: int
    image_height: int
    scene_risk_level: SceneRiskLevel
    scene_risk_score: float
    factor_contributions: List[RiskFactorContribution]
    risk_explanation: str
    scene_composition: SceneCompositionSummary
    knowledge_base_version: str


# ======================================================================
# 4. LOGGER INITIALIZATION
# ======================================================================
# Logging configuration is reused from Phase 1 (`configure_logging`) via
# the existing import chain, not duplicated here. See `main()`.
# ======================================================================


# ======================================================================
# 5. UTILITY FUNCTIONS
# ======================================================================

def classify_scene_risk_level(
    composite_score: float,
    risk_thresholds: Tuple[Tuple[float, SceneRiskLevel], ...],
) -> SceneRiskLevel:
    """
    Map a composite risk score to a categorical `SceneRiskLevel` using
    ascending thresholds.

    Args:
        composite_score: The numeric composite risk score to classify.
        risk_thresholds: Ascending (score, SceneRiskLevel) breakpoints,
            with the first entry's score expected to be 0.0.

    Returns:
        The highest `SceneRiskLevel` whose threshold does not exceed
        `composite_score`.
    """
    selected_level = risk_thresholds[0][1]
    for threshold_value, level in risk_thresholds:
        if composite_score >= threshold_value:
            selected_level = level
        else:
            break
    return selected_level


def validate_scene_risk_config(config: SceneRiskAssessmentConfig) -> bool:
    """
    Verify a `SceneRiskAssessmentConfig` is internally consistent.

    Args:
        config: The configuration to validate.

    Returns:
        True if every check passed; False otherwise (details are logged).
    """
    all_checks_passed = True

    required_factor_names = {
        "contamination", "hazard_composition", "density", "interaction", "connectivity"
    }
    missing_factor_names = required_factor_names - set(config.factor_weights.keys())
    if missing_factor_names:
        LOGGER.error(
            "Scene risk config is missing weight(s) for factor(s): %s",
            sorted(missing_factor_names),
        )
        all_checks_passed = False

    total_weight = sum(config.factor_weights.values())
    if abs(total_weight - 1.0) > 1e-6:
        LOGGER.warning(
            "Scene risk factor weights sum to %.4f, not 1.0. Scores may "
            "not stay within the expected [0, 1] range.",
            total_weight,
        )

    thresholds = config.risk_thresholds
    if not thresholds or thresholds[0][0] != 0.0:
        LOGGER.error("Scene risk thresholds must start at 0.0.")
        all_checks_passed = False

    for index in range(1, len(thresholds)):
        if thresholds[index][0] <= thresholds[index - 1][0]:
            LOGGER.error(
                "Scene risk thresholds must be strictly ascending; found "
                "a non-increasing step at index %d.",
                index,
            )
            all_checks_passed = False
            break

    return all_checks_passed


def generate_risk_explanation(
    scene_risk_level: SceneRiskLevel,
    factor_contributions: List[RiskFactorContribution],
    scene_composition: SceneCompositionSummary,
    hazard_hazard_edge_count: int,
    segregation_breach_count: int,
    hotspot_count: int,
) -> str:
    """
    Build a human-readable justification for a scene risk assessment.

    Args:
        scene_risk_level: The assigned scene risk level.
        factor_contributions: Every risk factor's contribution to the
            composite score.
        scene_composition: The scene's hazard category composition.
        hazard_hazard_edge_count: Number of spatial edges connecting two
            hazardous (non-General) objects.
        segregation_breach_count: Number of Phase 3B segregation breaches.
        hotspot_count: Number of Phase 3B contamination hotspot regions.

    Returns:
        A multi-sentence human-readable explanation string.
    """
    top_factors = sorted(
        factor_contributions, key=lambda factor: factor.weighted_contribution, reverse=True
    )[:2]
    top_factor_phrases = [
        f"{factor.description} ({factor.raw_value:.2f})" for factor in top_factors
    ]

    category_count = len(scene_composition.hazard_category_counts)
    category_word = "category" if category_count == 1 else "categories"
    dominance_phrase = (
        f", dominated by {scene_composition.dominant_hazard_category}"
        if scene_composition.dominant_hazard_category
        else ""
    )

    explanation_sentences = [
        f"Scene risk assessed as {scene_risk_level.value}.",
        f"Primary contributing factor(s): {', '.join(top_factor_phrases)}.",
        (
            f"Scene contains {scene_composition.total_object_count} object(s) "
            f"across {category_count} WHO hazard {category_word}{dominance_phrase}."
        ),
    ]

    if hazard_hazard_edge_count > 0:
        explanation_sentences.append(
            f"{hazard_hazard_edge_count} hazard-to-hazard spatial interaction(s) detected."
        )
    if segregation_breach_count > 0:
        explanation_sentences.append(
            f"{segregation_breach_count} WHO segregation breach(es) detected "
            "(hazardous waste in contact with or adjacent to general waste)."
        )
    if hotspot_count > 0:
        explanation_sentences.append(
            f"{hotspot_count} contamination hotspot region(s) identified."
        )

    return " ".join(explanation_sentences)


# ======================================================================
# 6. DATASET PROCESSING
# ======================================================================
# Not applicable. Hazard category data originates from Phase 2B's WHO
# Hazard Knowledge Base and is reused via Phase 3A's scene graph nodes,
# not reprocessed here. See this module's docstring for why a second
# knowledge base was not implemented.
# ======================================================================


# ======================================================================
# 7. CORE CLASSES
# ======================================================================

class SceneCompositionAnalyzer:
    """Computes a scene's hazard category composition from its scene graph."""

    @staticmethod
    def analyze(scene_graph: SpatialSceneGraph) -> SceneCompositionSummary:
        """
        Summarize the hazard category composition of a scene.

        Args:
            scene_graph: A Phase 3A spatial scene graph.

        Returns:
            A `SceneCompositionSummary`.
        """
        total_object_count = len(scene_graph.nodes)
        category_counts = Counter(
            node.who_hazard_category for node in scene_graph.nodes
        )

        dominant_category: Optional[str] = None
        dominant_ratio = 0.0
        if category_counts:
            dominant_category, dominant_count = category_counts.most_common(1)[0]
            dominant_ratio = (
                dominant_count / total_object_count if total_object_count > 0 else 0.0
            )

        high_severity_count = sum(
            1
            for node in scene_graph.nodes
            if HazardSeverity(node.hazard_severity)
            in (HazardSeverity.HIGH, HazardSeverity.CRITICAL)
        )
        high_severity_ratio = (
            high_severity_count / total_object_count if total_object_count > 0 else 0.0
        )

        return SceneCompositionSummary(
            total_object_count=total_object_count,
            hazard_category_counts=dict(category_counts),
            dominant_hazard_category=dominant_category,
            dominant_hazard_category_ratio=dominant_ratio,
            high_severity_object_ratio=high_severity_ratio,
        )


class SceneRiskModelBase(ABC):
    """
    Abstract interface for scene risk assessment, so the current
    rule-based scorer can be swapped for a future data-driven model once
    a scene risk-labeled dataset exists, without changing any caller code.
    """

    @abstractmethod
    def assess_scene(
        self,
        scene_graph: SpatialSceneGraph,
        contamination_assessment: ContaminationAssessment,
    ) -> SceneRiskAssessment:
        """
        Produce a full scene risk assessment.

        Args:
            scene_graph: A Phase 3A spatial scene graph.
            contamination_assessment: The corresponding Phase 3B
                contamination assessment.

        Returns:
            A `SceneRiskAssessment`.
        """
        raise NotImplementedError


class RuleBasedSceneRiskModel(SceneRiskModelBase):
    """
    Deterministic, multi-factor rule-based scene risk scorer. This is
    EcoHazNet's current, fully functional scene risk model. See this
    module's docstring for the specific factors and their rationale.
    """

    def __init__(self, config: Optional[SceneRiskAssessmentConfig] = None) -> None:
        """
        Args:
            config: Scene risk assessment configuration. Defaults are
                used if omitted.
        """
        self._config = config or SceneRiskAssessmentConfig()
        if not validate_scene_risk_config(self._config):
            LOGGER.warning(
                "Scene risk assessment configuration failed validation; "
                "proceeding, but results may be unreliable."
            )

    def assess_scene(
        self,
        scene_graph: SpatialSceneGraph,
        contamination_assessment: ContaminationAssessment,
    ) -> SceneRiskAssessment:
        """
        Produce a full scene risk assessment.

        Args:
            scene_graph: A Phase 3A spatial scene graph.
            contamination_assessment: The corresponding Phase 3B
                contamination assessment.

        Returns:
            A `SceneRiskAssessment`.
        """
        composition = SceneCompositionAnalyzer.analyze(scene_graph)
        total_object_count = composition.total_object_count
        total_edge_count = len(scene_graph.edges)

        contamination_component = self._normalize_severity_weight(
            contamination_assessment.scene_contamination_severity
        )

        hazard_composition_component = composition.high_severity_object_ratio

        density_component = (
            min(1.0, total_object_count / self._config.density_saturation_object_count)
            if self._config.density_saturation_object_count > 0
            else 0.0
        )

        hazard_hazard_edge_count = self._count_hazard_hazard_edges(scene_graph)
        segregation_breach_count = ContaminationAnalytics.count_segregation_breaches(
            contamination_assessment
        )
        interaction_component = (
            min(1.0, (hazard_hazard_edge_count + segregation_breach_count) / total_edge_count)
            if total_edge_count > 0
            else 0.0
        )

        average_node_degree = SceneGraphAnalytics.compute_average_node_degree(scene_graph)
        maximum_possible_degree = max(1, total_object_count - 1)
        connectivity_component = (
            min(1.0, average_node_degree / maximum_possible_degree)
            if total_object_count > 1
            else 0.0
        )

        raw_factor_values: Dict[str, float] = {
            "contamination": contamination_component,
            "hazard_composition": hazard_composition_component,
            "density": density_component,
            "interaction": interaction_component,
            "connectivity": connectivity_component,
        }

        factor_contributions: List[RiskFactorContribution] = []
        composite_score = 0.0
        for factor_name, raw_value in raw_factor_values.items():
            weight = self._config.factor_weights.get(factor_name, 0.0)
            weighted_contribution = raw_value * weight
            composite_score += weighted_contribution
            factor_contributions.append(
                RiskFactorContribution(
                    factor_name=factor_name,
                    raw_value=raw_value,
                    weight=weight,
                    weighted_contribution=weighted_contribution,
                    description=RISK_FACTOR_DESCRIPTIONS[factor_name],
                )
            )

        scene_risk_level = classify_scene_risk_level(
            composite_score, self._config.risk_thresholds
        )

        risk_explanation = generate_risk_explanation(
            scene_risk_level,
            factor_contributions,
            composition,
            hazard_hazard_edge_count,
            segregation_breach_count,
            len(contamination_assessment.hotspots),
        )

        return SceneRiskAssessment(
            image_path=scene_graph.image_path,
            image_width=scene_graph.image_width,
            image_height=scene_graph.image_height,
            scene_risk_level=scene_risk_level,
            scene_risk_score=composite_score,
            factor_contributions=factor_contributions,
            risk_explanation=risk_explanation,
            scene_composition=composition,
            knowledge_base_version=contamination_assessment.knowledge_base_version,
        )

    @staticmethod
    def _normalize_severity_weight(severity: HazardSeverity) -> float:
        """Normalize a Phase 2B severity weight (1-4) to [0, 1]."""
        maximum_severity_weight = max(SEVERITY_WEIGHT.values())
        return SEVERITY_WEIGHT[severity] / maximum_severity_weight

    @staticmethod
    def _count_hazard_hazard_edges(scene_graph: SpatialSceneGraph) -> int:
        """Count spatial edges connecting two non-General hazardous objects."""
        hazard_hazard_edge_count = 0
        for edge in scene_graph.edges:
            node_a = scene_graph.find_node(edge.source_node_id)
            node_b = scene_graph.find_node(edge.target_node_id)
            if (
                node_a.who_hazard_category != WHOHazardCategory.GENERAL_NON_HAZARDOUS.value
                and node_b.who_hazard_category != WHOHazardCategory.GENERAL_NON_HAZARDOUS.value
            ):
                hazard_hazard_edge_count += 1
        return hazard_hazard_edge_count


@dataclass(frozen=True)
class LearnedSceneRiskModelConfig:
    """
    Placeholder configuration for a future data-driven scene risk model.

    Attributes:
        checkpoint_path: Path to a trained scene risk model checkpoint.
    """

    checkpoint_path: Optional[Path] = None


class LearnedSceneRiskModel(SceneRiskModelBase):
    """
    Extension point for a future data-driven scene risk model, trained on
    real incident or outcome data linked to scene composition.

    Intentionally unimplemented: no scene risk-labeled dataset exists, and
    fabricating such labels is prohibited for this project. Once such a
    dataset exists, `assess_scene()` can be completed without changing
    `SceneRiskModelBase` or any Phase 4 code.
    """

    def __init__(self, model_config: LearnedSceneRiskModelConfig) -> None:
        """
        Args:
            model_config: Configuration for the future learned model.

        Raises:
            NotImplementedError: Always, until a scene risk-labeled
                dataset exists.
        """
        self._model_config = model_config
        raise NotImplementedError(
            "LearnedSceneRiskModel cannot be constructed yet: no scene "
            "risk-labeled dataset is available. Use "
            "RuleBasedSceneRiskModel instead."
        )

    def assess_scene(
        self,
        scene_graph: SpatialSceneGraph,
        contamination_assessment: ContaminationAssessment,
    ) -> SceneRiskAssessment:
        """
        Not implemented. See class docstring.

        Raises:
            NotImplementedError: Always, until a scene risk-labeled
                dataset exists.
        """
        raise NotImplementedError(
            "LearnedSceneRiskModel.assess_scene() is not implemented: no "
            "scene risk-labeled dataset is available."
        )


# ======================================================================
# 8. TRAINING FUNCTIONS
# ======================================================================
# Not applicable. See `LearnedSceneRiskModel`'s docstring: no scene
# risk-labeled dataset exists to train against.
# ======================================================================


# ======================================================================
# 9. VALIDATION FUNCTIONS
# ======================================================================
# `validate_scene_risk_config()` (Section 5) validates the rule engine's
# configuration. No statistical validation is performed, since no scene
# risk ground truth exists to validate against.
# ======================================================================


# ======================================================================
# 10. TESTING FUNCTIONS
# ======================================================================

def verify_scene_risk_assessment_integrity(
    scene_graph: SpatialSceneGraph,
    contamination_assessment: ContaminationAssessment,
    risk_assessment: SceneRiskAssessment,
) -> bool:
    """
    Run deterministic self-checks confirming a scene risk assessment is
    internally consistent with its source scene graph and contamination
    assessment. This is a pipeline correctness check, not a statistical
    accuracy metric.

    Args:
        scene_graph: The Phase 3A scene graph used as input.
        contamination_assessment: The Phase 3B contamination assessment
            used as input.
        risk_assessment: The scene risk assessment to verify.

    Returns:
        True if every check passed; False otherwise (details are logged).
    """
    all_checks_passed = True

    if not isinstance(risk_assessment.scene_risk_level, SceneRiskLevel):
        LOGGER.error("Invalid scene risk level type in risk assessment.")
        all_checks_passed = False

    if risk_assessment.scene_risk_score < 0.0:
        LOGGER.error(
            "Negative scene risk score: %.4f", risk_assessment.scene_risk_score
        )
        all_checks_passed = False

    if risk_assessment.scene_composition.total_object_count != len(scene_graph.nodes):
        LOGGER.error(
            "Scene composition object count (%d) does not match scene "
            "graph node count (%d).",
            risk_assessment.scene_composition.total_object_count,
            len(scene_graph.nodes),
        )
        all_checks_passed = False

    if not risk_assessment.risk_explanation.strip():
        LOGGER.error("Scene risk assessment has an empty risk explanation.")
        all_checks_passed = False

    for factor in risk_assessment.factor_contributions:
        if not (0.0 <= factor.raw_value <= 1.0 + 1e-6):
            LOGGER.error(
                "Risk factor '%s' raw value %.4f is outside the expected "
                "[0, 1] range.",
                factor.factor_name,
                factor.raw_value,
            )
            all_checks_passed = False

    if risk_assessment.knowledge_base_version != contamination_assessment.knowledge_base_version:
        LOGGER.error(
            "Knowledge base version mismatch between contamination "
            "assessment ('%s') and risk assessment ('%s').",
            contamination_assessment.knowledge_base_version,
            risk_assessment.knowledge_base_version,
        )
        all_checks_passed = False

    return all_checks_passed


# ======================================================================
# 11. INFERENCE FUNCTIONS
# ======================================================================
# Scene risk inference is performed by `RuleBasedSceneRiskModel.assess_scene()`
# (Section 7). No additional standalone inference functions are needed.
# ======================================================================


# ======================================================================
# 12. VISUALIZATION FUNCTIONS
# ======================================================================

class SceneRiskVisualizer:
    """Draws an overall scene risk banner and border onto an image."""

    def draw(self, image: np.ndarray, risk_assessment: SceneRiskAssessment) -> np.ndarray:
        """
        Render a colored border and risk label onto a copy of the
        original image.

        Args:
            image: Original (H, W, 3) RGB image.
            risk_assessment: The scene risk assessment to visualize.

        Returns:
            An annotated copy of the input image.
        """
        annotated_image = image.copy()
        image_height, image_width = annotated_image.shape[:2]

        color = SCENE_RISK_DISPLAY_COLORS.get(
            risk_assessment.scene_risk_level.value, (255, 255, 255)
        )

        cv2.rectangle(
            annotated_image, (0, 0), (image_width - 1, image_height - 1),
            color, thickness=6,
        )

        label_text = (
            f"Scene Risk: {risk_assessment.scene_risk_level.value} "
            f"(score={risk_assessment.scene_risk_score:.2f})"
        )
        cv2.putText(
            annotated_image, label_text, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, thickness=2,
        )

        return annotated_image


class SceneRiskSummaryPrinter:
    """Renders a `SceneRiskAssessment` as readable console output."""

    def __init__(self, use_rich: bool = True) -> None:
        """
        Args:
            use_rich: Whether to use the `rich` library for formatted
                tables. Falls back to plain logging if unavailable.
        """
        self._use_rich = use_rich and RICH_AVAILABLE
        self._console = Console() if self._use_rich else None

    def print_summary(self, risk_assessment: SceneRiskAssessment) -> None:
        """
        Print a scene risk assessment summary.

        Args:
            risk_assessment: The scene risk assessment to display.
        """
        if not self._use_rich:
            LOGGER.info(
                "Scene risk for '%s': level=%s score=%.3f explanation=%s",
                risk_assessment.image_path,
                risk_assessment.scene_risk_level.value,
                risk_assessment.scene_risk_score,
                risk_assessment.risk_explanation,
            )
            return

        overview_table = Table(title=f"Scene Risk Assessment: {risk_assessment.image_path}")
        overview_table.add_column("Metric")
        overview_table.add_column("Value", justify="right")
        overview_table.add_row("Scene Risk Level", risk_assessment.scene_risk_level.value)
        overview_table.add_row("Scene Risk Score", f"{risk_assessment.scene_risk_score:.3f}")
        overview_table.add_row(
            "Total Objects", str(risk_assessment.scene_composition.total_object_count)
        )
        overview_table.add_row(
            "Dominant Hazard Category",
            risk_assessment.scene_composition.dominant_hazard_category or "N/A",
        )
        self._console.print(overview_table)

        factor_table = Table(title="Risk Factor Breakdown")
        factor_table.add_column("Factor")
        factor_table.add_column("Raw Value", justify="right")
        factor_table.add_column("Weight", justify="right")
        factor_table.add_column("Contribution", justify="right")
        for factor in sorted(
            risk_assessment.factor_contributions,
            key=lambda item: item.weighted_contribution,
            reverse=True,
        ):
            factor_table.add_row(
                factor.factor_name,
                f"{factor.raw_value:.3f}",
                f"{factor.weight:.2f}",
                f"{factor.weighted_contribution:.3f}",
            )
        self._console.print(factor_table)

        self._console.print(f"[bold]Explanation:[/bold] {risk_assessment.risk_explanation}")


# ======================================================================
# 13. CHECKPOINT FUNCTIONS
# ======================================================================
# For this phase, "checkpoint" is repurposed as durable export of scene
# risk assessment data (JSON), since there is no trainable model state to
# persist.
# ======================================================================

class SceneRiskAssessmentExporter:
    """Exports `SceneRiskAssessment` objects for Phase 4 and reporting."""

    @staticmethod
    def to_serializable_dict(risk_assessment: SceneRiskAssessment) -> Dict[str, Any]:
        """
        Convert a `SceneRiskAssessment` into a JSON-serializable dict.

        Args:
            risk_assessment: The scene risk assessment to convert.

        Returns:
            A nested dictionary representation.
        """
        return {
            "image_path": (
                str(risk_assessment.image_path) if risk_assessment.image_path else None
            ),
            "image_width": risk_assessment.image_width,
            "image_height": risk_assessment.image_height,
            "knowledge_base_version": risk_assessment.knowledge_base_version,
            "scene_risk_level": risk_assessment.scene_risk_level.value,
            "scene_risk_score": risk_assessment.scene_risk_score,
            "risk_explanation": risk_assessment.risk_explanation,
            "factor_contributions": [
                {
                    "factor_name": factor.factor_name,
                    "raw_value": factor.raw_value,
                    "weight": factor.weight,
                    "weighted_contribution": factor.weighted_contribution,
                    "description": factor.description,
                }
                for factor in risk_assessment.factor_contributions
            ],
            "scene_composition": {
                "total_object_count": risk_assessment.scene_composition.total_object_count,
                "hazard_category_counts": risk_assessment.scene_composition.hazard_category_counts,
                "dominant_hazard_category": risk_assessment.scene_composition.dominant_hazard_category,
                "dominant_hazard_category_ratio": risk_assessment.scene_composition.dominant_hazard_category_ratio,
                "high_severity_object_ratio": risk_assessment.scene_composition.high_severity_object_ratio,
            },
        }

    @staticmethod
    def export_to_json(
        risk_assessments: List[SceneRiskAssessment], output_path: Path
    ) -> None:
        """
        Export multiple scene risk assessments to a JSON file.

        Args:
            risk_assessments: Scene risk assessments to export.
            output_path: Destination file path.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        serializable_assessments = [
            SceneRiskAssessmentExporter.to_serializable_dict(risk_assessment)
            for risk_assessment in risk_assessments
        ]

        with output_path.open("w", encoding="utf-8") as file_handle:
            json.dump(serializable_assessments, file_handle, indent=2)

        LOGGER.info(
            "Exported %d scene risk assessment(s) to '%s'.",
            len(risk_assessments),
            output_path,
        )


# ======================================================================
# 14. PIPELINE CONTROLLER CLASS
# ======================================================================

class SceneRiskAssessmentEngine:
    """
    Public entry point for Phase 3C. Phase 4 (Trustworthy AI & Uncertainty
    Analysis) should depend only on this class and the
    `SceneRiskAssessment` / `RiskFactorContribution` /
    `SceneCompositionSummary` output contract.
    """

    def __init__(
        self,
        model: Optional[SceneRiskModelBase] = None,
        config: Optional[SceneRiskAssessmentConfig] = None,
    ) -> None:
        """
        Args:
            model: Optional explicit scene risk model. Defaults to
                `RuleBasedSceneRiskModel` built from `config`.
            config: Configuration used to build the default model if
                `model` is not provided.
        """
        self._model = model or RuleBasedSceneRiskModel(config)
        self._visualizer = SceneRiskVisualizer()
        self._summary_printer = SceneRiskSummaryPrinter()

    @property
    def model(self) -> SceneRiskModelBase:
        """The scene risk model used by this engine."""
        return self._model

    def assess(
        self,
        scene_graph: SpatialSceneGraph,
        contamination_assessment: ContaminationAssessment,
    ) -> SceneRiskAssessment:
        """
        Produce a scene risk assessment for a single image.

        Args:
            scene_graph: A Phase 3A spatial scene graph.
            contamination_assessment: The corresponding Phase 3B
                contamination assessment.

        Returns:
            A `SceneRiskAssessment`.
        """
        return self._model.assess_scene(scene_graph, contamination_assessment)

    def assess_batch(
        self,
        scene_graphs: List[SpatialSceneGraph],
        contamination_assessments: List[ContaminationAssessment],
    ) -> List[SceneRiskAssessment]:
        """
        Produce scene risk assessments for multiple images.

        Args:
            scene_graphs: Phase 3A spatial scene graphs.
            contamination_assessments: Corresponding Phase 3B contamination
                assessments, in the same order.

        Returns:
            A list of `SceneRiskAssessment`, in the same order.
        """
        return [
            self.assess(scene_graph, contamination_assessment)
            for scene_graph, contamination_assessment in tqdm(
                list(zip(scene_graphs, contamination_assessments)),
                desc="Assessing scene risk",
            )
        ]

    def print_summary(self, risk_assessment: SceneRiskAssessment) -> None:
        """
        Print a scene risk assessment summary.

        Args:
            risk_assessment: The scene risk assessment to display.
        """
        self._summary_printer.print_summary(risk_assessment)

    def visualize(
        self, image: np.ndarray, risk_assessment: SceneRiskAssessment
    ) -> np.ndarray:
        """
        Produce an annotated copy of an image showing the overall scene
        risk level.

        Args:
            image: Original (H, W, 3) RGB image.
            risk_assessment: The scene risk assessment to visualize.

        Returns:
            An annotated (H, W, 3) RGB image.
        """
        return self._visualizer.draw(image, risk_assessment)


# ======================================================================
# 15. MAIN FUNCTION
# ======================================================================

def parse_command_line_arguments() -> argparse.Namespace:
    """Parse and return command-line arguments for standalone execution."""
    parser = argparse.ArgumentParser(
        description="Phase 3C - Scene Risk Assessment for EcoHazNet."
    )
    parser.add_argument("--image", type=Path, default=None, help="Path to a single image.")
    parser.add_argument("--folder", type=Path, default=None, help="Path to a folder of images.")
    parser.add_argument(
        "--weights", type=Path, default=None,
        help="Path to a fine-tuned Phase 2A checkpoint.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("ecohaznet_outputs"),
        help="Directory that the scene risk assessment JSON export is written to.",
    )
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


def main() -> None:
    """
    Standalone entry point: run Phases 2A-3B on a single image or a
    folder of images, assess scene risk, print summaries, and export
    scene risk assessment JSON.
    """
    arguments = parse_command_line_arguments()
    configure_logging(arguments.log_level)

    LOGGER.info("Starting Phase 3C scene risk assessment.")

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
        spatial_engine = SpatialRelationshipAnalysisEngine()
        contamination_engine = ContaminationModelingEngine()
        scene_risk_engine = SceneRiskAssessmentEngine()

        if arguments.image is not None:
            perception_results = [perception_engine.run_on_image(arguments.image)]
        else:
            perception_results = perception_engine.run_on_folder(arguments.folder)

        hazard_results = hazard_branch.assess_batch(perception_results)
        frame_outputs = output_pipeline.standardize_batch(hazard_results)
        scene_graphs = spatial_engine.analyze_batch(frame_outputs)
        contamination_assessments = contamination_engine.assess_batch(scene_graphs)
        risk_assessments = scene_risk_engine.assess_batch(
            scene_graphs, contamination_assessments
        )

        for scene_graph, contamination_assessment, risk_assessment in zip(
            scene_graphs, contamination_assessments, risk_assessments
        ):
            if not verify_scene_risk_assessment_integrity(
                scene_graph, contamination_assessment, risk_assessment
            ):
                LOGGER.warning(
                    "Scene risk assessment integrity check failed for '%s'.",
                    risk_assessment.image_path,
                )
            scene_risk_engine.print_summary(risk_assessment)

        SceneRiskAssessmentExporter.export_to_json(
            risk_assessments, arguments.output_dir / DEFAULT_SCENE_RISK_JSON_FILENAME
        )

        LOGGER.info("Phase 3C scene risk assessment completed successfully.")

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
        LOGGER.error("Unexpected error during scene risk assessment: %s", error)
        sys.exit(1)


if __name__ == "__main__":
    main()
