"""
contamination_modeling.py

Phase 3B — Contamination Modeling
EcoHazNet: A YOLO-Based Intelligent Framework for Medical Waste Segmentation,
Hazard Assessment, Carbon Credit Estimation, and Sustainable Recycling
Decision Support.

Purpose
-------
This module transforms Phase 3A's `SpatialSceneGraph` into a contamination
assessment for every detected object and the scene as a whole:

    1. Contamination propagation between spatially related objects.
    2. Per-object and per-region contamination density.
    3. Contamination hotspot detection (grid-region clustering).
    4. Object interaction influence (directional contamination transfer
       along each spatial relationship edge).
    5. Contamination severity, per object and per scene.

Rule-Based, Not Learned
-------------------------
The benchmark dataset has NO contamination-level ground truth. This module
therefore implements a deterministic, WHO-guideline-grounded rule engine,
not a trained classifier. The specific rules encoded are:

    - WHO segregation principle: mixing hazardous and non-hazardous waste
      at the point of generation contaminates the entire mixed batch.
      -> Physical contact/adjacency between a General Non-Hazardous object
         and any hazardous-category object is flagged as a segregation
         breach.
    - WHO risk-tiering: sharps/infectious/pathological/cytotoxic/
      radioactive waste carries the highest transmission and injury risk.
      -> Reuses Phase 2B's `SEVERITY_WEIGHT` (1-4) as intrinsic
         contamination potential.
    - Contact proximity drives transfer: direct contact transmits more
      contamination risk than mere co-presence.
      -> Reuses Phase 3A's discrete relationship classification
         (Overlapping/Adjacent/Nearby) as transfer-weight tiers, rather
         than recomputing continuous distance decay.
    - Clustering increases risk: concentrated hazardous objects in one
      area constitute a hotspot.
      -> Reuses Phase 3A's 3x3 grid regions for spatial aggregation.

All numeric weights and thresholds are documented engineering defaults,
explicitly not empirically calibrated, and fully configurable via
`ContaminationModelConfig`.

Modularity for a Future Learned Model
----------------------------------------
`ContaminationModelBase` is an abstract interface. `RuleBasedContamination
Model` is the current, fully functional implementation. `LearnedContamination
Model` is an intentionally unimplemented extension point (raises
`NotImplementedError`) for a future data-driven model, once a
contamination-labeled dataset exists.

Scope Boundary
--------------
`scene_contamination_severity` is a contamination-specific signal, not the
final scene risk level with explanation -- that remains Phase 3C's
responsibility, which will consume this module's output as one input.

No Modifications to Prior Phases
----------------------------------
`dataset_verification.py`, `perception_engine.py`, `hazard_prediction.py`,
`prediction_output_pipeline.py`, and `spatial_relationship_analysis.py` are
unchanged. This module only imports and composes their public interfaces.

Usage
-----
Standalone:
    python contamination_modeling.py --image path/to/image.jpg
    python contamination_modeling.py --folder path/to/images/ --output-dir runs/

As a library (used by Phase 3C):
    from contamination_modeling import ContaminationModelingEngine

    engine = ContaminationModelingEngine()
    assessment = engine.assess(scene_graph)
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
from collections import Counter, defaultdict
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

# --- Project Imports (Phase 1 through Phase 3A) ---
from dataset_verification import configure_logging
from perception_engine import ModelConfig, PerceptionConfig, PerceptionEngine, resolve_class_names_from_phase_one
from hazard_prediction import HazardPredictionBranch, HazardSeverity, SEVERITY_WEIGHT, WHOHazardCategory
from prediction_output_pipeline import OutputPipelineConfig, PredictionOutputPipeline
from spatial_relationship_analysis import (
    RelationshipType,
    SpatialRelationshipAnalysisEngine,
    SpatialRelationshipEdge,
    SpatialSceneGraph,
)


# ======================================================================
# 2. GLOBAL CONSTANTS
# ======================================================================

# Module-level logger.
LOGGER: logging.Logger = logging.getLogger("contamination_modeling")

# Default filename for contamination assessment JSON export.
DEFAULT_CONTAMINATION_JSON_FILENAME: str = "contamination_assessments.json"

# Default directional contamination transfer weight per relationship tier.
# Direct contact (Overlapping) transfers the most; mere co-presence
# (Nearby) transfers the least. These are documented engineering defaults,
# not empirically calibrated values.
DEFAULT_RELATIONSHIP_TRANSFER_WEIGHTS: Dict[RelationshipType, float] = {
    RelationshipType.OVERLAPPING: 1.0,
    RelationshipType.ADJACENT: 0.6,
    RelationshipType.NEARBY: 0.3,
}

# Default ascending thresholds mapping a numeric contamination load to a
# categorical severity. Also documented engineering defaults.
DEFAULT_CONTAMINATION_SEVERITY_THRESHOLDS: Tuple[Tuple[float, HazardSeverity], ...] = (
    (0.0, HazardSeverity.LOW),
    (2.0, HazardSeverity.MODERATE),
    (4.0, HazardSeverity.HIGH),
    (7.0, HazardSeverity.CRITICAL),
)

# Display colors for contamination severity, mirroring the palette used
# elsewhere in the project for visual consistency.
CONTAMINATION_SEVERITY_DISPLAY_COLORS: Dict[str, Tuple[int, int, int]] = {
    HazardSeverity.LOW.value: (0, 200, 0),
    HazardSeverity.MODERATE.value: (0, 165, 255),
    HazardSeverity.HIGH.value: (0, 69, 255),
    HazardSeverity.CRITICAL.value: (0, 0, 255),
}


# ======================================================================
# 3. CONFIGURATION
# ======================================================================

@dataclass(frozen=True)
class ContaminationModelConfig:
    """
    Configuration for rule-based contamination modeling.

    Attributes:
        relationship_transfer_weights: Directional contamination transfer
            weight per Phase 3A relationship tier.
        hotspot_threshold_multiplier: A grid region is flagged as a
            hotspot if its total contamination load exceeds the scene's
            mean region load multiplied by this value.
        severity_thresholds: Ascending (score, HazardSeverity) breakpoints
            used to categorize numeric contamination loads.
    """

    relationship_transfer_weights: Dict[RelationshipType, float] = field(
        default_factory=lambda: dict(DEFAULT_RELATIONSHIP_TRANSFER_WEIGHTS)
    )
    hotspot_threshold_multiplier: float = 1.5
    severity_thresholds: Tuple[Tuple[float, HazardSeverity], ...] = (
        DEFAULT_CONTAMINATION_SEVERITY_THRESHOLDS
    )


# ----------------------------------------------------------------------
# Output Contract Dataclasses
# ----------------------------------------------------------------------
# These are the objects Phase 3C must depend on.
# ----------------------------------------------------------------------

@dataclass
class ContaminationInteractionEdge:
    """
    Wraps a Phase 3A `SpatialRelationshipEdge` with directional
    contamination influence values, without modifying Phase 3A's contract.

    Attributes:
        spatial_edge: The underlying Phase 3A spatial relationship edge.
        influence_source_to_target: Contamination influence flowing from
            the source node onto the target node.
        influence_target_to_source: Contamination influence flowing from
            the target node onto the source node.
        is_segregation_breach: True if this relationship represents a WHO
            segregation breach (hazardous waste in contact with or
            adjacent to general non-hazardous waste).
    """

    spatial_edge: SpatialRelationshipEdge
    influence_source_to_target: float
    influence_target_to_source: float
    is_segregation_breach: bool

    @property
    def source_node_id(self) -> int:
        """Pass-through to the underlying edge's source node ID."""
        return self.spatial_edge.source_node_id

    @property
    def target_node_id(self) -> int:
        """Pass-through to the underlying edge's target node ID."""
        return self.spatial_edge.target_node_id

    @property
    def relationship_type(self) -> RelationshipType:
        """Pass-through to the underlying edge's relationship type."""
        return self.spatial_edge.relationship_type


@dataclass
class NodeContaminationProfile:
    """
    Contamination assessment for a single scene graph node.

    Attributes:
        node_id: The Phase 3A node ID this profile describes.
        intrinsic_severity_weight: The object's own WHO severity weight
            (1-4), independent of its neighbors.
        received_contamination_influence: Total contamination influence
            received from all spatially related neighbors.
        total_contamination_load: `intrinsic_severity_weight` plus
            `received_contamination_influence`.
        contamination_severity: Categorical severity derived from
            `total_contamination_load`.
    """

    node_id: int
    intrinsic_severity_weight: int
    received_contamination_influence: float
    total_contamination_load: float
    contamination_severity: HazardSeverity


@dataclass
class ContaminationHotspot:
    """
    A grid region flagged as a contamination concentration point.

    Attributes:
        grid_region: The Phase 3A grid region this hotspot covers.
        object_count: Number of objects located in this region.
        total_contamination_load: Sum of contamination load across every
            object in this region.
        contributing_node_ids: Node IDs located in this region.
    """

    grid_region: object  # Phase 3A GridRegion; typed loosely to avoid a
    # hard import-time dependency on the exact enum type here.
    object_count: int
    total_contamination_load: float
    contributing_node_ids: List[int]


@dataclass
class ContaminationAssessment:
    """
    Phase 3B's standardized output for a single image. Phase 3C should
    consume this, alongside Phase 3A's `SpatialSceneGraph`.

    Attributes:
        image_path: Source image path, if any.
        image_width: Original image width in pixels.
        image_height: Original image height in pixels.
        node_profiles: Contamination profile for every scene graph node.
        interaction_edges: Contamination-annotated version of every
            Phase 3A spatial relationship edge.
        hotspots: Grid regions flagged as contamination concentration
            points, sorted by total contamination load descending.
        hazardous_object_ratio: Fraction of objects in the scene that are
            not classified General Non-Hazardous.
        average_contamination_load: Mean `total_contamination_load`
            across all nodes in the scene.
        scene_contamination_severity: Categorical severity derived from
            the single highest node contamination load in the scene
            (a worst-case-driven signal, not an average-driven one).
        knowledge_base_version: Passed through for end-to-end traceability.
    """

    image_path: Optional[Path]
    image_width: int
    image_height: int
    node_profiles: List[NodeContaminationProfile]
    interaction_edges: List[ContaminationInteractionEdge]
    hotspots: List[ContaminationHotspot]
    hazardous_object_ratio: float
    average_contamination_load: float
    scene_contamination_severity: HazardSeverity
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

def detect_segregation_breach(
    category_a: str, category_b: str, relationship_type: RelationshipType
) -> bool:
    """
    Determine whether a spatial relationship represents a WHO segregation
    breach: physical contact or close adjacency between General
    Non-Hazardous waste and any hazardous waste category. WHO guidance
    treats mixing hazardous and non-hazardous waste at the point of
    segregation as contaminating the entire mixed batch.

    Args:
        category_a: WHO hazard category of the first object.
        category_b: WHO hazard category of the second object.
        relationship_type: The Phase 3A relationship classification
            between the two objects.

    Returns:
        True if this relationship represents a segregation breach.
    """
    if relationship_type == RelationshipType.NEARBY:
        return False

    categories = {category_a, category_b}
    return (
        WHOHazardCategory.GENERAL_NON_HAZARDOUS.value in categories
        and len(categories) > 1
    )


def classify_contamination_severity(
    contamination_load: float,
    severity_thresholds: Tuple[Tuple[float, HazardSeverity], ...],
) -> HazardSeverity:
    """
    Map a numeric contamination load to a categorical severity using
    ascending thresholds.

    Args:
        contamination_load: The numeric contamination load to classify.
        severity_thresholds: Ascending (score, HazardSeverity) breakpoints,
            with the first entry's score expected to be 0.0.

    Returns:
        The highest `HazardSeverity` whose threshold does not exceed
        `contamination_load`.
    """
    selected_severity = severity_thresholds[0][1]
    for threshold_value, severity in severity_thresholds:
        if contamination_load >= threshold_value:
            selected_severity = severity
        else:
            break
    return selected_severity


def validate_contamination_model_config(config: ContaminationModelConfig) -> bool:
    """
    Verify a `ContaminationModelConfig` is internally consistent.

    Args:
        config: The configuration to validate.

    Returns:
        True if every check passed; False otherwise (details are logged).
    """
    all_checks_passed = True

    for relationship_type in RelationshipType:
        if relationship_type not in config.relationship_transfer_weights:
            LOGGER.error(
                "Contamination model config is missing a transfer weight "
                "for relationship type '%s'.",
                relationship_type.value,
            )
            all_checks_passed = False

    thresholds = config.severity_thresholds
    if not thresholds or thresholds[0][0] != 0.0:
        LOGGER.error("Contamination severity thresholds must start at 0.0.")
        all_checks_passed = False

    for index in range(1, len(thresholds)):
        if thresholds[index][0] <= thresholds[index - 1][0]:
            LOGGER.error(
                "Contamination severity thresholds must be strictly "
                "ascending; found a non-increasing step at index %d.",
                index,
            )
            all_checks_passed = False
            break

    return all_checks_passed


# ======================================================================
# 6. DATASET PROCESSING
# ======================================================================
# Not applicable. Dataset ownership remains with Phase 1; this phase only
# transforms already-computed Phase 3A scene graphs.
# ======================================================================


# ======================================================================
# 7. CORE CLASSES
# ======================================================================

class ContaminationModelBase(ABC):
    """
    Abstract interface for contamination modeling, so the current
    rule-based engine can be swapped for a future data-driven model
    (e.g., a graph neural network) once a contamination-labeled dataset
    exists, without changing any caller code.
    """

    @abstractmethod
    def assess_scene(self, scene_graph: SpatialSceneGraph) -> ContaminationAssessment:
        """
        Produce a full contamination assessment for one scene graph.

        Args:
            scene_graph: A Phase 3A spatial scene graph.

        Returns:
            A `ContaminationAssessment`.
        """
        raise NotImplementedError


class RuleBasedContaminationModel(ContaminationModelBase):
    """
    Deterministic, WHO-guideline-grounded contamination model. This is
    EcoHazNet's current, fully functional contamination model. See this
    module's docstring for the specific rules encoded.
    """

    def __init__(self, config: Optional[ContaminationModelConfig] = None) -> None:
        """
        Args:
            config: Contamination modeling configuration. Defaults are
                used if omitted.
        """
        self._config = config or ContaminationModelConfig()
        if not validate_contamination_model_config(self._config):
            LOGGER.warning(
                "Contamination model configuration failed validation; "
                "proceeding, but results may be unreliable."
            )

    def assess_scene(self, scene_graph: SpatialSceneGraph) -> ContaminationAssessment:
        """
        Produce a full contamination assessment for one scene graph.

        Args:
            scene_graph: A Phase 3A spatial scene graph.

        Returns:
            A `ContaminationAssessment`.
        """
        interaction_edges = self._compute_interaction_edges(scene_graph)
        node_profiles = self._compute_node_profiles(scene_graph, interaction_edges)
        hotspots = self._detect_hotspots(scene_graph, node_profiles)

        total_object_count = len(scene_graph.nodes)
        hazardous_object_count = sum(
            1
            for node in scene_graph.nodes
            if node.who_hazard_category != WHOHazardCategory.GENERAL_NON_HAZARDOUS.value
        )
        hazardous_object_ratio = (
            hazardous_object_count / total_object_count if total_object_count > 0 else 0.0
        )

        average_contamination_load = (
            sum(profile.total_contamination_load for profile in node_profiles)
            / total_object_count
            if total_object_count > 0
            else 0.0
        )

        maximum_contamination_load = max(
            (profile.total_contamination_load for profile in node_profiles), default=0.0
        )
        scene_contamination_severity = classify_contamination_severity(
            maximum_contamination_load, self._config.severity_thresholds
        )

        return ContaminationAssessment(
            image_path=scene_graph.image_path,
            image_width=scene_graph.image_width,
            image_height=scene_graph.image_height,
            node_profiles=node_profiles,
            interaction_edges=interaction_edges,
            hotspots=hotspots,
            hazardous_object_ratio=hazardous_object_ratio,
            average_contamination_load=average_contamination_load,
            scene_contamination_severity=scene_contamination_severity,
            knowledge_base_version=scene_graph.knowledge_base_version,
        )

    def _compute_interaction_edges(
        self, scene_graph: SpatialSceneGraph
    ) -> List[ContaminationInteractionEdge]:
        """Annotate every Phase 3A spatial edge with contamination influence."""
        interaction_edges: List[ContaminationInteractionEdge] = []

        for spatial_edge in scene_graph.edges:
            node_a = scene_graph.find_node(spatial_edge.source_node_id)
            node_b = scene_graph.find_node(spatial_edge.target_node_id)

            transfer_weight = self._config.relationship_transfer_weights.get(
                spatial_edge.relationship_type
            )
            if transfer_weight is None:
                LOGGER.warning(
                    "No transfer weight configured for relationship type "
                    "'%s'; defaulting to 0.0.",
                    spatial_edge.relationship_type.value,
                )
                transfer_weight = 0.0

            severity_weight_a = SEVERITY_WEIGHT[HazardSeverity(node_a.hazard_severity)]
            severity_weight_b = SEVERITY_WEIGHT[HazardSeverity(node_b.hazard_severity)]

            influence_a_to_b = severity_weight_a * transfer_weight
            influence_b_to_a = severity_weight_b * transfer_weight

            is_breach = detect_segregation_breach(
                node_a.who_hazard_category,
                node_b.who_hazard_category,
                spatial_edge.relationship_type,
            )

            interaction_edges.append(
                ContaminationInteractionEdge(
                    spatial_edge=spatial_edge,
                    influence_source_to_target=influence_a_to_b,
                    influence_target_to_source=influence_b_to_a,
                    is_segregation_breach=is_breach,
                )
            )

        return interaction_edges

    def _compute_node_profiles(
        self,
        scene_graph: SpatialSceneGraph,
        interaction_edges: List[ContaminationInteractionEdge],
    ) -> List[NodeContaminationProfile]:
        """Compute each node's intrinsic and received contamination load."""
        received_influence: Dict[int, float] = defaultdict(float)

        for edge in interaction_edges:
            received_influence[edge.target_node_id] += edge.influence_source_to_target
            received_influence[edge.source_node_id] += edge.influence_target_to_source

        node_profiles: List[NodeContaminationProfile] = []
        for node in scene_graph.nodes:
            intrinsic_weight = SEVERITY_WEIGHT[HazardSeverity(node.hazard_severity)]
            received = received_influence.get(node.node_id, 0.0)
            total_load = intrinsic_weight + received

            node_profiles.append(
                NodeContaminationProfile(
                    node_id=node.node_id,
                    intrinsic_severity_weight=intrinsic_weight,
                    received_contamination_influence=received,
                    total_contamination_load=total_load,
                    contamination_severity=classify_contamination_severity(
                        total_load, self._config.severity_thresholds
                    ),
                )
            )

        return node_profiles

    def _detect_hotspots(
        self,
        scene_graph: SpatialSceneGraph,
        node_profiles: List[NodeContaminationProfile],
    ) -> List[ContaminationHotspot]:
        """Aggregate contamination load by grid region and flag hotspots."""
        load_by_node_id = {
            profile.node_id: profile.total_contamination_load for profile in node_profiles
        }

        region_total_load: Dict[object, float] = defaultdict(float)
        region_object_count: Dict[object, int] = defaultdict(int)
        region_node_ids: Dict[object, List[int]] = defaultdict(list)

        for node in scene_graph.nodes:
            region_total_load[node.grid_region] += load_by_node_id.get(node.node_id, 0.0)
            region_object_count[node.grid_region] += 1
            region_node_ids[node.grid_region].append(node.node_id)

        if not region_total_load:
            return []

        mean_region_load = sum(region_total_load.values()) / len(region_total_load)
        hotspot_threshold = mean_region_load * self._config.hotspot_threshold_multiplier

        hotspots = [
            ContaminationHotspot(
                grid_region=region,
                object_count=region_object_count[region],
                total_contamination_load=total_load,
                contributing_node_ids=sorted(region_node_ids[region]),
            )
            for region, total_load in region_total_load.items()
            if total_load > 0.0 and total_load >= hotspot_threshold
        ]

        return sorted(hotspots, key=lambda hotspot: hotspot.total_contamination_load, reverse=True)


@dataclass(frozen=True)
class LearnedContaminationModelConfig:
    """
    Placeholder configuration for a future data-driven contamination model.

    Attributes:
        checkpoint_path: Path to a trained contamination model checkpoint.
    """

    checkpoint_path: Optional[Path] = None


class LearnedContaminationModel(ContaminationModelBase):
    """
    Extension point for a future data-driven contamination model (for
    example, a graph neural network operating directly on Phase 3A scene
    graphs).

    Intentionally unimplemented: no contamination-labeled dataset exists,
    and fabricating labels or training against nonexistent ones is
    prohibited for this project. Once such a dataset exists, `assess_scene()`
    can be completed without changing `ContaminationModelBase` or any
    Phase 3C code.
    """

    def __init__(self, model_config: LearnedContaminationModelConfig) -> None:
        """
        Args:
            model_config: Configuration for the future learned model.

        Raises:
            NotImplementedError: Always, until a contamination-labeled
                dataset exists.
        """
        self._model_config = model_config
        raise NotImplementedError(
            "LearnedContaminationModel cannot be constructed yet: no "
            "contamination-labeled dataset is available. Use "
            "RuleBasedContaminationModel instead."
        )

    def assess_scene(self, scene_graph: SpatialSceneGraph) -> ContaminationAssessment:
        """
        Not implemented. See class docstring.

        Raises:
            NotImplementedError: Always, until a contamination-labeled
                dataset exists.
        """
        raise NotImplementedError(
            "LearnedContaminationModel.assess_scene() is not implemented: "
            "no contamination-labeled dataset is available."
        )


# ======================================================================
# 8. TRAINING FUNCTIONS
# ======================================================================
# Not applicable. See `LearnedContaminationModel`'s docstring: no
# contamination-labeled dataset exists to train against.
# ======================================================================


# ======================================================================
# 9. VALIDATION FUNCTIONS
# ======================================================================
# `validate_contamination_model_config()` (Section 5) validates the rule
# engine's configuration. No statistical validation is performed, since
# no contamination ground truth exists to validate against.
# ======================================================================


# ======================================================================
# 10. TESTING FUNCTIONS
# ======================================================================

def verify_contamination_assessment_integrity(
    scene_graph: SpatialSceneGraph, assessment: ContaminationAssessment
) -> bool:
    """
    Run deterministic self-checks confirming a contamination assessment is
    internally consistent with its source scene graph. This is a pipeline
    correctness check, not a statistical accuracy metric.

    Args:
        scene_graph: The Phase 3A scene graph the assessment was built from.
        assessment: The contamination assessment to verify.

    Returns:
        True if every check passed; False otherwise (details are logged).
    """
    all_checks_passed = True

    if len(assessment.node_profiles) != len(scene_graph.nodes):
        LOGGER.error(
            "Contamination assessment mismatch: %d node profile(s) for "
            "%d scene graph node(s).",
            len(assessment.node_profiles),
            len(scene_graph.nodes),
        )
        all_checks_passed = False

    if len(assessment.interaction_edges) != len(scene_graph.edges):
        LOGGER.error(
            "Contamination assessment mismatch: %d interaction edge(s) "
            "for %d scene graph edge(s).",
            len(assessment.interaction_edges),
            len(scene_graph.edges),
        )
        all_checks_passed = False

    if not (0.0 <= assessment.hazardous_object_ratio <= 1.0):
        LOGGER.error(
            "Hazardous object ratio out of range: %.4f",
            assessment.hazardous_object_ratio,
        )
        all_checks_passed = False

    for profile in assessment.node_profiles:
        if profile.total_contamination_load < 0.0:
            LOGGER.error(
                "Negative contamination load for node %d.", profile.node_id
            )
            all_checks_passed = False
        if not isinstance(profile.contamination_severity, HazardSeverity):
            LOGGER.error(
                "Invalid contamination severity type for node %d.",
                profile.node_id,
            )
            all_checks_passed = False

    return all_checks_passed


# ======================================================================
# 11. INFERENCE FUNCTIONS
# ======================================================================

class ContaminationAnalytics:
    """Read-only structural analytics over a `ContaminationAssessment`."""

    @staticmethod
    def compute_severity_distribution(assessment: ContaminationAssessment) -> Counter:
        """
        Count how many nodes fall into each contamination severity tier.

        Args:
            assessment: The contamination assessment to analyze.

        Returns:
            A `Counter` keyed by `HazardSeverity` value.
        """
        return Counter(
            profile.contamination_severity.value for profile in assessment.node_profiles
        )

    @staticmethod
    def count_segregation_breaches(assessment: ContaminationAssessment) -> int:
        """
        Count how many interaction edges represent a segregation breach.

        Args:
            assessment: The contamination assessment to analyze.

        Returns:
            The number of segregation breach edges.
        """
        return sum(1 for edge in assessment.interaction_edges if edge.is_segregation_breach)


# ======================================================================
# 12. VISUALIZATION FUNCTIONS
# ======================================================================

class ContaminationVisualizer:
    """Draws per-object contamination load and severity onto an image."""

    def draw(
        self,
        image: np.ndarray,
        scene_graph: SpatialSceneGraph,
        assessment: ContaminationAssessment,
    ) -> np.ndarray:
        """
        Render every node's contamination load and severity onto a copy
        of the original image.

        Args:
            image: Original (H, W, 3) RGB image.
            scene_graph: The Phase 3A scene graph the assessment was
                built from.
            assessment: The contamination assessment to visualize.

        Returns:
            An annotated copy of the input image.
        """
        annotated_image = image.copy()
        profile_by_node_id = {
            profile.node_id: profile for profile in assessment.node_profiles
        }

        for node in scene_graph.nodes:
            profile = profile_by_node_id.get(node.node_id)
            if profile is None:
                continue

            x_min, y_min, x_max, y_max = [
                int(round(value)) for value in node.object_record.bounding_box_xyxy
            ]
            color = CONTAMINATION_SEVERITY_DISPLAY_COLORS.get(
                profile.contamination_severity.value, (255, 255, 255)
            )

            cv2.rectangle(
                annotated_image, (x_min, y_min), (x_max, y_max), color, thickness=2
            )

            label_text = (
                f"load={profile.total_contamination_load:.1f} "
                f"[{profile.contamination_severity.value}]"
            )
            cv2.putText(
                annotated_image, label_text, (x_min, max(y_min - 8, 0)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, thickness=1,
            )

        return annotated_image


class ContaminationSummaryPrinter:
    """Renders a `ContaminationAssessment` as readable console output."""

    def __init__(self, use_rich: bool = True) -> None:
        """
        Args:
            use_rich: Whether to use the `rich` library for formatted
                tables. Falls back to plain logging if unavailable.
        """
        self._use_rich = use_rich and RICH_AVAILABLE
        self._console = Console() if self._use_rich else None

    def print_summary(self, assessment: ContaminationAssessment) -> None:
        """
        Print a contamination assessment summary.

        Args:
            assessment: The contamination assessment to display.
        """
        severity_distribution = ContaminationAnalytics.compute_severity_distribution(
            assessment
        )
        breach_count = ContaminationAnalytics.count_segregation_breaches(assessment)

        if not self._use_rich:
            LOGGER.info(
                "Contamination assessment for '%s': scene_severity=%s "
                "avg_load=%.2f hazardous_ratio=%.2f hotspots=%d "
                "segregation_breaches=%d severity_distribution=%s",
                assessment.image_path,
                assessment.scene_contamination_severity.value,
                assessment.average_contamination_load,
                assessment.hazardous_object_ratio,
                len(assessment.hotspots),
                breach_count,
                dict(severity_distribution),
            )
            return

        table = Table(title=f"Contamination Assessment: {assessment.image_path}")
        table.add_column("Metric")
        table.add_column("Value", justify="right")
        table.add_row(
            "Scene Contamination Severity",
            assessment.scene_contamination_severity.value,
        )
        table.add_row(
            "Average Contamination Load", f"{assessment.average_contamination_load:.2f}"
        )
        table.add_row("Hazardous Object Ratio", f"{assessment.hazardous_object_ratio:.2f}")
        table.add_row("Hotspot Regions", str(len(assessment.hotspots)))
        table.add_row("Segregation Breaches", str(breach_count))
        for severity_name, count in severity_distribution.most_common():
            table.add_row(f"  {severity_name} Objects", str(count))
        self._console.print(table)

        if assessment.hotspots:
            hotspot_table = Table(title="Contamination Hotspots")
            hotspot_table.add_column("Region")
            hotspot_table.add_column("Objects", justify="right")
            hotspot_table.add_column("Total Load", justify="right")
            for hotspot in assessment.hotspots:
                hotspot_table.add_row(
                    str(hotspot.grid_region),
                    str(hotspot.object_count),
                    f"{hotspot.total_contamination_load:.2f}",
                )
            self._console.print(hotspot_table)


# ======================================================================
# 13. CHECKPOINT FUNCTIONS
# ======================================================================
# For this phase, "checkpoint" is repurposed as durable export of
# contamination assessment data (JSON), since there is no trainable model
# state to persist.
# ======================================================================

class ContaminationAssessmentExporter:
    """Exports `ContaminationAssessment` objects for Phase 3C and reporting."""

    @staticmethod
    def to_serializable_dict(assessment: ContaminationAssessment) -> Dict[str, Any]:
        """
        Convert a `ContaminationAssessment` into a JSON-serializable dict.

        Args:
            assessment: The contamination assessment to convert.

        Returns:
            A nested dictionary representation.
        """
        return {
            "image_path": str(assessment.image_path) if assessment.image_path else None,
            "image_width": assessment.image_width,
            "image_height": assessment.image_height,
            "knowledge_base_version": assessment.knowledge_base_version,
            "hazardous_object_ratio": assessment.hazardous_object_ratio,
            "average_contamination_load": assessment.average_contamination_load,
            "scene_contamination_severity": assessment.scene_contamination_severity.value,
            "node_profiles": [
                {
                    "node_id": profile.node_id,
                    "intrinsic_severity_weight": profile.intrinsic_severity_weight,
                    "received_contamination_influence": profile.received_contamination_influence,
                    "total_contamination_load": profile.total_contamination_load,
                    "contamination_severity": profile.contamination_severity.value,
                }
                for profile in assessment.node_profiles
            ],
            "interaction_edges": [
                {
                    "source_node_id": edge.source_node_id,
                    "target_node_id": edge.target_node_id,
                    "relationship_type": edge.relationship_type.value,
                    "influence_source_to_target": edge.influence_source_to_target,
                    "influence_target_to_source": edge.influence_target_to_source,
                    "is_segregation_breach": edge.is_segregation_breach,
                }
                for edge in assessment.interaction_edges
            ],
            "hotspots": [
                {
                    "grid_region": str(hotspot.grid_region),
                    "object_count": hotspot.object_count,
                    "total_contamination_load": hotspot.total_contamination_load,
                    "contributing_node_ids": hotspot.contributing_node_ids,
                }
                for hotspot in assessment.hotspots
            ],
        }

    @staticmethod
    def export_to_json(
        assessments: List[ContaminationAssessment], output_path: Path
    ) -> None:
        """
        Export multiple contamination assessments to a JSON file.

        Args:
            assessments: Contamination assessments to export.
            output_path: Destination file path.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        serializable_assessments = [
            ContaminationAssessmentExporter.to_serializable_dict(assessment)
            for assessment in assessments
        ]

        with output_path.open("w", encoding="utf-8") as file_handle:
            json.dump(serializable_assessments, file_handle, indent=2)

        LOGGER.info(
            "Exported %d contamination assessment(s) to '%s'.",
            len(assessments),
            output_path,
        )


# ======================================================================
# 14. PIPELINE CONTROLLER CLASS
# ======================================================================

class ContaminationModelingEngine:
    """
    Public entry point for Phase 3B. Phase 3C (Scene Risk Assessment)
    should depend only on this class and the `ContaminationAssessment` /
    `NodeContaminationProfile` / `ContaminationInteractionEdge` /
    `ContaminationHotspot` output contract.
    """

    def __init__(
        self,
        model: Optional[ContaminationModelBase] = None,
        config: Optional[ContaminationModelConfig] = None,
    ) -> None:
        """
        Args:
            model: Optional explicit contamination model. Defaults to
                `RuleBasedContaminationModel` built from `config`.
            config: Configuration used to build the default model if
                `model` is not provided.
        """
        self._model = model or RuleBasedContaminationModel(config)
        self._visualizer = ContaminationVisualizer()
        self._summary_printer = ContaminationSummaryPrinter()

    @property
    def model(self) -> ContaminationModelBase:
        """The contamination model used by this engine."""
        return self._model

    def assess(self, scene_graph: SpatialSceneGraph) -> ContaminationAssessment:
        """
        Produce a contamination assessment for a single scene graph.

        Args:
            scene_graph: A Phase 3A spatial scene graph.

        Returns:
            A `ContaminationAssessment`.
        """
        return self._model.assess_scene(scene_graph)

    def assess_batch(
        self, scene_graphs: List[SpatialSceneGraph]
    ) -> List[ContaminationAssessment]:
        """
        Produce contamination assessments for multiple scene graphs.

        Args:
            scene_graphs: Phase 3A spatial scene graphs.

        Returns:
            A list of `ContaminationAssessment`, in the same order.
        """
        return [
            self.assess(scene_graph)
            for scene_graph in tqdm(scene_graphs, desc="Modeling contamination")
        ]

    def print_summary(self, assessment: ContaminationAssessment) -> None:
        """
        Print a contamination assessment summary.

        Args:
            assessment: The contamination assessment to display.
        """
        self._summary_printer.print_summary(assessment)

    def visualize(
        self,
        image: np.ndarray,
        scene_graph: SpatialSceneGraph,
        assessment: ContaminationAssessment,
    ) -> np.ndarray:
        """
        Produce an annotated copy of an image showing contamination load
        and severity per object.

        Args:
            image: Original (H, W, 3) RGB image.
            scene_graph: The Phase 3A scene graph the assessment was
                built from.
            assessment: The contamination assessment to visualize.

        Returns:
            An annotated (H, W, 3) RGB image.
        """
        return self._visualizer.draw(image, scene_graph, assessment)


# ======================================================================
# 15. MAIN FUNCTION
# ======================================================================

def parse_command_line_arguments() -> argparse.Namespace:
    """Parse and return command-line arguments for standalone execution."""
    parser = argparse.ArgumentParser(
        description="Phase 3B - Contamination Modeling for EcoHazNet."
    )
    parser.add_argument("--image", type=Path, default=None, help="Path to a single image.")
    parser.add_argument("--folder", type=Path, default=None, help="Path to a folder of images.")
    parser.add_argument(
        "--weights", type=Path, default=None,
        help="Path to a fine-tuned Phase 2A checkpoint.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("ecohaznet_outputs"),
        help="Directory that the contamination assessment JSON export is written to.",
    )
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


def main() -> None:
    """
    Standalone entry point: run Phases 2A-3A on a single image or a
    folder of images, model contamination, print summaries, and export
    contamination assessment JSON.
    """
    arguments = parse_command_line_arguments()
    configure_logging(arguments.log_level)

    LOGGER.info("Starting Phase 3B contamination modeling.")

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

        if arguments.image is not None:
            perception_results = [perception_engine.run_on_image(arguments.image)]
        else:
            perception_results = perception_engine.run_on_folder(arguments.folder)

        hazard_results = hazard_branch.assess_batch(perception_results)
        frame_outputs = output_pipeline.standardize_batch(hazard_results)
        scene_graphs = spatial_engine.analyze_batch(frame_outputs)
        assessments = contamination_engine.assess_batch(scene_graphs)

        for scene_graph, assessment in zip(scene_graphs, assessments):
            if not verify_contamination_assessment_integrity(scene_graph, assessment):
                LOGGER.warning(
                    "Contamination assessment integrity check failed for '%s'.",
                    assessment.image_path,
                )
            contamination_engine.print_summary(assessment)

        ContaminationAssessmentExporter.export_to_json(
            assessments, arguments.output_dir / DEFAULT_CONTAMINATION_JSON_FILENAME
        )

        LOGGER.info("Phase 3B contamination modeling completed successfully.")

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
        LOGGER.error("Unexpected error during contamination modeling: %s", error)
        sys.exit(1)


if __name__ == "__main__":
    main()
