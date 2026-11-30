"""
hazard_prediction.py

Phase 2B — Hazard Prediction Branch
EcoHazNet: A YOLO-Based Intelligent Framework for Medical Waste Segmentation,
Hazard Assessment, Carbon Credit Estimation, and Sustainable Recycling
Decision Support.

Purpose
-------
This module extends Phase 2A's detection/segmentation outputs with WHO-based
healthcare waste hazard assessment for every detected object:

    1. A modular WHO Hazard Knowledge Base mapping every EcoHazNet class to
       its WHO healthcare waste hazard category and severity.
    2. A pluggable hazard classifier interface (`HazardClassifierBase`),
       currently implemented by a deterministic rule-based classifier.
    3. Batch hazard inference integrated with Phase 2A's output contract.
    4. Standardized hazard output objects for Phase 3.
    5. Knowledge base validation, coverage checking, and pipeline
       correctness self-checks (in place of fabricated accuracy metrics).
    6. Visualization, knowledge-base versioning, and result export utilities.

Important Constraint (Read Before Modifying)
---------------------------------------------
The benchmark dataset has NO hazard-level ground truth annotations. This
module therefore does NOT and MUST NOT contain a supervised hazard
classifier trained on fabricated labels. `LearnedHazardClassifier` and
`HazardTrainingEngine` below are intentionally unimplemented extension
points, documented as such, for a future hazard-labeled dataset.

Integration Note
-----------------
Phase 2A's `DetectedObject.hazard_level` field is deliberately left unused
(always None) by this module. Rather than repurpose that single string
field for a richer category/severity/confidence/rationale structure (which
would require modifying the completed Phase 2A file), this module uses
composition: `HazardAnnotatedDetection` pairs an unmodified `DetectedObject`
with a `HazardPrediction`. Phase 3 should consume
`HazardAssessedPerceptionResult`, not `DetectedObject.hazard_level`.

Dependency Note
----------------
This module imports directly from `perception_engine.py` (Phase 2A) and,
through it, `dataset_verification.py` (Phase 1). All three files must sit
in the same directory.

Usage
-----
Standalone:
    python hazard_prediction.py --image path/to/image.jpg --weights runs/best.pt
    python hazard_prediction.py --export-knowledge-base kb_export.json

As a library (used by Phase 3):
    from hazard_prediction import HazardPredictionBranch

    hazard_branch = HazardPredictionBranch()
    hazard_result = hazard_branch.assess(perception_result)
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

# --- Project Imports (Phase 1 via Phase 2A) ---
from dataset_verification import configure_logging
from perception_engine import (
    DetectedObject,
    ModelConfig,
    PerceptionConfig,
    PerceptionEngine,
    PerceptionResult,
    resolve_class_names_from_phase_one,
)


# ======================================================================
# 2. GLOBAL CONSTANTS
# ======================================================================

# Default semantic version of the built-in WHO hazard knowledge base.
# Bump this whenever `_DEFAULT_HAZARD_MAPPING` is edited, so every hazard
# prediction remains traceable to the mapping table that produced it.
DEFAULT_KNOWLEDGE_BASE_VERSION: str = "1.0.0"

# Module-level logger.
LOGGER: logging.Logger = logging.getLogger("hazard_prediction")


class WHOHazardCategory(str, Enum):
    """
    WHO-defined healthcare waste hazard categories, per the WHO publication
    'Safe management of wastes from health-care activities' (2nd edition).

    'Pressurized Container Waste' is included in addition to the commonly
    cited core categories because the dataset contains a compressed-gas
    cylinder class that does not honestly fit any of the other categories.
    """

    INFECTIOUS = "Infectious Waste"
    SHARPS = "Sharps Waste"
    PATHOLOGICAL = "Pathological Waste"
    PHARMACEUTICAL = "Pharmaceutical Waste"
    CYTOTOXIC = "Cytotoxic / Genotoxic Waste"
    CHEMICAL = "Chemical Waste"
    RADIOACTIVE = "Radioactive Waste"
    PRESSURIZED_CONTAINER = "Pressurized Container Waste"
    GENERAL_NON_HAZARDOUS = "General Non-Hazardous Waste"


class HazardSeverity(str, Enum):
    """Relative severity tier assigned to a WHO hazard category instance."""

    LOW = "Low"
    MODERATE = "Moderate"
    HIGH = "High"
    CRITICAL = "Critical"


# Numeric ordering for severity, useful for sorting and for future scene
# risk aggregation in Phase 3.
SEVERITY_WEIGHT: Dict[HazardSeverity, int] = {
    HazardSeverity.LOW: 1,
    HazardSeverity.MODERATE: 2,
    HazardSeverity.HIGH: 3,
    HazardSeverity.CRITICAL: 4,
}


# ======================================================================
# 3. CONFIGURATION
# ======================================================================

@dataclass(frozen=True)
class HazardPredictionConfig:
    """
    Configuration for the hazard prediction branch.

    Attributes:
        strict_mode: If True, a detected class with no knowledge base entry
            raises an error instead of falling back to a low-confidence
            General Non-Hazardous default.
        knowledge_base_version: Version identifier applied to a newly
            constructed default `HazardKnowledgeBase`.
    """

    strict_mode: bool = False
    knowledge_base_version: str = DEFAULT_KNOWLEDGE_BASE_VERSION


# ----------------------------------------------------------------------
# Output Contract Dataclasses
# ----------------------------------------------------------------------
# These are the standardized objects Phase 3 must depend on.
# ----------------------------------------------------------------------

@dataclass
class HazardPrediction:
    """
    A single hazard assessment produced for one detected object.

    Attributes:
        who_category: The assigned WHO healthcare waste hazard category.
        severity: The assigned relative severity tier.
        hazard_confidence: Combined confidence in [0, 1], computed as the
            knowledge base's assignment confidence multiplied by the
            originating detection's confidence. This is a knowledge
            engineering judgment score, not a calibrated statistical
            metric.
        knowledge_base_version: Version of the knowledge base that
            produced this prediction, for traceability.
        rationale: Human-readable explanation of why this category and
            severity were assigned.
    """

    who_category: WHOHazardCategory
    severity: HazardSeverity
    hazard_confidence: float
    knowledge_base_version: str
    rationale: str


@dataclass
class HazardAnnotatedDetection:
    """
    Pairs an unmodified Phase 2A `DetectedObject` with its Phase 2B
    `HazardPrediction`, without altering the Phase 2A data contract.

    Attributes:
        detected_object: The original detection/segmentation result.
        hazard_prediction: The hazard assessment for this object.
    """

    detected_object: DetectedObject
    hazard_prediction: HazardPrediction

    @property
    def class_id(self) -> int:
        """Pass-through to the underlying detected object's class ID."""
        return self.detected_object.class_id

    @property
    def class_name(self) -> str:
        """Pass-through to the underlying detected object's class name."""
        return self.detected_object.class_name

    @property
    def detection_confidence(self) -> float:
        """Pass-through to the underlying detection confidence."""
        return self.detected_object.confidence

    @property
    def bounding_box_xyxy(self) -> Tuple[float, float, float, float]:
        """Pass-through to the underlying bounding box."""
        return self.detected_object.bounding_box_xyxy

    @property
    def segmentation_polygon(self) -> Optional[List[Tuple[float, float]]]:
        """Pass-through to the underlying segmentation polygon, if any."""
        return self.detected_object.segmentation_polygon


@dataclass
class HazardKnowledgeBaseCoverageReport:
    """
    Result of checking whether every known dataset class has a hazard
    knowledge base entry.

    Attributes:
        total_known_classes: Number of classes checked.
        mapped_classes: Number of those classes with a knowledge base entry.
        unmapped_classes: Sorted list of class names missing an entry.
        is_fully_covered: True if every known class is mapped.
    """

    total_known_classes: int
    mapped_classes: int
    unmapped_classes: List[str]
    is_fully_covered: bool


@dataclass
class HazardAssessedPerceptionResult:
    """
    Phase 2B's complete standardized output for a single image: the
    original Phase 2A `PerceptionResult`, plus a hazard annotation for
    every detected object.

    Attributes:
        perception_result: The original Phase 2A detection/segmentation
            result, unmodified.
        hazard_annotated_detections: One `HazardAnnotatedDetection` per
            detected object, in the same order.
        knowledge_base_version: Version of the knowledge base used to
            produce every annotation in this result.
    """

    perception_result: PerceptionResult
    hazard_annotated_detections: List[HazardAnnotatedDetection]
    knowledge_base_version: str


# ======================================================================
# 4. LOGGER INITIALIZATION
# ======================================================================
# Logging configuration is reused from Phase 1 (`configure_logging`, via
# `dataset_verification.py`) rather than duplicated here. See `main()`.
# ======================================================================


# ======================================================================
# 5. UTILITY FUNCTIONS
# ======================================================================

def clamp_probability(value: float) -> float:
    """
    Clamp a numeric value into the valid probability range [0, 1].

    Args:
        value: The value to clamp.

    Returns:
        The clamped value.
    """
    return max(0.0, min(1.0, value))


# ======================================================================
# 6. WHO HAZARD KNOWLEDGE BASE
# ======================================================================
# This section is the domain-reference-data equivalent of "dataset
# processing" for this phase: it defines and loads the WHO hazard mapping
# table, the single source of truth for rule-based hazard assignment.
# ======================================================================

@dataclass(frozen=True)
class HazardKnowledgeBaseEntry:
    """
    A single knowledge base entry: the WHO hazard classification assigned
    to one EcoHazNet dataset class.

    Attributes:
        who_category: Assigned WHO hazard category.
        severity: Assigned relative severity tier.
        assignment_confidence: Knowledge-engineer-assigned confidence in
            this classification, reflecting how unambiguous the mapping
            is (e.g., "needle" -> Sharps is near-certain; "plastic_medical_bag"
            -> General is a documented assumption).
        rationale: Human-readable justification for the assignment.
    """

    who_category: WHOHazardCategory
    severity: HazardSeverity
    assignment_confidence: float
    rationale: str


# Default mapping for all 38 classes declared in this project's
# `master_data.yaml`. This is a best-effort domain classification intended
# for expert review and override, not a substitute for regulatory
# determination. Ambiguous entries carry lower `assignment_confidence`
# values and an explicit rationale documenting the assumption made.
_DEFAULT_HAZARD_MAPPING: Dict[str, HazardKnowledgeBaseEntry] = {
    "bloody_objects": HazardKnowledgeBaseEntry(
        WHOHazardCategory.INFECTIOUS, HazardSeverity.HIGH, 0.95,
        "Directly blood-soaked material; classic infectious waste under WHO guidance.",
    ),
    "mask": HazardKnowledgeBaseEntry(
        WHOHazardCategory.INFECTIOUS, HazardSeverity.MODERATE, 0.70,
        "Used facial PPE assumed potentially contaminated after clinical use.",
    ),
    "n95": HazardKnowledgeBaseEntry(
        WHOHazardCategory.INFECTIOUS, HazardSeverity.MODERATE, 0.70,
        "Used respirator; same rationale as surgical mask.",
    ),
    "oxygen_cylinder": HazardKnowledgeBaseEntry(
        WHOHazardCategory.PRESSURIZED_CONTAINER, HazardSeverity.HIGH, 0.90,
        "Pressurized gas cylinder; physical rupture/explosion hazard.",
    ),
    "radioactive_objects": HazardKnowledgeBaseEntry(
        WHOHazardCategory.RADIOACTIVE, HazardSeverity.CRITICAL, 0.90,
        "Explicitly radioactive material; highest WHO severity tier.",
    ),
    "bandage": HazardKnowledgeBaseEntry(
        WHOHazardCategory.INFECTIOUS, HazardSeverity.MODERATE, 0.75,
        "Used wound dressing, likely body-fluid contact.",
    ),
    "blade": HazardKnowledgeBaseEntry(
        WHOHazardCategory.SHARPS, HazardSeverity.HIGH, 0.90,
        "Cutting edge; puncture/laceration and infection risk.",
    ),
    "capsule": HazardKnowledgeBaseEntry(
        WHOHazardCategory.PHARMACEUTICAL, HazardSeverity.MODERATE, 0.85,
        "Unused or expired medication dosage form.",
    ),
    "cotton_swab": HazardKnowledgeBaseEntry(
        WHOHazardCategory.INFECTIOUS, HazardSeverity.LOW, 0.65,
        "Commonly used for specimen or antiseptic application.",
    ),
    "covid_buffer": HazardKnowledgeBaseEntry(
        WHOHazardCategory.INFECTIOUS, HazardSeverity.MODERATE, 0.60,
        "Diagnostic buffer solution likely in contact with biological specimens.",
    ),
    "covid_buffer_box": HazardKnowledgeBaseEntry(
        WHOHazardCategory.INFECTIOUS, HazardSeverity.LOW, 0.55,
        "Packaging for diagnostic buffer; assumed lower contamination than the buffer itself.",
    ),
    "covid_test_case": HazardKnowledgeBaseEntry(
        WHOHazardCategory.INFECTIOUS, HazardSeverity.MODERATE, 0.70,
        "Test cassette holds a biological specimen sample.",
    ),
    "gauze": HazardKnowledgeBaseEntry(
        WHOHazardCategory.INFECTIOUS, HazardSeverity.MODERATE, 0.75,
        "Used wound dressing material; same rationale as bandage.",
    ),
    "glass_bottle": HazardKnowledgeBaseEntry(
        WHOHazardCategory.GENERAL_NON_HAZARDOUS, HazardSeverity.LOW, 0.60,
        "Assumed empty/rinsed glass container; recyclable general waste unless contents indicate otherwise.",
    ),
    "harris_uni_core": HazardKnowledgeBaseEntry(
        WHOHazardCategory.SHARPS, HazardSeverity.MODERATE, 0.60,
        "Tissue-coring punch tool; sharp cutting edge used in histology sampling.",
    ),
    "harris_uni_core_cap": HazardKnowledgeBaseEntry(
        WHOHazardCategory.GENERAL_NON_HAZARDOUS, HazardSeverity.LOW, 0.55,
        "Protective cap component; no direct sharp or biological contact assumed.",
    ),
    "iodine_swab": HazardKnowledgeBaseEntry(
        WHOHazardCategory.CHEMICAL, HazardSeverity.MODERATE, 0.65,
        "Antiseptic-soaked swab; chemical residue exposure.",
    ),
    "mercury_thermometer": HazardKnowledgeBaseEntry(
        WHOHazardCategory.CHEMICAL, HazardSeverity.CRITICAL, 0.90,
        "Contains liquid mercury, a highly toxic heavy metal requiring specialized handling.",
    ),
    "paperbox": HazardKnowledgeBaseEntry(
        WHOHazardCategory.GENERAL_NON_HAZARDOUS, HazardSeverity.LOW, 0.70,
        "Cardboard packaging; general recyclable waste.",
    ),
    "pill": HazardKnowledgeBaseEntry(
        WHOHazardCategory.PHARMACEUTICAL, HazardSeverity.MODERATE, 0.85,
        "Unused or expired medication.",
    ),
    "plastic_medical_bag": HazardKnowledgeBaseEntry(
        WHOHazardCategory.GENERAL_NON_HAZARDOUS, HazardSeverity.LOW, 0.50,
        "Ambiguous class name; assumed clean packaging bag rather than a biohazard "
        "collection bag. Recommended for manual expert review.",
    ),
    "plastic_medical_bottle": HazardKnowledgeBaseEntry(
        WHOHazardCategory.GENERAL_NON_HAZARDOUS, HazardSeverity.LOW, 0.55,
        "Assumed empty/rinsed plastic container.",
    ),
    "medical_gloves": HazardKnowledgeBaseEntry(
        WHOHazardCategory.INFECTIOUS, HazardSeverity.MODERATE, 0.80,
        "Used PPE with direct patient/specimen contact; the dataset's most frequent class.",
    ),
    "reagent_tube": HazardKnowledgeBaseEntry(
        WHOHazardCategory.CHEMICAL, HazardSeverity.MODERATE, 0.70,
        "Laboratory reagent container; chemical residue exposure.",
    ),
    "reagent_tube_cap": HazardKnowledgeBaseEntry(
        WHOHazardCategory.CHEMICAL, HazardSeverity.LOW, 0.60,
        "Component of a reagent tube; lower direct exposure than the tube body.",
    ),
    "scalpel": HazardKnowledgeBaseEntry(
        WHOHazardCategory.SHARPS, HazardSeverity.CRITICAL, 0.95,
        "Surgical cutting blade; high injury and cross-infection risk.",
    ),
    "single_channel_pipette": HazardKnowledgeBaseEntry(
        WHOHazardCategory.CHEMICAL, HazardSeverity.LOW, 0.55,
        "Laboratory liquid-handling device; assumed reusable equipment with residual reagent contact.",
    ),
    "syringe": HazardKnowledgeBaseEntry(
        WHOHazardCategory.SHARPS, HazardSeverity.CRITICAL, 0.95,
        "Needle-bearing device; one of the highest-risk WHO sharps items.",
    ),
    "transferpettor_glass": HazardKnowledgeBaseEntry(
        WHOHazardCategory.SHARPS, HazardSeverity.MODERATE, 0.60,
        "Glass transfer pipette; breakage produces sharp fragments.",
    ),
    "transferpettor_plastic": HazardKnowledgeBaseEntry(
        WHOHazardCategory.CHEMICAL, HazardSeverity.LOW, 0.55,
        "Plastic transfer pipette; reagent contact without sharps risk.",
    ),
    "tweezer_metal": HazardKnowledgeBaseEntry(
        WHOHazardCategory.GENERAL_NON_HAZARDOUS, HazardSeverity.LOW, 0.55,
        "Reusable metal instrument; not typically discarded as sharps waste.",
    ),
    "tweezer_plastic": HazardKnowledgeBaseEntry(
        WHOHazardCategory.GENERAL_NON_HAZARDOUS, HazardSeverity.LOW, 0.60,
        "Reusable or disposable plastic instrument; low direct hazard.",
    ),
    "unguent": HazardKnowledgeBaseEntry(
        WHOHazardCategory.PHARMACEUTICAL, HazardSeverity.LOW, 0.70,
        "Topical medication; pharmaceutical waste category.",
    ),
    "electronic_thermometer": HazardKnowledgeBaseEntry(
        WHOHazardCategory.GENERAL_NON_HAZARDOUS, HazardSeverity.LOW, 0.50,
        "Electronic device; may contain a battery requiring separate e-waste "
        "handling not modeled by this category set.",
    ),
    "cap_plastic": HazardKnowledgeBaseEntry(
        WHOHazardCategory.GENERAL_NON_HAZARDOUS, HazardSeverity.LOW, 0.60,
        "Generic plastic cap/closure; general recyclable waste.",
    ),
    "drug_packaging": HazardKnowledgeBaseEntry(
        WHOHazardCategory.PHARMACEUTICAL, HazardSeverity.LOW, 0.75,
        "Packaging for pharmaceutical products; may retain residue.",
    ),
    "medical_infusion_bag": HazardKnowledgeBaseEntry(
        WHOHazardCategory.INFECTIOUS, HazardSeverity.MODERATE, 0.65,
        "Used IV/infusion bag; potential blood or fluid contact, overlaps with "
        "pharmaceutical residue.",
    ),
    "needle": HazardKnowledgeBaseEntry(
        WHOHazardCategory.SHARPS, HazardSeverity.CRITICAL, 0.97,
        "Archetypal WHO sharps item; highest puncture and bloodborne-pathogen "
        "transmission risk.",
    ),
}


class HazardKnowledgeBase:
    """
    Modular, WHO-aligned mapping from EcoHazNet class names to hazard
    categories, severities, and assignment confidence.

    This is a deterministic lookup table, not a learned model: the dataset
    has no hazard-level annotations, so no supervised classifier can be
    trained honestly against it. This class is intentionally the seam
    where a future learned classifier (see `LearnedHazardClassifier`) can
    be substituted once labeled data exists, without changing the public
    interface used by `RuleBasedHazardClassifier` or `HazardPredictionBranch`.
    """

    def __init__(
        self,
        mapping: Optional[Dict[str, HazardKnowledgeBaseEntry]] = None,
        version: str = DEFAULT_KNOWLEDGE_BASE_VERSION,
        strict_mode: bool = False,
    ) -> None:
        """
        Args:
            mapping: Optional custom mapping overriding the built-in
                default. If None, the built-in WHO mapping is used.
            version: Version identifier for this knowledge base instance.
            strict_mode: If True, `get_entry()` raises `KeyError` for an
                unmapped class instead of returning a fallback entry.
        """
        self._mapping: Dict[str, HazardKnowledgeBaseEntry] = (
            dict(mapping) if mapping is not None else dict(_DEFAULT_HAZARD_MAPPING)
        )
        self._version = version
        self._strict_mode = strict_mode

    @property
    def version(self) -> str:
        """Version identifier of this knowledge base instance."""
        return self._version

    @property
    def known_class_names(self) -> List[str]:
        """Sorted list of every class name with a knowledge base entry."""
        return sorted(self._mapping.keys())

    @property
    def mapping(self) -> Dict[str, HazardKnowledgeBaseEntry]:
        """A defensive copy of the full class-name-to-entry mapping."""
        return dict(self._mapping)

    def contains(self, class_name: str) -> bool:
        """
        Check whether a class name has a knowledge base entry.

        Args:
            class_name: Class name to check.

        Returns:
            True if an entry exists for the (case-insensitive) class name.
        """
        return class_name.strip().lower() in self._mapping

    def get_entry(self, class_name: str) -> HazardKnowledgeBaseEntry:
        """
        Retrieve the hazard knowledge base entry for a class name.

        Args:
            class_name: The detected object's class name.

        Returns:
            The matching `HazardKnowledgeBaseEntry`, or a low-confidence
            General Non-Hazardous fallback entry if unmapped and
            `strict_mode` is False.

        Raises:
            KeyError: If the class name is unmapped and `strict_mode`
                is True.
        """
        normalized_name = class_name.strip().lower()
        entry = self._mapping.get(normalized_name)

        if entry is not None:
            return entry

        if self._strict_mode:
            raise KeyError(
                f"No WHO hazard mapping found for class '{class_name}' and "
                "strict_mode is enabled."
            )

        LOGGER.warning(
            "No WHO hazard mapping found for class '%s'. Falling back to "
            "General Non-Hazardous Waste with low confidence. Update the "
            "hazard knowledge base mapping to add this class.",
            class_name,
        )
        return HazardKnowledgeBaseEntry(
            who_category=WHOHazardCategory.GENERAL_NON_HAZARDOUS,
            severity=HazardSeverity.LOW,
            assignment_confidence=0.10,
            rationale=f"Unmapped class '{class_name}'; default fallback applied.",
        )


# ======================================================================
# 7. MODEL CLASSES (HAZARD CLASSIFIERS)
# ======================================================================

class HazardClassifierBase(ABC):
    """
    Abstract interface for hazard classification, so the current rule-based
    engine can be swapped for a learned model once hazard-labeled data
    exists, without changing any caller code.
    """

    @abstractmethod
    def predict(self, class_name: str, detection_confidence: float) -> HazardPrediction:
        """
        Produce a hazard prediction for a single detected object.

        Args:
            class_name: The detected object's class name.
            detection_confidence: The originating detection's confidence.

        Returns:
            A `HazardPrediction`.
        """
        raise NotImplementedError


class RuleBasedHazardClassifier(HazardClassifierBase):
    """
    Deterministic hazard classifier backed by a `HazardKnowledgeBase`.
    This is EcoHazNet's current, fully functional hazard classifier.
    """

    def __init__(self, knowledge_base: HazardKnowledgeBase) -> None:
        """
        Args:
            knowledge_base: The WHO hazard knowledge base to look up
                classifications from.
        """
        self._knowledge_base = knowledge_base

    def predict(self, class_name: str, detection_confidence: float) -> HazardPrediction:
        """
        Look up the WHO hazard category and severity for a class name and
        combine the knowledge base's assignment confidence with the
        detection confidence.

        Args:
            class_name: The detected object's class name.
            detection_confidence: The originating detection's confidence.

        Returns:
            A `HazardPrediction`.
        """
        entry = self._knowledge_base.get_entry(class_name)
        combined_confidence = clamp_probability(
            entry.assignment_confidence * detection_confidence
        )

        return HazardPrediction(
            who_category=entry.who_category,
            severity=entry.severity,
            hazard_confidence=combined_confidence,
            knowledge_base_version=self._knowledge_base.version,
            rationale=entry.rationale,
        )


@dataclass(frozen=True)
class LearnedHazardModelConfig:
    """
    Placeholder configuration for a future supervised hazard classifier.

    Attributes:
        checkpoint_path: Path to a trained hazard-classification checkpoint.
        num_classes: Number of hazard categories the model predicts.
    """

    checkpoint_path: Optional[Path] = None
    num_classes: int = 0


class LearnedHazardClassifier(HazardClassifierBase):
    """
    Extension point for a future supervised hazard classifier.

    Intentionally unimplemented: the current benchmark dataset has no
    hazard-level ground truth, and fabricating labels or training against
    nonexistent ones is explicitly prohibited for this project. This class
    exists so `HazardClassifierBase` has a documented second implementation
    slot. Once a hazard-labeled dataset is produced, `predict()` (and the
    training scaffold in `HazardTrainingEngine` below) can be completed
    without changing any code in `HazardPredictionBranch` or Phase 3.
    """

    def __init__(self, model_config: LearnedHazardModelConfig) -> None:
        """
        Args:
            model_config: Configuration for the future learned model.

        Raises:
            NotImplementedError: Always, until a hazard-labeled dataset
                exists.
        """
        self._model_config = model_config
        raise NotImplementedError(
            "LearnedHazardClassifier cannot be constructed yet: no "
            "hazard-labeled dataset is available. Use "
            "RuleBasedHazardClassifier instead."
        )

    def predict(self, class_name: str, detection_confidence: float) -> HazardPrediction:
        """
        Not implemented. See class docstring.

        Raises:
            NotImplementedError: Always, until a hazard-labeled dataset
                exists.
        """
        raise NotImplementedError(
            "LearnedHazardClassifier.predict() is not implemented: no "
            "hazard-labeled dataset is available to train or run a "
            "learned classifier against."
        )


# ======================================================================
# 8. TRAINING FUNCTIONS
# ======================================================================

class HazardTrainingEngine:
    """
    Scaffold for the future supervised training pipeline described in
    Part 5 of the EcoHazNet Development Constitution (optimizer,
    scheduler, checkpointing, resume, validation).

    Deliberately unimplemented. Building a working optimizer/scheduler/
    training loop here would imply there is something meaningful to
    optimize, but the benchmark dataset has no hazard-level labels.
    Implementing it now would mean either fabricating labels (explicitly
    forbidden) or shipping machinery that runs but trains nothing real —
    both violate this project's quality and honesty requirements.

    Implementation plan for when hazard-labeled data becomes available:
    follow the exact unified execution pipeline defined in Part 5
    (configuration loading -> environment validation -> device detection
    -> seed initialization -> dataset loading -> dataloader construction
    -> model/loss/optimizer/scheduler initialization -> checkpoint load ->
    train -> validate -> checkpoint save -> logging), reusing
    `select_execution_device()` and `set_random_seed()` from
    `perception_engine.py` for architectural consistency with Phase 2A.
    """

    def __init__(self, model_config: LearnedHazardModelConfig) -> None:
        """
        Args:
            model_config: Configuration for the future learned model.
        """
        self._model_config = model_config

    def train(self, *_: Any, **__: Any) -> None:
        """
        Not implemented. See class docstring.

        Raises:
            NotImplementedError: Always, until a hazard-labeled dataset
                exists.
        """
        raise NotImplementedError(
            "Training is not available: no hazard-labeled dataset exists. "
            "See HazardTrainingEngine's docstring for the implementation "
            "plan once labels become available."
        )

    def validate(self, *_: Any, **__: Any) -> None:
        """
        Not implemented. See class docstring.

        Raises:
            NotImplementedError: Always, until a hazard-labeled dataset
                exists.
        """
        raise NotImplementedError(
            "Validation is not available: no hazard-labeled dataset exists."
        )

    def resume_from_checkpoint(self, checkpoint_path: Path) -> None:
        """
        Not implemented. See class docstring.

        Args:
            checkpoint_path: Path to a would-be training checkpoint.

        Raises:
            NotImplementedError: Always, until a trained hazard model
                checkpoint can exist.
        """
        raise NotImplementedError(
            "Checkpoint resume is not available: no trained hazard model "
            "checkpoint can exist yet."
        )


# ======================================================================
# 9. VALIDATION FUNCTIONS
# ======================================================================
# Since no hazard ground truth exists, "validation" here means verifying
# the knowledge base and pipeline are internally consistent and complete
# -- not computing supervised accuracy.
# ======================================================================

class HazardKnowledgeBaseValidator:
    """
    Validates the WHO Hazard Knowledge Base and the consistency of hazard
    predictions produced from it. This is Phase 2B's substitute for
    supervised accuracy metrics, which cannot be computed honestly without
    hazard-level ground truth.
    """

    def __init__(self, knowledge_base: HazardKnowledgeBase) -> None:
        """
        Args:
            knowledge_base: The knowledge base to validate.
        """
        self._knowledge_base = knowledge_base

    def verify_full_coverage(
        self, class_names: Dict[int, str]
    ) -> HazardKnowledgeBaseCoverageReport:
        """
        Check whether every class known to the dataset has a knowledge
        base entry.

        Args:
            class_names: Mapping from class ID to class name, typically
                sourced from the Phase 1 `DatasetConfig`.

        Returns:
            A `HazardKnowledgeBaseCoverageReport`.
        """
        normalized_known_names = {name.strip().lower() for name in class_names.values()}
        unmapped_names = sorted(
            name for name in normalized_known_names if not self._knowledge_base.contains(name)
        )

        return HazardKnowledgeBaseCoverageReport(
            total_known_classes=len(normalized_known_names),
            mapped_classes=len(normalized_known_names) - len(unmapped_names),
            unmapped_classes=unmapped_names,
            is_fully_covered=len(unmapped_names) == 0,
        )

    @staticmethod
    def compute_hazard_category_distribution(
        hazard_predictions: List[HazardPrediction],
    ) -> Counter:
        """
        Compute how many predictions fall into each WHO hazard category.

        Args:
            hazard_predictions: Hazard predictions to summarize.

        Returns:
            A `Counter` keyed by WHO hazard category name.
        """
        return Counter(prediction.who_category.value for prediction in hazard_predictions)

    @staticmethod
    def verify_integration_consistency(
        detected_objects: List[DetectedObject],
        hazard_annotated_detections: List[HazardAnnotatedDetection],
    ) -> bool:
        """
        Confirm every detected object received exactly one hazard
        annotation, in the same order, with identity preserved end-to-end.

        Args:
            detected_objects: The original Phase 2A detections.
            hazard_annotated_detections: The Phase 2B hazard annotations
                produced from them.

        Returns:
            True if the two sequences are consistent; False otherwise.
        """
        if len(detected_objects) != len(hazard_annotated_detections):
            LOGGER.error(
                "Integration mismatch: %d detected object(s) but %d hazard "
                "annotation(s).",
                len(detected_objects),
                len(hazard_annotated_detections),
            )
            return False

        for detected_object, annotated_detection in zip(
            detected_objects, hazard_annotated_detections
        ):
            if detected_object is not annotated_detection.detected_object:
                LOGGER.error(
                    "Integration mismatch: a hazard annotation is not "
                    "paired with its originating detected object."
                )
                return False

        return True


# ======================================================================
# 10. TESTING FUNCTIONS
# ======================================================================

def run_pipeline_correctness_checks(
    classifier: HazardClassifierBase, knowledge_base: HazardKnowledgeBase
) -> bool:
    """
    Run lightweight, deterministic self-checks confirming the hazard
    pipeline behaves correctly across every known class. These are
    pipeline/integration checks, not statistical accuracy metrics, since
    no hazard ground truth exists.

    Args:
        classifier: The hazard classifier to check.
        knowledge_base: The knowledge base whose known classes are checked.

    Returns:
        True if every check passed; False otherwise (details are logged).
    """
    all_checks_passed = True

    for class_name in knowledge_base.known_class_names:
        try:
            prediction = classifier.predict(class_name, detection_confidence=1.0)
        except Exception as error:  # noqa: BLE001 - self-check must not crash
            LOGGER.error("Pipeline check failed for class '%s': %s", class_name, error)
            all_checks_passed = False
            continue

        if not isinstance(prediction.who_category, WHOHazardCategory):
            LOGGER.error("Invalid WHO category type returned for '%s'.", class_name)
            all_checks_passed = False

        if not isinstance(prediction.severity, HazardSeverity):
            LOGGER.error("Invalid severity type returned for '%s'.", class_name)
            all_checks_passed = False

        if not (0.0 <= prediction.hazard_confidence <= 1.0):
            LOGGER.error("Hazard confidence out of range for '%s'.", class_name)
            all_checks_passed = False

    LOGGER.info(
        "Pipeline correctness self-check %s across %d known class(es).",
        "passed" if all_checks_passed else "FAILED",
        len(knowledge_base.known_class_names),
    )
    return all_checks_passed


# ======================================================================
# 11. INFERENCE FUNCTIONS
# ======================================================================

class HazardPredictionEngine:
    """
    Orchestrates hazard inference for detected objects using a pluggable
    `HazardClassifierBase` implementation.
    """

    def __init__(self, classifier: HazardClassifierBase) -> None:
        """
        Args:
            classifier: The hazard classifier to use for every prediction.
        """
        self._classifier = classifier

    def predict_single(self, detected_object: DetectedObject) -> HazardAnnotatedDetection:
        """
        Produce a hazard annotation for one detected object.

        Args:
            detected_object: A Phase 2A detection/segmentation result.

        Returns:
            A `HazardAnnotatedDetection` pairing the input with its
            hazard prediction.
        """
        hazard_prediction = self._classifier.predict(
            detected_object.class_name, detected_object.confidence
        )
        return HazardAnnotatedDetection(
            detected_object=detected_object,
            hazard_prediction=hazard_prediction,
        )

    def predict_batch(
        self, detected_objects: List[DetectedObject]
    ) -> List[HazardAnnotatedDetection]:
        """
        Produce hazard annotations for a batch of detected objects.

        Args:
            detected_objects: Detected objects to assess.

        Returns:
            A list of `HazardAnnotatedDetection`, in the same order.
        """
        return [
            self.predict_single(detected_object)
            for detected_object in tqdm(
                detected_objects, desc="Assessing hazards", leave=False
            )
        ]

    def assess_perception_result(
        self, perception_result: PerceptionResult, knowledge_base_version: str
    ) -> HazardAssessedPerceptionResult:
        """
        Produce a complete hazard-assessed result for one image.

        Args:
            perception_result: The Phase 2A perception result for an image.
            knowledge_base_version: Version identifier to stamp onto the
                resulting `HazardAssessedPerceptionResult`.

        Returns:
            A `HazardAssessedPerceptionResult`.
        """
        annotated_detections = self.predict_batch(perception_result.detected_objects)
        return HazardAssessedPerceptionResult(
            perception_result=perception_result,
            hazard_annotated_detections=annotated_detections,
            knowledge_base_version=knowledge_base_version,
        )


# ======================================================================
# 12. VISUALIZATION FUNCTIONS
# ======================================================================

class HazardVisualizer:
    """Overlays WHO hazard category and severity onto an image."""

    _SEVERITY_COLORS: Dict[HazardSeverity, Tuple[int, int, int]] = {
        HazardSeverity.LOW: (0, 200, 0),
        HazardSeverity.MODERATE: (0, 165, 255),
        HazardSeverity.HIGH: (0, 69, 255),
        HazardSeverity.CRITICAL: (0, 0, 255),
    }

    def draw_hazard_annotations(
        self, image: np.ndarray, result: HazardAssessedPerceptionResult
    ) -> np.ndarray:
        """
        Render every hazard annotation in a `HazardAssessedPerceptionResult`
        onto a copy of the original image.

        Args:
            image: Original (H, W, 3) RGB image.
            result: The hazard-assessed result to visualize.

        Returns:
            An annotated copy of the input image.
        """
        annotated_image = image.copy()

        for annotated_detection in result.hazard_annotated_detections:
            x_min, y_min, x_max, y_max = [
                int(round(value)) for value in annotated_detection.bounding_box_xyxy
            ]
            severity = annotated_detection.hazard_prediction.severity
            color = self._SEVERITY_COLORS.get(severity, (255, 255, 255))

            cv2.rectangle(
                annotated_image, (x_min, y_min), (x_max, y_max), color, thickness=2
            )

            label_text = (
                f"{annotated_detection.hazard_prediction.who_category.value} "
                f"[{severity.value}]"
            )
            cv2.putText(
                annotated_image,
                label_text,
                (x_min, max(y_min - 8, 0)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                thickness=1,
            )

        return annotated_image


class HazardSummaryPrinter:
    """Renders a hazard category distribution as readable console output."""

    def __init__(self, use_rich: bool = True) -> None:
        """
        Args:
            use_rich: Whether to use the `rich` library for a formatted
                table. Falls back to plain logging if unavailable.
        """
        self._use_rich = use_rich and RICH_AVAILABLE
        self._console = Console() if self._use_rich else None

    def print_distribution(self, distribution: Counter) -> None:
        """
        Print a hazard category distribution.

        Args:
            distribution: Counter mapping WHO category name to count.
        """
        if self._use_rich:
            table = Table(title="Hazard Category Distribution")
            table.add_column("WHO Hazard Category")
            table.add_column("Count", justify="right")
            for category_name, count in distribution.most_common():
                table.add_row(category_name, str(count))
            self._console.print(table)
        else:
            for category_name, count in distribution.most_common():
                LOGGER.info("Hazard category '%s': %d", category_name, count)


# ======================================================================
# 13. CHECKPOINT FUNCTIONS
# ======================================================================
# For a rule-based system, "checkpoint management" means versioning and
# reloading the knowledge base mapping table itself, and exporting hazard
# results for downstream phases -- there is no optimizer/scheduler state
# to persist, since there is no trainable model yet.
# ======================================================================

class HazardKnowledgeBaseManager:
    """Manages persistence and versioning of the WHO Hazard Knowledge Base."""

    @staticmethod
    def export_to_json(knowledge_base: HazardKnowledgeBase, output_path: Path) -> None:
        """
        Export a knowledge base to a JSON file for auditing or sharing.

        Args:
            knowledge_base: The knowledge base to export.
            output_path: Destination file path.
        """
        serializable_data = {
            "version": knowledge_base.version,
            "entries": {
                class_name: {
                    "who_category": entry.who_category.value,
                    "severity": entry.severity.value,
                    "assignment_confidence": entry.assignment_confidence,
                    "rationale": entry.rationale,
                }
                for class_name, entry in knowledge_base.mapping.items()
            },
        }

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as file_handle:
            json.dump(serializable_data, file_handle, indent=2)

        LOGGER.info(
            "Exported hazard knowledge base (version '%s') to '%s'.",
            knowledge_base.version,
            output_path,
        )

    @staticmethod
    def load_from_json(input_path: Path) -> HazardKnowledgeBase:
        """
        Load a previously exported knowledge base from a JSON file.

        Args:
            input_path: Path to a JSON file produced by `export_to_json()`.

        Returns:
            A reconstructed `HazardKnowledgeBase`.

        Raises:
            FileNotFoundError: If `input_path` does not exist.
        """
        if not input_path.is_file():
            raise FileNotFoundError(
                f"Knowledge base file not found at '{input_path}'."
            )

        with input_path.open("r", encoding="utf-8") as file_handle:
            raw_data = json.load(file_handle)

        mapping = {
            class_name: HazardKnowledgeBaseEntry(
                who_category=WHOHazardCategory(entry_data["who_category"]),
                severity=HazardSeverity(entry_data["severity"]),
                assignment_confidence=float(entry_data["assignment_confidence"]),
                rationale=str(entry_data["rationale"]),
            )
            for class_name, entry_data in raw_data["entries"].items()
        }

        return HazardKnowledgeBase(
            mapping=mapping,
            version=str(raw_data.get("version", DEFAULT_KNOWLEDGE_BASE_VERSION)),
        )


class HazardResultExporter:
    """Serializes `HazardAssessedPerceptionResult` objects for Phase 3."""

    @staticmethod
    def to_serializable_dict(
        hazard_result: HazardAssessedPerceptionResult,
    ) -> Dict[str, Any]:
        """
        Convert a `HazardAssessedPerceptionResult` into a plain,
        JSON-serializable dict.

        Args:
            hazard_result: The hazard-assessed result to convert.

        Returns:
            A nested dictionary representation of the result.
        """
        image_path = hazard_result.perception_result.image_path
        return {
            "image_path": str(image_path) if image_path else None,
            "knowledge_base_version": hazard_result.knowledge_base_version,
            "hazard_annotated_detections": [
                {
                    "class_id": annotated_detection.class_id,
                    "class_name": annotated_detection.class_name,
                    "detection_confidence": annotated_detection.detection_confidence,
                    "bounding_box_xyxy": list(annotated_detection.bounding_box_xyxy),
                    "who_hazard_category": annotated_detection.hazard_prediction.who_category.value,
                    "hazard_severity": annotated_detection.hazard_prediction.severity.value,
                    "hazard_confidence": annotated_detection.hazard_prediction.hazard_confidence,
                    "hazard_rationale": annotated_detection.hazard_prediction.rationale,
                }
                for annotated_detection in hazard_result.hazard_annotated_detections
            ],
        }

    @staticmethod
    def export_to_json(
        hazard_results: List[HazardAssessedPerceptionResult], output_path: Path
    ) -> None:
        """
        Export a list of hazard-assessed results to a JSON file.

        Args:
            hazard_results: Results to export.
            output_path: Destination file path.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        serializable_results = [
            HazardResultExporter.to_serializable_dict(result)
            for result in hazard_results
        ]

        with output_path.open("w", encoding="utf-8") as file_handle:
            json.dump(serializable_results, file_handle, indent=2)

        LOGGER.info(
            "Exported %d hazard-assessed result(s) to '%s'.",
            len(hazard_results),
            output_path,
        )


# ======================================================================
# 14. PIPELINE CONTROLLER CLASS
# ======================================================================

class HazardPredictionBranch:
    """
    Public entry point for Phase 2B. Phase 3 (Scene-Level Contamination
    Intelligence) should depend only on this class and the
    `HazardAssessedPerceptionResult` / `HazardAnnotatedDetection` output
    contract, never on `DetectedObject.hazard_level` directly.
    """

    def __init__(
        self,
        config: Optional[HazardPredictionConfig] = None,
        knowledge_base: Optional[HazardKnowledgeBase] = None,
        classifier: Optional[HazardClassifierBase] = None,
    ) -> None:
        """
        Args:
            config: Hazard prediction configuration. Used to construct a
                default knowledge base if `knowledge_base` is not provided.
            knowledge_base: Optional explicit knowledge base instance.
            classifier: Optional explicit classifier instance. If provided
                together with a custom `knowledge_base`, ensure the
                classifier is backed by that same knowledge base so
                version reporting stays consistent.
        """
        self._config = config or HazardPredictionConfig()
        self._knowledge_base = knowledge_base or HazardKnowledgeBase(
            version=self._config.knowledge_base_version,
            strict_mode=self._config.strict_mode,
        )
        self._classifier = classifier or RuleBasedHazardClassifier(self._knowledge_base)
        self._engine = HazardPredictionEngine(self._classifier)
        self._validator = HazardKnowledgeBaseValidator(self._knowledge_base)
        self._visualizer = HazardVisualizer()

    @property
    def knowledge_base(self) -> HazardKnowledgeBase:
        """The knowledge base backing this branch's hazard predictions."""
        return self._knowledge_base

    @property
    def classifier(self) -> HazardClassifierBase:
        """The hazard classifier used by this branch."""
        return self._classifier

    def assess(self, perception_result: PerceptionResult) -> HazardAssessedPerceptionResult:
        """
        Perform hazard assessment for a single Phase 2A perception result.

        Args:
            perception_result: A Phase 2A detection/segmentation result.

        Returns:
            A `HazardAssessedPerceptionResult`.
        """
        return self._engine.assess_perception_result(
            perception_result, self._knowledge_base.version
        )

    def assess_batch(
        self, perception_results: List[PerceptionResult]
    ) -> List[HazardAssessedPerceptionResult]:
        """
        Perform hazard assessment for multiple Phase 2A perception results.

        Args:
            perception_results: Phase 2A results, typically from
                `PerceptionEngine.run_on_folder()`.

        Returns:
            A list of `HazardAssessedPerceptionResult`, in the same order.
        """
        return [
            self.assess(perception_result)
            for perception_result in tqdm(
                perception_results, desc="Assessing perception results"
            )
        ]

    def verify_dataset_coverage(
        self, class_names: Dict[int, str]
    ) -> HazardKnowledgeBaseCoverageReport:
        """
        Verify that every dataset class has a knowledge base entry.

        Args:
            class_names: Mapping from class ID to class name, typically
                sourced from the Phase 1 `DatasetConfig`.

        Returns:
            A `HazardKnowledgeBaseCoverageReport`.
        """
        return self._validator.verify_full_coverage(class_names)

    def visualize(
        self, image: np.ndarray, hazard_result: HazardAssessedPerceptionResult
    ) -> np.ndarray:
        """
        Produce an annotated copy of an image showing hazard categories
        and severities.

        Args:
            image: Original (H, W, 3) RGB image.
            hazard_result: The hazard-assessed result to visualize.

        Returns:
            An annotated (H, W, 3) RGB image.
        """
        return self._visualizer.draw_hazard_annotations(image, hazard_result)


# ======================================================================
# 15. MAIN FUNCTION
# ======================================================================

def parse_command_line_arguments() -> argparse.Namespace:
    """Parse and return command-line arguments for standalone execution."""
    parser = argparse.ArgumentParser(
        description="Phase 2B - Hazard Prediction Branch for EcoHazNet."
    )
    parser.add_argument("--image", type=Path, default=None, help="Path to a single image.")
    parser.add_argument("--folder", type=Path, default=None, help="Path to a folder of images.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Path to a fine-tuned Phase 2A checkpoint. Falls back to pretrained "
        "weights if omitted.",
    )
    parser.add_argument(
        "--export-json",
        type=Path,
        default=None,
        help="Optional path to export hazard-assessed results as JSON.",
    )
    parser.add_argument(
        "--export-knowledge-base",
        type=Path,
        default=None,
        help="Optional path to export the WHO hazard knowledge base as JSON.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


def main() -> None:
    """
    Standalone entry point: optionally export the WHO hazard knowledge
    base, and/or run hazard-assessed perception on a single image or a
    folder of images.
    """
    arguments = parse_command_line_arguments()
    configure_logging(arguments.log_level)

    LOGGER.info("Starting Phase 2B hazard prediction branch.")

    no_image_target = arguments.image is None and arguments.folder is None
    if no_image_target and arguments.export_knowledge_base is None:
        LOGGER.error(
            "Provide --image, --folder, or --export-knowledge-base."
        )
        sys.exit(1)

    try:
        hazard_branch = HazardPredictionBranch()

        if arguments.export_knowledge_base is not None:
            HazardKnowledgeBaseManager.export_to_json(
                hazard_branch.knowledge_base, arguments.export_knowledge_base
            )

        if no_image_target:
            LOGGER.info("Knowledge base export completed successfully.")
            return

        class_names_override = resolve_class_names_from_phase_one()
        if class_names_override is not None:
            coverage_report = hazard_branch.verify_dataset_coverage(class_names_override)
            LOGGER.info(
                "Knowledge base coverage: %d/%d classes mapped. Unmapped: %s",
                coverage_report.mapped_classes,
                coverage_report.total_known_classes,
                coverage_report.unmapped_classes or "none",
            )

        pipeline_is_correct = run_pipeline_correctness_checks(
            hazard_branch.classifier, hazard_branch.knowledge_base
        )
        if not pipeline_is_correct:
            LOGGER.warning(
                "Pipeline correctness self-check reported issues; review "
                "the logs above before trusting these results."
            )

        perception_config = PerceptionConfig(
            model=ModelConfig(custom_weights_path=arguments.weights)
        )
        perception_engine = PerceptionEngine(
            perception_config, class_names_override=class_names_override
        )

        if arguments.image is not None:
            perception_results = [perception_engine.run_on_image(arguments.image)]
        else:
            perception_results = perception_engine.run_on_folder(arguments.folder)

        hazard_results = hazard_branch.assess_batch(perception_results)

        combined_distribution: Counter = Counter()
        for hazard_result in hazard_results:
            hazard_predictions = [
                annotated_detection.hazard_prediction
                for annotated_detection in hazard_result.hazard_annotated_detections
            ]
            category_distribution = (
                HazardKnowledgeBaseValidator.compute_hazard_category_distribution(
                    hazard_predictions
                )
            )
            combined_distribution.update(category_distribution)

            LOGGER.info(
                "Image '%s': %d object(s) hazard-assessed.",
                hazard_result.perception_result.image_path,
                len(hazard_result.hazard_annotated_detections),
            )

        HazardSummaryPrinter().print_distribution(combined_distribution)

        if arguments.export_json is not None:
            HazardResultExporter.export_to_json(hazard_results, arguments.export_json)

        LOGGER.info("Phase 2B hazard prediction run completed successfully.")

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
            "Unexpected error during hazard prediction run: %s", error
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
