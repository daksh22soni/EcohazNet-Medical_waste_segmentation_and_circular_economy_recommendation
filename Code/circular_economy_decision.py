"""
circular_economy_decision.py

Phase 6 — Circular Economy Decision Intelligence
EcoHazNet: A YOLO-Based Intelligent Framework for Medical Waste Segmentation,
Hazard Assessment, Carbon Credit Estimation, and Sustainable Recycling
Decision Support.

Purpose
-------
This module implements a multi-criteria decision framework that turns
Phase 5's environmental data into actionable circular-economy
recommendations for every detected object:

    1. Recycling Recommendation
    2. Reuse Recommendation
    3. Energy Recovery Recommendation
    4. Disposal Recommendation (the MWKB-mandated treatment floor)
    5. A single primary pathway, resolved via the standard waste
       hierarchy (Reuse > Recycling > Energy Recovery > Safe Disposal)
    6. Sustainability Score
    7. Decision Confidence
    8. Decision Explanation

Phase 5 Is the Only Environmental Authority -- Enforced by Import Structure
--------------------------------------------------------------------------------
This module imports ONLY data types from `carbon_intelligence.py`
(`SceneCarbonSummary`, `CarbonEnrichedObjectRecord`, `MWKBRecord`, and the
`normalize_hazard_category_token` utility). It does NOT import
`CarbonIntelligenceEngine`, `MWKBLoader`, `MWKBValidator`, or
`MWKBClassMapper` -- there is no code path in this module's core logic
capable of loading, reloading, or reinterpreting the MWKB spreadsheet.
Only `main()` (a CLI demonstration entry point, not part of Phase 6's
actual decision logic) imports `CarbonIntelligenceEngine`, purely to
produce a `SceneCarbonSummary` to feed in.

The Waste Hierarchy
--------------------
Rather than four independent, potentially contradictory recommendations,
one coherent `primary_recommended_pathway` is chosen using the standard
environmental management priority order: Reuse > Recycling > Energy
Recovery > Safe Disposal. All four sub-assessments are still reported with
their own verdict and rationale.

A Hard Safety Gate on Reuse
-------------------------------
Single-use infectious, sharps, pathological, and cytotoxic items are never
recommended for reuse, regardless of any carbon or cost advantage. This is
a hard rule evaluated before any scoring, not a weighted preference that
could be outvoted by other criteria. Reuse is only recommended when the
MWKB's own disposal pathway or treatment text indicates the item is
designed for return, refill, or component recovery.

Disposal Pathway Is a Floor, Not a Re-Derivation
------------------------------------------------------
`Preferred_Treatment` / `Disposal_Pathway` from the MWKB are treated as the
already-correct, mandated treatment. This module layers sustainability
recommendations on top of that floor; it never invents an alternative
disposal pathway.

Regulatory Category Is Disclosed, Not Encoded as Hard Logic
------------------------------------------------------------------
Per this project's own MWKB audit, no citable regulation backs the
`Regulatory_Category` field. This module surfaces it in every decision
explanation as a compliance disclosure, rather than encoding specific
regulatory rules that cannot be independently verified.

Modularity for a Future Learned Model
----------------------------------------
`DecisionModelBase` is an abstract interface. `RuleBasedDecisionModel` is
the current, fully functional implementation. `LearnedDecisionModel` is an
intentionally unimplemented extension point for a future model trained on
real facility outcome/cost data, which does not currently exist.

No Modifications to Prior Phases
------------------------------------
All eight prior files are unchanged. This module only imports and
composes their public interfaces.

Usage
-----
Standalone:
    python circular_economy_decision.py --image path/to/image.jpg
    python circular_economy_decision.py --folder path/to/images/ --output-dir runs/

As a library (used by Phase 7):
    from circular_economy_decision import CircularEconomyDecisionEngine

    engine = CircularEconomyDecisionEngine()
    decisions = engine.decide_frame(carbon_summary)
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
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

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

# --- Project Imports (Phase 1 through Phase 5) ---
# Deliberately limited to Phase 5's data contracts only. See this
# module's docstring: no engine/loader/validator class is imported here.
from dataset_verification import configure_logging
from carbon_intelligence import (
    CarbonEnrichedObjectRecord,
    MWKBRecord,
    SceneCarbonSummary,
    normalize_hazard_category_token,
)


# ======================================================================
# 2. GLOBAL CONSTANTS
# ======================================================================

# Module-level logger.
LOGGER: logging.Logger = logging.getLogger("circular_economy_decision")

# Default filename for decision report JSON/CSV export.
DEFAULT_DECISION_JSON_FILENAME: str = "circular_economy_decisions.json"
DEFAULT_DECISION_CSV_FILENAME: str = "circular_economy_decision_ledger.csv"


class RecommendationVerdict(str, Enum):
    """Verdict for a single circular-economy option (recycling, reuse, etc.)."""

    RECOMMENDED = "Recommended"
    CONDITIONALLY_RECOMMENDED = "Conditionally Recommended"
    NOT_RECOMMENDED = "Not Recommended"


class CircularEconomyTier(str, Enum):
    """
    Waste hierarchy tiers, in priority order (highest first): Reuse,
    Recycling, Energy Recovery, Safe Disposal. Exactly one tier is chosen
    as `primary_recommended_pathway` per object.
    """

    REUSE = "Reuse"
    RECYCLING = "Recycling"
    ENERGY_RECOVERY = "Energy Recovery"
    SAFE_DISPOSAL = "Safe Disposal"


# Hazard severity levels (from the MWKB's own vocabulary) treated as
# safety-critical for the reuse gate.
SAFETY_CRITICAL_HAZARD_LEVELS: FrozenSet[str] = frozenset({"HIGH", "CRITICAL"})

# MWKB hazard categories (normalized) for which single-use infection
# control principles apply -- reuse is never recommended for these,
# regardless of any other criterion.
SINGLE_USE_INFECTION_CONTROL_CATEGORIES: FrozenSet[str] = frozenset(
    {"INFECTIOUS", "SHARPS", "PATHOLOGICAL", "CYTOTOXIC"}
)

# Substrings in a disposal pathway or preferred treatment that indicate
# the item is designed for return, refill, or component recovery rather
# than single use.
REUSE_INDICATING_PATHWAY_KEYWORDS: Tuple[str, ...] = (
    "return_to_supplier",
    "reuse",
    "refill",
    "component_recovery",
)

# Data-quality confidence (MWKB `Data_Confidence`) mapped to a numeric
# weight for the decision confidence composite.
DATA_CONFIDENCE_WEIGHT: Dict[str, float] = {
    "VERIFIED": 1.0,
    "MODERATE": 0.6,
    "LOW": 0.3,
}

# Phase 4 trust indicator mapped to a numeric weight for the decision
# confidence composite.
TRUST_INDICATOR_WEIGHT: Dict[str, float] = {
    "TRUSTED": 1.0,
    "REVIEW RECOMMENDED": 0.5,
    "UNRELIABLE": 0.1,
}

# Default weights for the environmental sustainability score. Must sum to
# roughly 1.0. Documented engineering defaults, not empirically calibrated.
DEFAULT_SUSTAINABILITY_SCORE_WEIGHTS: Dict[str, float] = {
    "reuse": 0.30,
    "recycling_rate": 0.35,
    "emissions_offset": 0.25,
    "energy_recovery": 0.10,
}

# Display colors per primary pathway, for visualization.
PATHWAY_DISPLAY_COLORS: Dict[str, Tuple[int, int, int]] = {
    CircularEconomyTier.REUSE.value: (255, 0, 255),
    CircularEconomyTier.RECYCLING.value: (0, 200, 0),
    CircularEconomyTier.ENERGY_RECOVERY.value: (0, 165, 255),
    CircularEconomyTier.SAFE_DISPOSAL.value: (128, 128, 128),
}


# ======================================================================
# 3. CONFIGURATION
# ======================================================================

@dataclass(frozen=True)
class DecisionEngineConfig:
    """
    Configuration for the Phase 6 decision engine.

    Attributes:
        high_recycling_rate_threshold_percent: Recycling rate at or above
            which recycling is unconditionally `RECOMMENDED` (rather than
            `CONDITIONALLY_RECOMMENDED`).
        sustainability_score_weights: Weight of each of the four
            components ("reuse", "recycling_rate", "emissions_offset",
            "energy_recovery") in the environmental sustainability score.
        hazard_conflict_confidence_penalty: Amount subtracted from
            decision confidence when Phase 5's
            `hazard_classification_conflict` flag is set.
    """

    high_recycling_rate_threshold_percent: float = 60.0
    sustainability_score_weights: Dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_SUSTAINABILITY_SCORE_WEIGHTS)
    )
    hazard_conflict_confidence_penalty: float = 0.15


# ----------------------------------------------------------------------
# Output Contract Dataclasses
# ----------------------------------------------------------------------
# These are the objects Phase 7 must depend on.
# ----------------------------------------------------------------------

@dataclass
class RecyclingRecommendation:
    """
    Recycling assessment for a single object.

    Attributes:
        verdict: Overall recommendation verdict.
        recycling_rate_percent: The MWKB's recycling rate for this class,
            carried through for display.
        rationale: Human-readable justification.
    """

    verdict: RecommendationVerdict
    recycling_rate_percent: float
    rationale: str


@dataclass
class ReuseRecommendation:
    """
    Reuse assessment for a single object.

    Attributes:
        verdict: Overall recommendation verdict. Never `RECOMMENDED` for
            single-use infection-control-restricted or high/critical
            severity items -- see this module's docstring.
        rationale: Human-readable justification.
    """

    verdict: RecommendationVerdict
    rationale: str


@dataclass
class EnergyRecoveryRecommendation:
    """
    Energy recovery assessment for a single object.

    Attributes:
        verdict: Overall recommendation verdict.
        calorific_value_mj_per_kg: The MWKB's calorific value for this
            class, carried through for display.
        gross_energy_content_mj: `unit_weight_kg * calorific_value_mj_per_kg`.
            Explicitly gross thermal content, not net recoverable energy
            -- the MWKB provides no conversion efficiency parameter (see
            `carbon_intelligence.py`'s docstring).
        rationale: Human-readable justification.
    """

    verdict: RecommendationVerdict
    calorific_value_mj_per_kg: float
    gross_energy_content_mj: float
    rationale: str


@dataclass
class DisposalRecommendation:
    """
    The mandated disposal treatment for a single object, taken directly
    from the MWKB (via Phase 5) as the safety/regulatory floor.

    Attributes:
        mandated_treatment: MWKB `Preferred_Treatment`.
        mandated_pathway: MWKB `Disposal_Pathway`.
        rationale: Human-readable justification, including a regulatory
            compliance disclosure.
    """

    mandated_treatment: str
    mandated_pathway: str
    rationale: str


@dataclass
class ObjectDecisionRecord:
    """
    Complete circular-economy decision for a single detected object.

    Attributes:
        carbon_record: The originating Phase 5 carbon-enriched object
            record, unmodified.
        recycling_recommendation: Recycling assessment.
        reuse_recommendation: Reuse assessment.
        energy_recovery_recommendation: Energy recovery assessment.
        disposal_recommendation: Mandated disposal treatment.
        primary_recommended_pathway: The single winning waste-hierarchy
            tier for this object.
        sustainability_score: Environmental sustainability score in
            [0, 1] (higher is better).
        decision_confidence: Confidence in this decision in [0, 1].
        decision_explanation: Human-readable justification for the
            overall decision.
    """

    carbon_record: CarbonEnrichedObjectRecord
    recycling_recommendation: RecyclingRecommendation
    reuse_recommendation: ReuseRecommendation
    energy_recovery_recommendation: EnergyRecoveryRecommendation
    disposal_recommendation: DisposalRecommendation
    primary_recommended_pathway: CircularEconomyTier
    sustainability_score: float
    decision_confidence: float
    decision_explanation: str

    @property
    def class_id(self) -> int:
        """Pass-through to the underlying carbon record's class ID."""
        return self.carbon_record.class_id

    @property
    def class_name(self) -> str:
        """Pass-through to the underlying carbon record's class name."""
        return self.carbon_record.class_name


@dataclass
class SceneDecisionSummary:
    """
    Phase 6's standardized output for a single image. Phase 7 should
    consume this and this alone.

    Attributes:
        image_path: Source image path, if any.
        object_decisions: Every object's complete decision record.
        scene_average_sustainability_score: Mean sustainability score
            across `object_decisions`.
        scene_average_decision_confidence: Mean decision confidence
            across `object_decisions`.
        primary_pathway_distribution: Waste hierarchy tier -> object count.
        total_object_carbon_footprint_kg_co2e: Passed through from Phase 5
            for convenience/traceability.
        total_estimated_avoided_emissions_kg_co2e: Passed through from
            Phase 5 for convenience/traceability.
        associated_scene_risk_level: Passed through from Phase 3C, via
            Phase 5, for traceability.
        mwkb_source_path: Passed through from Phase 5 for traceability.
            Phase 6 never opens this file itself.
    """

    image_path: Optional[Path]
    object_decisions: List[ObjectDecisionRecord]
    scene_average_sustainability_score: float
    scene_average_decision_confidence: float
    primary_pathway_distribution: Dict[str, int]
    total_object_carbon_footprint_kg_co2e: float
    total_estimated_avoided_emissions_kg_co2e: float
    associated_scene_risk_level: Optional[str]
    mwkb_source_path: Path


# ======================================================================
# 4. LOGGER INITIALIZATION
# ======================================================================
# Logging configuration is reused from Phase 1 (`configure_logging`) via
# the existing import chain, not duplicated here. See `main()`.
# ======================================================================


# ======================================================================
# 5. UTILITY FUNCTIONS
# ======================================================================

def validate_decision_engine_config(config: DecisionEngineConfig) -> bool:
    """
    Verify a `DecisionEngineConfig` is internally consistent.

    Args:
        config: The configuration to validate.

    Returns:
        True if every check passed; False otherwise (details are logged).
    """
    all_checks_passed = True

    required_weight_names = {"reuse", "recycling_rate", "emissions_offset", "energy_recovery"}
    missing_weight_names = required_weight_names - set(config.sustainability_score_weights.keys())
    if missing_weight_names:
        LOGGER.error(
            "Decision engine config is missing sustainability weight(s) "
            "for: %s",
            sorted(missing_weight_names),
        )
        all_checks_passed = False

    total_weight = sum(config.sustainability_score_weights.values())
    if abs(total_weight - 1.0) > 1e-6:
        LOGGER.warning(
            "Sustainability score weights sum to %.4f, not 1.0. Scores "
            "may not stay within the expected [0, 1] range.",
            total_weight,
        )

    if not (0.0 <= config.hazard_conflict_confidence_penalty <= 1.0):
        LOGGER.error(
            "hazard_conflict_confidence_penalty must be in [0, 1], got %.4f.",
            config.hazard_conflict_confidence_penalty,
        )
        all_checks_passed = False

    return all_checks_passed


# ======================================================================
# 6. DATASET PROCESSING
# ======================================================================
# Not applicable. Phase 6 consumes only Phase 5's already-computed,
# already-validated environmental outputs -- see this module's docstring.
# ======================================================================


# ======================================================================
# 7. CORE CLASSES
# ======================================================================

def evaluate_reuse(mwkb_record: MWKBRecord) -> ReuseRecommendation:
    """
    Assess whether an object should be recommended for reuse.

    A hard safety gate applies before any other consideration: single-use
    infection-control-restricted categories, and any High/Critical
    severity item, are never recommended for reuse regardless of any
    carbon or cost advantage.

    Args:
        mwkb_record: The MWKB record for the object's class.

    Returns:
        A `ReuseRecommendation`.
    """
    hazard_level_token = mwkb_record.hazard_level.strip().upper()
    hazard_category_token = normalize_hazard_category_token(mwkb_record.hazard_category)

    is_infection_control_restricted = (
        hazard_category_token in SINGLE_USE_INFECTION_CONTROL_CATEGORIES
    )
    is_high_severity = hazard_level_token in SAFETY_CRITICAL_HAZARD_LEVELS

    if is_infection_control_restricted or is_high_severity:
        return ReuseRecommendation(
            verdict=RecommendationVerdict.NOT_RECOMMENDED,
            rationale=(
                f"Reuse is not recommended: '{mwkb_record.waste_class}' is "
                f"classified {mwkb_record.hazard_category}/{mwkb_record.hazard_level}. "
                "Reusing single-use or high-severity hazardous items poses "
                "an infection control or injury risk and is out of scope "
                "for this engine's optimization, regardless of any carbon "
                "or cost benefit."
            ),
        )

    pathway_text = f"{mwkb_record.disposal_pathway} {mwkb_record.preferred_treatment}".lower()
    if any(keyword in pathway_text for keyword in REUSE_INDICATING_PATHWAY_KEYWORDS):
        return ReuseRecommendation(
            verdict=RecommendationVerdict.RECOMMENDED,
            rationale=(
                f"MWKB disposal pathway ('{mwkb_record.disposal_pathway}') "
                f"or preferred treatment ('{mwkb_record.preferred_treatment}') "
                "indicates this item is designed for return, refill, or "
                "component recovery rather than single use."
            ),
        )

    return ReuseRecommendation(
        verdict=RecommendationVerdict.NOT_RECOMMENDED,
        rationale=(
            "No MWKB signal indicates this item is designed for reuse "
            "(no return/refill/component-recovery pathway found)."
        ),
    )


def evaluate_recycling(
    mwkb_record: MWKBRecord, config: DecisionEngineConfig
) -> RecyclingRecommendation:
    """
    Assess whether an object should be recommended for recycling.

    Args:
        mwkb_record: The MWKB record for the object's class.
        config: Decision engine configuration.

    Returns:
        A `RecyclingRecommendation`.
    """
    if mwkb_record.recycling_rate_percent <= 0.0:
        return RecyclingRecommendation(
            verdict=RecommendationVerdict.NOT_RECOMMENDED,
            recycling_rate_percent=mwkb_record.recycling_rate_percent,
            rationale=f"MWKB recycling rate is 0% for '{mwkb_record.waste_class}'.",
        )

    hazard_level_token = mwkb_record.hazard_level.strip().upper()
    if hazard_level_token in SAFETY_CRITICAL_HAZARD_LEVELS:
        return RecyclingRecommendation(
            verdict=RecommendationVerdict.CONDITIONALLY_RECOMMENDED,
            recycling_rate_percent=mwkb_record.recycling_rate_percent,
            rationale=(
                f"MWKB reports a {mwkb_record.recycling_rate_percent:.0f}% "
                f"recycling rate, but this material is "
                f"{mwkb_record.hazard_level} severity "
                f"({mwkb_record.hazard_category}). Recycling is only "
                f"appropriate after the mandated treatment "
                f"('{mwkb_record.preferred_treatment}') is complete, not as "
                "a substitute for it."
            ),
        )

    verdict = (
        RecommendationVerdict.RECOMMENDED
        if mwkb_record.recycling_rate_percent >= config.high_recycling_rate_threshold_percent
        else RecommendationVerdict.CONDITIONALLY_RECOMMENDED
    )

    return RecyclingRecommendation(
        verdict=verdict,
        recycling_rate_percent=mwkb_record.recycling_rate_percent,
        rationale=(
            f"MWKB reports a {mwkb_record.recycling_rate_percent:.0f}% "
            f"recycling rate for '{mwkb_record.waste_class}' with "
            f"preferred treatment '{mwkb_record.preferred_treatment}'."
        ),
    )


def evaluate_energy_recovery(mwkb_record: MWKBRecord) -> EnergyRecoveryRecommendation:
    """
    Assess whether an object should be recommended for energy recovery.

    Args:
        mwkb_record: The MWKB record for the object's class.

    Returns:
        An `EnergyRecoveryRecommendation`.
    """
    if not mwkb_record.energy_recovery_potential:
        return EnergyRecoveryRecommendation(
            verdict=RecommendationVerdict.NOT_RECOMMENDED,
            calorific_value_mj_per_kg=mwkb_record.calorific_value_mj_per_kg,
            gross_energy_content_mj=0.0,
            rationale="MWKB reports no energy recovery potential for this material.",
        )

    gross_energy_content_mj = (
        mwkb_record.unit_weight_kg * mwkb_record.calorific_value_mj_per_kg
    )
    potential_token = mwkb_record.energy_recovery_potential.strip().upper()
    verdict = (
        RecommendationVerdict.RECOMMENDED
        if potential_token == "HIGH"
        else RecommendationVerdict.CONDITIONALLY_RECOMMENDED
    )

    return EnergyRecoveryRecommendation(
        verdict=verdict,
        calorific_value_mj_per_kg=mwkb_record.calorific_value_mj_per_kg,
        gross_energy_content_mj=gross_energy_content_mj,
        rationale=(
            f"MWKB reports '{mwkb_record.energy_recovery_potential}' "
            f"energy recovery potential "
            f"({mwkb_record.calorific_value_mj_per_kg:.1f} MJ/kg gross "
            "calorific value; actual recoverable energy depends on "
            "combustion technology and efficiency, which the MWKB does "
            "not specify)."
        ),
    )


def evaluate_disposal(mwkb_record: MWKBRecord) -> DisposalRecommendation:
    """
    Report the MWKB-mandated disposal treatment for an object.

    Args:
        mwkb_record: The MWKB record for the object's class.

    Returns:
        A `DisposalRecommendation`.
    """
    return DisposalRecommendation(
        mandated_treatment=mwkb_record.preferred_treatment,
        mandated_pathway=mwkb_record.disposal_pathway,
        rationale=(
            f"MWKB-mandated treatment for '{mwkb_record.waste_class}' "
            f"({mwkb_record.hazard_category}/{mwkb_record.hazard_level}): "
            f"'{mwkb_record.preferred_treatment}' via "
            f"'{mwkb_record.disposal_pathway}'. Regulatory category: "
            f"'{mwkb_record.regulatory_category}' -- final treatment must "
            "comply with applicable local regulations; this engine does "
            "not independently verify regulatory compliance."
        ),
    )


def resolve_primary_pathway(
    reuse_recommendation: ReuseRecommendation,
    recycling_recommendation: RecyclingRecommendation,
    energy_recovery_recommendation: EnergyRecoveryRecommendation,
) -> CircularEconomyTier:
    """
    Resolve the single primary recommended pathway using the standard
    waste hierarchy: Reuse > Recycling > Energy Recovery > Safe Disposal.

    Args:
        reuse_recommendation: The object's reuse assessment.
        recycling_recommendation: The object's recycling assessment.
        energy_recovery_recommendation: The object's energy recovery
            assessment.

    Returns:
        The winning `CircularEconomyTier`.
    """
    if reuse_recommendation.verdict == RecommendationVerdict.RECOMMENDED:
        return CircularEconomyTier.REUSE

    if recycling_recommendation.verdict in (
        RecommendationVerdict.RECOMMENDED,
        RecommendationVerdict.CONDITIONALLY_RECOMMENDED,
    ):
        return CircularEconomyTier.RECYCLING

    if energy_recovery_recommendation.verdict in (
        RecommendationVerdict.RECOMMENDED,
        RecommendationVerdict.CONDITIONALLY_RECOMMENDED,
    ):
        return CircularEconomyTier.ENERGY_RECOVERY

    return CircularEconomyTier.SAFE_DISPOSAL


def compute_sustainability_score(
    mwkb_record: MWKBRecord,
    carbon_record: CarbonEnrichedObjectRecord,
    primary_pathway: CircularEconomyTier,
    config: DecisionEngineConfig,
) -> float:
    """
    Compute an environmental sustainability score for an object's
    resolved decision.

    Args:
        mwkb_record: The MWKB record for the object's class.
        carbon_record: The Phase 5 carbon-enriched object record.
        primary_pathway: The resolved primary waste-hierarchy tier.
        config: Decision engine configuration.

    Returns:
        A sustainability score in [0, 1].
    """
    recycling_component = mwkb_record.recycling_rate_percent / 100.0

    if carbon_record.object_carbon_footprint_kg_co2e > 0.0:
        emissions_offset_component = min(
            1.0,
            carbon_record.estimated_avoided_emissions_kg_co2e
            / carbon_record.object_carbon_footprint_kg_co2e,
        )
    else:
        emissions_offset_component = 0.0

    energy_recovery_component = (
        1.0 if primary_pathway == CircularEconomyTier.ENERGY_RECOVERY else 0.0
    )
    reuse_component = 1.0 if primary_pathway == CircularEconomyTier.REUSE else 0.0

    weights = config.sustainability_score_weights
    sustainability_score = (
        weights.get("reuse", 0.0) * reuse_component
        + weights.get("recycling_rate", 0.0) * recycling_component
        + weights.get("emissions_offset", 0.0) * emissions_offset_component
        + weights.get("energy_recovery", 0.0) * energy_recovery_component
    )

    return min(1.0, max(0.0, sustainability_score))


def compute_decision_confidence(
    carbon_record: CarbonEnrichedObjectRecord, config: DecisionEngineConfig
) -> float:
    """
    Compute confidence in an object's decision, combining MWKB data
    quality, detection confidence, optional Phase 4 trust, and a penalty
    for hazard classification conflicts between the MWKB and Phase 2B.

    Args:
        carbon_record: The Phase 5 carbon-enriched object record.
        config: Decision engine configuration.

    Returns:
        A decision confidence score in [0, 1].
    """
    data_confidence_component = DATA_CONFIDENCE_WEIGHT.get(
        carbon_record.mwkb_record.data_confidence.strip().upper(), 0.5
    )
    detection_confidence_component = carbon_record.source_object.detection_confidence

    confidence_components = [data_confidence_component, detection_confidence_component]

    if carbon_record.trust_indicator is not None:
        uncertainty_component = TRUST_INDICATOR_WEIGHT.get(
            carbon_record.trust_indicator.strip().upper(), 0.5
        )
        confidence_components.append(uncertainty_component)

    base_confidence = sum(confidence_components) / len(confidence_components)

    conflict_penalty = (
        config.hazard_conflict_confidence_penalty
        if carbon_record.hazard_classification_conflict
        else 0.0
    )

    return min(1.0, max(0.0, base_confidence - conflict_penalty))


def generate_decision_explanation(
    mwkb_record: MWKBRecord,
    reuse_recommendation: ReuseRecommendation,
    recycling_recommendation: RecyclingRecommendation,
    energy_recovery_recommendation: EnergyRecoveryRecommendation,
    disposal_recommendation: DisposalRecommendation,
    primary_pathway: CircularEconomyTier,
    sustainability_score: float,
    decision_confidence: float,
    hazard_classification_conflict: bool,
) -> str:
    """
    Build a human-readable justification for an object's full decision.

    Args:
        mwkb_record: The MWKB record for the object's class.
        reuse_recommendation: The object's reuse assessment.
        recycling_recommendation: The object's recycling assessment.
        energy_recovery_recommendation: The object's energy recovery
            assessment.
        disposal_recommendation: The object's mandated disposal treatment.
        primary_pathway: The resolved primary waste-hierarchy tier.
        sustainability_score: The computed sustainability score.
        decision_confidence: The computed decision confidence.
        hazard_classification_conflict: Whether the MWKB and Phase 2B
            hazard classifications disagree for this object.

    Returns:
        A multi-sentence human-readable explanation string.
    """
    explanation_sentences = [
        f"Primary recommended pathway: {primary_pathway.value}.",
        f"Sustainability score: {sustainability_score:.2f}. "
        f"Decision confidence: {decision_confidence:.2f}.",
        disposal_recommendation.rationale,
    ]

    if primary_pathway == CircularEconomyTier.REUSE:
        explanation_sentences.append(reuse_recommendation.rationale)
    elif primary_pathway == CircularEconomyTier.RECYCLING:
        explanation_sentences.append(recycling_recommendation.rationale)
    elif primary_pathway == CircularEconomyTier.ENERGY_RECOVERY:
        explanation_sentences.append(energy_recovery_recommendation.rationale)

    if hazard_classification_conflict:
        explanation_sentences.append(
            "Note: the MWKB's hazard classification for this item "
            "disagrees with the WHO hazard classification computed "
            "during detection (Phase 2B); decision confidence has been "
            "reduced accordingly."
        )

    return " ".join(explanation_sentences)


class DecisionModelBase(ABC):
    """
    Abstract interface for the circular-economy decision model, so the
    current rule-based scorer can be swapped for a future data-driven
    model (trained on real facility outcome/cost data, which does not
    currently exist) without changing any caller code.
    """

    @abstractmethod
    def decide(self, carbon_record: CarbonEnrichedObjectRecord) -> ObjectDecisionRecord:
        """
        Produce a complete circular-economy decision for one object.

        Args:
            carbon_record: The Phase 5 carbon-enriched object record.

        Returns:
            An `ObjectDecisionRecord`.
        """
        raise NotImplementedError


class RuleBasedDecisionModel(DecisionModelBase):
    """
    Deterministic, multi-criteria rule-based decision model. This is
    EcoHazNet's current, fully functional decision engine. See this
    module's docstring for the waste hierarchy and safety gate rules.
    """

    def __init__(self, config: Optional[DecisionEngineConfig] = None) -> None:
        """
        Args:
            config: Decision engine configuration. Defaults are used if
                omitted.
        """
        self._config = config or DecisionEngineConfig()
        if not validate_decision_engine_config(self._config):
            LOGGER.warning(
                "Decision engine configuration failed validation; "
                "proceeding, but results may be unreliable."
            )

    def decide(self, carbon_record: CarbonEnrichedObjectRecord) -> ObjectDecisionRecord:
        """
        Produce a complete circular-economy decision for one object.

        Args:
            carbon_record: The Phase 5 carbon-enriched object record.

        Returns:
            An `ObjectDecisionRecord`.
        """
        mwkb_record = carbon_record.mwkb_record

        reuse_recommendation = evaluate_reuse(mwkb_record)
        recycling_recommendation = evaluate_recycling(mwkb_record, self._config)
        energy_recovery_recommendation = evaluate_energy_recovery(mwkb_record)
        disposal_recommendation = evaluate_disposal(mwkb_record)

        primary_pathway = resolve_primary_pathway(
            reuse_recommendation, recycling_recommendation, energy_recovery_recommendation
        )

        sustainability_score = compute_sustainability_score(
            mwkb_record, carbon_record, primary_pathway, self._config
        )
        decision_confidence = compute_decision_confidence(carbon_record, self._config)

        decision_explanation = generate_decision_explanation(
            mwkb_record,
            reuse_recommendation,
            recycling_recommendation,
            energy_recovery_recommendation,
            disposal_recommendation,
            primary_pathway,
            sustainability_score,
            decision_confidence,
            carbon_record.hazard_classification_conflict,
        )

        return ObjectDecisionRecord(
            carbon_record=carbon_record,
            recycling_recommendation=recycling_recommendation,
            reuse_recommendation=reuse_recommendation,
            energy_recovery_recommendation=energy_recovery_recommendation,
            disposal_recommendation=disposal_recommendation,
            primary_recommended_pathway=primary_pathway,
            sustainability_score=sustainability_score,
            decision_confidence=decision_confidence,
            decision_explanation=decision_explanation,
        )


@dataclass(frozen=True)
class LearnedDecisionModelConfig:
    """
    Placeholder configuration for a future data-driven decision model.

    Attributes:
        checkpoint_path: Path to a trained decision model checkpoint.
    """

    checkpoint_path: Optional[Path] = None


class LearnedDecisionModel(DecisionModelBase):
    """
    Extension point for a future data-driven decision model, trained on
    real facility outcome and cost data.

    Intentionally unimplemented: no such dataset exists for this project.
    Once it does, `decide()` can be completed without changing
    `DecisionModelBase` or any Phase 7 code.
    """

    def __init__(self, model_config: LearnedDecisionModelConfig) -> None:
        """
        Args:
            model_config: Configuration for the future learned model.

        Raises:
            NotImplementedError: Always, until a facility outcome/cost
                dataset exists.
        """
        self._model_config = model_config
        raise NotImplementedError(
            "LearnedDecisionModel cannot be constructed yet: no facility "
            "outcome/cost dataset is available. Use RuleBasedDecisionModel "
            "instead."
        )

    def decide(self, carbon_record: CarbonEnrichedObjectRecord) -> ObjectDecisionRecord:
        """
        Not implemented. See class docstring.

        Raises:
            NotImplementedError: Always, until a facility outcome/cost
                dataset exists.
        """
        raise NotImplementedError(
            "LearnedDecisionModel.decide() is not implemented: no facility "
            "outcome/cost dataset is available."
        )


# ======================================================================
# 8. TRAINING FUNCTIONS
# ======================================================================
# Not applicable. See `LearnedDecisionModel`'s docstring: no facility
# outcome/cost dataset exists to train against.
# ======================================================================


# ======================================================================
# 9. VALIDATION FUNCTIONS
# ======================================================================
# `validate_decision_engine_config()` (Section 5) validates the rule
# engine's configuration. No statistical validation is performed, since
# no facility outcome ground truth exists to validate recommendations
# against -- this is a transparent, configurable policy, not a
# supervised prediction.
# ======================================================================


# ======================================================================
# 10. TESTING FUNCTIONS
# ======================================================================

def verify_object_decision_integrity(decision_record: ObjectDecisionRecord) -> bool:
    """
    Run deterministic self-checks confirming an object decision record is
    internally consistent. This is a pipeline correctness check.

    Args:
        decision_record: The decision record to verify.

    Returns:
        True if every check passed; False otherwise (details are logged).
    """
    all_checks_passed = True

    if not (0.0 <= decision_record.sustainability_score <= 1.0 + 1e-9):
        LOGGER.error(
            "Sustainability score out of range for class '%s'.",
            decision_record.class_name,
        )
        all_checks_passed = False

    if not (0.0 <= decision_record.decision_confidence <= 1.0 + 1e-9):
        LOGGER.error(
            "Decision confidence out of range for class '%s'.",
            decision_record.class_name,
        )
        all_checks_passed = False

    if not isinstance(decision_record.primary_recommended_pathway, CircularEconomyTier):
        LOGGER.error(
            "Invalid primary pathway type for class '%s'.", decision_record.class_name
        )
        all_checks_passed = False

    pathway_verdict_map = {
        CircularEconomyTier.REUSE: decision_record.reuse_recommendation.verdict,
        CircularEconomyTier.RECYCLING: decision_record.recycling_recommendation.verdict,
        CircularEconomyTier.ENERGY_RECOVERY: decision_record.energy_recovery_recommendation.verdict,
    }
    chosen_verdict = pathway_verdict_map.get(decision_record.primary_recommended_pathway)
    if chosen_verdict is not None and chosen_verdict == RecommendationVerdict.NOT_RECOMMENDED:
        LOGGER.error(
            "Primary pathway '%s' selected for class '%s' but its own "
            "verdict is NOT_RECOMMENDED -- hierarchy resolution bug.",
            decision_record.primary_recommended_pathway.value,
            decision_record.class_name,
        )
        all_checks_passed = False

    if not decision_record.disposal_recommendation.mandated_pathway:
        LOGGER.error(
            "Missing mandated disposal pathway for class '%s'.",
            decision_record.class_name,
        )
        all_checks_passed = False

    return all_checks_passed


# ======================================================================
# 11. INFERENCE FUNCTIONS
# ======================================================================
# Decision inference is performed by `RuleBasedDecisionModel.decide()`
# (Section 7). No additional standalone inference functions are needed.
# ======================================================================


# ======================================================================
# 12. VISUALIZATION FUNCTIONS
# ======================================================================

class DecisionVisualizer:
    """Draws each object's primary recommended pathway onto an image."""

    def draw(self, image: np.ndarray, summary: SceneDecisionSummary) -> np.ndarray:
        """
        Render every object's primary pathway onto a copy of the
        original image.

        Args:
            image: Original (H, W, 3) RGB image.
            summary: The scene decision summary to visualize.

        Returns:
            An annotated copy of the input image.
        """
        annotated_image = image.copy()

        for decision_record in summary.object_decisions:
            x_min, y_min, x_max, y_max = [
                int(round(value))
                for value in decision_record.carbon_record.source_object.bounding_box_xyxy
            ]
            color = PATHWAY_DISPLAY_COLORS.get(
                decision_record.primary_recommended_pathway.value, (255, 255, 255)
            )

            cv2.rectangle(
                annotated_image, (x_min, y_min), (x_max, y_max), color, thickness=2
            )
            label_text = (
                f"{decision_record.class_name} "
                f"[{decision_record.primary_recommended_pathway.value}] "
                f"sust={decision_record.sustainability_score:.2f}"
            )
            cv2.putText(
                annotated_image, label_text, (x_min, max(y_min - 8, 0)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, thickness=1,
            )

        return annotated_image


class DecisionSummaryPrinter:
    """Renders a `SceneDecisionSummary` as readable console output."""

    def __init__(self, use_rich: bool = True) -> None:
        """
        Args:
            use_rich: Whether to use the `rich` library for formatted
                tables. Falls back to plain logging if unavailable.
        """
        self._use_rich = use_rich and RICH_AVAILABLE
        self._console = Console() if self._use_rich else None

    def print_summary(self, summary: SceneDecisionSummary) -> None:
        """
        Print a scene decision summary.

        Args:
            summary: The scene decision summary to display.
        """
        if not self._use_rich:
            LOGGER.info(
                "Decision summary for '%s': objects=%d "
                "avg_sustainability=%.3f avg_confidence=%.3f "
                "pathway_distribution=%s",
                summary.image_path,
                len(summary.object_decisions),
                summary.scene_average_sustainability_score,
                summary.scene_average_decision_confidence,
                summary.primary_pathway_distribution,
            )
            return

        overview_table = Table(title=f"Circular Economy Decisions: {summary.image_path}")
        overview_table.add_column("Metric")
        overview_table.add_column("Value", justify="right")
        overview_table.add_row("Objects Decided", str(len(summary.object_decisions)))
        overview_table.add_row(
            "Avg. Sustainability Score",
            f"{summary.scene_average_sustainability_score:.3f}",
        )
        overview_table.add_row(
            "Avg. Decision Confidence",
            f"{summary.scene_average_decision_confidence:.3f}",
        )
        overview_table.add_row(
            "Total Carbon Footprint (kg CO2e)",
            f"{summary.total_object_carbon_footprint_kg_co2e:.3f}",
        )
        overview_table.add_row(
            "Total Estimated Avoided Emissions (kg CO2e)",
            f"{summary.total_estimated_avoided_emissions_kg_co2e:.3f}",
        )
        self._console.print(overview_table)

        pathway_table = Table(title="Primary Pathway Distribution")
        pathway_table.add_column("Pathway")
        pathway_table.add_column("Count", justify="right")
        for pathway_name, count in sorted(
            summary.primary_pathway_distribution.items(), key=lambda item: item[1], reverse=True
        ):
            pathway_table.add_row(pathway_name, str(count))
        self._console.print(pathway_table)


# ======================================================================
# 13. CHECKPOINT FUNCTIONS
# ======================================================================
# For this phase, "checkpoint" is repurposed as durable export of
# decision data (JSON and a per-object CSV ledger), since there is no
# trainable model state to persist.
# ======================================================================

class DecisionReportExporter:
    """Exports `SceneDecisionSummary` objects for Phase 7 and reporting."""

    @staticmethod
    def to_serializable_dict(summary: SceneDecisionSummary) -> Dict[str, Any]:
        """
        Convert a `SceneDecisionSummary` into a JSON-serializable dict.

        Args:
            summary: The scene decision summary to convert.

        Returns:
            A nested dictionary representation.
        """
        return {
            "image_path": str(summary.image_path) if summary.image_path else None,
            "mwkb_source_path": str(summary.mwkb_source_path),
            "associated_scene_risk_level": summary.associated_scene_risk_level,
            "scene_average_sustainability_score": summary.scene_average_sustainability_score,
            "scene_average_decision_confidence": summary.scene_average_decision_confidence,
            "primary_pathway_distribution": summary.primary_pathway_distribution,
            "total_object_carbon_footprint_kg_co2e": summary.total_object_carbon_footprint_kg_co2e,
            "total_estimated_avoided_emissions_kg_co2e": summary.total_estimated_avoided_emissions_kg_co2e,
            "object_decisions": [
                {
                    "class_id": record.class_id,
                    "class_name": record.class_name,
                    "primary_recommended_pathway": record.primary_recommended_pathway.value,
                    "sustainability_score": record.sustainability_score,
                    "decision_confidence": record.decision_confidence,
                    "decision_explanation": record.decision_explanation,
                    "recycling_recommendation": {
                        "verdict": record.recycling_recommendation.verdict.value,
                        "recycling_rate_percent": record.recycling_recommendation.recycling_rate_percent,
                        "rationale": record.recycling_recommendation.rationale,
                    },
                    "reuse_recommendation": {
                        "verdict": record.reuse_recommendation.verdict.value,
                        "rationale": record.reuse_recommendation.rationale,
                    },
                    "energy_recovery_recommendation": {
                        "verdict": record.energy_recovery_recommendation.verdict.value,
                        "calorific_value_mj_per_kg": record.energy_recovery_recommendation.calorific_value_mj_per_kg,
                        "gross_energy_content_mj": record.energy_recovery_recommendation.gross_energy_content_mj,
                        "rationale": record.energy_recovery_recommendation.rationale,
                    },
                    "disposal_recommendation": {
                        "mandated_treatment": record.disposal_recommendation.mandated_treatment,
                        "mandated_pathway": record.disposal_recommendation.mandated_pathway,
                        "rationale": record.disposal_recommendation.rationale,
                    },
                    "hazard_classification_conflict": record.carbon_record.hazard_classification_conflict,
                    "object_carbon_footprint_kg_co2e": record.carbon_record.object_carbon_footprint_kg_co2e,
                    "estimated_avoided_emissions_kg_co2e": record.carbon_record.estimated_avoided_emissions_kg_co2e,
                }
                for record in summary.object_decisions
            ],
        }

    @staticmethod
    def export_to_json(summaries: List[SceneDecisionSummary], output_path: Path) -> None:
        """
        Export multiple scene decision summaries to a JSON file.

        Args:
            summaries: Scene decision summaries to export.
            output_path: Destination file path.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        serializable_summaries = [
            DecisionReportExporter.to_serializable_dict(summary) for summary in summaries
        ]

        with output_path.open("w", encoding="utf-8") as file_handle:
            json.dump(serializable_summaries, file_handle, indent=2)

        LOGGER.info(
            "Exported %d scene decision summary(ies) to '%s'.",
            len(summaries),
            output_path,
        )

    @staticmethod
    def export_object_ledger_to_csv(
        summaries: List[SceneDecisionSummary], output_path: Path
    ) -> None:
        """
        Export one row per object decision, across all summaries, to a
        CSV ledger suited for spreadsheet or statistical analysis.

        Args:
            summaries: Scene decision summaries to export.
            output_path: Destination file path.
        """
        import csv

        output_path.parent.mkdir(parents=True, exist_ok=True)
        field_names = [
            "image_path", "class_id", "class_name", "primary_recommended_pathway",
            "sustainability_score", "decision_confidence", "recycling_verdict",
            "reuse_verdict", "energy_recovery_verdict", "mandated_treatment",
            "mandated_pathway", "hazard_classification_conflict",
            "object_carbon_footprint_kg_co2e", "estimated_avoided_emissions_kg_co2e",
        ]

        with output_path.open("w", newline="", encoding="utf-8") as file_handle:
            csv_writer = csv.DictWriter(file_handle, fieldnames=field_names)
            csv_writer.writeheader()

            for summary in summaries:
                image_path_string = str(summary.image_path) if summary.image_path else ""
                for record in summary.object_decisions:
                    csv_writer.writerow(
                        {
                            "image_path": image_path_string,
                            "class_id": record.class_id,
                            "class_name": record.class_name,
                            "primary_recommended_pathway": record.primary_recommended_pathway.value,
                            "sustainability_score": record.sustainability_score,
                            "decision_confidence": record.decision_confidence,
                            "recycling_verdict": record.recycling_recommendation.verdict.value,
                            "reuse_verdict": record.reuse_recommendation.verdict.value,
                            "energy_recovery_verdict": record.energy_recovery_recommendation.verdict.value,
                            "mandated_treatment": record.disposal_recommendation.mandated_treatment,
                            "mandated_pathway": record.disposal_recommendation.mandated_pathway,
                            "hazard_classification_conflict": record.carbon_record.hazard_classification_conflict,
                            "object_carbon_footprint_kg_co2e": record.carbon_record.object_carbon_footprint_kg_co2e,
                            "estimated_avoided_emissions_kg_co2e": record.carbon_record.estimated_avoided_emissions_kg_co2e,
                        }
                    )

        LOGGER.info("Exported object-level decision ledger CSV to '%s'.", output_path)


# ======================================================================
# 14. PIPELINE CONTROLLER CLASS
# ======================================================================

class CircularEconomyDecisionEngine:
    """
    Public entry point for Phase 6. Phase 7 (Dashboard & Deployment)
    should depend only on this class's output (`SceneDecisionSummary`)
    and the `ObjectDecisionRecord` output contract.
    """

    def __init__(
        self,
        model: Optional[DecisionModelBase] = None,
        config: Optional[DecisionEngineConfig] = None,
    ) -> None:
        """
        Args:
            model: Optional explicit decision model. Defaults to
                `RuleBasedDecisionModel` built from `config`.
            config: Configuration used to build the default model if
                `model` is not provided.
        """
        self._model = model or RuleBasedDecisionModel(config)
        self._visualizer = DecisionVisualizer()
        self._summary_printer = DecisionSummaryPrinter()

    @property
    def model(self) -> DecisionModelBase:
        """The decision model used by this engine."""
        return self._model

    def decide_frame(self, carbon_summary: SceneCarbonSummary) -> SceneDecisionSummary:
        """
        Produce circular-economy decisions for every object in a single
        image's Phase 5 carbon summary.

        Args:
            carbon_summary: A Phase 5 `SceneCarbonSummary`. This is the
                ONLY input this method reads -- the MWKB is never
                reopened.

        Returns:
            A `SceneDecisionSummary`.
        """
        object_decisions = [
            self._model.decide(carbon_record)
            for carbon_record in tqdm(
                carbon_summary.object_records,
                desc="Deciding circular economy pathways",
                leave=False,
            )
        ]

        if object_decisions:
            average_sustainability_score = sum(
                record.sustainability_score for record in object_decisions
            ) / len(object_decisions)
            average_decision_confidence = sum(
                record.decision_confidence for record in object_decisions
            ) / len(object_decisions)
        else:
            average_sustainability_score = 0.0
            average_decision_confidence = 0.0

        pathway_distribution = Counter(
            record.primary_recommended_pathway.value for record in object_decisions
        )

        return SceneDecisionSummary(
            image_path=carbon_summary.image_path,
            object_decisions=object_decisions,
            scene_average_sustainability_score=average_sustainability_score,
            scene_average_decision_confidence=average_decision_confidence,
            primary_pathway_distribution=dict(pathway_distribution),
            total_object_carbon_footprint_kg_co2e=carbon_summary.total_object_carbon_footprint_kg_co2e,
            total_estimated_avoided_emissions_kg_co2e=carbon_summary.total_estimated_avoided_emissions_kg_co2e,
            associated_scene_risk_level=carbon_summary.associated_scene_risk_level,
            mwkb_source_path=carbon_summary.mwkb_source_path,
        )

    def decide_batch(
        self, carbon_summaries: List[SceneCarbonSummary]
    ) -> List[SceneDecisionSummary]:
        """
        Produce circular-economy decisions for multiple images.

        Args:
            carbon_summaries: Phase 5 carbon summaries.

        Returns:
            A list of `SceneDecisionSummary`, in the same order.
        """
        return [
            self.decide_frame(carbon_summary)
            for carbon_summary in tqdm(carbon_summaries, desc="Running decision engine")
        ]

    def print_summary(self, summary: SceneDecisionSummary) -> None:
        """
        Print a scene decision summary.

        Args:
            summary: The scene decision summary to display.
        """
        self._summary_printer.print_summary(summary)

    def visualize(self, image: np.ndarray, summary: SceneDecisionSummary) -> np.ndarray:
        """
        Produce an annotated copy of an image showing per-object primary
        pathways.

        Args:
            image: Original (H, W, 3) RGB image.
            summary: The scene decision summary to visualize.

        Returns:
            An annotated (H, W, 3) RGB image.
        """
        return self._visualizer.draw(image, summary)


# ======================================================================
# 15. MAIN FUNCTION
# ======================================================================

def parse_command_line_arguments() -> argparse.Namespace:
    """Parse and return command-line arguments for standalone execution."""
    parser = argparse.ArgumentParser(
        description="Phase 6 - Circular Economy Decision Intelligence for EcoHazNet."
    )
    parser.add_argument("--image", type=Path, default=None, help="Path to a single image.")
    parser.add_argument("--folder", type=Path, default=None, help="Path to a folder of images.")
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
        help="Directory that the decision summary JSON/CSV exports are written to.",
    )
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


def main() -> None:
    """
    Standalone entry point: run Phases 2A-5 on a single image or a folder
    of images to produce Phase 5 carbon summaries, then run Phase 6's
    decision engine on those summaries, print reports, and export the
    decision summary JSON and object ledger CSV.

    Note: `CarbonIntelligenceEngine` (Phase 5) is imported here, inside
    `main()`, purely to produce the `SceneCarbonSummary` inputs this
    demonstration needs. Phase 6's actual decision logic (everything
    above this function) never imports it.
    """
    arguments = parse_command_line_arguments()
    configure_logging(arguments.log_level)

    LOGGER.info("Starting Phase 6 circular economy decision intelligence.")

    if arguments.image is None and arguments.folder is None:
        LOGGER.error("Provide either --image or --folder to run the pipeline.")
        sys.exit(1)

    try:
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

        carbon_summaries = [
            carbon_engine.enrich_frame(
                frame_output,
                associated_scene_risk_level=risk_assessment.scene_risk_level.value,
                knowledge_base_version=risk_assessment.knowledge_base_version,
            )
            for frame_output, risk_assessment in zip(frame_outputs, risk_assessments)
        ]

        decision_summaries = decision_engine.decide_batch(carbon_summaries)

        for decision_summary in decision_summaries:
            for decision_record in decision_summary.object_decisions:
                if not verify_object_decision_integrity(decision_record):
                    LOGGER.warning(
                        "Decision integrity check failed for class '%s' in '%s'.",
                        decision_record.class_name,
                        decision_summary.image_path,
                    )
            decision_engine.print_summary(decision_summary)

        DecisionReportExporter.export_to_json(
            decision_summaries, arguments.output_dir / DEFAULT_DECISION_JSON_FILENAME
        )
        DecisionReportExporter.export_object_ledger_to_csv(
            decision_summaries, arguments.output_dir / DEFAULT_DECISION_CSV_FILENAME
        )

        LOGGER.info("Phase 6 circular economy decision intelligence completed successfully.")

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
        LOGGER.error(
            "Unexpected error during circular economy decision processing: %s",
            error,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
