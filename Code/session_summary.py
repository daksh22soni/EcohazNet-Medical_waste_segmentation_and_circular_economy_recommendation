"""Session accumulation, cross-frame analytics, and final EcoHazNet report.

The accumulator consumes Batch 2 ``RealtimeFrameResult`` objects but retains
only structured measurements. Phase 5 carbon values are treated as repeated
per-evaluation scene estimates—not cumulative physical waste totals—because
the current perception pipeline has no cross-frame object identity tracker.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import statistics
import uuid
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Deque, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

if TYPE_CHECKING:
    from realtime_inference import RealtimeFrameResult, RealtimeSessionResult


LOGGER = logging.getLogger("session_summary")
DEFAULT_SESSION_ROOT = Path("runs/sessions")
DEFAULT_MAX_HISTORY_RECORDS = 100_000


@dataclass(frozen=True)
class NumericStatistics:
    """Safe descriptive statistics for an observed numeric series."""

    observation_count: int
    mean: float
    minimum: float
    maximum: float
    standard_deviation: float


@dataclass(frozen=True)
class SessionMetadata:
    """Measured session identity, timing, source, frame, and FPS metadata."""

    session_id: str
    started_at_utc: str
    ended_at_utc: str
    duration_seconds: float
    input_source: str
    total_frames_observed: int
    total_frames_processed: int
    dropped_or_skipped_frames: Optional[int]
    fps_statistics: Optional[NumericStatistics]
    history_records_retained: int
    history_truncated: bool


@dataclass(frozen=True)
class DetectionStatistics:
    """Phase 2A session detection statistics."""

    total_detections: int
    frames_with_detections: int
    unique_detected_classes: int
    detections_per_class: Dict[str, int]
    average_confidence_per_class: Dict[str, float]
    minimum_confidence_per_class: Dict[str, float]
    maximum_confidence_per_class: Dict[str, float]
    overall_confidence: Optional[NumericStatistics]
    most_frequent_class: Optional[str]


@dataclass(frozen=True)
class HazardStatistics:
    """Phase 2B hazard-category, severity, and confidence statistics."""

    hazard_event_count: int
    hazard_category_distribution: Dict[str, int]
    hazard_level_distribution: Dict[str, int]
    dominant_hazard_level: Optional[str]
    hazard_confidence: Optional[NumericStatistics]
    per_class_hazard_distribution: Dict[str, Dict[str, int]]


@dataclass(frozen=True)
class SpatialStatistics:
    """Phase 3A categorical relationship and proximity observations."""

    total_relationships: int
    relationship_distribution: Dict[str, int]
    average_relationships_per_processed_frame: Optional[float]


@dataclass(frozen=True)
class ContaminationStatistics:
    """Phase 3B contamination events derived from existing outputs."""

    severity_distribution: Dict[str, int]
    frames_with_segregation_breaches: int
    total_segregation_breaches: int
    average_contamination_load: Optional[NumericStatistics]
    affected_class_distribution: Dict[str, int]


@dataclass(frozen=True)
class RiskStatistics:
    """Phase 3C numeric and categorical risk analytics."""

    risk_score: Optional[NumericStatistics]
    risk_level_distribution: Dict[str, int]
    risk_level_percentages: Dict[str, float]
    dominant_risk_level: Optional[str]
    high_risk_frame_count: int
    critical_risk_frame_count: int
    high_or_critical_frame_percentage: Optional[float]


@dataclass(frozen=True)
class UncertaintyStatistics:
    """Fresh Phase 4 observations; cached display values are excluded."""

    uncertainty_score: Optional[NumericStatistics]
    model_confidence: Optional[NumericStatistics]
    actual_evaluation_count: int
    high_uncertainty_frame_count: int
    trust_indicator_distribution: Dict[str, int]
    periodic_handling: str


@dataclass(frozen=True)
class CarbonStatistics:
    """Phase 5 repeated scene estimates with scientifically safe semantics."""

    actual_evaluation_count: int
    carbon_factor_kg_co2e_per_kg: Optional[NumericStatistics]
    per_evaluation_carbon_footprint_kg_co2e: Optional[NumericStatistics]
    per_evaluation_estimated_avoided_emissions_kg_co2e: Optional[NumericStatistics]
    per_evaluation_recycling_rate_percent: Optional[NumericStatistics]
    cumulative_session_carbon_footprint_kg_co2e: Optional[float]
    cumulative_session_estimated_avoided_emissions_kg_co2e: Optional[float]
    cumulative_semantics_note: str
    per_class_mean_object_footprint_kg_co2e: Dict[str, float]


@dataclass(frozen=True)
class CircularEconomyStatistics:
    """Phase 6 recommendation distributions and score observations."""

    actual_evaluation_count: int
    recommendation_distribution: Dict[str, int]
    recommendation_percentages: Dict[str, float]
    recycling_verdict_distribution: Dict[str, int]
    reuse_verdict_distribution: Dict[str, int]
    energy_recovery_verdict_distribution: Dict[str, int]
    energy_recovery_potential_distribution: Dict[str, int]
    disposal_pathway_distribution: Dict[str, int]
    sustainability_score: Optional[NumericStatistics]
    decision_confidence: Optional[NumericStatistics]
    dominant_session_recommendation: Optional[str]
    average_recyclability_percent: Optional[float]
    gross_energy_recovery_content_mj: Optional[NumericStatistics]


@dataclass(frozen=True)
class CrossPhaseAnalysis:
    """Correlations computed only with sufficient paired observations."""

    hazard_severity_vs_risk: Optional[float]
    contamination_load_vs_risk: Optional[float]
    uncertainty_vs_risk: Optional[float]
    notes: List[str]


@dataclass(frozen=True)
class TrendSeries:
    """Original unsmoothed time-series observations used by reports."""

    risk: List[Dict[str, float]]
    uncertainty: List[Dict[str, float]]
    model_confidence: List[Dict[str, float]]
    carbon_footprint_kg_co2e: List[Dict[str, float]]
    sustainability_score: List[Dict[str, float]]


@dataclass(frozen=True)
class FinalSessionAssessment:
    """Honest session-level interpretation without a new decision formula."""

    overall_risk: Optional[str]
    overall_uncertainty: Optional[str]
    environmental_impact: Optional[str]
    circular_economy_recommendation: Optional[str]
    decision_label: str


@dataclass(frozen=True)
class SessionSummary:
    """Complete structured EcoHazNet Phase 2A–6 session summary."""

    metadata: SessionMetadata
    detection_statistics: DetectionStatistics
    hazard_statistics: HazardStatistics
    spatial_statistics: SpatialStatistics
    contamination_statistics: ContaminationStatistics
    risk_statistics: RiskStatistics
    uncertainty_statistics: UncertaintyStatistics
    carbon_statistics: CarbonStatistics
    circular_economy_statistics: CircularEconomyStatistics
    cross_phase_analysis: CrossPhaseAnalysis
    trends: TrendSeries
    final_assessment: FinalSessionAssessment

    def to_dict(self) -> Dict[str, Any]:
        """Convert every field to standard JSON-compatible Python values."""
        return to_json_compatible(self)


@dataclass(frozen=True)
class FrameAnalyticsRecord:
    """Compact frame history; no image, tensor, or model object is stored."""

    frame_index: int
    timestamp_seconds: float
    fps: float
    detection_count: int
    mean_hazard_severity_weight: Optional[float]
    relationship_count: int
    average_contamination_load: float
    contamination_severity: str
    segregation_breach_count: int
    risk_score: float
    risk_level: str
    uncertainty_score: Optional[float]
    model_confidence: Optional[float]
    carbon_footprint_kg_co2e: Optional[float]
    estimated_avoided_emissions_kg_co2e: Optional[float]
    sustainability_score: Optional[float]
    decision_confidence: Optional[float]


def to_json_compatible(value: Any) -> Any:
    """Recursively convert dataclasses, NumPy scalars, enums, and paths."""
    if is_dataclass(value):
        return {key: to_json_compatible(item) for key, item in asdict(value).items()}
    if isinstance(value, Mapping):
        return {str(key): to_json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, deque)):
        return [to_json_compatible(item) for item in value]
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def compute_numeric_statistics(values: Iterable[float]) -> Optional[NumericStatistics]:
    """Compute valid descriptive statistics or return ``None`` when empty."""
    numeric_values = [float(value) for value in values if math.isfinite(float(value))]
    if not numeric_values:
        return None
    return NumericStatistics(
        observation_count=len(numeric_values),
        mean=statistics.mean(numeric_values),
        minimum=min(numeric_values),
        maximum=max(numeric_values),
        standard_deviation=(
            statistics.pstdev(numeric_values) if len(numeric_values) > 1 else 0.0
        ),
    )


def safe_pearson_correlation(pairs: Iterable[Tuple[float, float]]) -> Optional[float]:
    """Return Pearson correlation only for at least three non-constant pairs."""
    valid_pairs = [
        (float(left), float(right))
        for left, right in pairs
        if math.isfinite(float(left)) and math.isfinite(float(right))
    ]
    if len(valid_pairs) < 3:
        return None
    left_values = [pair[0] for pair in valid_pairs]
    right_values = [pair[1] for pair in valid_pairs]
    if statistics.pstdev(left_values) == 0.0 or statistics.pstdev(right_values) == 0.0:
        return None
    return float(np.corrcoef(left_values, right_values)[0, 1])


class SessionAccumulator:
    """Incrementally aggregate complete structured real-time frame results."""

    def __init__(
        self,
        input_source: str,
        session_id: Optional[str] = None,
        started_at: Optional[datetime] = None,
        max_history_records: int = DEFAULT_MAX_HISTORY_RECORDS,
    ) -> None:
        if max_history_records <= 0:
            raise ValueError("max_history_records must be positive.")
        self._input_source = input_source
        self._session_id = session_id or uuid.uuid4().hex[:16]
        self._started_at = started_at or datetime.now(timezone.utc)
        self._max_history_records = max_history_records
        self._history: Deque[FrameAnalyticsRecord] = deque(maxlen=max_history_records)
        self._history_truncated = False
        self._processed_frames = 0
        self._frames_with_detections = 0
        self._class_counts: Counter[str] = Counter()
        self._class_confidences: Dict[str, List[float]] = defaultdict(list)
        self._all_detection_confidences: List[float] = []
        self._hazard_categories: Counter[str] = Counter()
        self._hazard_levels: Counter[str] = Counter()
        self._hazard_confidences: List[float] = []
        self._class_hazards: Dict[str, Counter[str]] = defaultdict(Counter)
        self._relationships: Counter[str] = Counter()
        self._contamination_severities: Counter[str] = Counter()
        self._frames_with_breaches = 0
        self._total_breaches = 0
        self._affected_classes: Counter[str] = Counter()
        self._risk_levels: Counter[str] = Counter()
        self._uncertainty_trust: Counter[str] = Counter()
        self._uncertainty_evaluations = 0
        self._high_uncertainty_frames = 0
        self._carbon_evaluations = 0
        self._carbon_factors: List[float] = []
        self._class_carbon_values: Dict[str, List[float]] = defaultdict(list)
        self._decision_evaluations = 0
        self._recommendations: Counter[str] = Counter()
        self._recycling_verdicts: Counter[str] = Counter()
        self._reuse_verdicts: Counter[str] = Counter()
        self._energy_recovery_verdicts: Counter[str] = Counter()
        self._energy_recovery_potentials: Counter[str] = Counter()
        self._disposal_pathways: Counter[str] = Counter()
        self._recyclability_values: List[float] = []
        self._gross_energy_values: List[float] = []

    @property
    def session_id(self) -> str:
        """Return this accumulator's stable session identifier."""
        return self._session_id

    def update(self, frame_result: "RealtimeFrameResult") -> None:
        """Consume one complete Batch 2 result and retain structured data only."""
        standardized = frame_result.standardized_prediction
        self._processed_frames += 1
        if len(self._history) == self._max_history_records:
            self._history_truncated = True

        if standardized.object_count > 0:
            self._frames_with_detections += 1

        severity_weights: List[float] = []
        for object_record in standardized.objects:
            class_name = str(object_record.class_name)
            confidence = float(object_record.detection_confidence)
            self._class_counts[class_name] += 1
            self._class_confidences[class_name].append(confidence)
            self._all_detection_confidences.append(confidence)
            self._hazard_categories[str(object_record.who_hazard_category)] += 1
            self._hazard_levels[str(object_record.hazard_severity)] += 1
            self._hazard_confidences.append(float(object_record.hazard_confidence))
            self._class_hazards[class_name][str(object_record.hazard_severity)] += 1
            severity_weights.append(float(object_record.hazard_severity_weight))

        relationship_distribution = Counter(
            edge.relationship_type.value for edge in frame_result.spatial_result.edges
        )
        self._relationships.update(relationship_distribution)

        contamination = frame_result.contamination_result
        contamination_severity = contamination.scene_contamination_severity.value
        self._contamination_severities[contamination_severity] += 1
        breach_count = sum(edge.is_segregation_breach for edge in contamination.interaction_edges)
        self._total_breaches += breach_count
        if breach_count > 0:
            self._frames_with_breaches += 1
        node_lookup = {node.node_id: node.class_name for node in frame_result.spatial_result.nodes}
        for profile in contamination.node_profiles:
            if profile.received_contamination_influence > 0.0:
                class_name = node_lookup.get(profile.node_id)
                if class_name is not None:
                    self._affected_classes[class_name] += 1

        risk = frame_result.scene_risk_result
        risk_level = risk.scene_risk_level.value
        self._risk_levels[risk_level] += 1

        uncertainty_score: Optional[float] = None
        model_confidence: Optional[float] = None
        if frame_result.uncertainty_updated and frame_result.uncertainty_result is not None:
            report = frame_result.uncertainty_result
            self._uncertainty_evaluations += 1
            uncertainty_score = float(report.average_uncertainty_score)
            confidences = [item.confidence_mean for item in report.per_object_uncertainty]
            model_confidence = statistics.mean(confidences) if confidences else None
            self._uncertainty_trust.update(report.trust_indicator_distribution)
            if report.trust_indicator_distribution.get("Unreliable", 0) > 0:
                self._high_uncertainty_frames += 1

        carbon_value: Optional[float] = None
        avoided_value: Optional[float] = None
        if frame_result.carbon_updated and frame_result.carbon_result is not None:
            carbon = frame_result.carbon_result
            self._carbon_evaluations += 1
            carbon_value = float(carbon.total_object_carbon_footprint_kg_co2e)
            avoided_value = float(carbon.total_estimated_avoided_emissions_kg_co2e)
            if carbon.object_records:
                self._recyclability_values.append(
                    float(carbon.waste_composition.average_recycling_rate_percent)
                )
                self._gross_energy_values.append(
                    float(carbon.waste_composition.gross_calorific_content_mj)
                )
            for carbon_record in carbon.object_records:
                self._class_carbon_values[carbon_record.class_name].append(
                    float(carbon_record.object_carbon_footprint_kg_co2e)
                )
                mwkb_record = getattr(carbon_record, "mwkb_record", None)
                carbon_factor = getattr(
                    mwkb_record, "carbon_factor_kg_co2e_per_kg", None
                )
                if carbon_factor is not None:
                    self._carbon_factors.append(float(carbon_factor))

        sustainability_score: Optional[float] = None
        decision_confidence: Optional[float] = None
        if (
            frame_result.decision_updated
            and frame_result.circular_economy_result is not None
        ):
            decision = frame_result.circular_economy_result
            self._decision_evaluations += 1
            sustainability_score = float(decision.scene_average_sustainability_score)
            decision_confidence = float(decision.scene_average_decision_confidence)
            self._recommendations.update(decision.primary_pathway_distribution)
            for object_decision in getattr(decision, "object_decisions", []):
                self._recycling_verdicts[
                    object_decision.recycling_recommendation.verdict.value
                ] += 1
                self._reuse_verdicts[
                    object_decision.reuse_recommendation.verdict.value
                ] += 1
                self._energy_recovery_verdicts[
                    object_decision.energy_recovery_recommendation.verdict.value
                ] += 1
                self._disposal_pathways[
                    object_decision.disposal_recommendation.mandated_pathway
                ] += 1
                recovery_potential = getattr(
                    object_decision.carbon_record.mwkb_record,
                    "energy_recovery_potential",
                    None,
                )
                if recovery_potential:
                    self._energy_recovery_potentials[str(recovery_potential)] += 1

        record = FrameAnalyticsRecord(
            frame_index=int(frame_result.frame_index),
            timestamp_seconds=float(frame_result.timestamp_seconds),
            fps=float(frame_result.smoothed_fps),
            detection_count=int(standardized.object_count),
            mean_hazard_severity_weight=(
                statistics.mean(severity_weights) if severity_weights else None
            ),
            relationship_count=len(frame_result.spatial_result.edges),
            average_contamination_load=float(contamination.average_contamination_load),
            contamination_severity=contamination_severity,
            segregation_breach_count=int(breach_count),
            risk_score=float(risk.scene_risk_score),
            risk_level=risk_level,
            uncertainty_score=uncertainty_score,
            model_confidence=model_confidence,
            carbon_footprint_kg_co2e=carbon_value,
            estimated_avoided_emissions_kg_co2e=avoided_value,
            sustainability_score=sustainability_score,
            decision_confidence=decision_confidence,
        )
        self._history.append(record)

    def update_many(self, frame_results: Iterable["RealtimeFrameResult"]) -> None:
        """Consume multiple structured frame results in order."""
        for frame_result in frame_results:
            self.update(frame_result)

    def finalize(
        self,
        ended_at: Optional[datetime] = None,
        total_frames_observed: Optional[int] = None,
        dropped_or_skipped_frames: Optional[int] = None,
    ) -> SessionSummary:
        """Freeze all accumulated values into a serializable summary."""
        session_end = ended_at or datetime.now(timezone.utc)
        duration = max(0.0, (session_end - self._started_at).total_seconds())
        records = list(self._history)
        observed = (
            self._processed_frames
            if total_frames_observed is None
            else max(int(total_frames_observed), self._processed_frames)
        )
        if dropped_or_skipped_frames is None and observed >= self._processed_frames:
            dropped = observed - self._processed_frames
        else:
            dropped = dropped_or_skipped_frames

        metadata = SessionMetadata(
            session_id=self._session_id,
            started_at_utc=self._started_at.isoformat(),
            ended_at_utc=session_end.isoformat(),
            duration_seconds=duration,
            input_source=self._input_source,
            total_frames_observed=observed,
            total_frames_processed=self._processed_frames,
            dropped_or_skipped_frames=dropped,
            fps_statistics=compute_numeric_statistics(record.fps for record in records),
            history_records_retained=len(records),
            history_truncated=self._history_truncated,
        )
        detection = self._build_detection_statistics()
        hazard = self._build_hazard_statistics()
        spatial = SpatialStatistics(
            total_relationships=sum(self._relationships.values()),
            relationship_distribution=dict(self._relationships),
            average_relationships_per_processed_frame=(
                sum(self._relationships.values()) / self._processed_frames
                if self._processed_frames > 0
                else None
            ),
        )
        contamination = ContaminationStatistics(
            severity_distribution=dict(self._contamination_severities),
            frames_with_segregation_breaches=self._frames_with_breaches,
            total_segregation_breaches=self._total_breaches,
            average_contamination_load=compute_numeric_statistics(
                record.average_contamination_load for record in records
            ),
            affected_class_distribution=dict(self._affected_classes),
        )
        risk = self._build_risk_statistics(records)
        uncertainty = self._build_uncertainty_statistics(records)
        carbon = self._build_carbon_statistics(records)
        circular = self._build_circular_statistics(records)
        cross_phase = self._build_cross_phase_analysis(records)
        trends = self._build_trends(records)
        final = self._build_final_assessment(risk, uncertainty, carbon, circular)
        return SessionSummary(
            metadata=metadata,
            detection_statistics=detection,
            hazard_statistics=hazard,
            spatial_statistics=spatial,
            contamination_statistics=contamination,
            risk_statistics=risk,
            uncertainty_statistics=uncertainty,
            carbon_statistics=carbon,
            circular_economy_statistics=circular,
            cross_phase_analysis=cross_phase,
            trends=trends,
            final_assessment=final,
        )

    def finalize_realtime_session(
        self, session_result: "RealtimeSessionResult"
    ) -> SessionSummary:
        """Finalize using measured Batch 2 session lifecycle metadata."""
        ended_at = datetime.fromisoformat(session_result.ended_at_utc)
        return self.finalize(
            ended_at=ended_at,
            total_frames_observed=session_result.frames_observed,
            dropped_or_skipped_frames=session_result.dropped_frames,
        )

    def _build_detection_statistics(self) -> DetectionStatistics:
        """Build Phase 2A summary from running counters."""
        average_by_class = {
            name: statistics.mean(values)
            for name, values in self._class_confidences.items()
            if values
        }
        minimum_by_class = {
            name: min(values) for name, values in self._class_confidences.items() if values
        }
        maximum_by_class = {
            name: max(values) for name, values in self._class_confidences.items() if values
        }
        most_frequent = self._class_counts.most_common(1)
        return DetectionStatistics(
            total_detections=sum(self._class_counts.values()),
            frames_with_detections=self._frames_with_detections,
            unique_detected_classes=len(self._class_counts),
            detections_per_class=dict(self._class_counts),
            average_confidence_per_class=average_by_class,
            minimum_confidence_per_class=minimum_by_class,
            maximum_confidence_per_class=maximum_by_class,
            overall_confidence=compute_numeric_statistics(self._all_detection_confidences),
            most_frequent_class=most_frequent[0][0] if most_frequent else None,
        )

    def _build_hazard_statistics(self) -> HazardStatistics:
        """Build Phase 2B summary from existing standardized hazard fields."""
        dominant = self._hazard_levels.most_common(1)
        return HazardStatistics(
            hazard_event_count=sum(self._hazard_levels.values()),
            hazard_category_distribution=dict(self._hazard_categories),
            hazard_level_distribution=dict(self._hazard_levels),
            dominant_hazard_level=dominant[0][0] if dominant else None,
            hazard_confidence=compute_numeric_statistics(self._hazard_confidences),
            per_class_hazard_distribution={
                class_name: dict(distribution)
                for class_name, distribution in self._class_hazards.items()
            },
        )

    def _build_risk_statistics(self, records: List[FrameAnalyticsRecord]) -> RiskStatistics:
        """Build Phase 3C risk statistics and valid percentages."""
        high_count = self._risk_levels.get("High", 0)
        critical_count = self._risk_levels.get("Critical", 0)
        denominator = sum(self._risk_levels.values())
        percentages = {
            level: count * 100.0 / denominator
            for level, count in self._risk_levels.items()
        } if denominator else {}
        dominant = self._risk_levels.most_common(1)
        return RiskStatistics(
            risk_score=compute_numeric_statistics(record.risk_score for record in records),
            risk_level_distribution=dict(self._risk_levels),
            risk_level_percentages=percentages,
            dominant_risk_level=dominant[0][0] if dominant else None,
            high_risk_frame_count=high_count,
            critical_risk_frame_count=critical_count,
            high_or_critical_frame_percentage=(
                (high_count + critical_count) * 100.0 / denominator
                if denominator
                else None
            ),
        )

    def _build_uncertainty_statistics(
        self, records: List[FrameAnalyticsRecord]
    ) -> UncertaintyStatistics:
        """Summarize only actual Phase 4 evaluations."""
        return UncertaintyStatistics(
            uncertainty_score=compute_numeric_statistics(
                record.uncertainty_score
                for record in records
                if record.uncertainty_score is not None
            ),
            model_confidence=compute_numeric_statistics(
                record.model_confidence
                for record in records
                if record.model_confidence is not None
            ),
            actual_evaluation_count=self._uncertainty_evaluations,
            high_uncertainty_frame_count=self._high_uncertainty_frames,
            trust_indicator_distribution=dict(self._uncertainty_trust),
            periodic_handling=(
                "Only reports freshly calculated for a frame are observations; "
                "cached display reports are not repeated or converted to zero."
            ),
        )

    def _build_carbon_statistics(
        self, records: List[FrameAnalyticsRecord]
    ) -> CarbonStatistics:
        """Summarize Phase 5 without double-counting persistent objects."""
        return CarbonStatistics(
            actual_evaluation_count=self._carbon_evaluations,
            carbon_factor_kg_co2e_per_kg=compute_numeric_statistics(
                self._carbon_factors
            ),
            per_evaluation_carbon_footprint_kg_co2e=compute_numeric_statistics(
                record.carbon_footprint_kg_co2e
                for record in records
                if record.carbon_footprint_kg_co2e is not None
            ),
            per_evaluation_estimated_avoided_emissions_kg_co2e=compute_numeric_statistics(
                record.estimated_avoided_emissions_kg_co2e
                for record in records
                if record.estimated_avoided_emissions_kg_co2e is not None
            ),
            per_evaluation_recycling_rate_percent=compute_numeric_statistics(
                self._recyclability_values
            ),
            cumulative_session_carbon_footprint_kg_co2e=None,
            cumulative_session_estimated_avoided_emissions_kg_co2e=None,
            cumulative_semantics_note=(
                "N/A: Phase 5 estimates detected instances per evaluated frame. "
                "Without cross-frame object tracking, summing would repeatedly count "
                "the same visible waste object."
            ),
            per_class_mean_object_footprint_kg_co2e={
                class_name: statistics.mean(values)
                for class_name, values in self._class_carbon_values.items()
                if values
            },
        )

    def _build_circular_statistics(
        self, records: List[FrameAnalyticsRecord]
    ) -> CircularEconomyStatistics:
        """Summarize Phase 6 categorical decisions and existing numeric scores."""
        total_recommendations = sum(self._recommendations.values())
        percentages = {
            route: count * 100.0 / total_recommendations
            for route, count in self._recommendations.items()
        } if total_recommendations else {}
        dominant = self._recommendations.most_common(1)
        return CircularEconomyStatistics(
            actual_evaluation_count=self._decision_evaluations,
            recommendation_distribution=dict(self._recommendations),
            recommendation_percentages=percentages,
            recycling_verdict_distribution=dict(self._recycling_verdicts),
            reuse_verdict_distribution=dict(self._reuse_verdicts),
            energy_recovery_verdict_distribution=dict(
                self._energy_recovery_verdicts
            ),
            energy_recovery_potential_distribution=dict(
                self._energy_recovery_potentials
            ),
            disposal_pathway_distribution=dict(self._disposal_pathways),
            sustainability_score=compute_numeric_statistics(
                record.sustainability_score
                for record in records
                if record.sustainability_score is not None
            ),
            decision_confidence=compute_numeric_statistics(
                record.decision_confidence
                for record in records
                if record.decision_confidence is not None
            ),
            dominant_session_recommendation=dominant[0][0] if dominant else None,
            average_recyclability_percent=(
                statistics.mean(self._recyclability_values)
                if self._recyclability_values
                else None
            ),
            gross_energy_recovery_content_mj=compute_numeric_statistics(
                self._gross_energy_values
            ),
        )

    @staticmethod
    def _build_cross_phase_analysis(
        records: List[FrameAnalyticsRecord],
    ) -> CrossPhaseAnalysis:
        """Compute paired correlations only when statistically defined."""
        hazard_risk = safe_pearson_correlation(
            (record.mean_hazard_severity_weight, record.risk_score)
            for record in records
            if record.mean_hazard_severity_weight is not None
        )
        contamination_risk = safe_pearson_correlation(
            (record.average_contamination_load, record.risk_score)
            for record in records
        )
        uncertainty_risk = safe_pearson_correlation(
            (record.uncertainty_score, record.risk_score)
            for record in records
            if record.uncertainty_score is not None
        )
        notes = []
        if hazard_risk is None:
            notes.append(
                "Hazard-risk correlation unavailable: insufficient variation "
                "or observations."
            )
        if contamination_risk is None:
            notes.append(
                "Contamination-risk correlation unavailable: insufficient "
                "variation or observations."
            )
        if uncertainty_risk is None:
            notes.append(
                "Uncertainty-risk correlation unavailable: insufficient fresh "
                "Phase 4 observations or variation."
            )
        return CrossPhaseAnalysis(
            hazard_severity_vs_risk=hazard_risk,
            contamination_load_vs_risk=contamination_risk,
            uncertainty_vs_risk=uncertainty_risk,
            notes=notes,
        )

    @staticmethod
    def _build_trends(records: List[FrameAnalyticsRecord]) -> TrendSeries:
        """Build unsmoothed series and omit missing periodic observations."""
        def points(attribute: str) -> List[Dict[str, float]]:
            return [
                {
                    "frame_index": record.frame_index,
                    "timestamp_seconds": record.timestamp_seconds,
                    "value": float(getattr(record, attribute)),
                }
                for record in records
                if getattr(record, attribute) is not None
            ]

        return TrendSeries(
            risk=points("risk_score"),
            uncertainty=points("uncertainty_score"),
            model_confidence=points("model_confidence"),
            carbon_footprint_kg_co2e=points("carbon_footprint_kg_co2e"),
            sustainability_score=points("sustainability_score"),
        )

    @staticmethod
    def _build_final_assessment(
        risk: RiskStatistics,
        uncertainty: UncertaintyStatistics,
        carbon: CarbonStatistics,
        circular: CircularEconomyStatistics,
    ) -> FinalSessionAssessment:
        """Use existing phase aggregates without creating a composite score."""
        uncertainty_text = (
            f"Mean uncertainty {uncertainty.uncertainty_score.mean:.3f}"
            if uncertainty.uncertainty_score is not None
            else None
        )
        carbon_text = (
            "Mean per-evaluation footprint "
            f"{carbon.per_evaluation_carbon_footprint_kg_co2e.mean:.4f} kg CO2e"
            if carbon.per_evaluation_carbon_footprint_kg_co2e is not None
            else None
        )
        return FinalSessionAssessment(
            overall_risk=risk.dominant_risk_level,
            overall_uncertainty=uncertainty_text,
            environmental_impact=carbon_text,
            circular_economy_recommendation=circular.dominant_session_recommendation,
            decision_label=(
                "Dominant Session Recommendation"
                if circular.dominant_session_recommendation is not None
                else "Session-level overall decision unavailable"
            ),
        )


class SessionSummaryExporter:
    """Export JSON and CSV artifacts for a finalized summary."""

    @staticmethod
    def export_json(summary: SessionSummary, output_path: Path) -> None:
        """Write a machine-readable UTF-8 JSON summary."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as file_handle:
            json.dump(summary.to_dict(), file_handle, indent=2, ensure_ascii=False)

    @staticmethod
    def export_metrics_csv(summary: SessionSummary, output_path: Path) -> None:
        """Write aligned structured trend observations to CSV."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        series_by_frame: Dict[int, Dict[str, Any]] = defaultdict(dict)
        mappings = {
            "risk_score": summary.trends.risk,
            "uncertainty_score": summary.trends.uncertainty,
            "model_confidence": summary.trends.model_confidence,
            "carbon_footprint_kg_co2e": summary.trends.carbon_footprint_kg_co2e,
            "sustainability_score": summary.trends.sustainability_score,
        }
        for column_name, series in mappings.items():
            for point in series:
                frame_index = int(point["frame_index"])
                series_by_frame[frame_index]["timestamp_seconds"] = point["timestamp_seconds"]
                series_by_frame[frame_index][column_name] = point["value"]
        fieldnames = ["frame_index", "timestamp_seconds", *mappings.keys()]
        with output_path.open("w", encoding="utf-8", newline="") as file_handle:
            writer = csv.DictWriter(file_handle, fieldnames=fieldnames)
            writer.writeheader()
            for frame_index in sorted(series_by_frame):
                writer.writerow({"frame_index": frame_index, **series_by_frame[frame_index]})


class SessionSummaryRenderer:
    """Generate a presentation-ready PNG using actual summary values."""

    WIDTH = 1800
    HEIGHT = 2200
    BACKGROUND = (20, 25, 34)
    PANEL = (33, 41, 54)
    TEXT = (238, 242, 247)
    MUTED = (165, 177, 194)
    ACCENT = (64, 205, 190)

    def __init__(self) -> None:
        self._title_font = self._font(46)
        self._heading_font = self._font(28)
        self._body_font = self._font(22)
        self._small_font = self._font(18)

    @staticmethod
    def _font(size: int) -> ImageFont.ImageFont:
        """Load a readable system font with a portable fallback."""
        for candidate in ("arial.ttf", "DejaVuSans.ttf"):
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                continue
        return ImageFont.load_default()

    def render(self, summary: SessionSummary, output_path: Path) -> None:
        """Render all required summary sections and save a PNG."""
        image = Image.new("RGB", (self.WIDTH, self.HEIGHT), self.BACKGROUND)
        draw = ImageDraw.Draw(image)
        draw.text((50, 35), "ECOHAZNET SESSION SUMMARY", font=self._title_font, fill=self.TEXT)
        draw.text(
            (52, 92),
            f"Session {summary.metadata.session_id}  |  {summary.metadata.input_source}",
            font=self._body_font,
            fill=self.MUTED,
        )

        self._overview(draw, summary, (45, 135, 1755, 330))
        self._detection_panel(draw, summary, (45, 355, 875, 790))
        self._hazard_panel(draw, summary, (900, 355, 1755, 790))
        self._risk_panel(draw, summary, (45, 815, 875, 1225))
        self._uncertainty_panel(draw, summary, (900, 815, 1755, 1225))
        self._carbon_panel(draw, summary, (45, 1250, 875, 1655))
        self._circular_panel(draw, summary, (900, 1250, 1755, 1655))
        self._final_panel(draw, summary, (45, 1680, 1755, 2145))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(output_path, format="PNG")

    def _panel(self, draw: ImageDraw.ImageDraw, box: Tuple[int, int, int, int], title: str) -> None:
        draw.rounded_rectangle(box, radius=18, fill=self.PANEL, outline=(74, 87, 105), width=2)
        draw.text((box[0] + 22, box[1] + 15), title, font=self._heading_font, fill=self.ACCENT)

    def _overview(
        self,
        draw: ImageDraw.ImageDraw,
        summary: SessionSummary,
        box: Tuple[int, int, int, int],
    ) -> None:
        self._panel(draw, box, "1. SESSION OVERVIEW")
        fps = summary.metadata.fps_statistics
        values = [
            ("Duration", f"{summary.metadata.duration_seconds:.2f} s"),
            ("Frames Processed", str(summary.metadata.total_frames_processed)),
            ("Average FPS", f"{fps.mean:.2f}" if fps else "N/A"),
            ("Total Detections", str(summary.detection_statistics.total_detections)),
            ("Unique Classes", str(summary.detection_statistics.unique_detected_classes)),
            ("Input Source", summary.metadata.input_source),
        ]
        for index, (label, value) in enumerate(values):
            column = index % 3
            row = index // 3
            x_pos = box[0] + 35 + column * 555
            y_pos = box[1] + 72 + row * 75
            draw.text((x_pos, y_pos), label, font=self._small_font, fill=self.MUTED)
            draw.text((x_pos, y_pos + 25), value, font=self._body_font, fill=self.TEXT)

    def _detection_panel(
        self,
        draw: ImageDraw.ImageDraw,
        summary: SessionSummary,
        box: Tuple[int, int, int, int],
    ) -> None:
        self._panel(draw, box, "2. DETECTION STATISTICS")
        detection = summary.detection_statistics
        confidence = detection.overall_confidence
        lines = [
            f"Total detections: {detection.total_detections}",
            f"Most frequent class: {detection.most_frequent_class or 'N/A'}",
            (
                f"Average confidence: {confidence.mean:.3f}"
                if confidence
                else "Average confidence: N/A"
            ),
        ]
        self._text_lines(draw, lines, box[0] + 25, box[1] + 65)
        self._bar_chart(
            draw,
            detection.detections_per_class,
            (box[0] + 25, box[1] + 155, box[2] - 25, box[3] - 20),
            10,
        )

    def _hazard_panel(
        self,
        draw: ImageDraw.ImageDraw,
        summary: SessionSummary,
        box: Tuple[int, int, int, int],
    ) -> None:
        self._panel(draw, box, "3. HAZARD ANALYSIS")
        hazard = summary.hazard_statistics
        lines = [
            f"Hazard events: {hazard.hazard_event_count}",
            f"Dominant hazard level: {hazard.dominant_hazard_level or 'N/A'}",
        ]
        self._text_lines(draw, lines, box[0] + 25, box[1] + 65)
        self._bar_chart(
            draw,
            hazard.hazard_level_distribution,
            (box[0] + 25, box[1] + 135, box[2] - 25, box[3] - 20),
            8,
        )

    def _risk_panel(
        self,
        draw: ImageDraw.ImageDraw,
        summary: SessionSummary,
        box: Tuple[int, int, int, int],
    ) -> None:
        self._panel(draw, box, "4. RISK ANALYSIS")
        risk = summary.risk_statistics
        stats = risk.risk_score
        lines = [
            f"Dominant level: {risk.dominant_risk_level or 'N/A'}",
            (
                f"Mean / Min / Max: {stats.mean:.3f} / {stats.minimum:.3f} / "
                f"{stats.maximum:.3f}"
                if stats
                else "Mean / Min / Max: N/A"
            ),
            (
                "High/Critical frames: "
                f"{risk.high_or_critical_frame_percentage:.1f}%"
                if risk.high_or_critical_frame_percentage is not None
                else "High/Critical frames: N/A"
            ),
        ]
        self._text_lines(draw, lines, box[0] + 25, box[1] + 65)
        self._line_chart(
            draw,
            summary.trends.risk,
            (box[0] + 25, box[1] + 155, box[2] - 25, box[3] - 20),
            (245, 105, 85),
            (0.0, 1.0),
        )

    def _uncertainty_panel(
        self,
        draw: ImageDraw.ImageDraw,
        summary: SessionSummary,
        box: Tuple[int, int, int, int],
    ) -> None:
        self._panel(draw, box, "5. UNCERTAINTY ANALYSIS")
        uncertainty = summary.uncertainty_statistics
        stats = uncertainty.uncertainty_score
        lines = [
            f"Actual Phase 4 evaluations: {uncertainty.actual_evaluation_count}",
            (
                f"Mean / Max uncertainty: {stats.mean:.3f} / "
                f"{stats.maximum:.3f}"
                if stats
                else "Mean / Max uncertainty: N/A"
            ),
            f"High-uncertainty frames: {uncertainty.high_uncertainty_frame_count}",
        ]
        self._text_lines(draw, lines, box[0] + 25, box[1] + 65)
        self._line_chart(
            draw,
            summary.trends.uncertainty,
            (box[0] + 25, box[1] + 155, box[2] - 25, box[3] - 20),
            (80, 175, 245),
            (0.0, 1.0),
        )

    def _carbon_panel(
        self,
        draw: ImageDraw.ImageDraw,
        summary: SessionSummary,
        box: Tuple[int, int, int, int],
    ) -> None:
        self._panel(draw, box, "6. CARBON INTELLIGENCE")
        carbon = summary.carbon_statistics
        carbon_factor = carbon.carbon_factor_kg_co2e_per_kg
        footprint = carbon.per_evaluation_carbon_footprint_kg_co2e
        avoided = carbon.per_evaluation_estimated_avoided_emissions_kg_co2e
        lines = [
            f"Actual Phase 5 evaluations: {carbon.actual_evaluation_count}",
            (
                f"Mean carbon factor: {carbon_factor.mean:.4f} kg CO2e/kg"
                if carbon_factor
                else "Mean carbon factor: N/A"
            ),
            (
                f"Mean scene estimate: {footprint.mean:.4f} kg CO2e"
                if footprint
                else "Mean scene estimate: N/A"
            ),
            (
                "Mean avoided-emissions estimate: "
                f"{avoided.mean:.4f} kg CO2e"
                if avoided
                else "Mean avoided-emissions estimate: N/A"
            ),
            "Cumulative session total: N/A (no cross-frame identity tracking)",
        ]
        self._text_lines(draw, lines, box[0] + 25, box[1] + 65)
        self._line_chart(
            draw,
            summary.trends.carbon_footprint_kg_co2e,
            (box[0] + 25, box[1] + 220, box[2] - 25, box[3] - 20),
            self.ACCENT,
            None,
        )

    def _circular_panel(
        self,
        draw: ImageDraw.ImageDraw,
        summary: SessionSummary,
        box: Tuple[int, int, int, int],
    ) -> None:
        self._panel(draw, box, "7. CIRCULAR ECONOMY")
        circular = summary.circular_economy_statistics
        score = circular.sustainability_score
        lines = [
            f"Actual Phase 6 evaluations: {circular.actual_evaluation_count}",
            f"Dominant route: {circular.dominant_session_recommendation or 'N/A'}",
            (
                f"Mean sustainability score: {score.mean:.3f}"
                if score
                else "Mean sustainability score: N/A"
            ),
            (
                f"Average recyclability: {circular.average_recyclability_percent:.2f}%"
                if circular.average_recyclability_percent is not None
                else "Average recyclability: N/A"
            ),
        ]
        self._text_lines(draw, lines, box[0] + 25, box[1] + 65)
        self._bar_chart(
            draw,
            circular.recommendation_distribution,
            (box[0] + 25, box[1] + 185, box[2] - 25, box[3] - 20),
            8,
        )

    def _final_panel(
        self,
        draw: ImageDraw.ImageDraw,
        summary: SessionSummary,
        box: Tuple[int, int, int, int],
    ) -> None:
        self._panel(draw, box, "8. FINAL ECOHAZNET ASSESSMENT")
        final = summary.final_assessment
        lines = [
            f"Overall risk: {final.overall_risk or 'N/A'}",
            f"Overall uncertainty: {final.overall_uncertainty or 'N/A'}",
            f"Environmental impact: {final.environmental_impact or 'N/A'}",
            f"Circular economy: {final.circular_economy_recommendation or 'N/A'}",
            f"{final.decision_label}: {final.circular_economy_recommendation or 'N/A'}",
        ]
        self._text_lines(draw, lines, box[0] + 35, box[1] + 80, spacing=48)
        notes = summary.cross_phase_analysis.notes or ["Cross-phase analytics available in JSON."]
        self._text_lines(draw, notes[:3], box[0] + 35, box[1] + 330, spacing=32, muted=True)

    def _text_lines(
        self,
        draw: ImageDraw.ImageDraw,
        lines: Iterable[str],
        x_pos: int,
        y_pos: int,
        spacing: int = 34,
        muted: bool = False,
    ) -> None:
        for line in lines:
            draw.text(
                (x_pos, y_pos),
                str(line),
                font=self._small_font if muted else self._body_font,
                fill=self.MUTED if muted else self.TEXT,
            )
            y_pos += spacing

    def _bar_chart(
        self,
        draw: ImageDraw.ImageDraw,
        values: Mapping[str, int],
        box: Tuple[int, int, int, int],
        limit: int,
    ) -> None:
        items = sorted(values.items(), key=lambda item: (-item[1], item[0]))[:limit]
        if not items:
            draw.text(
                (box[0], box[1] + 20),
                "No observations",
                font=self._body_font,
                fill=self.MUTED,
            )
            return
        maximum = max(value for _, value in items) or 1
        row_height = max(26, (box[3] - box[1]) // len(items))
        for index, (label, value) in enumerate(items):
            y_pos = box[1] + index * row_height
            draw.text((box[0], y_pos), label[:30], font=self._small_font, fill=self.TEXT)
            bar_left = box[0] + 300
            bar_width = int((box[2] - bar_left - 70) * value / maximum)
            draw.rounded_rectangle(
                (bar_left, y_pos + 3, bar_left + bar_width, y_pos + 22),
                radius=5,
                fill=self.ACCENT,
            )
            draw.text((box[2] - 55, y_pos), str(value), font=self._small_font, fill=self.TEXT)

    def _line_chart(
        self,
        draw: ImageDraw.ImageDraw,
        points: List[Dict[str, float]],
        box: Tuple[int, int, int, int],
        color: Tuple[int, int, int],
        fixed_range: Optional[Tuple[float, float]],
    ) -> None:
        if not points:
            draw.text(
                (box[0], box[1] + 20),
                "No observations",
                font=self._body_font,
                fill=self.MUTED,
            )
            return
        x_values = [point["frame_index"] for point in points]
        y_values = [point["value"] for point in points]
        x_min, x_max = min(x_values), max(x_values)
        if fixed_range is None:
            y_min, y_max = min(y_values), max(y_values)
            if y_min == y_max:
                padding = max(abs(y_min) * 0.1, 0.01)
                y_min, y_max = y_min - padding, y_max + padding
        else:
            y_min, y_max = fixed_range
        coordinates = []
        for x_value, y_value in zip(x_values, y_values):
            x_fraction = 0.0 if x_max == x_min else (x_value - x_min) / (x_max - x_min)
            y_fraction = (y_value - y_min) / max(y_max - y_min, 1e-12)
            coordinates.append(
                (
                    box[0] + int(x_fraction * (box[2] - box[0])),
                    box[3]
                    - int(
                        np.clip(y_fraction, 0.0, 1.0)
                        * (box[3] - box[1])
                    ),
                )
            )
        if len(coordinates) == 1:
            x_pos, y_pos = coordinates[0]
            draw.ellipse((x_pos - 4, y_pos - 4, x_pos + 4, y_pos + 4), fill=color)
        else:
            draw.line(coordinates, fill=color, width=4, joint="curve")


class SessionSummaryGenerator:
    """Finalize an accumulator and create JSON, PNG, and metrics CSV."""

    def __init__(self, output_root: Path = DEFAULT_SESSION_ROOT) -> None:
        self._output_root = output_root
        self._renderer = SessionSummaryRenderer()

    def export(self, summary: SessionSummary) -> Dict[str, Path]:
        """Create the predictable ``runs/sessions/<session_id>`` artifacts."""
        session_directory = self._output_root / summary.metadata.session_id
        paths = {
            "json": session_directory / "session_summary.json",
            "png": session_directory / "session_summary.png",
            "csv": session_directory / "session_metrics.csv",
        }
        SessionSummaryExporter.export_json(summary, paths["json"])
        SessionSummaryExporter.export_metrics_csv(summary, paths["csv"])
        self._renderer.render(summary, paths["png"])
        LOGGER.info("EcoHazNet session summary exported to '%s'.", session_directory)
        return paths

    def finalize_and_export(
        self,
        accumulator: SessionAccumulator,
        ended_at: Optional[datetime] = None,
        total_frames_observed: Optional[int] = None,
        dropped_or_skipped_frames: Optional[int] = None,
    ) -> Tuple[SessionSummary, Dict[str, Path]]:
        """Finalize accumulated observations and export all artifacts."""
        summary = accumulator.finalize(
            ended_at=ended_at,
            total_frames_observed=total_frames_observed,
            dropped_or_skipped_frames=dropped_or_skipped_frames,
        )
        return summary, self.export(summary)
