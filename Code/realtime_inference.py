"""Real-time EcoHazNet orchestration for in-memory webcam/video frames.

This module connects the existing Phase 2A through Phase 6 engines. It does
not reimplement any scientific algorithm. Mandatory object/scene phases run
for every processed frame; the expensive uncertainty, carbon, and decision
phases are scheduled at configurable intervals and expose freshness flags so
session analytics can distinguish new observations from cached display data.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Protocol, Tuple

import cv2
import numpy as np

from carbon_intelligence import (
    CarbonIntelligenceConfig,
    CarbonIntelligenceEngine,
    SceneCarbonSummary,
)
from circular_economy_decision import (
    CircularEconomyDecisionEngine,
    SceneDecisionSummary,
)
from contamination_modeling import (
    ContaminationAssessment,
    ContaminationModelingEngine,
)
from hazard_prediction import (
    HazardAssessedPerceptionResult,
    HazardPredictionBranch,
)
from perception_engine import (
    ModelConfig,
    PerceptionConfig,
    PerceptionEngine,
    PerceptionResult,
    resolve_class_names_from_phase_one,
)
from prediction_output_pipeline import (
    OutputPipelineConfig,
    PredictionOutputPipeline,
    StandardizedFrameOutput,
)
from scene_risk_assessment import SceneRiskAssessment, SceneRiskAssessmentEngine
from spatial_relationship_analysis import (
    SpatialRelationshipAnalysisEngine,
    SpatialSceneGraph,
)
from uncertainty_analysis import (
    ReliabilityReport,
    UncertaintyEstimationConfig,
    UncertaintyEstimationEngine,
)


LOGGER = logging.getLogger("realtime_inference")
DEFAULT_UNCERTAINTY_INTERVAL = 5
DEFAULT_ENVIRONMENT_INTERVAL = 5
DEFAULT_DECISION_INTERVAL = 5
DEFAULT_FPS_WINDOW = 30


@dataclass(frozen=True)
class RealtimePipelineConfig:
    """Configuration for reusable real-time Phase 2A–6 orchestration."""

    weights_path: Optional[Path] = None
    mwkb_path: Optional[Path] = None
    output_directory: Path = Path("runs/realtime")
    device_preference: Tuple[str, ...] = ("cuda", "mps", "cpu")
    uncertainty_every: int = DEFAULT_UNCERTAINTY_INTERVAL
    environment_every: int = DEFAULT_ENVIRONMENT_INTERVAL
    decision_every: int = DEFAULT_DECISION_INTERVAL
    uncertainty_passes: int = 8
    fps_window_size: int = DEFAULT_FPS_WINDOW

    def validate(self) -> None:
        """Validate scheduling and checkpoint settings before initialization."""
        interval_values = {
            "uncertainty_every": self.uncertainty_every,
            "environment_every": self.environment_every,
            "decision_every": self.decision_every,
            "uncertainty_passes": self.uncertainty_passes,
            "fps_window_size": self.fps_window_size,
        }
        for name, value in interval_values.items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer; received {value!r}.")
        if self.weights_path is not None and not self.weights_path.is_file():
            raise FileNotFoundError(
                f"Realtime checkpoint not found at '{self.weights_path}'. Provide a "
                "valid Batch 1 best.pt path with --weights."
            )


@dataclass
class RealtimeFrameResult:
    """Complete frame-level output contract for live display and Batch 3."""

    frame_index: int
    timestamp_seconds: float
    instantaneous_fps: float
    smoothed_fps: float
    processing_time_seconds: float
    perception_result: PerceptionResult
    hazard_result: HazardAssessedPerceptionResult
    standardized_prediction: StandardizedFrameOutput
    spatial_result: SpatialSceneGraph
    contamination_result: ContaminationAssessment
    scene_risk_result: SceneRiskAssessment
    uncertainty_result: Optional[ReliabilityReport]
    carbon_result: Optional[SceneCarbonSummary]
    circular_economy_result: Optional[SceneDecisionSummary]
    uncertainty_updated: bool = False
    carbon_updated: bool = False
    decision_updated: bool = False
    optional_phase_errors: Dict[str, str] = field(default_factory=dict)


@dataclass
class RealtimeSessionResult:
    """Lightweight session handoff; raw image frames are never retained."""

    source_type: str
    source_value: str
    started_at_utc: str
    ended_at_utc: str
    duration_seconds: float
    frames_observed: int
    frames_processed: int
    dropped_frames: Optional[int]
    frame_results: List[RealtimeFrameResult]
    retained_results_truncated: bool


class RealtimeDashboardProtocol(Protocol):
    """Minimal rendering interface required by ``RealtimeSessionRunner``."""

    def render(
        self,
        frame_bgr: np.ndarray,
        frame_result: RealtimeFrameResult,
        session_elapsed_seconds: float,
        frames_processed: int,
    ) -> np.ndarray:
        """Return one display-ready OpenCV canvas."""

    def reset(self) -> None:
        """Reset bounded live display history."""

    def save_snapshot(self, dashboard_bgr: np.ndarray, frame_index: int) -> Path:
        """Persist the current dashboard canvas and return its path."""


class MovingAverageFPS:
    """Compute actual instantaneous and bounded moving-average FPS."""

    def __init__(self, window_size: int) -> None:
        self._window_size = window_size
        self._durations: List[float] = []

    def update(self, elapsed_seconds: float) -> Tuple[float, float]:
        """Add one measured duration and return instantaneous/smoothed FPS."""
        safe_elapsed = max(float(elapsed_seconds), 1e-12)
        self._durations.append(safe_elapsed)
        if len(self._durations) > self._window_size:
            self._durations.pop(0)
        instantaneous_fps = 1.0 / safe_elapsed
        smoothed_fps = len(self._durations) / sum(self._durations)
        return instantaneous_fps, smoothed_fps


class RealtimeInferencePipeline:
    """Initialize all Phase 2A–6 engines once and process many frames."""

    def __init__(self, config: RealtimePipelineConfig) -> None:
        config.validate()
        self._config = config
        class_names = resolve_class_names_from_phase_one()
        perception_config = PerceptionConfig(
            model=ModelConfig(
                custom_weights_path=config.weights_path,
                device_preference=config.device_preference,
                num_classes=len(class_names),
            )
        )
        self._perception_engine = PerceptionEngine(
            perception_config,
            class_names_override=class_names,
        )
        self._hazard_branch = HazardPredictionBranch()
        self._output_pipeline = PredictionOutputPipeline(
            OutputPipelineConfig(
                output_directory=config.output_directory,
                export_json=False,
                export_csv=False,
            )
        )
        self._spatial_engine = SpatialRelationshipAnalysisEngine()
        self._contamination_engine = ContaminationModelingEngine()
        self._risk_engine = SceneRiskAssessmentEngine()
        self._uncertainty_engine = UncertaintyEstimationEngine(
            self._perception_engine,
            UncertaintyEstimationConfig(num_stochastic_passes=config.uncertainty_passes),
        )
        self._carbon_engine: Optional[CarbonIntelligenceEngine]
        try:
            self._carbon_engine = CarbonIntelligenceEngine(
                CarbonIntelligenceConfig(mwkb_path_override=config.mwkb_path)
            )
        except Exception as error:  # optional phase remains isolated
            self._carbon_engine = None
            LOGGER.error("Phase 5 initialization unavailable: %s", error)
        self._decision_engine = CircularEconomyDecisionEngine()
        self._fps = MovingAverageFPS(config.fps_window_size)
        self._last_uncertainty: Optional[ReliabilityReport] = None
        self._last_carbon: Optional[SceneCarbonSummary] = None
        self._last_decision: Optional[SceneDecisionSummary] = None
        LOGGER.info(
            "Realtime engines initialized once; device=%s, model=%s.",
            self._perception_engine.device,
            self._perception_engine.model.model_variant,
        )

    @property
    def device(self) -> str:
        """Return the Phase 2A execution device."""
        return self._perception_engine.device

    @property
    def class_names(self) -> Dict[int, str]:
        """Return a copy of the authoritative class mapping."""
        return dict(self._perception_engine.class_names)

    @staticmethod
    def _is_scheduled(frame_index: int, interval: int) -> bool:
        """Run on the first frame and then every configured interval."""
        return frame_index == 0 or (frame_index + 1) % interval == 0

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        frame_index: int,
        timestamp_seconds: float,
    ) -> RealtimeFrameResult:
        """Run the complete scheduled EcoHazNet pipeline on one BGR frame."""
        frame_started = time.perf_counter()

        try:
            perception = self._perception_engine.run_on_frame(
                frame_bgr,
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
            )
            hazard = self._hazard_branch.assess(perception)
            standardized = self._output_pipeline.standardize(hazard)
            spatial = self._spatial_engine.analyze(standardized)
            contamination = self._contamination_engine.assess(spatial)
            risk = self._risk_engine.assess(spatial, contamination)
        except Exception as error:
            raise RuntimeError(
                f"Mandatory Phase 2A–3C processing failed for frame "
                f"{frame_index}: {error}"
            ) from error

        optional_errors: Dict[str, str] = {}
        uncertainty_updated = False
        carbon_updated = False
        decision_updated = False

        if self._is_scheduled(frame_index, self._config.uncertainty_every):
            try:
                self._last_uncertainty = self._uncertainty_engine.analyze_frame(
                    frame_bgr,
                    frame_index=frame_index,
                    timestamp_seconds=timestamp_seconds,
                    associated_scene_risk_level=risk.scene_risk_level.value,
                    knowledge_base_version=risk.knowledge_base_version,
                )
                uncertainty_updated = True
            except Exception as error:  # keep last valid optional result
                optional_errors["phase_4_uncertainty"] = str(error)
                LOGGER.warning("Phase 4 failed on frame %d: %s", frame_index, error)

        decision_due = self._is_scheduled(frame_index, self._config.decision_every)
        environment_due = (
            self._is_scheduled(frame_index, self._config.environment_every)
            or decision_due
        )
        fresh_carbon: Optional[SceneCarbonSummary] = None
        if environment_due:
            if self._carbon_engine is None:
                optional_errors["phase_5_carbon"] = "Carbon engine is unavailable."
            else:
                try:
                    fresh_carbon = self._carbon_engine.enrich_frame(
                        standardized,
                        associated_scene_risk_level=risk.scene_risk_level.value,
                        knowledge_base_version=risk.knowledge_base_version,
                        reliability_report=(
                            self._last_uncertainty if uncertainty_updated else None
                        ),
                    )
                    self._last_carbon = fresh_carbon
                    carbon_updated = True
                except Exception as error:
                    optional_errors["phase_5_carbon"] = str(error)
                    LOGGER.warning("Phase 5 failed on frame %d: %s", frame_index, error)

        if decision_due:
            if fresh_carbon is None:
                optional_errors["phase_6_decision"] = (
                    "A fresh Phase 5 result was unavailable for this frame."
                )
            else:
                try:
                    self._last_decision = self._decision_engine.decide_frame(fresh_carbon)
                    decision_updated = True
                except Exception as error:
                    optional_errors["phase_6_decision"] = str(error)
                    LOGGER.warning("Phase 6 failed on frame %d: %s", frame_index, error)

        processing_time = time.perf_counter() - frame_started
        instantaneous_fps, smoothed_fps = self._fps.update(processing_time)
        return RealtimeFrameResult(
            frame_index=frame_index,
            timestamp_seconds=float(timestamp_seconds),
            instantaneous_fps=instantaneous_fps,
            smoothed_fps=smoothed_fps,
            processing_time_seconds=processing_time,
            perception_result=perception,
            hazard_result=hazard,
            standardized_prediction=standardized,
            spatial_result=spatial,
            contamination_result=contamination,
            scene_risk_result=risk,
            uncertainty_result=self._last_uncertainty,
            carbon_result=self._last_carbon,
            circular_economy_result=self._last_decision,
            uncertainty_updated=uncertainty_updated,
            carbon_updated=carbon_updated,
            decision_updated=decision_updated,
            optional_phase_errors=optional_errors,
        )

    def process_frames(
        self,
        frames: Iterator[np.ndarray],
        timestamp_provider: Optional[Callable[[int], float]] = None,
    ) -> Iterator[RealtimeFrameResult]:
        """Yield structured results for an arbitrary in-memory frame stream."""
        started = time.perf_counter()
        for frame_index, frame_bgr in enumerate(frames):
            timestamp = (
                timestamp_provider(frame_index)
                if timestamp_provider is not None
                else time.perf_counter() - started
            )
            yield self.process_frame(frame_bgr, frame_index, timestamp)


@dataclass(frozen=True)
class CaptureSourceConfig:
    """Webcam or prerecorded-video capture configuration."""

    webcam_index: Optional[int] = None
    video_path: Optional[Path] = None
    requested_width: Optional[int] = None
    requested_height: Optional[int] = None
    requested_fps: Optional[float] = None
    window_name: str = "EcoHazNet Live"
    max_retained_results: int = 1000

    def validate(self) -> None:
        """Ensure exactly one valid real-time source is configured."""
        if (self.webcam_index is None) == (self.video_path is None):
            raise ValueError("Provide exactly one of webcam_index or video_path.")
        if self.webcam_index is not None and self.webcam_index < 0:
            raise ValueError("webcam_index must be non-negative.")
        if self.video_path is not None and not self.video_path.is_file():
            raise FileNotFoundError(f"Video file not found at '{self.video_path}'.")
        if self.max_retained_results <= 0:
            raise ValueError("max_retained_results must be positive.")


class RealtimeSessionRunner:
    """Own capture/display lifecycle and guarantee OpenCV resource cleanup."""

    def __init__(
        self,
        pipeline: RealtimeInferencePipeline,
        source_config: CaptureSourceConfig,
        dashboard: RealtimeDashboardProtocol,
    ) -> None:
        source_config.validate()
        self._pipeline = pipeline
        self._source = source_config
        self._dashboard = dashboard

    def _open_capture(self) -> cv2.VideoCapture:
        """Open and configure a webcam or video source."""
        source = (
            self._source.webcam_index
            if self._source.webcam_index is not None
            else str(self._source.video_path)
        )
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Unable to open realtime source '{source}'.")

        if self._source.webcam_index is not None:
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if self._source.requested_width is not None:
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._source.requested_width)
            if self._source.requested_height is not None:
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._source.requested_height)
            if self._source.requested_fps is not None:
                capture.set(cv2.CAP_PROP_FPS, self._source.requested_fps)

        LOGGER.info(
            "Opened %s source '%s' at %.0fx%.0f, reported FPS %.2f.",
            "webcam" if self._source.webcam_index is not None else "video",
            source,
            capture.get(cv2.CAP_PROP_FRAME_WIDTH),
            capture.get(cv2.CAP_PROP_FRAME_HEIGHT),
            capture.get(cv2.CAP_PROP_FPS),
        )
        return capture

    def run(
        self,
        frame_consumer: Optional[Callable[[RealtimeFrameResult], None]] = None,
    ) -> RealtimeSessionResult:
        """Run until Q/ESC, end-of-video, or capture failure."""
        capture = self._open_capture()
        source_type = "webcam" if self._source.webcam_index is not None else "video"
        source_value = (
            str(self._source.webcam_index)
            if self._source.webcam_index is not None
            else str(self._source.video_path)
        )
        started_wall = datetime.now(timezone.utc)
        started_clock = time.perf_counter()
        frame_results: deque[RealtimeFrameResult] = deque(
            maxlen=self._source.max_retained_results
        )
        frames_observed = 0
        frames_processed = 0
        retained_results_truncated = False
        paused = False
        frame_index = 0

        LOGGER.info("Realtime session started: %s=%s.", source_type, source_value)
        try:
            while True:
                if paused:
                    key = cv2.waitKey(30) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if key == ord("p"):
                        paused = False
                    elif key == ord("r"):
                        self._dashboard.reset()
                    continue

                success, frame_bgr = capture.read()
                if not success:
                    if source_type == "video":
                        LOGGER.info("Reached end of video stream.")
                    else:
                        LOGGER.warning("Webcam frame capture failed; stopping safely.")
                    break
                frames_observed += 1

                if source_type == "video":
                    video_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
                    timestamp_seconds = max(0.0, video_ms / 1000.0)
                else:
                    timestamp_seconds = time.perf_counter() - started_clock

                frame_result = self._pipeline.process_frame(
                    frame_bgr, frame_index, timestamp_seconds
                )
                if len(frame_results) == self._source.max_retained_results:
                    retained_results_truncated = True
                frame_results.append(frame_result)
                frames_processed += 1
                if frame_consumer is not None:
                    frame_consumer(frame_result)

                dashboard_frame = self._dashboard.render(
                    frame_bgr,
                    frame_result,
                    time.perf_counter() - started_clock,
                    frames_processed,
                )
                cv2.imshow(self._source.window_name, dashboard_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("p"):
                    paused = True
                elif key == ord("r"):
                    self._dashboard.reset()
                elif key == ord("s"):
                    self._dashboard.save_snapshot(dashboard_frame, frame_index)
                frame_index += 1
        finally:
            capture.release()
            cv2.destroyAllWindows()

        ended_wall = datetime.now(timezone.utc)
        duration = time.perf_counter() - started_clock
        LOGGER.info(
            "Realtime session stopped after %d processed frame(s), %.2f seconds.",
            frames_processed,
            duration,
        )
        return RealtimeSessionResult(
            source_type=source_type,
            source_value=source_value,
            started_at_utc=started_wall.isoformat(),
            ended_at_utc=ended_wall.isoformat(),
            duration_seconds=duration,
            frames_observed=frames_observed,
            frames_processed=frames_processed,
            dropped_frames=0 if source_type == "video" else None,
            frame_results=list(frame_results),
            retained_results_truncated=retained_results_truncated,
        )
