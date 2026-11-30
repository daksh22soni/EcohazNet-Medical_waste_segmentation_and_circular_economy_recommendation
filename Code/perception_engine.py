"""
perception_engine.py

Phase 2A — YOLO-Based Intelligent Perception
EcoHazNet: A YOLO-Based Intelligent Framework for Medical Waste Segmentation,
Hazard Assessment, Carbon Credit Estimation, and Sustainable Recycling
Decision Support.

Purpose
-------
This module implements the core perception architecture of EcoHazNet:

    1. Image preprocessing (explicit, reusable letterbox resize + normalize).
    2. YOLO segmentation model initialization (wrapping the Ultralytics
       YOLO engine, which natively consumes the project's existing
       `master_data.yaml` / YOLO-seg polygon label format).
    3. A unified detection + segmentation inference pipeline.
    4. Post-processing into a standardized, phase-agnostic output contract
       (`PerceptionResult` / `DetectedObject`).
    5. Visualization, checkpoint, and export utilities.
    6. In-memory NumPy frame inference for future streaming deployment.
    7. `PerceptionEngine` — the single public controller class that Phase 3
       (Scene-Level Contamination Intelligence) must depend on.

Scope Note
----------
This file implements Phase 2A's architecture and inference path. Batch 1's
training, tuning, validation, and held-out testing workflow is implemented in
the dedicated ``training_engine.py`` module, keeping deployment inference
independent from training orchestration.

Dependency Note
----------------
This module imports `dataset_verification.py` (Phase 1) directly for
`DatasetConfig`, `DatasetLocator`, `configure_logging`, and
`SUPPORTED_IMAGE_EXTENSIONS`, rather than re-implementing them, per the
project's DRY requirement. `dataset_verification.py` must be present in the
same directory as this file.

Usage
-----
Standalone:
    python perception_engine.py --image path/to/image.jpg --weights runs/best.pt
    python perception_engine.py --folder path/to/images/ --export-json out.json

As a library (used by Phase 3):
    from perception_engine import PerceptionEngine, PerceptionConfig

    engine = PerceptionEngine(PerceptionConfig())
    result = engine.run_on_image(Path("sample.jpg"))

    # OpenCV/webcam frames are BGR uint8 arrays and remain in memory.
    frame_result = engine.run_on_frame(frame, frame_index=0)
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
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# --- Third-Party Libraries ---
import cv2
import numpy as np
from tqdm import tqdm

# --- Project Imports (Phase 1) ---
from dataset_verification import (
    DatasetConfig,
    DatasetLocator,
    SUPPORTED_IMAGE_EXTENSIONS,
    configure_logging,
)


# ======================================================================
# 2. GLOBAL CONSTANTS
# ======================================================================

# Default Ultralytics YOLO segmentation variant used when no fine-tuned
# checkpoint is supplied. This downloads generic COCO-pretrained weights.
DEFAULT_MODEL_VARIANT: str = "yolov8n-seg.pt"

# Default square input resolution. Matches the dataset's native 640x640
# images (confirmed during Phase 1 EDA), but remains configurable.
DEFAULT_IMAGE_SIZE: int = 640

# Default confidence and IoU thresholds for detection filtering.
DEFAULT_CONFIDENCE_THRESHOLD: float = 0.25
DEFAULT_IOU_THRESHOLD: float = 0.45

# Safety cap on the number of detections returned per image.
DEFAULT_MAX_DETECTIONS_PER_IMAGE: int = 300

# Standard YOLO letterbox padding color (mid-gray), used when resizing
# non-square or mismatched-resolution images to a square input tensor.
DEFAULT_LETTERBOX_PADDING_COLOR: Tuple[int, int, int] = (114, 114, 114)

# Default random seed, kept here for reproducibility utilities that later
# phases (e.g., the Phase 2 training engine) will also rely on.
DEFAULT_RANDOM_SEED: int = 42

# Model export formats EcoHazNet is designed to support for deployment
# (Part 7 of the constitution: Model Export Readiness).
SUPPORTED_MODEL_EXPORT_FORMATS: Tuple[str, ...] = ("onnx", "torchscript")

# Device detection preference order (Part 5: CUDA -> Apple Metal -> CPU).
SUPPORTED_DEVICE_PREFERENCE_ORDER: Tuple[str, ...] = ("cuda", "mps", "cpu")

# Module-level logger. Configured via `configure_logging()`, reused from
# Phase 1, when this module is run standalone.
LOGGER: logging.Logger = logging.getLogger("perception_engine")


# ======================================================================
# 3. CONFIGURATION
# ======================================================================

@dataclass(frozen=True)
class PreprocessingConfig:
    """
    Configuration for the image preprocessing pipeline.

    Attributes:
        target_image_size: Square side length (pixels) that every image is
            letterboxed to before being handed to the model.
        normalize_pixel_values: Whether to scale pixel values to [0, 1].
        letterbox_padding_color: RGB color used to pad the shorter image
            dimension during letterbox resizing.
    """

    target_image_size: int = DEFAULT_IMAGE_SIZE
    normalize_pixel_values: bool = True
    letterbox_padding_color: Tuple[int, int, int] = DEFAULT_LETTERBOX_PADDING_COLOR


@dataclass(frozen=True)
class ModelConfig:
    """
    Configuration for the YOLO segmentation model.

    Attributes:
        model_variant: Ultralytics model identifier used when
            `custom_weights_path` is not provided (e.g. pretrained
            COCO weights such as "yolov8n-seg.pt").
        custom_weights_path: Path to a fine-tuned EcoHazNet checkpoint.
            When provided, this takes priority over `model_variant`.
        device_preference: Ordered device preference used for execution.
        num_classes: Expected number of classes, used only for informational
            consistency checks against the loaded model/dataset.
    """

    model_variant: str = DEFAULT_MODEL_VARIANT
    custom_weights_path: Optional[Path] = None
    device_preference: Tuple[str, ...] = SUPPORTED_DEVICE_PREFERENCE_ORDER
    num_classes: int = 0


@dataclass(frozen=True)
class PostprocessingConfig:
    """
    Configuration for detection/segmentation post-processing.

    Attributes:
        confidence_threshold: Minimum confidence for a detection to be kept.
        iou_threshold: IoU threshold used for non-maximum suppression.
        max_detections_per_image: Upper bound on returned detections.
    """

    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD
    iou_threshold: float = DEFAULT_IOU_THRESHOLD
    max_detections_per_image: int = DEFAULT_MAX_DETECTIONS_PER_IMAGE


@dataclass(frozen=True)
class PerceptionConfig:
    """
    Aggregated configuration for the entire Phase 2A perception pipeline.

    Attributes:
        preprocessing: Image preprocessing settings.
        model: Model initialization settings.
        postprocessing: Detection/segmentation filtering settings.
    """

    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    postprocessing: PostprocessingConfig = field(default_factory=PostprocessingConfig)


# ----------------------------------------------------------------------
# Output Contract Dataclasses
# ----------------------------------------------------------------------
# These dataclasses are the standardized interface between Phase 2A and
# every later phase. Later phases must only depend on these structures.
# ----------------------------------------------------------------------

@dataclass
class DetectedObject:
    """
    A single detected and segmented medical waste object.

    Attributes:
        class_id: Integer class identifier, matching `master_data.yaml`.
        class_name: Human-readable class name.
        confidence: Detection confidence score in [0, 1].
        bounding_box_xyxy: (x_min, y_min, x_max, y_max) in original image
            pixel coordinates.
        segmentation_polygon: List of (x, y) polygon vertices in original
            image pixel coordinates, or None if no mask was produced.
        hazard_level: Reserved for Phase 2B (Hazard Prediction Branch).
            Always None at the end of Phase 2A; populated later without
            requiring changes to this data contract.
    """

    class_id: int
    class_name: str
    confidence: float
    bounding_box_xyxy: Tuple[float, float, float, float]
    segmentation_polygon: Optional[List[Tuple[float, float]]] = None
    hazard_level: Optional[str] = None


@dataclass
class PerceptionResult:
    """
    Complete perception output for a single image.

    Attributes:
        image_path: Source image path, or None for in-memory-only inputs.
        image_width: Original image width in pixels.
        image_height: Original image height in pixels.
        detected_objects: All detected objects passing post-processing.
        inference_time_seconds: Wall-clock time for the model forward pass.
        model_variant: Identifier of the weights used to produce this result.
        frame_index: Optional zero-based stream frame index.
        timestamp_seconds: Optional non-negative timestamp within a stream.
    """

    image_path: Optional[Path]
    image_width: int
    image_height: int
    detected_objects: List[DetectedObject]
    inference_time_seconds: float
    model_variant: str
    frame_index: Optional[int] = None
    timestamp_seconds: Optional[float] = None


# ======================================================================
# 4. LOGGER INITIALIZATION
# ======================================================================
# Logging configuration is intentionally reused from Phase 1
# (`dataset_verification.configure_logging`) rather than duplicated here,
# per the project's DRY requirement. See `main()` at the bottom of this
# file for where it is invoked.
# ======================================================================


# ======================================================================
# 5. UTILITY FUNCTIONS
# ======================================================================

def validate_perception_environment() -> None:
    """
    Verify that all hard runtime dependencies for Phase 2A are installed.

    Raises:
        ImportError: If any required dependency (torch, ultralytics,
            opencv-python) is missing, with clear installation guidance.
    """
    missing_dependencies: List[str] = []

    try:
        import torch  # noqa: F401
    except ImportError:
        missing_dependencies.append("torch")

    try:
        import ultralytics  # noqa: F401
    except ImportError:
        missing_dependencies.append("ultralytics")

    try:
        import cv2 as _cv2  # noqa: F401
    except ImportError:
        missing_dependencies.append("opencv-python")

    if missing_dependencies:
        raise ImportError(
            "Phase 2A perception engine cannot start because the following "
            f"required dependencies are missing: {missing_dependencies}. "
            f"Install them with: pip install {' '.join(missing_dependencies)}"
        )


def select_execution_device(device_preference: Tuple[str, ...]) -> str:
    """
    Automatically detect the best available execution device.

    Args:
        device_preference: Ordered device names to try, e.g.
            ("cuda", "mps", "cpu").

    Returns:
        The name of the selected device ("cuda", "mps", or "cpu").

    Raises:
        ImportError: If PyTorch is not installed.
    """
    try:
        import torch
    except ImportError as error:
        raise ImportError(
            "PyTorch is required to select an execution device but is not "
            "installed. Install it following the instructions at "
            "https://pytorch.org/get-started/locally/."
        ) from error

    for candidate_device in device_preference:
        if candidate_device == "cuda" and torch.cuda.is_available():
            return "cuda"
        if (
            candidate_device == "mps"
            and hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ):
            return "mps"
        if candidate_device == "cpu":
            return "cpu"

    return "cpu"


def set_random_seed(seed_value: int = DEFAULT_RANDOM_SEED) -> None:
    """
    Initialize random seeds across Python, NumPy, and PyTorch for
    reproducibility. Intended for reuse by the future Phase 2 training
    engine as well as this phase's deterministic inference paths.

    Args:
        seed_value: The seed value to apply everywhere.
    """
    import random

    random.seed(seed_value)
    np.random.seed(seed_value)

    try:
        import torch

        torch.manual_seed(seed_value)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed_value)
    except ImportError:
        LOGGER.warning(
            "PyTorch not installed; only Python and NumPy seeds were set."
        )

    LOGGER.info("Random seed initialized to %d for reproducibility.", seed_value)


def letterbox_resize(
    image: np.ndarray,
    target_size: int,
    padding_color: Tuple[int, int, int],
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """
    Resize an image to a square canvas while preserving aspect ratio,
    padding the shorter dimension (standard YOLO "letterbox" preprocessing).

    Args:
        image: Input image as an (H, W, 3) RGB NumPy array.
        target_size: Desired square output side length in pixels.
        padding_color: RGB fill color for the padded regions.

    Returns:
        A tuple of:
            - The letterboxed (target_size, target_size, 3) image.
            - The scale factor applied to the original image.
            - The (left, top) padding offsets in pixels.
    """
    original_height, original_width = image.shape[:2]
    scale_factor = min(
        target_size / original_height, target_size / original_width
    )
    resized_width = int(round(original_width * scale_factor))
    resized_height = int(round(original_height * scale_factor))

    resized_image = cv2.resize(
        image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR
    )

    padded_image = np.full(
        (target_size, target_size, 3), padding_color, dtype=np.uint8
    )
    pad_left = (target_size - resized_width) // 2
    pad_top = (target_size - resized_height) // 2
    padded_image[
        pad_top : pad_top + resized_height, pad_left : pad_left + resized_width
    ] = resized_image

    return padded_image, scale_factor, (pad_left, pad_top)


def _import_ultralytics_yolo() -> Any:
    """
    Lazily import the Ultralytics YOLO class, raising a clear error if the
    dependency is missing.

    Returns:
        The `ultralytics.YOLO` class.

    Raises:
        ImportError: If `ultralytics` is not installed.
    """
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise ImportError(
            "The 'ultralytics' package is required for the Phase 2A YOLO "
            "segmentation engine but is not installed. Install it with: "
            "pip install ultralytics"
        ) from error
    return YOLO


def resolve_class_names_from_phase_one(
    dataset_yaml_path: Optional[Path] = None,
) -> Optional[Dict[int, str]]:
    """
    Load the authoritative class-name mapping from the Phase 1 dataset
    configuration, so Phase 2A never trusts a model's own (potentially
    generic, pretrained) class taxonomy over the project's dataset.

    Args:
        dataset_yaml_path: Explicit path to `master_data.yaml`. If None,
            the dataset root is located automatically via
            `DatasetLocator.locate()`.

    Returns:
        A mapping from class ID to class name, or None if the Phase 1
        dataset configuration could not be located.
    """
    try:
        resolved_yaml_path = dataset_yaml_path or DatasetLocator.locate()
        dataset_config = DatasetConfig.from_yaml(resolved_yaml_path)
        return dataset_config.class_names
    except FileNotFoundError:
        LOGGER.warning(
            "Phase 1 dataset configuration not found. Falling back to the "
            "class names reported by the loaded model weights."
        )
        return None


# ======================================================================
# 6. DATASET & IMAGE PREPROCESSING
# ======================================================================
# Note: dataset collection, cleaning, and splitting are permanently owned
# by Phase 1 (see `dataset_verification.py`). This section only covers
# per-image preprocessing performed at inference time.
# ======================================================================

class ImagePreprocessor:
    """
    Loads and prepares individual images for the perception model.

    Even though the underlying Ultralytics engine performs its own
    internal preprocessing, this class gives EcoHazNet an explicit,
    independently testable preprocessing boundary that other phases
    (e.g., Phase 4's repeated stochastic inference) can reuse without
    depending on the model wrapper.
    """

    def __init__(self, config: PreprocessingConfig) -> None:
        """
        Args:
            config: Preprocessing configuration to apply.
        """
        self._config = config

    def load_image(self, image_path: Path) -> np.ndarray:
        """
        Load an image from disk as an RGB NumPy array.

        Args:
            image_path: Path to the image file.

        Returns:
            An (H, W, 3) RGB NumPy array.

        Raises:
            FileNotFoundError: If the image file does not exist.
            ValueError: If the image cannot be decoded (corrupted or
                unsupported format).
        """
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found at '{image_path}'.")

        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            raise ValueError(
                f"Failed to read image at '{image_path}'. The file may be "
                "corrupted or in an unsupported format."
            )

        return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    def preprocess(
        self, image: np.ndarray
    ) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        """
        Apply letterbox resizing and optional normalization to an image.

        Args:
            image: An (H, W, 3) RGB NumPy array.

        Returns:
            A tuple of the preprocessed image, the applied scale factor,
            and the (left, top) padding offsets.
        """
        padded_image, scale_factor, padding_offset = letterbox_resize(
            image,
            self._config.target_image_size,
            self._config.letterbox_padding_color,
        )

        if self._config.normalize_pixel_values:
            padded_image = padded_image.astype(np.float32) / 255.0

        return padded_image, scale_factor, padding_offset


# ======================================================================
# 7. MODEL CLASSES
# ======================================================================

class ModelCheckpointManager:
    """
    Resolves and manages YOLO model weights: fine-tuned checkpoints,
    pretrained fallbacks, and future export targets (ONNX, TorchScript).
    """

    @staticmethod
    def resolve_weights_source(
        custom_weights_path: Optional[Path], default_variant: str
    ) -> str:
        """
        Determine which weights source to load the model from.

        Args:
            custom_weights_path: Optional path to a fine-tuned checkpoint.
            default_variant: Ultralytics pretrained variant identifier to
                fall back to when no custom checkpoint is given.

        Returns:
            A string suitable for passing directly to `ultralytics.YOLO()`.

        Raises:
            FileNotFoundError: If `custom_weights_path` is provided but
                does not exist on disk.
        """
        if custom_weights_path is None:
            return default_variant

        if not custom_weights_path.is_file():
            raise FileNotFoundError(
                f"Custom checkpoint weights not found at "
                f"'{custom_weights_path}'. Verify that the Phase 2 training "
                "engine has produced this checkpoint, or omit "
                "'custom_weights_path' to fall back to pretrained weights."
            )

        return str(custom_weights_path)

    @staticmethod
    def export_model(
        model: "MedicalWastePerceptionModel",
        export_format: str,
        output_directory: Path,
    ) -> Path:
        """
        Export a loaded model to a deployment-ready format.

        Args:
            model: The `MedicalWastePerceptionModel` to export.
            export_format: One of `SUPPORTED_MODEL_EXPORT_FORMATS`.
            output_directory: Directory the exported artifact is written to.

        Returns:
            Path to the exported model file.

        Raises:
            ValueError: If `export_format` is not supported.
        """
        if export_format not in SUPPORTED_MODEL_EXPORT_FORMATS:
            raise ValueError(
                f"Unsupported export format '{export_format}'. Supported "
                f"formats: {SUPPORTED_MODEL_EXPORT_FORMATS}."
            )

        output_directory.mkdir(parents=True, exist_ok=True)
        exported_path_string = model.engine.export(format=export_format)
        LOGGER.info(
            "Exported model to '%s' in '%s' format.",
            exported_path_string,
            export_format,
        )
        return Path(exported_path_string)


class MedicalWastePerceptionModel:
    """
    Encapsulates the underlying Ultralytics YOLO segmentation engine
    behind an EcoHazNet-specific interface, so the rest of the project
    never depends on the Ultralytics API directly.
    """

    def __init__(self, model_config: ModelConfig, device: str) -> None:
        """
        Args:
            model_config: Model initialization configuration.
            device: Execution device selected by `select_execution_device()`.

        Raises:
            ImportError: If `ultralytics` is not installed.
            FileNotFoundError: If a custom checkpoint path is invalid.
        """
        yolo_class = _import_ultralytics_yolo()
        weights_source = ModelCheckpointManager.resolve_weights_source(
            model_config.custom_weights_path, model_config.model_variant
        )

        LOGGER.info(
            "Initializing YOLO segmentation engine from '%s' on device '%s'.",
            weights_source,
            device,
        )
        self._engine = yolo_class(weights_source)
        self._device = device
        self._model_variant = weights_source

        if model_config.custom_weights_path is None:
            LOGGER.warning(
                "No fine-tuned checkpoint provided. The model is using "
                "generic pretrained weights ('%s'), so class predictions "
                "will follow the pretrained taxonomy, not the EcoHazNet "
                "medical waste classes, until a checkpoint from the "
                "Phase 2 training engine is supplied.",
                weights_source,
            )

    @property
    def engine(self) -> Any:
        """The underlying Ultralytics YOLO engine instance."""
        return self._engine

    @property
    def model_variant(self) -> str:
        """Identifier of the weights currently loaded."""
        return self._model_variant

    @property
    def class_names(self) -> Dict[int, str]:
        """Class names as reported by the currently loaded weights."""
        return {int(class_id): name for class_id, name in self._engine.names.items()}

    def predict_single_image(
        self,
        image_source: Any,
        confidence_threshold: float,
        iou_threshold: float,
        image_size: int,
    ) -> Any:
        """
        Run detection + segmentation inference on a single image.

        Args:
            image_source: Image path (str) or in-memory array accepted by
                Ultralytics.
            confidence_threshold: Minimum confidence for a detection.
            iou_threshold: IoU threshold for non-maximum suppression.
            image_size: Square input resolution for inference.

        Returns:
            The raw Ultralytics `Results` object for the image.
        """
        prediction_results = self._engine.predict(
            source=image_source,
            conf=confidence_threshold,
            iou=iou_threshold,
            imgsz=image_size,
            device=self._device,
            verbose=False,
        )
        return prediction_results[0]


# ======================================================================
# 8. TRAINING FUNCTIONS
# ======================================================================
# Implemented by the dedicated `training_engine.py` controller so that
# deployment inference does not depend on training orchestration.
# ======================================================================


# ======================================================================
# 9. VALIDATION FUNCTIONS
# ======================================================================
# Implemented by `training_engine.py` using the physical `valid` split,
# exposed under Ultralytics' internal `val` key.
# ======================================================================


# ======================================================================
# 10. TESTING FUNCTIONS
# ======================================================================
# Implemented by `training_engine.py` only after checkpoint selection.
# ======================================================================


# ======================================================================
# 11. INFERENCE FUNCTIONS
# ======================================================================

class DetectionPostprocessor:
    """
    Converts raw Ultralytics inference results into EcoHazNet's
    standardized `PerceptionResult` output contract.
    """

    def __init__(
        self, config: PostprocessingConfig, class_names: Dict[int, str]
    ) -> None:
        """
        Args:
            config: Post-processing filtering configuration.
            class_names: Authoritative class ID -> name mapping.
        """
        self._config = config
        self._class_names = class_names

    def convert_results(
        self,
        raw_result: Any,
        image_path: Optional[Path],
        inference_time_seconds: float,
        model_variant: str,
        frame_index: Optional[int] = None,
        timestamp_seconds: Optional[float] = None,
    ) -> PerceptionResult:
        """
        Convert a raw Ultralytics `Results` object into a `PerceptionResult`.

        Args:
            raw_result: The raw Ultralytics result for one image.
            image_path: Source image path, if any.
            inference_time_seconds: Measured inference wall-clock time.
            model_variant: Identifier of the weights used for inference.
            frame_index: Optional zero-based stream frame index.
            timestamp_seconds: Optional timestamp within a stream.

        Returns:
            A populated `PerceptionResult`.
        """
        detected_objects: List[DetectedObject] = []

        boxes = raw_result.boxes
        masks = raw_result.masks

        if boxes is not None and len(boxes) > 0:
            box_coordinates = boxes.xyxy.cpu().numpy()
            confidences = boxes.conf.cpu().numpy()
            class_ids = boxes.cls.cpu().numpy().astype(int)

            polygon_list: List[Optional[List[Tuple[float, float]]]]
            if masks is not None:
                polygon_list = [
                    [(float(x), float(y)) for x, y in polygon]
                    for polygon in masks.xy
                ]
            else:
                polygon_list = [None] * len(box_coordinates)

            for detection_index in range(len(box_coordinates)):
                confidence = float(confidences[detection_index])
                if confidence < self._config.confidence_threshold:
                    continue

                class_id = int(class_ids[detection_index])
                detected_objects.append(
                    DetectedObject(
                        class_id=class_id,
                        class_name=self._class_names.get(
                            class_id, f"unknown_class_{class_id}"
                        ),
                        confidence=confidence,
                        bounding_box_xyxy=tuple(
                            box_coordinates[detection_index].tolist()
                        ),
                        segmentation_polygon=polygon_list[detection_index],
                    )
                )

        image_height, image_width = raw_result.orig_shape
        detected_objects = detected_objects[
            : self._config.max_detections_per_image
        ]

        return PerceptionResult(
            image_path=image_path,
            image_width=int(image_width),
            image_height=int(image_height),
            detected_objects=detected_objects,
            inference_time_seconds=inference_time_seconds,
            model_variant=model_variant,
            frame_index=frame_index,
            timestamp_seconds=timestamp_seconds,
        )


# ======================================================================
# 12. VISUALIZATION FUNCTIONS
# ======================================================================

class PerceptionVisualizer:
    """Draws detection boxes and segmentation polygons onto an image."""

    def __init__(
        self,
        box_color: Tuple[int, int, int] = (0, 255, 0),
        text_color: Tuple[int, int, int] = (255, 255, 255),
    ) -> None:
        """
        Args:
            box_color: RGB color used for bounding boxes and polygons.
            text_color: RGB color used for class/confidence labels.
        """
        self._box_color = box_color
        self._text_color = text_color

    def draw_predictions(
        self, image: np.ndarray, result: PerceptionResult
    ) -> np.ndarray:
        """
        Render all detections in a `PerceptionResult` onto a copy of the
        original image.

        Args:
            image: Original (H, W, 3) RGB image.
            result: Perception result to visualize.

        Returns:
            An annotated copy of the input image.
        """
        annotated_image = image.copy()

        for detected_object in result.detected_objects:
            x_min, y_min, x_max, y_max = [
                int(round(value)) for value in detected_object.bounding_box_xyxy
            ]
            cv2.rectangle(
                annotated_image,
                (x_min, y_min),
                (x_max, y_max),
                self._box_color,
                thickness=2,
            )

            label_text = (
                f"{detected_object.class_name} {detected_object.confidence:.2f}"
            )
            cv2.putText(
                annotated_image,
                label_text,
                (x_min, max(y_min - 8, 0)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                self._text_color,
                thickness=1,
            )

            if detected_object.segmentation_polygon:
                polygon_points = np.array(
                    detected_object.segmentation_polygon, dtype=np.int32
                )
                cv2.polylines(
                    annotated_image,
                    [polygon_points],
                    isClosed=True,
                    color=self._box_color,
                    thickness=2,
                )

        return annotated_image


# ======================================================================
# 13. CHECKPOINT FUNCTIONS
# ======================================================================
# `ModelCheckpointManager` (weights resolution and export) is defined in
# Section 7, alongside the model class it directly serves. This section
# additionally provides result export utilities for downstream phases.
# ======================================================================

class PerceptionResultExporter:
    """Serializes `PerceptionResult` objects for use by later phases."""

    @staticmethod
    def to_serializable_dict(result: PerceptionResult) -> Dict[str, Any]:
        """
        Convert a `PerceptionResult` into a plain, JSON-serializable dict.

        Args:
            result: The perception result to convert.

        Returns:
            A nested dictionary representation of the result.
        """
        return {
            "image_path": str(result.image_path) if result.image_path else None,
            "image_width": result.image_width,
            "image_height": result.image_height,
            "inference_time_seconds": result.inference_time_seconds,
            "model_variant": result.model_variant,
            "frame_index": result.frame_index,
            "timestamp_seconds": result.timestamp_seconds,
            "detected_objects": [
                {
                    "class_id": detected_object.class_id,
                    "class_name": detected_object.class_name,
                    "confidence": detected_object.confidence,
                    "bounding_box_xyxy": list(detected_object.bounding_box_xyxy),
                    "segmentation_polygon": (
                        [list(point) for point in detected_object.segmentation_polygon]
                        if detected_object.segmentation_polygon
                        else None
                    ),
                    "hazard_level": detected_object.hazard_level,
                }
                for detected_object in result.detected_objects
            ],
        }

    @staticmethod
    def export_to_json(results: List[PerceptionResult], output_path: Path) -> None:
        """
        Export a list of `PerceptionResult` objects to a JSON file.

        Args:
            results: Perception results to export.
            output_path: Destination file path.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        serializable_results = [
            PerceptionResultExporter.to_serializable_dict(result)
            for result in results
        ]

        with output_path.open("w", encoding="utf-8") as file_handle:
            json.dump(serializable_results, file_handle, indent=2)

        LOGGER.info(
            "Exported %d perception result(s) to '%s'.",
            len(results),
            output_path,
        )


# ======================================================================
# 14. PIPELINE CONTROLLER CLASS
# ======================================================================

class PerceptionEngine:
    """
    Public entry point for Phase 2A. Composes preprocessing, model
    inference, and post-processing into a single, simple interface.

    Phase 3 (Scene-Level Contamination Intelligence) must interact with
    EcoHazNet's perception system only through this class and the
    `PerceptionResult` / `DetectedObject` output contract.
    """

    def __init__(
        self,
        config: PerceptionConfig,
        class_names_override: Optional[Dict[int, str]] = None,
    ) -> None:
        """
        Args:
            config: Aggregated perception pipeline configuration.
            class_names_override: Optional authoritative class-name mapping
                (typically loaded from the Phase 1 dataset configuration).
                If omitted, class names are taken from the loaded model.

        Raises:
            ImportError: If required dependencies are missing.
            FileNotFoundError: If a custom checkpoint path is invalid.
        """
        validate_perception_environment()

        self._config = config
        self._device = select_execution_device(config.model.device_preference)
        LOGGER.info("Perception engine execution device: '%s'.", self._device)

        self._model = MedicalWastePerceptionModel(config.model, self._device)
        self._class_names = class_names_override or self._model.class_names

        if class_names_override and config.model.custom_weights_path is not None:
            checkpoint_class_names = self._model.class_names
            if checkpoint_class_names != class_names_override:
                raise ValueError(
                    "The custom checkpoint class mapping does not match the "
                    "authoritative EcoHazNet dataset mapping. Refusing to "
                    "continue because class IDs would be interpreted "
                    "incorrectly."
                )
        if (
            config.model.num_classes > 0
            and len(self._class_names) != config.model.num_classes
        ):
            raise ValueError(
                f"Expected {config.model.num_classes} model classes, but the "
                f"resolved class mapping contains {len(self._class_names)}."
            )

        self._preprocessor = ImagePreprocessor(config.preprocessing)
        self._postprocessor = DetectionPostprocessor(
            config.postprocessing, self._class_names
        )
        self._visualizer = PerceptionVisualizer()

    @property
    def device(self) -> str:
        """The execution device selected for this engine instance."""
        return self._device

    @property
    def model(self) -> MedicalWastePerceptionModel:
        """
        The underlying medical waste perception model.

        Exposed for advanced use cases beyond `run_on_image()` /
        `run_on_folder()` -- for example, Phase 4's Monte Carlo Dropout
        uncertainty estimation, which needs direct access to the
        underlying PyTorch model to toggle Dropout layers. Read-only;
        does not change how `PerceptionEngine` itself behaves.
        """
        return self._model

    @property
    def class_names(self) -> Dict[int, str]:
        """Authoritative class ID -> name mapping used by this engine."""
        return self._class_names

    def run_on_image(self, image_path: Path) -> PerceptionResult:
        """
        Run the full perception pipeline on a single image.

        Args:
            image_path: Path to the image file.

        Returns:
            A `PerceptionResult` describing all detected objects.

        Raises:
            FileNotFoundError: If the image does not exist.
        """
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found at '{image_path}'.")

        start_time = time.perf_counter()
        raw_result = self._model.predict_single_image(
            image_source=str(image_path),
            confidence_threshold=self._config.postprocessing.confidence_threshold,
            iou_threshold=self._config.postprocessing.iou_threshold,
            image_size=self._config.preprocessing.target_image_size,
        )
        elapsed_seconds = time.perf_counter() - start_time

        return self._postprocessor.convert_results(
            raw_result, image_path, elapsed_seconds, self._model.model_variant
        )

    def run_on_folder(self, folder_path: Path) -> List[PerceptionResult]:
        """
        Run the full perception pipeline on every supported image in a
        folder.

        Args:
            folder_path: Directory containing images.

        Returns:
            A list of `PerceptionResult` objects, one per image.

        Raises:
            FileNotFoundError: If the folder does not exist.
        """
        if not folder_path.is_dir():
            raise FileNotFoundError(f"Folder not found at '{folder_path}'.")

        image_paths = sorted(
            path
            for path in folder_path.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        )

        if not image_paths:
            LOGGER.warning("No supported images found in '%s'.", folder_path)

        results: List[PerceptionResult] = []
        for image_path in tqdm(image_paths, desc="Running perception engine"):
            results.append(self.run_on_image(image_path))

        return results

    def run_on_frame(
        self,
        frame: np.ndarray,
        frame_index: Optional[int] = None,
        timestamp_seconds: Optional[float] = None,
    ) -> PerceptionResult:
        """Run perception directly on one in-memory BGR frame.

        The loaded model instance is reused. No temporary image is written,
        making this API suitable for the webcam/video controller planned for
        Batch 2 while preserving the same ``PerceptionResult`` contract used
        by image and folder inference.

        Args:
            frame: OpenCV-compatible ``(height, width, 3)`` BGR ``uint8``
                NumPy array.
            frame_index: Optional zero-based index within a stream.
            timestamp_seconds: Optional non-negative stream timestamp.

        Returns:
            Perception output with ``image_path=None`` and optional streaming
            metadata populated.

        Raises:
            TypeError: If ``frame`` is not a NumPy array or is not ``uint8``.
            ValueError: If dimensions or streaming metadata are invalid.
        """
        if not isinstance(frame, np.ndarray):
            raise TypeError(
                "In-memory inference requires a NumPy array; received "
                f"'{type(frame).__name__}'."
            )
        if frame.dtype != np.uint8:
            raise TypeError(
                f"In-memory frame dtype must be uint8, received '{frame.dtype}'."
            )
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(
                "In-memory frame must have shape (height, width, 3) in BGR "
                f"order; received {frame.shape}."
            )
        if frame.shape[0] <= 0 or frame.shape[1] <= 0 or frame.size == 0:
            raise ValueError("In-memory frame must contain at least one pixel.")
        if frame_index is not None:
            if isinstance(frame_index, bool) or not isinstance(frame_index, int):
                raise TypeError("frame_index must be an integer when provided.")
            if frame_index < 0:
                raise ValueError(
                    "frame_index must be non-negative when provided."
                )
        if timestamp_seconds is not None:
            if isinstance(timestamp_seconds, bool) or not isinstance(
                timestamp_seconds, (int, float)
            ):
                raise TypeError(
                    "timestamp_seconds must be numeric when provided."
                )
            if not np.isfinite(timestamp_seconds) or timestamp_seconds < 0.0:
                raise ValueError(
                    "timestamp_seconds must be finite and non-negative when "
                    "provided."
                )

        contiguous_frame = np.ascontiguousarray(frame)
        start_time = time.perf_counter()
        raw_result = self._model.predict_single_image(
            image_source=contiguous_frame,
            confidence_threshold=self._config.postprocessing.confidence_threshold,
            iou_threshold=self._config.postprocessing.iou_threshold,
            image_size=self._config.preprocessing.target_image_size,
        )
        elapsed_seconds = time.perf_counter() - start_time

        return self._postprocessor.convert_results(
            raw_result=raw_result,
            image_path=None,
            inference_time_seconds=elapsed_seconds,
            model_variant=self._model.model_variant,
            frame_index=frame_index,
            timestamp_seconds=timestamp_seconds,
        )

    def visualize(self, image_path: Path, result: PerceptionResult) -> np.ndarray:
        """
        Produce an annotated copy of an image for a given perception result.

        Args:
            image_path: Path to the original image.
            result: The perception result to visualize.

        Returns:
            An annotated (H, W, 3) RGB image.
        """
        original_image = self._preprocessor.load_image(image_path)
        return self._visualizer.draw_predictions(original_image, result)


# ======================================================================
# 15. MAIN FUNCTION
# ======================================================================

def parse_command_line_arguments() -> argparse.Namespace:
    """Parse and return command-line arguments for standalone execution."""
    parser = argparse.ArgumentParser(
        description=(
            "Phase 2A - YOLO-Based Intelligent Perception engine for "
            "EcoHazNet."
        )
    )
    parser.add_argument(
        "--image", type=Path, default=None, help="Path to a single image."
    )
    parser.add_argument(
        "--folder", type=Path, default=None, help="Path to a folder of images."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Path to a fine-tuned checkpoint. Falls back to pretrained "
        "weights if omitted.",
    )
    parser.add_argument(
        "--model-variant",
        type=str,
        default=DEFAULT_MODEL_VARIANT,
        help="Ultralytics YOLO segmentation variant used when --weights is "
        "not provided.",
    )
    parser.add_argument(
        "--confidence-threshold", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD
    )
    parser.add_argument("--iou-threshold", type=float, default=DEFAULT_IOU_THRESHOLD)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument(
        "--export-json",
        type=Path,
        default=None,
        help="Optional path to export results as JSON.",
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
    Standalone entry point: run the Phase 2A perception engine on a single
    image or a folder of images, and optionally export results as JSON.
    """
    arguments = parse_command_line_arguments()
    configure_logging(arguments.log_level)

    LOGGER.info("Starting Phase 2A perception engine.")

    if arguments.image is None and arguments.folder is None:
        LOGGER.error("Provide either --image or --folder to run inference.")
        sys.exit(1)

    try:
        class_names_override = resolve_class_names_from_phase_one()
        if class_names_override is not None:
            LOGGER.info(
                "Loaded %d class name(s) from the Phase 1 dataset "
                "configuration.",
                len(class_names_override),
            )

        perception_config = PerceptionConfig(
            preprocessing=PreprocessingConfig(
                target_image_size=arguments.image_size
            ),
            model=ModelConfig(
                model_variant=arguments.model_variant,
                custom_weights_path=arguments.weights,
                num_classes=(
                    len(class_names_override) if class_names_override else 0
                ),
            ),
            postprocessing=PostprocessingConfig(
                confidence_threshold=arguments.confidence_threshold,
                iou_threshold=arguments.iou_threshold,
            ),
        )

        engine = PerceptionEngine(
            perception_config, class_names_override=class_names_override
        )

        if arguments.image is not None:
            results = [engine.run_on_image(arguments.image)]
        else:
            results = engine.run_on_folder(arguments.folder)

        for result in results:
            LOGGER.info(
                "Image '%s': %d object(s) detected in %.4f seconds.",
                result.image_path,
                len(result.detected_objects),
                result.inference_time_seconds,
            )

        if arguments.export_json is not None:
            PerceptionResultExporter.export_to_json(
                results, arguments.export_json
            )

        LOGGER.info("Phase 2A perception run completed successfully.")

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
        LOGGER.error("Unexpected error during perception engine execution: %s", error)
        sys.exit(1)


if __name__ == "__main__":
    main()
