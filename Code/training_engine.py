"""Phase 2 training, tuning, validation, and held-out testing for EcoHazNet.

The normal command requires only a dataset root. The engine discovers the
fixed train/valid/test layout, verifies all data before creating a run, writes
a run-local Ultralytics data YAML, optionally performs bounded hyperparameter
tuning against validation data, trains the final segmentation model, selects
the deployable checkpoint by a configurable validation metric, and evaluates
that checkpoint once on the held-out test split.

This module is executable source code, but it is not executed automatically.
"""

from __future__ import annotations

# ======================================================================
# 1. IMPORTS
# ======================================================================

import argparse
import csv
import json
import logging
import math
import platform
import random
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml
from tqdm import tqdm

from dataset_verification import (
    DatasetConfig,
    DatasetValidationError,
    DatasetVerificationPipeline,
    VerificationReport,
    VerificationReportPrinter,
    configure_logging,
)
from perception_engine import (
    DEFAULT_IMAGE_SIZE,
    DEFAULT_MODEL_VARIANT,
    DEFAULT_RANDOM_SEED,
    SUPPORTED_DEVICE_PREFERENCE_ORDER,
    select_execution_device,
    set_random_seed,
)


# ======================================================================
# 2. GLOBAL CONSTANTS
# ======================================================================

DEFAULT_OUTPUT_DIRECTORY: Path = Path("runs") / "training" / "medical_waste"
DEFAULT_TRAINING_EPOCHS: int = 100
DEFAULT_TUNING_TRIALS: int = 3
DEFAULT_TUNING_EPOCHS: int = 10
DEFAULT_BATCH_SIZE: int = 16
DEFAULT_WORKERS: int = 8
DEFAULT_PATIENCE: int = 30
DEFAULT_SELECTION_METRIC: str = "seg_map50_95"
DEFAULT_MINIMUM_FREE_DISK_GB: float = 1.0
RUNTIME_DATA_YAML_FILENAME: str = "dataset_config.yaml"
TRAINING_SUMMARY_FILENAME: str = "training_summary.json"
VALIDATION_METRICS_FILENAME: str = "validation_metrics.json"
TEST_METRICS_FILENAME: str = "test_metrics.json"
TUNING_RESULTS_FILENAME: str = "tuning_results.json"
FRAMEWORK_BEST_CHECKPOINT_FILENAME: str = "framework_best.pt"
DEPLOYABLE_BEST_CHECKPOINT_FILENAME: str = "best.pt"
LATEST_CHECKPOINT_FILENAME: str = "last.pt"

SUPPORTED_SELECTION_METRICS: Tuple[str, ...] = (
    "seg_map50_95",
    "seg_map50",
    "box_map50_95",
    "box_map50",
    "precision",
    "recall",
)

METRIC_ALIASES: Dict[str, Tuple[str, ...]] = {
    "seg_map50_95": (
        "metrics/mAP50-95(M)",
        "metrics/seg/mAP50-95",
        "metrics/seg_map50-95",
    ),
    "seg_map50": (
        "metrics/mAP50(M)",
        "metrics/seg/mAP50",
        "metrics/seg_map50",
    ),
    "box_map50_95": (
        "metrics/mAP50-95(B)",
        "metrics/box/mAP50-95",
        "metrics/box_map50-95",
    ),
    "box_map50": (
        "metrics/mAP50(B)",
        "metrics/box/mAP50",
        "metrics/box_map50",
    ),
    "precision": (
        "metrics/precision(M)",
        "metrics/seg/precision",
        "metrics/precision(B)",
    ),
    "recall": (
        "metrics/recall(M)",
        "metrics/seg/recall",
        "metrics/recall(B)",
    ),
}

LOGGER: logging.Logger = logging.getLogger("training_engine")


# ======================================================================
# 3. CONFIGURATION
# ======================================================================


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration for one reproducible training experiment.

    Attributes:
        dataset_root: Only required dataset input.
        model: YOLO segmentation checkpoint or architecture identifier.
        output_directory: Parent for timestamp-isolated experiments.
        epochs: Final-training epoch budget.
        batch: Baseline batch size.
        image_size: Square training and evaluation resolution.
        device: Explicit Ultralytics device string, or ``None`` for auto.
        seed: Reproducibility seed.
        workers: DataLoader worker count.
        optimizer: Baseline optimizer used without tuning.
        tune: Whether to run validation-only hyperparameter search.
        trials: Number of bounded tuning trials.
        tuning_epochs: Epoch budget per tuning trial.
        selection_metric: Validation metric used to compare configurations
            and choose the final epoch checkpoint.
        deterministic: Request deterministic Ultralytics/PyTorch behavior.
        amp: Enable automatic mixed precision where supported.
        patience: Early-stopping patience.
        resume: ``None``, ``"auto"``, or a checkpoint path.
    """

    dataset_root: Path
    model: str = DEFAULT_MODEL_VARIANT
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY
    epochs: int = DEFAULT_TRAINING_EPOCHS
    batch: int = DEFAULT_BATCH_SIZE
    image_size: int = DEFAULT_IMAGE_SIZE
    device: Optional[str] = None
    seed: int = DEFAULT_RANDOM_SEED
    workers: int = DEFAULT_WORKERS
    optimizer: str = "AdamW"
    tune: bool = False
    trials: int = DEFAULT_TUNING_TRIALS
    tuning_epochs: int = DEFAULT_TUNING_EPOCHS
    selection_metric: str = DEFAULT_SELECTION_METRIC
    deterministic: bool = True
    amp: bool = True
    patience: int = DEFAULT_PATIENCE
    resume: Optional[str] = None

    def validate(self) -> None:
        """Validate configuration before dataset scanning or training.

        Raises:
            ValueError: If a numeric setting or option is invalid.
        """
        positive_values = {
            "epochs": self.epochs,
            "batch": self.batch,
            "image_size": self.image_size,
            "workers": self.workers,
            "trials": self.trials,
            "tuning_epochs": self.tuning_epochs,
        }
        invalid_values = {
            name: value
            for name, value in positive_values.items()
            if value < 1 and name != "workers"
        }
        if self.workers < 0:
            invalid_values["workers"] = self.workers
        if invalid_values:
            raise ValueError(
                f"Training configuration values are invalid: {invalid_values}."
            )
        if self.selection_metric not in SUPPORTED_SELECTION_METRICS:
            raise ValueError(
                f"Unsupported selection metric '{self.selection_metric}'. "
                f"Choose one of {SUPPORTED_SELECTION_METRICS}."
            )
        if self.tune and self.resume is not None:
            raise ValueError(
                "--tune and --resume cannot be combined. Complete tuning and "
                "final training as a new experiment, or resume an existing "
                "final-training checkpoint."
            )
        if self.patience < 0:
            raise ValueError("patience must be zero or greater.")
        if not self.model.strip():
            raise ValueError("model must be a non-empty checkpoint or identifier.")
        if not self.optimizer.strip():
            raise ValueError("optimizer must be a non-empty Ultralytics option.")


@dataclass(frozen=True)
class TuningTrialResult:
    """Configuration and validation outcome for one tuning trial."""

    trial_index: int
    hyperparameters: Dict[str, Any]
    validation_metrics: Dict[str, Any]
    selection_metric: str
    selection_value: Optional[float]
    run_directory: Optional[Path]
    best_checkpoint: Optional[Path]
    error: Optional[str] = None


@dataclass(frozen=True)
class TrainingOutcome:
    """Durable outputs produced by one completed training experiment."""

    experiment_directory: Path
    best_checkpoint: Path
    last_checkpoint: Path
    selected_hyperparameters: Dict[str, Any]
    validation_metrics: Dict[str, Any]
    test_metrics: Dict[str, Any]
    selection_metric: str
    selected_epoch: int


# ======================================================================
# 4. LOGGER / ENVIRONMENT INITIALIZATION
# ======================================================================


def _import_ultralytics() -> Tuple[Any, str]:
    """Import Ultralytics lazily and return its YOLO class and version.

    Raises:
        ImportError: If Ultralytics is unavailable.
    """
    try:
        import ultralytics
        from ultralytics import YOLO
    except ImportError as error:
        raise ImportError(
            "Training requires Ultralytics. Install it with "
            "'pip install ultralytics'."
        ) from error
    return YOLO, str(ultralytics.__version__)


def validate_training_environment(output_directory: Path) -> Dict[str, Any]:
    """Validate runtime dependencies, Python, hardware, and free disk space.

    Args:
        output_directory: Intended experiment parent directory.

    Returns:
        Environment metadata for the training summary.

    Raises:
        RuntimeError: If Python is too old or disk space is insufficient.
        ImportError: If required model dependencies are missing.
    """
    if sys.version_info < (3, 10):
        raise RuntimeError(
            "EcoHazNet training requires Python 3.10 or newer."
        )

    _, ultralytics_version = _import_ultralytics()
    try:
        import torch
    except ImportError as error:
        raise ImportError(
            "Training requires PyTorch. Install the build appropriate for "
            "your hardware from https://pytorch.org/get-started/locally/."
        ) from error

    existing_parent = output_directory.expanduser().resolve()
    while not existing_parent.exists() and existing_parent.parent != existing_parent:
        existing_parent = existing_parent.parent
    free_disk_bytes = shutil.disk_usage(existing_parent).free
    free_disk_gb = free_disk_bytes / (1024 ** 3)
    if free_disk_gb < DEFAULT_MINIMUM_FREE_DISK_GB:
        raise RuntimeError(
            f"Only {free_disk_gb:.2f} GB is available near "
            f"'{output_directory}'. At least {DEFAULT_MINIMUM_FREE_DISK_GB:.1f} "
            "GB is required before training can start."
        )

    cuda_device_name: Optional[str] = None
    cuda_memory_gb: Optional[float] = None
    if torch.cuda.is_available():
        cuda_device_name = torch.cuda.get_device_name(0)
        cuda_memory_gb = torch.cuda.get_device_properties(0).total_memory / (
            1024 ** 3
        )

    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "ultralytics_version": ultralytics_version,
        "torch_version": str(torch.__version__),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_name": cuda_device_name,
        "cuda_total_memory_gb": cuda_memory_gb,
        "free_disk_gb_at_start": free_disk_gb,
    }


# ======================================================================
# 5. UTILITY FUNCTIONS
# ======================================================================


def _json_default(value: Any) -> Any:
    """Convert common training metadata objects to JSON-safe values."""
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (set, tuple)):
        return list(value)
    return str(value)


def write_json_file(payload: Dict[str, Any], output_path: Path) -> None:
    """Write structured metadata atomically enough for experiment records.

    Args:
        payload: JSON-serializable mapping.
        output_path: Destination file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as file_handle:
        json.dump(payload, file_handle, indent=2, default=_json_default)
    temporary_path.replace(output_path)


def get_git_commit(project_directory: Path) -> Optional[str]:
    """Return the current Git commit when the project is version-controlled."""
    try:
        completed_process = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_directory,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    return completed_process.stdout.strip() or None


def resolve_device(explicit_device: Optional[str]) -> str:
    """Resolve an explicit or automatically selected training device."""
    if explicit_device:
        return explicit_device
    return select_execution_device(SUPPORTED_DEVICE_PREFERENCE_ORDER)


def create_experiment_directory(output_directory: Path) -> Path:
    """Create a unique timestamped experiment directory.

    Args:
        output_directory: Parent folder for all medical-waste runs.

    Returns:
        Newly created experiment directory.
    """
    run_identifier = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )
    experiment_directory = output_directory.expanduser().resolve() / run_identifier
    experiment_directory.mkdir(parents=True, exist_ok=False)
    return experiment_directory


def extract_metrics(metrics_object: Any) -> Dict[str, Any]:
    """Normalize Ultralytics segmentation metrics to a stable dictionary.

    Args:
        metrics_object: Object returned by ``YOLO.val()`` or training.

    Returns:
        Framework metrics, canonical metric aliases, and speed statistics.
    """
    metrics: Dict[str, Any] = {}
    raw_results = getattr(metrics_object, "results_dict", None)
    if isinstance(raw_results, dict):
        for key, value in raw_results.items():
            try:
                metrics[str(key)] = float(value)
            except (TypeError, ValueError):
                metrics[str(key)] = value

    segmentation_metrics = getattr(metrics_object, "seg", None)
    box_metrics = getattr(metrics_object, "box", None)
    if segmentation_metrics is not None:
        for output_name, attribute_name in (
            ("seg_map50_95", "map"),
            ("seg_map50", "map50"),
            ("seg_precision", "mp"),
            ("seg_recall", "mr"),
        ):
            value = getattr(segmentation_metrics, attribute_name, None)
            if value is not None:
                metrics[output_name] = float(value)
        if "seg_precision" in metrics:
            metrics["precision"] = metrics["seg_precision"]
        if "seg_recall" in metrics:
            metrics["recall"] = metrics["seg_recall"]
    if box_metrics is not None:
        for output_name, attribute_name in (
            ("box_map50_95", "map"),
            ("box_map50", "map50"),
            ("box_precision", "mp"),
            ("box_recall", "mr"),
        ):
            value = getattr(box_metrics, attribute_name, None)
            if value is not None:
                metrics[output_name] = float(value)

    speed = getattr(metrics_object, "speed", None)
    if isinstance(speed, dict):
        metrics["speed_milliseconds_per_image"] = {
            str(key): float(value) for key, value in speed.items()
        }
    return metrics


def load_actual_training_configuration(run_directory: Path) -> Dict[str, Any]:
    """Load the exact Ultralytics arguments recorded for a final run.

    Args:
        run_directory: Final training output directory.

    Returns:
        Parsed ``args.yaml`` mapping, or an empty mapping when unavailable.
    """
    arguments_path = run_directory / "args.yaml"
    if not arguments_path.is_file():
        LOGGER.warning("Training arguments file not found at '%s'.", arguments_path)
        return {}
    try:
        with arguments_path.open("r", encoding="utf-8") as file_handle:
            loaded_arguments = yaml.safe_load(file_handle)
    except (OSError, yaml.YAMLError) as error:
        LOGGER.warning("Unable to read '%s': %s", arguments_path, error)
        return {}
    return loaded_arguments if isinstance(loaded_arguments, dict) else {}


def count_completed_epochs(run_directory: Path) -> int:
    """Count completed epoch rows in the final ``results.csv`` file.

    Args:
        run_directory: Final training output directory.

    Returns:
        Number of completed epoch rows.
    """
    results_path = run_directory / "results.csv"
    if not results_path.is_file():
        return 0
    with results_path.open("r", encoding="utf-8", newline="") as file_handle:
        return sum(1 for _ in csv.DictReader(file_handle))


def get_selection_value(
    metrics: Dict[str, Any], selection_metric: str
) -> float:
    """Extract one configured model-selection value.

    Args:
        metrics: Normalized or raw Ultralytics metric mapping.
        selection_metric: Canonical selection metric name.

    Returns:
        Finite floating-point metric value.

    Raises:
        KeyError: If no supported alias is present.
        ValueError: If the value is not finite.
    """
    canonical_candidates: Dict[str, Tuple[str, ...]] = {
        "seg_map50_95": ("seg_map50_95",),
        "seg_map50": ("seg_map50",),
        "box_map50_95": ("box_map50_95",),
        "box_map50": ("box_map50",),
        "precision": ("seg_precision", "box_precision"),
        "recall": ("seg_recall", "box_recall"),
    }
    candidate_keys = canonical_candidates[selection_metric] + METRIC_ALIASES[
        selection_metric
    ]
    for candidate_key in candidate_keys:
        if candidate_key in metrics:
            value = float(metrics[candidate_key])
            if not math.isfinite(value):
                raise ValueError(
                    f"Selection metric '{candidate_key}' is not finite: {value}."
                )
            return value
    raise KeyError(
        f"Selection metric '{selection_metric}' was not present in the "
        f"available metrics: {sorted(metrics)}. Confirm that '{selection_metric}' "
        "is supported by the installed Ultralytics segmentation version."
    )


def validate_model_is_segmentation(model: Any, model_source: str) -> None:
    """Reject an accidental non-segmentation architecture.

    Args:
        model: Loaded Ultralytics model.
        model_source: User-visible model identifier.

    Raises:
        ValueError: If the loaded task is known and is not segmentation.
    """
    model_task = getattr(model, "task", None)
    if model_task is not None and str(model_task) != "segment":
        raise ValueError(
            f"Model '{model_source}' declares task '{model_task}', but "
            "EcoHazNet Batch 1 requires a YOLO segmentation model."
        )


def validate_checkpoint_class_mapping(
    model: Any, expected_class_names: Dict[int, str], checkpoint_path: Path
) -> None:
    """Ensure a trained checkpoint preserves the project class mapping."""
    raw_names = getattr(model, "names", None)
    if not isinstance(raw_names, dict):
        raise ValueError(
            f"Checkpoint '{checkpoint_path}' does not expose a class mapping."
        )
    actual_names = {
        int(class_id): str(class_name)
        for class_id, class_name in raw_names.items()
    }
    if actual_names != expected_class_names:
        raise ValueError(
            f"Checkpoint '{checkpoint_path}' class mapping does not match "
            "EcoHazNet's authoritative dataset mapping. Deployment was "
            "stopped to prevent incorrect class interpretation."
        )


# ======================================================================
# 6. DATASET PROCESSING
# ======================================================================


def discover_and_validate_dataset(
    dataset_root: Path,
) -> Tuple[DatasetConfig, VerificationReport]:
    """Resolve a dataset from its root and fail before training if invalid."""
    dataset_config = DatasetConfig.from_root(dataset_root)
    verification_report = DatasetVerificationPipeline(
        dataset_config
    ).run()
    VerificationReportPrinter(use_rich=True).print_report(verification_report)
    verification_report.raise_for_errors()
    return dataset_config, verification_report


# ======================================================================
# 7. MODEL / HYPERPARAMETER CLASSES
# ======================================================================


class HyperparameterSampler:
    """Generate a small deterministic search over practical YOLO settings."""

    def __init__(self, config: TrainingConfig) -> None:
        """Initialize the sampler from the experiment seed and baseline."""
        self._config = config
        self._random = random.Random(config.seed)

    def sample(self, trial_index: int) -> Dict[str, Any]:
        """Sample one bounded hyperparameter configuration."""
        batch_candidates = sorted(
            {max(1, self._config.batch // 2), self._config.batch}
        )
        return {
            "lr0": self._log_uniform(1.0e-4, 1.0e-2),
            "optimizer": self._random.choice(("SGD", "AdamW")),
            "momentum": self._random.uniform(0.85, 0.97),
            "weight_decay": self._log_uniform(1.0e-5, 1.0e-3),
            "batch": self._random.choice(batch_candidates),
            "degrees": self._random.choice((0.0, 5.0, 10.0)),
            "mosaic": self._random.choice((0.5, 0.75, 1.0)),
            "mixup": self._random.choice((0.0, 0.05, 0.1)),
            "trial_seed": self._config.seed + trial_index,
        }

    def _log_uniform(self, lower_bound: float, upper_bound: float) -> float:
        """Sample uniformly in log space between positive bounds."""
        return math.exp(
            self._random.uniform(math.log(lower_bound), math.log(upper_bound))
        )


class CheckpointManager:
    """Resolve resume checkpoints and enforce metric-selected ``best.pt``."""

    @staticmethod
    def resolve_resume_checkpoint(
        resume_value: Optional[str], output_directory: Path
    ) -> Optional[Path]:
        """Resolve an explicit or automatically discovered ``last.pt``."""
        if resume_value is None:
            return None
        if resume_value != "auto":
            checkpoint_path = Path(resume_value).expanduser().resolve()
            if not checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"Resume checkpoint not found: '{checkpoint_path}'."
                )
            return checkpoint_path

        output_root = output_directory.expanduser().resolve()
        candidates = [
            checkpoint_path
            for checkpoint_path in output_root.rglob(
                LATEST_CHECKPOINT_FILENAME
            )
            if "tuning" not in checkpoint_path.relative_to(output_root).parts
        ]
        if not candidates:
            raise FileNotFoundError(
                f"No '{LATEST_CHECKPOINT_FILENAME}' was found under "
                f"'{output_root}' for automatic resume."
            )
        return max(candidates, key=lambda path: path.stat().st_mtime)

    @staticmethod
    def select_metric_checkpoint(
        run_directory: Path, selection_metric: str
    ) -> Tuple[Path, int, float]:
        """Replace framework ``best.pt`` with the metric-selected epoch.

        Ultralytics keeps ``epochN.pt`` when ``save_period=1``. Its CSV uses
        one-based epoch numbers while checkpoint filenames use zero-based
        indices. The original framework-fitness checkpoint is retained as
        ``framework_best.pt`` for traceability.
        """
        results_csv_path = run_directory / "results.csv"
        if not results_csv_path.is_file():
            raise FileNotFoundError(
                f"Training results CSV not found at '{results_csv_path}'."
            )

        with results_csv_path.open("r", encoding="utf-8", newline="") as file_handle:
            rows = [
                {key.strip(): value.strip() for key, value in row.items()}
                for row in csv.DictReader(file_handle)
            ]
        if not rows:
            raise ValueError(f"'{results_csv_path}' contains no epoch metrics.")

        metric_column = CheckpointManager._resolve_metric_column(
            rows[0], selection_metric
        )
        eligible_rows: List[Tuple[float, Dict[str, str]]] = []
        for row in rows:
            try:
                metric_value = float(row[metric_column])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(metric_value):
                eligible_rows.append((metric_value, row))
        if not eligible_rows:
            raise ValueError(
                f"No finite '{metric_column}' values were found in "
                f"'{results_csv_path}'."
            )

        selection_value, selected_row = max(eligible_rows, key=lambda item: item[0])
        selected_epoch = int(float(selected_row["epoch"]))
        epoch_checkpoint = (
            run_directory / "weights" / f"epoch{selected_epoch - 1}.pt"
        )
        if not epoch_checkpoint.is_file():
            raise FileNotFoundError(
                f"The best validation epoch is {selected_epoch}, but its "
                f"periodic checkpoint is missing at '{epoch_checkpoint}'. "
                "Training must use save_period=1 for metric-specific model "
                "selection."
            )

        deployable_best = (
            run_directory / "weights" / DEPLOYABLE_BEST_CHECKPOINT_FILENAME
        )
        framework_best = (
            run_directory / "weights" / FRAMEWORK_BEST_CHECKPOINT_FILENAME
        )
        if deployable_best.is_file() and not framework_best.exists():
            shutil.copy2(deployable_best, framework_best)
        shutil.copy2(epoch_checkpoint, deployable_best)
        LOGGER.info(
            "Selected epoch %d as deployable best.pt using %s=%.6f.",
            selected_epoch,
            selection_metric,
            selection_value,
        )
        return deployable_best, selected_epoch, selection_value

    @staticmethod
    def _resolve_metric_column(
        row: Dict[str, str], selection_metric: str
    ) -> str:
        """Resolve a CSV metric column across Ultralytics naming versions."""
        for alias in METRIC_ALIASES[selection_metric]:
            if alias in row:
                return alias
        raise KeyError(
            f"No CSV column for '{selection_metric}' was found. Available "
            f"columns: {sorted(row)}."
        )


# ======================================================================
# 8. TRAINING FUNCTIONS
# ======================================================================


class HyperparameterTuner:
    """Run sequential, validation-only Ultralytics tuning trials."""

    def __init__(
        self,
        config: TrainingConfig,
        dataset_yaml_path: Path,
        experiment_directory: Path,
        device: str,
    ) -> None:
        """Initialize the bounded tuner."""
        self._config = config
        self._dataset_yaml_path = dataset_yaml_path
        self._experiment_directory = experiment_directory
        self._device = device
        self._sampler = HyperparameterSampler(config)

    def run(self) -> Tuple[Dict[str, Any], List[TuningTrialResult]]:
        """Execute trials and return the best validation configuration."""
        yolo_class, _ = _import_ultralytics()
        trial_results: List[TuningTrialResult] = []

        for trial_index in tqdm(
            range(1, self._config.trials + 1),
            desc="Hyperparameter tuning trials",
        ):
            hyperparameters = self._sampler.sample(trial_index)
            trial_directory = (
                self._experiment_directory / "tuning" / f"trial_{trial_index:03d}"
            )
            try:
                model = yolo_class(self._config.model)
                validate_model_is_segmentation(model, self._config.model)
                trial_arguments = self._common_train_arguments(
                    hyperparameters, trial_index
                )
                model.train(**trial_arguments)
                best_checkpoint = trial_directory / "weights" / "best.pt"
                if not best_checkpoint.is_file():
                    raise FileNotFoundError(
                        f"Tuning trial did not produce '{best_checkpoint}'."
                    )
                validation_metrics = evaluate_checkpoint(
                    checkpoint_path=best_checkpoint,
                    dataset_yaml_path=self._dataset_yaml_path,
                    split="val",
                    image_size=self._config.image_size,
                    batch=int(hyperparameters["batch"]),
                    device=self._device,
                    output_directory=trial_directory / "validation",
                )
                selection_value = get_selection_value(
                    validation_metrics, self._config.selection_metric
                )
                trial_results.append(
                    TuningTrialResult(
                        trial_index=trial_index,
                        hyperparameters=hyperparameters,
                        validation_metrics=validation_metrics,
                        selection_metric=self._config.selection_metric,
                        selection_value=selection_value,
                        run_directory=trial_directory,
                        best_checkpoint=best_checkpoint,
                    )
                )
            except Exception as error:  # noqa: BLE001 - isolate failed trials
                LOGGER.error("Tuning trial %d failed: %s", trial_index, error)
                trial_results.append(
                    TuningTrialResult(
                        trial_index=trial_index,
                        hyperparameters=hyperparameters,
                        validation_metrics={},
                        selection_metric=self._config.selection_metric,
                        selection_value=None,
                        run_directory=trial_directory,
                        best_checkpoint=None,
                        error=str(error),
                    )
                )

            write_json_file(
                {
                    "status": "in_progress",
                    "selection_metric": self._config.selection_metric,
                    "completed_trials": len(trial_results),
                    "requested_trials": self._config.trials,
                    "trials": [asdict(result) for result in trial_results],
                },
                self._experiment_directory / TUNING_RESULTS_FILENAME,
            )

        successful_trials = [
            result for result in trial_results if result.selection_value is not None
        ]
        if not successful_trials:
            write_json_file(
                {
                    "status": "failed",
                    "selection_metric": self._config.selection_metric,
                    "completed_trials": len(trial_results),
                    "requested_trials": self._config.trials,
                    "trials": [asdict(result) for result in trial_results],
                },
                self._experiment_directory / TUNING_RESULTS_FILENAME,
            )
            raise RuntimeError(
                "Every hyperparameter tuning trial failed. Final training was "
                "not started; inspect tuning_results.json and trial logs."
            )
        best_trial = max(
            successful_trials,
            key=lambda result: float(result.selection_value),
        )
        LOGGER.info(
            "Best tuning trial: %d with %s=%.6f.",
            best_trial.trial_index,
            self._config.selection_metric,
            best_trial.selection_value,
        )
        return dict(best_trial.hyperparameters), trial_results

    def _common_train_arguments(
        self, hyperparameters: Dict[str, Any], trial_index: int
    ) -> Dict[str, Any]:
        """Build one trial's real Ultralytics training arguments."""
        return {
            "data": str(self._dataset_yaml_path),
            "epochs": self._config.tuning_epochs,
            "imgsz": self._config.image_size,
            "batch": int(hyperparameters["batch"]),
            "device": self._device,
            "workers": self._config.workers,
            "seed": int(hyperparameters["trial_seed"]),
            "deterministic": self._config.deterministic,
            "amp": self._config.amp,
            "optimizer": hyperparameters["optimizer"],
            "lr0": hyperparameters["lr0"],
            "momentum": hyperparameters["momentum"],
            "weight_decay": hyperparameters["weight_decay"],
            "degrees": hyperparameters["degrees"],
            "mosaic": hyperparameters["mosaic"],
            "mixup": hyperparameters["mixup"],
            "val": True,
            "save": True,
            "save_period": -1,
            "plots": False,
            "patience": max(3, min(self._config.patience, self._config.tuning_epochs)),
            "project": str(self._experiment_directory / "tuning"),
            "name": f"trial_{trial_index:03d}",
            "exist_ok": False,
        }


def evaluate_checkpoint(
    checkpoint_path: Path,
    dataset_yaml_path: Path,
    split: str,
    image_size: int,
    batch: int,
    device: str,
    output_directory: Path,
) -> Dict[str, Any]:
    """Evaluate one checkpoint on exactly one declared dataset split."""
    if split not in {"val", "test"}:
        raise ValueError("Evaluation split must be either 'val' or 'test'.")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Evaluation checkpoint not found: '{checkpoint_path}'."
        )

    yolo_class, _ = _import_ultralytics()
    model = yolo_class(str(checkpoint_path))
    validate_model_is_segmentation(model, str(checkpoint_path))
    metrics_object = model.val(
        data=str(dataset_yaml_path),
        split=split,
        imgsz=image_size,
        batch=batch,
        device=device,
        plots=True,
        project=str(output_directory.parent),
        name=output_directory.name,
        exist_ok=True,
    )
    return extract_metrics(metrics_object)


# ======================================================================
# 9. VALIDATION FUNCTIONS
# ======================================================================


def select_baseline_hyperparameters(config: TrainingConfig) -> Dict[str, Any]:
    """Return explicit defaults when tuning is not requested."""
    return {
        "optimizer": config.optimizer,
        "batch": config.batch,
        "lr0": 0.01,
        "momentum": 0.937,
        "weight_decay": 0.0005,
        "degrees": 0.0,
        "translate": 0.1,
        "scale": 0.5,
        "shear": 0.0,
        "perspective": 0.0,
        "fliplr": 0.5,
        "flipud": 0.0,
        "mosaic": 1.0,
        "mixup": 0.0,
    }


# ======================================================================
# 10. TESTING FUNCTIONS
# ======================================================================
# Held-out testing is invoked only after final checkpoint selection in the
# controller below. The test split is never referenced by the tuner.
# ======================================================================


# ======================================================================
# 11. INFERENCE FUNCTIONS
# ======================================================================
# Deployment inference remains owned by perception_engine.py.
# ======================================================================


# ======================================================================
# 12. VISUALIZATION FUNCTIONS
# ======================================================================
# Ultralytics produces results.png, curves, confusion matrices, and sample
# previews because final training and evaluation use plots=True.
# ======================================================================


# ======================================================================
# 13. CHECKPOINT FUNCTIONS
# ======================================================================
# CheckpointManager is defined beside the model-selection logic it owns.
# ======================================================================


# ======================================================================
# 14. PIPELINE CONTROLLER CLASS
# ======================================================================


class MedicalWasteTrainingEngine:
    """Orchestrate verification, tuning, training, selection, and testing."""

    def __init__(self, config: TrainingConfig) -> None:
        """Initialize a training controller without loading a model."""
        config.validate()
        self._config = config

    def run(self) -> TrainingOutcome:
        """Execute the complete Batch 1 training workflow.

        Returns:
            Paths and metrics for the deployable trained model.

        Raises:
            DatasetValidationError: If dataset verification fails.
            RuntimeError: If training, selection, or evaluation fails.
        """
        started_at = datetime.now(timezone.utc)
        started_timer = time.perf_counter()
        environment = validate_training_environment(
            self._config.output_directory
        )
        device = resolve_device(self._config.device)
        set_random_seed(self._config.seed)
        LOGGER.info("Selected training device: %s", device)

        dataset_config, verification_report = discover_and_validate_dataset(
            self._config.dataset_root
        )
        LOGGER.info(
            "Dataset validation succeeded: train=%d, valid=%d, test=%d.",
            verification_report.split_results["train"].total_images,
            verification_report.split_results["valid"].total_images,
            verification_report.split_results["test"].total_images,
        )

        resume_checkpoint = CheckpointManager.resolve_resume_checkpoint(
            self._config.resume, self._config.output_directory
        )
        if resume_checkpoint is None:
            experiment_directory = create_experiment_directory(
                self._config.output_directory
            )
        else:
            experiment_directory = resume_checkpoint.parent.parent
            LOGGER.info("Resuming experiment at '%s'.", experiment_directory)

        dataset_yaml_path = experiment_directory / RUNTIME_DATA_YAML_FILENAME
        if not dataset_yaml_path.is_file():
            dataset_config.write_yolo_data_yaml(dataset_yaml_path)

        tuning_results: List[TuningTrialResult] = []
        if self._config.tune:
            tuned_hyperparameters, tuning_results = HyperparameterTuner(
                config=self._config,
                dataset_yaml_path=dataset_yaml_path,
                experiment_directory=experiment_directory,
                device=device,
            ).run()
            tuned_hyperparameters.pop("trial_seed", None)
            selected_hyperparameters = select_baseline_hyperparameters(
                self._config
            )
            selected_hyperparameters.update(tuned_hyperparameters)
            write_json_file(
                {
                    "status": "completed",
                    "selection_metric": self._config.selection_metric,
                    "best_hyperparameters": selected_hyperparameters,
                    "trials": [asdict(result) for result in tuning_results],
                },
                experiment_directory / TUNING_RESULTS_FILENAME,
            )
        else:
            selected_hyperparameters = select_baseline_hyperparameters(
                self._config
            )

        run_directory = self._train_final_model(
            dataset_yaml_path,
            experiment_directory,
            selected_hyperparameters,
            device,
            resume_checkpoint,
        )
        best_checkpoint, selected_epoch, selection_value = (
            CheckpointManager.select_metric_checkpoint(
                run_directory, self._config.selection_metric
            )
        )
        last_checkpoint = run_directory / "weights" / LATEST_CHECKPOINT_FILENAME
        if not last_checkpoint.is_file():
            raise FileNotFoundError(
                f"Final training did not produce '{last_checkpoint}'."
            )

        yolo_class, _ = _import_ultralytics()
        trained_model = yolo_class(str(best_checkpoint))
        validate_model_is_segmentation(trained_model, str(best_checkpoint))
        validate_checkpoint_class_mapping(
            trained_model, dataset_config.class_names, best_checkpoint
        )

        validation_metrics = evaluate_checkpoint(
            checkpoint_path=best_checkpoint,
            dataset_yaml_path=dataset_yaml_path,
            split="val",
            image_size=self._config.image_size,
            batch=int(selected_hyperparameters["batch"]),
            device=device,
            output_directory=run_directory / "final_validation",
        )
        validation_metrics["selection_metric"] = self._config.selection_metric
        validation_metrics["selection_value_from_training"] = selection_value
        validation_metrics["selected_epoch"] = selected_epoch
        write_json_file(
            validation_metrics,
            run_directory / VALIDATION_METRICS_FILENAME,
        )

        LOGGER.info(
            "Final model selection is complete. Starting one held-out TEST "
            "evaluation; these results will not influence tuning or selection."
        )
        test_metrics = evaluate_checkpoint(
            checkpoint_path=best_checkpoint,
            dataset_yaml_path=dataset_yaml_path,
            split="test",
            image_size=self._config.image_size,
            batch=int(selected_hyperparameters["batch"]),
            device=device,
            output_directory=run_directory / "final_test",
        )
        test_metrics["split"] = "test"
        test_metrics["test_image_count"] = verification_report.split_results[
            "test"
        ].total_images
        write_json_file(test_metrics, run_directory / TEST_METRICS_FILENAME)

        completed_at = datetime.now(timezone.utc)
        summary = {
            "status": "completed",
            "started_at_utc": started_at.isoformat(),
            "completed_at_utc": completed_at.isoformat(),
            "duration_seconds": time.perf_counter() - started_timer,
            "experiment_directory": run_directory,
            "dataset_root": dataset_config.dataset_root,
            "class_mapping_source": dataset_config.yaml_path,
            "dataset_statistics": verification_report.split_statistics(),
            "class_names": dataset_config.class_names,
            "model_architecture": self._config.model,
            "selected_hyperparameters": selected_hyperparameters,
            "requested_training_epochs": self._config.epochs,
            "completed_training_epochs": count_completed_epochs(run_directory),
            "actual_training_configuration": load_actual_training_configuration(
                run_directory
            ),
            "tuning_enabled": self._config.tune,
            "tuning_trials": self._config.trials if self._config.tune else 0,
            "tuning_epochs_per_trial": (
                self._config.tuning_epochs if self._config.tune else 0
            ),
            "selection_metric": self._config.selection_metric,
            "selected_epoch": selected_epoch,
            "validation_metrics": validation_metrics,
            "test_metrics": test_metrics,
            "best_checkpoint": best_checkpoint,
            "last_checkpoint": last_checkpoint,
            "runtime_dataset_yaml": dataset_yaml_path,
            "device": device,
            "seed": self._config.seed,
            "deterministic": self._config.deterministic,
            "environment": environment,
            "git_commit": get_git_commit(Path(__file__).resolve().parent.parent),
        }
        write_json_file(summary, run_directory / TRAINING_SUMMARY_FILENAME)
        LOGGER.info("Deployable best checkpoint: '%s'.", best_checkpoint)

        return TrainingOutcome(
            experiment_directory=run_directory,
            best_checkpoint=best_checkpoint,
            last_checkpoint=last_checkpoint,
            selected_hyperparameters=selected_hyperparameters,
            validation_metrics=validation_metrics,
            test_metrics=test_metrics,
            selection_metric=self._config.selection_metric,
            selected_epoch=selected_epoch,
        )

    def _train_final_model(
        self,
        dataset_yaml_path: Path,
        experiment_directory: Path,
        hyperparameters: Dict[str, Any],
        device: str,
        resume_checkpoint: Optional[Path],
    ) -> Path:
        """Train or resume the final segmentation model."""
        yolo_class, _ = _import_ultralytics()
        if resume_checkpoint is not None:
            model = yolo_class(str(resume_checkpoint))
            validate_model_is_segmentation(model, str(resume_checkpoint))
            model.train(
                resume=str(resume_checkpoint),
                device=device,
                workers=self._config.workers,
                save_period=1,
                val=True,
                plots=True,
            )
            trainer_directory = getattr(
                getattr(model, "trainer", None), "save_dir", experiment_directory
            )
            return Path(trainer_directory).resolve()

        model = yolo_class(self._config.model)
        validate_model_is_segmentation(model, self._config.model)
        training_arguments = {
            "data": str(dataset_yaml_path),
            "epochs": self._config.epochs,
            "imgsz": self._config.image_size,
            "batch": int(hyperparameters["batch"]),
            "device": device,
            "workers": self._config.workers,
            "seed": self._config.seed,
            "deterministic": self._config.deterministic,
            "amp": self._config.amp,
            "optimizer": hyperparameters["optimizer"],
            "lr0": hyperparameters["lr0"],
            "momentum": hyperparameters["momentum"],
            "weight_decay": hyperparameters["weight_decay"],
            "degrees": hyperparameters["degrees"],
            "mosaic": hyperparameters["mosaic"],
            "mixup": hyperparameters["mixup"],
            "val": True,
            "save": True,
            "save_period": 1,
            "plots": True,
            "patience": self._config.patience,
            "project": str(experiment_directory.parent),
            "name": experiment_directory.name,
            "exist_ok": True,
        }
        for optional_augmentation in (
            "translate",
            "scale",
            "shear",
            "perspective",
            "fliplr",
            "flipud",
        ):
            if optional_augmentation in hyperparameters:
                training_arguments[optional_augmentation] = hyperparameters[
                    optional_augmentation
                ]

        model.train(**training_arguments)
        trainer_directory = getattr(
            getattr(model, "trainer", None), "save_dir", experiment_directory
        )
        resolved_run_directory = Path(trainer_directory).resolve()
        if resolved_run_directory != experiment_directory.resolve():
            raise RuntimeError(
                "Ultralytics wrote the final run to an unexpected directory: "
                f"'{resolved_run_directory}', expected "
                f"'{experiment_directory.resolve()}'."
            )
        return resolved_run_directory


# ======================================================================
# 15. MAIN FUNCTION
# ======================================================================


def parse_command_line_arguments() -> argparse.Namespace:
    """Parse the dataset-root-first Batch 1 training CLI."""
    parser = argparse.ArgumentParser(
        description=(
            "Train EcoHazNet's YOLO segmentation model from only a dataset "
            "root containing train/valid/test."
        )
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Dataset root containing train/valid/test directories.",
    )
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_VARIANT)
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIRECTORY
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_TRAINING_EPOCHS)
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--optimizer", type=str, default="AdamW")
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--trials", type=int, default=DEFAULT_TUNING_TRIALS)
    parser.add_argument(
        "--tune-epochs", type=int, default=DEFAULT_TUNING_EPOCHS
    )
    parser.add_argument(
        "--selection-metric",
        type=str,
        choices=SUPPORTED_SELECTION_METRICS,
        default=DEFAULT_SELECTION_METRIC,
    )
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--non-deterministic", action="store_true")
    parser.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        default=None,
        help="Resume from an explicit last.pt path, or newest last.pt if omitted.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
    )
    return parser.parse_args()


def main() -> None:
    """Run Batch 1 training without fabricating or simulating results."""
    arguments = parse_command_line_arguments()
    configure_logging(arguments.log_level)
    config = TrainingConfig(
        dataset_root=arguments.dataset,
        model=arguments.model,
        output_directory=arguments.output_dir,
        epochs=arguments.epochs,
        batch=arguments.batch,
        image_size=arguments.imgsz,
        device=arguments.device,
        seed=arguments.seed,
        workers=arguments.workers,
        optimizer=arguments.optimizer,
        tune=arguments.tune,
        trials=arguments.trials,
        tuning_epochs=arguments.tune_epochs,
        selection_metric=arguments.selection_metric,
        deterministic=not arguments.non_deterministic,
        amp=not arguments.no_amp,
        patience=arguments.patience,
        resume=arguments.resume,
    )

    try:
        outcome = MedicalWasteTrainingEngine(config).run()
        LOGGER.info(
            "Batch 1 completed. best.pt='%s', test metrics='%s'.",
            outcome.best_checkpoint,
            outcome.experiment_directory / TEST_METRICS_FILENAME,
        )
    except (DatasetValidationError, FileNotFoundError, ImportError, ValueError) as error:
        LOGGER.error("Training was NOT completed: %s", error)
        sys.exit(1)
    except RuntimeError as error:
        LOGGER.error("Training failed: %s", error)
        sys.exit(1)
    except Exception as error:  # noqa: BLE001 - CLI safety boundary
        LOGGER.exception("Unexpected Batch 1 training failure: %s", error)
        sys.exit(1)


if __name__ == "__main__":
    main()
