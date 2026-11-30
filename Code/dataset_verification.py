"""Phase 1 dataset discovery and read-only verification for EcoHazNet.

A dataset can be resolved from an existing ``master_data.yaml`` or directly
from its root directory. Root-based resolution requires no individual split
paths and never modifies the physical dataset.

Expected physical layout::

    <dataset_root>/
        train/images/  train/labels/
        valid/images/  valid/labels/
        test/images/   test/labels/

``valid`` remains the physical name. Generated YOLO data configuration maps
that path to the framework's required ``val`` key internally.
"""

from __future__ import annotations

# ======================================================================
# 1. IMPORTS
# ======================================================================

import argparse
import hashlib
import logging
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml
from tqdm import tqdm

try:
    from rich.console import Console
    from rich.table import Table

    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False


# ======================================================================
# 2. GLOBAL CONSTANTS
# ======================================================================

SUPPORTED_IMAGE_EXTENSIONS: Tuple[str, ...] = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
)
LABEL_FILE_EXTENSION: str = ".txt"
MASTER_YAML_FILENAME: str = "master_data.yaml"
DATASET_SPLITS: Tuple[str, ...] = ("train", "valid", "test")
IMAGES_SUBFOLDER: str = "images"
LABELS_SUBFOLDER: str = "labels"
MAX_UPWARD_SEARCH_DEPTH: int = 6
MINIMUM_SEGMENTATION_VERTICES: int = 3
MAX_REPORTED_ISSUES: int = 25
LOGGER: logging.Logger = logging.getLogger("dataset_verification")


# ======================================================================
# 3. CONFIGURATION
# ======================================================================


class DatasetValidationError(ValueError):
    """Raised when a dataset is unsafe to use for training."""


def _load_class_metadata(yaml_path: Path) -> Tuple[int, Dict[int, str]]:
    """Load and validate the authoritative class mapping from YAML.

    Args:
        yaml_path: YAML file containing ``nc`` and ``names``.

    Returns:
        The class count and exact class-ID mapping.

    Raises:
        FileNotFoundError: If the YAML file does not exist.
        ValueError: If the mapping is absent, malformed, or non-contiguous.
    """
    resolved_yaml_path = yaml_path.expanduser().resolve()
    if not resolved_yaml_path.is_file():
        raise FileNotFoundError(
            f"Class mapping YAML not found at '{resolved_yaml_path}'. "
            "Provide a valid master_data.yaml or keep the project's "
            "authoritative master_data.yaml available."
        )

    try:
        with resolved_yaml_path.open("r", encoding="utf-8") as file_handle:
            raw_config = yaml.safe_load(file_handle)
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(
            f"Unable to read class mapping from '{resolved_yaml_path}': {error}"
        ) from error

    if not isinstance(raw_config, dict):
        raise ValueError(f"'{resolved_yaml_path}' must contain a YAML mapping.")
    missing_keys = [key for key in ("nc", "names") if key not in raw_config]
    if missing_keys:
        raise ValueError(
            f"'{resolved_yaml_path}' is missing required class metadata "
            f"key(s): {missing_keys}."
        )

    class_names_raw = raw_config["names"]
    if isinstance(class_names_raw, dict):
        try:
            class_names = {
                int(class_id): str(class_name).strip()
                for class_id, class_name in class_names_raw.items()
            }
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Class IDs in '{resolved_yaml_path}' must be integers."
            ) from error
    elif isinstance(class_names_raw, list):
        class_names = {
            class_id: str(class_name).strip()
            for class_id, class_name in enumerate(class_names_raw)
        }
    else:
        raise ValueError(
            f"The 'names' field in '{resolved_yaml_path}' must be a mapping "
            "or list."
        )

    try:
        num_classes = int(raw_config["nc"])
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"The 'nc' field in '{resolved_yaml_path}' must be an integer."
        ) from error

    expected_class_ids = list(range(num_classes))
    actual_class_ids = sorted(class_names)
    if num_classes <= 0:
        raise ValueError("The dataset must declare at least one class.")
    if actual_class_ids != expected_class_ids:
        raise ValueError(
            f"Class IDs in '{resolved_yaml_path}' must be contiguous from 0 "
            f"to {num_classes - 1}; found {actual_class_ids}."
        )
    if any(not class_name for class_name in class_names.values()):
        raise ValueError(
            f"'{resolved_yaml_path}' contains one or more empty class names."
        )
    normalized_names = [name.casefold() for name in class_names.values()]
    if len(set(normalized_names)) != len(normalized_names):
        raise ValueError(
            f"'{resolved_yaml_path}' contains duplicate class names."
        )

    return num_classes, class_names


@dataclass(frozen=True)
class DatasetConfig:
    """Resolved dataset paths and authoritative class metadata.

    Attributes:
        dataset_root: Root containing the three physical dataset splits.
        yaml_path: YAML used as the authoritative class-mapping source.
        num_classes: Number of medical-waste classes.
        class_names: Exact class-ID-to-name mapping used by all phases.
        split_relative_paths: Image paths keyed by ``train``, ``valid``,
            and ``test``.
    """

    dataset_root: Path
    yaml_path: Path
    num_classes: int
    class_names: Dict[int, str]
    split_relative_paths: Dict[str, str]

    @staticmethod
    def from_yaml(yaml_path: Path) -> "DatasetConfig":
        """Build a configuration from an existing master data YAML.

        Args:
            yaml_path: Path to ``master_data.yaml``.

        Returns:
            A validated dataset configuration.

        Raises:
            FileNotFoundError: If the YAML does not exist.
            ValueError: If required data-path or class fields are invalid.
        """
        resolved_yaml_path = yaml_path.expanduser().resolve()
        num_classes, class_names = _load_class_metadata(resolved_yaml_path)
        try:
            with resolved_yaml_path.open("r", encoding="utf-8") as file_handle:
                raw_config = yaml.safe_load(file_handle)
        except (OSError, yaml.YAMLError) as error:
            raise ValueError(
                f"Unable to read dataset paths from '{resolved_yaml_path}': "
                f"{error}"
            ) from error

        missing_keys = [
            key for key in ("train", "val", "test") if key not in raw_config
        ]
        if missing_keys:
            raise ValueError(
                f"'{resolved_yaml_path}' is missing required path key(s): "
                f"{missing_keys}."
            )

        return DatasetConfig(
            dataset_root=resolved_yaml_path.parent,
            yaml_path=resolved_yaml_path,
            num_classes=num_classes,
            class_names=class_names,
            split_relative_paths={
                "train": str(raw_config["train"]),
                "valid": str(raw_config["val"]),
                "test": str(raw_config["test"]),
            },
        )

    @staticmethod
    def from_root(
        dataset_root: Path,
        class_mapping_yaml_path: Optional[Path] = None,
    ) -> "DatasetConfig":
        """Discover the fixed dataset layout from only its root path.

        Class names come from an explicit mapping when supplied, otherwise
        from the existing project-level master YAML, and finally from a
        root-local ``master_data.yaml`` as a fallback. When both project and
        root mappings exist, they must match exactly. A mapping is never
        inferred from filenames or traversal order.

        Args:
            dataset_root: Root containing ``train``, ``valid``, and ``test``.
            class_mapping_yaml_path: Optional explicit authoritative mapping.

        Returns:
            A root-derived configuration with fixed split paths.

        Raises:
            FileNotFoundError: If the root or class mapping cannot be found.
            ValueError: If class metadata is invalid.
        """
        resolved_root = dataset_root.expanduser().resolve()
        if not resolved_root.exists():
            raise FileNotFoundError(
                f"Dataset root does not exist: '{resolved_root}'. Training "
                "was NOT started."
            )
        if not resolved_root.is_dir():
            raise FileNotFoundError(
                f"Dataset root is not a directory: '{resolved_root}'. "
                "Training was NOT started."
            )

        root_yaml = resolved_root / MASTER_YAML_FILENAME
        project_yaml: Optional[Path]
        try:
            project_yaml = DatasetLocator.locate(
                start_path=Path(__file__).resolve().parent
            )
        except FileNotFoundError:
            project_yaml = None

        if class_mapping_yaml_path is not None:
            mapping_yaml = class_mapping_yaml_path.expanduser().resolve()
        elif project_yaml is not None:
            mapping_yaml = project_yaml
        elif root_yaml.is_file():
            mapping_yaml = root_yaml
        else:
            raise FileNotFoundError(
                "The dataset root was found, but no authoritative class "
                "mapping was available. Add master_data.yaml to the "
                "dataset root or keep the project's existing "
                "master_data.yaml available. Class IDs will not be "
                "invented or reordered."
            )

        num_classes, class_names = _load_class_metadata(mapping_yaml)
        if root_yaml.is_file() and root_yaml.resolve() != mapping_yaml.resolve():
            root_num_classes, root_class_names = _load_class_metadata(root_yaml)
            if (
                root_num_classes != num_classes
                or root_class_names != class_names
            ):
                raise ValueError(
                    f"Dataset-local class mapping '{root_yaml}' conflicts "
                    f"with EcoHazNet's authoritative mapping '{mapping_yaml}'. "
                    "Resolve the mapping conflict before training; class IDs "
                    "will not be silently renumbered."
                )
        return DatasetConfig(
            dataset_root=resolved_root,
            yaml_path=mapping_yaml.resolve(),
            num_classes=num_classes,
            class_names=class_names,
            split_relative_paths={
                "train": "train/images",
                "valid": "valid/images",
                "test": "test/images",
            },
        )

    def images_folder(self, split: str) -> Path:
        """Return the resolved images directory for a split.

        Args:
            split: One of ``train``, ``valid``, or ``test``.

        Returns:
            Absolute images-directory path.

        Raises:
            ValueError: If the split name is unknown.
        """
        self._validate_split_name(split)
        return (self.dataset_root / self.split_relative_paths[split]).resolve()

    def labels_folder(self, split: str) -> Path:
        """Return the labels directory corresponding to a split.

        Args:
            split: One of ``train``, ``valid``, or ``test``.

        Returns:
            Absolute labels-directory path.

        Raises:
            ValueError: If the configured image path does not end in
                ``images``.
        """
        images_path = self.images_folder(split)
        if images_path.name != IMAGES_SUBFOLDER:
            raise ValueError(
                f"Expected the '{split}' image path to end in "
                f"'{IMAGES_SUBFOLDER}', got '{images_path}'."
            )
        return images_path.parent / LABELS_SUBFOLDER

    def to_yolo_data_dict(self) -> Dict[str, Any]:
        """Return a YOLO-compatible runtime dataset mapping.

        Returns:
            Mapping using ``val`` for the physical ``valid/images`` folder.
        """
        return {
            "path": str(self.dataset_root),
            "train": self.split_relative_paths["train"],
            "val": self.split_relative_paths["valid"],
            "test": self.split_relative_paths["test"],
            "nc": self.num_classes,
            "names": dict(sorted(self.class_names.items())),
        }

    def write_yolo_data_yaml(self, output_path: Path) -> Path:
        """Write a run-local YOLO data file without modifying the dataset.

        Args:
            output_path: Destination within an experiment output directory.

        Returns:
            Resolved path to the generated YAML.

        Raises:
            OSError: If the destination cannot be written.
        """
        resolved_output = output_path.expanduser().resolve()
        resolved_output.parent.mkdir(parents=True, exist_ok=True)
        with resolved_output.open("w", encoding="utf-8") as file_handle:
            yaml.safe_dump(
                self.to_yolo_data_dict(),
                file_handle,
                sort_keys=False,
                allow_unicode=True,
            )
        LOGGER.info("Generated run-local YOLO data YAML at '%s'.", resolved_output)
        return resolved_output

    @staticmethod
    def _validate_split_name(split: str) -> None:
        """Validate a canonical split name.

        Args:
            split: Candidate split name.

        Raises:
            ValueError: If the split is unsupported.
        """
        if split not in DATASET_SPLITS:
            raise ValueError(
                f"Unknown split '{split}'. Expected one of {DATASET_SPLITS}."
            )


# ======================================================================
# 4. LOGGER INITIALIZATION AND UTILITIES
# ======================================================================


class DatasetLocator:
    """Locate the existing project or dataset master YAML portably."""

    @staticmethod
    def locate(start_path: Optional[Path] = None) -> Path:
        """Search upward for ``master_data.yaml``.

        Args:
            start_path: Search origin. Defaults to this source directory.

        Returns:
            Located YAML path.

        Raises:
            FileNotFoundError: If no YAML is found within the search depth.
        """
        current_directory = (
            start_path or Path(__file__).resolve().parent
        ).expanduser().resolve()
        if current_directory.is_file():
            current_directory = current_directory.parent

        for _ in range(MAX_UPWARD_SEARCH_DEPTH + 1):
            candidates = (
                current_directory / MASTER_YAML_FILENAME,
                current_directory / "dataset" / MASTER_YAML_FILENAME,
            )
            for candidate in candidates:
                if candidate.is_file():
                    LOGGER.info(
                        "Located dataset configuration at '%s'.", candidate
                    )
                    return candidate.resolve()
            if current_directory.parent == current_directory:
                break
            current_directory = current_directory.parent

        raise FileNotFoundError(
            f"Could not locate '{MASTER_YAML_FILENAME}' by searching from "
            f"'{start_path or Path(__file__).resolve().parent}'."
        )


def configure_logging(log_level: str = "INFO") -> None:
    """Configure consistent structured console logging.

    Args:
        log_level: Standard logging-level name.
    """
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def compute_md5_hash(file_path: Path) -> str:
    """Compute a file's MD5 digest for duplicate detection.

    Args:
        file_path: File to hash.

    Returns:
        Hexadecimal MD5 digest.

    Raises:
        OSError: If the file cannot be read.
    """
    hash_engine = hashlib.md5()
    with file_path.open("rb") as file_handle:
        for block in iter(lambda: file_handle.read(1024 * 1024), b""):
            hash_engine.update(block)
    return hash_engine.hexdigest()


# ======================================================================
# 5. DATA PROCESSING AND RESULT CONTRACTS
# ======================================================================


@dataclass(frozen=True)
class AnnotationValidationIssue:
    """One malformed or incompatible YOLO-seg annotation line."""

    label_path: Path
    line_number: int
    message: str
    line_content: str

    def format_message(self) -> str:
        """Return a concise diagnostic string for console or metadata use."""
        return (
            f"{self.label_path}:{self.line_number}: {self.message} "
            f"[content='{self.line_content}']"
        )


@dataclass
class SplitVerificationResult:
    """Verification findings for one train, valid, or test split."""

    split_name: str
    total_images: int = 0
    total_labels: int = 0
    resolution_distribution: Counter = field(default_factory=Counter)
    corrupted_images: List[Path] = field(default_factory=list)
    images_missing_labels: List[Path] = field(default_factory=list)
    labels_missing_images: List[Path] = field(default_factory=list)
    empty_label_files: List[Path] = field(default_factory=list)
    unreadable_label_files: List[Path] = field(default_factory=list)
    invalid_annotations: List[AnnotationValidationIssue] = field(
        default_factory=list
    )
    duplicate_image_groups: List[List[Path]] = field(default_factory=list)
    duplicate_image_identifiers: Dict[str, List[Path]] = field(
        default_factory=dict
    )
    class_instance_counts: Counter = field(default_factory=Counter)
    polygon_point_counts: List[int] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        """Whether all training-blocking checks passed.

        Empty labels and exact duplicate content remain visible warnings
        because background-only images can be valid and Phase 1 is read-only.
        Ambiguous duplicate identifiers are blocking errors.
        """
        return (
            self.total_images > 0
            and not self.corrupted_images
            and not self.images_missing_labels
            and not self.labels_missing_images
            and not self.unreadable_label_files
            and not self.invalid_annotations
            and not self.duplicate_image_identifiers
        )

    def blocking_issue_messages(self) -> List[str]:
        """Return human-readable reasons this split cannot be trained."""
        issues: List[str] = []
        if self.total_images == 0:
            issues.append(f"Split '{self.split_name}' contains no images.")
        issues.extend(
            f"Unreadable image: {path}" for path in self.corrupted_images
        )
        issues.extend(
            f"Missing label for image: {path}"
            for path in self.images_missing_labels
        )
        issues.extend(
            f"Orphan label without image: {path}"
            for path in self.labels_missing_images
        )
        issues.extend(
            f"Unreadable label file: {path}"
            for path in self.unreadable_label_files
        )
        issues.extend(
            issue.format_message() for issue in self.invalid_annotations
        )
        for identifier, paths in self.duplicate_image_identifiers.items():
            issues.append(
                f"Ambiguous duplicate image identifier '{identifier}': "
                + ", ".join(str(path) for path in paths)
            )
        return issues


@dataclass
class VerificationReport:
    """Aggregated read-only verification report for all dataset splits."""

    config: DatasetConfig
    split_results: Dict[str, SplitVerificationResult] = field(
        default_factory=dict
    )
    cross_split_duplicate_groups: List[List[Path]] = field(
        default_factory=list
    )

    @property
    def is_dataset_healthy(self) -> bool:
        """Whether all required splits exist and pass blocking checks."""
        return (
            set(self.split_results) == set(DATASET_SPLITS)
            and all(result.is_clean for result in self.split_results.values())
            and not self.cross_split_duplicate_groups
        )

    def combined_class_instance_counts(self) -> Counter:
        """Return class instance counts summed across all splits."""
        combined: Counter = Counter()
        for result in self.split_results.values():
            combined.update(result.class_instance_counts)
        return combined

    def split_statistics(self) -> Dict[str, Dict[str, int]]:
        """Return JSON-friendly image and label counts per split."""
        return {
            split_name: {
                "image_count": result.total_images,
                "label_count": result.total_labels,
            }
            for split_name, result in self.split_results.items()
        }

    def raise_for_errors(self) -> None:
        """Fail fast when any training-blocking validation issue exists.

        Raises:
            DatasetValidationError: If the report is unhealthy.
        """
        if self.is_dataset_healthy:
            return

        issue_messages: List[str] = []
        for split_name in DATASET_SPLITS:
            split_result = self.split_results.get(split_name)
            if split_result is None:
                issue_messages.append(f"Split '{split_name}' was not verified.")
            else:
                issue_messages.extend(split_result.blocking_issue_messages())
        for duplicate_group in self.cross_split_duplicate_groups:
            issue_messages.append(
                "Exact duplicate image content spans dataset splits: "
                + ", ".join(str(path) for path in duplicate_group)
            )

        displayed_issues = issue_messages[:MAX_REPORTED_ISSUES]
        omitted_count = max(0, len(issue_messages) - len(displayed_issues))
        message_lines = [
            "Dataset validation failed. Training was NOT started.",
            *[f"- {message}" for message in displayed_issues],
        ]
        if omitted_count:
            message_lines.append(
                f"- ... {omitted_count} additional issue(s) omitted."
            )
        raise DatasetValidationError("\n".join(message_lines))


# ======================================================================
# 11. VISUALIZATION / CONSOLE REPORTING
# ======================================================================


class VerificationReportPrinter:
    """Render a verification report using Rich or structured logging."""

    def __init__(self, use_rich: bool = True) -> None:
        """Initialize the reporter.

        Args:
            use_rich: Use Rich tables when the optional dependency exists.
        """
        self._use_rich = use_rich and RICH_AVAILABLE
        self._console = Console() if self._use_rich else None

    def print_report(self, report: VerificationReport) -> None:
        """Display split statistics and validation status."""
        if self._use_rich:
            self._print_with_rich(report)
        else:
            self._print_with_logging(report)

    def _print_with_rich(self, report: VerificationReport) -> None:
        """Render the report with Rich tables."""
        summary_table = Table(title="Dataset Verification Summary")
        for column_name in (
            "Split",
            "Images",
            "Labels",
            "Unreadable",
            "Missing Labels",
            "Orphan Labels",
            "Invalid Rows",
            "Empty Labels",
        ):
            summary_table.add_column(
                column_name,
                justify="left" if column_name == "Split" else "right",
            )

        for split_name in DATASET_SPLITS:
            result = report.split_results[split_name]
            summary_table.add_row(
                split_name,
                str(result.total_images),
                str(result.total_labels),
                str(len(result.corrupted_images)),
                str(len(result.images_missing_labels)),
                str(len(result.labels_missing_images)),
                str(len(result.invalid_annotations)),
                str(len(result.empty_label_files)),
            )
        self._console.print(summary_table)

        class_table = Table(title="Combined Class Instance Distribution")
        class_table.add_column("Class ID", justify="right")
        class_table.add_column("Class Name")
        class_table.add_column("Instances", justify="right")
        combined_counts = report.combined_class_instance_counts()
        for class_id, class_name in sorted(report.config.class_names.items()):
            class_table.add_row(
                str(class_id), class_name, str(combined_counts.get(class_id, 0))
            )
        self._console.print(class_table)
        status = "HEALTHY" if report.is_dataset_healthy else "ISSUES FOUND"
        self._console.print(f"[bold]Overall dataset status:[/bold] {status}")

    @staticmethod
    def _print_with_logging(report: VerificationReport) -> None:
        """Render the report through the logging framework."""
        for split_name in DATASET_SPLITS:
            result = report.split_results[split_name]
            LOGGER.info(
                "Split '%s': images=%d labels=%d unreadable_images=%d "
                "missing_labels=%d orphan_labels=%d invalid_rows=%d "
                "empty_labels=%d duplicate_content_groups=%d",
                split_name,
                result.total_images,
                result.total_labels,
                len(result.corrupted_images),
                len(result.images_missing_labels),
                len(result.labels_missing_images),
                len(result.invalid_annotations),
                len(result.empty_label_files),
                len(result.duplicate_image_groups),
            )
        LOGGER.info(
            "Overall dataset status: %s",
            "HEALTHY" if report.is_dataset_healthy else "ISSUES FOUND",
        )


# ======================================================================
# 12. HELPER FUNCTIONS
# ======================================================================


def _parse_polygon_point_count(label_line: str) -> Optional[int]:
    """Return polygon vertex count when the token count is valid."""
    values = label_line.strip().split()
    coordinate_count = len(values) - 1
    if coordinate_count < MINIMUM_SEGMENTATION_VERTICES * 2:
        return None
    if coordinate_count % 2 != 0:
        return None
    return coordinate_count // 2


def _polygon_area(coordinates: List[float]) -> float:
    """Compute normalized polygon area with the shoelace formula."""
    points = list(zip(coordinates[0::2], coordinates[1::2]))
    doubled_area = 0.0
    for index, (x_coordinate, y_coordinate) in enumerate(points):
        next_x, next_y = points[(index + 1) % len(points)]
        doubled_area += x_coordinate * next_y - next_x * y_coordinate
    return abs(doubled_area) / 2.0


def _relative_identifier(file_path: Path, parent_folder: Path) -> str:
    """Return the exact relative path without its extension."""
    return file_path.relative_to(parent_folder).with_suffix("").as_posix()


def _find_matching_image(
    images_folder: Path, base_name: str
) -> Optional[Path]:
    """Find a matching image for a relative label identifier."""
    base_path = images_folder / Path(base_name)
    for extension in SUPPORTED_IMAGE_EXTENSIONS:
        candidate = base_path.with_suffix(extension)
        if candidate.is_file():
            return candidate
    return None


# ======================================================================
# 13. PIPELINE CONTROLLER
# ======================================================================


class DatasetVerificationPipeline:
    """Run all read-only structural and YOLO-seg integrity checks."""

    def __init__(self, config: DatasetConfig) -> None:
        """Initialize the verifier with resolved dataset configuration."""
        self._config = config

    def run(self) -> VerificationReport:
        """Verify every required split and detect cross-split duplicates."""
        self._verify_required_directories()
        report = VerificationReport(config=self._config)
        all_hashes: Dict[str, List[Path]] = defaultdict(list)

        for split_name in DATASET_SPLITS:
            LOGGER.info("Verifying split '%s'.", split_name)
            split_result, split_hashes = self._verify_split(split_name)
            report.split_results[split_name] = split_result
            for file_hash, paths in split_hashes.items():
                all_hashes[file_hash].extend(paths)

        report.cross_split_duplicate_groups = []
        for paths in all_hashes.values():
            split_names = {
                path.relative_to(self._config.dataset_root).parts[0]
                for path in paths
            }
            if len(paths) > 1 and len(split_names) > 1:
                report.cross_split_duplicate_groups.append(paths)
        if report.cross_split_duplicate_groups:
            LOGGER.warning(
                "Detected %d exact duplicate image group(s) spanning dataset "
                "splits. Review these for potential benchmark leakage.",
                len(report.cross_split_duplicate_groups),
            )
        return report

    def run_and_raise(self) -> VerificationReport:
        """Verify the dataset and raise on any blocking problem."""
        report = self.run()
        report.raise_for_errors()
        return report

    def _verify_required_directories(self) -> None:
        """Fail clearly before scanning when the fixed layout is incomplete."""
        for split_name in DATASET_SPLITS:
            split_folder = self._config.dataset_root / split_name
            if not split_folder.is_dir():
                raise FileNotFoundError(
                    f"Dataset validation failed. Missing directory: "
                    f"'{split_folder}'. Training was NOT started."
                )
            for required_folder in (
                self._config.images_folder(split_name),
                self._config.labels_folder(split_name),
            ):
                if not required_folder.is_dir():
                    raise FileNotFoundError(
                        f"Dataset validation failed. Missing directory: "
                        f"'{required_folder}'. Training was NOT started."
                    )

    def _verify_split(
        self, split_name: str
    ) -> Tuple[SplitVerificationResult, Dict[str, List[Path]]]:
        """Run all checks for one split and return its image-hash index."""
        images_folder = self._config.images_folder(split_name)
        labels_folder = self._config.labels_folder(split_name)
        result = SplitVerificationResult(split_name=split_name)

        image_paths = self._collect_files_with_extensions(
            images_folder, SUPPORTED_IMAGE_EXTENSIONS
        )
        label_paths = self._collect_files_with_extensions(
            labels_folder, (LABEL_FILE_EXTENSION,)
        )
        result.total_images = len(image_paths)
        result.total_labels = len(label_paths)

        self._check_duplicate_identifiers(image_paths, images_folder, result)
        self._check_image_integrity(image_paths, result)
        self._check_image_label_pairing(
            image_paths, label_paths, images_folder, labels_folder, result
        )
        image_hashes = self._check_duplicate_images(image_paths, result)
        self._validate_annotations(label_paths, result)
        return result, image_hashes

    @staticmethod
    def _collect_files_with_extensions(
        folder: Path, extensions: Tuple[str, ...]
    ) -> List[Path]:
        """Collect supported files recursively in deterministic order."""
        return sorted(
            path
            for path in folder.rglob("*")
            if path.is_file() and path.suffix.lower() in extensions
        )

    @staticmethod
    def _check_duplicate_identifiers(
        image_paths: List[Path],
        images_folder: Path,
        result: SplitVerificationResult,
    ) -> None:
        """Detect image identifiers ambiguous across extensions."""
        identifier_paths: Dict[str, List[Path]] = defaultdict(list)
        for image_path in image_paths:
            identifier_paths[
                _relative_identifier(image_path, images_folder)
            ].append(image_path)
        result.duplicate_image_identifiers = {
            identifier: paths
            for identifier, paths in identifier_paths.items()
            if len(paths) > 1
        }

    @staticmethod
    def _check_image_integrity(
        image_paths: List[Path], result: SplitVerificationResult
    ) -> None:
        """Decode every image header and record its resolution."""
        try:
            from PIL import Image, UnidentifiedImageError
        except ImportError as error:
            raise ImportError(
                "Dataset image validation requires Pillow. Install it with "
                "'pip install pillow'. Training was NOT started."
            ) from error

        for image_path in tqdm(
            image_paths,
            desc=f"[{result.split_name}] Validating images",
        ):
            try:
                with Image.open(image_path) as image_handle:
                    width, height = image_handle.size
                    image_handle.verify()
                if width <= 0 or height <= 0:
                    raise OSError("image dimensions are not positive")
                result.resolution_distribution[(width, height)] += 1
            except (UnidentifiedImageError, OSError, ValueError) as error:
                LOGGER.warning("Unreadable image '%s': %s", image_path, error)
                result.corrupted_images.append(image_path)

    @staticmethod
    def _check_image_label_pairing(
        image_paths: List[Path],
        label_paths: List[Path],
        images_folder: Path,
        labels_folder: Path,
        result: SplitVerificationResult,
    ) -> None:
        """Validate relative image/label identifiers in both directions."""
        image_identifiers = {
            _relative_identifier(path, images_folder) for path in image_paths
        }
        label_identifiers = {
            _relative_identifier(path, labels_folder) for path in label_paths
        }

        result.images_missing_labels = [
            path
            for path in image_paths
            if _relative_identifier(path, images_folder) not in label_identifiers
        ]
        result.labels_missing_images = [
            path
            for path in label_paths
            if _relative_identifier(path, labels_folder) not in image_identifiers
        ]

    @staticmethod
    def _check_duplicate_images(
        image_paths: List[Path], result: SplitVerificationResult
    ) -> Dict[str, List[Path]]:
        """Hash readable images and report exact duplicate content."""
        hash_to_paths: Dict[str, List[Path]] = defaultdict(list)
        corrupted_path_set = set(result.corrupted_images)
        for image_path in tqdm(
            image_paths,
            desc=f"[{result.split_name}] Checking duplicates",
        ):
            if image_path in corrupted_path_set:
                continue
            try:
                hash_to_paths[compute_md5_hash(image_path)].append(image_path)
            except OSError as error:
                LOGGER.warning("Unable to hash image '%s': %s", image_path, error)
                result.corrupted_images.append(image_path)

        result.duplicate_image_groups = [
            paths for paths in hash_to_paths.values() if len(paths) > 1
        ]
        return hash_to_paths

    def _validate_annotations(
        self,
        label_paths: List[Path],
        result: SplitVerificationResult,
    ) -> None:
        """Validate all YOLO-seg rows, coordinates, and class IDs."""
        for label_path in tqdm(
            label_paths,
            desc=f"[{result.split_name}] Validating annotations",
        ):
            try:
                with label_path.open("r", encoding="utf-8") as file_handle:
                    label_lines = file_handle.readlines()
            except (OSError, UnicodeError) as error:
                LOGGER.warning("Unreadable label file '%s': %s", label_path, error)
                result.unreadable_label_files.append(label_path)
                continue

            nonempty_lines = [line for line in label_lines if line.strip()]
            if not nonempty_lines:
                result.empty_label_files.append(label_path)
                continue

            for line_number, label_line in enumerate(label_lines, start=1):
                stripped_line = label_line.strip()
                if not stripped_line:
                    continue
                self._validate_annotation_line(
                    label_path, line_number, stripped_line, result
                )

    def _validate_annotation_line(
        self,
        label_path: Path,
        line_number: int,
        label_line: str,
        result: SplitVerificationResult,
    ) -> None:
        """Validate and aggregate one YOLO-seg polygon annotation."""
        values = label_line.split()
        point_count = _parse_polygon_point_count(label_line)
        if point_count is None:
            self._append_annotation_issue(
                result,
                label_path,
                line_number,
                "Expected '<class_id> x1 y1 x2 y2 x3 y3 ...' with at "
                "least three coordinate pairs and an even coordinate count.",
                label_line,
            )
            return

        try:
            class_id = int(values[0])
        except ValueError:
            self._append_annotation_issue(
                result,
                label_path,
                line_number,
                "Class ID must be an integer.",
                label_line,
            )
            return

        if class_id not in self._config.class_names:
            self._append_annotation_issue(
                result,
                label_path,
                line_number,
                f"Class ID {class_id} is outside the valid range "
                f"0..{self._config.num_classes - 1}.",
                label_line,
            )
            return

        try:
            coordinates = [float(value) for value in values[1:]]
        except ValueError:
            self._append_annotation_issue(
                result,
                label_path,
                line_number,
                "All polygon coordinates must be numeric.",
                label_line,
            )
            return

        if any(not math.isfinite(value) for value in coordinates):
            self._append_annotation_issue(
                result,
                label_path,
                line_number,
                "Polygon coordinates must be finite numbers.",
                label_line,
            )
            return
        if any(value < 0.0 or value > 1.0 for value in coordinates):
            self._append_annotation_issue(
                result,
                label_path,
                line_number,
                "YOLO-seg coordinates must be normalized to [0, 1].",
                label_line,
            )
            return
        if _polygon_area(coordinates) <= 0.0:
            self._append_annotation_issue(
                result,
                label_path,
                line_number,
                "Segmentation polygon has zero area.",
                label_line,
            )
            return

        result.class_instance_counts[class_id] += 1
        result.polygon_point_counts.append(point_count)

    @staticmethod
    def _append_annotation_issue(
        result: SplitVerificationResult,
        label_path: Path,
        line_number: int,
        message: str,
        line_content: str,
    ) -> None:
        """Append one structured annotation diagnostic."""
        result.invalid_annotations.append(
            AnnotationValidationIssue(
                label_path=label_path,
                line_number=line_number,
                message=message,
                line_content=line_content,
            )
        )


# ======================================================================
# 14. MAIN FUNCTION
# ======================================================================


def parse_command_line_arguments() -> argparse.Namespace:
    """Parse standalone dataset-verification arguments."""
    parser = argparse.ArgumentParser(
        description="Validate an EcoHazNet YOLO-seg dataset from its root."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help=(
            "Root containing train/valid/test. master_data.yaml is optional "
            "when the project-level class mapping is available."
        ),
    )
    parser.add_argument(
        "--class-mapping-yaml",
        type=Path,
        default=None,
        help="Optional authoritative class mapping when not stored at the root.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    parser.add_argument("--no-rich", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run standalone read-only dataset verification."""
    arguments = parse_command_line_arguments()
    configure_logging(arguments.log_level)
    LOGGER.info("Starting dataset verification pipeline.")

    try:
        if arguments.dataset_root is not None:
            config = DatasetConfig.from_root(
                arguments.dataset_root,
                class_mapping_yaml_path=arguments.class_mapping_yaml,
            )
        else:
            config = DatasetConfig.from_yaml(DatasetLocator.locate())

        report = DatasetVerificationPipeline(config).run()
        VerificationReportPrinter(
            use_rich=not arguments.no_rich
        ).print_report(report)
        report.raise_for_errors()
        LOGGER.info("Dataset verification completed successfully.")
    except (FileNotFoundError, DatasetValidationError, ValueError) as error:
        LOGGER.error("%s", error)
        sys.exit(1)
    except ImportError as error:
        LOGGER.error("Missing dependency: %s", error)
        sys.exit(1)
    except Exception as error:  # noqa: BLE001 - CLI safety boundary
        LOGGER.error("Unexpected dataset verification failure: %s", error)
        sys.exit(1)


if __name__ == "__main__":
    main()
