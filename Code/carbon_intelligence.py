"""
carbon_intelligence.py

Phase 5 — Carbon Intelligence Engine
EcoHazNet: A YOLO-Based Intelligent Framework for Medical Waste Segmentation,
Hazard Assessment, Carbon Credit Estimation, and Sustainable Recycling
Decision Support.

Purpose
-------
This module introduces the Medical Waste Knowledge Base (MWKB) into
EcoHazNet and uses it to enrich Phase 2C's standardized detections with
environmental metadata:

    1. MWKB Loader        -- locates and reads the MWKB spreadsheet.
    2. MWKB Schema Verification -- confirms mandatory columns exist.
    3. MWKB Validator      -- missing values, duplicates, invalid types,
                              out-of-range numbers.
    4. MWKB Integrity Checker -- cross-checks classes against
                                  `master_data.yaml`.
    5. MWKB Class Mapper   -- Class_No./Waste_Class -> typed `MWKBRecord`.
    6. Carbon Intelligence Engine -- object/scene carbon footprint,
                                      estimated avoided emissions.
    7. Sustainability Analytics Engine -- waste composition statistics.

MWKB Location
-------------
The MWKB spreadsheet is expected to live in the same directory as
`master_data.yaml` (the dataset root, per Phase 1). It is located
automatically via `pathlib.Path`; no path is ever hardcoded.

Using the MWKB As-Is: What "Normalization" Does and Does Not Mean
----------------------------------------------------------------------
This project's own audit of the MWKB found 28 cells across 6 columns
contaminated with leading tab characters (e.g. "\\tINFECTIOUS" vs
"INFECTIOUS"), and one literal placeholder string ("\\tnull") that is
actually a missing value. Per explicit instruction, the MWKB spreadsheet
itself is never modified. `MWKBLoader.normalize()` instead corrects these
two conditions **in memory, at load time only**: stripping incidental
whitespace and recognizing recognized placeholder text as missing. This is
not altering what the data means -- "INFECTIOUS" and " INFECTIOUS" are the
same category -- it is interpreting the existing value correctly. Every
normalization performed is logged; none is silent, and no value is
invented.

Two Independent Hazard Knowledge Bases: Handled by Exposure, Not by Choosing
--------------------------------------------------------------------------------
The audit also found that the MWKB's own `Hazard_Category`/`Hazard_Level`
disagree with the WHO-based hazard knowledge base already running in
Phases 2-4 (`hazard_prediction.py`) for 12 of 38 classes, including
safety-relevant items (needle, syringe, scalpel). This module does NOT
silently pick a winner. Every `CarbonEnrichedObjectRecord` carries both
values side by side (`source_object.who_hazard_category` from Phase 2B,
`mwkb_record.hazard_category` from the MWKB), plus a computed
`hazard_classification_conflict` flag, so Phase 6 and any dashboard can see
and handle the disagreement explicitly.

Terminology Note
-----------------
The MWKB's `Carbon_Credit_(kg_CO2e_Saved/kg)` column represents an
estimated avoided-emissions figure, not a certified or legally tradeable
carbon credit (no registry ID, certification standard, or vintage year is
present anywhere in the source data). This module's computed field is
named `estimated_avoided_emissions_kg_co2e` accordingly. This is a naming
and documentation choice, not a change to any underlying value.

Unmapped Classes
-----------------
If a detected class has no corresponding MWKB record, that object is
excluded from carbon accounting and logged -- never given a fabricated
zero-cost or default record.

No Modifications to Prior Phases
------------------------------------
`dataset_verification.py`, `perception_engine.py`, `hazard_prediction.py`,
`prediction_output_pipeline.py`, `spatial_relationship_analysis.py`,
`contamination_modeling.py`, `scene_risk_assessment.py`, and
`uncertainty_analysis.py` are all unchanged. This module only imports and
composes their public interfaces.

Usage
-----
Standalone:
    python carbon_intelligence.py --image path/to/image.jpg
    python carbon_intelligence.py --folder path/to/images/ --output-dir runs/

As a library (used by Phase 6):
    from carbon_intelligence import CarbonIntelligenceEngine

    engine = CarbonIntelligenceEngine()
    summary = engine.enrich_frame(frame_output)
"""

# ======================================================================
# 1. IMPORTS
# ======================================================================

from __future__ import annotations

# --- Python Standard Library ---
import argparse
import json
import logging
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

# --- Third-Party Libraries ---
import cv2
import numpy as np
from tqdm import tqdm

try:
    import pandas as pd
except ImportError:
    pd = None  # handled by validate_carbon_intelligence_environment()

try:
    from rich.console import Console
    from rich.table import Table
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False

# --- Project Imports (Phase 1 through Phase 4) ---
from dataset_verification import DatasetLocator, configure_logging
from perception_engine import resolve_class_names_from_phase_one
from prediction_output_pipeline import StandardizedFrameOutput, StandardizedObjectRecord
from spatial_relationship_analysis import compute_bounding_box_iou
from uncertainty_analysis import ReliabilityReport


# ======================================================================
# 2. GLOBAL CONSTANTS
# ======================================================================

# Module-level logger.
LOGGER: logging.Logger = logging.getLogger("carbon_intelligence")

# Default filename for carbon report JSON/CSV export.
DEFAULT_CARBON_JSON_FILENAME: str = "carbon_summaries.json"
DEFAULT_CARBON_CSV_FILENAME: str = "carbon_object_ledger.csv"

# Candidate MWKB filenames searched for in the dataset root, before
# falling back to "exactly one .xlsx file present."
DEFAULT_MWKB_FILENAME_CANDIDATES: Tuple[str, ...] = (
    "capstone_excel_dataset.xlsx",
    "MWKB.xlsx",
    "mwkb.xlsx",
    "medical_waste_knowledge_base.xlsx",
    "Medical_Waste_Knowledge_Base.xlsx",
)

# Exact MWKB column names, verified byte-for-byte against the source
# spreadsheet (including Unicode subscript/currency characters) to avoid
# silent lookup failures from a typo.
COLUMN_CLASS_NO: str = "Class_No."
COLUMN_WASTE_CLASS: str = "Waste_Class"
COLUMN_PRIMARY_MATERIAL: str = "Primary_Material_Composition"
COLUMN_SECONDARY_MATERIAL: str = "Secondary_Material_Composition"
COLUMN_HAZARD_CATEGORY: str = "Hazard_Category"
COLUMN_HAZARD_LEVEL: str = "Hazard_Level"
COLUMN_DISPOSAL_PATHWAY: str = "Disposal_Pathway"
COLUMN_PREFERRED_TREATMENT: str = "Preferred_Treatment"
COLUMN_RECYCLING_RATE: str = "Recycling_Rate_(%)"
COLUMN_UNIT_WEIGHT: str = "Unit_Weight_(kg)"
COLUMN_CARBON_FACTOR: str = "Carbon_Factor_(kg_CO₂e/kg)"
COLUMN_CARBON_CREDIT: str = "Carbon_Credit_(kg_CO₂e_Saved/kg)"
COLUMN_CALORIFIC_VALUE: str = "Calorific_Value_(MJ/kg)"
COLUMN_ENERGY_RECOVERY_POTENTIAL: str = "Energy_Recovery_Potential"
COLUMN_DISPOSAL_COST: str = "Disposal_Cost_(₹/kg)"
COLUMN_REGULATORY_CATEGORY: str = "Regulatory_Category"
COLUMN_REMARKS: str = "Remarks"
COLUMN_DATA_CONFIDENCE: str = "Data_Confidence"
COLUMN_CARBON_FACTOR_SOURCE: str = "Carbon_Factor_Source"

# Columns required for the MWKB to function as a carbon/hazard knowledge
# source. `Secondary_Material_Composition`, `Energy_Recovery_Potential`,
# and `Remarks` are legitimately optional per this project's own audit
# (single-material items have no secondary material; non-combustible
# items have no energy recovery potential).
MANDATORY_MWKB_COLUMNS: Tuple[str, ...] = (
    COLUMN_CLASS_NO,
    COLUMN_WASTE_CLASS,
    COLUMN_PRIMARY_MATERIAL,
    COLUMN_HAZARD_CATEGORY,
    COLUMN_HAZARD_LEVEL,
    COLUMN_DISPOSAL_PATHWAY,
    COLUMN_PREFERRED_TREATMENT,
    COLUMN_RECYCLING_RATE,
    COLUMN_UNIT_WEIGHT,
    COLUMN_CARBON_FACTOR,
    COLUMN_CARBON_CREDIT,
    COLUMN_CALORIFIC_VALUE,
    COLUMN_DISPOSAL_COST,
    COLUMN_REGULATORY_CATEGORY,
    COLUMN_DATA_CONFIDENCE,
    COLUMN_CARBON_FACTOR_SOURCE,
)

# Columns expected to contain numeric data.
NUMERIC_MWKB_COLUMNS: Tuple[str, ...] = (
    COLUMN_CLASS_NO,
    COLUMN_RECYCLING_RATE,
    COLUMN_UNIT_WEIGHT,
    COLUMN_CARBON_FACTOR,
    COLUMN_CARBON_CREDIT,
    COLUMN_CALORIFIC_VALUE,
    COLUMN_DISPOSAL_COST,
)

# Plausible numeric ranges per column, per this project's own audit
# (Part 6: Range and Plausibility Validation).
NUMERIC_RANGE_CONSTRAINTS: Dict[str, Tuple[float, float]] = {
    COLUMN_RECYCLING_RATE: (0.0, 100.0),
    COLUMN_UNIT_WEIGHT: (0.0, float("inf")),
    COLUMN_CARBON_FACTOR: (0.0, float("inf")),
    COLUMN_CARBON_CREDIT: (0.0, float("inf")),
    COLUMN_CALORIFIC_VALUE: (0.0, float("inf")),
    COLUMN_DISPOSAL_COST: (0.0, float("inf")),
}

# Text values recognized as "actually missing" during normalization.
PLACEHOLDER_STRING_VALUES: FrozenSet[str] = frozenset(
    {"n/a", "na", "unknown", "none", "null", "-", ""}
)


# ======================================================================
# 3. CONFIGURATION
# ======================================================================

@dataclass(frozen=True)
class CarbonIntelligenceConfig:
    """
    Configuration for the Phase 5 Carbon Intelligence Engine.

    Attributes:
        mwkb_path_override: Explicit path to the MWKB spreadsheet. If
            None, `MWKBLocator` searches the dataset root automatically.
        strict_validation: If True, invalid or out-of-range numeric MWKB
            values raise an error instead of only being logged.
        uncertainty_iou_match_threshold: Minimum IoU for matching a Phase
            2C object to a Phase 4 per-object uncertainty assessment.
    """

    mwkb_path_override: Optional[Path] = None
    strict_validation: bool = False
    uncertainty_iou_match_threshold: float = 0.5


# ----------------------------------------------------------------------
# Output Contract Dataclasses
# ----------------------------------------------------------------------
# These are the objects Phase 6 must depend on. Phase 6 must never
# reload or reprocess the MWKB spreadsheet itself.
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class MWKBRecord:
    """
    A single, fully-typed row of the Medical Waste Knowledge Base.

    Attributes:
        class_id: Class ID, matching `master_data.yaml` / Phase 1.
        waste_class: Class name.
        primary_material: Primary material composition.
        secondary_material: Secondary material composition, or None.
        hazard_category: The MWKB's own hazard category. Deliberately a
            plain string, not Phase 2B's `WHOHazardCategory` enum -- the
            two vocabularies differ (e.g. the MWKB has an "E_WASTE"
            category Phase 2B does not) and must not be silently merged.
        hazard_level: The MWKB's own hazard severity, as a plain string
            for the same reason.
        disposal_pathway: Recommended disposal pathway.
        preferred_treatment: Recommended treatment method.
        recycling_rate_percent: Recycling rate, 0-100.
        unit_weight_kg: Typical mass of a single item of this class, in
            kilograms. Not a measured weight of any specific detected
            instance -- 2D detections carry no real-world scale reference.
        carbon_factor_kg_co2e_per_kg: Emission factor, kg CO2e per kg.
        carbon_credit_factor_kg_co2e_per_kg: Estimated avoided-emissions
            factor, kg CO2e per kg. See this module's docstring: this is
            an estimated savings figure, not a certified carbon credit.
        calorific_value_mj_per_kg: Gross calorific value, MJ per kg.
        energy_recovery_potential: Energy recovery potential category
            (e.g. "High", "Moderate"), or None if not applicable.
        disposal_cost_per_kg: Disposal cost per kilogram.
        regulatory_category: Regulatory waste category.
        remarks: Free-text remarks, or None.
        data_confidence: Data-quality confidence for this row ("Verified",
            "Moderate", "Low"). This describes source reliability, and
            must never be merged with model detection confidence or
            Phase 4's uncertainty/trust indicators -- these are distinct
            concepts.
        carbon_factor_source: Citation or provenance note for the carbon
            factor.
    """

    class_id: int
    waste_class: str
    primary_material: str
    secondary_material: Optional[str]
    hazard_category: str
    hazard_level: str
    disposal_pathway: str
    preferred_treatment: str
    recycling_rate_percent: float
    unit_weight_kg: float
    carbon_factor_kg_co2e_per_kg: float
    carbon_credit_factor_kg_co2e_per_kg: float
    calorific_value_mj_per_kg: float
    energy_recovery_potential: Optional[str]
    disposal_cost_per_kg: float
    regulatory_category: str
    remarks: Optional[str]
    data_confidence: str
    carbon_factor_source: str


@dataclass
class MWKBValidationReport:
    """
    Result of validating the MWKB before it is used for carbon accounting.

    Attributes:
        total_rows: Number of rows read from the MWKB.
        missing_mandatory_columns: Mandatory columns absent from the file.
        duplicate_class_ids: `Class_No.` values appearing more than once.
        duplicate_waste_classes: `Waste_Class` values appearing more than
            once.
        invalid_numeric_cells: Column -> row indices containing
            non-numeric data in a numeric column.
        out_of_range_cells: Column -> row indices containing numeric
            values outside the plausible range for that column.
        classes_missing_from_master_yaml: Class IDs present in
            `master_data.yaml` but absent from the MWKB.
        classes_not_in_master_yaml: Class IDs present in the MWKB but
            absent from `master_data.yaml`.
        master_yaml_check_performed: False if `master_data.yaml` could
            not be located, meaning the two fields above were not
            actually checked (and should not be read as "zero found").
        normalized_placeholder_cells: (row, column, original_value) for
            every text cell recognized as a placeholder and converted to
            missing during loading.
    """

    total_rows: int
    missing_mandatory_columns: List[str]
    duplicate_class_ids: List[int]
    duplicate_waste_classes: List[str]
    invalid_numeric_cells: Dict[str, List[int]]
    out_of_range_cells: Dict[str, List[int]]
    classes_missing_from_master_yaml: List[int]
    classes_not_in_master_yaml: List[int]
    master_yaml_check_performed: bool
    normalized_placeholder_cells: List[Tuple[int, str, str]]

    @property
    def is_structurally_valid(self) -> bool:
        """
        Whether the MWKB's join key is safe to use at all: correct
        schema, no duplicate keys, and (when checkable) full agreement
        with `master_data.yaml`.
        """
        return (
            not self.missing_mandatory_columns
            and not self.duplicate_class_ids
            and not self.duplicate_waste_classes
            and not self.classes_missing_from_master_yaml
        )


@dataclass
class CarbonEnrichedObjectRecord:
    """
    A single detected object enriched with MWKB environmental metadata.

    Attributes:
        source_object: The originating Phase 2C standardized object
            record, unmodified.
        mwkb_record: The matched MWKB record for this object's class.
        object_carbon_footprint_kg_co2e: `unit_weight_kg *
            carbon_factor_kg_co2e_per_kg`.
        estimated_avoided_emissions_kg_co2e: `unit_weight_kg *
            carbon_credit_factor_kg_co2e_per_kg`. An estimated savings
            figure, not a certified carbon credit.
        hazard_classification_conflict: True if the MWKB's hazard
            category disagrees with Phase 2B's WHO hazard category for
            this object. Both values remain available; this flag never
            causes either to be discarded.
        trust_indicator: Phase 4 trust indicator value, if a matching
            uncertainty assessment was found; otherwise None.
        uncertainty_score: Phase 4 uncertainty score, if matched;
            otherwise None.
    """

    source_object: StandardizedObjectRecord
    mwkb_record: MWKBRecord
    object_carbon_footprint_kg_co2e: float
    estimated_avoided_emissions_kg_co2e: float
    hazard_classification_conflict: bool
    trust_indicator: Optional[str]
    uncertainty_score: Optional[float]

    @property
    def class_id(self) -> int:
        """Pass-through to the source object's class ID."""
        return self.source_object.class_id

    @property
    def class_name(self) -> str:
        """Pass-through to the source object's class name."""
        return self.source_object.class_name


@dataclass
class WasteCompositionStatistics:
    """
    Sustainability analytics summarizing a set of enriched object records.

    Attributes:
        total_object_count: Number of objects included.
        total_mass_kg: Sum of unit weights across all objects.
        material_distribution: Primary material -> object count.
        mwkb_hazard_category_distribution: MWKB hazard category -> count.
        average_recycling_rate_percent: Mass-weighted average recycling
            rate.
        gross_calorific_content_mj: Total gross calorific content of
            energy-recovery-eligible objects. Explicitly gross content,
            not net recoverable energy -- no conversion efficiency
            parameter exists in the MWKB (see this module's docstring).
        energy_recoverable_mass_kg: Total mass of objects with a
            non-empty energy recovery potential.
        total_disposal_cost: Sum of `unit_weight_kg * disposal_cost_per_kg`.
        regulatory_category_distribution: Regulatory category -> count.
    """

    total_object_count: int
    total_mass_kg: float
    material_distribution: Dict[str, int]
    mwkb_hazard_category_distribution: Dict[str, int]
    average_recycling_rate_percent: float
    gross_calorific_content_mj: float
    energy_recoverable_mass_kg: float
    total_disposal_cost: float
    regulatory_category_distribution: Dict[str, int]


@dataclass
class SceneCarbonSummary:
    """
    Phase 5's standardized output for a single image. Phase 6 should
    consume this and this alone -- it must never reload or recompute
    MWKB information itself.

    Attributes:
        image_path: Source image path, if any.
        object_records: Every successfully enriched object.
        unmapped_class_ids: Class IDs detected but absent from the MWKB;
            these objects are excluded from carbon accounting, not
            given a fabricated default.
        total_object_carbon_footprint_kg_co2e: Sum across `object_records`.
        total_estimated_avoided_emissions_kg_co2e: Sum across
            `object_records`.
        waste_composition: Sustainability analytics for this scene.
        associated_scene_risk_level: Optional Phase 3C pass-through.
        knowledge_base_version: Optional Phase 2B pass-through.
        mwkb_source_path: Path to the MWKB file this summary was built
            from, for traceability.
    """

    image_path: Optional[Path]
    object_records: List[CarbonEnrichedObjectRecord]
    unmapped_class_ids: List[int]
    total_object_carbon_footprint_kg_co2e: float
    total_estimated_avoided_emissions_kg_co2e: float
    waste_composition: WasteCompositionStatistics
    associated_scene_risk_level: Optional[str]
    knowledge_base_version: Optional[str]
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

def validate_carbon_intelligence_environment() -> None:
    """
    Verify that all hard runtime dependencies for Phase 5 are installed.

    Raises:
        ImportError: If `pandas` or `openpyxl` is missing, with clear
            installation guidance.
    """
    missing_dependencies: List[str] = []

    if pd is None:
        missing_dependencies.append("pandas")

    try:
        import openpyxl  # noqa: F401
    except ImportError:
        missing_dependencies.append("openpyxl")

    if missing_dependencies:
        raise ImportError(
            "Phase 5 Carbon Intelligence Engine cannot start because the "
            f"following required dependencies are missing: {missing_dependencies}. "
            f"Install them with: pip install {' '.join(missing_dependencies)}"
        )


def normalize_hazard_category_token(category_text: str) -> str:
    """
    Reduce a hazard category string from either Phase 2B's WHO knowledge
    base ("Infectious Waste") or the MWKB ("INFECTIOUS") to a comparable
    canonical token. This is a formatting normalization only, used purely
    to detect disagreement between the two knowledge bases -- it is not a
    semantic reconciliation of the two systems.

    Args:
        category_text: A hazard category string from either source.

    Returns:
        A canonical, comparable token (e.g. "GENERAL_NON_HAZARDOUS").
    """
    normalized_text = category_text.strip().upper()
    normalized_text = normalized_text.replace("-", " ").replace("/", " ")
    normalized_text = re.sub(r"\bWASTE\b", "", normalized_text)
    normalized_text = re.sub(r"\s+", "_", normalized_text.strip())
    return normalized_text.strip("_")


# ======================================================================
# 6. MWKB LOADING
# ======================================================================

class MWKBLocator:
    """Locates the MWKB spreadsheet automatically within the dataset root
    (the same directory as `master_data.yaml`), per Phase 1."""

    @staticmethod
    def locate(explicit_path: Optional[Path] = None) -> Path:
        """
        Locate the MWKB spreadsheet.

        Args:
            explicit_path: An explicit override path. If provided, it is
                used directly (after existence verification) instead of
                automatic detection.

        Returns:
            Absolute path to the located MWKB spreadsheet.

        Raises:
            FileNotFoundError: If no MWKB spreadsheet can be found.
            ValueError: If multiple `.xlsx` files exist in the dataset
                root and none match a known MWKB filename.
        """
        if explicit_path is not None:
            if not explicit_path.is_file():
                raise FileNotFoundError(
                    f"Explicit MWKB path '{explicit_path}' does not exist."
                )
            return explicit_path.resolve()

        dataset_yaml_path = DatasetLocator.locate()
        dataset_root = dataset_yaml_path.parent

        for candidate_name in DEFAULT_MWKB_FILENAME_CANDIDATES:
            candidate_path = dataset_root / candidate_name
            if candidate_path.is_file():
                LOGGER.info("Located MWKB at '%s'.", candidate_path)
                return candidate_path.resolve()

        xlsx_files = sorted(dataset_root.glob("*.xlsx"))
        if len(xlsx_files) == 1:
            LOGGER.info(
                "Auto-detected a single .xlsx file as the MWKB: '%s'.",
                xlsx_files[0],
            )
            return xlsx_files[0].resolve()

        if len(xlsx_files) > 1:
            raise ValueError(
                f"Multiple .xlsx files found in '{dataset_root}' and none "
                f"match a known MWKB filename: {[f.name for f in xlsx_files]}. "
                "Pass an explicit MWKB path to disambiguate."
            )

        raise FileNotFoundError(
            f"No MWKB spreadsheet found in '{dataset_root}'. Expected one "
            f"of {DEFAULT_MWKB_FILENAME_CANDIDATES} or exactly one .xlsx file."
        )


class MWKBLoader:
    """
    Loads the raw MWKB spreadsheet and applies ingestion-time
    normalization. See this module's docstring for exactly what
    normalization does and does not do.
    """

    @staticmethod
    def load_raw(mwkb_path: Path) -> "pd.DataFrame":
        """
        Read the MWKB spreadsheet into a DataFrame, unmodified.

        Args:
            mwkb_path: Path to the MWKB spreadsheet.

        Returns:
            The raw DataFrame, exactly as stored on disk.

        Raises:
            FileNotFoundError: If `mwkb_path` does not exist.
            ValueError: If the file cannot be read as a spreadsheet.
        """
        if not mwkb_path.is_file():
            raise FileNotFoundError(f"MWKB file not found at '{mwkb_path}'.")

        try:
            return pd.read_excel(mwkb_path)
        except Exception as error:  # noqa: BLE001 - surfaced as a clear ValueError
            raise ValueError(
                f"Failed to read MWKB spreadsheet at '{mwkb_path}': {error}"
            ) from error

    @staticmethod
    def normalize(
        dataframe: "pd.DataFrame",
    ) -> Tuple["pd.DataFrame", List[Tuple[int, str, str]]]:
        """
        Apply ingestion-time normalization: strip incidental whitespace
        from text cells, and recognize textual placeholders as missing
        values. Does not alter the source file on disk.

        Args:
            dataframe: The raw MWKB DataFrame.

        Returns:
            A tuple of (normalized DataFrame, list of
            (row_index, column_name, original_value) for every cell that
            was recognized as a placeholder and converted to missing).
        """
        normalized_dataframe = dataframe.copy()
        normalized_placeholder_cells: List[Tuple[int, str, str]] = []

        for column_name in normalized_dataframe.columns:
            if normalized_dataframe[column_name].dtype != object:
                continue

            for row_index, original_value in normalized_dataframe[column_name].items():
                if not isinstance(original_value, str):
                    continue

                stripped_value = original_value.strip()

                if stripped_value.lower() in PLACEHOLDER_STRING_VALUES:
                    normalized_placeholder_cells.append(
                        (row_index, column_name, original_value)
                    )
                    normalized_dataframe.at[row_index, column_name] = None
                elif stripped_value != original_value:
                    normalized_dataframe.at[row_index, column_name] = stripped_value

        return normalized_dataframe, normalized_placeholder_cells


# ======================================================================
# 7. CORE CLASSES
# ======================================================================

class MWKBSchemaVerifier:
    """Verifies that the MWKB contains every mandatory column."""

    @staticmethod
    def verify(dataframe: "pd.DataFrame") -> List[str]:
        """
        Find mandatory columns absent from the MWKB.

        Args:
            dataframe: The MWKB DataFrame to check.

        Returns:
            A list of missing mandatory column names (empty if none).
        """
        return [
            column_name
            for column_name in MANDATORY_MWKB_COLUMNS
            if column_name not in dataframe.columns
        ]


class MWKBValueValidator:
    """Validates MWKB cell values: duplicates, invalid types, out-of-range numbers."""

    @staticmethod
    def find_duplicate_class_ids(dataframe: "pd.DataFrame") -> List[int]:
        """Find `Class_No.` values appearing more than once."""
        value_counts = dataframe[COLUMN_CLASS_NO].value_counts()
        return sorted(int(value) for value in value_counts[value_counts > 1].index)

    @staticmethod
    def find_duplicate_waste_classes(dataframe: "pd.DataFrame") -> List[str]:
        """Find `Waste_Class` values appearing more than once."""
        value_counts = dataframe[COLUMN_WASTE_CLASS].value_counts()
        return sorted(str(value) for value in value_counts[value_counts > 1].index)

    @staticmethod
    def find_invalid_numeric_cells(dataframe: "pd.DataFrame") -> Dict[str, List[int]]:
        """Find non-numeric values in columns expected to be numeric."""
        invalid_cells: Dict[str, List[int]] = {}

        for column_name in NUMERIC_MWKB_COLUMNS:
            if column_name not in dataframe.columns:
                continue

            coerced_series = pd.to_numeric(dataframe[column_name], errors="coerce")
            invalid_row_mask = coerced_series.isna() & dataframe[column_name].notna()
            invalid_row_indices = dataframe.index[invalid_row_mask].tolist()

            if invalid_row_indices:
                invalid_cells[column_name] = invalid_row_indices

        return invalid_cells

    @staticmethod
    def find_out_of_range_cells(dataframe: "pd.DataFrame") -> Dict[str, List[int]]:
        """Find numeric values outside each column's plausible range."""
        out_of_range_cells: Dict[str, List[int]] = {}

        for column_name, (minimum_value, maximum_value) in NUMERIC_RANGE_CONSTRAINTS.items():
            if column_name not in dataframe.columns:
                continue

            numeric_series = pd.to_numeric(dataframe[column_name], errors="coerce")
            violation_mask = (numeric_series < minimum_value) | (numeric_series > maximum_value)
            violation_row_indices = dataframe.index[violation_mask.fillna(False)].tolist()

            if violation_row_indices:
                out_of_range_cells[column_name] = violation_row_indices

        return out_of_range_cells


class MWKBIntegrityChecker:
    """Cross-checks MWKB classes against `master_data.yaml`."""

    @staticmethod
    def check_master_yaml_compatibility(
        dataframe: "pd.DataFrame", master_class_names: Dict[int, str]
    ) -> Tuple[List[int], List[int]]:
        """
        Compare the MWKB's class IDs against the dataset's class IDs.

        Args:
            dataframe: The MWKB DataFrame.
            master_class_names: Class ID -> class name, from Phase 1's
                `DatasetConfig`.

        Returns:
            A tuple of (class IDs missing from the MWKB, class IDs in the
            MWKB but not in `master_data.yaml`).
        """
        mwkb_class_ids = {
            int(value) for value in dataframe[COLUMN_CLASS_NO].dropna()
        }
        master_class_ids = set(master_class_names.keys())

        missing_from_mwkb = sorted(master_class_ids - mwkb_class_ids)
        not_in_master_yaml = sorted(mwkb_class_ids - master_class_ids)

        return missing_from_mwkb, not_in_master_yaml


class MWKBValidator:
    """Orchestrates schema verification, value validation, and integrity
    checking into one `MWKBValidationReport`."""

    def validate(
        self,
        dataframe: "pd.DataFrame",
        master_class_names: Optional[Dict[int, str]],
        normalized_placeholder_cells: List[Tuple[int, str, str]],
    ) -> MWKBValidationReport:
        """
        Run every validation check and produce a full report.

        Args:
            dataframe: The normalized MWKB DataFrame.
            master_class_names: Class ID -> class name from Phase 1, or
                None if `master_data.yaml` could not be located.
            normalized_placeholder_cells: Placeholder cells found during
                loading, carried through into the report.

        Returns:
            A populated `MWKBValidationReport`.
        """
        missing_mandatory_columns = MWKBSchemaVerifier.verify(dataframe)

        if missing_mandatory_columns:
            LOGGER.error(
                "MWKB is missing mandatory column(s): %s", missing_mandatory_columns
            )
            return MWKBValidationReport(
                total_rows=len(dataframe),
                missing_mandatory_columns=missing_mandatory_columns,
                duplicate_class_ids=[],
                duplicate_waste_classes=[],
                invalid_numeric_cells={},
                out_of_range_cells={},
                classes_missing_from_master_yaml=[],
                classes_not_in_master_yaml=[],
                master_yaml_check_performed=False,
                normalized_placeholder_cells=normalized_placeholder_cells,
            )

        duplicate_class_ids = MWKBValueValidator.find_duplicate_class_ids(dataframe)
        duplicate_waste_classes = MWKBValueValidator.find_duplicate_waste_classes(dataframe)
        invalid_numeric_cells = MWKBValueValidator.find_invalid_numeric_cells(dataframe)
        out_of_range_cells = MWKBValueValidator.find_out_of_range_cells(dataframe)

        if master_class_names is not None:
            missing_from_yaml, not_in_yaml = MWKBIntegrityChecker.check_master_yaml_compatibility(
                dataframe, master_class_names
            )
            master_yaml_check_performed = True
        else:
            missing_from_yaml, not_in_yaml = [], []
            master_yaml_check_performed = False
            LOGGER.warning(
                "master_data.yaml could not be located; MWKB-to-dataset "
                "class compatibility was NOT verified."
            )

        report = MWKBValidationReport(
            total_rows=len(dataframe),
            missing_mandatory_columns=missing_mandatory_columns,
            duplicate_class_ids=duplicate_class_ids,
            duplicate_waste_classes=duplicate_waste_classes,
            invalid_numeric_cells=invalid_numeric_cells,
            out_of_range_cells=out_of_range_cells,
            classes_missing_from_master_yaml=missing_from_yaml,
            classes_not_in_master_yaml=not_in_yaml,
            master_yaml_check_performed=master_yaml_check_performed,
            normalized_placeholder_cells=normalized_placeholder_cells,
        )

        self._log_report(report)
        return report

    @staticmethod
    def _log_report(report: MWKBValidationReport) -> None:
        """Emit clear, itemized log messages for every finding in a report."""
        if report.normalized_placeholder_cells:
            LOGGER.warning(
                "MWKB ingestion normalized %d placeholder-like text "
                "cell(s) to missing: %s",
                len(report.normalized_placeholder_cells),
                report.normalized_placeholder_cells,
            )
        if report.duplicate_class_ids or report.duplicate_waste_classes:
            LOGGER.error(
                "MWKB join key is unreliable: duplicate Class_No.=%s "
                "duplicate Waste_Class=%s",
                report.duplicate_class_ids,
                report.duplicate_waste_classes,
            )
        if report.classes_missing_from_master_yaml or report.classes_not_in_master_yaml:
            LOGGER.error(
                "MWKB does not fully match master_data.yaml: "
                "missing_from_mwkb=%s not_in_master_yaml=%s",
                report.classes_missing_from_master_yaml,
                report.classes_not_in_master_yaml,
            )
        if report.invalid_numeric_cells:
            LOGGER.error(
                "MWKB has non-numeric values in numeric column(s): %s",
                report.invalid_numeric_cells,
            )
        if report.out_of_range_cells:
            LOGGER.warning(
                "MWKB has out-of-range numeric values: %s", report.out_of_range_cells
            )
        if report.is_structurally_valid:
            LOGGER.info(
                "MWKB structural validation passed: safe to use as the "
                "join key source."
            )


class MWKBClassMapper:
    """Maps `Class_No.` / `Waste_Class` to a fully-typed `MWKBRecord`."""

    def __init__(self, dataframe: "pd.DataFrame") -> None:
        """
        Args:
            dataframe: The validated, normalized MWKB DataFrame.

        Raises:
            ValueError: If a row cannot be converted to an `MWKBRecord`.
        """
        self._records_by_class_id: Dict[int, MWKBRecord] = {}
        self._records_by_waste_class: Dict[str, MWKBRecord] = {}

        for row_index, row in dataframe.iterrows():
            try:
                record = self._row_to_record(row)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Failed to parse MWKB row {row_index} "
                    f"(Class_No.={row.get(COLUMN_CLASS_NO)}, "
                    f"Waste_Class={row.get(COLUMN_WASTE_CLASS)}): {error}"
                ) from error

            self._records_by_class_id[record.class_id] = record
            self._records_by_waste_class[record.waste_class] = record

    @staticmethod
    def _row_to_record(row: "pd.Series") -> MWKBRecord:
        """Convert one validated MWKB row into an `MWKBRecord`."""

        def optional_text(column_name: str) -> Optional[str]:
            value = row.get(column_name)
            return str(value) if pd.notna(value) else None

        return MWKBRecord(
            class_id=int(row[COLUMN_CLASS_NO]),
            waste_class=str(row[COLUMN_WASTE_CLASS]),
            primary_material=str(row[COLUMN_PRIMARY_MATERIAL]),
            secondary_material=optional_text(COLUMN_SECONDARY_MATERIAL),
            hazard_category=str(row[COLUMN_HAZARD_CATEGORY]),
            hazard_level=str(row[COLUMN_HAZARD_LEVEL]),
            disposal_pathway=str(row[COLUMN_DISPOSAL_PATHWAY]),
            preferred_treatment=str(row[COLUMN_PREFERRED_TREATMENT]),
            recycling_rate_percent=float(row[COLUMN_RECYCLING_RATE]),
            unit_weight_kg=float(row[COLUMN_UNIT_WEIGHT]),
            carbon_factor_kg_co2e_per_kg=float(row[COLUMN_CARBON_FACTOR]),
            carbon_credit_factor_kg_co2e_per_kg=float(row[COLUMN_CARBON_CREDIT]),
            calorific_value_mj_per_kg=float(row[COLUMN_CALORIFIC_VALUE]),
            energy_recovery_potential=optional_text(COLUMN_ENERGY_RECOVERY_POTENTIAL),
            disposal_cost_per_kg=float(row[COLUMN_DISPOSAL_COST]),
            regulatory_category=str(row[COLUMN_REGULATORY_CATEGORY]),
            remarks=optional_text(COLUMN_REMARKS),
            data_confidence=str(row[COLUMN_DATA_CONFIDENCE]),
            carbon_factor_source=str(row[COLUMN_CARBON_FACTOR_SOURCE]),
        )

    def get_record(self, class_id: int) -> Optional[MWKBRecord]:
        """
        Retrieve the MWKB record for a class ID.

        Args:
            class_id: The class ID to look up.

        Returns:
            The matching `MWKBRecord`, or None if unmapped.
        """
        return self._records_by_class_id.get(class_id)

    def get_record_by_waste_class(self, waste_class: str) -> Optional[MWKBRecord]:
        """
        Retrieve the MWKB record for a class name.

        Args:
            waste_class: The class name to look up.

        Returns:
            The matching `MWKBRecord`, or None if unmapped.
        """
        return self._records_by_waste_class.get(waste_class.strip())

    @property
    def known_class_ids(self) -> List[int]:
        """Sorted list of every class ID with an MWKB record."""
        return sorted(self._records_by_class_id.keys())


# ======================================================================
# 8. TRAINING FUNCTIONS
# ======================================================================
# Not applicable. Carbon accounting is a deterministic lookup-and-arithmetic
# process with no trainable component.
# ======================================================================


# ======================================================================
# 9. VALIDATION FUNCTIONS
# ======================================================================
# MWKB validation is implemented in Section 7 (`MWKBSchemaVerifier`,
# `MWKBValueValidator`, `MWKBIntegrityChecker`, `MWKBValidator`), grouped
# there with the other MWKB-specific classes for locality.
# ======================================================================


# ======================================================================
# 10. TESTING FUNCTIONS
# ======================================================================

def verify_scene_carbon_summary_integrity(
    frame_output: StandardizedFrameOutput, summary: SceneCarbonSummary
) -> bool:
    """
    Run deterministic self-checks confirming a `SceneCarbonSummary` is
    internally consistent with its source frame output. This is a
    pipeline correctness check, not a statistical accuracy metric.

    Args:
        frame_output: The Phase 2C source frame output.
        summary: The scene carbon summary built from it.

    Returns:
        True if every check passed; False otherwise (details are logged).
    """
    all_checks_passed = True

    expected_total_objects = len(summary.object_records) + len(summary.unmapped_class_ids)
    if expected_total_objects != frame_output.object_count:
        LOGGER.error(
            "Carbon summary mismatch: %d enriched + %d unmapped = %d, "
            "expected %d source objects.",
            len(summary.object_records),
            len(summary.unmapped_class_ids),
            expected_total_objects,
            frame_output.object_count,
        )
        all_checks_passed = False

    if summary.total_object_carbon_footprint_kg_co2e < 0.0:
        LOGGER.error("Negative total object carbon footprint in summary.")
        all_checks_passed = False

    if summary.total_estimated_avoided_emissions_kg_co2e < 0.0:
        LOGGER.error("Negative total estimated avoided emissions in summary.")
        all_checks_passed = False

    for object_record in summary.object_records:
        if object_record.object_carbon_footprint_kg_co2e < 0.0:
            LOGGER.error(
                "Negative object carbon footprint for class '%s'.",
                object_record.class_name,
            )
            all_checks_passed = False

    return all_checks_passed


# ======================================================================
# 11. INFERENCE FUNCTIONS
# ======================================================================

def attach_uncertainty_information(
    standardized_objects: List[StandardizedObjectRecord],
    reliability_report: Optional[ReliabilityReport],
    iou_match_threshold: float,
) -> Dict[int, Tuple[str, float]]:
    """
    Match Phase 2C standardized objects to Phase 4 per-object uncertainty
    assessments by class and bounding box IoU. The two come from
    independent inference passes and are not guaranteed to align 1:1, so
    matching (rather than positional alignment) is required.

    Args:
        standardized_objects: Phase 2C objects to match against.
        reliability_report: Phase 4 reliability report, or None if
            uncertainty analysis was not run for this image.
        iou_match_threshold: Minimum IoU required for a match.

    Returns:
        A mapping from `standardized_objects` list index to
        (trust_indicator_value, uncertainty_score). Objects with no
        adequate match, or when `reliability_report` is None, are simply
        absent from the mapping.
    """
    matches: Dict[int, Tuple[str, float]] = {}
    if reliability_report is None:
        return matches

    used_uncertainty_indices: set = set()

    for object_index, standardized_object in enumerate(standardized_objects):
        best_iou = 0.0
        best_uncertainty_index: Optional[int] = None

        for uncertainty_index, object_uncertainty in enumerate(
            reliability_report.per_object_uncertainty
        ):
            if uncertainty_index in used_uncertainty_indices:
                continue
            if object_uncertainty.class_id != standardized_object.class_id:
                continue

            iou = compute_bounding_box_iou(
                standardized_object.bounding_box_xyxy,
                object_uncertainty.reference_object.bounding_box_xyxy,
            )
            if iou > best_iou:
                best_iou = iou
                best_uncertainty_index = uncertainty_index

        if best_uncertainty_index is not None and best_iou >= iou_match_threshold:
            matched_uncertainty = reliability_report.per_object_uncertainty[
                best_uncertainty_index
            ]
            matches[object_index] = (
                matched_uncertainty.trust_indicator.value,
                matched_uncertainty.uncertainty_score,
            )
            used_uncertainty_indices.add(best_uncertainty_index)

    return matches


class CarbonComputationEngine:
    """
    Computes object-level carbon metrics from MWKB records.

    Methodology note: object-level mass uses the MWKB's typical
    `unit_weight_kg` for the detected class, not a measured weight of the
    specific detected instance -- 2D image detections carry no real-world
    scale or depth reference.
    """

    def __init__(self, class_mapper: MWKBClassMapper) -> None:
        """
        Args:
            class_mapper: The MWKB class mapper to look up records from.
        """
        self._class_mapper = class_mapper

    def enrich_object(
        self,
        source_object: StandardizedObjectRecord,
        trust_indicator: Optional[str] = None,
        uncertainty_score: Optional[float] = None,
    ) -> Optional[CarbonEnrichedObjectRecord]:
        """
        Enrich a single detected object with MWKB carbon and
        sustainability metadata.

        Args:
            source_object: The Phase 2C standardized object record.
            trust_indicator: Optional Phase 4 trust indicator value.
            uncertainty_score: Optional Phase 4 uncertainty score.

        Returns:
            A `CarbonEnrichedObjectRecord`, or None if the object's class
            has no corresponding MWKB record (the object is excluded from
            carbon accounting, not given a fabricated default).
        """
        mwkb_record = self._class_mapper.get_record(source_object.class_id)
        if mwkb_record is None:
            LOGGER.warning(
                "No MWKB record found for class_id=%d ('%s'); excluding "
                "this object from carbon accounting.",
                source_object.class_id,
                source_object.class_name,
            )
            return None

        object_carbon_footprint = (
            mwkb_record.unit_weight_kg * mwkb_record.carbon_factor_kg_co2e_per_kg
        )
        estimated_avoided_emissions = (
            mwkb_record.unit_weight_kg * mwkb_record.carbon_credit_factor_kg_co2e_per_kg
        )

        hazard_classification_conflict = self._detect_hazard_classification_conflict(
            source_object, mwkb_record
        )

        return CarbonEnrichedObjectRecord(
            source_object=source_object,
            mwkb_record=mwkb_record,
            object_carbon_footprint_kg_co2e=object_carbon_footprint,
            estimated_avoided_emissions_kg_co2e=estimated_avoided_emissions,
            hazard_classification_conflict=hazard_classification_conflict,
            trust_indicator=trust_indicator,
            uncertainty_score=uncertainty_score,
        )

    @staticmethod
    def _detect_hazard_classification_conflict(
        source_object: StandardizedObjectRecord, mwkb_record: MWKBRecord
    ) -> bool:
        """
        Flag disagreement between the MWKB's hazard category and Phase
        2B's WHO hazard category for the same object. Both values always
        remain available on the returned record; this flag exists purely
        for downstream visibility. See this module's docstring.
        """
        phase2b_token = normalize_hazard_category_token(source_object.who_hazard_category)
        mwkb_token = normalize_hazard_category_token(mwkb_record.hazard_category)
        return phase2b_token != mwkb_token


class SustainabilityAnalyticsEngine:
    """Computes waste composition and sustainability statistics for a set
    of carbon-enriched object records."""

    @staticmethod
    def compute_statistics(
        object_records: List[CarbonEnrichedObjectRecord],
    ) -> WasteCompositionStatistics:
        """
        Compute sustainability analytics for a scene.

        Args:
            object_records: Carbon-enriched object records to summarize.

        Returns:
            A `WasteCompositionStatistics` instance.
        """
        total_object_count = len(object_records)
        total_mass_kg = sum(
            record.mwkb_record.unit_weight_kg for record in object_records
        )

        material_distribution = Counter(
            record.mwkb_record.primary_material for record in object_records
        )
        hazard_category_distribution = Counter(
            record.mwkb_record.hazard_category for record in object_records
        )
        regulatory_category_distribution = Counter(
            record.mwkb_record.regulatory_category for record in object_records
        )

        if total_mass_kg > 0.0:
            average_recycling_rate_percent = (
                sum(
                    record.mwkb_record.unit_weight_kg
                    * record.mwkb_record.recycling_rate_percent
                    for record in object_records
                )
                / total_mass_kg
            )
        else:
            average_recycling_rate_percent = 0.0

        energy_recoverable_records = [
            record for record in object_records if record.mwkb_record.energy_recovery_potential
        ]
        energy_recoverable_mass_kg = sum(
            record.mwkb_record.unit_weight_kg for record in energy_recoverable_records
        )
        gross_calorific_content_mj = sum(
            record.mwkb_record.unit_weight_kg * record.mwkb_record.calorific_value_mj_per_kg
            for record in energy_recoverable_records
        )

        total_disposal_cost = sum(
            record.mwkb_record.unit_weight_kg * record.mwkb_record.disposal_cost_per_kg
            for record in object_records
        )

        return WasteCompositionStatistics(
            total_object_count=total_object_count,
            total_mass_kg=total_mass_kg,
            material_distribution=dict(material_distribution),
            mwkb_hazard_category_distribution=dict(hazard_category_distribution),
            average_recycling_rate_percent=average_recycling_rate_percent,
            gross_calorific_content_mj=gross_calorific_content_mj,
            energy_recoverable_mass_kg=energy_recoverable_mass_kg,
            total_disposal_cost=total_disposal_cost,
            regulatory_category_distribution=dict(regulatory_category_distribution),
        )


# ======================================================================
# 12. VISUALIZATION FUNCTIONS
# ======================================================================

class CarbonVisualizer:
    """Draws per-object carbon footprint labels onto an image."""

    def draw(self, image: np.ndarray, summary: SceneCarbonSummary) -> np.ndarray:
        """
        Render every enriched object's carbon footprint onto a copy of
        the original image.

        Args:
            image: Original (H, W, 3) RGB image.
            summary: The scene carbon summary to visualize.

        Returns:
            An annotated copy of the input image.
        """
        annotated_image = image.copy()

        for object_record in summary.object_records:
            x_min, y_min, x_max, y_max = [
                int(round(value))
                for value in object_record.source_object.bounding_box_xyxy
            ]
            color = (0, 200, 0) if not object_record.hazard_classification_conflict else (0, 0, 255)

            cv2.rectangle(
                annotated_image, (x_min, y_min), (x_max, y_max), color, thickness=2
            )
            label_text = (
                f"{object_record.class_name} "
                f"{object_record.object_carbon_footprint_kg_co2e:.3f} kgCO2e"
            )
            cv2.putText(
                annotated_image, label_text, (x_min, max(y_min - 8, 0)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, thickness=1,
            )

        return annotated_image


class CarbonSummaryPrinter:
    """Renders a `SceneCarbonSummary` as readable console output."""

    def __init__(self, use_rich: bool = True) -> None:
        """
        Args:
            use_rich: Whether to use the `rich` library for formatted
                tables. Falls back to plain logging if unavailable.
        """
        self._use_rich = use_rich and RICH_AVAILABLE
        self._console = Console() if self._use_rich else None

    def print_summary(self, summary: SceneCarbonSummary) -> None:
        """
        Print a scene carbon summary.

        Args:
            summary: The scene carbon summary to display.
        """
        conflict_count = sum(
            1 for record in summary.object_records if record.hazard_classification_conflict
        )

        if not self._use_rich:
            LOGGER.info(
                "Carbon summary for '%s': objects=%d unmapped=%d "
                "total_footprint=%.3f kgCO2e total_avoided=%.3f kgCO2e "
                "hazard_conflicts=%d",
                summary.image_path,
                len(summary.object_records),
                len(summary.unmapped_class_ids),
                summary.total_object_carbon_footprint_kg_co2e,
                summary.total_estimated_avoided_emissions_kg_co2e,
                conflict_count,
            )
            return

        overview_table = Table(title=f"Carbon Summary: {summary.image_path}")
        overview_table.add_column("Metric")
        overview_table.add_column("Value", justify="right")
        overview_table.add_row("Objects Enriched", str(len(summary.object_records)))
        overview_table.add_row("Objects Unmapped", str(len(summary.unmapped_class_ids)))
        overview_table.add_row(
            "Total Carbon Footprint (kg CO2e)",
            f"{summary.total_object_carbon_footprint_kg_co2e:.3f}",
        )
        overview_table.add_row(
            "Total Estimated Avoided Emissions (kg CO2e)",
            f"{summary.total_estimated_avoided_emissions_kg_co2e:.3f}",
        )
        overview_table.add_row("Hazard Classification Conflicts", str(conflict_count))
        overview_table.add_row(
            "Total Mass (kg)", f"{summary.waste_composition.total_mass_kg:.3f}"
        )
        overview_table.add_row(
            "Mass-Weighted Avg. Recycling Rate (%)",
            f"{summary.waste_composition.average_recycling_rate_percent:.1f}",
        )
        overview_table.add_row(
            "Total Disposal Cost", f"{summary.waste_composition.total_disposal_cost:.2f}"
        )
        self._console.print(overview_table)

        if summary.unmapped_class_ids:
            self._console.print(
                f"[bold yellow]Unmapped class IDs (excluded from carbon "
                f"accounting):[/bold yellow] {summary.unmapped_class_ids}"
            )


# ======================================================================
# 13. CHECKPOINT FUNCTIONS
# ======================================================================
# For this phase, "checkpoint" is repurposed as durable export of carbon
# summary data (JSON and a per-object CSV ledger), since there is no
# trainable model state to persist.
# ======================================================================

class CarbonReportExporter:
    """Exports `SceneCarbonSummary` objects for Phase 6 and reporting."""

    @staticmethod
    def to_serializable_dict(summary: SceneCarbonSummary) -> Dict[str, Any]:
        """
        Convert a `SceneCarbonSummary` into a JSON-serializable dict.

        Args:
            summary: The scene carbon summary to convert.

        Returns:
            A nested dictionary representation.
        """
        return {
            "image_path": str(summary.image_path) if summary.image_path else None,
            "mwkb_source_path": str(summary.mwkb_source_path),
            "associated_scene_risk_level": summary.associated_scene_risk_level,
            "knowledge_base_version": summary.knowledge_base_version,
            "total_object_carbon_footprint_kg_co2e": summary.total_object_carbon_footprint_kg_co2e,
            "total_estimated_avoided_emissions_kg_co2e": summary.total_estimated_avoided_emissions_kg_co2e,
            "unmapped_class_ids": summary.unmapped_class_ids,
            "waste_composition": {
                "total_object_count": summary.waste_composition.total_object_count,
                "total_mass_kg": summary.waste_composition.total_mass_kg,
                "material_distribution": summary.waste_composition.material_distribution,
                "mwkb_hazard_category_distribution": summary.waste_composition.mwkb_hazard_category_distribution,
                "average_recycling_rate_percent": summary.waste_composition.average_recycling_rate_percent,
                "gross_calorific_content_mj": summary.waste_composition.gross_calorific_content_mj,
                "energy_recoverable_mass_kg": summary.waste_composition.energy_recoverable_mass_kg,
                "total_disposal_cost": summary.waste_composition.total_disposal_cost,
                "regulatory_category_distribution": summary.waste_composition.regulatory_category_distribution,
            },
            "object_records": [
                {
                    "class_id": record.class_id,
                    "class_name": record.class_name,
                    "detection_confidence": record.source_object.detection_confidence,
                    "bounding_box_xyxy": list(record.source_object.bounding_box_xyxy),
                    "phase2b_hazard_category": record.source_object.who_hazard_category,
                    "phase2b_hazard_severity": record.source_object.hazard_severity,
                    "mwkb_hazard_category": record.mwkb_record.hazard_category,
                    "mwkb_hazard_level": record.mwkb_record.hazard_level,
                    "hazard_classification_conflict": record.hazard_classification_conflict,
                    "primary_material": record.mwkb_record.primary_material,
                    "secondary_material": record.mwkb_record.secondary_material,
                    "unit_weight_kg": record.mwkb_record.unit_weight_kg,
                    "object_carbon_footprint_kg_co2e": record.object_carbon_footprint_kg_co2e,
                    "estimated_avoided_emissions_kg_co2e": record.estimated_avoided_emissions_kg_co2e,
                    "carbon_factor_source": record.mwkb_record.carbon_factor_source,
                    "recycling_rate_percent": record.mwkb_record.recycling_rate_percent,
                    "preferred_treatment": record.mwkb_record.preferred_treatment,
                    "disposal_pathway": record.mwkb_record.disposal_pathway,
                    "disposal_cost_per_kg": record.mwkb_record.disposal_cost_per_kg,
                    "calorific_value_mj_per_kg": record.mwkb_record.calorific_value_mj_per_kg,
                    "energy_recovery_potential": record.mwkb_record.energy_recovery_potential,
                    "regulatory_category": record.mwkb_record.regulatory_category,
                    "data_confidence": record.mwkb_record.data_confidence,
                    "trust_indicator": record.trust_indicator,
                    "uncertainty_score": record.uncertainty_score,
                }
                for record in summary.object_records
            ],
        }

    @staticmethod
    def export_to_json(summaries: List[SceneCarbonSummary], output_path: Path) -> None:
        """
        Export multiple scene carbon summaries to a JSON file.

        Args:
            summaries: Scene carbon summaries to export.
            output_path: Destination file path.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        serializable_summaries = [
            CarbonReportExporter.to_serializable_dict(summary) for summary in summaries
        ]

        with output_path.open("w", encoding="utf-8") as file_handle:
            json.dump(serializable_summaries, file_handle, indent=2)

        LOGGER.info(
            "Exported %d scene carbon summary(ies) to '%s'.",
            len(summaries),
            output_path,
        )

    @staticmethod
    def export_object_ledger_to_csv(
        summaries: List[SceneCarbonSummary], output_path: Path
    ) -> None:
        """
        Export one row per enriched object, across all summaries, to a
        CSV ledger suited for spreadsheet or statistical analysis.

        Args:
            summaries: Scene carbon summaries to export.
            output_path: Destination file path.
        """
        import csv

        output_path.parent.mkdir(parents=True, exist_ok=True)
        field_names = [
            "image_path", "class_id", "class_name", "primary_material",
            "unit_weight_kg", "object_carbon_footprint_kg_co2e",
            "estimated_avoided_emissions_kg_co2e", "phase2b_hazard_category",
            "phase2b_hazard_severity", "mwkb_hazard_category", "mwkb_hazard_level",
            "hazard_classification_conflict", "recycling_rate_percent",
            "preferred_treatment", "disposal_pathway", "disposal_cost_per_kg",
            "regulatory_category", "data_confidence", "trust_indicator",
            "uncertainty_score",
        ]

        with output_path.open("w", newline="", encoding="utf-8") as file_handle:
            csv_writer = csv.DictWriter(file_handle, fieldnames=field_names)
            csv_writer.writeheader()

            for summary in summaries:
                image_path_string = str(summary.image_path) if summary.image_path else ""
                for record in summary.object_records:
                    csv_writer.writerow(
                        {
                            "image_path": image_path_string,
                            "class_id": record.class_id,
                            "class_name": record.class_name,
                            "primary_material": record.mwkb_record.primary_material,
                            "unit_weight_kg": record.mwkb_record.unit_weight_kg,
                            "object_carbon_footprint_kg_co2e": record.object_carbon_footprint_kg_co2e,
                            "estimated_avoided_emissions_kg_co2e": record.estimated_avoided_emissions_kg_co2e,
                            "phase2b_hazard_category": record.source_object.who_hazard_category,
                            "phase2b_hazard_severity": record.source_object.hazard_severity,
                            "mwkb_hazard_category": record.mwkb_record.hazard_category,
                            "mwkb_hazard_level": record.mwkb_record.hazard_level,
                            "hazard_classification_conflict": record.hazard_classification_conflict,
                            "recycling_rate_percent": record.mwkb_record.recycling_rate_percent,
                            "preferred_treatment": record.mwkb_record.preferred_treatment,
                            "disposal_pathway": record.mwkb_record.disposal_pathway,
                            "disposal_cost_per_kg": record.mwkb_record.disposal_cost_per_kg,
                            "regulatory_category": record.mwkb_record.regulatory_category,
                            "data_confidence": record.mwkb_record.data_confidence,
                            "trust_indicator": record.trust_indicator,
                            "uncertainty_score": record.uncertainty_score,
                        }
                    )

        LOGGER.info("Exported object-level carbon ledger CSV to '%s'.", output_path)


# ======================================================================
# 14. PIPELINE CONTROLLER CLASS
# ======================================================================

class CarbonIntelligenceEngine:
    """
    Public entry point for Phase 5. Loads and validates the MWKB exactly
    once at construction time. Phase 6 (Circular Economy Decision
    Intelligence) should depend only on this class's output
    (`SceneCarbonSummary`) and must never reload or reprocess the MWKB
    spreadsheet itself.
    """

    def __init__(self, config: Optional[CarbonIntelligenceConfig] = None) -> None:
        """
        Args:
            config: Carbon intelligence configuration. Defaults are used
                if omitted.

        Raises:
            ImportError: If required dependencies are missing.
            ValueError: If the MWKB fails structural validation, or fails
                strict validation when `config.strict_validation` is True.
        """
        validate_carbon_intelligence_environment()
        self._config = config or CarbonIntelligenceConfig()

        self._mwkb_source_path = MWKBLocator.locate(self._config.mwkb_path_override)

        raw_dataframe = MWKBLoader.load_raw(self._mwkb_source_path)
        normalized_dataframe, normalized_placeholders = MWKBLoader.normalize(raw_dataframe)

        master_class_names = resolve_class_names_from_phase_one()

        self._validation_report = MWKBValidator().validate(
            normalized_dataframe, master_class_names, normalized_placeholders
        )

        if not self._validation_report.is_structurally_valid:
            raise ValueError(
                "MWKB failed structural validation and cannot be used "
                f"safely. See the validation report for details: "
                f"{self._validation_report}"
            )

        if self._config.strict_validation and (
            self._validation_report.invalid_numeric_cells
            or self._validation_report.out_of_range_cells
        ):
            raise ValueError(
                "MWKB failed strict validation (invalid or out-of-range "
                f"numeric values present) and strict_validation=True: "
                f"{self._validation_report}"
            )

        self._class_mapper = MWKBClassMapper(normalized_dataframe)
        self._computation_engine = CarbonComputationEngine(self._class_mapper)
        self._visualizer = CarbonVisualizer()
        self._summary_printer = CarbonSummaryPrinter()

    @property
    def validation_report(self) -> MWKBValidationReport:
        """The MWKB validation report produced at construction time."""
        return self._validation_report

    @property
    def mwkb_source_path(self) -> Path:
        """Path to the MWKB spreadsheet this engine loaded."""
        return self._mwkb_source_path

    @property
    def class_mapper(self) -> MWKBClassMapper:
        """The MWKB class mapper used by this engine."""
        return self._class_mapper

    def enrich_frame(
        self,
        frame_output: StandardizedFrameOutput,
        associated_scene_risk_level: Optional[str] = None,
        knowledge_base_version: Optional[str] = None,
        reliability_report: Optional[ReliabilityReport] = None,
    ) -> SceneCarbonSummary:
        """
        Enrich every object in a single image's standardized frame output
        with MWKB carbon and sustainability metadata.

        Args:
            frame_output: A Phase 2C standardized frame output.
            associated_scene_risk_level: Optional Phase 3C scene risk
                level, carried through for traceability.
            knowledge_base_version: Optional Phase 2B pass-through for
                traceability.
            reliability_report: Optional Phase 4 reliability report for
                the same image, used to attach trust/uncertainty per
                object where a confident match exists.

        Returns:
            A `SceneCarbonSummary`.
        """
        uncertainty_matches = attach_uncertainty_information(
            frame_output.objects,
            reliability_report,
            self._config.uncertainty_iou_match_threshold,
        )

        object_records: List[CarbonEnrichedObjectRecord] = []
        unmapped_class_ids: List[int] = []

        for object_index, source_object in enumerate(
            tqdm(
                frame_output.objects,
                desc="Enriching objects with MWKB carbon data",
                leave=False,
            )
        ):
            trust_indicator, uncertainty_score = uncertainty_matches.get(
                object_index, (None, None)
            )
            enriched_record = self._computation_engine.enrich_object(
                source_object, trust_indicator, uncertainty_score
            )
            if enriched_record is None:
                unmapped_class_ids.append(source_object.class_id)
                continue
            object_records.append(enriched_record)

        total_footprint = sum(
            record.object_carbon_footprint_kg_co2e for record in object_records
        )
        total_avoided_emissions = sum(
            record.estimated_avoided_emissions_kg_co2e for record in object_records
        )
        waste_composition = SustainabilityAnalyticsEngine.compute_statistics(object_records)

        return SceneCarbonSummary(
            image_path=frame_output.image_path,
            object_records=object_records,
            unmapped_class_ids=unmapped_class_ids,
            total_object_carbon_footprint_kg_co2e=total_footprint,
            total_estimated_avoided_emissions_kg_co2e=total_avoided_emissions,
            waste_composition=waste_composition,
            associated_scene_risk_level=associated_scene_risk_level,
            knowledge_base_version=knowledge_base_version,
            mwkb_source_path=self._mwkb_source_path,
        )

    def enrich_batch(
        self, frame_outputs: List[StandardizedFrameOutput]
    ) -> List[SceneCarbonSummary]:
        """
        Enrich multiple images' standardized frame outputs.

        Args:
            frame_outputs: Phase 2C standardized frame outputs.

        Returns:
            A list of `SceneCarbonSummary`, in the same order.
        """
        return [
            self.enrich_frame(frame_output)
            for frame_output in tqdm(frame_outputs, desc="Running carbon intelligence engine")
        ]

    def print_summary(self, summary: SceneCarbonSummary) -> None:
        """
        Print a scene carbon summary.

        Args:
            summary: The scene carbon summary to display.
        """
        self._summary_printer.print_summary(summary)

    def visualize(self, image: np.ndarray, summary: SceneCarbonSummary) -> np.ndarray:
        """
        Produce an annotated copy of an image showing per-object carbon
        footprints.

        Args:
            image: Original (H, W, 3) RGB image.
            summary: The scene carbon summary to visualize.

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
        description="Phase 5 - Carbon Intelligence Engine for EcoHazNet."
    )
    parser.add_argument("--image", type=Path, default=None, help="Path to a single image.")
    parser.add_argument("--folder", type=Path, default=None, help="Path to a folder of images.")
    parser.add_argument(
        "--weights", type=Path, default=None,
        help="Path to a fine-tuned Phase 2A checkpoint.",
    )
    parser.add_argument(
        "--mwkb-path", type=Path, default=None,
        help="Explicit path to the MWKB spreadsheet, overriding automatic detection.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("ecohaznet_outputs"),
        help="Directory that the carbon summary JSON/CSV exports are written to.",
    )
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


def main() -> None:
    """
    Standalone entry point: run Phases 2A-3C on a single image or a
    folder of images, enrich the results with MWKB carbon data, print
    summaries, and export the carbon summary JSON and object ledger CSV.
    """
    arguments = parse_command_line_arguments()
    configure_logging(arguments.log_level)

    LOGGER.info("Starting Phase 5 carbon intelligence engine.")

    if arguments.image is None and arguments.folder is None:
        LOGGER.error("Provide either --image or --folder to run the pipeline.")
        sys.exit(1)

    try:
        # Imported here, not at module scope, since Phase 5's core
        # responsibility (MWKB loading/validation/carbon computation)
        # does not itself depend on Phases 2A-3C -- only this CLI
        # demonstration entry point chains the full pipeline together.
        from perception_engine import ModelConfig, PerceptionConfig, PerceptionEngine
        from hazard_prediction import HazardPredictionBranch
        from prediction_output_pipeline import OutputPipelineConfig, PredictionOutputPipeline
        from spatial_relationship_analysis import SpatialRelationshipAnalysisEngine
        from contamination_modeling import ContaminationModelingEngine
        from scene_risk_assessment import SceneRiskAssessmentEngine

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

        carbon_config = CarbonIntelligenceConfig(mwkb_path_override=arguments.mwkb_path)
        carbon_engine = CarbonIntelligenceEngine(carbon_config)

        LOGGER.info(
            "MWKB loaded from '%s' (%d classes mapped).",
            carbon_engine.mwkb_source_path,
            len(carbon_engine.class_mapper.known_class_ids),
        )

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

        carbon_summaries: List[SceneCarbonSummary] = []
        for frame_output, risk_assessment in zip(frame_outputs, risk_assessments):
            summary = carbon_engine.enrich_frame(
                frame_output,
                associated_scene_risk_level=risk_assessment.scene_risk_level.value,
                knowledge_base_version=risk_assessment.knowledge_base_version,
            )
            if not verify_scene_carbon_summary_integrity(frame_output, summary):
                LOGGER.warning(
                    "Carbon summary integrity check failed for '%s'.",
                    summary.image_path,
                )
            carbon_engine.print_summary(summary)
            carbon_summaries.append(summary)

        CarbonReportExporter.export_to_json(
            carbon_summaries, arguments.output_dir / DEFAULT_CARBON_JSON_FILENAME
        )
        CarbonReportExporter.export_object_ledger_to_csv(
            carbon_summaries, arguments.output_dir / DEFAULT_CARBON_CSV_FILENAME
        )

        LOGGER.info("Phase 5 carbon intelligence engine completed successfully.")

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
            "Unexpected error during carbon intelligence processing: %s", error
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
