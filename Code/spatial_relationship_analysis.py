"""
spatial_relationship_analysis.py

Phase 3A — Spatial Relationship Analysis
EcoHazNet: A YOLO-Based Intelligent Framework for Medical Waste Segmentation,
Hazard Assessment, Carbon Credit Estimation, and Sustainable Recycling
Decision Support.

Purpose
-------
This module transforms Phase 2C's per-image `StandardizedFrameOutput` into
a spatial scene graph describing how detected medical waste objects relate
to one another in physical space:

    1. Object localization (precise centroid/normalized-center, already
       computed by Phase 2C, plus a coarse 3x3 grid region label).
    2. Pairwise distance computation (pixel-space and scale-invariant
       normalized-space).
    3. Overlap analysis via bounding box IoU.
    4. Neighborhood detection (adjacency/nearby thresholds, k-nearest).
    5. Interaction graph generation (nodes + relationship edges).
    6. Scene graph construction (`SpatialSceneGraph`), the standardized
       output Phase 3B (Contamination Modeling) consumes next.

Scope Boundary
--------------
This module computes spatial STRUCTURE only. It does not compute
contamination scores or risk levels -- those are Phase 3B and Phase 3C's
responsibilities, per the EcoHazNet Development Constitution. Hazard
category/severity are exposed as read-only pass-through data for Phase 3B's
convenience, but are never interpreted here.

No Modifications to Prior Phases
----------------------------------
`dataset_verification.py`, `perception_engine.py`, `hazard_prediction.py`,
and `prediction_output_pipeline.py` are unchanged. This module only
imports and composes `prediction_output_pipeline.py`'s public interface.

Dependency Note
-----------------
This module imports from `prediction_output_pipeline.py` (Phase 2C) and,
transitively, every earlier phase. All files must sit in the same directory.

Usage
-----
Standalone:
    python spatial_relationship_analysis.py --image path/to/image.jpg
    python spatial_relationship_analysis.py --folder path/to/images/ --output-dir runs/

As a library (used by Phase 3B):
    from spatial_relationship_analysis import SpatialRelationshipAnalysisEngine

    engine = SpatialRelationshipAnalysisEngine()
    scene_graph = engine.analyze(frame_output)
"""

# ======================================================================
# 1. IMPORTS
# ======================================================================

from __future__ import annotations

# --- Python Standard Library ---
import argparse
import json
import logging
import math
import sys
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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

# --- Project Imports (Phase 1 through Phase 2C) ---
from dataset_verification import configure_logging
from perception_engine import ModelConfig, PerceptionConfig, PerceptionEngine, resolve_class_names_from_phase_one
from hazard_prediction import HazardPredictionBranch
from prediction_output_pipeline import (
    OutputPipelineConfig,
    PredictionOutputPipeline,
    StandardizedFrameOutput,
    StandardizedObjectRecord,
)


# ======================================================================
# 2. GLOBAL CONSTANTS
# ======================================================================

# Module-level logger.
LOGGER: logging.Logger = logging.getLogger("spatial_relationship_analysis")

# Default filename for scene graph JSON export.
DEFAULT_SCENE_GRAPH_JSON_FILENAME: str = "scene_graphs.json"


class GridRegion(str, Enum):
    """Coarse 3x3 grid position label for an object's normalized center."""

    TOP_LEFT = "Top-Left"
    TOP_CENTER = "Top-Center"
    TOP_RIGHT = "Top-Right"
    MIDDLE_LEFT = "Middle-Left"
    CENTER = "Center"
    MIDDLE_RIGHT = "Middle-Right"
    BOTTOM_LEFT = "Bottom-Left"
    BOTTOM_CENTER = "Bottom-Center"
    BOTTOM_RIGHT = "Bottom-Right"


# Row-major grid of regions used by `assign_grid_region()`.
_GRID_REGION_LAYOUT: Tuple[Tuple[GridRegion, GridRegion, GridRegion], ...] = (
    (GridRegion.TOP_LEFT, GridRegion.TOP_CENTER, GridRegion.TOP_RIGHT),
    (GridRegion.MIDDLE_LEFT, GridRegion.CENTER, GridRegion.MIDDLE_RIGHT),
    (GridRegion.BOTTOM_LEFT, GridRegion.BOTTOM_CENTER, GridRegion.BOTTOM_RIGHT),
)


class RelationshipType(str, Enum):
    """Classification of a spatial relationship between two objects."""

    OVERLAPPING = "Overlapping"
    ADJACENT = "Adjacent"
    NEARBY = "Nearby"


# Color palette for the debug scene graph visualizer, keyed by relationship
# type, kept local to this module since it visualizes a concept (graph
# edges) that no prior phase draws.
RELATIONSHIP_DISPLAY_COLORS: Dict[str, Tuple[int, int, int]] = {
    RelationshipType.OVERLAPPING.value: (0, 0, 255),
    RelationshipType.ADJACENT.value: (0, 165, 255),
    RelationshipType.NEARBY.value: (0, 200, 0),
}


# ======================================================================
# 3. CONFIGURATION
# ======================================================================

@dataclass(frozen=True)
class SpatialAnalysisConfig:
    """
    Configuration for spatial relationship analysis.

    Attributes:
        adjacency_distance_threshold_normalized: Objects whose normalized
            center-to-center distance is at or below this value (and do
            not overlap) are classified as `ADJACENT`.
        neighborhood_distance_threshold_normalized: Objects whose
            normalized distance is at or below this value (but above the
            adjacency threshold) are classified as `NEARBY`. Objects
            farther apart than this receive no edge.
        overlap_iou_threshold: Minimum bounding box IoU for a pair to be
            classified as `OVERLAPPING`, regardless of distance.
    """

    adjacency_distance_threshold_normalized: float = 0.05
    neighborhood_distance_threshold_normalized: float = 0.20
    overlap_iou_threshold: float = 0.0


# ----------------------------------------------------------------------
# Output Contract Dataclasses
# ----------------------------------------------------------------------
# These are the objects Phase 3B must depend on.
# ----------------------------------------------------------------------

@dataclass
class SceneGraphNode:
    """
    A single scene graph node, composing a Phase 2C
    `StandardizedObjectRecord` with node-level spatial metadata.

    Attributes:
        node_id: Index of this object within its image (0-based).
        object_record: The underlying Phase 2C standardized object record.
        grid_region: Coarse 3x3 grid position label.
    """

    node_id: int
    object_record: StandardizedObjectRecord
    grid_region: GridRegion

    @property
    def class_id(self) -> int:
        """Pass-through to the underlying object's class ID."""
        return self.object_record.class_id

    @property
    def class_name(self) -> str:
        """Pass-through to the underlying object's class name."""
        return self.object_record.class_name

    @property
    def who_hazard_category(self) -> str:
        """Pass-through to the underlying object's WHO hazard category."""
        return self.object_record.who_hazard_category

    @property
    def hazard_severity(self) -> str:
        """Pass-through to the underlying object's hazard severity."""
        return self.object_record.hazard_severity

    @property
    def centroid_xy(self) -> Tuple[float, float]:
        """Pass-through to the underlying object's pixel-space centroid."""
        return self.object_record.bounding_box_centroid_xy

    @property
    def normalized_center_xy(self) -> Tuple[float, float]:
        """Pass-through to the underlying object's normalized center."""
        return self.object_record.bounding_box_normalized_center_xy


@dataclass
class SpatialRelationshipEdge:
    """
    A single spatial relationship between two scene graph nodes.

    Attributes:
        source_node_id: The lower-indexed node in this relationship.
        target_node_id: The higher-indexed node in this relationship.
        relationship_type: The classified relationship type.
        euclidean_distance_pixels: Pixel-space centroid-to-centroid distance.
        normalized_distance: Scale-invariant centroid-to-centroid distance.
        intersection_over_union: Bounding box IoU between the two objects.
    """

    source_node_id: int
    target_node_id: int
    relationship_type: RelationshipType
    euclidean_distance_pixels: float
    normalized_distance: float
    intersection_over_union: float


@dataclass
class SpatialSceneGraph:
    """
    Phase 3A's standardized output for a single image: every detected
    object as a node, and every meaningful spatial relationship as an edge.

    Attributes:
        image_path: Source image path, if any.
        image_width: Original image width in pixels.
        image_height: Original image height in pixels.
        nodes: All scene graph nodes for this image.
        edges: All spatial relationship edges for this image.
        knowledge_base_version: Passed through from Phase 2C for
            end-to-end traceability.
    """

    image_path: Optional[Path]
    image_width: int
    image_height: int
    nodes: List[SceneGraphNode]
    edges: List[SpatialRelationshipEdge]
    knowledge_base_version: str

    def find_node(self, node_id: int) -> SceneGraphNode:
        """
        Retrieve a node by its ID.

        Args:
            node_id: The node ID to look up.

        Returns:
            The matching `SceneGraphNode`.

        Raises:
            KeyError: If no node with the given ID exists.
        """
        for node in self.nodes:
            if node.node_id == node_id:
                return node
        raise KeyError(f"No node with node_id={node_id} in this scene graph.")

    def get_neighbor_node_ids(self, node_id: int) -> List[int]:
        """
        Get all node IDs directly connected to a given node by an edge.

        Args:
            node_id: The node ID to find neighbors of.

        Returns:
            A sorted list of neighboring node IDs.
        """
        neighbor_ids = set()
        for edge in self.edges:
            if edge.source_node_id == node_id:
                neighbor_ids.add(edge.target_node_id)
            elif edge.target_node_id == node_id:
                neighbor_ids.add(edge.source_node_id)
        return sorted(neighbor_ids)

    def compute_node_degree(self, node_id: int) -> int:
        """
        Count how many edges connect to a given node.

        Args:
            node_id: The node ID to compute degree for.

        Returns:
            The node's degree (number of connected neighbors).
        """
        return len(self.get_neighbor_node_ids(node_id))

    def find_isolated_node_ids(self) -> List[int]:
        """
        Find every node with no edges at all.

        Returns:
            A sorted list of isolated node IDs.
        """
        connected_ids = set()
        for edge in self.edges:
            connected_ids.add(edge.source_node_id)
            connected_ids.add(edge.target_node_id)
        return sorted(
            node.node_id for node in self.nodes if node.node_id not in connected_ids
        )

    def find_k_nearest_neighbors(self, node_id: int, k: int) -> List[int]:
        """
        Find the k nearest other nodes to a given node by normalized
        distance, regardless of whether an edge was created for them.

        Args:
            node_id: The node ID to find neighbors of.
            k: Maximum number of neighbors to return.

        Returns:
            A list of up to `k` node IDs, nearest first.
        """
        target_node = self.find_node(node_id)
        distances: List[Tuple[float, int]] = []

        for node in self.nodes:
            if node.node_id == node_id:
                continue
            distance = compute_euclidean_distance(
                node.normalized_center_xy, target_node.normalized_center_xy
            )
            distances.append((distance, node.node_id))

        distances.sort(key=lambda pair: pair[0])
        return [neighbor_node_id for _, neighbor_node_id in distances[:k]]


# ======================================================================
# 4. LOGGER INITIALIZATION
# ======================================================================
# Logging configuration is reused from Phase 1 (`configure_logging`) via
# the existing Phase 2 import chain, not duplicated here. See `main()`.
# ======================================================================


# ======================================================================
# 5. UTILITY FUNCTIONS
# ======================================================================

def compute_euclidean_distance(
    point_a: Tuple[float, float], point_b: Tuple[float, float]
) -> float:
    """
    Compute the Euclidean distance between two 2D points.

    Args:
        point_a: (x, y) of the first point.
        point_b: (x, y) of the second point.

    Returns:
        The straight-line distance between the two points.
    """
    return math.hypot(point_a[0] - point_b[0], point_a[1] - point_b[1])


def compute_bounding_box_iou(
    box_a: Tuple[float, float, float, float],
    box_b: Tuple[float, float, float, float],
) -> float:
    """
    Compute the Intersection-over-Union (IoU) between two axis-aligned
    bounding boxes.

    Args:
        box_a: (x_min, y_min, x_max, y_max) of the first box.
        box_b: (x_min, y_min, x_max, y_max) of the second box.

    Returns:
        IoU in [0, 1]. Returns 0.0 if the boxes do not overlap or either
        box has zero area.
    """
    x_min_a, y_min_a, x_max_a, y_max_a = box_a
    x_min_b, y_min_b, x_max_b, y_max_b = box_b

    intersection_x_min = max(x_min_a, x_min_b)
    intersection_y_min = max(y_min_a, y_min_b)
    intersection_x_max = min(x_max_a, x_max_b)
    intersection_y_max = min(y_max_a, y_max_b)

    intersection_width = max(0.0, intersection_x_max - intersection_x_min)
    intersection_height = max(0.0, intersection_y_max - intersection_y_min)
    intersection_area = intersection_width * intersection_height

    area_a = max(0.0, x_max_a - x_min_a) * max(0.0, y_max_a - y_min_a)
    area_b = max(0.0, x_max_b - x_min_b) * max(0.0, y_max_b - y_min_b)
    union_area = area_a + area_b - intersection_area

    if union_area <= 0.0:
        return 0.0

    return intersection_area / union_area


def assign_grid_region(normalized_center_xy: Tuple[float, float]) -> GridRegion:
    """
    Assign a coarse 3x3 grid region label from a normalized center point.

    Args:
        normalized_center_xy: (x, y) normalized to [0, 1].

    Returns:
        The corresponding `GridRegion`.
    """
    normalized_x, normalized_y = normalized_center_xy
    column_index = min(int(normalized_x * 3), 2)
    row_index = min(int(normalized_y * 3), 2)
    return _GRID_REGION_LAYOUT[row_index][column_index]


def classify_relationship(
    intersection_over_union: float,
    normalized_distance: float,
    config: SpatialAnalysisConfig,
) -> Optional[RelationshipType]:
    """
    Classify the spatial relationship between two objects.

    Args:
        intersection_over_union: Bounding box IoU between the two objects.
        normalized_distance: Scale-invariant centroid distance.
        config: Thresholds to classify against.

    Returns:
        The classified `RelationshipType`, or None if the objects are too
        far apart to warrant a recorded relationship.
    """
    if intersection_over_union > config.overlap_iou_threshold:
        return RelationshipType.OVERLAPPING

    if normalized_distance <= config.adjacency_distance_threshold_normalized:
        return RelationshipType.ADJACENT

    if normalized_distance <= config.neighborhood_distance_threshold_normalized:
        return RelationshipType.NEARBY

    return None


# ======================================================================
# 6. DATASET PROCESSING
# ======================================================================
# Not applicable. Dataset ownership remains with Phase 1; this phase only
# transforms already-computed Phase 2C outputs.
# ======================================================================


# ======================================================================
# 7. CORE CLASSES
# ======================================================================

class SpatialSceneGraphBuilder:
    """
    Builds a `SpatialSceneGraph` from a Phase 2C `StandardizedFrameOutput`:
    object localization, pairwise distance/overlap computation, and
    relationship classification.
    """

    def __init__(self, config: Optional[SpatialAnalysisConfig] = None) -> None:
        """
        Args:
            config: Thresholds controlling relationship classification.
        """
        self._config = config or SpatialAnalysisConfig()

    def build_nodes(self, frame_output: StandardizedFrameOutput) -> List[SceneGraphNode]:
        """
        Build one scene graph node per detected object.

        Args:
            frame_output: A Phase 2C standardized frame output.

        Returns:
            A list of `SceneGraphNode`, ordered as in `frame_output.objects`.
        """
        return [
            SceneGraphNode(
                node_id=object_index,
                object_record=object_record,
                grid_region=assign_grid_region(
                    object_record.bounding_box_normalized_center_xy
                ),
            )
            for object_index, object_record in enumerate(frame_output.objects)
        ]

    def build_edges(self, nodes: List[SceneGraphNode]) -> List[SpatialRelationshipEdge]:
        """
        Compute every meaningful pairwise spatial relationship among a set
        of nodes.

        Args:
            nodes: Scene graph nodes to relate to one another.

        Returns:
            A list of `SpatialRelationshipEdge`, one per related pair.
        """
        edges: List[SpatialRelationshipEdge] = []

        for first_index in range(len(nodes)):
            for second_index in range(first_index + 1, len(nodes)):
                node_a = nodes[first_index]
                node_b = nodes[second_index]

                euclidean_distance = compute_euclidean_distance(
                    node_a.centroid_xy, node_b.centroid_xy
                )
                normalized_distance = compute_euclidean_distance(
                    node_a.normalized_center_xy, node_b.normalized_center_xy
                )
                intersection_over_union = compute_bounding_box_iou(
                    node_a.object_record.bounding_box_xyxy,
                    node_b.object_record.bounding_box_xyxy,
                )

                relationship_type = classify_relationship(
                    intersection_over_union, normalized_distance, self._config
                )
                if relationship_type is None:
                    continue

                edges.append(
                    SpatialRelationshipEdge(
                        source_node_id=node_a.node_id,
                        target_node_id=node_b.node_id,
                        relationship_type=relationship_type,
                        euclidean_distance_pixels=euclidean_distance,
                        normalized_distance=normalized_distance,
                        intersection_over_union=intersection_over_union,
                    )
                )

        return edges

    def build_scene_graph(self, frame_output: StandardizedFrameOutput) -> SpatialSceneGraph:
        """
        Build a complete scene graph for one image.

        Args:
            frame_output: A Phase 2C standardized frame output.

        Returns:
            A `SpatialSceneGraph`.
        """
        nodes = self.build_nodes(frame_output)
        edges = self.build_edges(nodes)

        return SpatialSceneGraph(
            image_path=frame_output.image_path,
            image_width=frame_output.image_width,
            image_height=frame_output.image_height,
            nodes=nodes,
            edges=edges,
            knowledge_base_version=frame_output.knowledge_base_version,
        )


# ======================================================================
# 8. TRAINING FUNCTIONS
# ======================================================================
# Not applicable. Spatial relationship analysis is deterministic geometry
# with no trainable component.
# ======================================================================


# ======================================================================
# 9. VALIDATION FUNCTIONS
# ======================================================================
# Not applicable for the same reason as Section 8.
# ======================================================================


# ======================================================================
# 10. TESTING FUNCTIONS
# ======================================================================

def verify_scene_graph_integrity(scene_graph: SpatialSceneGraph) -> bool:
    """
    Run deterministic self-checks confirming a scene graph is internally
    consistent. This is a pipeline correctness check, not a statistical
    accuracy metric.

    Args:
        scene_graph: The scene graph to verify.

    Returns:
        True if every check passed; False otherwise (details are logged).
    """
    all_checks_passed = True
    valid_node_ids = {node.node_id for node in scene_graph.nodes}

    for edge in scene_graph.edges:
        if edge.source_node_id == edge.target_node_id:
            LOGGER.error(
                "Scene graph integrity failure: self-loop edge on node %d.",
                edge.source_node_id,
            )
            all_checks_passed = False

        if edge.source_node_id not in valid_node_ids or edge.target_node_id not in valid_node_ids:
            LOGGER.error(
                "Scene graph integrity failure: edge references unknown "
                "node ID(s) (%d, %d).",
                edge.source_node_id,
                edge.target_node_id,
            )
            all_checks_passed = False

        if not (0.0 <= edge.intersection_over_union <= 1.0):
            LOGGER.error(
                "Scene graph integrity failure: IoU %.4f out of range for "
                "edge (%d, %d).",
                edge.intersection_over_union,
                edge.source_node_id,
                edge.target_node_id,
            )
            all_checks_passed = False

        if edge.euclidean_distance_pixels < 0.0 or edge.normalized_distance < 0.0:
            LOGGER.error(
                "Scene graph integrity failure: negative distance for "
                "edge (%d, %d).",
                edge.source_node_id,
                edge.target_node_id,
            )
            all_checks_passed = False

    return all_checks_passed


# ======================================================================
# 11. INFERENCE FUNCTIONS
# ======================================================================

class SceneGraphAnalytics:
    """
    Read-only structural analytics over a `SpatialSceneGraph`. Computes
    distributions and graph statistics only -- no contamination or risk
    interpretation, which remain Phase 3B/3C responsibilities.
    """

    @staticmethod
    def compute_region_distribution(scene_graph: SpatialSceneGraph) -> Counter:
        """
        Count how many objects fall into each grid region.

        Args:
            scene_graph: The scene graph to analyze.

        Returns:
            A `Counter` keyed by `GridRegion` value.
        """
        return Counter(node.grid_region.value for node in scene_graph.nodes)

    @staticmethod
    def compute_relationship_type_distribution(scene_graph: SpatialSceneGraph) -> Counter:
        """
        Count how many edges fall into each relationship type.

        Args:
            scene_graph: The scene graph to analyze.

        Returns:
            A `Counter` keyed by `RelationshipType` value.
        """
        return Counter(edge.relationship_type.value for edge in scene_graph.edges)

    @staticmethod
    def compute_average_node_degree(scene_graph: SpatialSceneGraph) -> float:
        """
        Compute the average number of edges per node.

        Args:
            scene_graph: The scene graph to analyze.

        Returns:
            The mean node degree, or 0.0 if the graph has no nodes.
        """
        if not scene_graph.nodes:
            return 0.0

        total_degree = sum(
            scene_graph.compute_node_degree(node.node_id) for node in scene_graph.nodes
        )
        return total_degree / len(scene_graph.nodes)


# ======================================================================
# 12. VISUALIZATION FUNCTIONS
# ======================================================================

class SceneGraphVisualizer:
    """Draws scene graph nodes and relationship edges onto an image, for
    debugging and reporting. This is new: no prior phase visualizes
    inter-object relationships."""

    def draw(self, image: np.ndarray, scene_graph: SpatialSceneGraph) -> np.ndarray:
        """
        Render every node (as a labeled point) and edge (as a colored
        line) in a scene graph onto a copy of the original image.

        Args:
            image: Original (H, W, 3) RGB image.
            scene_graph: The scene graph to visualize.

        Returns:
            An annotated copy of the input image.
        """
        annotated_image = image.copy()

        for edge in scene_graph.edges:
            source_point = tuple(
                int(round(value))
                for value in scene_graph.find_node(edge.source_node_id).centroid_xy
            )
            target_point = tuple(
                int(round(value))
                for value in scene_graph.find_node(edge.target_node_id).centroid_xy
            )
            color = RELATIONSHIP_DISPLAY_COLORS.get(
                edge.relationship_type.value, (255, 255, 255)
            )
            cv2.line(annotated_image, source_point, target_point, color, thickness=1)

        for node in scene_graph.nodes:
            center_point = tuple(int(round(value)) for value in node.centroid_xy)
            cv2.circle(annotated_image, center_point, radius=4, color=(255, 255, 0), thickness=-1)
            cv2.putText(
                annotated_image,
                str(node.node_id),
                (center_point[0] + 6, center_point[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 0),
                thickness=1,
            )

        return annotated_image


class SceneGraphSummaryPrinter:
    """Renders per-scene structural statistics as readable console output."""

    def __init__(self, use_rich: bool = True) -> None:
        """
        Args:
            use_rich: Whether to use the `rich` library for formatted
                tables. Falls back to plain logging if unavailable.
        """
        self._use_rich = use_rich and RICH_AVAILABLE
        self._console = Console() if self._use_rich else None

    def print_summary(self, scene_graph: SpatialSceneGraph) -> None:
        """
        Print structural statistics for one scene graph.

        Args:
            scene_graph: The scene graph to summarize.
        """
        relationship_distribution = SceneGraphAnalytics.compute_relationship_type_distribution(
            scene_graph
        )
        average_degree = SceneGraphAnalytics.compute_average_node_degree(scene_graph)
        isolated_node_ids = scene_graph.find_isolated_node_ids()

        if not self._use_rich:
            LOGGER.info(
                "Scene graph for '%s': nodes=%d edges=%d avg_degree=%.2f "
                "isolated_nodes=%d relationship_distribution=%s",
                scene_graph.image_path,
                len(scene_graph.nodes),
                len(scene_graph.edges),
                average_degree,
                len(isolated_node_ids),
                dict(relationship_distribution),
            )
            return

        table = Table(title=f"Scene Graph Summary: {scene_graph.image_path}")
        table.add_column("Metric")
        table.add_column("Value", justify="right")
        table.add_row("Nodes (Objects)", str(len(scene_graph.nodes)))
        table.add_row("Edges (Relationships)", str(len(scene_graph.edges)))
        table.add_row("Average Node Degree", f"{average_degree:.2f}")
        table.add_row("Isolated Objects", str(len(isolated_node_ids)))
        for relationship_name, count in relationship_distribution.most_common():
            table.add_row(f"  {relationship_name} Edges", str(count))
        self._console.print(table)


# ======================================================================
# 13. CHECKPOINT FUNCTIONS
# ======================================================================
# For this phase, "checkpoint" is repurposed as durable export of scene
# graph data (JSON), since there is no trainable model state to persist.
# ======================================================================

class SceneGraphExporter:
    """Exports `SpatialSceneGraph` objects for Phase 3B and reporting."""

    @staticmethod
    def to_serializable_dict(scene_graph: SpatialSceneGraph) -> Dict[str, object]:
        """
        Convert a `SpatialSceneGraph` into a JSON-serializable dict.

        Args:
            scene_graph: The scene graph to convert.

        Returns:
            A nested dictionary representation.
        """
        return {
            "image_path": str(scene_graph.image_path) if scene_graph.image_path else None,
            "image_width": scene_graph.image_width,
            "image_height": scene_graph.image_height,
            "knowledge_base_version": scene_graph.knowledge_base_version,
            "nodes": [
                {
                    "node_id": node.node_id,
                    "class_id": node.class_id,
                    "class_name": node.class_name,
                    "who_hazard_category": node.who_hazard_category,
                    "hazard_severity": node.hazard_severity,
                    "centroid_xy": list(node.centroid_xy),
                    "normalized_center_xy": list(node.normalized_center_xy),
                    "grid_region": node.grid_region.value,
                }
                for node in scene_graph.nodes
            ],
            "edges": [
                {
                    "source_node_id": edge.source_node_id,
                    "target_node_id": edge.target_node_id,
                    "relationship_type": edge.relationship_type.value,
                    "euclidean_distance_pixels": edge.euclidean_distance_pixels,
                    "normalized_distance": edge.normalized_distance,
                    "intersection_over_union": edge.intersection_over_union,
                }
                for edge in scene_graph.edges
            ],
        }

    @staticmethod
    def export_to_json(scene_graphs: List[SpatialSceneGraph], output_path: Path) -> None:
        """
        Export multiple scene graphs to a JSON file.

        Args:
            scene_graphs: Scene graphs to export.
            output_path: Destination file path.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        serializable_graphs = [
            SceneGraphExporter.to_serializable_dict(scene_graph)
            for scene_graph in scene_graphs
        ]

        with output_path.open("w", encoding="utf-8") as file_handle:
            json.dump(serializable_graphs, file_handle, indent=2)

        LOGGER.info(
            "Exported %d scene graph(s) to '%s'.", len(scene_graphs), output_path
        )


# ======================================================================
# 14. PIPELINE CONTROLLER CLASS
# ======================================================================

class SpatialRelationshipAnalysisEngine:
    """
    Public entry point for Phase 3A. Phase 3B (Contamination Modeling)
    should depend only on this class and the `SpatialSceneGraph` /
    `SceneGraphNode` / `SpatialRelationshipEdge` output contract.
    """

    def __init__(self, config: Optional[SpatialAnalysisConfig] = None) -> None:
        """
        Args:
            config: Thresholds controlling relationship classification.
        """
        self._builder = SpatialSceneGraphBuilder(config)
        self._visualizer = SceneGraphVisualizer()
        self._summary_printer = SceneGraphSummaryPrinter()

    def analyze(self, frame_output: StandardizedFrameOutput) -> SpatialSceneGraph:
        """
        Build a scene graph for a single image.

        Args:
            frame_output: A Phase 2C standardized frame output.

        Returns:
            A `SpatialSceneGraph`.
        """
        return self._builder.build_scene_graph(frame_output)

    def analyze_batch(
        self, frame_outputs: List[StandardizedFrameOutput]
    ) -> List[SpatialSceneGraph]:
        """
        Build scene graphs for multiple images.

        Args:
            frame_outputs: Phase 2C standardized frame outputs.

        Returns:
            A list of `SpatialSceneGraph`, in the same order.
        """
        return [
            self.analyze(frame_output)
            for frame_output in tqdm(frame_outputs, desc="Building scene graphs")
        ]

    def print_summary(self, scene_graph: SpatialSceneGraph) -> None:
        """
        Print structural statistics for one scene graph.

        Args:
            scene_graph: The scene graph to summarize.
        """
        self._summary_printer.print_summary(scene_graph)

    def visualize(self, image: np.ndarray, scene_graph: SpatialSceneGraph) -> np.ndarray:
        """
        Produce an annotated copy of an image showing scene graph nodes
        and edges.

        Args:
            image: Original (H, W, 3) RGB image.
            scene_graph: The scene graph to visualize.

        Returns:
            An annotated (H, W, 3) RGB image.
        """
        return self._visualizer.draw(image, scene_graph)


# ======================================================================
# 15. MAIN FUNCTION
# ======================================================================

def parse_command_line_arguments() -> argparse.Namespace:
    """Parse and return command-line arguments for standalone execution."""
    parser = argparse.ArgumentParser(
        description="Phase 3A - Spatial Relationship Analysis for EcoHazNet."
    )
    parser.add_argument("--image", type=Path, default=None, help="Path to a single image.")
    parser.add_argument("--folder", type=Path, default=None, help="Path to a folder of images.")
    parser.add_argument(
        "--weights", type=Path, default=None,
        help="Path to a fine-tuned Phase 2A checkpoint.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("ecohaznet_outputs"),
        help="Directory that the scene graph JSON export is written to.",
    )
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


def main() -> None:
    """
    Standalone entry point: run Phases 2A-2C on a single image or a
    folder of images, build scene graphs, print summaries, and export
    scene graph JSON.
    """
    arguments = parse_command_line_arguments()
    configure_logging(arguments.log_level)

    LOGGER.info("Starting Phase 3A spatial relationship analysis.")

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

        if arguments.image is not None:
            perception_results = [perception_engine.run_on_image(arguments.image)]
        else:
            perception_results = perception_engine.run_on_folder(arguments.folder)

        hazard_results = hazard_branch.assess_batch(perception_results)
        frame_outputs = output_pipeline.standardize_batch(hazard_results)
        scene_graphs = spatial_engine.analyze_batch(frame_outputs)

        for scene_graph in scene_graphs:
            if not verify_scene_graph_integrity(scene_graph):
                LOGGER.warning(
                    "Scene graph integrity check failed for '%s'.",
                    scene_graph.image_path,
                )
            spatial_engine.print_summary(scene_graph)

        SceneGraphExporter.export_to_json(
            scene_graphs, arguments.output_dir / DEFAULT_SCENE_GRAPH_JSON_FILENAME
        )

        LOGGER.info("Phase 3A spatial relationship analysis completed successfully.")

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
            "Unexpected error during spatial relationship analysis: %s", error
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
