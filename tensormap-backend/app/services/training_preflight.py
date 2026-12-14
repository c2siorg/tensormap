"""Preflight checks that run before a training job is created."""

from typing import Any

from app.models.ml import ModelBasic
from app.shared.enums import ProblemType


def _single_input_features(graph_ir: dict | None) -> int | None:
    if not isinstance(graph_ir, dict):
        return None
    nodes = graph_ir.get("nodes")
    if not isinstance(nodes, list):
        return None

    shapes: list[Any] = []
    for node in nodes:
        if not isinstance(node, dict):
            continue
        params = node.get("node_params")
        if isinstance(params, dict) and params.get("layer_type") == "input":
            shapes.append(params.get("shape"))

    if len(shapes) != 1:
        return None

    shape = shapes[0]
    if isinstance(shape, bool):
        return None
    if isinstance(shape, int) and shape > 0:
        return shape
    if isinstance(shape, list) and len(shape) == 1 and isinstance(shape[0], int) and shape[0] > 0:
        return shape[0]
    return None


def model_dataset_shape_error(model: ModelBasic, report: dict | None) -> str | None:
    """Return a message when a tabular model's input width does not match its dataset."""
    if not report or report.get("status") == "not_applicable":
        return None
    if model.model_type == ProblemType.IMAGE_CLASSIFICATION:
        return None

    expected = _single_input_features(model.graph_ir)
    if expected is None:
        return None

    # The quality check parsed the current CSV and already validated the target.
    columns = report.get("summary", {}).get("columns")
    target = model.target_field
    if not isinstance(columns, int) or not target:
        return None

    actual = columns - 1
    if actual == expected:
        return None

    return (
        f"Model expects {expected} input features, but the dataset provides "
        f"{actual} feature columns after excluding target '{target}'."
    )
