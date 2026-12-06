"""Preflight checks that run before a training job is created."""

from typing import Any

from app.models.data import DataFile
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


def model_dataset_shape_error(model: ModelBasic, data_file: DataFile | None) -> str | None:
    """Return a message when a tabular model's input width does not match its dataset."""
    if data_file is None or getattr(data_file, "file_type", None) != "csv":
        return None
    if model.model_type == ProblemType.IMAGE_CLASSIFICATION:
        return None

    expected = _single_input_features(model.graph_ir)
    if expected is None:
        return None

    columns = data_file.columns
    target = model.target_field
    if not isinstance(columns, list) or not target or target not in columns:
        return None

    actual = len(columns) - 1
    if actual == expected:
        return None

    return (
        f"Model expects {expected} input features, but dataset '{data_file.file_name}' provides "
        f"{actual} feature columns after excluding target '{target}'."
    )
