"""Preflight checks that run before a training job is created."""

from typing import Any

from sqlmodel import Session

from app.exceptions import AppException
from app.models.ml import ModelBasic
from app.services.dataset_quality import analyze_dataset_quality
from app.shared.enums import ProblemType


def _single_input_shape(graph_ir: dict | None) -> tuple[bool, int | None, Any] | None:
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
        return (False, None, shape)
    if isinstance(shape, int) and shape > 0:
        return (True, shape, shape)
    if isinstance(shape, list):
        if len(shape) == 1 and isinstance(shape[0], int) and shape[0] > 0:
            return (True, shape[0], shape)
        return (False, None, shape)
    return (False, None, shape)


def _graph_for_model(model: ModelBasic, session: Session | None) -> dict | None:
    if isinstance(model.graph_ir, dict):
        return model.graph_ir
    if session is None or model.id is None:
        return None
    try:
        from app.services.deep_learning import get_model_graph_ir

        graph = get_model_graph_ir(model.id, session)
        return graph.model_dump() if graph is not None else None
    except Exception:
        return None


def model_dataset_shape_error(
    model: ModelBasic,
    report: dict | None,
    session: Session | None = None,
) -> str | None:
    """Return a message when a tabular model's input shape does not match its dataset."""
    if not report or report.get("status") == "not_applicable":
        return None
    if model.model_type == ProblemType.IMAGE_CLASSIFICATION:
        return None

    result = _single_input_shape(_graph_for_model(model, session))
    if result is None:
        return None
    is_flat, expected, shape = result
    if not is_flat:
        return (
            f"Model expects a multi-dimensional input shape {shape!r}, but tabular CSV datasets "
            "provide a flat feature vector."
        )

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


def check_dataset_can_train(model: ModelBasic, session: Session) -> None:
    """Raise AppException when the model's dataset has a problem that blocks training."""
    body, status = analyze_dataset_quality(
        session,
        file_id=model.file_id,
        target_field=model.target_field,
        problem_type_id=model.model_type,
        training_split=model.training_split,
    )
    report = body.get("data")
    if status != 200 or not body.get("success"):
        raise AppException(status, body.get("message", "Could not analyze dataset quality."))
    if report and not report.get("can_train", True):
        blocking_messages = [issue["message"] for issue in report.get("issues", []) if issue.get("blocking")]
        message = "; ".join(blocking_messages) or "Resolve the blocking dataset quality issues before training."
        raise AppException(400, f"Dataset quality checks prevent training: {message}")

    shape_error = model_dataset_shape_error(model, report, session)
    if shape_error:
        raise AppException(400, shape_error)
