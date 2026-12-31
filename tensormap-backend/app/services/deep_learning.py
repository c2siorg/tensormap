import contextlib
import copy
import json
import math
import os
import re
import tempfile
import uuid as uuid_pkg
from collections import defaultdict, deque
from datetime import UTC, datetime
from importlib import import_module
from typing import Any

from flatten_json import flatten
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlmodel import Session, select

import app.shared.errors as errors
from app.models import DataFile, ModelBasic, ModelConfigs, TrainingJob
from app.services.code_generation import CodeGenerationError, generate_code
from app.services.model_generation import model_generation
from app.services.model_run import ModelRunError, model_run
from app.shared.constants import (
    CLASS_WEIGHT_MODE,
    CODE,
    DATASET,
    DL_MODEL,
    FILE_ID,
    FILE_TARGET,
    MODEL_EPOCHS,
    MODEL_GENERATION_LOCATION,
    MODEL_GENERATION_TYPE,
    MODEL_METRIC,
    MODEL_NAME,
    MODEL_OPTIMIZER,
    MODEL_TRAINING_SPLIT,
    PROBLEM_TYPE,
)
from app.shared.enums import (
    CLASSIFICATION_LOSSES,
    LossFunction,
    Optimizer,
    ProblemType,
    losses_for_problem_type,
)
from app.shared.logging_config import get_logger

logger = get_logger(__name__)
tf = None


def _resp(status_code: int, success: bool, message: str, data: Any = None) -> tuple:
    """Build a standard API response tuple of (body_dict, status_code)."""
    return {"success": success, "message": message, "data": data}, status_code


def _default_loss(problem_type_id: int) -> str:
    """Loss used when a training config does not name one (and for models saved before the field existed)."""
    if problem_type_id in (ProblemType.CLASSIFICATION, ProblemType.IMAGE_CLASSIFICATION):
        return LossFunction.SPARSE_CATEGORICAL_CROSSENTROPY.value
    return LossFunction.MEAN_SQUARED_ERROR.value


def _sanitize_model_name(name: str) -> str:
    """Validate a model name for safe use in file paths."""
    name = name.strip()
    if not name or not re.fullmatch(r"[A-Za-z0-9_\-]+", name):
        raise ValueError(f"Invalid model name: {name!r}. Only alphanumeric, hyphens, and underscores are allowed.")
    return name


# Maximum size (in bytes) for the serialised graph JSON stored in the DB.
_MAX_GRAPH_JSON_BYTES = 512 * 1024  # 512 KB


def _extract_graph(payload: dict) -> dict | None:
    """Extract the graph portion (nodes + edges) from a request payload.

    Both ``model_validate_service`` (which receives the full request body) and
    ``model_save_service`` (which receives only the ``model`` sub-object) call
    this helper so that ``graph_json`` always stores the same shape:
    ``{"nodes": [...], "edges": [...], "model_name": ...}``.
    """
    if payload is None:
        return None
    # If the payload wraps the graph under a "model" key, unwrap it.
    if "nodes" not in payload and "model" in payload and isinstance(payload["model"], dict):
        return payload["model"]
    return payload


def _blocking_ir_errors(graph_ir) -> list[str]:
    """Return IR-graph validation messages that should block model saving.

    Structural errors (cycles, edges to unknown nodes, invalid merge arity,
    missing input) are surfaced early with clear messages instead of being
    deferred to opaque Keras failures.
    """
    from app.ir.schema import validate_ir_graph

    errors = validate_ir_graph(graph_ir)
    return [e.message for e in errors]


def _validate_graph_size(graph: dict | None) -> str | None:
    """Return an error message if the serialised graph exceeds the size limit, else None."""
    if graph is None:
        return None
    raw = json.dumps(graph)
    size = len(raw.encode("utf-8"))
    if size > _MAX_GRAPH_JSON_BYTES:
        return f"Graph payload too large ({size} bytes > {_MAX_GRAPH_JSON_BYTES})"
    return None


def _build_model_summary(keras_model) -> dict:
    """Extract a structured architecture summary from a built Keras model."""
    layers = []
    for layer in keras_model.layers:
        try:
            output_shape = str(layer.output_shape)
        except AttributeError:
            output_shape = "unknown"
        layers.append(
            {
                "name": layer.name,
                "type": layer.__class__.__name__,
                "output_shape": output_shape,
                "param_count": int(layer.count_params()),
            }
        )

    total = int(keras_model.count_params())
    trainable = int(sum(w.numpy().size for w in keras_model.trainable_weights))
    return {
        "layers": layers,
        "total_params": total,
        "trainable_params": trainable,
        "non_trainable_params": total - trainable,
    }


def _get_tensorflow():
    """Import TensorFlow lazily so app startup does not hard-fail on ML deps."""
    global tf
    if tf is not None:
        return tf
    try:
        tf = import_module("tensorflow")
        return tf
    except Exception as exc:
        raise RuntimeError(
            "TensorFlow import failed. Install compatible tensorflow/protobuf versions for this runtime."
        ) from exc


def _persist_model_record_and_json(
    db: Session,
    model: ModelBasic,
    configs: list[ModelConfigs],
    model_name: str,
    model_generated: dict,
):
    """Write model JSON to a unique temp file, flush DB records, then atomically replace.

    Staging to a per-request temp file and flushing before ``os.replace`` ensures
    a concurrent duplicate insert hitting ``IntegrityError`` cleans up only its
    own temp file and never deletes the winning request's committed model JSON.
    """
    model_path = _validate_model_path(model_name)
    model_dir = os.path.dirname(model_path)
    tmp_path: str | None = None
    try:
        os.makedirs(model_dir, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=model_dir,
            prefix=f".{model_name}.",
            suffix=".json.tmp",
            delete=False,
            encoding="utf-8",
        ) as f:
            tmp_path = f.name
            f.write(json.dumps(model_generated) + "\n")
        logger.info("Model JSON staged to %s", tmp_path)
    except OSError:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                os.remove(tmp_path)
        logger.exception("Error writing model file")
        return _resp(400, False, "Model validated but failed to save")

    replaced = False
    try:
        db.add(model)
        db.flush()
        db.refresh(model)
        for cfg in configs:
            cfg.model_id = model.id
        db.add_all(configs)
        db.flush()
        os.replace(tmp_path, model_path)
        replaced = True
        db.commit()
    except IntegrityError as e:
        db.rollback()
        cleanup_target = model_path if replaced else tmp_path
        if cleanup_target is not None:
            with contextlib.suppress(OSError):
                os.remove(cleanup_target)
        logger.exception("IntegrityError saving model: %s", str(e))
        for error in errors.err_msgs:
            if error in str(e):
                return _resp(400, False, errors.err_msgs[error])
        return _resp(400, False, "Model saving failed. Please recheck the model configs")
    except Exception as e:
        db.rollback()
        cleanup_target = model_path if replaced else tmp_path
        if cleanup_target is not None:
            with contextlib.suppress(OSError):
                os.remove(cleanup_target)
        logger.exception("Unexpected error saving model: %s", str(e))
        return _resp(500, False, "Model saving failed. Please try again.")

    return None


def model_validate_service(db: Session, incoming: dict, project_id: uuid_pkg.UUID | None = None) -> tuple:
    """Validate a model graph with Keras, persist the configuration, and save the JSON file."""
    # NEW: Try to convert to IRGraph and use new generator
    graph_ir_data = None
    graph_ir = None
    try:
        from app.ir.translator import reactflow_to_ir

        graph_ir = reactflow_to_ir(incoming["model"])
        graph_ir_data = graph_ir.model_dump()
        logger.debug("Successfully converted ReactFlow to IRGraph for model validation")

        # Surface structural graph errors early with clear messages instead of
        # opaque Keras failures later on.
        blocking = _blocking_ir_errors(graph_ir)
        if blocking:
            return _resp(400, False, "; ".join(blocking))
    except Exception as e:
        logger.warning("Failed to convert ReactFlow to IRGraph (falling back to legacy generator): %s", str(e))

    # Try new registry-driven generator first if we have IRGraph
    model_generated = None
    if graph_ir is not None:
        try:
            from app.generators.tensorflow_generator import TensorFlowGenerator

            generator = TensorFlowGenerator()
            keras_model = generator.build_model(graph_ir)
            # Convert Keras model back to JSON for storage (maintains compatibility)
            model_generated = json.loads(keras_model.to_json())
            logger.info("Model validated using new registry-driven generator")
        except Exception as e:
            logger.warning("New generator failed, falling back to legacy: %s", str(e))
            model_generated = None

    # Fallback to legacy generator if new generator failed or IRGraph conversion failed
    if model_generated is None:
        try:
            model_generated = model_generation(model_params=incoming["model"])
        except ValueError as e:
            # model_generation() raises ValueError with a user-facing message for
            # malformed graphs (dangling edges, orphan nodes, missing or invalid
            # node parameters). Surface it as a clean 400.
            logger.warning("Legacy model generation rejected the graph: %s", str(e))
            return _resp(400, False, str(e))
        except (KeyError, TypeError):
            # Malformed graph cases are validated inside model_generation() and
            # raise ValueError, so a KeyError/TypeError escaping here signals an
            # internal bug rather than user input. Log the full traceback
            # server-side and return a generic 500 instead of disguising the bug
            # as malformed input (or leaking raw exception details to the client).
            logger.exception("Unexpected internal error in legacy model generation")
            return _resp(500, False, "Model generation failed due to an internal error. Please try again.")

    try:
        tf_module = _get_tensorflow()
        keras_model = tf_module.keras.models.model_from_json(json.dumps(model_generated))
    except Exception as e:
        logger.error("Model validation error: %s", str(e))
        for error in errors.err_msgs:
            if error in str(e):
                return _resp(400, False, errors.err_msgs[error])
        return _resp(400, False, "Model validation failed. Please recheck the model and inputs")

    code = incoming[CODE]
    try:
        code[DL_MODEL][MODEL_NAME] = _sanitize_model_name(code[DL_MODEL][MODEL_NAME])
    except ValueError as e:
        return _resp(400, False, str(e))

    existing = db.exec(select(ModelBasic).where(ModelBasic.model_name == code[DL_MODEL][MODEL_NAME])).first()
    if existing:
        return _resp(400, False, "Model name already used. Use a different name")

    model = ModelBasic(
        model_name=code[DL_MODEL][MODEL_NAME],
        file_id=code[DATASET][FILE_ID],
        project_id=project_id,
        model_type=code[PROBLEM_TYPE],
        target_field=code[DATASET].get(FILE_TARGET),
        training_split=code[DATASET][MODEL_TRAINING_SPLIT],
        optimizer=code[DL_MODEL][MODEL_OPTIMIZER],
        metric=code[DL_MODEL][MODEL_METRIC],
        epochs=code[DL_MODEL][MODEL_EPOCHS],
        loss=_default_loss(code[PROBLEM_TYPE]),
        class_weight_mode=code[DL_MODEL].get(CLASS_WEIGHT_MODE),
        graph_json=_extract_graph(incoming),
        graph_ir=graph_ir_data,  # NEW: Dual-write to graph_ir
    )

    size_err = _validate_graph_size(model.graph_json)
    if size_err:
        return _resp(413, False, size_err)

    configs = []
    params = flatten(incoming, separator=".")
    for param in params:
        if params[param] is not None:
            configs.append(ModelConfigs(parameter=param, value=str(params[param])))

    err_resp = _persist_model_record_and_json(db, model, configs, code[DL_MODEL][MODEL_NAME], model_generated)
    if err_resp is not None:
        return err_resp

    logger.info("Model '%s' validated and saved successfully", code[DL_MODEL][MODEL_NAME])
    return _resp(200, True, "Model Validation and saving successful", {"summary": _build_model_summary(keras_model)})


def model_save_service(db: Session, incoming: dict, model_name: str, project_id: uuid_pkg.UUID | None = None) -> tuple:
    """Validate a model graph with Keras and save architecture only (no training config)."""
    # NEW: Try to convert to IRGraph and use new generator
    graph_ir_data = None
    graph_ir = None
    try:
        from app.ir.translator import reactflow_to_ir

        graph_ir = reactflow_to_ir(incoming)
        graph_ir_data = graph_ir.model_dump()
        logger.debug("Successfully converted ReactFlow to IRGraph for model save")

        # Surface structural graph errors early with clear messages instead of
        # opaque Keras failures later on.
        blocking = _blocking_ir_errors(graph_ir)
        if blocking:
            return _resp(400, False, "; ".join(blocking))
    except Exception as e:
        logger.warning("Failed to convert ReactFlow to IRGraph (falling back to legacy generator): %s", str(e))

    # Try new registry-driven generator first if we have IRGraph
    model_generated = None
    if graph_ir is not None:
        try:
            from app.generators.tensorflow_generator import TensorFlowGenerator

            generator = TensorFlowGenerator()
            keras_model = generator.build_model(graph_ir)
            # Convert Keras model back to JSON for storage (maintains compatibility)
            model_generated = json.loads(keras_model.to_json())
            logger.info("Model validated using new registry-driven generator")
        except Exception as e:
            logger.warning("New generator failed, falling back to legacy: %s", str(e))
            model_generated = None

    # Fallback to legacy generator if new generator failed or IRGraph conversion failed
    if model_generated is None:
        try:
            model_generated = model_generation(model_params=incoming)
        except ValueError as e:
            # model_generation() raises ValueError with a user-facing message for
            # malformed graphs (dangling edges, orphan nodes, missing or invalid
            # node parameters). Surface it as a clean 400.
            logger.warning("Legacy model generation rejected the graph: %s", str(e))
            return _resp(400, False, str(e))
        except (KeyError, TypeError):
            # Malformed graph cases are validated inside model_generation() and
            # raise ValueError, so a KeyError/TypeError escaping here signals an
            # internal bug rather than user input. Log the full traceback
            # server-side and return a generic 500 instead of disguising the bug
            # as malformed input (or leaking raw exception details to the client).
            logger.exception("Unexpected internal error in legacy model generation")
            return _resp(500, False, "Model generation failed due to an internal error. Please try again.")

    try:
        tf_module = _get_tensorflow()
        keras_model = tf_module.keras.models.model_from_json(json.dumps(model_generated))
    except Exception as e:
        logger.error("Model validation error: %s", str(e))
        for error in errors.err_msgs:
            if error in str(e):
                return _resp(400, False, errors.err_msgs[error])
        return _resp(400, False, "Model validation failed. Please recheck the model and inputs")

    try:
        model_name = _sanitize_model_name(model_name)
    except ValueError as e:
        return _resp(400, False, str(e))

    existing = db.exec(select(ModelBasic).where(ModelBasic.model_name == model_name)).first()
    if existing:
        return _resp(400, False, "Model name already used. Use a different name")

    graph_data = _extract_graph(incoming)
    size_err = _validate_graph_size(graph_data)
    if size_err:
        return _resp(413, False, size_err)

    model = ModelBasic(
        model_name=model_name,
        project_id=project_id,
        graph_json=graph_data,
        graph_ir=graph_ir_data,  # NEW: Dual-write to graph_ir
    )

    configs = []
    params = flatten(incoming, separator=".")
    for param in params:
        if params[param] is not None:
            configs.append(ModelConfigs(parameter=param, value=str(params[param])))

    err_resp = _persist_model_record_and_json(db, model, configs, model_name, model_generated)
    if err_resp is not None:
        return err_resp

    logger.info("Model '%s' validated and saved successfully", model_name)
    return _resp(200, True, "Model validated and saved successfully", {"summary": _build_model_summary(keras_model)})


def _parse_positive_int(val: Any, field_name: str) -> tuple[int | None, str | None]:
    """Parse and validate a positive integer configuration parameter."""
    if val is None:
        return None, f"{field_name} is required"
    if isinstance(val, bool):
        return None, f"{field_name} must be a positive integer"
    if isinstance(val, float):
        if not math.isfinite(val) or not val.is_integer():
            return None, f"{field_name} must be an integer, got {val!r}"
        num = int(val)
    else:
        try:
            num = int(val)
        except (ValueError, TypeError):
            return None, f"{field_name} must be an integer, got {val!r}"
    if num <= 0:
        return None, f"{field_name} must be a positive integer, got {num}"
    return num, None


def update_training_config_service(
    db: Session, model_name: str, config: dict, project_id: uuid_pkg.UUID | None = None
) -> tuple:
    """Set training configuration on a previously saved model."""
    stmt = select(ModelBasic).where(ModelBasic.model_name == model_name)
    if project_id is not None:
        stmt = stmt.where(ModelBasic.project_id == project_id)
    model = db.exec(stmt).first()
    if not model:
        return _resp(404, False, "Model not found")

    problem_type_id = config["problem_type_id"]
    loss = config.get("loss") or _default_loss(problem_type_id)
    try:
        Optimizer(config["optimizer"])
    except ValueError:
        valid_opts = ", ".join(sorted(o.value for o in Optimizer))
        return _resp(400, False, f"Optimizer {config['optimizer']!r} is not supported. Choose one of: {valid_opts}.")

    from app.shared.enums import validate_metric_for_problem_type

    metric_err = validate_metric_for_problem_type(config["metric"], problem_type_id)
    if metric_err is not None:
        return _resp(400, False, metric_err)

    try:
        loss_enum = LossFunction(loss)
    except ValueError:
        valid_losses = ", ".join(sorted(fn.value for fn in LossFunction))
        return _resp(400, False, f"Loss {loss!r} is not supported. Choose one of: {valid_losses}.")

    if loss_enum not in losses_for_problem_type(problem_type_id):
        # A mismatch only fails (or trains to nonsense) at run time, so refuse it here.
        kind = "classification" if losses_for_problem_type(problem_type_id) is CLASSIFICATION_LOSSES else "regression"
        allowed = ", ".join(sorted(x.value for x in losses_for_problem_type(problem_type_id)))
        return _resp(400, False, f"Loss {loss!r} cannot be used for {kind}. Choose one of: {allowed}.")

    file_id = config.get("file_id")
    if file_id is None:
        return _resp(400, False, "Dataset file ID is required")

    if isinstance(file_id, str):
        try:
            file_id = uuid_pkg.UUID(file_id)
        except (ValueError, AttributeError):
            return _resp(400, False, f"Invalid file ID format: {file_id!r}")

    data_file = db.get(DataFile, file_id)
    if not data_file:
        return _resp(400, False, f"Dataset file with ID '{file_id}' not found")

    if (
        project_id is not None
        and getattr(data_file, "project_id", None) is not None
        and data_file.project_id != project_id
    ):
        return _resp(400, False, "Dataset file does not belong to this project")

    file_type = getattr(data_file, "file_type", None)
    if not file_type or not isinstance(file_type, str):
        return _resp(400, False, "Dataset file has an invalid or missing file type")

    if problem_type_id == ProblemType.IMAGE_CLASSIFICATION:
        if file_type != "zip":
            return _resp(400, False, f"Image classification requires a ZIP image archive, but got '{file_type}'")
    else:
        if file_type != "csv":
            return _resp(400, False, f"Tabular models require a CSV dataset, but got '{file_type}'")

    if problem_type_id != ProblemType.IMAGE_CLASSIFICATION:
        raw_target = config.get("target_field")
        if not raw_target or not str(raw_target).strip():
            return _resp(400, False, "Target field is required for tabular datasets")
        target_field = str(raw_target)
        columns = getattr(data_file, "columns", None)
        has_columns = isinstance(columns, (list, tuple)) and len(columns) > 0
        # A header like "x, label" keeps the space in the column name, so try the exact name first.
        if not has_columns or target_field not in columns:
            target_field = target_field.strip()
        if has_columns and target_field not in columns:
            return _resp(400, False, f"Target field '{target_field}' not found in dataset columns: {columns}")
    else:
        target_field = None

    training_split = config.get("training_split")
    if training_split is None or isinstance(training_split, bool):
        return _resp(400, False, "Training split is required and must be a valid number")
    try:
        ts = float(training_split)
    except (ValueError, TypeError):
        return _resp(400, False, f"training_split must be a number, got {training_split!r}")
    if math.isnan(ts) or math.isinf(ts) or ts <= 0 or ts >= 100:
        return _resp(400, False, f"training_split must be between 0 and 100, got {training_split!r}")

    ep, err = _parse_positive_int(config.get("epochs"), "epochs")
    if err:
        return _resp(400, False, err)

    raw_bs = config.get("batch_size")
    if raw_bs is None:
        bs = 32
    else:
        bs, err = _parse_positive_int(raw_bs, "batch_size")
        if err:
            return _resp(400, False, err)

    model.file_id = file_id
    model.model_type = problem_type_id
    model.target_field = target_field
    model.training_split = ts
    model.optimizer = config["optimizer"]
    model.metric = config["metric"]
    model.epochs = ep
    model.batch_size = bs
    model.loss = loss_enum.value
    model.class_weight_mode = config.get(CLASS_WEIGHT_MODE)

    try:
        db.add(model)
        db.commit()
    except IntegrityError as e:
        db.rollback()
        logger.exception("IntegrityError updating training config: %s", str(e))
        return _resp(400, False, "Failed to update training configuration")

    logger.info("Training config updated for model '%s'", model_name)
    return _resp(200, True, "Training configuration saved successfully")


def _verify_model_project(db: Session, model_name: str, project_id: uuid_pkg.UUID | None) -> tuple | None:
    """If project_id is provided, verify the model belongs to that project. Returns an error response or None."""
    if project_id is None:
        return None
    model = db.exec(select(ModelBasic).where(ModelBasic.model_name == model_name)).first()
    if not model or model.project_id != project_id:
        return _resp(404, False, "Model not found in this project")
    return None


def get_code_service(db: Session, model_name: str, project_id: uuid_pkg.UUID | None = None) -> tuple:
    """Generate a downloadable Python training script for the named model."""
    err = _verify_model_project(db, model_name, project_id)
    if err:
        return err
    try:
        python_code = generate_code(model_name, db)
    except ValueError as e:
        return _resp(400, False, str(e))
    except CodeGenerationError as e:
        status_code = getattr(e, "status_code", 404)
        logger.error("Code generation failed: %s", str(e))
        return _resp(status_code, False, str(e))
    return {"content": python_code, "file_name": model_name + ".py"}, 200


def run_code_service(db: Session, model_name: str, project_id: uuid_pkg.UUID | None = None, loop=None) -> tuple:
    """Train a saved model and emit progress events via Socket.IO."""
    err = _verify_model_project(db, model_name, project_id)
    if err:
        return err
    model = db.exec(select(ModelBasic).where(ModelBasic.model_name == model_name)).first()
    if not model:
        return _resp(404, False, "Model not found")
    if model.file_id is None or model.epochs is None or model.training_split is None:
        return _resp(400, False, "Training configuration not set. Please configure training parameters first.")
    try:
        model_run(model_name, db, loop=loop)
        logger.info("Model '%s' training completed", model_name)
        return _resp(200, True, "Model executed successfully.")
    except ModelRunError as e:
        logger.error("Model run failed: %s", str(e))
        return _resp(404, False, str(e))
    except Exception as e:
        logger.exception("Model run failed: %s", str(e))
        for error in errors.err_msgs:
            if error in str(e):
                return _resp(400, False, errors.err_msgs[error])
        return _resp(400, False, "Model running failed. Please recheck the model configs")


def get_model_graph_service(db: Session, model_name: str, project_id: uuid_pkg.UUID | None = None) -> tuple:
    """Retrieve the full ReactFlow graph for a saved model.

    If ``graph_json`` is populated (models created/saved after the column was
    added), the raw ReactFlow JSON is returned directly.  Older models fall back
    to reconstructing the graph from the flattened ``ModelConfigs`` rows.
    """
    stmt = select(ModelBasic).where(ModelBasic.model_name == model_name)
    if project_id is not None:
        stmt = stmt.where(ModelBasic.project_id == project_id)
    model = db.exec(stmt).first()
    if not model:
        return _resp(404, False, "Model not found")

    # Fast path: graph was stored directly in the JSON column
    if model.graph_json is not None:
        # Deep-copy to avoid mutating the ORM-tracked dict (which could trigger
        # an unintended UPDATE on the next flush/commit in the same session).
        graph = copy.deepcopy(model.graph_json)
        _apply_auto_layout(graph)
        return _resp(200, True, "Model graph retrieved successfully", {"model_name": model_name, "graph": graph})

    # Legacy path: reconstruct graph from flattened ModelConfigs
    configs = db.exec(select(ModelConfigs).where(ModelConfigs.model_id == model.id)).all()
    if not configs:
        return _resp(404, False, "No graph configuration found for this model")

    graph = _unflatten_model_configs(configs)
    _apply_auto_layout(graph)

    return _resp(200, True, "Model graph retrieved successfully", {"model_name": model_name, "graph": graph})


def _apply_auto_layout(graph: dict) -> None:
    """Assign deterministic DAG-aware positions to nodes lacking coordinates.

    Existing node positions are preserved. New positions are generated using a
    lightweight layered layout derived from edge directions so ReactFlow can
    render meaningful structure even for legacy graphs without saved positions.
    """
    if not isinstance(graph, dict):
        return

    nodes = graph.get("nodes", [])
    if not nodes or not isinstance(nodes, list):
        return

    by_id = {str(node["id"]): node for node in nodes if isinstance(node, dict) and node.get("id") is not None}
    adjacency: dict[str, set[str]] = defaultdict(set)
    indegree: dict[str, int] = {node_id: 0 for node_id in by_id}

    edges = graph.get("edges", [])
    if isinstance(edges, list):
        for edge in edges:
            if not isinstance(edge, dict):
                continue
            source = str(edge.get("source")) if edge.get("source") is not None else None
            target = str(edge.get("target")) if edge.get("target") is not None else None
            if source in by_id and target in by_id and target not in adjacency[source]:
                adjacency[source].add(target)
                indegree[target] += 1

    queue = deque(sorted(node_id for node_id, degree in indegree.items() if degree == 0))
    layer: dict[str, int] = {node_id: 0 for node_id in queue}
    topo: list[str] = []

    while queue:
        node_id = queue.popleft()
        topo.append(node_id)
        for nxt in sorted(adjacency[node_id]):
            layer[nxt] = max(layer.get(nxt, 0), layer.get(node_id, 0) + 1)
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)

    # Cycles or disconnected leftovers: place them into successive layers.
    leftovers = [node_id for node_id in sorted(by_id) if node_id not in topo]
    max_layer = max(layer.values(), default=0)
    for idx, node_id in enumerate(leftovers, start=1):
        layer[node_id] = max_layer + idx

    rows_by_layer: dict[int, list[str]] = defaultdict(list)
    for node_id in sorted(by_id):
        rows_by_layer[layer.get(node_id, 0)].append(node_id)

    for x_layer, node_ids in rows_by_layer.items():
        for y_row, node_id in enumerate(node_ids):
            node = by_id[node_id]
            if "position" not in node:
                node["position"] = {"x": float(250 * x_layer + 100), "y": float(140 * y_row + 100)}


def _unflatten_model_configs(configs: list[ModelConfigs]) -> dict:
    """Reconstruct a nested dict (with lists) from flattened ModelConfigs rows.

    Handles the dot-separated keys produced by flatten_json.flatten(), converting
    all-numeric-keyed levels back into lists. Extracts just the graph portion
    (nodes + edges) if configs were stored from a full validate request.
    """
    # Build the flat dict
    flat = {cfg.parameter: cfg.value for cfg in configs}

    # Rebuild nested structure
    root: dict = {}
    for key, value in flat.items():
        parts = key.split(".")
        current = root
        for part in parts[:-1]:
            if part not in current:
                current[part] = {}
            current = current[part]
        current[parts[-1]] = value

    # Convert all-numeric-keyed dicts to sorted lists (recursively)
    result = _numeric_dicts_to_lists(root)

    # Extract graph portion — configs from model_validate_service nest under "model"
    if isinstance(result, dict) and "nodes" not in result and isinstance(result.get("model"), dict):
        result = result["model"]

    # Coerce position x/y to numbers for ReactFlow
    if isinstance(result, dict) and isinstance(result.get("nodes"), list):
        for node in result["nodes"]:
            if isinstance(node, dict) and isinstance(node.get("position"), dict):
                for axis in ("x", "y"):
                    val = node["position"].get(axis)
                    if isinstance(val, str):
                        with contextlib.suppress(ValueError, AttributeError):
                            node["position"][axis] = int(val) if val.lstrip("-").isdigit() else float(val)

    return result


def _numeric_dicts_to_lists(obj):
    """Recursively convert dicts whose keys are all non-negative integers into lists."""
    if not isinstance(obj, dict):
        return obj

    converted = {k: _numeric_dicts_to_lists(v) for k, v in obj.items()}

    if converted and all(k.isdigit() for k in converted):
        max_idx = max(int(k) for k in converted)
        result = [None] * (max_idx + 1)
        for k, v in converted.items():
            result[int(k)] = v
        return result

    return converted


def get_available_model_list(
    db: Session, project_id: uuid_pkg.UUID | None = None, offset: int = 0, limit: int = 50
) -> tuple:
    """Return a paginated list of saved models with basic info (backward compatible)."""
    if offset < 0 or not (1 <= limit <= 200):
        return _resp(400, False, "Invalid pagination parameters: offset must be >= 0 and limit between 1 and 200")
    base_filter = select(ModelBasic).order_by(ModelBasic.created_on.desc())
    if project_id is not None:
        base_filter = base_filter.where(ModelBasic.project_id == project_id)

    total = db.exec(select(func.count()).select_from(base_filter.subquery())).one()
    models = db.exec(base_filter.offset(offset).limit(limit)).all()

    data = [{"id": m.id, "model_name": m.model_name} for m in models]

    body = {"success": True, "message": "Model list generated successfully.", "data": data}
    body["pagination"] = {"total": total, "offset": offset, "limit": limit}
    return body, 200


def check_model_name_service(db: Session, model_name: str, project_id: uuid_pkg.UUID | None = None) -> tuple:
    """Check if a model name is available.

    Mirrors the uniqueness check in model_save_service (global scope, no
    project_id filter) and applies the same _sanitize_model_name validation
    so the answer matches save-time behaviour.
    """
    try:
        model_name = _sanitize_model_name(model_name)
    except ValueError as e:
        return _resp(400, False, str(e))

    existing = db.exec(select(ModelBasic).where(ModelBasic.model_name == model_name)).first()
    if existing:
        return _resp(200, False, "Model name already in use", {"available": False})
    return _resp(200, True, "Model name is available", {"available": True})


def get_model_count_service(db: Session, project_id: uuid_pkg.UUID | None = None) -> tuple:
    """Get count of saved models."""
    stmt = select(func.count(ModelBasic.id))
    if project_id is not None:
        stmt = stmt.where(ModelBasic.project_id == project_id)
    total = db.exec(stmt).one()
    return _resp(200, True, "Model count retrieved", {"count": total})


def get_model_architecture_service(db: Session, model_id: int, include_stats: bool = False) -> tuple:
    """Get model architecture with optional statistics.

    Args:
        db: Database session
        model_id: Model ID
        include_stats: If True, compute parameter count and estimated size

    Returns:
        Tuple of (response_dict, status_code)
    """
    model = db.get(ModelBasic, model_id)
    if not model:
        return _resp(404, False, "Model not found")

    response_data = {
        "model_id": model.id,
        "model_name": model.model_name,
        "graph_ir": model.graph_ir,
    }

    if include_stats and model.graph_ir:
        try:
            # Estimate parameter count from graph_ir
            param_count = _estimate_param_count(model.graph_ir)
            # Estimate size: params * 4 bytes (float32) + overhead
            size_mb = (param_count * 4) / (1024 * 1024)

            response_data["param_count"] = param_count
            response_data["size_mb"] = round(size_mb, 2)
        except Exception as e:
            logger.warning(f"Failed to compute model stats for model {model_id}: {e}")
            # Return without stats rather than failing

    return _resp(200, True, "Model architecture retrieved", response_data)


def _estimate_param_count(graph_ir: dict) -> int:
    """Count a stored graph's parameters with the static analyzer, without building it in Keras.

    Raises:
        ValueError: If the graph cannot be analysed, so the count would be wrong.
    """
    from app.ir.analysis import analyze_graph
    from app.ir.schema import IRGraph

    analysis = analyze_graph(IRGraph.model_validate(graph_ir))
    if not analysis.complete:
        raise ValueError("; ".join(d.message for d in analysis.errors()) or "graph could not be analysed")
    return analysis.total_params


def get_training_history_service(
    db: Session, project_id: uuid_pkg.UUID | None = None, offset: int = 0, limit: int = 50
) -> tuple:
    """Return a paginated list of models with enriched metadata for training history view."""
    if offset < 0 or not (1 <= limit <= 200):
        return _resp(400, False, "Invalid pagination parameters: offset must be >= 0 and limit between 1 and 200")
    base_filter = select(ModelBasic).order_by(ModelBasic.created_on.desc())
    if project_id is not None:
        base_filter = base_filter.where(ModelBasic.project_id == project_id)

    total = db.exec(select(func.count()).select_from(base_filter.subquery())).one()
    models = db.exec(base_filter.offset(offset).limit(limit)).all()

    data = [
        {
            "id": m.id,
            "model_name": m.model_name,
            "created_on": m.created_on.replace(tzinfo=UTC).isoformat() if m.created_on else None,
            "epochs": m.epochs,
            "optimizer": m.optimizer,
            "metric": m.metric,
            "loss": m.loss,
            "class_weight_mode": m.class_weight_mode,
            "training_split": m.training_split,
            "batch_size": m.batch_size,
        }
        for m in models
    ]

    body = {"success": True, "message": "Training history generated successfully.", "data": data}
    body["pagination"] = {"total": total, "offset": offset, "limit": limit}
    return body, 200


def delete_model_service(db: Session, model_id: int) -> tuple:
    """Delete a model and its associated ModelConfigs (cascade), and remove the JSON file.

    Also deletes all export directories for this model's training jobs.
    Training jobs are automatically deleted via CASCADE DELETE on the FK constraint.
    """
    try:
        model = db.get(ModelBasic, model_id)
        if not model:
            return _resp(404, False, "Model not found")
        model_name = model.model_name
        # Collect IDs before the cascade so cleanup can wait for a successful commit.
        job_ids = list(db.exec(select(TrainingJob.id).where(TrainingJob.model_id == model_id)).all())
        db.delete(model)
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Failed to delete model id=%s", model_id)
        return _resp(500, False, "Failed to delete model")

    try:
        from app.services.model_export import delete_exports_for_job_ids

        deleted_count = delete_exports_for_job_ids(job_ids)
        if deleted_count > 0:
            logger.info(f"Deleted {deleted_count} export directories for model {model_id}")
    except Exception as e:
        logger.warning(f"Failed to delete exports for model {model_id}: {e}")

    # Best-effort removal of the JSON file — do not fail if already gone
    model_path = _validate_model_path(model_name)
    with contextlib.suppress(OSError):
        os.remove(model_path)

    logger.info("Model '%s' (id=%s) deleted successfully", model_name, model_id)
    return _resp(200, True, f"Model '{model_name}' deleted successfully")


def _filter_clone_model_configs(source_configs: list[ModelConfigs], new_name: str) -> list[ModelConfigs]:
    """Copy graph-related ModelConfigs rows without leaking source metadata or bindings."""
    code_prefix = f"{CODE}."
    cloned_configs: list[ModelConfigs] = []
    for cfg in source_configs:
        param = cfg.parameter
        if param.startswith(code_prefix) or param == "project_id":
            continue
        value = new_name if (param == "model_name" or param.endswith(".model_name")) else cfg.value
        cloned_configs.append(ModelConfigs(parameter=param, value=value))
    return cloned_configs


def clone_model_service(
    db: Session,
    model_id: int,
    model_name: str,
    project_id: uuid_pkg.UUID | None = None,
    include_training_config: bool = True,
) -> tuple:
    """Clone an existing model architecture (and optionally training config) under a new name.

    Copies ``ModelBasic`` metadata, deep-copied ``graph_json`` / ``graph_ir``, and
    graph-related ``ModelConfigs`` rows (excluding ``code.*`` dataset bindings and
    training metadata, and rewriting ``model_name``). Training jobs and metrics are
    intentionally not copied so the clone starts fresh. When cloning into a different
    project, dataset binding fields (``file_id``, ``target_field``, ``training_split``)
    are cleared to avoid cross-project dataset references. The serialized Keras JSON
    file is staged to a temp file and atomically replaced via
    ``_persist_model_record_and_json`` before the DB commit succeeds; if the source
    file is missing, a symbolic link, unreadable, or cannot be written, the request
    fails and no clone record is persisted.
    """
    from app.models.project import Project

    source = db.get(ModelBasic, model_id)
    if not source:
        return _resp(404, False, "Model not found")

    try:
        new_name = _sanitize_model_name(model_name)
    except ValueError as e:
        return _resp(400, False, str(e))

    existing = db.exec(select(ModelBasic).where(ModelBasic.model_name == new_name)).first()
    if existing:
        return _resp(409, False, f"Model name '{new_name}' is already in use")

    target_project_id = project_id if project_id is not None else source.project_id
    if project_id is not None and not db.get(Project, project_id):
        return _resp(404, False, "Target project not found")

    raw_src_path = os.path.join(MODEL_GENERATION_LOCATION, source.model_name + MODEL_GENERATION_TYPE)
    if os.path.islink(raw_src_path):
        return _resp(400, False, "Source model JSON file cannot be a symbolic link")

    try:
        src_path = _validate_model_path(source.model_name)
    except ValueError as e:
        return _resp(400, False, str(e))

    if not os.path.isfile(src_path):
        return _resp(404, False, f"Source model JSON file for '{source.model_name}' not found")

    try:
        with open(src_path, encoding="utf-8") as f:
            model_generated = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        logger.warning("Failed to read source model JSON while cloning id=%s: %s", model_id, e)
        return _resp(500, False, "Failed to read source model JSON file")

    same_project = target_project_id == source.project_id
    cloned = ModelBasic(
        model_name=new_name,
        project_id=target_project_id,
        model_type=source.model_type,
        graph_json=copy.deepcopy(source.graph_json),
        graph_ir=copy.deepcopy(source.graph_ir),
    )

    if include_training_config:
        cloned.optimizer = source.optimizer
        cloned.metric = source.metric
        cloned.epochs = source.epochs
        cloned.batch_size = source.batch_size
        cloned.loss = source.loss
        cloned.class_weight_mode = source.class_weight_mode
        if same_project:
            cloned.file_id = source.file_id
            cloned.target_field = source.target_field
            cloned.training_split = source.training_split

    source_configs = db.exec(select(ModelConfigs).where(ModelConfigs.model_id == source.id)).all()
    cloned_configs = _filter_clone_model_configs(source_configs, new_name)

    err_resp = _persist_model_record_and_json(db, cloned, cloned_configs, new_name, model_generated)
    if err_resp is not None:
        return err_resp

    db.refresh(cloned)
    logger.info("Cloned model '%s' (id=%s) to '%s' (id=%s)", source.model_name, source.id, new_name, cloned.id)
    return _resp(
        201,
        True,
        f"Model '{source.model_name}' cloned to '{new_name}'",
        {
            "id": cloned.id,
            "model_name": cloned.model_name,
            "source_model_id": source.id,
            "source_model_name": source.model_name,
            "project_id": str(cloned.project_id) if cloned.project_id else None,
            "model_type": cloned.model_type,
            "include_training_config": include_training_config,
            "copied_configs_count": len(cloned_configs),
            "copied_model_file": True,
        },
    )


MODEL_TEMPLATE_SCHEMA_VERSION = "1.0"
_PORTABLE_TRAINING_FIELDS = ("optimizer", "metric", "epochs", "batch_size", "loss", "class_weight_mode")


def _ir_to_reactflow(graph_ir: Any, model_name: str) -> dict[str, Any]:
    """Convert an IRGraph into a ReactFlow-compatible graph_json dict."""
    nodes = [
        {
            "id": node.id,
            "type": node.node_params.layer_type,
            "data": {"params": node.node_params.model_dump(exclude={"layer_type"})},
            "position": (
                {"x": node.position.get("x", 0.0), "y": node.position.get("y", 0.0)}
                if isinstance(node.position, dict)
                else {"x": 0.0, "y": 0.0}
            ),
        }
        for node in graph_ir.nodes
    ]
    edges = [{"source": edge.source_id, "target": edge.target_id} for edge in graph_ir.edges]
    return {"nodes": nodes, "edges": edges, "model_name": model_name}


def export_model_template_service(db: Session, model_id: int) -> tuple:
    """Export a saved model as a portable, project-independent architecture template JSON."""
    model = db.get(ModelBasic, model_id)
    if not model:
        return _resp(404, False, "Model not found")

    graph_json = copy.deepcopy(model.graph_json)
    graph_ir = copy.deepcopy(model.graph_ir)
    if graph_json is None and graph_ir is None:
        configs = db.exec(select(ModelConfigs).where(ModelConfigs.model_id == model.id)).all()
        if configs:
            try:
                reconstructed = _unflatten_model_configs(configs)
                graph_json = _extract_graph(reconstructed)
            except Exception:
                logger.warning("Failed to reconstruct legacy graph_json for template export model_id=%s", model_id)
        if not graph_json:
            return _resp(400, False, "Model has no exportable graph architecture.")

    training_config = {
        field: getattr(model, field) for field in _PORTABLE_TRAINING_FIELDS if getattr(model, field, None) is not None
    }
    template = {
        "schema_version": MODEL_TEMPLATE_SCHEMA_VERSION,
        "model_name": model.model_name,
        "model_type": model.model_type,
        "graph_json": graph_json,
        "graph_ir": graph_ir,
        "training_config": training_config,
        "exported_at": datetime.now(UTC).isoformat(),
    }
    return _resp(200, True, f"Model template exported for '{model.model_name}'", template)


def import_model_template_service(
    db: Session,
    *,
    model_name: str,
    project_id: uuid_pkg.UUID | None = None,
    schema_version: str = MODEL_TEMPLATE_SCHEMA_VERSION,
    model_type: int | None = None,
    graph_json: dict[str, Any] | None = None,
    graph_ir: dict[str, Any] | None = None,
    training_config: dict[str, Any] | None = None,
) -> tuple:
    """Import a portable model architecture template, validating and persisting its Keras JSON."""
    from pydantic import ValidationError

    from app.ir.schema import IRGraph
    from app.ir.translator import reactflow_to_ir
    from app.models.project import Project
    from app.schemas.deep_learning import TemplateTrainingConfig

    if schema_version != MODEL_TEMPLATE_SCHEMA_VERSION:
        return _resp(
            400,
            False,
            f"Unsupported template schema_version {schema_version!r}. Expected {MODEL_TEMPLATE_SCHEMA_VERSION!r}.",
        )

    try:
        clean_name = _sanitize_model_name(model_name)
    except ValueError as e:
        return _resp(400, False, str(e))

    if graph_json is None and graph_ir is None:
        return _resp(400, False, "Template must include at least one of 'graph_json' or 'graph_ir'.")

    if graph_json is not None and not isinstance(graph_json, dict):
        return _resp(400, False, "graph_json must be a JSON object.")

    for candidate in (graph_json, graph_ir):
        size_err = _validate_graph_size(candidate)
        if size_err:
            return _resp(413, False, size_err)

    validated_training_config: dict[str, Any] = {}
    if training_config is not None:
        if not isinstance(training_config, dict):
            return _resp(400, False, "training_config must be a JSON object.")
        try:
            validated_tc = TemplateTrainingConfig.model_validate(training_config)
        except ValidationError as e:
            return _resp(400, False, f"Invalid training_config in template: {e.error_count()} validation error(s).")
        validated_training_config = validated_tc.model_dump(exclude_none=True, mode="json")

    ir_obj = None
    validated_ir = None
    ir_sourced = graph_ir is not None
    effective_graph_json = copy.deepcopy(graph_json) if graph_json is not None else None

    if graph_ir is not None:
        try:
            ir_obj = IRGraph.model_validate(graph_ir)
        except ValidationError as e:
            return _resp(400, False, f"Invalid graph_ir in template: {e.error_count()} validation error(s).")
        blocking = _blocking_ir_errors(ir_obj)
        if blocking:
            return _resp(400, False, "; ".join(blocking))
        validated_ir = ir_obj.model_dump()
        if effective_graph_json is not None:
            try:
                json_ir = reactflow_to_ir(effective_graph_json)
            except Exception:
                return _resp(400, False, "Invalid graph_json: does not match the provided graph_ir.")
            ir_nodes = {(n.id, n.node_params.layer_type) for n in ir_obj.nodes}
            json_nodes = {(n.id, n.node_params.layer_type) for n in json_ir.nodes}
            ir_edges = {(e.source_id, e.target_id) for e in ir_obj.edges}
            json_edges = {(e.source_id, e.target_id) for e in json_ir.edges}
            if ir_nodes != json_nodes or ir_edges != json_edges:
                return _resp(400, False, "graph_json does not match graph_ir.")
        else:
            effective_graph_json = _ir_to_reactflow(ir_obj, clean_name)
    elif effective_graph_json is not None:
        try:
            ir_obj = reactflow_to_ir(effective_graph_json)
        except Exception as e:
            logger.warning("Template graph_json IR translation failed (falling back to legacy): %s", str(e))
            ir_obj = None
        else:
            blocking = _blocking_ir_errors(ir_obj)
            if blocking:
                return _resp(400, False, "; ".join(blocking))
            validated_ir = ir_obj.model_dump()

    existing = db.exec(select(ModelBasic).where(ModelBasic.model_name == clean_name)).first()
    if existing:
        return _resp(409, False, f"Model name '{clean_name}' is already in use")

    if project_id is not None and not db.get(Project, project_id):
        return _resp(404, False, "Target project not found")

    # Build and validate the Keras model JSON (same path as model_save_service)
    model_generated = None
    if ir_obj is not None:
        try:
            from app.generators.tensorflow_generator import TensorFlowGenerator

            keras_model = TensorFlowGenerator().build_model(ir_obj)
            model_generated = json.loads(keras_model.to_json())
        except Exception as e:
            if ir_sourced:
                return _resp(400, False, f"Failed to build model from graph_ir: {e}")
            logger.warning("Template import IR generator failed, falling back to legacy: %s", str(e))
            model_generated = None

    if model_generated is None and effective_graph_json is not None and not ir_sourced:
        try:
            model_generated = model_generation(model_params=effective_graph_json)
        except ValueError as e:
            return _resp(400, False, str(e))
        except (KeyError, TypeError):
            logger.exception("Unexpected internal error generating model from template")
            return _resp(500, False, "Model generation failed due to an internal error. Please try again.")

    if model_generated is None:
        return _resp(400, False, "Could not build a valid Keras model from the provided template.")

    try:
        tf_module = _get_tensorflow()
        tf_module.keras.models.model_from_json(json.dumps(model_generated))
    except Exception as e:
        logger.error("Template model validation error: %s", str(e))
        for error in errors.err_msgs:
            if error in str(e):
                return _resp(400, False, errors.err_msgs[error])
        return _resp(400, False, "Model validation failed. Please recheck the template graph.")

    imported = ModelBasic(
        model_name=clean_name,
        project_id=project_id,
        model_type=model_type,
        graph_json=effective_graph_json,
        graph_ir=validated_ir,
    )
    for field in _PORTABLE_TRAINING_FIELDS:
        if field in validated_training_config:
            setattr(imported, field, validated_training_config[field])

    err_resp = _persist_model_record_and_json(db, imported, [], clean_name, model_generated)
    if err_resp is not None:
        return err_resp

    db.refresh(imported)
    logger.info("Imported model template '%s' (id=%s)", imported.model_name, imported.id)
    return _resp(
        201,
        True,
        f"Model template imported as '{imported.model_name}'",
        {
            "id": imported.id,
            "model_name": imported.model_name,
            "project_id": str(imported.project_id) if imported.project_id else None,
            "model_type": imported.model_type,
            "schema_version": MODEL_TEMPLATE_SCHEMA_VERSION,
        },
    )


def _validate_model_path(model_name: str) -> str:
    """Resolve model JSON path and guard against directory traversal (Issue #1).

    model_run.py already uses _helper_generate_json_model_file_location() for
    reads; this mirrors that protection for the write side in deep_learning.py.
    """
    path = os.path.realpath(os.path.join(MODEL_GENERATION_LOCATION, model_name + MODEL_GENERATION_TYPE))
    base_dir = os.path.realpath(MODEL_GENERATION_LOCATION)
    try:
        contained = os.path.commonpath([base_dir, path]) == base_dir and path != base_dir
    except ValueError:
        contained = False
    if not contained:
        raise ValueError("Invalid model path: escapes model directory")
    return path


def get_model_graph_ir(model_id: int, session: Session) -> "IRGraph | None":  # type: ignore  # noqa: F821
    """Load a model's IRGraph representation with dual-read fallback.

    Reads from graph_ir column if available, otherwise reconstructs from
    model_configs KV table (legacy path).

    Args:
        model_id: The model ID to load
        session: SQLModel session

    Returns:
        IRGraph instance or None if model not found

    Raises:
        ValueError: If graph cannot be reconstructed from either source
    """
    from app.ir.schema import IRGraph
    from app.ir.translator import reactflow_to_ir

    model = session.get(ModelBasic, model_id)
    if not model:
        return None

    # Fast path: graph_ir column populated (new storage)
    if model.graph_ir is not None:
        try:
            return IRGraph.model_validate(model.graph_ir)
        except Exception as e:
            logger.warning("Failed to deserialize graph_ir for model %d: %s", model_id, str(e))
            # Fall through to legacy path

    # Legacy path: reconstruct from graph_json or model_configs
    if model.graph_json is not None:
        try:
            return reactflow_to_ir(model.graph_json)
        except Exception as e:
            logger.warning("Failed to convert graph_json to IRGraph for model %d: %s", model_id, str(e))

    # Last resort: reconstruct from model_configs KV table
    configs = session.exec(select(ModelConfigs).where(ModelConfigs.model_id == model_id)).all()
    if configs:
        try:
            graph_dict = _unflatten_model_configs(configs)
            return reactflow_to_ir(graph_dict)
        except Exception as e:
            logger.error("Failed to reconstruct graph from model_configs for model %d: %s", model_id, str(e))
            raise ValueError(f"Cannot load graph for model {model_id}") from e

    raise ValueError(f"No graph data found for model {model_id}")
