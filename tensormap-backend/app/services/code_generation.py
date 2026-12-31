import json
import math
import os
from typing import Any

from jinja2 import Environment, FileSystemLoader, TemplateError, TemplateNotFound, TemplateSyntaxError
from sqlmodel import Session, select

from app.models import DataFile, ImageProperties, ModelBasic
from app.services.model_run import _emits_logits, resolve_image_label_mode
from app.shared.constants import (
    BATCH_SIZE,
    CLASS_WEIGHT_MODE,
    CODE_TEMPLATE_FOLDER,
    COLOR_MODE,
    DATASET,
    FILE_NAME,
    FILE_TARGET,
    IMG_SIZE,
    LABEL_MODE,
    LEARNING_MODEL,
    MODEL_EPOCHS,
    MODEL_GENERATION_LOCATION,
    MODEL_GENERATION_TYPE,
    MODEL_JSON_FILE,
    MODEL_LOSS,
    MODEL_LOSS_EXPRESSION,
    MODEL_METRIC,
    MODEL_OPTIMIZER,
    MODEL_TRAINING_SPLIT,
    TEMPLATE_ROOT,
)
from app.shared.enums import LossFunction, ProblemType, default_loss_for_problem_type
from app.shared.logging_config import get_logger

logger = get_logger(__name__)


class CodeGenerationError(Exception):
    """Raised when code generation cannot proceed due to missing data or template errors."""

    def __init__(self, message: str, status_code: int = 404):
        super().__init__(message)
        self.status_code = status_code


def _resolve_safe_model_json_path(model_name: str) -> str:
    """Resolve model JSON path inside MODEL_GENERATION_LOCATION, rejecting traversal and symlinks."""
    base_dir = os.path.realpath(MODEL_GENERATION_LOCATION)
    candidate = os.path.join(base_dir, model_name + MODEL_GENERATION_TYPE)
    if os.path.islink(candidate):
        raise CodeGenerationError("Invalid model path: symlinks are not allowed", status_code=400)
    json_path = os.path.realpath(candidate)
    try:
        contained = os.path.commonpath([base_dir, json_path]) == base_dir and json_path != base_dir
    except ValueError:
        contained = False
    if not contained:
        raise CodeGenerationError("Invalid model path: escapes model directory", status_code=400)
    return json_path


def _model_emits_logits(model_name: str, model_configs: ModelBasic) -> bool:
    """Determine whether the model's output layer emits logits (True) or probabilities (False)."""
    json_path = _resolve_safe_model_json_path(model_name)
    json_str: str | None = None
    if os.path.isfile(json_path):
        try:
            with open(json_path) as f:
                json_str = f.read()
        except OSError as e:
            logger.warning("Failed to read model JSON file for %r at %s: %s", model_name, json_path, e)

    if not json_str and model_configs.graph_json:
        if isinstance(model_configs.graph_json, str):
            json_str = model_configs.graph_json
        elif isinstance(model_configs.graph_json, dict):
            try:
                json_str = json.dumps(model_configs.graph_json)
            except (TypeError, ValueError) as e:
                logger.warning("Failed to serialize graph_json for model %r: %s", model_name, e)

    if json_str:
        try:
            return _emits_logits(json_str)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
            logger.warning("Failed to parse model JSON or detect logits for %r: %s", model_name, e)

    return True


def _py_str_body(value: Any) -> str:
    """Escape a value so it is safe inside a double-quoted Python string literal."""
    return json.dumps("" if value is None else str(value), ensure_ascii=False)[1:-1]


def _positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise CodeGenerationError(f"{field_name} must be a positive integer", status_code=400)
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        raise CodeGenerationError(f"{field_name} must be a positive integer", status_code=400) from None
    if parsed <= 0:
        raise CodeGenerationError(f"{field_name} must be a positive integer", status_code=400)
    return parsed


def _training_split(value: Any) -> float:
    if isinstance(value, bool):
        raise CodeGenerationError("training_split must be a number between 0 and 100", status_code=400)
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        raise CodeGenerationError("training_split must be a number between 0 and 100", status_code=400) from None
    if not math.isfinite(parsed) or parsed <= 0 or parsed > 100:
        raise CodeGenerationError("training_split must be a number between 0 and 100", status_code=400)
    return parsed


def _loss_expression(loss: str, from_logits: bool = True) -> str:
    """Return the Python expression string for compiling with the specified loss."""
    from_logits_str = "True" if from_logits else "False"
    if loss == LossFunction.CATEGORICAL_CROSSENTROPY:
        return f"tf.keras.losses.CategoricalCrossentropy(from_logits={from_logits_str})"
    if loss == LossFunction.BINARY_CROSSENTROPY:
        return f"tf.keras.losses.BinaryCrossentropy(from_logits={from_logits_str})"
    if loss == LossFunction.SPARSE_CATEGORICAL_CROSSENTROPY:
        return f"tf.keras.losses.SparseCategoricalCrossentropy(from_logits={from_logits_str})"
    return json.dumps(str(loss))


def generate_code(model_name: str, db: Session) -> str:
    """Generate TensorFlow Python code from a saved model configuration."""
    model_configs = db.exec(select(ModelBasic).where(ModelBasic.model_name == model_name)).first()
    if model_configs is None:
        raise CodeGenerationError(f"Model not found: {model_name}")
    if model_configs.file_id is None:
        raise CodeGenerationError("Dataset not linked to model. Please link a dataset first.", status_code=400)
    file = db.exec(select(DataFile).where(DataFile.id == model_configs.file_id)).first()
    if file is None:
        raise CodeGenerationError(f"Dataset file not found (id={model_configs.file_id})")

    loss = model_configs.loss or default_loss_for_problem_type(model_configs.model_type)
    from_logits = _model_emits_logits(model_name, model_configs)

    data = {
        DATASET: {
            FILE_NAME: _py_str_body(_file_location(file)),
            FILE_TARGET: _py_str_body(model_configs.target_field),
            MODEL_TRAINING_SPLIT: _training_split(model_configs.training_split),
        },
        LEARNING_MODEL: {
            MODEL_JSON_FILE: _py_str_body(model_name + MODEL_GENERATION_TYPE),
            MODEL_OPTIMIZER: _py_str_body(model_configs.optimizer),
            MODEL_METRIC: _py_str_body(model_configs.metric),
            MODEL_EPOCHS: _positive_int(model_configs.epochs, "epochs"),
            MODEL_LOSS: _py_str_body(loss),
            MODEL_LOSS_EXPRESSION: _loss_expression(loss, from_logits=from_logits),
            BATCH_SIZE: _positive_int(model_configs.batch_size or 32, "batch_size"),
            CLASS_WEIGHT_MODE: (
                _py_str_body(model_configs.class_weight_mode) if model_configs.class_weight_mode is not None else None
            ),
        },
    }

    if file.file_type == "zip":
        image_prop = db.exec(select(ImageProperties).where(ImageProperties.id == model_configs.file_id)).first()
        if image_prop:
            effective_image_batch = _positive_int(model_configs.batch_size or image_prop.batch_size or 32, "batch_size")
            data[DATASET].update(
                {
                    IMG_SIZE: _positive_int(image_prop.image_size, "image_size"),
                    BATCH_SIZE: effective_image_batch,
                    COLOR_MODE: _py_str_body(image_prop.color_mode),
                    LABEL_MODE: _py_str_body(resolve_image_label_mode(image_prop.label_mode, loss)),
                }
            )

    logger.debug("Generating code for model type: %s", model_configs.model_type)
    template_loader = FileSystemLoader(searchpath=TEMPLATE_ROOT)
    template_env = Environment(loader=template_loader)
    try:
        template = template_env.get_template(_map_template(model_configs.model_type))
        return template.render(data=data)
    except TemplateNotFound as e:
        logger.error("Template not found for model %r: %s", model_name, e)
        raise CodeGenerationError(f"Code template not found: {e.name}", status_code=500) from e
    except TemplateSyntaxError as e:
        logger.error("Template syntax error in %s:%s: %s", e.filename, e.lineno, e.message)
        raise CodeGenerationError(f"Template syntax error: {e.message}", status_code=500) from e
    except TemplateError as e:
        logger.error("Template render error for model %r: %s", model_name, e)
        raise CodeGenerationError(f"Template rendering failed: {e}", status_code=500) from e


def _map_template(problem_type_id: int | None) -> str:
    """Map a ProblemType enum value to its Jinja2 template path."""
    options = {
        ProblemType.CLASSIFICATION: CODE_TEMPLATE_FOLDER + "multi-class-all-float-classification-csv.py",
        ProblemType.REGRESSION: CODE_TEMPLATE_FOLDER + "linear-regression-all-float.py",
        ProblemType.IMAGE_CLASSIFICATION: CODE_TEMPLATE_FOLDER + "simple-image-classification.py",
    }
    try:
        return options[problem_type_id]
    except KeyError:
        valid = ", ".join(str(int(p)) for p in ProblemType)
        raise ValueError(f"Unknown model type: {problem_type_id!r}. Valid: {valid}") from None


def _file_location(file: DataFile) -> str:
    """Return the dataset path used in the generated training script.

    Returns the original uploaded filename (or the ZIP extraction
    directory name) so the script references a path the user recognises.
    The user places the dataset beside the script; the server-local
    storage path is not embedded in the generated code.
    """
    raw_name = (file.file_name or "").replace("\\", "/")
    safe_name = os.path.basename(raw_name) or "dataset"
    if file.file_type == "zip":
        return safe_name.rsplit(".", 1)[0] or "dataset"
    if file.file_type == "csv" and not safe_name.lower().endswith(".csv"):
        return f"{safe_name}.csv"
    return safe_name
