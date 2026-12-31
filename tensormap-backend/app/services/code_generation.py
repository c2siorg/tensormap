import json
import os
import uuid
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

from jinja2 import Environment, FileSystemLoader, TemplateError, TemplateNotFound, TemplateSyntaxError
from sqlalchemy import func
from sqlmodel import Session, col, select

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
from app.shared.enums import (
    CLASSIFICATION_LOSSES,
    LossFunction,
    Metric,
    Optimizer,
    ProblemType,
    default_loss_for_problem_type,
)
from app.shared.logging_config import get_logger

logger = get_logger(__name__)

_PROJECT_README = """# TensorMap training project

This project trains a fresh model using the saved CSV classifier configuration.
It requires Python 3.12 and does not need a running TensorMap server.
The CPU environment was tested on Windows x86-64 with the Microsoft Visual C++
Redistributable. Installation requires compatible wheels for your platform.

1. Extract the ZIP and open a terminal in the extracted folder.
2. In a fresh Python 3.12 environment, run
   `python -m pip install --only-binary=:all: -r requirements.txt`.
3. Copy the CSV used to configure the model into this folder as `dataset.csv`, then
   run `python train.py`. To use a CSV elsewhere, run `python train.py --data /path/to/your.csv`.
4. The result is `trained_model.keras`, saved next to `train.py`.

The ZIP contains the model architecture and training code. You supply the data.
"""

# Tested standalone CPU dependencies. Keep the Keras and NumPy pins compatible
# with TensorFlow 2.16 and verify installation before changing these versions.
_PROJECT_REQUIREMENTS = """tensorflow==2.16.2
keras==3.15.1
numpy==1.26.4
pandas==3.0.6
protobuf==4.25.9
"""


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


def _loss_expression(loss: str, from_logits: bool = True) -> str:
    """Return the Python expression string for compiling with the specified loss."""
    from_logits_str = "True" if from_logits else "False"
    if loss == LossFunction.CATEGORICAL_CROSSENTROPY:
        return f"tf.keras.losses.CategoricalCrossentropy(from_logits={from_logits_str})"
    if loss == LossFunction.BINARY_CROSSENTROPY:
        return f"tf.keras.losses.BinaryCrossentropy(from_logits={from_logits_str})"
    if loss == LossFunction.SPARSE_CATEGORICAL_CROSSENTROPY:
        return f"tf.keras.losses.SparseCategoricalCrossentropy(from_logits={from_logits_str})"
    return f'"{loss}"'


def generate_code(model_name: str, db: Session) -> str:
    """Generate TensorFlow Python code from a saved model configuration."""
    model, file = _load_code_inputs(model_name, db)
    return _render_training_code(model_name, db, model, file, from_logits=_model_emits_logits(model_name, model))


def has_training_project_config(model: ModelBasic) -> bool:
    """Check the saved configuration used by the export endpoint."""
    return (
        model.model_type == ProblemType.CLASSIFICATION
        and model.file_id is not None
        and bool(model.target_field)
        and model.optimizer in Optimizer
        and model.metric == Metric.ACCURACY
        and (model.loss is None or model.loss in CLASSIFICATION_LOSSES)
        and model.class_weight_mode in (None, "balanced")
        and (model.epochs or 0) >= 1
        and (model.batch_size is None or model.batch_size >= 1)
        and 0 < (model.training_split or 0) < 100
    )


def has_model_name_alias(model: ModelBasic, db: Session) -> bool:
    """Check whether another legacy row may share this model's JSON filename."""
    alias = db.exec(
        select(ModelBasic.id).where(
            func.lower(ModelBasic.model_name) == model.model_name.lower(), col(ModelBasic.id) != model.id
        )
    ).first()
    return alias is not None


def generate_training_project(model_name: str, project_id: uuid.UUID, db: Session) -> bytes:
    """Package a saved CSV classifier so it can train outside TensorMap."""
    model, file = _load_code_inputs(model_name, db, project_id)
    if model.model_type != ProblemType.CLASSIFICATION or file.file_type != "csv":
        raise CodeGenerationError("Training projects currently support CSV classification only.", 400)
    if file.project_id is not None and file.project_id != project_id:
        raise CodeGenerationError("Dataset file does not belong to this project.", 400)
    if not has_training_project_config(model):
        raise CodeGenerationError("Save a valid training configuration before downloading a training project.", 400)

    if has_model_name_alias(model, db):
        raise CodeGenerationError(
            "Model name conflicts with another saved model. Save the architecture under a unique name.", 409
        )

    architecture, from_logits = _read_training_project_architecture(model_name)
    script = _render_training_code(model_name, db, model, file, from_logits=from_logits, standalone=True)

    archive = BytesIO()
    with ZipFile(archive, mode="w", compression=ZIP_DEFLATED) as bundle:
        bundle.writestr("train.py", script)
        bundle.writestr("model.json", architecture)
        bundle.writestr("requirements.txt", _PROJECT_REQUIREMENTS)
        bundle.writestr("README.md", _PROJECT_README)
    return archive.getvalue()


def _read_training_project_architecture(model_name: str) -> tuple[str, bool]:
    message = "Model architecture is unavailable. Save the model again."
    filename = model_name + MODEL_GENERATION_TYPE
    if os.path.basename(filename) != filename:
        raise CodeGenerationError(message)
    try:
        model_path = _resolve_safe_model_json_path(model_name)
        if not os.path.isfile(model_path):
            raise FileNotFoundError(model_path)
        with open(model_path, encoding="utf-8") as stream:
            architecture = stream.read()
        config = json.loads(architecture)
        if not isinstance(config, dict) or not config.get("class_name") or not isinstance(config.get("config"), dict):
            raise ValueError("Invalid model architecture")
        return architecture, _emits_logits(config)
    except (CodeGenerationError, OSError, ValueError, RuntimeError, TypeError, AttributeError, LookupError) as exc:
        raise CodeGenerationError(message) from exc


def _load_code_inputs(model_name: str, db: Session, project_id: uuid.UUID | None = None) -> tuple[ModelBasic, DataFile]:
    model_configs = db.exec(select(ModelBasic).where(ModelBasic.model_name == model_name)).first()
    if model_configs is None:
        raise CodeGenerationError(f"Model not found: {model_name}")
    if project_id is not None and model_configs.project_id != project_id:
        raise CodeGenerationError("Model not found in this project")
    if model_configs.file_id is None:
        raise CodeGenerationError("Dataset not linked to model. Please link a dataset first.", status_code=400)
    file = db.exec(select(DataFile).where(DataFile.id == model_configs.file_id)).first()
    if file is None:
        raise CodeGenerationError(f"Dataset file not found (id={model_configs.file_id})")
    return model_configs, file


def _render_training_code(
    model_name: str,
    db: Session,
    model_configs: ModelBasic,
    file: DataFile,
    *,
    from_logits: bool,
    standalone: bool = False,
) -> str:
    loss = model_configs.loss or default_loss_for_problem_type(model_configs.model_type)

    data = {
        DATASET: {
            FILE_NAME: _file_location(file),
            FILE_TARGET: model_configs.target_field,
            MODEL_TRAINING_SPLIT: model_configs.training_split,
        },
        LEARNING_MODEL: {
            MODEL_JSON_FILE: model_name + MODEL_GENERATION_TYPE,
            MODEL_OPTIMIZER: model_configs.optimizer,
            MODEL_METRIC: model_configs.metric,
            MODEL_EPOCHS: model_configs.epochs,
            MODEL_LOSS: loss,
            MODEL_LOSS_EXPRESSION: _loss_expression(loss, from_logits=from_logits),
            BATCH_SIZE: model_configs.batch_size or 32,
            CLASS_WEIGHT_MODE: model_configs.class_weight_mode,
        },
    }

    if file.file_type == "zip":
        image_prop = db.exec(select(ImageProperties).where(ImageProperties.id == model_configs.file_id)).first()
        if image_prop:
            effective_image_batch = model_configs.batch_size or image_prop.batch_size or 32
            data[DATASET].update(
                {
                    IMG_SIZE: image_prop.image_size,
                    BATCH_SIZE: effective_image_batch,
                    COLOR_MODE: image_prop.color_mode,
                    LABEL_MODE: resolve_image_label_mode(image_prop.label_mode, loss),
                }
            )

    logger.debug("Generating code for model type: %s", model_configs.model_type)
    template_loader = FileSystemLoader(searchpath=TEMPLATE_ROOT)
    template_env = Environment(loader=template_loader)
    try:
        template_name = _map_template(model_configs.model_type)
        if standalone:
            return template_env.get_template(CODE_TEMPLATE_FOLDER + "standalone-training.py.j2").render(
                data=data, classifier_template=template_name, target_literal=repr(model_configs.target_field)
            )
        return template_env.get_template(template_name).render(data=data)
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
