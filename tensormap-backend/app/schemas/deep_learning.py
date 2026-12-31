"""Request schemas for model validation, code generation, and training endpoints."""

import uuid as uuid_pkg
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.shared.enums import LossFunction, Metric, Optimizer


# --- "code" sub-models ---
class DatasetConfig(BaseModel):
    """Dataset parameters for model training (file, target, split)."""

    file_id: uuid_pkg.UUID
    target_field: str | None = None  # null for image classification
    training_split: float = Field(gt=0, lt=100)


class DLModelConfig(BaseModel):
    """Training hyperparameters (optimizer, metric, epochs)."""

    model_name: str = Field(min_length=1)
    optimizer: Optimizer
    metric: Metric
    epochs: int = Field(gt=0)
    class_weight_mode: Literal["balanced"] | None = None


class CodeConfig(BaseModel):
    """Combined dataset and model configuration for code generation."""

    dataset: DatasetConfig
    dl_model: DLModelConfig
    problem_type_id: int = Field(ge=1, le=3)


# --- "model" (ReactFlow graph) sub-models ---
class NodeData(BaseModel):
    """Per-node parameters from the ReactFlow canvas."""

    params: dict[str, Any]  # varies per node type; validated downstream by model_generation + TensorFlow


class NodePosition(BaseModel):
    """X/Y canvas coordinates for a ReactFlow node."""

    x: float
    y: float


class GraphNode(BaseModel):
    """A single node in the ReactFlow model graph."""

    id: str
    type: str
    data: NodeData
    position: NodePosition | None = None


class GraphEdge(BaseModel):
    """A directed edge between two nodes in the model graph."""

    source: str
    target: str


class ModelGraph(BaseModel):
    """Complete ReactFlow graph with nodes, edges, and a model name."""

    nodes: list[GraphNode] = Field(min_length=1)
    edges: list[GraphEdge]
    model_name: str = Field(min_length=1)


# --- Top-level request schemas ---
class ModelValidateRequest(BaseModel):
    """Request body for validating and saving a model from the canvas."""

    model: ModelGraph
    code: CodeConfig
    project_id: uuid_pkg.UUID | None = None


class ModelNameRequest(BaseModel):
    """Request body referencing a saved model by name."""

    model_name: str
    project_id: uuid_pkg.UUID | None = None


class ModelSaveRequest(BaseModel):
    """Request body for saving model architecture only (no training config)."""

    model: ModelGraph
    model_name: str = Field(min_length=1)
    project_id: uuid_pkg.UUID | None = None


class TrainingConfigRequest(BaseModel):
    """Request body for setting training configuration on a saved model."""

    model_name: str = Field(min_length=1)
    file_id: uuid_pkg.UUID
    target_field: str | None = None
    training_split: float = Field(gt=0, lt=100)
    problem_type_id: int = Field(ge=1, le=3)
    optimizer: Optimizer
    metric: Metric
    epochs: int = Field(gt=0)
    batch_size: int = Field(default=32, gt=0)
    # Optional so clients that predate the field keep working; the service
    # falls back to the problem-type default when it is omitted.
    loss: LossFunction | None = None
    class_weight_mode: Literal["balanced"] | None = None
    project_id: uuid_pkg.UUID | None = None


class ModelCloneRequest(BaseModel):
    """Request body for cloning a saved model under a new name."""

    model_name: str = Field(min_length=1, max_length=100)
    project_id: uuid_pkg.UUID | None = None
    include_training_config: bool = True


class TemplateTrainingConfig(BaseModel):
    """Validated subset of portable training hyperparameters inside a model template."""

    optimizer: Optimizer | None = None
    metric: Metric | None = None
    epochs: int | None = Field(default=None, gt=0)
    batch_size: int | None = Field(default=None, gt=0)
    loss: LossFunction | None = None
    class_weight_mode: Literal["balanced"] | None = None


class ModelTemplateImportRequest(BaseModel):
    """Request body for importing a portable model architecture template JSON."""

    model_name: str = Field(min_length=1, max_length=100)
    project_id: uuid_pkg.UUID | None = None
    schema_version: str = Field(default="1.0")
    model_type: int | None = Field(default=None, ge=1, le=3)
    graph_json: dict[str, Any] | None = None
    graph_ir: dict[str, Any] | None = None
    training_config: TemplateTrainingConfig | None = None
