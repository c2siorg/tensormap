"""Pydantic schemas for holdout dataset batch evaluation and prediction."""

from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field


class BatchEvaluationRequest(BaseModel):
    """Request payload to evaluate a trained model against an uploaded dataset."""

    file_id: UUID = Field(..., description="UUID of the uploaded dataset file to evaluate")
    target_field: str | None = Field(
        None, description="Target column name in the dataset (defaults to model's configured target)"
    )
    batch_size: int = Field(256, ge=1, le=2048, description="Batch size for model inference")
    apply_training_preprocessing: bool | None = Field(
        None,
        description=(
            "Apply the preprocessing recorded on the training dataset before predicting. "
            "Defaults to applying it unless this dataset was preprocessed itself."
        ),
    )


class PreprocessingReplaySummary(BaseModel):
    """Whether the training dataset's preprocessing was applied to the scored rows."""

    applied: bool
    reason: str | None = Field(None, description="Why the preprocessing was not applied")
    steps: list[str] = Field(default_factory=list, description="Steps applied, in order")
    warnings: list[str] = Field(default_factory=list)


class TopErrorSample(BaseModel):
    """Detailed record of a misclassified or high-residual sample from evaluation."""

    index: int = Field(..., description="Zero-based row index in the evaluation dataset")
    features: dict[str, Any] = Field(..., description="Input feature values for this sample")
    actual_label: str = Field(..., description="Ground truth target value or class label")
    predicted_label: str = Field(..., description="Predicted target value or class label")
    confidence: float | None = Field(None, description="Prediction probability/confidence (classification only)")
    loss_or_residual: float = Field(..., description="Error magnitude: confidence of false class or absolute residual")


class BatchEvaluationResponse(BaseModel):
    """Comprehensive evaluation scorecard on the holdout dataset."""

    job_id: str
    file_id: str
    problem_type: str
    total_samples: int
    evaluated_at: str
    metrics: dict[str, Any]
    top_errors: list[TopErrorSample]
    preprocessing: PreprocessingReplaySummary | None = None


class BatchPredictionRequest(BaseModel):
    """Request payload to generate batch predictions on an unlabelled or test dataset."""

    file_id: UUID = Field(..., description="UUID of the dataset file to predict")
    batch_size: int = Field(256, ge=1, le=2048, description="Batch size for model inference")
    apply_training_preprocessing: bool | None = Field(
        None,
        description=(
            "Apply the preprocessing recorded on the training dataset before predicting. "
            "Defaults to applying it unless this dataset was preprocessed itself."
        ),
    )


class BatchPredictionResponse(BaseModel):
    """Summary and preview rows of generated batch predictions."""

    job_id: str
    file_id: str
    problem_type: str
    total_rows: int
    columns: list[str]
    preview_rows: list[dict[str, Any]]
    preprocessing: PreprocessingReplaySummary | None = None
