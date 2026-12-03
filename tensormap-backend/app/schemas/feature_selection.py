from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class RelevanceTier(StrEnum):
    """Relevance and predictive value tier of a candidate feature."""

    CRITICAL = "CRITICAL"
    INFORMATIVE = "INFORMATIVE"
    WEAK = "WEAK"
    CONSTANT_OR_REDUNDANT = "CONSTANT_OR_REDUNDANT"


class FeatureMetricItem(BaseModel):
    """Detailed statistical and information-theoretic metrics for a single feature."""

    feature: str = Field(description="Name of the candidate feature column")
    mutual_info: float = Field(description="Estimated mutual information between feature and target (>= 0.0)")
    f_statistic: float | None = Field(
        default=None,
        description="ANOVA F-statistic (classification) or F-regression statistic (regression)",
    )
    p_value: float | None = Field(
        default=None,
        description="Associated p-value for the F-statistic test (null hypothesis of no association)",
    )
    variance: float = Field(description="Sample variance of feature values")
    normalized_score: float = Field(
        ge=0.0,
        le=100.0,
        description="Normalized mutual-information importance score scaled from 0.0 to 100.0",
    )
    tier: RelevanceTier = Field(description="Categorical relevance tier based on normalized score and constancy")
    is_constant: bool = Field(default=False, description="True if feature has zero or near-zero relative variance")
    is_high_cardinality: bool = Field(
        default=False,
        description="True if categorical feature is high-cardinality/ID-like and excluded from MI scoring",
    )
    suggested_action: str = Field(description="Automated recommendation for this feature: 'keep', 'review', or 'prune'")


class FeatureSelectionAnalyzeRequest(BaseModel):
    """Request payload to analyze feature relevance for a dataset."""

    target_field: str | None = Field(
        default=None,
        description="Target column name. If omitted, uses active target from DataProcess or ModelBasic.",
    )
    problem_type: Literal["classification", "regression"] | None = Field(
        default=None,
        description="Optional problem type override ('classification' or 'regression'). Auto-inferred if omitted.",
    )
    n_neighbors: int = Field(
        default=3,
        ge=1,
        le=50,
        description="Number of neighbors for k-NN mutual information estimation",
    )


class FeatureSelectionAnalyzeResponse(BaseModel):
    """Complete feature relevance diagnostic report."""

    file_id: str = Field(description="Dataset file UUID")
    target_field: str = Field(description="Target column evaluated against")
    problem_type: str = Field(description="Resolved problem type ('classification' or 'regression')")
    total_samples: int = Field(description="Total valid non-null rows analyzed")
    total_features: int = Field(description="Total candidate predictive features analyzed")
    critical_features_count: int = Field(description="Count of features in CRITICAL tier")
    informative_features_count: int = Field(description="Count of features in INFORMATIVE tier")
    weak_features_count: int = Field(description="Count of features in WEAK tier")
    constant_features_count: int = Field(description="Count of features that are constant or zero-variance")
    features: list[FeatureMetricItem] = Field(description="Features ranked by normalized importance score")


class ApplyFeatureSelectionRequest(BaseModel):
    """Request payload to prune dataset down to selected features."""

    selected_features: list[str] | None = Field(
        default=None,
        description="Explicit list of feature column names to retain in the dataset",
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        description="Automatically retain the top K highest scoring features",
    )
    min_score: float | None = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Automatically retain all features with normalized importance score >= min_score",
    )
    target_field: str | None = Field(
        default=None,
        description="Optional target column name to override DataProcess or ModelBasic target",
    )
    problem_type: Literal["classification", "regression"] | None = Field(
        default=None,
        description="Optional problem type override ('classification' or 'regression')",
    )
    n_neighbors: int = Field(
        default=3,
        ge=1,
        le=50,
        description="Number of neighbors for k-NN mutual information estimation if top_k or min_score is used",
    )


class ApplyFeatureSelectionResponse(BaseModel):
    """Result of pruning dataset down to selected features."""

    file_id: str = Field(description="Dataset file UUID")
    target_field: str = Field(description="Target column preserved in the dataset")
    retained_features: list[str] = Field(description="List of feature columns retained in updated dataset")
    dropped_features: list[str] = Field(description="List of feature columns dropped from dataset")
    total_columns_remaining: int = Field(description="Total column count in modified CSV (features + target)")
    backup_created: bool = Field(
        description="True when a .bak snapshot of the dataset immediately before this prune was written"
    )
    message: str = Field(description="Human-readable result summary")


class RestoreFeatureSelectionResponse(BaseModel):
    """Result of restoring dataset from the latest pre-pruning backup."""

    file_id: str = Field(description="Dataset file UUID")
    restored: bool = Field(description="True if the dataset was restored from its latest .bak backup")
    total_columns: int = Field(description="Total columns restored in dataset")
    total_rows: int = Field(description="Total rows in restored dataset")
    message: str = Field(description="Human-readable result summary")
