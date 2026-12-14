from enum import IntEnum, StrEnum


class ProblemType(IntEnum):
    """Supported ML problem types for model training."""

    CLASSIFICATION = 1
    REGRESSION = 2
    IMAGE_CLASSIFICATION = 3


class Optimizer(StrEnum):
    """Supported Keras optimizers in TensorMap."""

    ADAM = "adam"
    SGD = "sgd"
    RMSPROP = "rmsprop"
    ADAGRAD = "adagrad"
    ADAMW = "adamw"


class Metric(StrEnum):
    """Supported Keras evaluation metrics in TensorMap."""

    ACCURACY = "accuracy"
    MSE = "mse"


class LossFunction(StrEnum):
    """Keras loss functions a user can pick on the Training page."""

    SPARSE_CATEGORICAL_CROSSENTROPY = "sparse_categorical_crossentropy"
    CATEGORICAL_CROSSENTROPY = "categorical_crossentropy"
    BINARY_CROSSENTROPY = "binary_crossentropy"
    MEAN_SQUARED_ERROR = "mean_squared_error"
    MEAN_ABSOLUTE_ERROR = "mean_absolute_error"
    HUBER = "huber"


CLASSIFICATION_LOSSES = frozenset(
    {
        LossFunction.SPARSE_CATEGORICAL_CROSSENTROPY,
        LossFunction.CATEGORICAL_CROSSENTROPY,
        LossFunction.BINARY_CROSSENTROPY,
    }
)
REGRESSION_LOSSES = frozenset({LossFunction.MEAN_SQUARED_ERROR, LossFunction.MEAN_ABSOLUTE_ERROR, LossFunction.HUBER})


def metrics_for_problem_type(problem_type: int) -> frozenset[Metric]:
    """Metrics that measure the selected problem type."""
    if problem_type in (ProblemType.CLASSIFICATION, ProblemType.IMAGE_CLASSIFICATION):
        return frozenset({Metric.ACCURACY})
    return frozenset({Metric.MSE})


def losses_for_problem_type(problem_type: int) -> frozenset[LossFunction]:
    """Losses that make sense for a problem type; the Training page offers all of them."""
    if problem_type in (ProblemType.CLASSIFICATION, ProblemType.IMAGE_CLASSIFICATION):
        return CLASSIFICATION_LOSSES
    return REGRESSION_LOSSES


def default_loss_for_problem_type(problem_type: int | None) -> str:
    """Return the default loss function name for a given problem type."""
    if problem_type in (ProblemType.CLASSIFICATION, ProblemType.IMAGE_CLASSIFICATION):
        return LossFunction.SPARSE_CATEGORICAL_CROSSENTROPY.value
    return LossFunction.MEAN_SQUARED_ERROR.value


CLASSIFICATION_METRICS = frozenset({Metric.ACCURACY})
REGRESSION_METRICS = frozenset({Metric.MSE})


def metrics_for_problem_type(problem_type: int | None) -> frozenset[Metric]:
    """Return the allowed metrics for a given problem type."""
    if problem_type in (ProblemType.CLASSIFICATION, ProblemType.IMAGE_CLASSIFICATION):
        return CLASSIFICATION_METRICS
    return REGRESSION_METRICS


def validate_metric_for_problem_type(metric_value: str | None, problem_type: int | None) -> str | None:
    """Return an error message if metric_value is unsupported or incompatible with problem_type."""
    try:
        metric_enum = Metric(metric_value)
    except ValueError:
        valid_metrics = ", ".join(sorted(m.value for m in Metric))
        return f"Metric {metric_value!r} is not supported. Choose one of: {valid_metrics}."

    allowed_metrics = metrics_for_problem_type(problem_type)
    if metric_enum not in allowed_metrics:
        kind = "classification" if allowed_metrics is CLASSIFICATION_METRICS else "regression"
        allowed = ", ".join(sorted(x.value for x in allowed_metrics))
        return f"Metric {metric_value!r} cannot be used for {kind}. Choose one of: {allowed}."
    return None
