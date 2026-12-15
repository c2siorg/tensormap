/**
 * Supported loss functions for model training and display label formatting.
 *
 * Values must match the `LossFunction` enum on the backend (`app/shared/enums.py`).
 * @module
 */

export const lossOptions = [
  {
    group: "Classification",
    label: "Sparse Categorical Crossentropy",
    value: "sparse_categorical_crossentropy",
  },
  {
    group: "Classification",
    label: "Categorical Crossentropy",
    value: "categorical_crossentropy",
  },
  {
    group: "Classification",
    label: "Binary Crossentropy",
    value: "binary_crossentropy",
  },
  {
    group: "Regression",
    label: "Mean Squared Error",
    value: "mean_squared_error",
  },
  {
    group: "Regression",
    label: "Mean Absolute Error",
    value: "mean_absolute_error",
  },
  {
    group: "Regression",
    label: "Huber",
    value: "huber",
  },
];

export const LOSS_LABELS = Object.fromEntries(
  lossOptions.map(({ value, label }) => [value, label]),
);

export function formatLossLabel(loss) {
  if (typeof loss !== "string") return "-";
  const trimmed = loss.trim();
  if (!trimmed) return "-";
  if (Object.prototype.hasOwnProperty.call(LOSS_LABELS, trimmed)) {
    return LOSS_LABELS[trimmed];
  }
  const normalized = trimmed.toLowerCase();
  if (Object.prototype.hasOwnProperty.call(LOSS_LABELS, normalized)) {
    return LOSS_LABELS[normalized];
  }
  return trimmed
    .split(/[_\s]+/)
    .filter(Boolean)
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1).toLowerCase())
    .join(" ");
}
