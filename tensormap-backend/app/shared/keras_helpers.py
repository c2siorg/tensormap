"""Keras model introspection helpers compatible with both Keras 2 and Keras 3."""

from typing import Any


def _normalize_shape(shape: Any) -> tuple[int | None, ...] | None:
    """Convert a TensorShape or sequence into a tuple of ints and Nones.

    Returns ``None`` for mocked objects or non-shape values.
    """
    if shape is None:
        return None
    if not isinstance(shape, (tuple, list)) and not (
        hasattr(shape, "as_list") and isinstance(getattr(shape, "rank", None), int)
    ):
        return None

    dims: list[int | None] = []
    for dim in shape:
        if dim is None:
            dims.append(None)
        elif isinstance(dim, bool):
            return None
        elif isinstance(dim, int):
            dims.append(dim)
        else:
            val = getattr(dim, "value", None)
            if isinstance(val, int) and not isinstance(val, bool):
                dims.append(val)
            else:
                return None
    return tuple(dims)


def _shape_from_tensor_or_sequence(value: Any) -> tuple[int | None, ...] | list[tuple[int | None, ...]] | None:
    """Extract normalized shape(s) from a KerasTensor or sequence of tensors."""
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        shapes: list[tuple[int | None, ...]] = []
        for item in value:
            norm = _normalize_shape(getattr(item, "shape", None))
            if norm is not None:
                shapes.append(norm)
        if not shapes:
            return None
        return shapes[0] if len(shapes) == 1 else shapes
    return _normalize_shape(getattr(value, "shape", None))


def extract_layer_output_shape(layer: Any) -> tuple[int | None, ...] | list[Any] | None:
    """Return a layer's output shape across Keras 3 and Keras 2 models.

    Keras 3 removed ``Layer.output_shape``, exposing shapes on ``layer.output``
    and inbound node output tensors instead. Explicit ``tuple``/``list`` values
    on ``layer.output_shape`` (Keras 2 or test stubs) remain supported.
    """
    raw_output_shape = getattr(layer, "output_shape", None)
    if isinstance(raw_output_shape, tuple):
        return _normalize_shape(raw_output_shape) or raw_output_shape
    if isinstance(raw_output_shape, list):
        return [list(_normalize_shape(s) or s) if isinstance(s, tuple) else s for s in raw_output_shape]

    try:
        output_attr = getattr(layer, "output", None)
    except AttributeError:
        output_attr = None

    resolved = _shape_from_tensor_or_sequence(output_attr)
    if resolved is not None:
        return resolved

    inbound_nodes = getattr(layer, "_inbound_nodes", None)
    if isinstance(inbound_nodes, (list, tuple)) and inbound_nodes:
        out_tensors = getattr(inbound_nodes[-1], "output_tensors", None)
        return _shape_from_tensor_or_sequence(out_tensors)

    return None


def format_layer_output_shape(layer: Any) -> str:
    """Return a human-readable string of a layer's output shape or ``'unknown'``."""
    shape = extract_layer_output_shape(layer)
    if shape is None:
        return "unknown"
    return str(shape)
