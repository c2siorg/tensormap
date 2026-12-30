from collections import defaultdict

from pydantic import ValidationError

from app.ir.schema import (
    AddParams,
    AvgPool2DParams,
    BatchNormParams,
    ConcatenateParams,
    Conv2DParams,
    DenseParams,
    DropoutParams,
    EmbeddingParams,
    FlattenParams,
    GlobalAvgPool1DParams,
    GlobalAvgPool2DParams,
    GlobalMaxPool2DParams,
    GRUParams,
    InputParams,
    IREdge,
    IRGraph,
    IRNode,
    LSTMParams,
    MaxPool2DParams,
    NodeParams,
    ReshapeParams,
    SimpleRNNParams,
)


class TranslationError(Exception):
    def __init__(self, message, field_name=None):
        super().__init__(message)
        self.field_name = field_name


_PARAM_MODELS = {
    "input": InputParams,
    "dense": DenseParams,
    "flatten": FlattenParams,
    "conv2d": Conv2DParams,
    "maxpool2d": MaxPool2DParams,
    "avgpool2d": AvgPool2DParams,
    "globalavgpool2d": GlobalAvgPool2DParams,
    "globalavgpool1d": GlobalAvgPool1DParams,
    "globalmaxpool2d": GlobalMaxPool2DParams,
    "lstm": LSTMParams,
    "gru": GRUParams,
    "simplernn": SimpleRNNParams,
    "embedding": EmbeddingParams,
    "dropout": DropoutParams,
    "batchnorm": BatchNormParams,
    "reshape": ReshapeParams,
    "concatenate": ConcatenateParams,
    "add": AddParams,
}


def translate_params_to_ir(layer_type: str, raw_params: dict) -> NodeParams:
    """Validates raw params and returns typed NodeParams. Can raise TranslationError.

    This function handles both new IRGraph format and legacy ReactFlow format.
    """
    if layer_type not in _PARAM_MODELS:
        raise TranslationError(f"Unknown layer type: {layer_type}")

    ModelClass = _PARAM_MODELS[layer_type]

    # The canvas sends null for a field the user cleared. Treat it as not set, so optional
    # fields use their default and required ones are still reported as missing.
    params_to_validate = {key: value for key, value in raw_params.items() if value is not None}
    params_to_validate["layer_type"] = layer_type

    # Legacy conversions for specific layer types
    if layer_type == "input" and "shape" not in params_to_validate and "dim-1" in params_to_validate:
        # Convert legacy dim-1 / dim-2 / dim-3 fields into shape spec validated by InputParams
        raw_dims = [params_to_validate.get(key) for key in ("dim-1", "dim-2", "dim-3")]
        non_empty = [str(d).strip() for d in raw_dims if d is not None and str(d).strip() != ""]
        if non_empty:
            params_to_validate["shape"] = ",".join(non_empty)

    if layer_type == "conv2d":
        # Handle legacy format: kernelX/kernelY → kernel_size, filter → filters
        if "filter" in params_to_validate and "filters" not in params_to_validate:
            params_to_validate["filters"] = params_to_validate["filter"]
        if "kernelX" in params_to_validate and "kernel_size" not in params_to_validate:
            params_to_validate["kernel_size"] = params_to_validate["kernelX"]

    if (
        (layer_type == "maxpool2d" or layer_type == "avgpool2d")
        and "stride" in params_to_validate
        and "strides" not in params_to_validate
    ):
        # Handle legacy format: stride → strides
        params_to_validate["strides"] = params_to_validate["stride"]

    try:
        # Pydantic will validate
        params = ModelClass(**params_to_validate)
        return params
    except ValidationError as e:
        # Extract field-level validation errors from Pydantic
        field_errors = []
        for error in e.errors():
            field_name = ".".join(str(loc) for loc in error["loc"])
            field_errors.append(f"{field_name}: {error['msg']}")
        error_msg = f"Validation failed for {layer_type}: {'; '.join(field_errors)}"
        # Use first field name for field_name attribute
        first_field = str(e.errors()[0]["loc"][0]) if e.errors() else None
        raise TranslationError(error_msg, field_name=first_field) from e
    except Exception as e:
        raise TranslationError(f"Unexpected error validating {layer_type}: {str(e)}") from e


def resolve_layer_type(node: dict) -> str:
    """Return the registry layer type of a ReactFlow node.

    Accepts the current ``"<type>Node"`` form, the legacy ``"custom<type>"`` form,
    the generic canvas ``"genericlayer"`` form, and a bare ``layer_type`` inside
    node data or params.

    Raises:
        TranslationError: If the type cannot be determined.
    """
    if not isinstance(node, dict):
        raise TranslationError("Node must be a dictionary")

    ndata = node.get("data") if isinstance(node.get("data"), dict) else {}
    nparams = ndata.get("params") if isinstance(ndata.get("params"), dict) else {}
    raw_type = node.get("type")
    ntype = raw_type.lower().replace("node", "") if isinstance(raw_type, str) else ""

    # Handle legacy "custom" prefix (e.g., "custominput" → "input")
    if ntype.startswith("custom"):
        ntype = ntype[6:]  # Remove "custom" prefix

    # Handle generic canvas nodes carrying layerType on data
    if ntype in ("genericlayer", "generic"):
        ntype = ndata.get("layerType") or nparams.get("layer_type", "")

    # Fallback to layer_type / layerType in params or data
    if not ntype and "layer_type" in nparams:
        ntype = nparams["layer_type"]
    elif not ntype and "layerType" in ndata:
        ntype = ndata["layerType"]
    elif not ntype:
        raise TranslationError(f"Node {node.get('id')}: Unable to determine layer type from node type or params")
    return ntype


def reactflow_to_ir(canvas_json: dict) -> IRGraph:
    if not isinstance(canvas_json, dict):
        raise TranslationError("Canvas payload must be a JSON object")

    raw_nodes = canvas_json.get("nodes")
    if raw_nodes is None:
        raw_nodes = []
    if not isinstance(raw_nodes, list):
        raise TranslationError("Canvas 'nodes' must be a list")

    raw_edges = canvas_json.get("edges")
    if raw_edges is None:
        raw_edges = []
    if not isinstance(raw_edges, list):
        raise TranslationError("Canvas 'edges' must be a list")

    nodes = []
    edges = []

    # Build incoming edges map for Concatenate order
    in_edges_map = defaultdict(list)
    for e in raw_edges:
        if not isinstance(e, dict):
            raise TranslationError("Each edge entry must be a JSON object")
        in_edges_map[e.get("target")].append(e)

    for n in raw_nodes:
        if not isinstance(n, dict):
            raise TranslationError("Each node entry must be a JSON object")
        ndata = n.get("data") if isinstance(n.get("data"), dict) else {}
        nparams = ndata.get("params") if isinstance(ndata.get("params"), dict) else {}
        ntype = resolve_layer_type(n)

        try:
            typed_params = translate_params_to_ir(ntype, nparams)
        except TranslationError as e:
            # Re-raise with node context for better error messages
            raise TranslationError(f"Node {n.get('id')}: {e}", field_name=e.field_name) from e

        pos = n.get("position") if isinstance(n.get("position"), dict) else {"x": 0, "y": 0}

        # Determine input node ids
        in_nodes = [e.get("source") for e in in_edges_map.get(n.get("id"), [])]

        ir_n = IRNode(
            id=n.get("id"),
            node_params=typed_params,
            name=ndata.get("name") or ntype,
            position=pos,
            input_node_ids=in_nodes,
        )
        nodes.append(ir_n)

    for e in raw_edges:
        edges.append(
            IREdge(
                id=e.get("id") or f"{e.get('source')}-{e.get('target')}",
                source_id=e.get("source"),
                target_id=e.get("target"),
                source_handle=e.get("sourceHandle"),
                target_handle=e.get("targetHandle"),
            )
        )

    return IRGraph(version="1.0", nodes=nodes, edges=edges)


def ir_to_keras_build_args(node: IRNode) -> dict:
    """Returns kwargs for Keras layer constructor from typed IR params."""
    params = node.node_params.model_dump()
    params.pop("layer_type", None)

    # Special handling for Input layer: convert shape scalar or list to Keras tuple
    if node.node_params.layer_type == "input" and "shape" in params:
        # Keras Input expects shape as tuple, e.g., (784,) or (28, 28, 3)
        raw_shape = params["shape"]
        params["shape"] = (raw_shape,) if isinstance(raw_shape, int) else tuple(raw_shape)

    # Special handling for Reshape layer: convert target_shape string or list to tuple
    if node.node_params.layer_type == "reshape" and "target_shape" in params:
        raw_target = params["target_shape"]
        if isinstance(raw_target, (list, tuple)):
            parsed_dims = tuple(int(x) for x in raw_target)
        else:
            shape_str = str(raw_target).strip().strip("()[] ")
            parts = [x.strip() for x in shape_str.split(",") if x.strip()]
            if not parts:
                raise TranslationError("Reshape node requires a non-empty target_shape", field_name="target_shape")
            try:
                parsed_dims = tuple(int(x) for x in parts)
            except ValueError as exc:
                raise TranslationError(
                    f"Invalid Reshape target_shape: {raw_target!r}",
                    field_name="target_shape",
                ) from exc
        if not parsed_dims:
            raise TranslationError("Reshape node requires a non-empty target_shape", field_name="target_shape")
        params["target_shape"] = parsed_dims

    if node.node_params.layer_type == "dropout" and "rate" in params:
        # test_ir_build_args_dropout expects {"rate": 0.5}
        return {"rate": params["rate"]}

    return params
