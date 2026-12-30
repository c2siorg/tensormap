from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError

from app.ir.analysis import GraphAnalysis, analyze_canvas, analyze_graph
from app.ir.schema import IRGraph, validate_ir_graph
from app.layers.registry import LAYER_CATEGORIES, LAYER_REGISTRY, get_layers_by_category
from app.services.graph_comparison import compare_graph_architectures
from app.shared.logging_config import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/layers", tags=["layers"])


@router.get("/")
async def get_layer_registry(
    category: str | None = Query(None, description="Optional category filter"),
    q: str | None = Query(None, description="Case-insensitive search on layer name or description"),
):
    """
    Returns the layer registry grouped by category, with optional filtering.
    """
    layers_by_cat = get_layers_by_category()
    cat_filter = category.strip().lower() if category else None
    search_term = q.strip().lower() if q else None

    filtered_layers: dict[str, list[dict[str, Any]]] = {}
    for cat, specs in layers_by_cat.items():
        if cat_filter and cat.lower() != cat_filter:
            continue
        matched = []
        for spec in specs:
            if search_term:
                haystack = f"{spec.type_key} {spec.display_name} {spec.description}".lower()
                if search_term not in haystack:
                    continue
            matched.append(spec.to_api_dict())
        if matched or (not search_term and cat_filter):
            filtered_layers[cat] = matched

    return {
        "categories": [c for c in LAYER_CATEGORIES if c in filtered_layers]
        if (cat_filter or search_term)
        else LAYER_CATEGORIES,
        "layers": filtered_layers,
    }


class GraphValidationResponse(BaseModel):
    """Typed response model for POST /layers/validate-graph."""

    valid: bool
    errors: list[dict[str, Any]] | None = None


@router.post(
    "/validate-graph",
    response_model=GraphValidationResponse,
    response_model_exclude_none=True,
    responses={400: {"model": GraphValidationResponse}},
)
async def validate_graph_endpoint(body: dict[str, Any]):
    """
    Receives {"graph_ir": {...}}
    Deserializes to IRGraph -> validate_topology -> returns {valid: bool, errors: [...]}
    """
    if "graph_ir" not in body:
        raise HTTPException(status_code=400, detail="Missing 'graph_ir' in request body.")
    graph_ir_data = body["graph_ir"]

    try:
        graph = IRGraph.model_validate(graph_ir_data)
    except ValidationError as e:
        raise HTTPException(status_code=422, detail=e.errors()) from e

    try:
        errors = validate_ir_graph(graph)
        if errors:
            payload = GraphValidationResponse(valid=False, errors=[err.to_dict() for err in errors])
            return JSONResponse(status_code=400, content=payload.model_dump())
        return GraphValidationResponse(valid=True)
    except Exception as e:
        logger.exception("Unexpected error during graph validation")
        raise HTTPException(status_code=500, detail="Graph validation failed.") from e


@router.post("/analyze-graph", response_model=GraphAnalysis)
async def analyze_graph_endpoint(body: dict[str, Any]):
    """
    Statically analyses a graph without building it in TensorFlow.

    Receives either {"graph_ir": {...}} (a validated IRGraph) or {"canvas": {"nodes": [...], "edges": [...]}}
    (a ReactFlow payload, which may still contain nodes with invalid parameters).

    Always returns 200 with the analysis: per-node output shapes and parameter counts, model totals, and
    diagnostics naming the layer that causes each problem. An invalid graph is a result, not an HTTP error.
    """
    if "graph_ir" in body:
        try:
            return analyze_graph(IRGraph.model_validate(body["graph_ir"]))
        except ValidationError as e:
            raise HTTPException(status_code=422, detail=e.errors()) from e
    canvas = body.get("canvas")
    if not isinstance(canvas, dict):
        raise HTTPException(status_code=400, detail="Provide either 'graph_ir' or 'canvas' in the request body.")
    return analyze_canvas(canvas)


@router.post("/compare-graphs")
async def compare_graphs_endpoint(body: dict[str, Any]):
    """Statically compare two model architectures ('graph_a' and 'graph_b')."""
    if "graph_a" not in body or "graph_b" not in body:
        raise HTTPException(status_code=400, detail="Provide both 'graph_a' and 'graph_b' in the request body.")
    try:
        comparison = compare_graph_architectures(body["graph_a"], body["graph_b"])
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {"success": True, "message": "Graph comparison completed successfully", "data": comparison}


_MAX_BATCH_CANDIDATES = 10


@router.post("/analyze-graph/batch", response_model=list[GraphAnalysis])
async def analyze_graph_batch_endpoint(body: dict[str, Any]):
    """Statically analyse up to 10 candidate graph_ir / canvas payloads in one request."""
    candidates = body.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise HTTPException(status_code=400, detail="Provide a non-empty 'candidates' list in the request body.")
    if len(candidates) > _MAX_BATCH_CANDIDATES:
        raise HTTPException(
            status_code=400,
            detail=f"At most {_MAX_BATCH_CANDIDATES} candidates may be analyzed per batch request.",
        )

    results: list[GraphAnalysis] = []
    for idx, item in enumerate(candidates):
        if not isinstance(item, dict):
            raise HTTPException(status_code=400, detail=f"Candidate at index {idx} must be an object.")
        if "graph_ir" in item:
            try:
                results.append(analyze_graph(IRGraph.model_validate(item["graph_ir"])))
            except ValidationError as e:
                raise HTTPException(
                    status_code=422,
                    detail={"candidate_index": idx, "errors": e.errors(include_context=False)},
                ) from e
        elif isinstance(item.get("canvas"), dict):
            results.append(analyze_canvas(item["canvas"]))
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Candidate at index {idx} must provide either 'graph_ir' or 'canvas'.",
            )
    return results


@router.get("/{type_key}")
async def get_layer_spec(type_key: str):
    """
    Returns single LayerSpec as JSON.
    Returns 404 if type_key not found.
    """
    if type_key not in LAYER_REGISTRY:
        raise HTTPException(status_code=404, detail=f"Layer type '{type_key}' not found.")
    return LAYER_REGISTRY[type_key].to_api_dict()
