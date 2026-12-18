"""Static neural network graph architecture comparison service.

Compares two model architectures (IRGraph or ReactFlow canvas) using the
static graph analyzer without importing TensorFlow, reporting parameter/FLOP/
memory deltas, layer type distribution diffs, and per-node changes.
"""

from collections import Counter
from typing import Any

from pydantic import ValidationError

from app.ir.analysis import GraphAnalysis, analyze_canvas, analyze_graph
from app.ir.schema import IRGraph


def _analyze_payload(payload: dict[str, Any], label: str) -> GraphAnalysis:
    """Analyze a graph payload containing either 'graph_ir' or 'canvas'."""
    if not isinstance(payload, dict):
        raise ValueError(f"'{label}' must be a JSON object.")

    if "graph_ir" in payload:
        graph = IRGraph.model_validate(payload["graph_ir"])
        return analyze_graph(graph)

    if "canvas" in payload:
        canvas = payload["canvas"]
        if not isinstance(canvas, dict):
            raise ValueError(f"'{label}.canvas' must be a JSON object.")
        return analyze_canvas(canvas)

    if "nodes" in payload and "edges" in payload:
        return analyze_canvas(payload)

    raise ValueError(f"'{label}' must provide either 'graph_ir' or 'canvas'.")


def _pct_change(base: int, new: int) -> float | None:
    if base == 0:
        return None if new != 0 else 0.0
    return round((new - base) / base * 100.0, 2)


def compare_graph_architectures(graph_a: dict[str, Any], graph_b: dict[str, Any]) -> dict[str, Any]:
    """Compare two model graphs statically and return deltas and node-level diffs."""
    try:
        analysis_a = _analyze_payload(graph_a, "graph_a")
        analysis_b = _analyze_payload(graph_b, "graph_b")
    except ValidationError as exc:
        raise ValueError(f"Invalid graph_ir structure: {exc}") from exc

    summary = {
        "valid_a": analysis_a.ok,
        "valid_b": analysis_b.ok,
        "complete_a": analysis_a.complete,
        "complete_b": analysis_b.complete,
        "layer_count_a": len(analysis_a.nodes),
        "layer_count_b": len(analysis_b.nodes),
        "layer_count_delta": len(analysis_b.nodes) - len(analysis_a.nodes),
        "total_params_a": analysis_a.total_params,
        "total_params_b": analysis_b.total_params,
        "total_params_delta": analysis_b.total_params - analysis_a.total_params,
        "total_params_pct_change": _pct_change(analysis_a.total_params, analysis_b.total_params),
        "trainable_params_a": analysis_a.trainable_params,
        "trainable_params_b": analysis_b.trainable_params,
        "trainable_params_delta": analysis_b.trainable_params - analysis_a.trainable_params,
        "macs_a": analysis_a.macs,
        "macs_b": analysis_b.macs,
        "macs_delta": analysis_b.macs - analysis_a.macs,
        "flops_a": analysis_a.flops,
        "flops_b": analysis_b.flops,
        "flops_delta": analysis_b.flops - analysis_a.flops,
        "size_bytes_a": analysis_a.size_bytes,
        "size_bytes_b": analysis_b.size_bytes,
        "size_bytes_delta": analysis_b.size_bytes - analysis_a.size_bytes,
        "activation_bytes_a": analysis_a.activation_bytes,
        "activation_bytes_b": analysis_b.activation_bytes,
        "activation_bytes_delta": analysis_b.activation_bytes - analysis_a.activation_bytes,
    }

    counts_a = Counter(n.layer_type for n in analysis_a.nodes)
    counts_b = Counter(n.layer_type for n in analysis_b.nodes)
    all_types = sorted(set(counts_a.keys()) | set(counts_b.keys()))
    layer_type_counts = {
        lt: {
            "count_a": counts_a.get(lt, 0),
            "count_b": counts_b.get(lt, 0),
            "delta": counts_b.get(lt, 0) - counts_a.get(lt, 0),
        }
        for lt in all_types
    }

    nodes_a = {n.node_id: n for n in analysis_a.nodes}
    nodes_b = {n.node_id: n for n in analysis_b.nodes}
    ordered_ids = list(dict.fromkeys([n.node_id for n in analysis_a.nodes] + [n.node_id for n in analysis_b.nodes]))

    added: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    modified: list[dict[str, Any]] = []
    unchanged_count = 0

    for nid in ordered_ids:
        na = nodes_a.get(nid)
        nb = nodes_b.get(nid)
        if na is None and nb is not None:
            added.append(
                {
                    "node_id": nid,
                    "layer_type": nb.layer_type,
                    "output_shape": nb.output_shape,
                    "params": nb.params,
                }
            )
        elif nb is None and na is not None:
            removed.append(
                {
                    "node_id": nid,
                    "layer_type": na.layer_type,
                    "output_shape": na.output_shape,
                    "params": na.params,
                }
            )
        elif na is not None and nb is not None:
            if (
                na.layer_type != nb.layer_type
                or na.output_shape != nb.output_shape
                or na.params != nb.params
                or na.macs != nb.macs
            ):
                modified.append(
                    {
                        "node_id": nid,
                        "layer_type_a": na.layer_type,
                        "layer_type_b": nb.layer_type,
                        "output_shape_a": na.output_shape,
                        "output_shape_b": nb.output_shape,
                        "params_a": na.params,
                        "params_b": nb.params,
                        "params_delta": nb.params - na.params,
                    }
                )
            else:
                unchanged_count += 1

    return {
        "summary": summary,
        "layer_type_counts": layer_type_counts,
        "node_diffs": {
            "added": added,
            "removed": removed,
            "modified": modified,
            "unchanged_count": unchanged_count,
        },
    }
