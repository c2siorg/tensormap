"""Static neural network graph architecture comparison service.

Compares two model architectures (IRGraph or ReactFlow canvas) using the
static graph analyzer without importing TensorFlow, reporting parameter/FLOP/
memory deltas, layer type distribution diffs, and per-node changes.
"""

from collections import Counter, defaultdict
from typing import Any

from pydantic import ValidationError

from app.ir.analysis import GraphAnalysis, analyze_canvas, analyze_graph
from app.ir.analysis.analyzer import normalize_edge_endpoint
from app.ir.schema import IRGraph
from app.ir.translator import TranslationError, resolve_layer_type, translate_params_to_ir


def _analyze_payload(
    payload: dict[str, Any], label: str
) -> tuple[GraphAnalysis, dict[str, dict[str, Any]], dict[str, list[tuple[str, str, str]]]]:
    """Analyze a graph payload and return (analysis, normalized_configs, incoming_edges)."""
    if not isinstance(payload, dict):
        raise ValueError(f"'{label}' must be a JSON object.")

    if "graph_ir" in payload:
        try:
            graph = IRGraph.model_validate(payload["graph_ir"])
        except ValidationError as exc:
            raise ValueError(f"Invalid '{label}.graph_ir' structure: {exc}") from exc
        configs = {
            n.id: {
                "layer_type": n.node_params.layer_type,
                "params": n.node_params.model_dump(mode="json"),
            }
            for n in graph.nodes
        }
        incoming: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        for e in graph.edges:
            incoming[e.target_id].append((str(e.source_id), str(e.source_handle or ""), str(e.target_handle or "")))
        return analyze_graph(graph), configs, dict(incoming)

    if "canvas" in payload:
        canvas = payload["canvas"]
        if not isinstance(canvas, dict):
            raise ValueError(f"'{label}.canvas' must be a JSON object.")
        return _analyze_canvas_with_signatures(canvas)

    if "nodes" in payload and "edges" in payload:
        return _analyze_canvas_with_signatures(payload)

    raise ValueError(f"'{label}' must provide either 'graph_ir' or 'canvas'.")


def _analyze_canvas_with_signatures(
    canvas: dict[str, Any],
) -> tuple[GraphAnalysis, dict[str, dict[str, Any]], dict[str, list[tuple[str, str, str]]]]:
    configs: dict[str, dict[str, Any]] = {}
    raw_nodes = canvas.get("nodes") or []
    if isinstance(raw_nodes, list):
        for n in raw_nodes:
            if not isinstance(n, dict) or n.get("id") is None:
                continue
            node_id = str(n["id"])
            if not node_id.strip() or node_id in configs:
                continue
            ndata = n.get("data") if isinstance(n.get("data"), dict) else {}
            nparams = ndata.get("params") if isinstance(ndata.get("params"), dict) else {}
            try:
                layer_type = resolve_layer_type(n)
                ir_params = translate_params_to_ir(layer_type, nparams)
                configs[node_id] = {
                    "layer_type": layer_type,
                    "params": ir_params.model_dump(mode="json"),
                }
            except TranslationError:
                configs[node_id] = {
                    "layer_type": str(n.get("type", "unknown")),
                    "params": nparams,
                }

    incoming: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    raw_edges = canvas.get("edges") or []
    if isinstance(raw_edges, list):
        for e in raw_edges:
            if not isinstance(e, dict):
                continue
            src = normalize_edge_endpoint(e.get("source") if e.get("source") is not None else e.get("source_id"))
            tgt = normalize_edge_endpoint(e.get("target") if e.get("target") is not None else e.get("target_id"))
            if src is None or tgt is None:
                continue
            src_h = e.get("sourceHandle") if e.get("sourceHandle") is not None else e.get("source_handle")
            tgt_h = e.get("targetHandle") if e.get("targetHandle") is not None else e.get("target_handle")
            incoming[tgt].append((src, str(src_h or ""), str(tgt_h or "")))

    return analyze_canvas(canvas), configs, dict(incoming)


def _pct_change(base: int, new: int) -> float | None:
    if base == 0:
        return None if new != 0 else 0.0
    return round((new - base) / base * 100.0, 2)


def compare_graph_architectures(graph_a: dict[str, Any], graph_b: dict[str, Any]) -> dict[str, Any]:
    """Compare two model graphs statically and return deltas and node-level diffs."""
    analysis_a, configs_a, incoming_a = _analyze_payload(graph_a, "graph_a")
    analysis_b, configs_b, incoming_b = _analyze_payload(graph_b, "graph_b")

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
            cfg_a = configs_a.get(nid)
            cfg_b = configs_b.get(nid)
            inc_a = incoming_a.get(nid, [])
            inc_b = incoming_b.get(nid, [])
            changed_fields: list[str] = []
            if na.layer_type != nb.layer_type:
                changed_fields.append("layer_type")
            if na.output_shape != nb.output_shape:
                changed_fields.append("output_shape")
            if na.params != nb.params:
                changed_fields.append("params")
            if na.macs != nb.macs:
                changed_fields.append("macs")
            if cfg_a != cfg_b:
                changed_fields.append("config")
            if inc_a != inc_b:
                changed_fields.append("incoming_edges")

            if changed_fields:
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
                        "changed_fields": changed_fields,
                        "config_a": cfg_a,
                        "config_b": cfg_b,
                        "incoming_a": [list(edge) for edge in inc_a],
                        "incoming_b": [list(edge) for edge in inc_b],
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
