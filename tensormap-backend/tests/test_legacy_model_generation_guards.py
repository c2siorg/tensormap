"""Tests for graph validation guards in legacy model_generation()."""

import pytest

from app.services.model_generation import model_generation


def _input_node(node_id: str = "in1", dims: tuple[int, ...] = (4,)) -> dict:
    params = {f"dim-{i + 1}": d for i, d in enumerate(dims)}
    return {"id": node_id, "type": "custominput", "data": {"params": params}}


def _dense_node(node_id: str, units: int = 8, activation: str = "relu") -> dict:
    return {
        "id": node_id,
        "type": "customdense",
        "data": {"params": {"units": units, "activation": activation}},
    }


def test_rejects_duplicate_node_ids():
    params = {
        "nodes": [_input_node("n1"), _dense_node("n1")],
        "edges": [],
    }
    with pytest.raises(ValueError, match="Duplicate node ID"):
        model_generation(params)


def test_rejects_self_loop_on_input_and_hidden_nodes():
    input_loop = {
        "nodes": [_input_node("in1")],
        "edges": [{"source": "in1", "target": "in1"}],
    }
    with pytest.raises(ValueError, match="Self-loop"):
        model_generation(input_loop)

    hidden_loop = {
        "nodes": [_input_node("in1"), _dense_node("d1")],
        "edges": [
            {"source": "in1", "target": "d1"},
            {"source": "d1", "target": "d1"},
        ],
    }
    with pytest.raises(ValueError, match="Self-loop"):
        model_generation(hidden_loop)


def test_rejects_duplicate_edge_instead_of_self_concatenating():
    params = {
        "nodes": [_input_node("in1"), _dense_node("d1")],
        "edges": [
            {"source": "in1", "target": "d1"},
            {"source": "in1", "target": "d1"},
        ],
    }
    with pytest.raises(ValueError, match="Duplicate edge"):
        model_generation(params)


def test_reports_cycle_instead_of_unreachable_orphan():
    params = {
        "nodes": [_input_node("in1"), _dense_node("a"), _dense_node("b")],
        "edges": [
            {"source": "in1", "target": "a"},
            {"source": "a", "target": "b"},
            {"source": "b", "target": "a"},
        ],
    }
    with pytest.raises(ValueError, match="cycle"):
        model_generation(params)


def test_reports_incompatible_auto_concat_with_node_names():
    params = {
        "nodes": [_input_node("in_1d", (4,)), _input_node("in_3d", (8, 8, 3)), _dense_node("out")],
        "edges": [
            {"source": "in_1d", "target": "out"},
            {"source": "in_3d", "target": "out"},
        ],
    }
    with pytest.raises(ValueError, match="Cannot concatenate inputs into node 'out'"):
        model_generation(params)
