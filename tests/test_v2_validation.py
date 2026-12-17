"""
Tests for validating an exported Pywr v2 model with Pywr (hydra_pywr.exporter_v2.validate_v2_model).
Needs no Hydra database. Skipped when Pywr v1 is installed, as v1 and v2 can't share an environment.
"""
import copy

import pytest

pywr = pytest.importorskip("pywr")
if not hasattr(pywr, "ModelSchema"):
    pytest.skip("Pywr v2 is required for the v2 validation tests (found Pywr v1)", allow_module_level=True)

from hydra_pywr.exporter_v2 import validate_v2_model, V2ValidationError  # noqa: E402


@pytest.fixture()
def model():
    return {
        "metadata": {"title": "validation_test"},
        "time": {"start": "2020-01-01", "end": "2020-01-10", "timestep": {"type": "Days", "days": 1}},
        "network": {
            "nodes": [
                {"meta": {"name": "inflow"}, "type": "Input", "max_flow": {"type": "Literal", "value": 5}},
                {"meta": {"name": "demand"}, "type": "Output",
                 "max_flow": {"type": "Literal", "value": 10}, "cost": {"type": "Literal", "value": -10}},
            ],
            "edges": [{"from_node": "inflow", "to_node": "demand"}],
        },
    }


def test_valid_model_passes(model):
    validate_v2_model(model)


def test_unknown_node_type_is_rejected(model):
    model["network"]["nodes"][0]["type"] = "NotANodeType"
    with pytest.raises(V2ValidationError, match="Invalid Pywr v2 model"):
        validate_v2_model(model)


def test_edge_to_missing_node_is_rejected(model):
    bad = copy.deepcopy(model)
    bad["network"]["edges"].append({"from_node": "inflow", "to_node": "missing"})
    with pytest.raises(V2ValidationError, match="could not build"):
        validate_v2_model(bad)


def test_unconnected_node_is_rejected(model):
    model["network"]["nodes"].append({"meta": {"name": "orphan"}, "type": "Link"})
    with pytest.raises(V2ValidationError, match="could not build"):
        validate_v2_model(model)
