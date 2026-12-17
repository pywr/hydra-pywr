"""
Tests for Pywr v2 metric sets held in Hydra (hydra_pywr.metric_sets) and for saving the results of
a run against nodes (hydra_pywr.results_v2).

The conversion and saving tests need neither Pywr nor a Hydra server (a fake client records what
would be sent). The run test needs Pywr v2 and is skipped when it is not installed.
"""
import json

import pandas as pd
import pytest

from hydra_pywr import metric_sets, results_v2

NODE_NAMES = {1: "inflow", 2: "demand"}


def definition(**kwargs):
    d = {"name": "flows", "description": "", "store_results": True,
         "metrics": [{"type": "Node", "node_id": 2, "name": "old label", "attribute": "Inflow"}],
         "filters": {}, "aggregator": None}
    d.update(kwargs)
    return d


def test_node_metric_follows_the_node_name():
    v2 = metric_sets.to_v2_metric_set(definition(), NODE_NAMES)
    assert v2["metrics"] == [{"type": "Node", "name": "demand", "attribute": "Inflow"}]
    assert v2["filters"] == {k: False for k in metric_sets.FILTER_KEYS}


def test_metric_of_a_node_not_in_the_model_is_dropped():
    d = definition(metrics=[{"type": "Node", "node_id": 2, "name": "demand"},
                            {"type": "Node", "node_id": 99, "name": "gone"}])
    assert [m["name"] for m in metric_sets.to_v2_metric_set(d, NODE_NAMES)["metrics"]] == ["demand"]


def test_set_that_records_nothing_is_skipped():
    d = definition(metrics=[{"type": "Node", "node_id": 99, "name": "gone"}])
    assert metric_sets.to_v2_metric_set(d, NODE_NAMES) is None


def test_filters_alone_are_enough_and_aggregator_is_passed_through():
    agg = {"freq": {"type": "Annual"}, "func": {"type": "Min"},
           "child": {"freq": {"type": "Monthly"}, "func": {"type": "Mean"}, "child": None}}
    d = definition(metrics=[], filters={"all_nodes": True}, aggregator=agg)
    v2 = metric_sets.to_v2_metric_set(d, NODE_NAMES)
    assert "metrics" not in v2
    assert v2["filters"]["all_nodes"] is True
    assert v2["aggregator"] == agg


def test_edge_and_non_node_metrics():
    d = definition(metrics=[{"type": "Edge", "from_node": "a", "to_node": "b"},
                            {"type": "Parameter", "name": "p"}])
    metrics = metric_sets.to_v2_metric_set(d, NODE_NAMES)["metrics"]
    # Pywr's schema nests the ends of an edge under "edge"
    assert metrics == [{"type": "Edge", "edge": {"from_node": "a", "to_node": "b"}},
                       {"type": "Parameter", "name": "p"}]


def test_only_node_metrics_carry_an_attribute():
    d = definition(metrics=[{"type": "Edge", "from_node": "a", "to_node": "b", "attribute": "Flow"},
                            {"type": "Parameter", "name": "p", "attribute": "Value"},
                            {"type": "VirtualNode", "name": "v", "attribute": "Inflow"}])
    metrics = metric_sets.to_v2_metric_set(d, NODE_NAMES)["metrics"]
    assert metrics == [{"type": "Edge", "edge": {"from_node": "a", "to_node": "b"}},
                       {"type": "Parameter", "name": "p"},
                       {"type": "VirtualNode", "name": "v", "attribute": "Inflow"}]


def test_every_set_gets_a_memory_output_and_default_is_all_nodes():
    sets, outputs = metric_sets.build_v2_metric_sets_and_outputs([definition()], NODE_NAMES)
    assert [s["meta"]["name"] for s in sets] == ["flows"]
    assert outputs == [{"meta": {"name": "flows"}, "type": "Memory", "metric_set": "flows"}]

    sets, outputs = metric_sets.build_v2_metric_sets_and_outputs([], NODE_NAMES)
    assert sets == [{"meta": {"name": "all"}, "filters": {"all_nodes": True}}]
    assert outputs[0]["metric_set"] == "all"


def long_results():
    rows = []
    for t in pd.date_range("2020-01-01", periods=3):
        for label in ("0", "1"):
            rows.append((t, t + pd.Timedelta(days=1), int(label), label, "flows", "demand", "Inflow", 1.5))
            rows.append((t, t + pd.Timedelta(days=1), int(label), label, "flows", "p", "Value", 2.5))
    return pd.DataFrame(rows, columns=["time_start", "time_end", "simulation_id", "label",
                                       "metric_set", "name", "attribute", "value"])


def test_results_are_split_into_node_and_network_series():
    series = metric_sets.split_results("flows", long_results(), {"inflow", "demand"})
    by_attr = {s["attr_name"]: s for s in series}
    assert set(by_attr) == {"flows.Inflow", "flows.p.Value"}
    assert by_attr["flows.Inflow"]["resource_type"] == "NODE"
    assert by_attr["flows.Inflow"]["resource_name"] == "demand"
    assert by_attr["flows.p.Value"]["resource_type"] == "NETWORK"

    value = json.loads(by_attr["flows.Inflow"]["value"])
    assert set(value) == {"0", "1"}
    assert len(value["0"]) == 3
    assert next(iter(value["0"])).startswith("2020-01-01T")  # ISO timestamps, not epoch millis


class FakeClient:
    """ Records the calls save_results makes, with just enough state to answer them. """

    def __init__(self):
        self.attrs, self.ras, self.deleted, self.saved = {}, {}, [], []
        self._id = 100

    def _next(self):
        self._id += 1
        return self._id

    def get_network(self, network_id, **kwargs):
        return {"id": network_id, "project_id": 7,
                "nodes": [{"id": 1, "name": "inflow"}, {"id": 2, "name": "demand"}]}

    def get_attribute_by_name_and_dimension(self, name, dimension_id):
        return self.attrs.get(name)

    def add_attributes(self, attrs):
        out = []
        for a in attrs:
            self.attrs[a["name"]] = {"id": self._next(), "name": a["name"]}
            out.append(self.attrs[a["name"]])
        return out

    def get_resource_attributes(self, ref_key, ref_id):
        return [dict(id=i, attr_id=k[2]) for k, i in self.ras.items() if k[:2] == (ref_key, ref_id)]

    def add_resource_attributes(self, resource_attributes):
        added = {}
        for ra in resource_attributes:
            ra_id = self._next()
            self.ras[(ra["ref_key"], ra["ref_id"], ra["attr_id"])] = ra_id
            added[ra_id] = [ra["ref_id"], ra["attr_id"]]
        return added

    def delete_resource_scenarios(self, scenario_id, resource_attr_ids, quiet):
        self.deleted.extend(resource_attr_ids)

    def bulk_update_resourcedata(self, scenario_ids, resource_scenarios):
        self.saved.extend(resource_scenarios)


def test_results_are_saved_against_the_nodes():
    client = FakeClient()
    defs = [definition()]
    saved = results_v2.save_results(client, 5, 9, defs, {"flows": long_results()})
    assert saved == 2

    node_ra = client.ras[("NODE", 2, client.attrs["flows.Inflow"]["id"])]
    net_ra = client.ras[("NETWORK", 5, client.attrs["flows.p.Value"]["id"])]
    assert {rs["resource_attr_id"] for rs in client.saved} == {node_ra, net_ra}
    assert all(rs["dataset"]["type"] == "DATAFRAME" for rs in client.saved)
    assert sorted(client.deleted) == sorted([node_ra, net_ra])

    # A second run reuses the resource attributes and attributes, and replaces the datasets.
    client.saved.clear()
    results_v2.save_results(client, 5, 9, defs, {"flows": long_results()})
    assert len(client.ras) == 2 and len(client.attrs) == 2
    assert {rs["resource_attr_id"] for rs in client.saved} == {node_ra, net_ra}


def test_sets_with_store_results_off_are_not_saved():
    client = FakeClient()
    assert results_v2.save_results(client, 5, 9, [definition(store_results=False)],
                                   {"flows": long_results()}) == 0
    assert client.saved == []


pywr = pytest.importorskip("pywr")


@pytest.mark.skipif(not hasattr(pywr, "ModelSchema"), reason="Pywr v2 is required to run a model")
def test_generated_metric_sets_run_and_results_split(tmp_path):
    from hydra_pywr.exporter_v2 import validate_v2_model

    defs = [definition(name="flows"),
            definition(name="monthly", aggregator={"freq": {"type": "Monthly"}, "func": {"type": "Sum"},
                                                   "child": None})]
    sets, outputs = metric_sets.build_v2_metric_sets_and_outputs(defs, NODE_NAMES)
    model = {
        "metadata": {"title": "metric_set_test"},
        "time": {"start": "2020-01-01", "end": "2020-02-29", "timestep": {"type": "Days", "days": 1}},
        "network": {
            "nodes": [{"meta": {"name": "inflow"}, "type": "Input", "max_flow": {"type": "Literal", "value": 5}},
                      {"meta": {"name": "demand"}, "type": "Output",
                       "max_flow": {"type": "Literal", "value": 10}, "cost": {"type": "Literal", "value": -10}}],
            "edges": [{"from_node": "inflow", "to_node": "demand"}],
            "metric_sets": sets, "outputs": outputs,
        },
    }
    validate_v2_model(model, str(tmp_path))

    schema = pywr.ModelSchema.from_json_string(json.dumps(model))
    result = schema.build(str(tmp_path), str(tmp_path)).run("clp")
    from hydra_pywr.runner_v2 import read_memory_results
    results = read_memory_results(result, ["flows", "monthly"])

    daily = metric_sets.split_results("flows", results["flows"], {"inflow", "demand"})
    assert [s["attr_name"] for s in daily] == ["flows.Inflow"]
    assert len(json.loads(daily[0]["value"])["0"]) == 60  # Jan + Feb 2020 (29 days)

    monthly = metric_sets.split_results("monthly", results["monthly"], {"inflow", "demand"})
    values = json.loads(monthly[0]["value"])["0"]
    assert len(values) == 2
    assert sorted(values.values()) == [5 * 29, 5 * 31]


@pytest.mark.skipif(not hasattr(pywr, "ModelSchema"), reason="Pywr v2 is required to run a model")
def test_node_edge_and_parameter_metrics_are_accepted_by_pywr(tmp_path):
    """The conversion's output, for each kind of metric, must be valid Pywr v2 and produce results."""
    from hydra_pywr.exporter_v2 import validate_v2_model
    from hydra_pywr.runner_v2 import read_memory_results

    d = definition(name="mixed", metrics=[
        {"type": "Node", "node_id": 2, "name": "demand", "attribute": "Inflow"},
        {"type": "Edge", "from_node": "inflow", "to_node": "demand"},
        {"type": "Parameter", "name": "p"}])
    sets, outputs = metric_sets.build_v2_metric_sets_and_outputs([d], NODE_NAMES)
    model = {
        "metadata": {"title": "mixed_metrics"},
        "time": {"start": "2020-01-01", "end": "2020-01-05", "timestep": {"type": "Days", "days": 1}},
        "network": {
            "nodes": [{"meta": {"name": "inflow"}, "type": "Input", "max_flow": {"type": "Literal", "value": 5}},
                      {"meta": {"name": "demand"}, "type": "Output",
                       "max_flow": {"type": "Literal", "value": 10}, "cost": {"type": "Literal", "value": -10}}],
            "edges": [{"from_node": "inflow", "to_node": "demand"}],
            "parameters": [{"meta": {"name": "p"}, "type": "Constant", "value": {"type": "Literal", "value": 3}}],
            "metric_sets": sets, "outputs": outputs,
        },
    }
    validate_v2_model(model, str(tmp_path))

    schema = pywr.ModelSchema.from_json_string(json.dumps(model))
    results = read_memory_results(schema.build(str(tmp_path), str(tmp_path)).run("clp"), ["mixed"])["mixed"]
    assert set(zip(results["name"], results["attribute"])) == {
        ("demand", "Inflow"), ("inflow->demand", "Flow"), ("p", "before")}
