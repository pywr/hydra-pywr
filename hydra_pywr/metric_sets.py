"""
Pywr v2 metric sets stored in Hydra.

Each metric set is one network-level resource attribute named `metric_set.<set name>` whose
dataset is of type PYWR2_METRIC_SET and holds a JSON document:

    {"name": "demand_deficits", "description": "", "store_results": true,
     "metrics": [{"type": "Node", "node_id": 12, "name": "demand1", "attribute": "Deficit"}],
     "filters": {"all_nodes": false, "all_virtual_nodes": false,
                 "all_parameters": false, "all_edges": false},
     "aggregator": {"freq": {"type": "Annual"}, "func": {"type": "CountNonZero"}, "child": null}}

Nodes are referenced by Hydra node id so a metric follows a node when it is renamed; the `name`
is only a label and is replaced by the node's current name when the model is exported.

This module has no Hydra or Pywr dependency: it converts those definitions to the Pywr v2 schema,
and turns the long-format results of a run into the datasets stored against nodes.
"""
import json
import logging

log = logging.getLogger(__name__)

METRIC_SET_ATTR_PREFIX = "metric_set."
METRIC_SET_DATA_TYPE = "PYWR2_METRIC_SET"

FILTER_KEYS = ("all_nodes", "all_virtual_nodes", "all_parameters", "all_edges")

# What a model gets when it has no metric sets of its own: record every node, in memory.
DEFAULT_METRIC_SET_NAME = "all"


def parse_definition(value):
    """ A metric set definition from a dataset value (a JSON string, or already a dict). """
    return json.loads(value) if isinstance(value, (str, bytes)) else dict(value)


def to_v2_metric_set(definition, node_names_by_id):
    """
        Convert a stored definition to a Pywr v2 metric set.

        `node_names_by_id` maps Hydra node id -> the name the node has in the exported model.
        Node metrics whose node is not in the model are dropped with a warning, as Pywr would
        otherwise refuse the whole model. Returns None if nothing is left to record.
    """
    name = definition["name"]
    filters = {key: bool((definition.get("filters") or {}).get(key, False)) for key in FILTER_KEYS}

    metrics = []
    for metric in definition.get("metrics") or []:
        v2_metric = {"type": metric["type"]}
        if metric["type"] == "Edge":
            # Stored flat, but Pywr's schema nests the ends: {"type": "Edge", "edge": {...}}.
            v2_metric["edge"] = {"from_node": metric["from_node"], "to_node": metric["to_node"]}
        elif metric["type"] == "Node" and metric.get("node_id") is not None:
            node_name = node_names_by_id.get(metric["node_id"])
            if node_name is None:
                log.warning("Metric set '%s': node %s (%s) is not in the model; dropping the metric",
                            name, metric["node_id"], metric.get("name"))
                continue
            v2_metric["name"] = node_name
        else:
            v2_metric["name"] = metric["name"]
        # Only node metrics have an attribute; Pywr rejects one on an edge or a parameter.
        if metric.get("attribute") and metric["type"] in ("Node", "VirtualNode"):
            v2_metric["attribute"] = metric["attribute"]
        metrics.append(v2_metric)

    if not metrics and not any(filters.values()):
        log.warning("Metric set '%s' records nothing in this model; skipping it", name)
        return None

    v2_set = {"meta": {"name": name}, "filters": filters}
    if metrics:
        v2_set["metrics"] = metrics
    if definition.get("aggregator"):
        v2_set["aggregator"] = definition["aggregator"]
    return v2_set


def build_v2_metric_sets_and_outputs(definitions, node_names_by_id):
    """
        The `metric_sets` and `outputs` sections of a Pywr v2 network.

        Every set gets a Memory output of the same name, which is how the runner reads results.
        With no definitions the model records all nodes, as before.
    """
    v2_sets = []
    for definition in definitions:
        v2_set = to_v2_metric_set(definition, node_names_by_id)
        if v2_set is not None:
            v2_sets.append(v2_set)

    if not v2_sets:
        v2_sets = [{"meta": {"name": DEFAULT_METRIC_SET_NAME}, "filters": {"all_nodes": True}}]

    outputs = [{"meta": {"name": s["meta"]["name"]}, "type": "Memory", "metric_set": s["meta"]["name"]}
               for s in v2_sets]
    return v2_sets, outputs


def result_attribute_name(set_name, attribute):
    """ The Hydra attribute holding a set's results for `attribute` on a node. """
    return f"{set_name}.{attribute}"


def network_result_attribute_name(set_name, metric_name, attribute):
    """ The Hydra attribute holding results of a metric with no node, which sit on the network. """
    return f"{set_name}.{metric_name}.{attribute}"


def split_results(set_name, results, node_names):
    """
        Split the long-format results of one metric set into the series to store.

        `results` is a pandas DataFrame with columns time_start, label, name, attribute and value
        (a Pywr v2 Memory output as returned by `to_record_batch(...).to_pandas()`).
        `node_names` is the collection of node names in the Hydra network.

        Returns a list of dicts with:
          resource_type: 'NODE' or 'NETWORK'
          resource_name: the node name (None for the network)
          attr_name: the Hydra attribute name
          value: the series as a pandas to_json() string, {scenario label: {iso time: value}}
          table: the same series as a DataFrame (index time_start, one column per scenario label)
          file_key, group_key: where it goes in the attribute-centric HDF5 layout - the file is
                               named for the attribute, with one group per resource (see
                               `resultsprocessor.h5_store`)
    """
    series = []
    if results is None or len(results) == 0:
        return series

    label_column = "label" if "label" in results.columns else "simulation_id"
    for (name, attribute), group in results.groupby(["name", "attribute"], sort=False):
        table = group.pivot_table(index="time_start", columns=label_column, values="value",
                                  aggfunc="first")
        table.columns = [str(c) for c in table.columns]
        table = table.sort_index()
        table.columns.name = None
        value = table.to_json(date_format="iso")
        if name in node_names:
            attr_name = result_attribute_name(set_name, attribute)
            series.append(dict(resource_type="NODE", resource_name=name, attr_name=attr_name,
                               value=value, table=table, file_key=attr_name, group_key=name))
        else:
            # Results with no node share a file per attribute, with a group per metric.
            series.append(dict(resource_type="NETWORK", resource_name=None,
                               attr_name=network_result_attribute_name(set_name, name, attribute),
                               value=value, table=table, file_key=f"{set_name}.{attribute}",
                               group_key=name))
    return series
