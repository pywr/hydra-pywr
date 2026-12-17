"""
Store the results of a Pywr v2 run in Hydra, against the nodes and metric sets that produced them.

For each metric set with `store_results` on (the default), every (node, attribute) it records is
saved as a DATAFRAME dataset on the resource attribute '<set name>.<attribute>' of that node, with
one column per scenario. The series goes in an attribute-centric HDF5 file on S3 and the dataset
holds a pointer to it, as v1 results do (see `resultsprocessor.h5_store`); without a store the
series is stored inline in the dataset. Metrics that have no node (virtual nodes, parameters, edges) are saved on
the network instead, as '<set name>.<metric name>.<attribute>'. Reading a set's definition lists
which (node, attribute) pairs belong to it, and reading a node's attributes lists the sets that
cover it, so the same data can be explored from either side without being stored twice.

See `metric_sets` for the definitions.
"""
import json
import logging

from . import metric_sets

log = logging.getLogger(__name__)

CHUNK_SIZE = 1000


def load_definitions(client, network_id, scenario_id):
    """ The metric set definitions stored on a network, for a scenario. """
    network_ras = client.get_resource_attributes(ref_key="NETWORK", ref_id=network_id)
    if not network_ras:
        return []

    network = client.get_network(network_id=network_id, include_attributes=False, include_data=False)
    attributes = client.get_attributes(network_id=network_id,
                                       project_id=network["project_id"],
                                       include_hierarchy=True,
                                       include_global=True)
    attr_names = {attr["id"]: attr["name"] for attr in attributes}

    definitions = []
    for ra in network_ras:
        name = attr_names.get(ra["attr_id"], "")
        if not name.startswith(metric_sets.METRIC_SET_ATTR_PREFIX):
            continue
        try:
            rs = client.get_resource_scenario(resource_attr_id=ra["id"], scenario_id=scenario_id,
                                              get_parent_data=True)
        except Exception:
            log.warning("No data for metric set attribute '%s'; ignoring it", name)
            continue
        dataset = rs["dataset"]
        if dataset["type"].upper() == metric_sets.METRIC_SET_DATA_TYPE:
            definitions.append(metric_sets.parse_definition(dataset["value"]))
    return definitions


def sets_to_store(definitions):
    """ Names of the metric sets whose results are saved to Hydra. """
    return {d["name"] for d in definitions if d.get("store_results", True)}


def _get_or_create_attribute(client, name, project_id, cache):
    if name in cache:
        return cache[name]
    attr = None
    try:
        attr = client.get_attribute_by_name_and_dimension(name=name, dimension_id=None)
    except Exception:
        attr = None
    if not attr:
        attr = client.add_attributes(attrs=[{"name": name, "description": "Pywr v2 metric set result",
                                             "project_id": project_id, "dimension_id": None}])[0]
    cache[name] = attr["id"]
    return attr["id"]


def _resource_attribute_ids(client, series, network, attr_ids):
    """
        Resource attribute id for each series, adding the ones that don't exist yet.
        Returns a list parallel to `series`.
    """
    node_ids = {n["name"]: n["id"] for n in network["nodes"]}
    existing = {}
    to_add, keys = [], []

    for s in series:
        if s["resource_type"] == "NODE":
            ref_id = node_ids[s["resource_name"]]
        else:
            ref_id = network["id"]
        key = (s["resource_type"], ref_id, attr_ids[s["attr_name"]])
        keys.append(key)

    needed_refs = {(k[0], k[1]) for k in keys}
    for ref_key, ref_id in needed_refs:
        for ra in client.get_resource_attributes(ref_key=ref_key, ref_id=ref_id) or []:
            existing[(ref_key, ref_id, ra["attr_id"])] = ra["id"]

    for key in keys:
        if key not in existing and key not in {k for k, _ in to_add}:
            to_add.append((key, dict(resource_type=key[0], resource_id=key[1], ref_key=key[0],
                                     ref_id=key[1], attr_id=key[2], attr_is_var="Y",
                                     error_on_duplicate="N")))

    for i in range(0, len(to_add), 100):
        chunk = to_add[i:i + 100]
        added = client.add_resource_attributes(resource_attributes=[ra for _, ra in chunk])
        # {resource attribute id: (resource id, attr id)}
        by_ref = {tuple(v): ra_id for ra_id, v in added.items()}
        for key, _ in chunk:
            existing[key] = by_ref[(key[1], key[2])]

    return [existing[key] for key in keys]


def save_results(client, network_id, scenario_id, definitions, results_by_set, store=None):
    """
        Save the results of a run.

        `results_by_set` maps metric set name -> long-format pandas DataFrame, as read from the
        set's Memory output. Only sets in `definitions` with store_results on are saved. Results
        saved by an earlier run of the same sets are replaced. Returns the number of datasets saved.

        With a `store` (an `H5ResultStore`) each series is written to HDF5 and uploaded first, and
        the datasets hold pointers to the files; if the upload fails nothing is changed in Hydra.
        Without one the series is stored inline.
    """
    wanted = sets_to_store(definitions)
    network = client.get_network(network_id=network_id, include_attributes=False, include_data=False)
    node_names = {n["name"] for n in network["nodes"]}

    series = []
    for set_name in sorted(wanted):
        results = results_by_set.get(set_name)
        if results is None:
            log.warning("No results for metric set '%s'", set_name)
            continue
        for s in metric_sets.split_results(set_name, results, node_names):
            s["set_name"] = set_name
            series.append(s)

    if not series:
        log.info("No metric set results to save")
        return 0

    if store is not None:
        for s in series:
            s["value"] = store.put(s["file_key"], s["group_key"], s["table"])
        store.close()
        store.upload()

    attr_cache = {}
    attr_ids = {s["attr_name"]: _get_or_create_attribute(client, s["attr_name"], network["project_id"],
                                                         attr_cache)
                for s in series}
    ra_ids = _resource_attribute_ids(client, series, network, attr_ids)

    # Replace what an earlier run saved
    client.delete_resource_scenarios(scenario_id=scenario_id, resource_attr_ids=ra_ids, quiet=True)

    resource_scenarios = []
    for s, ra_id in zip(series, ra_ids):
        resource_scenarios.append({
            "resource_attr_id": ra_id,
            "dataset": {
                "name": s["attr_name"],
                "type": "DATAFRAME",
                "value": s["value"],
                "hidden": "N",
                "unit_id": None,
                "metadata": json.dumps({"metric_set": s["set_name"], "source": "pywr-v2"}),
            },
        })

    for i in range(0, len(resource_scenarios), CHUNK_SIZE):
        chunk = resource_scenarios[i:i + CHUNK_SIZE]
        log.info("Saving %s metric set datasets", len(chunk))
        client.bulk_update_resourcedata(scenario_ids=[scenario_id], resource_scenarios=chunk)

    return len(resource_scenarios)
