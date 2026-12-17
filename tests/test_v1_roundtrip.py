"""
Baseline tests for the Pywr v1 path: register the template, import a v1 JSON model into Hydra and
export it again. Uses a temporary SQLite database (see hydra_base_fixtures.testdb_uri); nothing
here may be pointed at a MySQL or live database.
"""
import json
import os

import pytest

from hydra_base_fixtures import db_backend, testdb_uri, engine, db_empty, db_with_users  # noqa: F401
from local_client import LocalHydraClient, import_template_file
from hydra_pywr.importer import import_json
from hydra_pywr import link_layout
from hydra_pywr.exporter import HydraToPywrNetwork

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')


@pytest.fixture()
def v1_client(testdb_uri, db_with_users):  # noqa: F811
    assert testdb_uri.startswith('sqlite:///'), "v1 round-trip tests must use a temporary SQLite database"
    client = LocalHydraClient(app_name="hydra-pywr v1 round-trip tests", db_url=testdb_uri)
    client.login('root', '')
    return client


@pytest.fixture()
def v1_template(v1_client):
    return import_template_file(v1_client, 'pywr_parent_template_v1.json')


@pytest.mark.parametrize('model', ['simple1.json', 'reservoir2.json', 'parameter_reference.json',
                                   'simple_with_scenario.json'])
def test_import_export_roundtrip(model, v1_client, v1_template, tmp_path):
    path = os.path.join(MODEL_DIR, model)
    with open(path) as fh:
        original = json.load(fh)

    project = v1_client.add_project({'name': 'v1 roundtrip %s' % model, 'description': 'test'})
    summary = import_json(v1_client, path, project['id'], v1_template['id'], None)

    network = v1_client.get_network(network_id=summary['id'], include_attributes=False, include_data=False)
    scenario_id = network['scenarios'][0]['id']

    exporter = HydraToPywrNetwork.from_scenario_id(v1_client, scenario_id, data_dir=str(tmp_path))
    exported = exporter.build_pywr_network()

    # build_pywr_network returns the exporter, with the Pywr components held as attributes.
    exported_nodes = exported.nodes.values() if isinstance(exported.nodes, dict) else exported.nodes
    exported_names = {n['name'] if isinstance(n, dict) else n.name for n in exported_nodes}
    assert exported_names == {n['name'] for n in original['nodes']}
    assert len(exported.edges) == len(original['edges'])


def _model_with_link_layouts(tmp_path, layout_entries):
    """Write simple1.json with a link layout block in its metadata, returning the path."""
    with open(os.path.join(MODEL_DIR, 'simple1.json')) as fh:
        model = json.load(fh)
    model['metadata'][link_layout.METADATA_KEY] = layout_entries
    path = tmp_path / 'simple1_link_layouts.json'
    path.write_text(json.dumps(model))
    return str(path)


def test_link_layout_roundtrip(v1_client, v1_template, tmp_path):
    """Link vertices and styling survive import to Hydra and export back to Pywr."""
    style = {'linestyle': 'dashed', 'width': '3', 'color': '#00FF00', 'hidden': 'Y'}
    entries = [
        # supply1 has a position in the model and link1 does not: only the supply1 end is snapped.
        {'from_node': 'supply1', 'to_node': 'link1',
         'geometry': {'type': 'LineString', 'coordinates': [[0, 0], [1.5, 2.5], [3.5, 4.5], [9, 9]]},
         'style': style},
        {'from_node': 'link1', 'to_node': 'demand1', 'style': {'color': '#123456'}},
    ]
    path = _model_with_link_layouts(tmp_path, entries)

    project = v1_client.add_project({'name': 'v1 link layouts', 'description': 'test'})
    summary = import_json(v1_client, path, project['id'], v1_template['id'], None)
    network = v1_client.get_network(network_id=summary['id'], include_attributes=False, include_data=True)

    layouts = {link['name']: link['layout'] for link in network['links']}
    supply_xy = [499490.0885, 199510.0485]
    assert layouts['supply1 to link1']['geojson']['coordinates'] == [supply_xy, [1.5, 2.5], [3.5, 4.5], [9, 9]]
    assert {k: v for k, v in layouts['supply1 to link1'].items() if k != 'geojson'} == style
    assert layouts['link1 to demand1'] == {'color': '#123456'}

    # The block is applied to the links, not kept in the stored metadata
    stored = [rs['dataset'] for rs in network['scenarios'][0]['resourcescenarios']
              if rs['dataset']['type'].upper() == 'PYWR_METADATA']
    assert len(stored) == 1
    assert link_layout.METADATA_KEY not in json.loads(stored[0]['value'])

    scenario_id = network['scenarios'][0]['id']
    exporter = HydraToPywrNetwork.from_scenario_id(v1_client, scenario_id, data_dir=str(tmp_path))
    exporter.build_pywr_network()
    # Hydra does not return links in import order
    exported = sorted(exporter.metadata.data[link_layout.METADATA_KEY], key=lambda e: e['from_node'])
    assert exported == [
        {'from_node': 'link1', 'to_node': 'demand1', 'style': {'color': '#123456'}},
        {'from_node': 'supply1', 'to_node': 'link1',
         'geometry': {'type': 'LineString', 'coordinates': [supply_xy, [1.5, 2.5], [3.5, 4.5], [9, 9]]},
         'style': style},
    ]


def test_link_layout_unmatched_entry_is_ignored(v1_client, v1_template, tmp_path):
    entries = [{'from_node': 'supply1', 'to_node': 'demand1', 'style': {'color': '#123456'}}]
    path = _model_with_link_layouts(tmp_path, entries)

    project = v1_client.add_project({'name': 'v1 link layouts unmatched', 'description': 'test'})
    summary = import_json(v1_client, path, project['id'], v1_template['id'], None)
    network = v1_client.get_network(network_id=summary['id'], include_attributes=False, include_data=False)

    assert all(not link['layout'] for link in network['links'])


def test_export_without_link_layouts_adds_no_block(v1_client, v1_template, tmp_path):
    project = v1_client.add_project({'name': 'v1 no link layouts', 'description': 'test'})
    summary = import_json(v1_client, os.path.join(MODEL_DIR, 'simple1.json'), project['id'], v1_template['id'], None)
    network = v1_client.get_network(network_id=summary['id'], include_attributes=False, include_data=False)

    exporter = HydraToPywrNetwork.from_scenario_id(v1_client, network['scenarios'][0]['id'], data_dir=str(tmp_path))
    exporter.build_pywr_network()
    assert link_layout.METADATA_KEY not in exporter.metadata.data
