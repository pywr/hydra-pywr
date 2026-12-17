"""Unit tests for hydra_pywr.link_layout (no database needed)."""
import json

from hydra_pywr import link_layout as ll


def test_make_entry_splits_geometry_and_style():
    geometry = {'type': 'LineString', 'coordinates': [[0, 0], [1, 1]]}
    layout = {'geojson': geometry, 'width': '7', 'color': '#000000'}
    assert ll.make_entry(layout, 'a', 'b') == {
        'from_node': 'a', 'to_node': 'b', 'geometry': geometry, 'style': {'width': '7', 'color': '#000000'}}


def test_make_entry_accepts_json_string_layout():
    entry = ll.make_entry(json.dumps({'color': '#fff'}), 'a', 'b', 'x', 'y')
    assert entry == {'from_node': 'a', 'to_node': 'b', 'from_slot': 'x', 'to_slot': 'y', 'style': {'color': '#fff'}}


def test_make_entry_empty_layout_gives_none():
    for layout in (None, {}, '', '{}', 'not json', [1]):
        assert ll.make_entry(layout, 'a', 'b') is None


def test_make_entry_does_not_modify_layout():
    layout = {'geojson': {'type': 'LineString', 'coordinates': []}, 'color': 'red'}
    ll.make_entry(layout, 'a', 'b')
    assert 'geojson' in layout


def test_set_metadata_block_replaces_stale_block():
    metadata = {'title': 't', ll.METADATA_KEY: ['stale']}
    ll.set_metadata_block(metadata, [])
    assert metadata == {'title': 't'}
    ll.set_metadata_block(metadata, [{'from_node': 'a', 'to_node': 'b'}])
    assert metadata[ll.METADATA_KEY] == [{'from_node': 'a', 'to_node': 'b'}]


def test_pop_metadata_block():
    metadata = {'title': 't', ll.METADATA_KEY: [{'from_node': 'a', 'to_node': 'b'}]}
    assert ll.pop_metadata_block(metadata) == [{'from_node': 'a', 'to_node': 'b'}]
    assert metadata == {'title': 't'}
    assert ll.pop_metadata_block(metadata) == []
    assert ll.pop_metadata_block({ll.METADATA_KEY: 'bad'}) == []


def test_link_layouts_match_on_slots_and_consume_duplicates_in_order():
    first = {'from_node': 'a', 'to_node': 'b', 'style': {'color': '1'}}
    second = {'from_node': 'a', 'to_node': 'b', 'style': {'color': '2'}}
    slotted = {'from_node': 'a', 'to_node': 'b', 'from_slot': 'x', 'style': {'color': '3'}}
    layouts = ll.LinkLayouts([first, second, slotted, {'bad': 'entry'}, 'bad'])

    assert layouts.take('a', 'b', 'x', None) is slotted
    assert layouts.take('a', 'b') is first
    assert layouts.take('a', 'b') is second
    assert layouts.take('a', 'b') is None
    assert layouts.unused() == []
    assert ll.LinkLayouts([first]).unused() == [first]


def test_snap_endpoints_replaces_only_the_ends():
    geometry = {'type': 'LineString', 'coordinates': [[0, 0], [1, 1], [2, 2, 5]]}
    snapped = ll.snap_endpoints(geometry, (10, 10), (20, 20))
    assert snapped['coordinates'] == [[10, 10], [1, 1], [20, 20, 5]]
    assert geometry['coordinates'] == [[0, 0], [1, 1], [2, 2, 5]]  # input untouched


def test_snap_endpoints_leaves_unknown_cases_alone():
    line = {'type': 'LineString', 'coordinates': [[0, 0], [1, 1]]}
    assert ll.snap_endpoints(line, None, None) == line
    assert ll.snap_endpoints(line, None, (5, 5))['coordinates'] == [[0, 0], [5, 5]]
    point = {'type': 'Point', 'coordinates': [0, 0]}
    assert ll.snap_endpoints(point, (1, 1), (2, 2)) is point
    assert ll.snap_endpoints(None, (1, 1), (2, 2)) is None


def test_entry_to_layout():
    entry = {'from_node': 'a', 'to_node': 'b', 'style': {'color': 'red'},
             'geometry': {'type': 'LineString', 'coordinates': [[0, 0], [1, 1]]}}
    assert ll.entry_to_layout(entry, (5, 5), None) == {
        'color': 'red', 'geojson': {'type': 'LineString', 'coordinates': [[5, 5], [1, 1]]}}
    assert ll.entry_to_layout({'from_node': 'a', 'to_node': 'b'}) == {}
