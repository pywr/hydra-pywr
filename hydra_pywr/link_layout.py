"""
Round-tripping of Hydra link layouts (vertices and styling) through an exported Pywr model.

Pywr has no place to hold per-edge data: v1 edges are positional arrays and the v2 ``Edge`` has
no metadata field. The layout of each link is therefore written to a single block under the
model's ``metadata``, keyed by ``METADATA_KEY``, as a list of entries:

    {"from_node": ..., "to_node": ..., "from_slot": ..., "to_slot": ...,   # slots only if set
     "geometry": <GeoJSON LineString>,                                      # layout["geojson"]
     "style": {"linestyle": ..., "width": ..., "color": ..., "hidden": ...}}  # other layout keys

Links with an empty layout have no entry. Entries are matched to edges on import by
(from_node, to_node, from_slot, to_slot). The importer removes the block from the metadata before
it is stored in Hydra, so it is regenerated from the link layouts on every export.
"""
import json
import logging
from collections import defaultdict, deque

log = logging.getLogger(__name__)

METADATA_KEY = "hydra_link_layout"

# Key of the geometry in a Hydra layout; every other key is treated as style.
GEOMETRY_LAYOUT_KEY = "geojson"


def parse_layout(layout):
    """Return a Hydra layout (a dict, a JSON string or None) as a new dict."""
    if not layout:
        return {}
    if isinstance(layout, str):
        try:
            layout = json.loads(layout)
        except ValueError:
            log.warning("Ignoring link layout that is not valid JSON: %r", layout)
            return {}
    if not isinstance(layout, dict):
        return {}
    return dict(layout)


def edge_key(from_node, to_node, from_slot=None, to_slot=None):
    """The identity of an edge. Unset slots (None or empty) are equivalent."""
    return (str(from_node), str(to_node),
            str(from_slot) if from_slot else None,
            str(to_slot) if to_slot else None)


def make_entry(layout, from_node, to_node, from_slot=None, to_slot=None):
    """
    Build the metadata entry for one link, or None if its layout is empty.
    """
    layout = parse_layout(layout)
    geometry = layout.pop(GEOMETRY_LAYOUT_KEY, None)
    if not geometry and not layout:
        return None

    entry = {"from_node": str(from_node), "to_node": str(to_node)}
    if from_slot:
        entry["from_slot"] = str(from_slot)
    if to_slot:
        entry["to_slot"] = str(to_slot)
    if geometry:
        entry["geometry"] = geometry
    if layout:
        entry["style"] = layout
    return entry


def set_metadata_block(metadata, entries):
    """
    Put `entries` in the `metadata` dict, replacing any block already in it, and leaving the
    metadata untouched if there are no entries.
    """
    metadata.pop(METADATA_KEY, None)
    if entries:
        metadata[METADATA_KEY] = entries


class LinkLayouts:
    """
    The entries of a metadata block, to be matched to edges on import.

    Several edges can share an identity (duplicate edges are allowed), so each lookup consumes the
    next entry for that identity: entries are exported in link order and edges are imported in
    the same order.
    """

    def __init__(self, entries):
        self._entries = defaultdict(deque)
        for entry in entries or []:
            if not isinstance(entry, dict) or "from_node" not in entry or "to_node" not in entry:
                log.warning("Ignoring malformed %s entry: %r", METADATA_KEY, entry)
                continue
            key = edge_key(entry["from_node"], entry["to_node"], entry.get("from_slot"), entry.get("to_slot"))
            self._entries[key].append(entry)

    def take(self, from_node, to_node, from_slot=None, to_slot=None):
        queue = self._entries.get(edge_key(from_node, to_node, from_slot, to_slot))
        return queue.popleft() if queue else None

    def unused(self):
        return [entry for queue in self._entries.values() for entry in queue]


def pop_metadata_block(metadata):
    """Remove and return the block from the `metadata` dict (empty list if absent)."""
    entries = metadata.pop(METADATA_KEY, None)
    if entries is None:
        return []
    if not isinstance(entries, list):
        log.warning("Ignoring %s in metadata: expected a list", METADATA_KEY)
        return []
    return entries


def snap_endpoints(geometry, start_xy=None, end_xy=None):
    """
    Return a LineString geometry with its first and last coordinates set to the given node
    positions. Interior vertices are untouched. Other geometries, or None positions, are left as
    they are.
    """
    if not isinstance(geometry, dict) or geometry.get("type") != "LineString":
        return geometry
    coords = geometry.get("coordinates")
    if not isinstance(coords, list) or len(coords) < 2:
        return geometry

    coords = [list(c) for c in coords]
    for index, xy in ((0, start_xy), (-1, end_xy)):
        if xy is not None:
            coords[index][:2] = list(xy)
    return {**geometry, "coordinates": coords}


def entry_to_layout(entry, start_xy=None, end_xy=None):
    """The Hydra link layout described by a metadata entry."""
    style = entry.get("style")
    layout = dict(style) if isinstance(style, dict) else {}
    if entry.get("geometry"):
        layout[GEOMETRY_LAYOUT_KEY] = snap_endpoints(entry["geometry"], start_xy, end_xy)
    return layout
