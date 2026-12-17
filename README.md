# PywrApp

Import from, export to and run Pywr models from Hydra Platform.

## Installation

This app is written as a conventional Python package and can therefore be installed 
like any other. 

`python setup.py install`

There are several dependencies that are required. The most complex of which is Pywr
and most be installed in the same Python environment from which the app is to be
executed.

## Command line interface

Installation registers the app with the executable `hydra-pywr`. This executable
provides access to several commands facilitating interaction between Pywr and Hydra.
These commands are also made accessible to Hydra through `plugin.xml`. These are
registered through the `register` command:

`hydra-pywr register`


### Registering the template

The PywrApp can also generate a Hydra template from the currently installed version 
of `pywr`. This template can be registered with hydra using the `template` sub-command
`register` as follows:

`hydra-pywr template register`



## Link layouts

Pywr edges cannot hold extra data, so the layout of each Hydra link (the vertices a link passes
through, and its `linestyle`, `width`, `color` and `hidden` style) is exported to the model's
`metadata`, under `hydra_link_layout`, for both Pywr v1 and v2 models. Each entry identifies the
edge by `from_node`, `to_node` and, for slotted edges, `from_slot` and `to_slot`, and holds a
`geometry` (the GeoJSON `LineString` from the link's `layout.geojson`) and a `style`:

```json
"hydra_link_layout": [
  {"from_node": "supply1", "to_node": "link1",
   "geometry": {"type": "LineString", "coordinates": [[33.65, 25.60], [32.0, 26.0], [31.22, 27.02]]},
   "style": {"linestyle": "dashed", "width": "3", "color": "#00FF00", "hidden": "N"}}]
```

Links with an empty layout have no entry. On import the entries are applied to the matching links
and removed from the metadata stored in Hydra, so the block is regenerated on each export.
The first and last vertex of a geometry are moved to the node positions in the model, if the model
gives the nodes positions, so that links stay attached to nodes that have been moved. Entries that
match no edge are ignored with a warning. When a scenario is imported into an existing network the
link layouts of that network are not changed.
