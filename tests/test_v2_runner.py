"""
Tests for the Pywr v2 run path (hydra_pywr.runner_v2).

Uses the same temporary-SQLite network as the v2 exporter tests, so it needs the Pywr v2 wheel
and is skipped when Pywr v1 is installed. Nothing here may be pointed at a MySQL or live database.
"""
import csv
import os

import pytest

pywr = pytest.importorskip("pywr")
if not hasattr(pywr, "ModelSchema"):
    pytest.skip("Pywr v2 is required for the v2 runner tests (found Pywr v1)", allow_module_level=True)

from click.testing import CliRunner  # noqa: E402

from hydra_pywr import runner_v2  # noqa: E402
from hydra_pywr.exporter_v2 import export_json_v2  # noqa: E402

# Fixtures are defined in the exporter tests; importing them registers them here too.
from test_v2_exporter import v2_client, v2_template, simple_network  # noqa: F401,E402
from hydra_base_fixtures import db_backend, testdb_uri, engine, db_empty, db_with_users  # noqa: F401,E402


@pytest.fixture(autouse=True)
def inline_results(monkeypatch):
    """Store results inline unless a test opts in to HDF5 files on S3 (there is no S3 in tests)."""
    monkeypatch.setenv("HYDRA_PYWR_SAVE_TO_S3", "false")


def read_rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def assert_simple_network_results(rows):
    """Catchment -> Link -> Output: 5 per day through every node for each of 10 days."""
    assert len(rows) == 30
    assert {r["name"] for r in rows} == {"inflow", "link", "demand"}
    assert {round(float(r["value"]), 6) for r in rows} == {5.0}


def test_pywr_v2_installed():
    assert runner_v2.pywr_v2_installed()


@pytest.mark.parametrize("requested,expected", [
    (None, "clp"), ("", "clp"), ("clp", "clp"), ("glpk-edge", "clp"), ("GLPK", "clp"), ("highs", "highs"),
])
def test_resolve_solver(requested, expected):
    assert runner_v2.resolve_solver(requested) == expected


def test_run_file_writes_output_csv(v2_client, simple_network, tmp_path):
    network_id, scenario_id = simple_network
    modelfile = export_json_v2(v2_client, str(tmp_path), scenario_id)

    outfiles = runner_v2.run_file(modelfile, str(tmp_path / "results"))

    assert [os.path.basename(f) for f in outfiles] == ["all.csv"]
    assert_simple_network_results(read_rows(outfiles[0]))


def test_run_network_scenario_exports_runs_and_writes_results(v2_client, simple_network, tmp_path):
    network_id, scenario_id = simple_network

    outfiles = runner_v2.run_network_scenario(v2_client, scenario_id, solver="glpk-edge", data_dir=str(tmp_path))

    scenario_dir = tmp_path / str(scenario_id)
    assert (scenario_dir / "all.csv").exists()
    assert any(f.endswith("_v2.json") for f in os.listdir(scenario_dir))
    assert_simple_network_results(read_rows(outfiles[0]))


def test_cli_run_file_uses_v2_runner(v2_client, simple_network, tmp_path):
    from hydra_pywr.cli import cli

    network_id, scenario_id = simple_network
    modelfile = export_json_v2(v2_client, str(tmp_path), scenario_id)

    result = CliRunner().invoke(
        cli, ["run-file", modelfile, "--output-file", str(tmp_path / "out" / "output.csv")], obj={})

    assert result.exit_code == 0, result.output
    assert_simple_network_results(read_rows(str(tmp_path / "out" / "all.csv")))


def test_cli_run_exports_runs_and_writes_results(v2_client, simple_network, tmp_path, monkeypatch):
    """`hydra-pywr run` (what the Hydra app calls) takes the v2 path when Pywr v2 is installed,
    even with a v1 solver name and v1-only flags, which are ignored."""
    from hydra_pywr import cli as cli_module

    network_id, scenario_id = simple_network
    monkeypatch.setattr(cli_module, "get_logged_in_client", lambda context: v2_client)

    result = CliRunner().invoke(cli_module.cli, [
        "run", "-s", str(scenario_id), "--data-dir", str(tmp_path),
        "--solver", "glpk-edge", "--disable-automatic-node-recorders", "--update",
    ], obj={})

    assert result.exit_code == 0, result.output
    assert_simple_network_results(read_rows(str(tmp_path / str(scenario_id) / "all.csv")))


@pytest.fixture()
def network_with_metric_set(v2_client, v2_template):
    """Catchment -> Link -> Output, with a stored metric set 'flows' that records every node."""
    import json

    from test_v2_exporter import NetworkBuilder

    project = v2_client.add_project({'name': 'v2 runner tests', 'description': 'test'})
    b = NetworkBuilder(v2_client, v2_template, project['id'])
    catchment = b.node('inflow', 'Catchment', flow=5)
    link = b.node('link', 'Link')
    demand = b.node('demand', 'Output', max_flow=10, cost=-10)
    b.link(catchment, link)
    b.link(link, demand)
    b.network_attr('timestepper.start', '2020-01-01')
    b.network_attr('timestepper.end', '2020-01-10')
    b.network_attr('timestepper.timestep', '1')
    flows = {"name": "flows", "description": "", "store_results": True, "metrics": [],
             "filters": {"all_nodes": True}, "aggregator": None}
    b.network_ras.append(b._resource_attr('metric_set.flows', json.dumps(flows), datatype='PYWR2_METRIC_SET'))
    return b.create()


def test_run_network_scenario_stores_series_in_attribute_centric_h5(v2_client, network_with_metric_set,
                                                                    tmp_path, monkeypatch):
    """With S3 storage on, each series lands in an HDF5 file named for its attribute, with a group
    per node, and the Hydra dataset holds a pointer to it."""
    import json

    import pandas as pd
    from hydra_pywr.resultsprocessor import h5_store

    network_id, scenario_id = network_with_metric_set
    uploads = []

    class FakeS3:
        def upload_file(self, filename, Bucket, Key):
            uploads.append((os.path.basename(filename), Bucket, Key))

    monkeypatch.delenv("HYDRA_PYWR_SAVE_TO_S3")
    monkeypatch.setenv("PYWR_RESULTS_LOCATION", str(tmp_path / "h5"))
    monkeypatch.setattr(h5_store.H5ResultStore, "_s3_client", lambda self: FakeS3())

    runner_v2.run_network_scenario(v2_client, scenario_id, data_dir=str(tmp_path / "run"))

    # The demand's inflow is in <results>/flowsInflow.h5, group 'demand': 5 a day for 10 days.
    series = pd.read_hdf(tmp_path / "h5" / str(scenario_id) / "flowsInflow.h5", key="demand")
    assert len(series) == 10 and set(series.iloc[:, 0]) == {5.0}
    assert {name for name, _, _ in uploads} >= {"flowsInflow.h5", "flowsOutflow.h5"}

    # The dataset is a pointer to that file and group, uploaded under the run's unguessable path.
    scenario = v2_client.get_scenario(scenario_id=scenario_id, include_data=True)
    pointers = [json.loads(rs["dataset"]["value"])["data"] for rs in scenario["resourcescenarios"]
                if rs["dataset"]["name"].startswith("flows.")]
    assert sorted((p["url"].rsplit("/", 1)[1], p["group"]) for p in pointers) == [
        ("flowsInflow.h5", "demand"), ("flowsOutflow.h5", "inflow"), ("flowsOutflow.h5", "link")]
    assert all(p["url"].startswith("s3://") for p in pointers)
    assert len({p["url"].rsplit("/", 1)[0] for p in pointers}) == 1
