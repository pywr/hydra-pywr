"""
Tests for storing Pywr v2 results in attribute-centric HDF5 files (resultsprocessor.h5_store),
through results_v2.save_results. Uses the fake Hydra client from the metric set tests.
"""
import json

import pandas as pd
import pytest

from hydra_pywr import metric_sets, results_v2
from hydra_pywr.resultsprocessor import h5_store
from hydra_pywr.resultsprocessor.h5_store import H5ResultStore

from test_v2_metric_sets import FakeClient, definition, long_results  # noqa: E402


class FakeS3:
    def __init__(self, fail=False):
        self.uploaded, self.fail = [], fail

    def upload_file(self, filename, Bucket, Key):
        if self.fail:
            raise RuntimeError("S3 is down")
        self.uploaded.append((Bucket, Key))


@pytest.fixture()
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("PYWR_RESULTS_LOCATION", str(tmp_path))
    monkeypatch.setenv("PYWR_RESULTS_S3_BUCKET", "test-results")
    s = H5ResultStore(9)
    s.s3 = FakeS3()
    monkeypatch.setattr(H5ResultStore, "_s3_client", lambda self: self.s3)
    yield s
    s.close()


def test_series_go_to_files_named_for_the_attribute_with_a_group_per_resource(store, tmp_path):
    client = FakeClient()
    results_v2.save_results(client, 5, 9, [definition()], {"flows": long_results()}, store=store)

    # Node metric: file for the attribute, group for the node. Network metric: file for the
    # attribute, group for the metric.
    expected = {s["attr_name"]: s for s in metric_sets.split_results("flows", long_results(), {"inflow", "demand"})}
    node_series = pd.read_hdf(tmp_path / "9" / "flowsInflow.h5", key="demand")
    pd.testing.assert_frame_equal(node_series, expected["flows.Inflow"]["table"])
    network_series = pd.read_hdf(tmp_path / "9" / "flowsValue.h5", key="p")
    pd.testing.assert_frame_equal(network_series, expected["flows.p.Value"]["table"])


def test_datasets_hold_pointers_to_the_uploaded_files(store):
    client = FakeClient()
    results_v2.save_results(client, 5, 9, [definition()], {"flows": long_results()}, store=store)

    pointers = [json.loads(rs["dataset"]["value"])["data"] for rs in client.saved]
    assert sorted(p["group"] for p in pointers) == ["demand", "p"]
    prefix = f"s3://test-results/{store.s3_path}/"
    assert sorted(p["url"] for p in pointers) == [prefix + "flowsInflow.h5", prefix + "flowsValue.h5"]
    assert all(rs["dataset"]["type"] == "DATAFRAME" for rs in client.saved)

    assert sorted(store.s3.uploaded) == [("test-results", f"{store.s3_path}/flowsInflow.h5"),
                                         ("test-results", f"{store.s3_path}/flowsValue.h5")]


def test_a_failed_upload_leaves_hydra_unchanged(store):
    client = FakeClient()
    store.s3 = FakeS3(fail=True)
    with pytest.raises(RuntimeError, match="S3 is down"):
        results_v2.save_results(client, 5, 9, [definition()], {"flows": long_results()}, store=store)
    assert client.saved == [] and client.deleted == [] and client.ras == {}


def test_without_a_store_series_are_stored_inline():
    client = FakeClient()
    results_v2.save_results(client, 5, 9, [definition()], {"flows": long_results()})
    assert all(not json.loads(rs["dataset"]["value"]).get("data") for rs in client.saved)


def test_names_that_reduce_to_the_same_group_are_rejected(store):
    table = pd.DataFrame({"0": [1.0]}, index=pd.to_datetime(["2020-01-01"]))
    store.put("flows.Inflow", "River A", table)
    with pytest.raises(ValueError, match="same HDF5 group"):
        store.put("flows.Inflow", "RiverA", table)
    # The same resource written again is fine (it is the same series).
    store.put("flows.Inflow", "River A", table)


def test_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("PYWR_RESULTS_LOCATION", str(tmp_path))
    monkeypatch.delenv(h5_store.SAVE_TO_S3_ENV, raising=False)
    assert isinstance(H5ResultStore.from_env(1), H5ResultStore)
    monkeypatch.setenv(h5_store.SAVE_TO_S3_ENV, "false")
    assert H5ResultStore.from_env(1) is None
