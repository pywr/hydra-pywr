"""
Tests for HydraToPywrNetwork.get_external_files, which maps external file names to their S3 paths.
They use a fake S3 filesystem and a fake client, so need neither AWS credentials nor a Hydra server.
"""
from types import SimpleNamespace

import pytest
from botocore.exceptions import NoCredentialsError

from hydra_pywr import exporter

PROJECT_ID = 1


class FakeS3:
    """Stands in for s3fs.S3FileSystem. 'listings' maps a bucket path to its files, or to an exception."""
    def __init__(self, listings):
        self.listings = listings

    def ls(self, path):
        result = self.listings[path]
        if isinstance(result, Exception):
            raise result
        return result


def make_exporter(monkeypatch, listings, hierarchy, network_appdata=None):
    monkeypatch.setattr("s3fs.S3FileSystem", lambda *args, **kwargs: FakeS3(listings))
    ex = object.__new__(exporter.HydraToPywrNetwork)
    ex.data = {"appdata": network_appdata, "project_id": PROJECT_ID}
    ex.hydra = SimpleNamespace(get_project_hierarchy=lambda project_id: list(hierarchy))
    return ex


def project(bucket, uuid):
    return SimpleNamespace(appdata={"data_s3_bucket": bucket, "data_uuid": uuid})


def test_files_are_mapped_to_their_s3_paths(monkeypatch):
    ex = make_exporter(monkeypatch, {"b/data/projectdata/u1": ["b/data/projectdata/u1/demand.csv"]},
                       [project("b", "u1")])
    assert ex.get_external_files() == {"demand.csv": "b/data/projectdata/u1/demand.csv"}


def test_no_credentials_is_a_warning_not_a_crash(monkeypatch):
    ex = make_exporter(monkeypatch, {"b/data/projectdata/u1": NoCredentialsError()}, [project("b", "u1")])
    assert ex.get_external_files() == {}


def test_network_appdata_bucket_is_used(monkeypatch):
    """This path used to raise UnboundLocalError (data_s3_bucket was not defined yet)."""
    ex = make_exporter(monkeypatch, {"nb/data/projectdata/nu": ["nb/data/projectdata/nu/flow.csv"]}, [],
                       network_appdata={"data_s3_bucket": "nb", "data_uuid": "nu"})
    assert ex.get_external_files() == {"flow.csv": "nb/data/projectdata/nu/flow.csv"}


def test_project_without_a_bucket_does_not_stop_the_others(monkeypatch):
    """The hierarchy is processed top-down, so the list is reversed: [child, parent] -> parent first."""
    ex = make_exporter(monkeypatch, {"b/data/projectdata/u2": ["b/data/projectdata/u2/a.csv"]},
                       [project("b", "u2"), SimpleNamespace(appdata={"data_uuid": "x"})])
    # parent (no bucket) is processed first, then the child
    assert ex.get_external_files() == {"a.csv": "b/data/projectdata/u2/a.csv"}
