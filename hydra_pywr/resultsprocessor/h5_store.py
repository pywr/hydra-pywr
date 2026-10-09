"""
Store result series in pandas HDF5 files on S3, with the layout v1 results use.

This is the storage half of the v1 results processor (`ResultsProcessor`) without its dependence
on Pywr v1 recorders, so Pywr v2 results can be stored the same way and read by the same tooling
(hwi's `get_hdf_dataframe`).

Layout: attribute-centric, as v1 is by default (`HYDRA_STORE_H5_ATTRIBUTE_CENTRIC`). There is one
file per attribute, `<attribute>.h5`, holding one group per resource. A dataset does not hold the
series; it holds a pointer to it:

    {"data": {"url": "s3://<bucket>/<run path>/<attribute>.h5", "group": "<resource>"}}

File and group names have the characters HDF5 and S3 dislike removed, exactly as v1 does. Two
different attributes or resources that reduce to the same name would overwrite each other, so
that raises an error instead.

Configuration (environment, as for v1):
    PYWR_RESULTS_LOCATION    where the files are written before upload (default: the temp dir)
    PYWR_RESULTS_S3_BUCKET   bucket to upload to (default: waterstrategy-results)
    HYDRA_PYWR_SAVE_TO_S3    'false' stores series inline in the datasets instead (see `from_env`)
"""
import hashlib
import hmac
import json
import logging
import os
import re
import tempfile
import zipfile
from random import randbytes

import pandas as pd

log = logging.getLogger(__name__)

SAVE_TO_S3_ENV = "HYDRA_PYWR_SAVE_TO_S3"


def _sanitise(name):
    """ A name safe for a file or HDF5 group, as v1 does it (see `ResultsProcessor`). """
    cleaned = re.sub(r"^[^a-zA-Z_]+|[^a-zA-Z0-9_]", "", name)
    return cleaned if cleaned != "" else name


class H5ResultStore:
    """
        Writes series to attribute-centric HDF5 files and returns the pointer for each.

        Args:
            scenario_id: the scenario the results belong to (names the local folder).
            upload: whether `upload` sends the files to S3.
    """

    def __init__(self, scenario_id, upload=True):
        self.scenario_id = scenario_id
        self.should_upload = upload
        self.results_location = os.path.join(
            os.getenv("PYWR_RESULTS_LOCATION", tempfile.gettempdir()), str(scenario_id))
        os.makedirs(self.results_location, exist_ok=True)
        self.bucket_name = os.getenv("PYWR_RESULTS_S3_BUCKET", "waterstrategy-results")
        # As v1: an unguessable folder per run, so results are only reachable by their pointer.
        hashkey = hashlib.sha256(randbytes(56)).hexdigest().encode("utf-8")
        self.s3_path = hmac.digest(hashkey, str(scenario_id).encode("utf-8"), hashlib.sha256).hex()
        self.stores = {}   # file name -> open HDFStore
        self.owners = {}   # (file name, group name) -> (attribute, resource) that wrote it

    @classmethod
    def from_env(cls, scenario_id):
        """ A store, or None if `HYDRA_PYWR_SAVE_TO_S3` is false (series are then stored inline). """
        if os.getenv(SAVE_TO_S3_ENV, "true").lower() in ("false", "0", "no"):
            return None
        return cls(scenario_id)

    def put(self, attribute, resource, table):
        """
            Write `table` (a DataFrame) as group `resource` of the file for `attribute`, and return
            the JSON pointer to store in the dataset.
        """
        fileref = _sanitise(attribute)
        groupref = _sanitise(resource)
        filename = f"{fileref}.h5"

        owner = self.owners.setdefault((filename, groupref), (attribute, resource))
        if owner != (attribute, resource):
            raise ValueError(f"Results for {owner} and {(attribute, resource)} would be stored in the same "
                             f"HDF5 group ({filename}:{groupref}); rename one of them.")

        store = self.stores.get(filename)
        if store is None:
            store = pd.HDFStore(os.path.join(self.results_location, filename), mode="w")
            self.stores[filename] = store
        store.put(groupref, table)

        return json.dumps({"data": {"url": f"s3://{self.bucket_name}/{self.s3_path}/{fileref}.h5",
                                    "group": groupref}})

    def close(self):
        """ Flush and close every file. """
        for store in self.stores.values():
            store.close()
        self.stores = {}

    def _s3_client(self):
        import boto3
        return boto3.client("s3")

    def upload(self):
        """ Upload the files written so far to S3 (a no-op if the store was made with upload=False). """
        if not self.should_upload:
            return
        s3 = self._s3_client()
        filenames = sorted({filename for filename, _ in self.owners})
        log.info("Uploading %s result files to s3://%s/%s", len(filenames), self.bucket_name, self.s3_path)
        for filename in filenames:
            s3.upload_file(os.path.join(self.results_location, filename),
                           Bucket=self.bucket_name, Key=f"{self.s3_path}/{filename}")

    def zip(self, directory):
        """ Zip the files written so far into `<directory>/results_<scenario id>.zip`. """
        zip_path = os.path.join(directory, f"results_{self.scenario_id}.zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
            for filename in sorted({filename for filename, _ in self.owners}):
                zipf.write(os.path.join(self.results_location, filename), arcname=filename)
        return zip_path
