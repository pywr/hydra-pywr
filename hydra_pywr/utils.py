import os
import re
import uuid
import datetime
import pandas
from urllib.parse import urlparse
import hashlib
import tempfile
from hydra_network_utils import data as data_utils
from . import url_safety

import logging
log = logging.getLogger(__name__)

#Sub-folder of a project's data folder where HWI keeps the files uploaded to import apps
MODEL_SOURCES_FOLDER = 'model_sources'


def get_source_upload_appdata(filepath):
    """
        Describe an input file uploaded through HWI, so the network created from it can
        be traced back to (and the file downloaded from) HWI.

        HWI stores uploads for import apps at
        <projectdata>/<project data_uuid>/model_sources/<DDMMYYHHMMSS>_<original name>.
        Returns a dict suitable for network.appdata['source_upload'], or None if the file
        wasn't uploaded that way (e.g. when the app is run from the command line).
    """
    if not filepath:
        return None

    filepath = os.path.abspath(filepath)
    sources_dir, stored_name = os.path.split(filepath)
    data_dir, folder = os.path.split(sources_dir)

    if folder != MODEL_SOURCES_FOLDER:
        return None
    try:
        data_uuid = str(uuid.UUID(os.path.basename(data_dir)))
    except ValueError:
        return None

    #remove the timestamp HWI prepends to the uploaded file's name
    original_name = re.sub(r'^\d{12}_', '', stored_name)

    source = {
        'data_uuid': data_uuid,
        'stored_name': stored_name,
        'original_name': original_name,
        'imported_at': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
    }

    try:
        hasher = hashlib.sha256()
        with open(filepath, 'rb') as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b''):
                hasher.update(chunk)
        source['sha256'] = hasher.hexdigest()
        source['size'] = os.path.getsize(filepath)
    except OSError:
        log.warning("Unable to hash source file %s", filepath)

    return source



def import_dataframe(client, dataframe, scenario_id, attribute_id, create_new=False, data_type='PYWR_DATAFRAME', column=None):

    scenario = client.get_scenario(scenario_id, include_data=False)
    network_id = scenario['network_id']

    data_utils.import_dataframe(client, dataframe, network_id, scenario_id, attribute_id, column,
                                         create_new=create_new, data_type=data_type)


def clone_scenarios(client, scenarios_ids):
    for scenario_id in scenarios_ids:
        scenario = client.clone_scenario(scenario_id)
        yield scenario['id']


def get_final_volumes(client, scenario_id):

    attribute = None
    scenario = client.get_scenario(scenario_id, include_data=False)
    nodes = client.get_nodes(scenario['network_id'])

    for node in nodes:
        # Fetch the node's data
        resource_scenarios = client.get_resource_data('NODE', node['id'], scenario_id)
        for resource_scenario in resource_scenarios:
            resource_attribute_id = resource_scenario['resource_attr_id']
            resource_attribute = client.get_resource_attribute(resource_attribute_id)
            this_attr_id = resource_attribute['attr_id']

            if attribute is None:
                possible_attr = client.get_attribute_by_id(this_attr_id)
                if possible_attr.name == 'simulated_volume':
                    attribute = possible_attr


            if attribute is None or this_attr_id != attribute['id']:
                continue

            attribute_name = attribute['name']
            assert attribute_name == 'simulated_volume'

            dataset = resource_scenario['dataset']

            if dataset['type'].lower() != 'dataframe':
                continue  # Skip non-datasets

            df = pandas.read_json(dataset['value'])

            yield node, {c: v for c, v in zip(df.columns, df.iloc[-1, :])}


def apply_final_volumes_as_initial_volumes(client, source_scenario_id, target_scenario_ids):

    scenario = client.get_scenario(source_scenario_id, include_data=False)

    #Find the correct initial volume
    attribute = None
    network_attributes = client.get_all_network_attributes(scenario['network_id'])
    for network_attr in network_attributes:
        if network_attr.name == 'initial_volume':
            attribute = network_attr
            break

    network_id_map = {}
    node_data = []
    for source_node, new_volumes in get_final_volumes(client, source_scenario_id):

        for target_scenario_id, (column, new_initial_volume) in zip(target_scenario_ids, new_volumes.items()):

            # Cache the network_ids to prevent repeat calls to get_source (which is expensive)
            if target_scenario_id in network_id_map:
                target_network_id = network_id_map[target_scenario_id]
            else:
                target_network_id = client.get_scenario(target_scenario_id, include_data=False)['network_id']
                network_id_map[target_scenario_id] = target_network_id

            # Find the equivalent target_node
            target_node = client.get_node_by_name(target_network_id, source_node['name'])

            # Fetch the target node's data
            resource_scenarios = client.get_resource_data('NODE', target_node['id'], target_scenario_id)
            for resource_scenario in resource_scenarios:
                resource_attribute_id = resource_scenario['resource_attr_id']
                resource_attribute = client.get_resource_attribute(resource_attribute_id)

                if resource_attribute['attr_id'] != attribute['id']:
                    continue  # Skip the wrong attribute data

                dataset = resource_scenario['dataset']
                # Update the volume
                dataset['value'] = new_initial_volume

                node_data.append({
                    'node_id': target_node['id'],
                    'resource_attribute_id': resource_attribute['id'],
                    'dataset': dataset,
                    'scenario_id': target_scenario_id
                })

    # Now update the database with the new data
    for data in node_data:
        client.add_data_to_attribute(data['scenario_id'], data['resource_attribute_id'], data['dataset'])


def progress_start_end_dates(client, scenario_id):

    network_id = client.get_scenario(scenario_id, include_data=False)['network_id']

    resource_scenarios = client.get_resource_data('NETWORK', network_id, scenario_id)

    timestepper_data = {}

    attributes = ['timestepper.start', 'timestepper.end']

    for resource_scenario in resource_scenarios:
        resource_attribute_id = resource_scenario['resource_attr_id']
        resource_attribute = client.get_resource_attribute(resource_attribute_id)

        attribute = client.get_attribute_by_id(resource_attribute['attr_id'])
        attribute_name = attribute['name']

        if attribute_name not in attributes:
            continue

        dataset = resource_scenario['dataset']

        timestepper_data[attribute_name] = {
            'resource_attribute_id': resource_attribute['id'],
            'dataset': dataset,
        }

    current_start = timestepper_data['timestepper.start']['dataset']['value']
    current_end = timestepper_data['timestepper.end']['dataset']['value']

    current_start = pandas.to_datetime(current_start)
    current_end = pandas.to_datetime(current_end)

    new_start = current_end + pandas.to_timedelta('1D')
    new_end = current_end + (current_end - current_start) + pandas.to_timedelta('1D')

    timestepper_data['timestepper.start']['dataset']['value'] = new_start.to_pydatetime().date().isoformat()
    timestepper_data['timestepper.end']['dataset']['value'] = new_end.to_pydatetime().date().isoformat()

    # for data in timestepper_data.values():
    #     current = data['dataset']['value']
    #     new = pandas.to_datetime(current) + pandas.to_timedelta(timedelta)
    #     new = new.to_pydatetime().date().isoformat()
    #     data['dataset']['value'] = new

    # Now update the database with the new data
    for data in timestepper_data.values():
        client.add_data_to_attribute(scenario_id, data['resource_attribute_id'], data['dataset'])

"""
  Compatibility patches: these update the Pywr data output of
  get_pywr_data to replace deprecated syntax with that of current
  Pywr versions.
"""
def unnest_parameter_key(param_data, key="pandas_kwargs"):
    """
        Relocates all keys inside parameters' <key> arg
        to the top level of that parameter and removes the
        original <key>.
    """
    if key in param_data:
        for k, v in param_data[key].items():
            param_data[k] = v
        del param_data[key]

    return param_data

def add_interp_kwargs(param_data):
    """
        Replaces the deprecated `kind` key of interpolatedvolume
        parameters with the nested `interp_kwargs` key.
    """
    ptype = "interpolatedvolume"
    new_key = "interp_kwargs"

    if param_data.get('type') is None:
        return param_data

    if param_data["type"].lower().startswith(ptype) and "kind" in param_data:
        param_data[new_key] = {"kind": param_data["kind"]}
        del param_data["kind"]

    return param_data

def file_to_s3(elem_data, s3prefix):
    """
      Transforms local url references to point to s3 storage
    """
    if "url" not in elem_data:
        return
    url = elem_data["url"]
    path, filename = os.path.split(url)
    s3url = os.path.join(s3prefix, filename)
    elem_data["url"] = s3url


def url_to_local_path(url, datadir):
    """ The local file for a url, always inside `datadir` (see `url_safety`) """
    return url_safety.url_to_local_path(url, datadir)


def retrieve_url(url, urldir):
    """ Download an http(s) url to `urldir`. Only public hosts, within a time and size limit (see `url_safety`) """
    if not os.path.exists(urldir):
        try:
            os.makedirs(urldir)
        except OSError as err:
            raise OSError(f"Unable to create URL retrieval directory at {urldir}: {err}")
    elif not os.path.isdir(urldir):
        raise OSError(f"Destination '{urldir}' is not a directory")

    return url_safety.retrieve_http(url, urldir)

def _md5(fileobj, chunk_size=1024 * 1024):
    hasher = hashlib.md5()
    for chunk in iter(lambda: fileobj.read(chunk_size), b""):
        hasher.update(chunk)
    return hasher.hexdigest()

def file_hash(filepath):
    with open(filepath, 'rb') as f:
        return _md5(f)

def retrieve_s3(s3path, datadir):
    """
        Download an s3 url to `datadir`. The bucket is checked against HYDRA_PYWR_ALLOWED_S3_BUCKETS
        (see `url_safety`). This applies to the project data files as well: their bucket comes from
        the project's settings, which the project's authors can change.
    """
    url_safety.check_s3_url(s3path)
    try:
        import s3fs
    except ImportError:
        log.error("Retrieval from S3 url requires the s3fs module")
        raise
    log.info("Downloading Data Files...")
    filedest = url_to_local_path(s3path, datadir)

    if not os.path.exists(datadir):
        try:
            os.makedirs(datadir)
        except OSError as err:
            raise OSError(f"Unable to create S3 retrieval directory at {datadir}: {err}")
    elif not os.path.isdir(datadir):
        raise OSError(f"Destination '{datadir}' is not a directory")

    # Assume credentials are in the ~/.aws/credentials file
    fs = s3fs.S3FileSystem()
    log.info(f"Checking if {filedest} needs to be retrieved...")

    try:
        url_safety.check_s3_size(fs, s3path)
        if os.path.exists(filedest):
            with fs.open(s3path, 'rb') as s3file:
                s3_hash = _md5(s3file)
            local_hash = file_hash(filedest)
            if s3_hash == local_hash:
                log.info(f"File {filedest} is already up-to-date.")
                return filedest
            else:
                log.info(f"File {filedest} differs from the S3 version. Downloading new version...")
        else:
            log.info(f"File {filedest} does not exist. Downloading...")

        # Download next to the destination and rename, so a failed download leaves no partial file
        tmp_fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(filedest), prefix=".download-")
        os.close(tmp_fd)
        try:
            fs.get(s3path, tmp_path)
            os.replace(tmp_path, filedest)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
    except url_safety.UnsafeUrlError:
        raise
    except Exception as e:
        raise Exception(f"Unable to access data in S3 bucket {s3path}. Error is {e}")

    log.info(f"Retrieved {filedest} ({os.stat(filedest).st_size} bytes)")

    return filedest


def localise_url(url, datadir, filedict, run_locally):
    """
        Retrieve the file a model's `url` names and return the path to write into the model, or the
        `url` unchanged when there is nothing to retrieve. Raises url_safety.UnsafeUrlError for a url
        that may not be used.

            s3://...          retrieved from S3 (bucket allow-list)
            http(s)://...     retrieved (public hosts only, time and size limits)
            file.csv          a project data file when `filedict` has it, otherwise unchanged
            anything else     other schemes are refused; local paths: see url_safety.check_other_reference

        `run_locally` is True when the model is about to be run by this process (the runner) rather
        than only exported.
    """
    scheme = urlparse(url).scheme
    if scheme == "s3":
        return retrieve_s3(url, datadir)
    if scheme in ("http", "https"):
        return retrieve_url(url, datadir)

    url_safety.check_other_reference(url, run_locally=False)  # schemes

    #'/file.csv' -> ('', file.csv)
    spliturl = url.strip(os.sep).split(os.sep)
    #If the url is 'file.csv'
    if len(spliturl) == 1:
        full_path = (filedict or {}).get(spliturl[0])
        if full_path is not None:
            return retrieve_s3(full_path, datadir)
    else:
        log.debug("Not processing file %s", url)

    if run_locally:
        url_safety.check_other_reference(url, run_locally=True)  # local paths left in the model
    return url

# def retrieve_s3(s3path, datadir):
#     try:
#         import s3fs
#     except ImportError:
#         log.error("Retrieval from S3 url requires the s3fs module")
#         raise

#     filedest = url_to_local_path(s3path, datadir)

#     if not os.path.exists(datadir):
#         try:
#             os.makedirs(datadir)
#         except OSError as err:
#             raise OSError(f"Unable to create S3 retrieval directory at {datadir}: {err}")
#     elif not os.path.isdir(datadir):
#         raise OSError(f"Destination '{datadir}' is not a directory")

#     #assume credential are in the ~/.aws/credentials file
#     fs = s3fs.S3FileSystem()
#     log.info(f"Retrieving {s3path} to {filedest} ...")

#     try:
#         fs.get(s3path, filedest)
#     except Exception as e:
#         raise Exception(f"Unable to access data in s3 bucket {s3path}. Error is {e}")

#     log.info(f"Retrieved {filedest} ({os.stat(filedest).st_size} bytes)")

#     return filedest
