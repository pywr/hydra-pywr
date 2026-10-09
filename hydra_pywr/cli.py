import logging
import os

import click
import pandas

from hydra_client.connection import RemoteJSONConnection

from hydra_client.click import hydra_app

from . import exporter_v2
from . import utils


def get_client(**kwargs):
    return RemoteJSONConnection(app_name='Pywr Hydra App', **kwargs)


def get_logged_in_client(context):
    session = context.get("session") or os.environ.get("HYDRA_SESSION_ID")
    client = get_client(url=context.get('hostname'), session_id=session)
    if client.user_id is None and session is None:
        client.login(username=context["username"], password=context["password"])
    return client


def start_cli():
    cli(obj={}, auto_envvar_prefix='HYDRA_PYWR')


@click.group()
@click.pass_obj
@click.option('-u', '--username', type=str, default=None)
@click.option('-p', '--password', type=str, default=None)
@click.option('-h', '--hostname', type=str, default=None)
@click.option('-s', '--session', type=str, default=None)
def cli(obj, username, password, hostname, session):
    """ CLI for the Pywr-Hydra application. """

    obj['hostname'] = hostname
    obj['username'] = username
    obj['password'] = password
    obj['session'] = session


@hydra_app(category='import', name='Import Pywr JSON')
@cli.command(name='import', context_settings=dict(
    ignore_unknown_options=True,
    allow_extra_args=True))
@click.pass_obj
@click.option('--filename', type=click.Path(file_okay=True, dir_okay=False, exists=True))
@click.option('-p', '--project-id', type=int)
@click.option('-t', '--template-id', type=int)
@click.option('--projection', type=str, default=None)
@click.option('--network-name', type=str, default=None)
@click.option('--rewrite-url-prefix', type=str, default=None)
def import_json(obj, filename, project_id, template_id, projection, network_name, rewrite_url_prefix, *args):
    """ Import a Pywr JSON file into Hydra. """
    from . import importer
    client = get_logged_in_client(obj)

    importer.import_json(client,
                         filename,
                         project_id,
                         template_id,
                         network_name,
                         *args,
                         rewrite_url_prefix=rewrite_url_prefix,
                         projection=projection)

@hydra_app(category='import', name='Import Pywr JSON into a Hydra Scenario')
@cli.command(name='import-scenario', context_settings=dict(
    ignore_unknown_options=True,
    allow_extra_args=True))
@click.pass_obj
@click.option('--filename', type=click.Path(file_okay=True, dir_okay=False, exists=True))
@click.option('-n', '--network-id', type=int)
@click.option('--scenario-name', type=str, default=None, help='Name for the new scenario (defaults to pywr metadata title)')
def import_json_as_scenario(obj, filename, network_id, scenario_name, *args):
    """ Add a scenario to an existing Hydra Network from a Pywr JSON file """
    from . import importer
    client = get_logged_in_client(obj)

    importer.import_json_as_scenario(client,
                         filename,
                         network_id,
                         scenario_name=scenario_name,
                         *args)


@hydra_app(category='import', name='Import Pywr JSON into a Hydra Scenario')
@cli.command(name='update-scenario', context_settings=dict(
    ignore_unknown_options=True,
    allow_extra_args=True))
@click.pass_obj
@click.option('--filename', type=click.Path(file_okay=True, dir_okay=False, exists=True))
@click.option('--scenario-id', type=int, default=None, help='ID of an existing scenario to update instead of creating a new one')
def import_json_as_scenario(obj, filename, network_id, scenario_id, scenario_name, *args):
    """ Add a scenario to an existing Hydra Network from a Pywr JSON file """
    from . import importer
    client = get_logged_in_client(obj)

    importer.import_json_as_scenario(client,
                         filename,
                         scenario_id=scenario_id,
                         *args)


@hydra_app(category='export', name='Export to Pywr JSON')
@cli.command(name='export', context_settings=dict(
    ignore_unknown_options=True,
    allow_extra_args=True))
@click.pass_obj
@click.option('--data-dir', default='/tmp')
@click.option('-s', '--scenario-id', type=int, default=None)
@click.option('--use-cache', is_flag=True)
@click.option('--json-sort-keys/--no-json-sort-keys', default=False)
@click.option('--json-indent', type=int, default=2)
def export_json(obj, data_dir, scenario_id, use_cache, json_sort_keys, json_indent):
    """ Export a Pywr JSON from Hydra. """
    from . import exporter
    client = get_logged_in_client(obj)
    exporter.export_json(client,
                         data_dir,
                         scenario_id,
                         use_cache,
                         json_sort_keys,
                         json_indent)


@hydra_app(category='export', name='Export to Pywr v2 JSON')
@cli.command(name='export-v2', context_settings=dict(
    ignore_unknown_options=True,
    allow_extra_args=True))
@click.pass_obj
@click.option('--data-dir', default='/tmp')
@click.option('-s', '--scenario-id', type=int, default=None)
@click.option('--json-sort-keys/--no-json-sort-keys', default=False)
@click.option('--json-indent', type=int, default=2)
@click.option('--validate/--no-validate', default=True,
              help='Validate the exported model against the Pywr v2 schema (default), '
                   'including building it. Requires Pywr v2.')
def export_json_v2(obj, data_dir, scenario_id, json_sort_keys, json_indent, validate):
    """ Export a Pywr v2 JSON from Hydra. """
    client = get_logged_in_client(obj)
    exporter_v2.export_json_v2(client, data_dir, scenario_id, json_sort_keys, json_indent,
                               validate=validate)


@cli.command(name="run-file", context_settings=dict(
    ignore_unknown_options=True,
    allow_extra_args=True))
@click.pass_obj
@click.argument("filename", type=click.Path(file_okay=True, dir_okay=False, exists=True))
@click.option('--domain', type=str, default="water")
@click.option('--output-file', type=str, default="output.csv")
@click.option('--solver', type=str, default=None, help='Pywr v2 solver (default clp). Ignored for Pywr v1.')
def run_file(obj, filename, domain, output_file, solver):
    """ Run a Pywr model file. With Pywr v2 installed, writes one CSV per model output beside OUTPUT_FILE. """
    from . import runner_v2
    if runner_v2.pywr_v2_installed():
        runner_v2.run_file(filename, os.path.dirname(os.path.abspath(output_file)), solver)
        return
    from . import runner
    runner.run_file(filename, domain, output_file)

@cli.command(name="purge-cache", context_settings=dict(
    ignore_unknown_options=True,
    allow_extra_args=True))
@click.option("--cache-path", type=click.Path(file_okay=False, dir_okay=True, exists=True))
def purge_cache(cache_path):
    from hydra_pywr.filecache import FileCache
    fc = FileCache(cache_path)
    fc.purge_all()

@hydra_app(category='model', name='Run Pywr')
@cli.command(context_settings=dict(
    ignore_unknown_options=True,
    allow_extra_args=True))
@click.pass_obj
@click.option('-s', '--scenario-id', type=int, default=None)
@click.option('-t', '--template-id', type=int, default=None)
@click.option('--domain', type=str, default="water")
@click.option('--output-frequency', type=str, default=None)
@click.option('--solver', type=str, default=None)
@click.option('--data-dir', default='/tmp')
@click.option('--cache', is_flag=True, default=False, help='Reuse previously exported Pywr JSON in data-dir/scenario-id when available')
@click.option('--disable-automatic-node-recorders', is_flag=True, help='Disable automatic recording of flows on nodes')
@click.option('--dry-run', is_flag=True, default=False, help='Run the model without saving results to Hydra')
@click.option('--update', is_flag=True, default=False, help='Delete existing variable resource scenarios before saving new results to Hydra')
def run(obj, scenario_id, template_id, domain, output_frequency, solver, data_dir, cache, disable_automatic_node_recorders, dry_run, update):
    """ Export, run and save a Pywr model from Hydra.

    With Pywr v2 installed the scenario is exported to Pywr v2 JSON and run, and each model
    output is written as a CSV file under DATA_DIR/SCENARIO_ID, and the results of the network's
    metric sets are saved to Hydra unless --dry-run is given. The v1-only options (--domain, --output-frequency, --cache,
    --disable-automatic-node-recorders, --update) are ignored.
    """
    from . import runner_v2

    # Registers the adaptive parameter types with Pywr, if the package is installed
    try:
        import pywr_adaptive_parameters  # noqa: F401
    except ImportError:
        logging.getLogger(__name__).debug("pywr_adaptive_parameters not installed; adaptive parameters unavailable")

    client = get_logged_in_client(obj)

    if scenario_id is None:
        raise Exception('No scenario specified')

    if runner_v2.pywr_v2_installed():
        runner_v2.run_network_scenario(client, scenario_id, template_id, solver=solver, data_dir=data_dir,
                                      save_results=not dry_run)
        return

    from . import runner
    runner.run_network_scenario(client,
                                scenario_id,
                                template_id,
                                data_dir=data_dir,
                                use_cache=cache,
                                disable_automatic_node_recorders=disable_automatic_node_recorders,
                                dry_run=dry_run,
                                update=update)


"""
  Miscellaneous Utilities - to be reviewed and/or relocated
"""
@hydra_app(category='network_utility', name='Step model')
@cli.command(context_settings=dict(
    ignore_unknown_options=True,
    allow_extra_args=True))
@click.pass_obj
@click.option('-n', '--network-id', type=int, default=None)
@click.option('-s', '--scenario-id', type=int, default=None)
@click.option('--child-scenario-ids', type=int, default=None, multiple=True)
def step_model(obj, network_id, scenario_id, child_scenario_ids):
    client = get_logged_in_client(obj)
    utils.apply_final_volumes_as_initial_volumes(client, scenario_id, child_scenario_ids)
    utils.progress_start_end_dates(client, network_id, scenario_id)


@hydra_app(category='network_utility', name='Apply initial volumes')
@cli.command(context_settings=dict(
    ignore_unknown_options=True,
    allow_extra_args=True))
@click.pass_obj
@click.option('-s', '--scenario-id', type=int, default=None)
@click.option('--child-scenario-ids', type=int, default=None, multiple=True)
def apply_initial_volumes_to_other_networks(obj, scenario_id, child_scenario_ids):
    client = get_logged_in_client(obj)
    utils.apply_final_volumes_as_initial_volumes(client, scenario_id, child_scenario_ids)


@hydra_app(category='network_utility', name='Step forward the game')
@cli.command(context_settings=dict(
    ignore_unknown_options=True,
    allow_extra_args=True))
@click.pass_obj
@click.option('-s', '--scenario-id', type=int, default=None)
@click.option('--child-scenario-ids', type=int, default=None, multiple=True)
@click.option('--filename', type=click.Path(file_okay=True, dir_okay=False))
@click.option('--attribute-name', type=str, default=None)
@click.option('--index-col', type=str, default=None)
@click.option('--column-name', type=str, default=None)
@click.option('--data-type', type=str, default='PYWR_DATAFRAME')
@click.option('--create-new/--no-create-new', default=False)
def step_game(obj, scenario_id, child_scenario_ids, filename, attribute_name, index_col,
              column_name, data_type, create_new):
    client = get_logged_in_client(obj)

    # Create new scenarios in each of the networks
    new_scenario_ids = list(utils.clone_scenarios(client, child_scenario_ids))

    # Update the initial volumes
    utils.apply_final_volumes_as_initial_volumes(client, scenario_id, new_scenario_ids)
    # Load the new data
    dataframe = pandas.read_csv(filename, index_col=index_col, parse_dates=True)
    # Update the time-step and data for each scenario
    for new_scenario_id in new_scenario_ids:
        utils.import_dataframe(client, dataframe, new_scenario_id, attribute_name,
                               create_new=create_new, data_type=data_type, column=column_name)

        utils.progress_start_end_dates(client, new_scenario_id)

