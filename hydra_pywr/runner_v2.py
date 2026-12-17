"""
Run Pywr v2 (pywr-next) models.

The v1 runner (`hydra_pywr.runner`) imports `pywr.model.Model`, which does not exist in
Pywr 2, and Pywr 1.x and 2.x cannot share an environment, so v2 has its own module. Nothing
here imports `pywr` until it is needed, so the module can be imported (e.g. by the CLI) in
either environment.

A v2 run is: export the Hydra scenario to Pywr v2 JSON (`exporter_v2`), build and run it
with `pywr.ModelSchema`, then write each model output (the Arrow record batch behind every
output) to a CSV file.

Results are written to files, and the results of the network's metric sets are also saved back
into the Hydra scenario against the nodes they are for (see `results_v2`).
"""
import logging
import os

from . import exporter_v2

log = logging.getLogger(__name__)

DEFAULT_SOLVER = "clp"

# Solver names from the v1 runner (see `runner.domain_solvers`), which Pywr v2 does not have.
# Apps configured for v1 may still pass them, so they fall back to the default rather than fail.
_V1_SOLVER_PREFIXES = ("glpk", "lpsolve", "cplex")


def resolve_solver(solver):
    """ The solver to use for a v2 run: the one requested, or the default for none/a v1 name. """
    if not solver:
        return DEFAULT_SOLVER
    if solver.lower().startswith(_V1_SOLVER_PREFIXES):
        log.warning("Solver '%s' is a Pywr v1 solver; using '%s' for Pywr v2", solver, DEFAULT_SOLVER)
        return DEFAULT_SOLVER
    return solver


def pywr_v2_installed():
    """ True if the importable `pywr` is Pywr 2 (has `ModelSchema`). """
    try:
        import pywr
    except ImportError:
        return False
    return hasattr(pywr, "ModelSchema")


def run_model_file(filename, output_dir=None, solver=None):
    """
        Build and run a Pywr v2 model JSON file.

        Relative paths in the model (tables, timeseries) resolve against the file's directory.
        File outputs in the model (CSV, HDF5) are written under `output_dir`, which defaults to
        that directory too. Returns the Pywr run result.
    """
    import pywr

    path = os.path.abspath(filename)
    data_dir = os.path.dirname(path)
    output_dir = os.path.abspath(output_dir) if output_dir else data_dir
    os.makedirs(output_dir, exist_ok=True)

    schema = pywr.ModelSchema.from_path(path)
    model = schema.build(data_dir, output_dir)
    solver = resolve_solver(solver)
    log.info("Running Pywr v2 model '%s' with solver '%s'", path, solver)
    result = model.run(solver)
    log.info("Pywr v2 model run complete")
    return result


def write_outputs(result, output_dir):
    """
        Write every output of a run to `<output_dir>/<output name>.csv`.

        The files are in long format (time_start, name, attribute, value, ...), as returned by
        Pywr. Returns the list of files written.
    """
    os.makedirs(output_dir, exist_ok=True)
    network_result = result.network_result
    written = []
    for name in network_result.output_names():
        batch = network_result.to_record_batch(name)
        outfile = os.path.join(output_dir, f"{name}.csv")
        batch.to_pandas().to_csv(outfile, index=False)
        log.info("Output '%s' written to '%s' (%s rows)", name, outfile, batch.num_rows)
        written.append(outfile)
    return written


def run_file(filename, output_dir=None, solver=None):
    """ Run a Pywr v2 model file and write its outputs as CSV beside it (or in `output_dir`). """
    output_dir = output_dir or os.path.dirname(os.path.abspath(filename))
    result = run_model_file(filename, output_dir, solver)
    return write_outputs(result, output_dir)


def read_memory_results(result, names):
    """ The long-format results (a pandas DataFrame) of each named Memory output of a run. """
    network_result = result.network_result
    available = set(network_result.output_names())
    return {name: network_result.to_record_batch(name).to_pandas()
            for name in names if name in available}


def run_network_scenario(client, scenario_id, template_id=None, solver=None, data_dir="/tmp",
                         save_results=True):
    """
        Export a Hydra scenario to Pywr v2 JSON, run it, write the outputs as CSV and, unless
        `save_results` is False, save the results of the network's metric sets in Hydra against
        the nodes they are for (see `results_v2`). The series go to HDF5 files on S3 with the
        datasets pointing at them, unless HYDRA_PYWR_SAVE_TO_S3 is false, which stores them inline.

        Everything is written to `<data_dir>/<scenario_id>/`. Returns the list of output files.
    """
    from . import results_v2
    from .resultsprocessor.h5_store import H5ResultStore

    scenario_dir = os.path.join(data_dir, str(scenario_id))
    os.makedirs(scenario_dir, exist_ok=True)

    modelfile = exporter_v2.export_json_v2(client, scenario_dir, scenario_id, template_id=template_id)
    result = run_model_file(modelfile, scenario_dir, solver)
    outputs = write_outputs(result, scenario_dir)

    if save_results:
        network_id = client.get_scenario(scenario_id=scenario_id, include_data=False)["network_id"]
        definitions = results_v2.load_definitions(client, network_id, scenario_id)
        names = results_v2.sets_to_store(definitions)
        saved = results_v2.save_results(client, network_id, scenario_id, definitions,
                                        read_memory_results(result, names),
                                        store=H5ResultStore.from_env(scenario_id))
        log.info("Saved %s metric set datasets to Hydra", saved)

    log.info("Pywr v2 model run success. Scenario ID: %s", scenario_id)
    return outputs
