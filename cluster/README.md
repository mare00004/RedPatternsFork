# HTCondor

This directory contains the submit files and helper scripts for running
`red-patterns` sweeps on the UdS HTCondor cluster.

## Sweep Inputs

The source of truth for a sweep is now `runs.jsonl`.

- Each line is one JSON object.
- Every object must contain a unique `run_id`.
- HTCondor queues plain `run_id`s derived from that file, not raw CLI strings.

Generate a sweep directory with [analysis/gen-params.py](../analysis/gen-params.py).
The notebook writes both `runs.jsonl` and `run_ids.txt`.

## Submit Flow

Use the helper script:

```bash
./submit-sweep.sh path/to/sweep-dir IMAGE_TAG
```

This script:

1. Checks that `runs.jsonl` and `run_ids.txt` already exist in the sweep directory.
2. Creates `logs/`, `results/`, and per-`run_id` result directories.
3. Calls `condor_submit` with the run metadata and requested Docker image tag.

Build, push, and verify the exact image tag before submitting it:

```bash
TAG="$(git rev-parse --short HEAD)"
./build-docker.sh "$TAG"
docker run --rm "mare00004/cuda-hdf5-dev:$TAG" \
  /opt/red-patterns/.venv/bin/python -c 'import h5py, numpy, pydantic; print(h5py.__version__)'
./submit-sweep.sh path/to/sweep-dir "$TAG"
```

You can still call `condor_submit` directly. The relevant submit macros are:

- `COMMIT_HASH`: required Docker image tag / commit hash to run.
- `RUN_DIR`: Sweep directory containing `runs.jsonl`, `run_ids.txt`, `logs/`, and `results/`.
- `RUNS_JSONL`: Path to the canonical `runs.jsonl`.
- `RUN_IDS_FILE`: Path to the derived one-run-id-per-line queue file.
- `RUN_TAG`: Batch label used in HTCondor.

When submitting directly, always provide `COMMIT_HASH=<IMAGE_TAG>`; the
placeholder default is deliberately not a usable Docker tag.

## Job Execution

Each queued job executes:

```bash
launch.sh <run_id>
```

Inside the container this resolves to:

```bash
/opt/red-patterns/.venv/bin/python -m sweep.run_one --runs-jsonl runs.jsonl --run-id <run_id>
```

`run_one.py` is responsible for:

- looking up the matching JSON object by `run_id`
- generating `phi.h5` for every run
- generating `kernel.h5` for convolution runs only
- translating the payload into the final simulation CLI
- running the simulation in the per-job HTCondor scratch working directory
- writing `command.txt`, `run_spec.json`, and `run.h5`
- treating generated `phi.h5` and `kernel.h5` as scratch-only inputs

HTCondor transfers `runs.jsonl` and `launch.sh` into that scratch directory, then
remaps the returned artifacts into `results/<run_id>/` on the submit node.

- `results/<run_id>/command.txt`
- `results/<run_id>/run_spec.json`
- `results/<run_id>/run.h5`
- `results/<run_id>/runtime-diagnostics.txt`

`runtime-diagnostics.txt` records the requested tag, the revision embedded at
image build time, and the virtualenv locations and versions of the Python sweep
dependencies. If it shows a revision different from the requested tag even
though the local `docker run` verification succeeds, include this artifact and
the job's execute host when reporting the worker image-cache issue to the
cluster administrators.

## Monitoring

- `condor_q -nobatch` shows all jobs.
- `condor_q -batch-name <RUN_TAG>` filters by sweep.
- `condor_tail -f <cluster-id>.<proc-id>` streams one job's stdout.

## Interactive finite-time stability notebook

Run Marimo on a CPU execute node to explore a ridge sweep and change the fit
settings in your browser. The job uses Marimo's published
`ghcr.io/marimo-team/marimo:0.25.2-data` image. It runs the Python environment
from your shared checkout, which supplies the locked analysis packages and
`red_patterns`. Both the checkout (including the interpreter behind
`.venv/bin/python`) and the sweep must be accessible at the same absolute
paths on the submit and execute nodes. [Published Marimo images](https://github.com/marimo-team/marimo/pkgs/container/marimo)

On the **submit node**, run this from the updated checkout. If your checkout
already has its locked environment and a shared interpreter, skip the first
command.

```sh
uv sync --locked --managed-python --python 3.12
./cluster/start-notebook-server.sh --port 4718 /absolute/path/to/sweep
```

The launcher submits one job, prints its ID and unique batch name
(`marimo-<sweep>-<session>`), and starts `condor_ssh_to_job`.
It waits for that job to run and forwards the submit port to the worker. Keep
the launcher terminal open.

On your **laptop**, reuse your usual forward to that submit port or run the
printed `ssh -L` command. Set `RP_SSH_HOST=sic-gpu` at submission if you want
the printed example to use that SSH alias. Once Marimo starts, open the printed
localhost URL. Marimo runs with `--no-token`. SSH authenticates the laptop
connection. Other users on the shared submit or execute node who can reach
the loopback port can also open the editor and run code as the job user.

The notebook opens with the specified sweep selected. The worker reads the
shared HDF5 files and processes pairs serially. To test the connection, use a
small sweep first, change a fit setting, and select a pair to view its mode
trace. To measure a larger sweep, time the initial heatmap and a refit with
the same mode range. Notebook source edits live in job scratch.

Use `--port PORT` to set the worker, submit, and laptop ports together.
Without this option the defaults are worker port 8080 and submit/laptop port
3718. The job requests 2 CPUs and 16 GB memory. Override memory with
`RP_MEMORY_GB` and individual ports with `RP_WORKER_PORT`,
`RP_SUBMIT_PORT` and `RP_LOCAL_PORT`. The laptop port defaults to the submit
port. A second positional argument selects a different published Marimo tag.

When finished, press **Ctrl-C in the submit-node launcher terminal**. The
launcher closes its tunnel and runs `condor_rm` for its own job, including when
the job is still queued. If removal fails, retry the printed `condor_rm JOB_ID`
command. To look up the ID by its batch name, run the printed `condor_q`
command or list your jobs with `condor_q -nobatch -af ClusterId ProcId JobBatchName`.

If a tunnel disconnects, repeat the printed forwarding commands for the same
job. After a manual reconnect, stop the job with `condor_rm JOB_ID`. For a held
job, run `condor_q JOB_ID -af HoldReason`. For startup failures, inspect
`worker.err` and `condor.log` in the printed directory under the sweep's
`logs/`.

## Analyze a partial sweep on the server

Use an image built from this revision. The runtime image includes
`red-patterns-analyze` and the locked `analysis` dependency group.
On a server checkout, `uv sync --locked` provides the same command through
`uv run`. Analysis runs on CPU and processes one run or pair at a time.

```sh
red-patterns-analyze patterns --sweep /data/model-match --output /data/patterns.parquet
red-patterns-analyze compare --sweep /data/model-match --reference conv-reference --output /data/ranking.parquet
red-patterns-analyze ridge-growth --sweep /data/ridge --policy empirical --mode-max 32 --output /data/rates.parquet
```

Mount the sweep and output paths when running these commands in a container.
Rerun the same command to refresh missing jobs. Use the same absolute mount
paths when inspecting the source files from a saved table. The analysis
notebooks and field conventions are documented in [the analysis guide](../analysis/README.md).

To browse a saved result table in a server checkout with the full project
environment, forward its localhost port and open the sweep notebook:

```sh
uv run --locked marimo edit analysis/analyze_sweep.py --headless --host 127.0.0.1 --port 8080
```
