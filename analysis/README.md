# Simulations and measurements

Run `uv sync --locked` from the repository root. Launch a notebook with
`uv run marimo edit analysis/NAME.py`.

| Notebook                           | Inputs and measurements                                                                                                                                                      |
| ---------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `workbench.py`                     | Configure and launch a simulation, then use the full single-run analysis with a saved-time slider and optional calibrated RBC colors for ψ.                                  |
| `gen-params.py`                    | Edit a Python sweep definition, preview every validated run parameter, and export a Condor sweep directory.                                                                  |
| `analyze_single_run.py`            | Inspect linked fields, peaks on the raw profile, neighboring gaps, DCT and FFT spectra, wavelength traces, log-amplitude fits and both conservation diagnostics.             |
| `compare_simulations.py`           | Compare two complete marginal fields on identical grids and saved times.                                                                                                     |
| `analyze_sweep.py`                 | Open a Condor directory or a result Parquet table. Filter observations, choose axes, color and tooltips, and inspect the runs or pairs in a cell.                            |
| `analyze_finite_time_stability.py` | Open a Condor ridge sweep or its saved ridge-growth Parquet table and inspect the continuum overlays, early windows, slopes, uncertainty and residuals for individual seeds. |

The kernel and Jacobian studies are independent. The supplementary notebooks in
`analysis/studies/` cover multivariate ESPRIT and signed ±ε central differences. Media exporters take version
2 results. The flux animation requires saved φ and face flux. All coordinates
and calculations use float64. Density is measured in kg/m³ (numerically equal
to g/L), height in metres and time in seconds.

## Define experiments

Open `uv run marimo edit analysis/gen-params.py` and paste your definition into
the sweep editor. Assign a dictionary of run IDs and `sim.Simulation` objects
to `experiments`. The editor provides `sim`, NumPy as `np`, and
`dataclasses.replace`. The starting example pairs a reference and a perturbed
ridge at each of 225 Taylor parameter points. Choose **Preview sweep** to check
the expanded runs, then set the directory and select **Export** to write
`runs.jsonl` and `run_ids.txt`. For a standalone Python script, use
`sim.write_sweep` directly.

```python
from dataclasses import replace
from red_patterns import sim

base = sim.Simulation(grid=sim.Grid(n=256), timing=sim.Timing(20, 0.005, 0.25))
experiments = {
    f"tay_{nu}_{mu}": replace(base, model=sim.Taylor(nu, mu))
    for nu in (-2e-30, -4e-30) for mu in (-2e-37, -4e-37)
}
experiments["conv"] = replace(base, model=sim.Convolution(sim.NearestNeighborKernel()))
sim.write_sweep("sweeps/model-match", experiments)
```

The `initial` dictionary accepts a registered `phi_type`, `psi_avg`, optional
wing widths and the parameters of that distribution. The grid supplies the
resolution, spatial spacing and density classes. Empty `store_fields=()`
selects conservation diagnostics only. A local run and a Condor job use the
same generation code and carry their validated specification inside `run.h5`.

For fixed-pair ridge dynamics, use `sim.Taylor(nu, mu, ridge_displacement=True)`
for both runs. Set the reference `phi_type` to `two_cell_linear_full_ridge`
and the seeded run to `perturbed_two_cell_linear_full_ridge`, with
`Gradient.LINEAR_FULL` and both wing widths set to zero. The generated command
uses `--ridge-displacement`. Each interior class moves within its two neutral
cells, and the solver stops if a step would move it past half a cell.

### Run specification schema

Each line of `runs.jsonl` is one validated run specification with a unique
`run_id`. The same format is used for `run_spec.json` and the `/run_spec`
dataset in generated HDF5 files. The `variant` field selects the Taylor or
convolution schema. Both variants include grid size, timing, gradient,
stored fields, and initial-field parameters. Taylor runs include `NU` and
`MU` while convolution runs include the kernel parameters.

The [Pydantic models](../src/red_patterns/models.py) define the format.
From the repository root, generate a JSON Schema for a single run to use in
an editor or with a JSON Schema validator.

```bash
uv run python -c 'import json; from red_patterns.models import run_payload_adapter; print(json.dumps(run_payload_adapter.json_schema(), indent=2))' > run-spec.schema.json
```

To see a concrete run specification, preview an experiment in
[`gen-params.py`](gen-params.py) or inspect a generated `runs.jsonl` line.

## Measure a run or sweep

```python
from red_patterns.runs import RunData
from red_patterns.measurements import find_bands, compare_fields, conservation
from red_patterns.tables import read_condor_sweep, read_local_runs, summarize_patterns, compare_runs, ridge_growth

runs = read_condor_sweep("sweeps/model-match")
patterns = summarize_patterns(runs, frame=-1, prominence_fraction=0.1)
ranking = compare_runs(runs, reference_id="conv")
run = RunData.from_h5(runs.query("available").iloc[0].run_path)
bands = find_bands(run.z, run.psi_frame(-1), initial_mean=run.psi_frame(0).mean())
drift = conservation(run.read_diagnostics())
```

A hand-built pandas table needs only unique `run_id` values and `run_path`.
`read_local_runs({"label": path})` adds recorded parameters. Missing files,
unavailable wavelengths and rejected fits have statuses or missing values.
Pattern summaries use full-tube profiles and rectangle quadrature.
The adjustable default maximum wavelength of 0.07/6 m applies to spectral
summaries. Band prominence starts at 10% of the initial full-tube mean.

`ridge_growth` matches each displaced run to its reference using the recorded
grid, model, timing and shared initial settings. Subtraction uses the reference
at each saved time. Empirical fits bound residual standard deviation.
Strict fits bound maximum absolute log residual and apply slope quality checks.
Each mode has its own early window. The largest included slope may be negative.
The fastest-growing wavelength is defined only for a positive included slope.

## Batch results

```sh
uv run red-patterns-analyze patterns --sweep sweeps/model-match --output patterns.parquet
uv run red-patterns-analyze compare --sweep sweeps/model-match --reference conv --output comparisons.parquet
uv run red-patterns-analyze ridge-growth --sweep sweeps/ridge --mode-min 1 --mode-max 24 --output modes.parquet
```

Repeat `--run ID=PATH` in place of `--sweep` for local files. Use `compare --reference ID --candidate ID` to select a specific pair. Rerun a command
as more jobs arrive. Each invocation replaces its result table atomically.
Read the table with `pandas.read_parquet` or open it in `analyze_sweep.py`.
