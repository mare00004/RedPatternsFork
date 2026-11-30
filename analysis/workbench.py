import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full")

with app.setup:
    from dataclasses import replace
    import h5py
    import json
    import math
    import os
    from pathlib import Path
    import shlex
    import subprocess
    import tempfile
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from red_patterns import measurements as measure, plots, sim
    from red_patterns.runs import RunData
    from red_patterns.phi import PHI_FIELD_TYPES
    from red_patterns.types import PhiType

    NU_SCALE = 1e-30
    MU_SCALE = 1e-37


@app.cell
def _():
    mo.md(r"""
    # Simulation workbench
    """)
    return


@app.cell
def _():
    n = mo.ui.number(start=32, step=2, value=64, label="Grid cells")
    concentration = mo.ui.number(
        start=0, stop=1, step=0.001, value=0.02, label="Mean RBC fraction"
    )
    wing_z = mo.ui.number(start=0, step=1, value=0, label="Axial wing (cells)")
    wing_r = mo.ui.number(start=0, step=1, value=0, label="Density wing (cells)")
    initial_type = mo.ui.dropdown(
        {kind.label: kind for kind in PHI_FIELD_TYPES},
        value=PhiType.LINEAR_FULL_RIDGE.label,
        label="Initial φ type",
    )
    mo.vstack(
        [
            mo.md("## Initial condition"),
            mo.hstack([initial_type, concentration, n], justify="start"),
            mo.accordion({"Grid wings": mo.hstack([wing_z, wing_r], justify="start")}),
        ]
    )
    return concentration, initial_type, n, wing_r, wing_z


@app.cell
def _(n):
    variants = mo.ui.dictionary(
        {
            kind.value: mo.ui.dictionary(field.make_ui_controls(n=int(n.value)))
            for kind, field in PHI_FIELD_TYPES.items()
        }
    )
    return (variants,)


@app.cell
def _(initial_type, variants):
    _field = PHI_FIELD_TYPES[initial_type.value]
    _controls = variants[initial_type.value]
    mo.vstack(
        [
            mo.md(_field.type_description()),
            *([_field.ui_layout(_controls)] if _controls.value else []),
        ]
    )
    return


@app.cell
def _():
    model = mo.ui.dropdown(["Taylor", "Convolution"], value="Taylor", label="Model")
    gradient = mo.ui.dropdown(
        ["linear-full", "linear", "sigmoid", "zero"],
        value="linear-full",
        label="Gradient",
    )
    nu = mo.ui.number(value=-4.0, step=1e-6, label="ν (×10⁻³⁰)")
    mu = mo.ui.number(value=-4.0, step=1e-6, label="μ (×10⁻³⁷)")
    kernel = mo.ui.text_area(
        value="{}", label="Nearest-neighbor kernel parameters (JSON)"
    )
    mo.vstack([mo.md("## Model"), mo.hstack([model, gradient], justify="start")])
    return gradient, kernel, model, mu, nu


@app.cell
def _(kernel, model, mu, nu):
    mo.hstack([nu, mu], justify="start") if model.value == "Taylor" else kernel
    return


@app.cell
def _():
    duration = mo.ui.number(value=1, label="Duration (s)")
    dt = mo.ui.number(value=0.005, label="Timestep (s)")
    save = mo.ui.number(value=0.1, label="Save interval (s)")
    fields = mo.ui.multiselect(
        ["phi", "psi", "percoll", "face-velocity", "face-flux"],
        value=["phi", "psi"],
        label="Stored fields",
    )
    mo.vstack(
        [
            mo.md("## Run settings"),
            mo.hstack([duration, dt, save], justify="start"),
            fields,
        ]
    )
    return dt, duration, fields, save


@app.cell
def _():
    _repo = (mo.notebook_dir() or Path(__file__).resolve().parent).parent
    default_binary = sim.locate_binary(_repo)
    binary_picker = mo.ui.file_browser(
        initial_path=default_binary.parent if default_binary.parent.is_dir() else _repo,
        selection_mode="file",
        multiple=False,
        label="Choose a solver binary",
    )
    binary_picker
    return binary_picker, default_binary


@app.cell
def _(binary_picker, default_binary):
    binary_path = binary_picker.path(0) if binary_picker.value else default_binary
    mo.md(f"Solver binary: `{binary_path}`")
    return (binary_path,)


@app.cell
def _():
    directory = mo.ui.text(
        value=os.getenv("RP_OUTPUT", ""),
        placeholder="New temporary directory for each run",
        label="Output directory",
        full_width=True,
    )
    directory
    return (directory,)


@app.cell
def _(directory):
    output_dir = (
        Path(directory.value).expanduser().resolve()
        if directory.value.strip()
        else None
    )
    return (output_dir,)


@app.cell
def _(concentration, initial_type, variants, wing_r, wing_z):
    initial = dict(
        phi_type=initial_type.value,
        psi_avg=concentration.value,
        wing_r=wing_r.value,
        wing_z=wing_z.value,
        **variants.value[initial_type.value],
    )
    return (initial,)


@app.cell
def _(dt, duration, fields, gradient, initial, kernel, model, mu, n, nu, save):
    simulation = sim.Simulation(
        grid=sim.Grid(n=int(n.value)),
        initial=initial,
        gradient=gradient.value,
        timing=sim.Timing(duration.value, dt.value, save.value),
        model=sim.Taylor(nu.value * NU_SCALE, mu.value * MU_SCALE)
        if model.value == "Taylor"
        else sim.Convolution(sim.NearestNeighborKernel(**json.loads(kernel.value))),
        store_fields=tuple(fields.value),
    )
    return (simulation,)


@app.cell
def _(binary_path, output_dir, simulation):
    _output = output_dir or Path(".")
    with tempfile.TemporaryDirectory() as _preview:
        _inputs = sim.write_inputs(simulation, _preview)
        _planned = replace(
            _inputs,
            phi=_output / "phi.h5",
            kernel=_output / "kernel.h5" if _inputs.kernel else None,
        )
        _args = sim.cli_args(simulation, _planned, binary=binary_path, output=_output)
        if output_dir is None:
            # The temporary directory is allocated on launch. Show the equivalent
            # command from inside it, with the input files relative to that directory.
            _args = [
                "--out-dir=." if arg.startswith("--out-dir=") else arg for arg in _args
            ]
            _command = 'cd "$(mktemp -d)" && ' + shlex.join(_args)
        else:
            _command = shlex.join(_args)
        _fig, _ax = plt.subplots(layout="constrained")
        with h5py.File(_inputs.phi) as _f:
            _im = _ax.pcolormesh(
                _f["phi/z"][:], _f["phi/rho"][:], _f["phi/values"][:], shading="nearest"
            )
        _ax.set(xlabel="Height (m)", ylabel="Cell density (kg/m³)")
        _fig.colorbar(_im, label="Initial φ (m³/kg)")
        _details = {
            "Validated settings": mo.json(_inputs.specification.model_dump(mode="json"))
        }
        if _inputs.kernel:
            _kernel_fig, _kernel_ax = plt.subplots(layout="constrained")
            with h5py.File(_inputs.kernel) as _f:
                _kernel_ax.plot(_f["kernel/x"][:], _f["kernel/values"][:], ".-")
            _kernel_ax.set(xlabel="Axial offset (m)", ylabel="Interaction kernel")
            _details["Convolution kernel"] = _kernel_fig
    launch = mo.ui.run_button(label="Run simulation")
    mo.vstack(
        [
            _fig,
            mo.accordion(_details),
            mo.md(f"```sh\n{_command}\n```"),
            launch,
        ]
    )
    return (launch,)


@app.cell
def _(binary_path, launch, output_dir, simulation):
    mo.stop(
        not launch.value
        and not (mo.app_meta().mode == "script" and os.getenv("RP_OUTPUT"))
    )
    _destination = output_dir or Path(tempfile.mkdtemp(prefix="red-patterns-"))
    _inputs = sim.write_inputs(simulation, _destination)
    _total = math.ceil(simulation.timing.duration / simulation.timing.dt)
    try:
        with mo.status.progress_bar(
            total=_total, title="Running simulation", show_eta=True
        ) as _bar:

            def _update(snapshot):
                step = snapshot["step"]
                _bar.update(
                    increment=step - _bar.current,
                    subtitle=f"Step {step} of {snapshot['total_steps']} · "
                    f"{snapshot['sim_time_sec']:g} s of {simulation.timing.duration:g} s",
                )

            _path = sim.launch(
                _inputs, binary=binary_path, output=_destination, on_progress=_update
            )
    except subprocess.CalledProcessError as _exc:
        _snapshot = sim.read_progress(_destination / "progress.json") or {}
        _reason = _snapshot.get("error") or f"Solver exited with code {_exc.returncode}"
        _when = (
            f" at {_snapshot['sim_time_sec']:g} s (step {_snapshot['step']})"
            if _snapshot.get("status") == "failed"
            else ""
        )
        _message = f"Simulation stopped{_when}. {_reason}. Solver log: `{_destination / 'solver.log'}`"
        if mo.app_meta().mode == "script":
            raise RuntimeError(_message) from _exc
        mo.stop(True, mo.callout(mo.md(_message), kind="danger"))
    result = RunData.from_h5(_path)
    return (result,)


@app.cell
def _(result):
    _saved = mo.md(f"Saved `{result.path}`")
    mo.stop(
        not {"psi", "phi"}.intersection(result.fields),
        mo.vstack([_saved, mo.md("This run contains conservation diagnostics only.")]),
    )
    psi = result.load_psi()
    amplitude_floor = (
        100 * np.finfo(float).eps * np.sqrt(len(result.z)) * np.max(abs(psi))
    )
    time_slider = mo.ui.slider(
        steps=result.time.tolist(),
        value=float(result.time[-1]),
        show_value=True,
        disabled=result.n_saved == 1,
        label="Saved time (s)",
        full_width=True,
    )
    mo.vstack([_saved, time_slider])
    return amplitude_floor, psi, time_slider


@app.cell
def _(result, time_slider):
    frame = int(np.searchsorted(result.time, time_slider.value))
    return (frame,)


@app.cell
def _(result):
    prominence = mo.ui.number(
        start=0, value=0.1, label="Prominence / initial full-tube mean ψ"
    )
    cutoff = mo.ui.number(
        start=1e-8, value=measure.MAX_WAVELENGTH_M, label="Maximum band wavelength (m)"
    )
    rbc_colors = mo.ui.checkbox(value=True, label="Use custom RBC colors for ψ")
    mode = mo.ui.slider(
        1, len(result.z) - 1, value=1, show_value=True, label="DCT growth mode"
    )
    interval = mo.ui.range_slider(
        steps=result.time.tolist(),
        show_value=True,
        disabled=result.n_saved == 1,
        label="Fit interval (s)",
    )
    return cutoff, interval, mode, prominence, rbc_colors


@app.cell
def _(prominence, psi, result):
    _initial_mean = psi[0].mean()
    bands = [
        measure.find_bands(
            result.z,
            profile,
            initial_mean=_initial_mean,
            prominence_fraction=prominence.value,
        )
        for profile in psi
    ]
    return (bands,)


@app.cell
def _(cutoff, psi, result):
    cosine = measure.cosine_spectrum(result.z, psi, max_wavelength_m=cutoff.value)
    fourier = measure.fourier_spectrum(result.z, psi, max_wavelength_m=cutoff.value)
    return cosine, fourier


@app.cell
def _(bands, cosine, fourier, frame, prominence, psi, result):
    _power, _ax = plt.subplots(layout="constrained")
    plots.mode_power(_ax, cosine, fourier, frame)
    _ax.set_title(f"Power at {result.time[frame]:g} s")
    mo.vstack(
        [
            prominence,
            plots.snapshot_figure(result, psi, frame, bands[frame]),
            mo.accordion({"Power spectrum at the selected time": _power}),
        ]
    )
    return


@app.cell
def _(bands, cosine, cutoff, fourier, frame, psi, rbc_colors, result):
    _overview = plots.evolution_figure(
        result, psi, cosine, fourier, [b["mean_spacing_m"] for b in bands], frame,
        rbc_colors=rbc_colors.value,
    )
    mo.vstack([mo.hstack([cutoff, rbc_colors], justify="start"), _overview])
    return


@app.cell
def _(amplitude_floor, cosine, frame, interval, mode, result):
    _coefficients = cosine.coefficients[:, mode.value - 1]
    _start, _end = interval.value
    _fit = measure.fit_modal_growth(
        result.time, _coefficients, start_s=_start, end_s=_end,
        amplitude_floor=amplitude_floor,
    )
    _rates = plots.growth_rate_figure(
        result.time, _coefficients, amplitude_floor, _fit, mode.value, frame
    )
    _details = plots.growth_figure(_fit)
    _details.axes[0].set_xlim(_rates.axes[0].get_xlim())
    mo.vstack(
        [
            mo.hstack([mode, interval], justify="start"),
            _rates,
            mo.accordion({"Log-amplitude fit and residuals": _details}),
        ]
    )
    return


@app.cell
def _(bands, frame, result):
    _gaps = plots.gap_figure(bands[frame], histogram=True)
    _gaps.set_size_inches(12, 3.5)
    _gaps.suptitle(f"Nearest-neighbor band spacing at {result.time[frame]:g} s")
    mo.vstack([_gaps, mo.accordion({"Band measurements": bands[frame]})])
    return


@app.cell
def _(result):
    _metrics = measure.conservation(result.read_diagnostics())
    _diagnostics = plots.conservation_figure(result.time, _metrics)
    _diagnostics.suptitle("Conservation diagnostics")
    _diagnostics
    return


if __name__ == "__main__":
    app.run()
