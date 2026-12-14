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
    from red_patterns import sim
    from red_patterns.single_run_view import app as single_run_view
    from red_patterns.phi import DEFAULT_GAUSSIAN_MU, PHI_FIELD_TYPES
    from red_patterns.types import (
        DEFAULT_GRADIENT_HIGH,
        DEFAULT_GRADIENT_LOW,
        Gradient,
        PhiType,
    )

    NU_SCALE = 1e-30
    MU_SCALE = 1e-37
    DENSITY_G_ML_TO_KG_M3 = 1000.0


@app.cell
def _():
    mo.md(r"""
    # Simulation workbench
    """)
    return


@app.cell
def _():
    n = mo.ui.dropdown([32, 64, 128, 256, 512, 1024, 2048], value=64, label="Grid cells")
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
def _():
    _default_grid = sim.Grid()
    rho_min = mo.ui.number(
        start=0.0,
        step=0.1,
        value=_default_grid.rho_center - _default_grid.rho_span / 2,
        label="Minimum cell density (kg/m³)",
    )
    rho_max = mo.ui.number(
        start=0.0,
        step=0.1,
        value=_default_grid.rho_center + _default_grid.rho_span / 2,
        label="Maximum cell density (kg/m³)",
    )
    mo.hstack([rho_min, rho_max], justify="start")
    return rho_max, rho_min


@app.cell
def _(n):
    _variants = {}
    for _kind, _field in PHI_FIELD_TYPES.items():
        _controls = _field.make_ui_controls(n=int(n.value))
        if "gaussian_mu" in _controls:
            _controls["gaussian_mu"] = mo.ui.number(
                start=0.0,
                stop=2.0,
                step=0.00001,
                value=DEFAULT_GAUSSIAN_MU / DENSITY_G_ML_TO_KG_M3,
                label=r"$\mu_\rho$ (g/mL)",
            )
        _variants[_kind.value] = mo.ui.dictionary(_controls)
    variants = mo.ui.dictionary(_variants)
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
    gradient_low = mo.ui.number(
        start=0, value=DEFAULT_GRADIENT_LOW, label="Upper-wall density (kg/m³)"
    )
    gradient_high = mo.ui.number(
        start=0, value=DEFAULT_GRADIENT_HIGH, label="Lower-wall density (kg/m³)"
    )
    nu = mo.ui.number(value=-4.0, step=1e-6, label="ν (×10⁻³⁰)")
    mu = mo.ui.number(value=-4.0, step=1e-6, label="μ (×10⁻³⁷)")
    ridge_displacement = mo.ui.checkbox(label="Two-cell ridge displacement flux")
    kernel = mo.ui.text_area(
        value="{}", label="Nearest-neighbor kernel parameters (JSON)"
    )
    mo.vstack([mo.md("## Model"), mo.hstack([model, gradient], justify="start")])
    return gradient, gradient_high, gradient_low, kernel, model, mu, nu, ridge_displacement


@app.cell
def _(gradient, gradient_high, gradient_low):
    (
        mo.hstack([gradient_high, gradient_low], justify="start")
        if gradient.value == Gradient.LINEAR
        else None
    )
    return


@app.cell
def _(kernel, model, mu, nu, ridge_displacement):
    (
        mo.hstack([nu, mu, ridge_displacement], justify="start", align="center")
        if model.value == "Taylor"
        else kernel
    )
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
    _params = dict(variants.value[initial_type.value])
    if _params.get("gaussian_mu") is not None:
        _params["gaussian_mu"] *= DENSITY_G_ML_TO_KG_M3
    initial = dict(
        phi_type=initial_type.value,
        psi_avg=concentration.value,
        wing_r=wing_r.value,
        wing_z=wing_z.value,
        **_params,
    )
    return (initial,)


@app.cell
def _(
    dt, duration, fields, gradient, gradient_high, gradient_low, initial, kernel,
    model, mu, n, nu, rho_max, rho_min, ridge_displacement, save,
):
    _low, _high = rho_min.value, rho_max.value
    mo.stop(
        _low is None or _high is None
        or not (math.isfinite(_low) and math.isfinite(_high) and 0 < _low < _high),
        mo.callout("Enter positive, finite cell densities with minimum below maximum.", kind="warn"),
    )
    _linear = gradient.value == Gradient.LINEAR
    simulation = sim.Simulation(
        grid=sim.Grid(
            n=int(n.value),
            rho_center=_low + (_high - _low) / 2,
            rho_span=_high - _low,
        ),
        initial=initial,
        gradient=gradient.value,
        gradient_low=gradient_low.value if _linear else None,
        gradient_high=gradient_high.value if _linear else None,
        timing=sim.Timing(duration.value, dt.value, save.value),
        model=sim.Taylor(
            nu.value * NU_SCALE, mu.value * MU_SCALE,
            ridge_displacement=ridge_displacement.value,
        )
        if model.value == "Taylor"
        else sim.Convolution(sim.NearestNeighborKernel(**json.loads(kernel.value))),
        store_fields=tuple(fields.value),
    )
    return (simulation,)


@app.cell
def _(binary_path, output_dir, simulation):
    _output = output_dir or Path(".")
    with tempfile.TemporaryDirectory() as _preview:
        try:
            _inputs = sim.write_inputs(simulation, _preview)
        except ValueError as _error:
            mo.stop(True, mo.callout(mo.md(str(_error)), kind="warn"))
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
    run_path = _path
    return (run_path,)


@app.cell
async def _(run_path):
    (await single_run_view.embed(
        defs={"run_path": run_path, "view_settings": {"histogram": True}}
    )).output
    return


if __name__ == "__main__":
    app.run()
